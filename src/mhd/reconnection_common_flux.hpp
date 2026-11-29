// Convected-equilibrium common ideal flux at y outlets.
// Native ghosts, upstream, diffusion, FOFC and Gardiner--Stone CT are retained.
#ifndef RECONNECTION_COMMON_FLUX_HPP_
#define RECONNECTION_COMMON_FLUX_HPP_
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include "coordinates/coordinates.hpp"
#include "driver/driver.hpp"
#include "eos/eos.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mhd/mhd.hpp"

namespace reconnection_cbc {
inline void Init(mhd::MHD *m, MeshBlockPack *pack, Driver *d) {
  if ((!m->cbc_direct && !m->cbc_audit) || m->cbc_initialized) return;
  auto *pm = pack->pmesh;
  if (!pm->two_d || pm->three_d || pm->multilevel || !m->peos->eos_data.is_ideal ||
      pack->pcoord->is_special_relativistic || pack->pcoord->is_general_relativistic ||
      pack->pcoord->is_dynamical_relativistic || m->nscalars || d->integrator != "rk3" ||
      pack->pmesh->mb_indcs.ng < 4 || m->cbc_report_interval < 1 ||
      m->characteristic_bc.enabled[2] || m->characteristic_bc.enabled[3] ||
      pm->mesh_bcs[2] != BoundaryFlag::outflow ||
      pm->mesh_bcs[3] != BoundaryFlag::outflow)
    throw std::runtime_error(
        "Common flux requires uniform 2D Newtonian ideal-EOS MHD, RK3, no scalars, "
        "nghost>=4, positive report interval, and native y outflow without "
        "y characteristic ghosts");
  for (int b = 0; b < pack->nmb_thispack; ++b)
    for (int s = 0; s < 2; ++s)
      if (pack->pmb->mb_bcs.h_view(b, 2 + s) == BoundaryFlag::outflow)
        m->cbc_has_faces = true;
  if (m->cbc_has_faces) {
    m->cbc_transport = DvceArray2D<Real>("cbc_transport", 4, 4);
    m->cbc_counts = DvceArray2D<std::uint64_t>("cbc_counts", 2, 3);
    Kokkos::deep_copy(m->cbc_transport, 0.0);
    Kokkos::deep_copy(m->cbc_counts, static_cast<std::uint64_t>(0));
  }
  m->cbc_initialized = true;
}

KOKKOS_INLINE_FUNCTION
void ConsDerivative(const Real q[7], const Real rate[7], Real out[7], Real gamma) {
  // Primitive order: density, normal/two tangential velocities, pressure,
  // two tangential magnetic fields. Bn is held fixed in this derivative.
  out[0] = rate[0];
  for (int n = 1; n <= 3; ++n) out[n] = q[n] * rate[0] + q[0] * rate[n];
  out[4] = rate[4] / (gamma - 1) +
           .5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) * rate[0] +
           q[0] * (q[1] * rate[1] + q[2] * rate[2] + q[3] * rate[3]) + q[5] * rate[5] +
           q[6] * rate[6];
  out[5] = rate[5];
  out[6] = rate[6];
}

inline void Apply(mhd::MHD *m, MeshBlockPack *pack, Driver *driver) {
  Init(m, pack, driver);
  if (!m->cbc_direct || !m->cbc_has_faces) return;
  const auto in = pack->pmesh->mb_indcs;
  const auto flags = pack->pmb->mb_bcs.d_view;
  const auto size = pack->pmb->mb_size.d_view;
  const auto w = m->w0, b = m->bcc0, f = m->uflx.x2f;
  const auto by = m->b0.x2f, e1 = m->e1x2, e3 = m->e3x2;
  const auto counts = m->cbc_counts;
  const Real gamma = m->peos->eos_data.gamma;
  par_for(
      "reconnection_common_flux", DevExeSpace(), 0, pack->nmb_thispack - 1, 0, 1,
      in.is - 1, in.ie + 1, KOKKOS_LAMBDA(int mb, int side, int i) {
        if (flags(mb, 2 + side) != BoundaryFlag::outflow) return;
        const int sign = side == 0 ? -1 : 1, j = side == 0 ? in.js : in.je, k = in.ks;
        const int face = side == 0 ? j : j + 1, adj = face - sign;
        const Real dx = size(mb).dx1, dy = size(mb).dx2;
        const bool counted = i >= in.is && i <= in.ie;
        if (sign * w(mb, IVY, k, j, i) <= 0) {
          if (counted) Kokkos::atomic_increment(&counts(side, 1));
          return;  // Explicit native-outflow fallback for nonoutgoing material.
        }
        Real sample[3][7], q[7], g[7], balanced[7], d[7] = {}, qt[2][8], der[8];
        for (int h = 0; h < 3; ++h) {
          int jj = j - sign * h;
          sample[h][0] = w(mb, IDN, k, jj, i);
          sample[h][1] = w(mb, IVY, k, jj, i);
          sample[h][2] = w(mb, IVZ, k, jj, i);
          sample[h][3] = w(mb, IVX, k, jj, i);
          sample[h][4] = (gamma - 1) * w(mb, IEN, k, jj, i);
          sample[h][5] = b(mb, IBZ, k, jj, i);
          sample[h][6] = b(mb, IBX, k, jj, i);
        }
        for (int n = 0; n < 7; ++n) {
          q[n] = sample[0][n];
          g[n] = sign * (3 * sample[0][n] - 4 * sample[1][n] + sample[2][n]) / (2 * dy);
        }
        const Real bn = b(mb, IBY, k, j, i),
                   dbn = (by(mb, k, j + 1, i) - by(mb, k, j, i)) / dy;
        for (int h = 0; h < 2; ++h) {
          int ii = i + (h == 0 ? -1 : 1);
          qt[h][0] = w(mb, IDN, k, j, ii);
          qt[h][1] = w(mb, IVX, k, j, ii);
          qt[h][2] = w(mb, IVY, k, j, ii);
          qt[h][3] = w(mb, IVZ, k, j, ii);
          qt[h][4] = (gamma - 1) * w(mb, IEN, k, j, ii);
          for (int a = 0; a < 3; ++a) qt[h][5 + a] = b(mb, a, k, j, ii);
        }
        for (int a = 0; a < 8; ++a) der[a] = (qt[1][a] - qt[0][a]) / (2 * dx);
        Real B[3] = {q[6], bn, q[5]};
        // The x component cancels Bx*d_x(Bx) analytically. Difference the
        // remaining total pressure as a whole so a discrete Harris balance
        // does not depend on a product rule that centred differences lack.
        Real pt[2];
        for (int h = 0; h < 2; ++h)
          pt[h] = qt[h][4] + .5 * (SQR(qt[h][6]) + SQR(qt[h][7]));
        const Real force[3] = {(pt[1] - pt[0]) / (2 * dx * q[0]),
                               -B[0] * der[6] / q[0],
                               -B[0] * der[7] / q[0]};
        d[0] = q[0] * der[1];
        d[1] = force[1];
        d[2] = force[2];
        d[3] = force[0];
        d[4] = gamma * q[4] * der[1];
        d[5] = B[2] * der[1] - B[0] * der[3];
        d[6] = 0;
        Real speed[7], right[7][7], amp[7], rate[7] = {}, t[7];
        // Preserve outgoing normal gradients. For incoming modes, retain the
        // transverse force balance of a structure translating with normal flow.
        bool valid =
            mhd_boundary::EquilibriumGradient(q, bn, gamma, sign, g, d, balanced) &&
            mhd_boundary::Eigensystem(q, bn, gamma, speed, right) &&
            mhd_boundary::CharacteristicAmplitudes(q, right, balanced, gamma, amp);
        if (valid) {
          for (int n = 0; n < 7; ++n)
            for (int a = 0; a < 7; ++a) rate[n] += right[n][a] * speed[a] * amp[a];
          ConsDerivative(q, rate, t, gamma);
          // Restore the normal-field derivative omitted by the fixed-Bn system.
          const Real H[7] = {0,     -bn,  -q[5], -q[6], -q[2] * q[5] - q[3] * q[6],
                             -q[2], -q[3]};
          for (int n = 0; n < 7; ++n) {
            t[n] += H[n] * dbn;
            valid = valid && Kokkos::isfinite(t[n]);
          }
        }
        if (!valid) {
          if (counted) Kokkos::atomic_increment(&counts(side, 2));
          return;  // Recorded native flux fallback; no floor or invented state.
        }
        // Common ideal flux. Native diffusion and FOFC follow in Fluxes(), and
        // native Gardiner--Stone edge electric fields feed constrained transport.
        const int map[5] = {IDN, IM2, IM3, IM1, IEN};
        for (int n = 0; n < 5; ++n)
          f(mb, map[n], k, face, i) = f(mb, map[n], k, adj, i) + sign * dy * t[n];
        e1(mb, k, face, i) = e1(mb, k, adj, i) - sign * dy * t[5];
        e3(mb, k, face, i) = e3(mb, k, adj, i) + sign * dy * t[6];
        if (counted) Kokkos::atomic_increment(&counts(side, 0));
      });
}

inline void Record(mhd::MHD *m, MeshBlockPack *pack, Driver *driver, int stage) {
  if ((!m->cbc_direct && !m->cbc_audit) || !m->cbc_has_faces) return;
  const auto in = pack->pmesh->mb_indcs;
  auto *pm = pack->pmesh;
  const auto flags = pack->pmb->mb_bcs.d_view;
  const auto size = pack->pmb->mb_size.d_view;
  const auto f = m->uflx.x2f;
  const auto total = m->cbc_transport;
  // Accepted RK3 flux quadrature, after diffusion and every FOFC pass.
  const Real weight = pm->dt * (stage == 3 ? 2.0 / 3.0 : 1.0 / 6.0);
  par_for(
      "reconnection_common_flux_record", DevExeSpace(), 0, pack->nmb_thispack - 1, 0, 1,
      in.is, in.ie, KOKKOS_LAMBDA(int mb, int side, int i) {
        if (flags(mb, 2 + side) != BoundaryFlag::outflow) return;
        const int sign = side == 0 ? -1 : 1, jf = side == 0 ? in.js : in.je + 1;
        const Real x = size(mb).x1min + (i - in.is + .5) * size(mb).dx1;
        const Real fac = sign * size(mb).dx1 * weight;
        Real values[2] = {fac * f(mb, IDN, in.ks, jf, i), fac * f(mb, IEN, in.ks, jf, i)};
        for (int region = 0; region < 2; ++region) {
          if (region == 1 && fabs(x) >= .5) continue;
          for (int n = 0; n < 2; ++n) {
            Kokkos::atomic_add(&total(2 * region + side, 2 * n), fmax(-values[n], 0.0));
            Kokkos::atomic_add(&total(2 * region + side, 2 * n + 1),
                               fmax(values[n], 0.0));
          }
        }
      });
  if (stage != 3) return;
  const bool last = pm->time + pm->dt >= driver->tlim ||
                    (driver->nlim >= 0 && pm->ncycle + 1 >= driver->nlim);
  if (pm->ncycle != 0 && (pm->ncycle + 1) % m->cbc_report_interval != 0 && !last) return;
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), total);
  auto c = Kokkos::create_mirror_view_and_copy(HostMemSpace(), m->cbc_counts);
  char name[80];
  std::snprintf(name, sizeof(name), "cbc_flux.rank%06d.txt", global_variable::my_rank);
  std::ofstream out(name, std::ios::app);
  if (!out) throw std::runtime_error("Cannot open CBC transport report");
  if (out.tellp() == 0) {
    out << "# Segment-local cumulative accepted post-diffusion/FOFC mass and total "
           "energy.\n"
        << "# Each row follows a complete RK3 flux quadrature; restart segments reset "
           "totals.\n"
        << "# cycle time dt";
    for (int r = 0; r < 2; ++r)
      for (int s = 0; s < 2; ++s)
        for (const char *v : {"Min", "Mout", "Ein", "Eout"})
          out << ' ' << (r == 0 ? "all" : "core") << (s == 0 ? "_lower_" : "_upper_")
              << v;
    for (int s = 0; s < 2; ++s)
      out << (s == 0 ? " lower" : " upper") << "_applied " << (s == 0 ? "lower" : "upper")
          << "_nonoutgoing " << (s == 0 ? "lower" : "upper") << "_invalid";
    out << '\n';
  }
  out << std::setprecision(17) << pm->ncycle + 1 << ' ' << pm->time + pm->dt << ' '
      << pm->dt;
  for (int r = 0; r < 4; ++r)
    for (int n = 0; n < 4; ++n) out << ' ' << h(r, n);
  for (int s = 0; s < 2; ++s)
    for (int n = 0; n < 3; ++n) out << ' ' << c(s, n);
  out << '\n';
  if (!out) throw std::runtime_error("CBC transport report write failure");
}
}  // namespace reconnection_cbc
#endif
