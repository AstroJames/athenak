// Copyright (C) 2026 James Beattie and the Athena code team.
// Licensed under the 3-clause BSD License (the "LICENSE").
#include <cmath>
#include <stdexcept>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "srcterms/srcterms.hpp"

namespace mhd {
void MHD::ValidateCharacteristicBCs() {
  if (!characteristic_bc.Active() && !characteristic_bc.audit_fluxes)
    return;
  auto *pm = pmy_pack->pmesh;
  if (!peos->eos_data.is_ideal || pm->three_d || pm->multilevel || nscalars != 0 ||
      pmy_pack->pcoord->is_special_relativistic ||
      pmy_pack->pcoord->is_general_relativistic ||
      pmy_pack->pcoord->is_dynamical_relativistic || psrc->shearing_box ||
      fofc_max_iterations != 1) {
    throw std::runtime_error(
        "Characteristic BC requires uniform 1D/2D Newtonian ideal "
        "MHD, no scalars/shearing, single-pass FOFC");
  }
  for (int f = 0; f < 6; ++f)
    if (characteristic_bc.enabled[f]) {
      if (f >= (pm->two_d ? 4 : 2) || pm->mesh_bcs[f] != BoundaryFlag::outflow) {
        throw std::runtime_error("Characteristic faces require native outflow flags");
      }
      auto &q = characteristic_bc.reference[f];
      for (int n = 0; n < 8; ++n) {
        if (!std::isfinite(q[n]))
          throw std::runtime_error("Nonfinite BC reference");
      }
      if (!(q[0] > 0 && q[4] > 0)) {
        throw std::runtime_error("Characteristic reference requires positive rho and p");
      }
    }
}

// Set ghost thermodynamics and tangential fields from characteristic states,
// then continue the NORMAL ghost faces using the discrete divergence equation.
// Physical normal faces are never overwritten. Total ghost energy is assembled
// from the actual staggered magnetic averages, not the provisional target field.
// Native CT uses these same ghost primitives and the characteristic face fluxes
// to construct corner E. No post-CT reset or independent magnetic source is used.
void MHD::CharacteristicGhosts() {
  auto &ind = pmy_pack->pmesh->mb_indcs;
  const int is = ind.is, ie = ind.ie, js = ind.js, je = ind.je, ks = ind.ks;
  const int ng = ind.ng, n1 = ind.nx1 + 2 * ng, n2 = ind.nx2 > 1 ? ind.nx2 + 2 * ng : 1;
  const int nmb = pmy_pack->nmb_thispack;
  const bool two_d = pmy_pack->pmesh->two_d;
  const auto flags = pmy_pack->pmb->mb_bcs.d_view;
  const auto size = pmy_pack->pmb->mb_size.d_view;
  const auto cfg = characteristic_bc;
  const auto counts = characteristic_counts;
  const auto u = u0, w = w0, bcc = bcc0;
  const auto bx = b0.x1f, by = b0.x2f, bz = b0.x3f;
  const Real gamma = peos->eos_data.gamma;
  // x1 then x2 gives a declared corner ordering. The second normal extension
  // enforces divergence in the corner cells as well as its own boundary strip.
  for (int face = 0; face < (two_d ? 4 : 2); ++face) {
    if (!cfg.enabled[face])
      continue;
    const int dim = face / 2, sign = face % 2 == 0 ? -1 : 1;
    const int edge = dim == 0 ? (sign < 0 ? is : ie) : (sign < 0 ? js : je);
    const int nt = dim == 0 ? n2 : n1;
    par_for(
        "characteristic_ghost_state", DevExeSpace(), 0, nmb - 1, 0, nt - 1,
        KOKKOS_LAMBDA(int m, int t) {
          if (flags(m, face) != BoundaryFlag::outflow)
            return;
          const int i = dim == 0 ? edge : t, j = dim == 0 ? t : edge;
          const Real rho = u(m, IDN, ks, j, i);
          const Real vb[3] = {u(m, IM1, ks, j, i) / rho, u(m, IM2, ks, j, i) / rho,
                              u(m, IM3, ks, j, i) / rho};
          const Real bb[3] = {0.5 * (bx(m, ks, j, i) + bx(m, ks, j, i + 1)),
                              0.5 * (by(m, ks, j, i) + by(m, ks, j + 1, i)),
                              0.5 * (bz(m, ks, j, i) + bz(m, ks + 1, j, i))};
          const int t1 = (dim + 1) % 3, t2 = (dim + 2) % 3;
          MHDPrim1D qi, qe;
          qi.d = rho;
          qi.vx = vb[dim];
          qi.vy = vb[t1];
          qi.vz = vb[t2];
          qi.e =
              u(m, IEN, ks, j, i) - 0.5 * (rho * (SQR(vb[0]) + SQR(vb[1]) + SQR(vb[2])) +
                                           SQR(bb[0]) + SQR(bb[1]) + SQR(bb[2]));
          qi.by = bb[t1];
          qi.bz = bb[t2];
          if (!(rho > 0 && qi.e > 0))
            Kokkos::abort("Invalid characteristic interior state");
          const Real bn = dim == 0 ? bx(m, ks, j, edge + (sign > 0))
                                   : by(m, ks, edge + (sign > 0), i);
          qe = qi;
          if (!mhd_boundary::BoundaryState(cfg, face, bn, gamma, qi, qe)) {
            Kokkos::atomic_increment(&counts(0));
          }
          for (int g = 1; g <= ng; ++g) {
            const int ig = dim == 0 ? edge + sign * g : t;
            const int jg = dim == 0 ? t : edge + sign * g;
            w(m, IDN, ks, jg, ig) = qe.d;
            w(m, IEN, ks, jg, ig) = qe.e;
            w(m, IVX + dim, ks, jg, ig) = qe.vx;
            w(m, IVX + t1, ks, jg, ig) = qe.vy;
            w(m, IVX + t2, ks, jg, ig) = qe.vz;
            bcc(m, dim, ks, jg, ig) = bn;
            bcc(m, t1, ks, jg, ig) = qe.by;
            bcc(m, t2, ks, jg, ig) = qe.bz;
          }
        });
    // Tangential face values are centred averages of the provisional ghost
    // cell targets, with constant continuation at the outermost ghost corners.
    par_for(
        "characteristic_ghost_tangential", DevExeSpace(), 0, nmb - 1, 0, nt,
        KOKKOS_LAMBDA(int m, int t) {
          if (flags(m, face) != BoundaryFlag::outflow)
            return;
          const int lo = t > 0 ? t - 1 : 0, hi = t < nt ? t : nt - 1;
          for (int g = 1; g <= ng; ++g) {
            const int c = edge + sign * g;
            if (dim == 0) {
              by(m, ks, t, c) = 0.5 * (bcc(m, IBY, ks, lo, c) + bcc(m, IBY, ks, hi, c));
              if (t < nt) {
                bz(m, ks, t, c) = bcc(m, IBZ, ks, t, c);
                bz(m, ks + 1, t, c) = bcc(m, IBZ, ks, t, c);
              }
            } else {
              bx(m, ks, c, t) = 0.5 * (bcc(m, IBX, ks, c, lo) + bcc(m, IBX, ks, c, hi));
              if (t < nt) {
                bz(m, ks, c, t) = bcc(m, IBZ, ks, c, t);
                bz(m, ks + 1, c, t) = bcc(m, IBZ, ks, c, t);
              }
            }
          }
        });
    par_for(
        "characteristic_ghost_normal_energy", DevExeSpace(), 0, nmb - 1, 0, nt - 1,
        KOKKOS_LAMBDA(int m, int t) {
          if (flags(m, face) != BoundaryFlag::outflow)
            return;
          for (int g = 1; g <= ng; ++g) {
            const int i = dim == 0 ? edge + sign * g : t;
            const int j = dim == 0 ? t : edge + sign * g;
            if (dim == 0) {
              const Real divt =
                  two_d ? (by(m, ks, j + 1, i) - by(m, ks, j, i)) / size(m).dx2 : 0;
              const int known = i + (sign < 0), outer = i + (sign > 0);
              bx(m, ks, j, outer) = bx(m, ks, j, known) - sign * size(m).dx1 * divt;
            } else {
              const Real divt = (bx(m, ks, j, i + 1) - bx(m, ks, j, i)) / size(m).dx1;
              const int known = j + (sign < 0), outer = j + (sign > 0);
              by(m, ks, outer, i) = by(m, ks, known, i) - sign * size(m).dx2 * divt;
            }
            const Real b1 = 0.5 * (bx(m, ks, j, i) + bx(m, ks, j, i + 1));
            const Real b2 = 0.5 * (by(m, ks, j, i) + by(m, ks, j + 1, i));
            const Real b3 = 0.5 * (bz(m, ks, j, i) + bz(m, ks + 1, j, i));
            const Real d = w(m, IDN, ks, j, i);
            u(m, IDN, ks, j, i) = d;
            Real v2 = 0;
            for (int n = 0; n < 3; ++n) {
              const Real v = w(m, IVX + n, ks, j, i);
              u(m, IM1 + n, ks, j, i) = d * v;
              v2 += v * v;
            }
            u(m, IEN, ks, j, i) =
                w(m, IEN, ks, j, i) + 0.5 * (d * v2 + b1 * b1 + b2 * b2 + b3 * b3);
          }
        });
  }
}
}  // namespace mhd
