// Copyright (C) 2026 James Beattie and the Athena code team.
// Licensed under the 3-clause BSD License (the "LICENSE").
// Localized MHD packets and a force-balanced advected magnetic island.
// Build with -DPROBLEM=tests/boundary_wave. Test outputs are per-rank ASCII.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

#include "athena.hpp"
#include "coordinates/cell_locations.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "driver/driver.hpp"
#include "mhd/mhd.hpp"
#include "mhd/rsolvers/llf_mhd_singlestate.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"

namespace {
Real initial_integrals[5] = {};

void StoreInitial(Mesh *pm) {
  auto *pack = pm->pmb_pack;
  const auto u = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pack->pmhd->u0);
  const auto ind = pm->mb_indcs;
  for (auto &v : initial_integrals)
    v = 0;
  for (int m = 0; m < pack->nmb_thispack; ++m) {
    const auto s = pack->pmb->mb_size.h_view(m);
    const Real dv = s.dx1 * (pm->two_d ? s.dx2 : 1);
    for (int j = ind.js; j <= ind.je; ++j)
      for (int i = ind.is; i <= ind.ie; ++i)
        for (int n = 0; n < 5; ++n)
          initial_integrals[n] += dv * u(m, n, ind.ks, j, i);
  }
}

struct Packet {
  Real angle, width, transverse, amp, gamma, island_pressure_fraction;
  Real q[7], r[7], bn;
  bool island, pressure_pulse;

  KOKKOS_INLINE_FUNCTION
  Real Shape(Real x, Real y) const {
    const Real s = (x * cos(angle) + y * sin(angle)) / width;
    if (transverse == 0)
      return exp(-s * s);
    const Real t = (-x * sin(angle) + y * cos(angle)) / transverse;
    if (pressure_pulse)
      return exp(-s * s - t * t);
    return (1 - 2 * s * s) * exp(-s * s - t * t);
  }

  KOKKOS_INLINE_FUNCTION
  Real Az(Real x, Real y) const {
    if (island)
      return amp * width * exp(-(x * x + y * y) / (2 * width * width));
    const Real background = (bn * cos(angle) - q[5] * sin(angle)) * y -
                            (bn * sin(angle) + q[5] * cos(angle)) * x;
    if (pressure_pulse)
      return background;
    const Real s = x * cos(angle) + y * sin(angle);
    const Real t = -x * sin(angle) + y * cos(angle);
    const Real integral = transverse == 0
                              ? width * sqrt(M_PI) * 0.5 * erf(s / width)
                              : s * exp(-SQR(s / width) - SQR(t / transverse));
    return background - amp * r[5] * integral;
  }
};

// Deliberately corrupt ONE predicted mass flux per physical face, then check
// that the production positivity fallback uses the characteristic LLF states.
// Runs only after the benchmark's physical result has been written.
void ProbeFOFC(ParameterInput *pin, Mesh *pm, std::ofstream &out) {
  if (!pin->GetOrAddBoolean("problem", "probe_fofc", false))
    return;
  auto *pack = pm->pmb_pack;
  auto *mhd = pack->pmhd;
  const auto ind = pm->mb_indcs;
  const auto w = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->w0);
  const auto b = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->bcc0);
  const auto u = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->u0);
  Kokkos::deep_copy(mhd->u1, mhd->u0);
  Kokkos::deep_copy(mhd->b1.x1f, mhd->b0.x1f);
  Kokkos::deep_copy(mhd->b1.x2f, mhd->b0.x2f);
  Kokkos::deep_copy(mhd->b1.x3f, mhd->b0.x3f);
  Kokkos::Timer timer;
  Driver driver(pin, pm, 0, &timer);
  pm->dt = 0.01;
  int checked = 0, errors = 0;
  for (int face = 0; face < (pm->two_d ? 4 : 2); ++face) {
    if (!mhd->characteristic_bc.enabled[face])
      continue;
    const int dim = face / 2, t1 = (dim + 1) % 3, t2 = (dim + 2) % 3,
              sign = face % 2 ? 1 : -1;
    mhd->characteristic_bc.reference[face][4] += 0.1;
    Kokkos::deep_copy(mhd->uflx.x1f, 0.0);
    Kokkos::deep_copy(mhd->uflx.x2f, 0.0);
    Kokkos::deep_copy(mhd->e3x1, 0.0);
    Kokkos::deep_copy(mhd->e2x1, 0.0);
    Kokkos::deep_copy(mhd->e3x2, 0.0);
    Kokkos::deep_copy(mhd->e1x2, 0.0);
    auto flux = dim == 0 ? mhd->uflx.x1f : mhd->uflx.x2f;
    auto f = Kokkos::create_mirror_view_and_copy(HostMemSpace(), flux);
    const auto bn = Kokkos::create_mirror_view_and_copy(
        HostMemSpace(), dim == 0 ? mhd->b0.x1f : mhd->b0.x2f);
    const int i = dim == 0 ? (sign < 0 ? ind.is : ind.ie) : (ind.is + ind.ie) / 2;
    const int j = dim == 1 ? (sign < 0 ? ind.js : ind.je) : (ind.js + ind.je) / 2;
    const int fi = i + (dim == 0 && sign > 0), fj = j + (dim == 1 && sign > 0);
    for (int m = 0; m < pack->nmb_thispack; ++m) {
      if (pack->pmb->mb_bcs.h_view(m, face) != BoundaryFlag::outflow)
        continue;
      const auto s = pack->pmb->mb_size.h_view(m);
      const Real dx = dim == 0 ? s.dx1 : s.dx2;
      f(m, IDN, ind.ks, fj, fi) = sign * 2 * w(m, IDN, ind.ks, j, i) * dx / pm->dt;
    }
    Kokkos::deep_copy(flux, f);
    mhd->FOFC(&driver, 1);
    Kokkos::deep_copy(f, flux);
    const auto e_t1 = Kokkos::create_mirror_view_and_copy(
        HostMemSpace(), dim == 0 ? mhd->e3x1 : mhd->e1x2);
    const auto e_t2 = Kokkos::create_mirror_view_and_copy(
        HostMemSpace(), dim == 0 ? mhd->e2x1 : mhd->e3x2);
    for (int m = 0; m < pack->nmb_thispack; ++m) {
      if (pack->pmb->mb_bcs.h_view(m, face) != BoundaryFlag::outflow)
        continue;
      ++checked;
      MHDPrim1D qi, qe;
      qi.d = w(m, IDN, ind.ks, j, i);
      qi.e = w(m, IEN, ind.ks, j, i);
      qi.vx = w(m, IVX + dim, ind.ks, j, i);
      qi.vy = w(m, IVX + t1, ind.ks, j, i);
      qi.vz = w(m, IVX + t2, ind.ks, j, i);
      qi.by = b(m, t1, ind.ks, j, i);
      qi.bz = b(m, t2, ind.ks, j, i);
      if (mhd->characteristic_bc.equilibrium_outflow[face] && sign * qi.vx > 0) {
        const int ig = i + (dim == 0 ? sign : 0), jg = j + (dim == 1 ? sign : 0);
        qe.d = w(m, IDN, ind.ks, jg, ig);
        qe.e = w(m, IEN, ind.ks, jg, ig);
        qe.vx = w(m, IVX + dim, ind.ks, jg, ig);
        qe.vy = w(m, IVX + t1, ind.ks, jg, ig);
        qe.vz = w(m, IVX + t2, ind.ks, jg, ig);
        qe.by = b(m, t1, ind.ks, jg, ig);
        qe.bz = b(m, t2, ind.ks, jg, ig);
      } else if (!mhd_boundary::BoundaryState(mhd->characteristic_bc, face,
                                            bn(m, ind.ks, fj, fi),
                                            mhd->peos->eos_data.gamma, qi, qe)) {
        ++errors;
      }
      MHDCons1D expected;
      mhd::SingleStateLLF_MHD(sign < 0 ? qe : qi, sign < 0 ? qi : qe,
                              bn(m, ind.ks, fj, fi), mhd->peos->eos_data, expected);
      const Real want[5] = {expected.d, expected.mx, expected.my, expected.mz,
                            expected.e};
      const int index[5] = {IDN, IM1 + dim, IM1 + t1, IM1 + t2, IEN};
      for (int n = 0; n < 5; ++n)
        if (std::abs(f(m, index[n], ind.ks, fj, fi) - want[n]) > 1e-12)
          ++errors;
      if (std::abs(e_t1(m, ind.ks, fj, fi) - expected.by) > 1e-12 ||
          std::abs(e_t2(m, ind.ks, fj, fi) - expected.bz) > 1e-12)
        ++errors;
    }
    mhd->characteristic_bc.reference[face][4] -= 0.1;
  }
  const auto saved = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->u0);
  for (size_t n = 0; n < u.size(); ++n)
    if (u.data()[n] != saved.data()[n])
      ++errors;
  out << "# fofc_probe checked " << checked << " errors " << errors << '\n';
  if (errors)
    throw std::runtime_error("Characteristic FOFC pipeline test failed");
}

void SaveState(ParameterInput *pin, Mesh *pm) {
  auto *pack = pm->pmb_pack;
  auto *mhd = pack->pmhd;
  const auto u = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->u0);
  const auto b1 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->b0.x1f);
  const auto b2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->b0.x2f);
  const auto b3 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->b0.x3f);
  auto &ind = pm->mb_indcs;
  const Real gm1 = mhd->peos->eos_data.gamma - 1;
  const auto name = pin->GetString("job", "basename") + ".rank" +
                    std::to_string(global_variable::my_rank) + ".dat";
  std::ofstream out(name);
  out << std::setprecision(17) << "# time " << pm->time << '\n'
      << "# x y rho vx vy vz p Bx By Bz divB\n";
  Real max_div = 0, ghost_div = 0;
  Real final_integrals[5] = {};
  for (int m = 0; m < pack->nmb_thispack; ++m) {
    const auto size = pack->pmb->mb_size.h_view(m);
    for (int j = ind.js; j <= ind.je; ++j)
      for (int i = ind.is; i <= ind.ie; ++i) {
        const int k = ind.ks;
        const Real dv = size.dx1 * (pm->two_d ? size.dx2 : 1);
        for (int n = 0; n < 5; ++n)
          final_integrals[n] += dv * u(m, n, k, j, i);
        Real b[3] = {0.5 * (b1(m, k, j, i) + b1(m, k, j, i + 1)),
                     0.5 * (b2(m, k, j, i) + b2(m, k, j + 1, i)),
                     0.5 * (b3(m, k, j, i) + b3(m, k + 1, j, i))};
        Real rho = u(m, IDN, k, j, i), v[3], e = u(m, IEN, k, j, i);
        for (int n = 0; n < 3; ++n) {
          v[n] = u(m, IM1 + n, k, j, i) / rho;
          e -= 0.5 * (rho * v[n] * v[n] + b[n] * b[n]);
        }
        Real div = (b1(m, k, j, i + 1) - b1(m, k, j, i)) / size.dx1;
        if (pm->two_d)
          div += (b2(m, k, j + 1, i) - b2(m, k, j, i)) / size.dx2;
        max_div = std::fmax(max_div, std::abs(div));
        out << CellCenterX(i - ind.is, ind.nx1, size.x1min, size.x1max) << ' '
            << (pm->two_d ? CellCenterX(j - ind.js, ind.nx2, size.x2min, size.x2max) : 0)
            << ' ' << rho;
        for (auto value : v)
          out << ' ' << value;
        out << ' ' << gm1 * e;
        for (auto value : b)
          out << ' ' << value;
        out << ' ' << div << '\n';
      }
    // All ghost cells, including physical corners and block interfaces.
    for (int j = 0; j < (pm->two_d ? ind.nx2 + 2 * ind.ng : 1); ++j)
      for (int i = 0; i < ind.nx1 + 2 * ind.ng; ++i) {
        if (i >= ind.is && i <= ind.ie && j >= ind.js && j <= ind.je)
          continue;
        Real div = (b1(m, ind.ks, j, i + 1) - b1(m, ind.ks, j, i)) / size.dx1;
        if (pm->two_d)
          div += (b2(m, ind.ks, j + 1, i) - b2(m, ind.ks, j, i)) / size.dx2;
        if (!std::isfinite(div))
          throw std::runtime_error("Nonfinite ghost divB");
        ghost_div = std::fmax(ghost_div, std::abs(div));
      }
  }
  const auto transport =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), mhd->characteristic_transport);
  for (int n = 0; n < 5; ++n) {
    out << "# budget " << n << " initial " << initial_integrals[n] << " final "
        << final_integrals[n] << " outward " << transport(0, n) << " residual "
        << final_integrals[n] - initial_integrals[n] + transport(0, n) << '\n';
  }
  out << "# max_divB " << max_div << " ghost_max_divB " << ghost_div << '\n';
  ProbeFOFC(pin, pm, out);
}
}  // namespace

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  auto *pack = pmy_mesh_->pmb_pack;
  auto *mhd = pack->pmhd;
  if (mhd == nullptr || pmy_mesh_->three_d) {
    throw std::runtime_error("boundary_wave requires 1D/2D MHD");
  }
  mhd->cbc_direct = pin->GetOrAddBoolean("problem", "cbc_direct", false);
  mhd->cbc_audit = pin->GetOrAddBoolean("problem", "cbc_audit", false);
  pgen_final_func = SaveState;
  Packet wave{};
  wave.gamma = mhd->peos->eos_data.gamma;
  wave.angle = pin->GetOrAddReal("problem", "angle", 0);
  wave.width = pin->GetOrAddReal("problem", "width", 0.06);
  wave.transverse = pin->GetOrAddReal("problem", "transverse", 0);
  wave.amp = pin->GetOrAddReal("problem", "amp", 1e-5);
  wave.island = pin->GetOrAddBoolean("problem", "island", false);
  wave.island_pressure_fraction =
      pin->GetOrAddReal("problem", "island_pressure_fraction", 1.0);
  wave.pressure_pulse = pin->GetOrAddBoolean("problem", "pressure_pulse", false);
  wave.bn = pin->GetOrAddReal("problem", "bn", 1.0);
  wave.q[0] = 1;
  wave.q[1] = pin->GetOrAddReal("problem", "vflow", 0);
  wave.q[4] = 1;
  wave.q[5] = pin->GetOrAddReal("problem", "bt", 0.7);
  wave.q[6] = pin->GetOrAddReal("problem", "bz", 0.3);
  if (wave.island && wave.pressure_pulse)
    throw std::runtime_error("Island and pressure-pulse fixtures are mutually exclusive");
  if (wave.island &&
      (!std::isfinite(wave.island_pressure_fraction) ||
       wave.island_pressure_fraction < 0 ||
       !(wave.q[4] - 0.5 * wave.island_pressure_fraction * wave.amp * wave.amp *
                         std::exp(-2.0) > 0)))
    throw std::runtime_error(
        "Island pressure fraction must be nonnegative with positive p");
  if (wave.pressure_pulse &&
      (!std::isfinite(wave.amp) || !(wave.q[4] + std::fmin(wave.amp, 0.0) > 0)))
    throw std::runtime_error("Pressure-pulse amplitude must give positive p");
  int mode = pin->GetOrAddInteger("problem", "mode", 6);
  Real speeds[7], r[7][7];
  if (mode < 0 || mode > 6 || wave.width <= 0 || wave.transverse < 0 ||
      !mhd_boundary::Eigensystem(wave.q, wave.bn, wave.gamma, speeds, r)) {
    throw std::runtime_error("Invalid boundary packet parameters");
  }
  for (int n = 0; n < 7; ++n)
    wave.r[n] = r[n][mode];
  auto &cfg = mhd->characteristic_bc;
  cfg.audit_fluxes = true;
  const bool absorbing = pin->GetOrAddBoolean("problem", "absorbing", true);
  const bool pressure_only = pin->GetOrAddBoolean("problem", "pressure_only", false);
  for (int f = 0; f < (pmy_mesh_->two_d ? 4 : 2); ++f) {
    cfg.enabled[f] = absorbing && pmy_mesh_->mesh_bcs[f] == BoundaryFlag::outflow;
    cfg.pressure_only[f] = pressure_only;
    const int equilibrium_face = pin->GetOrAddInteger("problem", "equilibrium_face", 3);
    if (equilibrium_face < 0 || equilibrium_face == f)
      cfg.equilibrium_outflow[f] =
          pin->GetOrAddBoolean("problem", "equilibrium_outflow", false);
    cfg.reference[f][0] = 1;
    cfg.reference[f][1] = wave.q[1] * cos(wave.angle);
    cfg.reference[f][2] = wave.q[1] * sin(wave.angle);
    cfg.reference[f][4] = 1;
    cfg.reference[f][5] =
        wave.island ? 0 : wave.bn * cos(wave.angle) - wave.q[5] * sin(wave.angle);
    cfg.reference[f][6] =
        wave.island ? 0 : wave.bn * sin(wave.angle) + wave.q[5] * cos(wave.angle);
    cfg.reference[f][7] = wave.q[6];
  }
  mhd->ValidateCharacteristicBCs();
  if (restart) {
    StoreInitial(pmy_mesh_);
    return;
  }
  const auto ind = pmy_mesh_->mb_indcs;
  const auto size = pack->pmb->mb_size.d_view;
  const auto b1 = mhd->b0.x1f, b2 = mhd->b0.x2f, b3 = mhd->b0.x3f;
  const auto u = mhd->u0;
  const bool two_d = pmy_mesh_->two_d;
  par_for(
      "packet_faces", DevExeSpace(), 0, pack->nmb_thispack - 1, ind.js, ind.je + 1,
      ind.is, ind.ie + 1, KOKKOS_LAMBDA(int m, int j, int i) {
        const auto s = size(m);
        const Real x = LeftEdgeX(i - ind.is, ind.nx1, s.x1min, s.x1max);
        const Real y = two_d ? LeftEdgeX(j - ind.js, ind.nx2, s.x2min, s.x2max) : 0;
        if (j <= ind.je)
          b1(m, ind.ks, j, i) =
              two_d ? (wave.Az(x, y + s.dx2) - wave.Az(x, y)) / s.dx2 : wave.bn;
        if (i <= ind.ie)
          b2(m, ind.ks, j, i) = -(wave.Az(x + s.dx1, y) - wave.Az(x, y)) / s.dx1;
        if (i <= ind.ie && j <= ind.je) {
          const Real bz =
              wave.q[6] + (wave.island || wave.pressure_pulse ? 0
                                       : wave.amp * wave.r[6] *
                                             wave.Shape(x + 0.5 * s.dx1,
                                                        two_d ? y + 0.5 * s.dx2 : 0));
          b3(m, ind.ks, j, i) = bz;
          b3(m, ind.ks + 1, j, i) = bz;
        }
      });
  par_for(
      "packet_cells", DevExeSpace(), 0, pack->nmb_thispack - 1, ind.js, ind.je, ind.is,
      ind.ie, KOKKOS_LAMBDA(int m, int j, int i) {
        const auto s = size(m);
        const Real x = CellCenterX(i - ind.is, ind.nx1, s.x1min, s.x1max);
        const Real y = two_d ? CellCenterX(j - ind.js, ind.nx2, s.x2min, s.x2max) : 0;
        Real q[7];
        for (int n = 0; n < 7; ++n)
          q[n] = wave.q[n] + (wave.island || wave.pressure_pulse
                                 ? 0
                                 : wave.amp * wave.r[n] * wave.Shape(x, y));
        if (wave.pressure_pulse)
          q[4] += wave.amp * wave.Shape(x, y);
        if (wave.island) {
          const Real r2 = (x * x + y * y) / (wave.width * wave.width);
          q[4] += 0.5 * wave.amp * wave.amp * wave.island_pressure_fraction *
                  (1 - r2) * exp(-r2);
        }
        const Real v[3] = {q[1] * cos(wave.angle) - q[2] * sin(wave.angle),
                           q[1] * sin(wave.angle) + q[2] * cos(wave.angle), q[3]};
        const Real b[3] = {0.5 * (b1(m, ind.ks, j, i) + b1(m, ind.ks, j, i + 1)),
                           0.5 * (b2(m, ind.ks, j, i) + b2(m, ind.ks, j + 1, i)),
                           b3(m, ind.ks, j, i)};
        u(m, IDN, ind.ks, j, i) = q[0];
        Real e = q[4] / (wave.gamma - 1);
        for (int n = 0; n < 3; ++n) {
          u(m, IM1 + n, ind.ks, j, i) = q[0] * v[n];
          e += 0.5 * (q[0] * v[n] * v[n] + b[n] * b[n]);
        }
        u(m, IEN, ind.ks, j, i) = e;
      });
  StoreInitial(pmy_mesh_);
}
