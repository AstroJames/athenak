// Copyright (C) 2026 James Beattie and the Athena code team.
// Licensed under the 3-clause BSD License (the "LICENSE").
// Standalone Kokkos test: eigenvectors checked against the independent
// primitive PDE Jacobian, then characteristic transmission at both face
// orientations.
#include <cstdio>
#include <limits>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "mhd/characteristic_boundary.hpp"
#include "mhd/rsolvers/hlld_mhd.hpp"

// Actual Riemann kernel, independent parity and stationary-contact identities.
// A 180-degree rotation swaps L/R and negates x/y components. At zero normal
// velocity and equal rho/p, the symmetric tangential jumps have mass flux zero
// and transverse momentum flux |Bn| sqrt(rho) delta_v, from rotational waves.
int CheckHLLDFluxSymmetry() {
  constexpr int states = 3 * 3 * 3 * 9 * 5, count = 2 * states;
  DvceArray4D<Real> bn("bn", count, 1, 1, 1);
  DvceArray4D<Real> ey("ey", count, 1, 1, 1), ez("ez", count, 1, 1, 1);
  DvceArray5D<Real> flux("flux", count, 5, 1, 1, 1);
  EOS_Data eos{};
  eos.is_ideal = true;
  eos.gamma = 5.0 / 3.0;
  RegionIndcs ind{};
  DualArray1D<RegionSize> size("size", count);
  CoordData coord{};
  const int scratch = 2 * ScrArray2D<Real>::shmem_size(5, 1) +
                      2 * ScrArray2D<Real>::shmem_size(3, 1);
  auto policy = Kokkos::TeamPolicy<>(count, Kokkos::AUTO)
                    .set_scratch_size(0, Kokkos::PerTeam(scratch));
  Kokkos::parallel_for(
      "hlld_flux_symmetry", policy, KOKKOS_LAMBDA(const TeamMember_t &member) {
        const int c = member.league_rank();
        int id = c / 2;
        const Real sign = c % 2 == 0 ? 1 : -1;
        const Real scales[3] = {1e-10, 1, 1e10};
        const Real rho = scales[id % 3];
        id /= 3;
        const Real p = scales[id % 3], a = sqrt(eos.gamma * p / rho);
        id /= 3;
        const Real profiles[3] = {0, .002, 1};
        const Real bt = profiles[id % 3] * sqrt(p);
        const Real bz = id % 3 == 0 ? 0 : .2 * sqrt(p);
        const Real delta_v = id % 3 == 2 ? .2 * a : 0;
        id /= 3;
        // Include both sides of the former weak-Bn cutoff and c_A = sound speed.
        const Real normals[9] = {0, 1e-12, -1e-12, .01, -.01, .015, -.015,
                                  1.2909944487358056, -1.2909944487358056};
        const Real normal_b = sign * normals[id % 9] * sqrt(p);
        id /= 9;
        const Real normal_v[5] = {-100, -1e-14, 0, 1e-14, 100};
        const Real vn = sign * normal_v[id % 5] * a;
        ScrArray2D<Real> wl(member.team_scratch(0), 5, 1);
        ScrArray2D<Real> wr(member.team_scratch(0), 5, 1);
        ScrArray2D<Real> bl(member.team_scratch(0), 3, 1);
        ScrArray2D<Real> br(member.team_scratch(0), 3, 1);
        Kokkos::single(Kokkos::PerTeam(member), [&]() {
          bn(c, 0, 0, 0) = normal_b;
          for (int n = 0; n < 5; ++n)
            wl(n, 0) = wr(n, 0) = 0;
          for (int n = 0; n < 3; ++n)
            bl(n, 0) = br(n, 0) = 0;
          wl(IDN, 0) = wr(IDN, 0) = rho;
          wl(IEN, 0) = wr(IEN, 0) = p / (eos.gamma - 1);
          wl(IVX, 0) = wr(IVX, 0) = vn;
          wl(IVY, 0) = .5 * a * sign + delta_v;
          wr(IVY, 0) = .5 * a * sign - delta_v;
          bl(IBY, 0) = bt;
          br(IBY, 0) = -bt;
          bl(IBZ, 0) = br(IBZ, 0) = bz;
        });
        member.team_barrier();
        mhd::HLLD(member, eos, ind, size, coord, c, 0, 0, 0, 0, IVX, wl, wr,
                  bl, br, bn, flux, ey, ez);
      });
  auto f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), flux);
  auto eyh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ey);
  auto ezh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ez);
  auto bnh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bn);
  int errors = 0;
  for (int c = 0; c < states; ++c) {
    int id = c;
    const Real values[3] = {1e-10, 1, 1e10};
    const Real rho = values[id % 3];
    id /= 3;
    const Real p = values[id % 3], a = sqrt(eos.gamma * p / rho);
    id /= 3;
    const Real delta_v = id % 3 == 2 ? .2 * a : 0;
    id /= 3 * 9;
    const bool stationary = id % 5 == 2;
    const Real scale[7] = {rho * a, p, p, p, p * a, sqrt(p) * a, sqrt(p) * a};
    // Flux parities: rho, mx, my, mz, energy, -F(By), F(Bz).
    const Real parity[7] = {-1, 1, 1, -1, -1, 1, -1};
    for (int n = 0; n < 7; ++n) {
      const Real left = n < 5 ? f(2 * c, n, 0, 0, 0)
                             : (n == 5 ? eyh(2 * c, 0, 0, 0) : ezh(2 * c, 0, 0, 0));
      const Real right = n < 5 ? f(2 * c + 1, n, 0, 0, 0)
                              : (n == 5 ? eyh(2 * c + 1, 0, 0, 0)
                                        : ezh(2 * c + 1, 0, 0, 0));
      if (!std::isfinite(left) || !std::isfinite(right) ||
          std::abs(left - parity[n] * right) >
              128 * std::numeric_limits<Real>::epsilon() *
                  (scale[n] + std::fmax(std::abs(left), std::abs(right))))
        ++errors;
    }
    if (stationary) {
      const Real expected = std::abs(bnh(2 * c, 0, 0, 0)) * sqrt(rho) * delta_v;
      for (int orientation = 0; orientation < 2; ++orientation) {
        const int index = 2 * c + orientation;
        // Exact zero matters: a roundoff residual selects a one-sided CT donor.
        if (f(index, IDN, 0, 0, 0) != 0)
          ++errors;
        if (std::abs(f(index, IVY, 0, 0, 0) - expected) >
            128 * std::numeric_limits<Real>::epsilon() * (p + expected))
          ++errors;
      }
    }
  }
  std::printf("%d HLLD mirrored states, finite/parity/contact fluxes: %d errors\n",
              states, errors);
  return errors;
}

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int errors = 0;
  constexpr int cases = 3 * 3 * 7 * 3 * 5;
  Kokkos::parallel_reduce(
      "characteristic_boundary", cases,
      KOKKOS_LAMBDA(const int number, int &bad) {
        int id = number;
        const Real densities[3] = {0.01, 1.0, 100.0};
        const Real pressures[3] = {0.01, 1.0, 100.0};
        const Real velocities[5] = {0.0, -0.4, 0.4, -5.0, 5.0};
        const Real gamma = 5.0 / 3.0;
        Real q[7] = {};
        q[0] = densities[id % 3];
        id /= 3;
        q[4] = pressures[id % 3];
        id /= 3;
        const Real normals[7] = {
            0.0, 1e-12, -1e-12, 1.0, -1.0, sqrt(gamma * q[4]), -sqrt(gamma * q[4])};
        const Real bn = normals[id % 7];
        id /= 7;
        const Real tangent[3] = {0.0, 1e-12, 1.0};
        q[5] = 0.7 * tangent[id % 3];
        q[6] = -0.3 * tangent[id % 3];
        id /= 3;
        q[1] = velocities[id % 5];
        q[2] = 0.23;
        q[3] = -0.31;
        Real speed[7], r[7][7];
        if (!mhd_boundary::Eigensystem(q, bn, gamma, speed, r)) {
          ++bad;
          return;
        }
        // Independently form A in q_t + A q_x = 0, with fixed normal field.
        Real a[7][7] = {};
        for (int i = 0; i < 7; ++i)
          a[i][i] = q[1];
        a[0][1] = q[0];
        a[1][4] = 1.0 / q[0];
        a[1][5] = q[5] / q[0];
        a[1][6] = q[6] / q[0];
        a[2][5] = -bn / q[0];
        a[3][6] = -bn / q[0];
        a[4][1] = gamma * q[4];
        a[5][1] = q[5];
        a[5][2] = -bn;
        a[6][1] = q[6];
        a[6][3] = -bn;
        const Real eps = std::numeric_limits<Real>::epsilon();
        for (int j = 0; j < 7; ++j)
          for (int i = 0; i < 7; ++i) {
            Real ar = 0.0, scale = 1.0;
            for (int k = 0; k < 7; ++k) {
              ar += a[i][k] * r[k][j];
              scale += fabs(a[i][k] * r[k][j]);
            }
            if (fabs(ar - speed[j] * r[i][j]) > 4096 * eps * scale)
              ++bad;
          }
        const Real tiny = 1e-5 * q[0];
        const Real zero = 64 * eps * fmax(fabs(speed[0]), fabs(speed[6]));
        for (int side = -1; side <= 1; side += 2) {
          // Individual and mixed families, including the degenerate subspace.
          for (int mode = 0; mode < 8; ++mode) {
            Real inside[7], result[7], expected[7];
            for (int i = 0; i < 7; ++i) {
              inside[i] = expected[i] = q[i];
              for (int j = 0; j < 7; ++j) {
                const Real amp =
                    mode == 7 ? tiny * (j + 1) / 7.0 : (mode == j ? tiny : 0.0);
                inside[i] += amp * r[i][j];
                if (side * speed[j] >= -zero)
                  expected[i] += amp * r[i][j];
              }
            }
            if (!mhd_boundary::ExteriorState(inside, q, bn, gamma, side, result)) {
              ++bad;
              continue;
            }
            for (int i = 0; i < 7; ++i) {
              if (fabs(result[i] - expected[i]) > 8192 * eps * (1.0 + fabs(expected[i])))
                ++bad;
            }
          }
        }
        Real invalid[7], output[7];
        for (int i = 0; i < 7; ++i) {
          invalid[i] = q[i];
          output[i] = -123.0;
        }
        invalid[4] = -1.0;
        if (mhd_boundary::ExteriorState(invalid, q, bn, gamma, 1, output))
          ++bad;
        if (mhd_boundary::ExteriorState(q, q, bn, gamma, 0, output))
          ++bad;
        for (int i = 0; i < 7; ++i)
          if (output[i] != -123.0)
            ++bad;
      },
      errors);
  int integration_errors = 0;
  {
    DvceArray1D<int> failures("boundary_test_counts", 2);
    Kokkos::parallel_reduce(
        "current_flow_and_pair", 8,
        KOKKOS_LAMBDA(int c, int &bad) {
          const int face = c / 2, dim = face / 2, t1 = (dim + 1) % 3, t2 = (dim + 2) % 3;
          const int sign = face % 2 == 0 ? -1 : 1;
          const bool outgoing = c % 2 == 0;
          const Real gamma = 5.0 / 3.0, bn = 0.3;
          mhd_boundary::BoundaryConfig cfg;
          cfg.enabled[face] = true;
          Real ref[8] = {0.9, 0, 0, 0, 1.1, 0.2, 0.3, 0.4};
          for (int n = 0; n < 8; ++n)
            cfg.reference[face][n] = ref[n];
          MHDPrim1D inside, outside;
          inside.d = 1;
          inside.e = 1 / (gamma - 1);
          inside.vx = (outgoing ? 1 : -1) * sign * 4;
          inside.vy = 0.2;
          inside.vz = -0.1;
          inside.by = 0.4;
          inside.bz = 0.5;
          if (!mhd_boundary::BoundaryState(cfg, face, bn, gamma, inside, outside))
            ++bad;
          // The zero-flow reference MUST NOT determine the wave signs: all
          // characteristics leave/enter for the evolving +/-4 interior flow.
          const Real got[7] = {outside.d, outside.vx, outside.vy, outside.vz,
                               outside.e, outside.by, outside.bz};
          const Real expected[7] = {outgoing ? inside.d : ref[0],
                                    outgoing ? inside.vx : ref[1 + dim],
                                    outgoing ? inside.vy : ref[1 + t1],
                                    outgoing ? inside.vz : ref[1 + t2],
                                    outgoing ? inside.e : ref[4] / (gamma - 1),
                                    outgoing ? inside.by : ref[5 + t1],
                                    outgoing ? inside.bz : ref[5 + t2]};
          for (int n = 0; n < 7; ++n)
            if (fabs(got[n] - expected[n]) > 1e-12)
              ++bad;
          MHDPrim1D left = inside, right = inside;
          mhd_boundary::ApplyPair(cfg, face, bn, gamma, left, right, failures);
          const auto ext = face % 2 == 0 ? left : right;
          const auto in = face % 2 == 0 ? right : left;
          if (fabs(ext.vx - outside.vx) > 1e-12 || in.vx != inside.vx ||
              in.d != inside.d || in.e != inside.e || in.by != inside.by)
            ++bad;
          cfg.reference[face][4] = -1;
          left = right = inside;
          mhd_boundary::ApplyPair(cfg, face, bn, gamma, left, right, failures);
          if (left.e != inside.e || right.e != inside.e || left.vx != inside.vx ||
              right.vx != inside.vx)
            ++bad;
        },
        integration_errors);
    const auto count = Kokkos::create_mirror_view_and_copy(HostMemSpace(), failures);
    if (count(0) != 8)
      ++integration_errors;
  }
  errors += integration_errors;
  int equilibrium_errors = 0;
  constexpr int equilibrium_cases = 5 * 5 * 5 * 2;
  Kokkos::parallel_reduce(
      "convected_island_gradients", equilibrium_cases,
      KOKKOS_LAMBDA(int number, int &bad) {
        int id = number;
        const Real positions[5] = {-0.15, -0.07, 0.0, 0.09, 0.18};
        const Real transverse_positions[5] = {-0.13, -0.04, 0.0, 0.06, 0.16};
        const Real velocities[5] = {0.05, 0.2, 0.5, 1.5, 4.0};
        const Real x = positions[id % 5];
        id /= 5;
        const Real y = transverse_positions[id % 5];
        id /= 5;
        const Real velocity = velocities[id % 5];
        id /= 5;
        const int sign = id == 0 ? -1 : 1;
        const Real gamma = 5.0 / 3.0, width = 0.08, amp = 0.8;
        const Real a2 = width * width, radius2 = (x * x + y * y) / a2;
        const Real az = amp * width * exp(-0.5 * radius2);
        const Real bn = -y * az / a2, bt = x * az / a2;
        const Real pressure = 1 + 0.5 * amp * amp * (1 - radius2) * exp(-radius2);
        Real q[7] = {1, sign * velocity, 0, 0, pressure, bt, 0.2};
        // Independent derivatives of the analytic, force-balanced island.
        // The y=0 rows explicitly exercise B_normal=0 away from its centre.
        const Real dpdx = -amp * amp * x / a2 * (2 - radius2) * exp(-radius2);
        const Real dpdy = -amp * amp * y / a2 * (2 - radius2) * exp(-radius2);
        const Real dbtdx = az / a2 * (1 - x * x / a2);
        const Real dbndy = -az / a2 * (1 - y * y / a2);
        const Real exact[7] = {0, 0, 0, 0, dpdx, dbtdx, 0};
        const Real transverse[7] = {0, -bt * dbndy, dpdy + bn * dbndy, 0, 0, 0, 0};
        const Real eps = std::numeric_limits<Real>::epsilon();
        const Real tol = 16384 * eps;
        // Check the nonzero rows of (A-v_normal I) dq/dn + D = 0 directly,
        // without the production eigenvectors or characteristic projection.
        if (fabs(dpdx + bt * dbtdx + transverse[1]) >
                tol * (1 + fabs(dpdx) + fabs(bt * dbtdx)) ||
            fabs(-bn * dbtdx + transverse[2]) >
                tol * (1 + fabs(bn * dbtdx) + fabs(transverse[2])))
          ++bad;
        Real actual[7];
        if (!mhd_boundary::EquilibriumGradient(q, bn, gamma, sign, exact, transverse,
                                               actual)) {
          ++bad;
          return;
        }
        for (int n = 0; n < 7; ++n)
          if (fabs(actual[n] - exact[n]) > tol * (1 + fabs(exact[n])))
            ++bad;

        // Pollute both incoming and outgoing normal gradients. Only the
        // incoming part must be repaired; a function that simply returns the
        // input or restores the whole equilibrium fails this test.
        Real speed[7], r[7][7], supplied[7], expected[7];
        if (!mhd_boundary::Eigensystem(q, bn, gamma, speed, r)) {
          ++bad;
          return;
        }
        for (int n = 0; n < 7; ++n) {
          supplied[n] = expected[n] = exact[n];
          for (int mode = 0; mode < 7; ++mode) {
            const Real delta = 0.03 * (mode + 1) * r[n][mode];
            supplied[n] += delta;
            if (sign * speed[mode] >= 0)
              expected[n] += delta;
          }
        }
        if (!mhd_boundary::EquilibriumGradient(q, bn, gamma, sign, supplied, transverse,
                                               actual)) {
          ++bad;
          return;
        }
        for (int n = 0; n < 7; ++n)
          if (fabs(actual[n] - expected[n]) > tol * (1 + fabs(expected[n])))
            ++bad;

        // The model has no prescribed material reservoir at a backflow face.
        // Rejection must be explicit and leave the caller's output untouched.
        for (int n = 0; n < 7; ++n)
          actual[n] = -123;
        q[1] = -sign * velocity;
        if (mhd_boundary::EquilibriumGradient(q, bn, gamma, sign, supplied, transverse,
                                              actual))
          ++bad;
        q[1] = 0;
        if (mhd_boundary::EquilibriumGradient(q, bn, gamma, sign, supplied, transverse,
                                              actual))
          ++bad;
        for (int n = 0; n < 7; ++n)
          if (actual[n] != -123)
            ++bad;
      },
      equilibrium_errors);
  errors += equilibrium_errors;
  errors += CheckHLLDFluxSymmetry();
  Kokkos::finalize();
  std::printf("%d states, Jacobian eigenpairs and %d oriented projections: %d errors\n",
              cases, cases * 16, errors);
  std::printf("Current-flow classification, rotated pairs, counted fallback: %d errors\n",
              integration_errors);
  std::printf("%d convected-island states, gradient repair and backflow: %d errors\n",
              equilibrium_cases, equilibrium_errors);
  return errors == 0 ? 0 : 1;
}
