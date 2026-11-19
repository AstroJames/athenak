#ifndef MHD_CHARACTERISTIC_BOUNDARY_HPP_
#define MHD_CHARACTERISTIC_BOUNDARY_HPP_
// Copyright (C) 2026 James Beattie and the Athena code team.
// Licensed under the 3-clause BSD License (the "LICENSE").
// Local linear characteristic construction for Newtonian ideal-gas MHD.
// The boundary integration uses the evolving interior state for linearization.
#include <cmath>
#include <limits>

#include "athena.hpp"

namespace mhd_boundary {
// q = (rho, v_normal, v_t1, v_t2, pressure, B_t1, B_t2).
// The single CT face-normal magnetic field is an independent fixed argument.
// R contains primitive right eigenvectors as columns. Renormalized fast/slow
// vectors remain complete at B_normal=0 and at coincident sound/Alfven speeds.
KOKKOS_INLINE_FUNCTION
bool Eigensystem(const Real q[7], const Real bn, const Real gamma, Real speed[7],
                 Real r[7][7]) {
  if (!(gamma > 1.0) || !Kokkos::isfinite(gamma) || !Kokkos::isfinite(bn))
    return false;
  for (int i = 0; i < 7; ++i)
    if (!Kokkos::isfinite(q[i]))
      return false;
  if (!(q[0] > 0.0) || !(q[4] > 0.0))
    return false;
  const Real rho = q[0], a2 = gamma * q[4] / rho;
  const Real a = sqrt(a2), sd = sqrt(rho);
  const Real bt = hypot(q[5], q[6]);
  const Real b2 = bt > 0.0 ? q[5] / bt : 1.0;
  const Real b3 = bt > 0.0 ? q[6] / bt : 0.0;
  const Real ca2 = bn * bn / rho, ct2 = bt * bt / rho;
  const Real diff = ca2 + ct2 - a2;
  const Real gap = sqrt(diff * diff + 4.0 * a2 * ct2);
  const Real cf2 = 0.5 * (ca2 + ct2 + a2 + gap);
  const Real cs2 = a2 * ca2 / cf2;
  const Real cf = sqrt(cf2), cs = sqrt(cs2), ca = sqrt(ca2);
  if (!Kokkos::isfinite(cf) || !Kokkos::isfinite(cs))
    return false;
  Real af, as;
  // Evaluate the smaller mixing coefficient from the product identity.
  // Subtracting nearly equal squared speeds creates O(sqrt(epsilon))
  // spurious coupling even for an exactly parallel magnetic field.
  if (gap == 0.0) {
    af = 1.0;
    as = 0.0;
  } else if (a2 >= ca2 + ct2) {
    af = sqrt(0.5 * (1.0 + (a2 - ca2 - ct2) / gap));
    as = a * sqrt(ct2) / (gap * af);
  } else {
    as = sqrt(0.5 * (1.0 + (ca2 + ct2 - a2) / gap));
    af = a * sqrt(ct2) / (gap * as);
  }
  const Real sign = bn < 0.0 ? -1.0 : 1.0;
  for (int i = 0; i < 7; ++i)
    for (int j = 0; j < 7; ++j)
      r[i][j] = 0.0;
  speed[0] = q[1] - cf;
  speed[1] = q[1] - ca;
  speed[2] = q[1] - cs;
  speed[3] = q[1];
  speed[4] = q[1] + cs;
  speed[5] = q[1] + ca;
  speed[6] = q[1] + cf;
  for (int j = 0; j < 7; ++j)
    if (!Kokkos::isfinite(speed[j]))
      return false;
  r[0][3] = 1.0;
  for (int side = 0; side < 2; ++side) {
    const Real s = side == 0 ? -1.0 : 1.0;
    const int f = side == 0 ? 0 : 6;
    const int slow = side == 0 ? 2 : 4;
    const int alf = side == 0 ? 1 : 5;
    r[0][f] = af;
    r[1][f] = s * af * cf / rho;
    r[4][f] = af * a2;
    r[2][f] = -s * as * cs * sign * b2 / rho;
    r[3][f] = -s * as * cs * sign * b3 / rho;
    r[5][f] = as * a * b2 / sd;
    r[6][f] = as * a * b3 / sd;
    r[0][slow] = as;
    r[1][slow] = s * as * cs / rho;
    r[4][slow] = as * a2;
    r[2][slow] = s * af * cf * sign * b2 / rho;
    r[3][slow] = s * af * cf * sign * b3 / rho;
    r[5][slow] = -af * a * b2 / sd;
    r[6][slow] = -af * a * b3 / sd;
    r[2][alf] = s * b3 / rho;
    r[3][alf] = -s * b2 / rho;
    r[5][alf] = -b3 * sign / sd;
    r[6][alf] = b2 * sign / sd;
  }
  return true;
}

// Coordinates of an arbitrary vector in a regularized characteristic basis.
KOKKOS_INLINE_FUNCTION
bool CharacteristicAmplitudes(const Real base[7], const Real r[7][7], const Real value[7],
                              const Real gamma, Real amplitude[7]) {
  // Normalize rows and columns before the pivoted solve, so units do not set
  // the singularity threshold. No inversion of B_normal or eigenvalue gaps.
  const Real rho = base[0], a = sqrt(gamma * base[4] / rho);
  const Real bscale = sqrt(rho) * a;
  const Real scale[7] = {rho, a, a, a, rho * a * a, bscale, bscale};
  Real matrix[7][8], norm[7];
  for (int j = 0; j < 7; ++j) {
    norm[j] = 0.0;
    for (int i = 0; i < 7; ++i)
      norm[j] = fmax(norm[j], fabs(r[i][j] / scale[i]));
    if (!(norm[j] > 0.0) || !Kokkos::isfinite(norm[j]))
      return false;
    for (int i = 0; i < 7; ++i)
      matrix[i][j] = r[i][j] / (scale[i] * norm[j]);
  }
  for (int i = 0; i < 7; ++i)
    matrix[i][7] = value[i] / scale[i];
  const Real tol = 64.0 * std::numeric_limits<Real>::epsilon();
  for (int j = 0; j < 7; ++j) {
    int pivot = j;
    for (int i = j + 1; i < 7; ++i) {
      if (fabs(matrix[i][j]) > fabs(matrix[pivot][j]))
        pivot = i;
    }
    if (!(fabs(matrix[pivot][j]) > tol))
      return false;
    for (int k = j; k < 8; ++k) {
      const Real tmp = matrix[j][k];
      matrix[j][k] = matrix[pivot][k];
      matrix[pivot][k] = tmp;
    }
    const Real divisor = matrix[j][j];
    for (int k = j; k < 8; ++k)
      matrix[j][k] /= divisor;
    for (int i = 0; i < 7; ++i) {
      if (i == j)
        continue;
      const Real factor = matrix[i][j];
      for (int k = j; k < 8; ++k)
        matrix[i][k] -= factor * matrix[j][k];
    }
  }
  for (int j = 0; j < 7; ++j)
    amplitude[j] = matrix[j][7] / norm[j];
  return true;
}

// Prescribe incoming perturbations relative to reference, keep outgoing and
// stationary components from interior. direction is outward +/-1 in the local
// coordinate basis. Zero-speed modes carry no normal information and are
// copied. On failure the output is untouched: the caller must select an
// admissible fallback and account for it. No positivity clipping is hidden in
// this helper.
KOKKOS_INLINE_FUNCTION
bool ExteriorState(const Real interior[7], const Real reference[7], const Real bn,
                   const Real gamma, const int direction, Real exterior[7],
                   const Real *linearization = nullptr) {
  if (direction != -1 && direction != 1)
    return false;
  Real speed[7], r[7][7];
  const Real *base = linearization == nullptr ? reference : linearization;
  if (!Eigensystem(base, bn, gamma, speed, r))
    return false;
  if (!(interior[0] > 0.0) || !(interior[4] > 0.0) || !(reference[0] > 0.0) ||
      !(reference[4] > 0.0))
    return false;
  for (int i = 0; i < 7; ++i)
    if (!Kokkos::isfinite(interior[i]) || !Kokkos::isfinite(reference[i]))
      return false;
  Real delta[7], amplitude[7];
  for (int n = 0; n < 7; ++n)
    delta[n] = interior[n] - reference[n];
  if (!CharacteristicAmplitudes(base, r, delta, gamma, amplitude))
    return false;
  const Real tol = 64.0 * std::numeric_limits<Real>::epsilon();
  Real result[7];
  const Real zero = tol * fmax(fabs(speed[0]), fabs(speed[6]));
  for (int i = 0; i < 7; ++i) {
    result[i] = reference[i];
    for (int j = 0; j < 7; ++j) {
      if (direction * speed[j] >= -zero)
        result[i] += r[i][j] * amplitude[j];
    }
    if (!Kokkos::isfinite(result[i]))
      return false;
  }
  if (!(result[0] > 0.0) || !(result[4] > 0.0))
    return false;
  for (int i = 0; i < 7; ++i)
    exterior[i] = result[i];
  return true;
}

// Incoming material-equilibrium gradients; outgoing gradients remain interior.
// D is the transverse primitive operator with transverse advection removed.
// This models convected equilibria, not arbitrary exterior wave propagation.
KOKKOS_INLINE_FUNCTION
bool EquilibriumGradient(const Real q[7], const Real bn, const Real gamma, const int sign,
                         const Real normal[7], const Real d[7], Real gradient[7]) {
  if (sign * q[1] <= 0)
    return false;  // incoming material requires a reservoir
  Real speed[7], r[7][7], g[7], transverse[7];
  if (!Eigensystem(q, bn, gamma, speed, r) ||
      !CharacteristicAmplitudes(q, r, normal, gamma, g) ||
      !CharacteristicAmplitudes(q, r, d, gamma, transverse))
    return false;
  const Real zero =
      64 * std::numeric_limits<Real>::epsilon() * fmax(fabs(speed[0]), fabs(speed[6]));
  for (int j = 0; j < 7; ++j)
    if (sign * speed[j] < -zero) {
      const Real relative = speed[j] - q[1];
      if (fabs(relative) <= zero)
        return false;
      g[j] = -transverse[j] / relative;
    }
  for (int n = 0; n < 7; ++n) {
    gradient[n] = 0;
    for (int j = 0; j < 7; ++j)
      gradient[n] += r[n][j] * g[j];
    if (!Kokkos::isfinite(gradient[n]))
      return false;
  }
  return true;
}

// Opt-in problem-owned data. Reference order is rho,vx,vy,vz,p,Bx,By,Bz.
// pressure_only retains the interior reference except for the ambient pressure.
// This is a declared pressure outlet model, not a transparent exterior solution.
struct BoundaryConfig {
  bool audit_fluxes = false;  // opt-in cumulative numerical boundary transport
  bool enabled[6] = {};
  bool equilibrium_outflow[6] = {};  // continue incoming material-equilibrium gradients
  bool pressure_only[6] = {};
  Real reference[6][8] = {};
  bool Active() const {
    for (int f = 0; f < 6; ++f)
      if (enabled[f])
        return true;
    return false;
  }
};

KOKKOS_INLINE_FUNCTION
bool BoundaryState(const BoundaryConfig &bc, const int face, const Real bn,
                   const Real gamma, const MHDPrim1D &inside, MHDPrim1D &outside) {
  const int dim = face / 2, t1 = (dim + 1) % 3, t2 = (dim + 2) % 3;
  const int sign = face % 2 == 0 ? -1 : 1;
  const Real qi[7] = {inside.d,  inside.vx, inside.vy, inside.vz, (gamma - 1) * inside.e,
                      inside.by, inside.bz};
  Real ref[7] = {bc.reference[face][0],      bc.reference[face][1 + dim],
                 bc.reference[face][1 + t1], bc.reference[face][1 + t2],
                 bc.reference[face][4],      bc.reference[face][5 + t1],
                 bc.reference[face][5 + t2]};
  if (bc.pressure_only[face]) {
    for (int n = 0; n < 7; ++n)
      if (n != 4)
        ref[n] = qi[n];
  }
  Real qe[7];
  if (!ExteriorState(qi, ref, bn, gamma, sign, qe, qi))
    return false;
  outside.d = qe[0];
  outside.vx = qe[1];
  outside.vy = qe[2];
  outside.vz = qe[3];
  outside.e = qe[4] / (gamma - 1);
  outside.by = qe[5];
  outside.bz = qe[6];
  return true;
}

// Apply the same prescription to high-order and first-order Riemann states.
KOKKOS_INLINE_FUNCTION
void ApplyPair(const BoundaryConfig &bc, const int face, const Real bn, const Real gamma,
               MHDPrim1D &left, MHDPrim1D &right, const DvceArray1D<int> &failures) {
  const MHDPrim1D inside = face % 2 == 0 ? right : left;
  const int sign = face % 2 == 0 ? -1 : 1;
  if (bc.equilibrium_outflow[face] && sign * inside.vx > 0)
    return;
  MHDPrim1D outside = inside;  // explicit zero-gradient fallback, counted below
  if (!BoundaryState(bc, face, bn, gamma, inside, outside)) {
    Kokkos::atomic_increment(&failures(0));
  }
  if (face % 2 == 0)
    left = outside;
  else
    right = outside;
}

KOKKOS_INLINE_FUNCTION
void ApplyReconstructed(const BoundaryConfig &bc, const int face, const Real bn,
                        const Real gamma, const int i, const ScrArray2D<Real> &wl,
                        const ScrArray2D<Real> &wr, const ScrArray2D<Real> &bl,
                        const ScrArray2D<Real> &br, const DvceArray1D<int> &failures) {
  const int dim = face / 2, t1 = (dim + 1) % 3, t2 = (dim + 2) % 3;
  MHDPrim1D left, right;
  left.d = wl(IDN, i);
  left.e = wl(IEN, i);
  right.d = wr(IDN, i);
  right.e = wr(IEN, i);
  left.vx = wl(IVX + dim, i);
  left.vy = wl(IVX + t1, i);
  left.vz = wl(IVX + t2, i);
  right.vx = wr(IVX + dim, i);
  right.vy = wr(IVX + t1, i);
  right.vz = wr(IVX + t2, i);
  left.by = bl(t1, i);
  left.bz = bl(t2, i);
  right.by = br(t1, i);
  right.bz = br(t2, i);
  ApplyPair(bc, face, bn, gamma, left, right, failures);
  const auto w = face % 2 == 0 ? wl : wr;
  const auto b = face % 2 == 0 ? bl : br;
  const auto q = face % 2 == 0 ? left : right;
  w(IDN, i) = q.d;
  w(IEN, i) = q.e;
  w(IVX + dim, i) = q.vx;
  w(IVX + t1, i) = q.vy;
  w(IVX + t2, i) = q.vz;
  b(t1, i) = q.by;
  b(t2, i) = q.bz;
}
}  // namespace mhd_boundary
#endif  // MHD_CHARACTERISTIC_BOUNDARY_HPP_
