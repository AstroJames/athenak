// Copyright(C) 2026 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the LICENSE file).
#ifndef UTILS_RECONNECTION_NULL_HPP_
#define UTILS_RECONNECTION_NULL_HPP_
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <utility>

// Bilinear, dimensionless-cell interpolant: a + b*u + c*v + d*u*v.
// Corner order: bottom-left, bottom-right, top-left, top-right.
namespace reconnection {
struct Bilinear {
  double a, b, c, d;
  explicit Bilinear(const double q[4])
      : a(q[0]), b(q[1] - q[0]), c(q[2] - q[0]), d(q[3] - q[2] - q[1] + q[0]) {}
  double Eval(double u, double v) const { return a + b * u + c * v + d * u * v; }
};
struct Null {
  double u, v;
  int type;  // -1: hyperbolic X; +1: elliptic O.
};
inline std::vector<Null> Nulls(const double bx[4], const double by[4], double dx,
                               double dy) {
  double scale = 0;
  for (int i = 0; i < 4; ++i)
    scale = std::max(scale, std::max(std::abs(bx[i]), std::abs(by[i])));
  if (!(scale > 0) || !std::isfinite(scale)) return {};
  double f[4], g[4];
  for (int i = 0; i < 4; ++i) {
    f[i] = bx[i] / scale;
    g[i] = by[i] / scale;
  }
  Bilinear F(f), G(g);
  std::vector<Null> result;
  // Try both elimination directions, including roots with a vanishing
  // denominator.
  for (int swap = 0; swap < 2; ++swap) {
    Bilinear P = F, Q = G;
    if (swap) {
      std::swap(P.b, P.c);
      std::swap(Q.b, Q.c);
    }
    double A = P.b * Q.d - Q.b * P.d;
    double B = P.a * Q.d + P.b * Q.c - Q.a * P.d - Q.b * P.c;
    double C = P.a * Q.c - Q.a * P.c;
    double s = std::max({std::abs(A), std::abs(B), std::abs(C)});
    if (s == 0) continue;  // Shared zero curve, not an isolated null.
    A /= s;
    B /= s;
    C /= s;
    const double eps = 128 * std::numeric_limits<double>::epsilon();
    double roots[2];
    int nr = 0;
    if (std::abs(A) < eps) {
      if (std::abs(B) > eps) roots[nr++] = -C / B;
    } else {
      double disc = B * B - 4 * A * C;
      if (disc < -eps * (B * B + std::abs(4 * A * C))) continue;
      double q = -0.5 * (B + std::copysign(std::sqrt(std::max(0.0, disc)), B));
      if (q != 0) {
        roots[nr++] = q / A;
        roots[nr++] = C / q;
      } else {
        roots[nr++] = -B / (2 * A);
      }
    }
    for (int n = 0; n < nr; ++n) {
      double u = roots[n], den1 = P.c + P.d * u, den2 = Q.c + Q.d * u;
      if (std::max(std::abs(den1), std::abs(den2)) < eps) continue;
      double v = std::abs(den1) > std::abs(den2) ? -(P.a + P.b * u) / den1
                                                 : -(Q.a + Q.b * u) / den2;
      if (swap) std::swap(u, v);
      // Half-open cell ownership avoids counting a shared edge/corner twice.
      const double tol = 1.e-10;
      if (std::abs(u) < tol) u = 0;
      if (std::abs(v) < tol) v = 0;
      if (std::abs(u - 1) < tol) u = 1;
      if (std::abs(v - 1) < tol) v = 1;
      if (!(u >= 0 && u < 1 && v >= 0 && v < 1)) continue;
      if (std::max(std::abs(F.Eval(u, v)), std::abs(G.Eval(u, v))) > 1.e-9) continue;
      double fx = (F.b + F.d * v) / dx, fy = (F.c + F.d * u) / dy;
      double gx = (G.b + G.d * v) / dx, gy = (G.c + G.d * u) / dy;
      double det = fx * gy - fy * gx, norm = fx * fx + fy * fy + gx * gx + gy * gy;
      int type = det < -1.e-10 * norm ? -1 : 0;
      if (det > 1.e-10 * norm && 4 * det > (fx + gy) * (fx + gy)) type = 1;
      if (type == 0) continue;  // Degenerate or non-elliptic non-solenoidal zero.
      bool duplicate = false;
      for (auto z : result)
        if (std::hypot(u - z.u, v - z.v) < 1.e-8) duplicate = true;
      if (!duplicate) result.push_back({u, v, type});
    }
  }
  return result;
}
inline std::vector<Null> XPoints(const double bx[4], const double by[4], double dx,
                                 double dy) {
  auto result = Nulls(bx, by, dx, dy);
  result.erase(
      std::remove_if(result.begin(), result.end(), [](Null n) { return n.type != -1; }),
      result.end());
  return result;
}
}  // namespace reconnection
#endif  // UTILS_RECONNECTION_NULL_HPP_
