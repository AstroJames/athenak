// Copyright(C) 2026 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the LICENSE file).
#ifndef UTILS_RECONNECTION_NULL_HPP_
#define UTILS_RECONNECTION_NULL_HPP_
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include <utility>

// Bilinear, dimensionless-cell interpolant: a + b*u + c*v + d*u*v.
// Corner order: bottom-left, bottom-right, top-left, top-right.
namespace reconnection {
// Candidates are (x, y, |Jz|, distance from the previous site), already
// restricted to the sheet strip. Uniform eta makes the largest current the
// largest non-ideal reconnection electric field in that strip. Resolve
// roundoff ties by proximity, then coordinates, independently of MPI ordering.
inline size_t DominantX(const std::vector<std::array<double, 4>> &points) {
  if (points.empty()) return points.size();
  double peak = 0;
  for (const auto &p : points) peak = std::max(peak, p[2]);
  const double tol = 64 * std::numeric_limits<double>::epsilon() * peak;
  size_t best = points.size();
  for (size_t n = 0; n < points.size(); ++n) {
    if (points[n][2] < peak - tol) continue;
    if (best == points.size() || points[n][3] < points[best][3] ||
        (points[n][3] == points[best][3] && points[n] < points[best])) best = n;
  }
  return best;
}

struct MainXMemory {
  double challenger_x = 0, challenger_lab_y = 0, challenger_since = -1;
};

// Retain the established reconnection site through brief remote current peaks.
// Follow the closest local X by default. A clearly stronger replacement must
// persist before handover; unrelated peaks do not reset a pending candidate.
// Returns points.size() while a lost main site
// has no confirmed replacement. All positions in memory are laboratory ones.
inline size_t MainX(const std::vector<std::array<double, 4>> &points,
                   bool acquired, double offset, double time, double radius,
                   double confirmation_time, double advantage, MainXMemory &memory) {
  const size_t global = DominantX(points);
  if (points.empty() || !acquired) {
    memory.challenger_since = -1;
    return global;
  }
  size_t near = points.size(), challenger = global;
  for (size_t n = 0; n < points.size(); ++n)
    if (points[n][3] <= radius &&
        (near == points.size() || points[n][3] < points[near][3] ||
         (points[n][3] == points[near][3] && points[n] < points[near]))) near = n;
  // Follow a pending candidate region through unrelated peak swaps. Resetting
  // its timer whenever a different X briefly becomes strongest can prevent a
  // persistently stronger main site from ever reclaiming the frame.
  if (memory.challenger_since >= 0) {
    std::vector<std::array<double, 4>> pending;
    std::vector<size_t> indices;
    for (size_t n = 0; n < points.size(); ++n)
      if (std::hypot(points[n][0]-memory.challenger_x,
                     points[n][1]+offset-memory.challenger_lab_y) <= radius) {
        pending.push_back(points[n]); indices.push_back(n);
      }
    if (!pending.empty()) {
      const size_t continuing = indices[DominantX(pending)];
      if (near == points.size() ||
          points[continuing][2] > (1+advantage)*points[near][2]) challenger = continuing;
      else memory.challenger_since = -1;
    } else memory.challenger_since = -1;
  }
  if (near != points.size() && points[challenger][2] <= (1+advantage)*points[near][2]) {
    memory.challenger_since = -1;
    return near;
  }
  const double x = points[challenger][0], lab_y = points[challenger][1]+offset;
  if (memory.challenger_since < 0 ||
      std::hypot(x-memory.challenger_x, lab_y-memory.challenger_lab_y) > radius)
    memory.challenger_since = time;
  memory.challenger_x = x;
  memory.challenger_lab_y = lab_y;
  if (time-memory.challenger_since >= confirmation_time) {
    memory.challenger_since = -1;
    return challenger;
  }
  return near;
}

// Limit frame acceleration in physical time, independently of candidate jumps
// and the number of solver steps between controller updates. During ambiguous
// identity intervals the inertial frame coasts at its existing velocity.
inline double FrameVelocity(double velocity, double target, double elapsed,
                            double filter_time, double acceleration_limit,
                            bool settled) {
  if (!settled || elapsed <= 0) return velocity;
  const double change = -std::expm1(-elapsed/filter_time)*(target-velocity);
  return velocity + std::clamp(change, -acceleration_limit*elapsed,
                                       acceleration_limit*elapsed);
}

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
