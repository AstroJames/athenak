// Copyright(C) 2026 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the LICENSE file).
#include <cassert>
#include <cmath>
#include <iostream>

#include "utils/reconnection_null.hpp"

int main() {
  int tests = 0;
  for (double scale : {1.e-12, 1.0, 1.e12}) {
    for (double x : {0.0, 0.01, 0.4, 0.999, 1.0})
      for (double y : {0.0, 0.03, 0.6, 1.0}) {
        double bx[4], by[4];
        for (int v = 0; v < 2; ++v)
          for (int u = 0; u < 2; ++u) {
            bx[u + 2 * v] = scale * (v - y);
            by[u + 2 * v] = 2 * scale * (u - x);
          }
        auto roots = reconnection::XPoints(bx, by, 1, 1);
        assert(roots.size() == static_cast<size_t>(x < 1 && y < 1));
        if (!roots.empty()) {
          assert(std::abs(roots[0].u - x) < 1.e-9);
          assert(std::abs(roots[0].v - y) < 1.e-9);
        }
        for (auto &b : by) b = -b;
        assert(reconnection::XPoints(bx, by, 1, 1).empty());  // O point
        auto all = reconnection::Nulls(bx, by, 1, 1);
        assert(all.size() == static_cast<size_t>(x < 1 && y < 1));
        if (!all.empty()) assert(all[0].type == 1);
        ++tests;
      }
  }
  double zero[4] = {0, 0, 0, 0}, sheet[4] = {-1, 1, -1, 1};
  assert(reconnection::XPoints(zero, sheet, 1, 1).empty());
  assert(reconnection::XPoints(zero, zero, 1, 1).empty());
  // Two bilinear intersections: one X and one O; neither can be lost by Newton
  // seeding.
  double bx[4] = {-.2, .8, .8, 1.8}, by[4] = {-.005, -.005, -.005, .995};
  auto r = reconnection::XPoints(bx, by, 1, 1);
  assert(r.size() == 1);
  assert(std::abs(r[0].u + r[0].v - .2) < 1.e-9);
  assert(std::abs(r[0].u * r[0].v - .005) < 1.e-9);
  // A null at a four-cell intersection belongs to precisely one cell.
  int count = 0;
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
      double a[4], b[4];
      for (int v = 0; v < 2; ++v)
        for (int u = 0; u < 2; ++u) {
          a[u + 2 * v] = j + v - 1.;
          b[u + 2 * v] = i + u - 1.;
        }
      count += reconnection::XPoints(a, b, 1, 1).size();
    }
  assert(count == 1);
  std::cout
      << tests
      << " moving/scaled X/O tests + degenerate, double-root and ownership tests PASS\n";
}
