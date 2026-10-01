#ifndef OUTPUTS_PLANAR_HPP_
#define OUTPUTS_PLANAR_HPP_
//========================================================================================
// AthenaK astrophysical plasma code
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file planar.hpp
//! \brief Shared planar reductions and table output, extracted from KHI diagnostics.

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "outputs.hpp"
#include "parameter_input.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace planar {
// Uniform Cartesian planes; optional lower/upper x halves retain the KHI convention.
class Reduction {
 public:
  Reduction(Mesh *pm, int first_axis, int last_axis, bool split_x)
      : first_(first_axis), last_(last_axis), halves_(split_x ? 2 : 1) {
    if (!pm->three_d || pm->multilevel) {
      std::cerr << "Planar diagnostics require a uniform, non-AMR 3-D mesh.\n";
      std::exit(EXIT_FAILURE);
    }
    cells[0] = pm->mesh_indcs.nx1;
    cells[1] = pm->mesh_indcs.nx2;
    cells[2] = pm->mesh_indcs.nx3;
    lower[0] = pm->mesh_size.x1min;
    lower[1] = pm->mesh_size.x2min;
    lower[2] = pm->mesh_size.x3min;
    Real upper[] = {pm->mesh_size.x1max, pm->mesh_size.x2max, pm->mesh_size.x3max};
    nplanes_ = 0;
    for (int a = 0; a < 3; ++a) {
      offset_[a] = nplanes_;
      if (a >= first_ && a <= last_) nplanes_ += cells[a];
      spacing[a] = (upper[a]-lower[a])/cells[a];
    }
  }

  // cell() supplies densities, with q[0]=1; only compact plane integrals reach MPI.
  template<int N, typename Cell>
  void Sum(Mesh *pm, Cell cell) {
    static_assert(N <= NREDUCTION_VARIABLES, "Too many planar reduction variables");
    nvar_ = N;
    auto *pack = pm->pmb_pack;
    auto size = pack->pmb->mb_size;
    auto idx = pm->mb_indcs;
    int nx = idx.nx1, ny = idx.nx2, nz = idx.nx3;
    Kokkos::Array<int, 3> local_offset{}, global_offset{};
    int local_planes = 0;
    for (int a = 0; a < 3; ++a) {
      local_offset[a] = local_planes;
      global_offset[a] = offset_[a];
      if (a >= first_ && a <= last_) local_planes += (a == 0 ? nx : (a == 1 ? ny : nz));
    }
    int np = nplanes_, halves = halves_, first = first_, last = last_, gx = cells[0];
    Real x0 = lower[0], y0 = lower[1], z0 = lower[2];
    Real dx = spacing[0], dy = spacing[1], dz = spacing[2];
    DvceArray2D<Real> sums("plane_sums", halves*np, N);
    Kokkos::deep_copy(sums, 0.0);
    // Original KHI cooperative block-plane reduction, with configurable axes/regions.
    using Policy = Kokkos::TeamPolicy<DevExeSpace>;
    Kokkos::parallel_for("diagnostic_planes",
        Policy(pack->nmb_thispack*local_planes*halves, Kokkos::AUTO),
    KOKKOS_LAMBDA(const Policy::member_type &team) {
      int task = team.league_rank();
      int half = task%halves, p = (task/halves)%local_planes;
      int m = task/(halves*local_planes), axis = first;
      for (int a = first+1; a <= last; ++a) if (p >= local_offset[a]) axis = a;
      int plane = p-local_offset[axis];
      int count = (axis == 0) ? ny*nz : ((axis == 1) ? nx*nz : nx*ny);
      int ox = static_cast<int>((size.d_view(m).x1min-x0)/dx+0.5);
      int oy = static_cast<int>((size.d_view(m).x2min-y0)/dy+0.5);
      int oz = static_cast<int>((size.d_view(m).x3min-z0)/dz+0.5);
      array_sum::GlobalSum sum;
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, count),
      [=](const int c, array_sum::GlobalSum &total) {
        int i = (axis == 0) ? plane : c%nx;
        int j = (axis == 1) ? plane : ((axis == 0) ? c%ny : c/nx);
        int k = (axis == 2) ? plane : ((axis == 0) ? c/ny : c/nx);
        if (halves == 2 && (ox+i < gx/2 ? 0 : 1) != half) return;
        array_sum::GlobalSum values;
        cell(m, idx.ks+k, idx.js+j, idx.is+i, oz+k, values.the_array);
        for (int n = 0; n < N; ++n) values.the_array[n] *= dx*dy*dz;
        total += values;
      }, Kokkos::Sum<array_sum::GlobalSum>(sum));
      Kokkos::single(Kokkos::PerTeam(team), [=]() {
        int row = half*np + global_offset[axis] + plane +
                  ((axis == 0) ? ox : ((axis == 1) ? oy : oz));
        for (int n = 0; n < N; ++n) Kokkos::atomic_add(&sums(row,n), sum.the_array[n]);
      });
    });
    auto host = Kokkos::create_mirror_view_and_copy(HostMemSpace(), sums);
    sums_.resize(halves*np*N);
    for (int row = 0; row < halves*np; ++row) {
      for (int n = 0; n < N; ++n) sums_[row*N+n] = host(row,n);
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, sums_.data(), static_cast<int>(sums_.size()),
                  MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  }

  // region 0 combines all halves; 1/2 select lower/upper x when split_x is enabled.
  std::vector<Real> Plane(int region, int axis, int bin) const {
    std::vector<Real> q(nvar_, 0.0);
    for (int h = 0; h < halves_; ++h) {
      if (region != 0 && region != h+1) continue;
      int row = h*nplanes_+offset_[axis]+bin;
      for (int n = 0; n < nvar_; ++n) q[n] += sums_[row*nvar_+n];
    }
    if (q[0] > 0.0) for (int n = 1; n < nvar_; ++n) q[n] /= q[0];
    return q;
  }

  int cells[3];
  Real lower[3], spacing[3];

 private:
  int first_, last_, halves_, offset_[3], nplanes_, nvar_ = 0;
  std::vector<Real> sums_;
};

// Shared KHI/CGM profile naming, precision, metadata and failure handling.
template<typename WriteRows>
void WriteTable(Mesh *pm, const OutputParameters &op, const std::string &header,
                const std::string &columns, WriteRows write_rows) {
  if (global_variable::my_rank != 0) return;
  std::ostringstream number;
  number << std::setw(5) << std::setfill('0') << op.file_number;
  std::string name = op.file_basename+"."+op.file_type+"."+number.str()+".tab";
  std::ofstream out(name);
  out << header << std::scientific << std::setprecision(17)
      << "# time=" << pm->time << " cycle=" << pm->ncycle << '\n'
      << "# " << columns << '\n';
  write_rows(out);
  out.close();
  if (!out) {
    std::cerr << "Failed to write planar profiles: " << name << '\n';
    std::exit(EXIT_FAILURE);
  }
}

inline void Advance(Mesh *pm, ParameterInput *pin, OutputParameters &op) {
  ++op.file_number;
  op.last_time = op.last_time < 0 ? pm->time : op.last_time+op.dt;
  pin->SetInteger(op.block_name, "file_number", op.file_number);
  pin->SetReal(op.block_name, "last_time", op.last_time);
}
}  // namespace planar
#endif  // OUTPUTS_PLANAR_HPP_
