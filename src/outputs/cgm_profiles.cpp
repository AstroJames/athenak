//========================================================================================
// AthenaK astrophysical plasma code
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cgm_profiles.cpp
//! \brief Signed-z CGM profiles using the shared KHI planar-output infrastructure.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "planar.hpp"

CgmProfilesOutput::CgmProfilesOutput(ParameterInput *pin, Mesh *pm, OutputParameters op)
    : BaseTypeOutput(pin, pm, op) {
  auto *pack = pm->pmb_pack;
  bool hydro = pack->phydro != nullptr, mhd = pack->pmhd != nullptr;
  if (hydro == mhd || !pm->three_d || pm->multilevel ||
      pack->pcoord->is_special_relativistic || pack->pcoord->is_general_relativistic ||
      pack->pcoord->is_dynamical_relativistic) {
    std::cerr << "CGM profiles require uniform 3-D Newtonian hydro or MHD.\n";
    std::exit(EXIT_FAILURE);
  }
  auto eos = hydro ? pack->phydro->peos->eos_data : pack->pmhd->peos->eos_data;
  if (!eos.is_ideal) {
    std::cerr << "CGM profiles require an ideal-gas EOS.\n";
    std::exit(EXIT_FAILURE);
  }
}

void CgmProfilesOutput::LoadOutputData(Mesh *pm) {
  auto *pack = pm->pmb_pack;
  const bool is_mhd = pack->pmhd != nullptr;
  auto w = is_mhd ? pack->pmhd->w0 : pack->phydro->w0;
  DvceArray5D<Real> b;
  if (is_mhd) b = pack->pmhd->bcc0;
  auto eos = is_mhd ? pack->pmhd->peos->eos_data : pack->phydro->peos->eos_data;
  const Real gm1 = eos.gamma-1.0;
  planar::Reduction planes(pm, 2, 2, false);
  // First MPI-global pass: volume-weighted means of each velocity/B component.
  planes.Sum<7>(pm, KOKKOS_LAMBDA(int m, int k, int j, int i, int, Real *q) {
    q[0] = 1.0;
    for (int a = 0; a < 3; ++a) {
      q[1+a] = w(m,IVX+a,k,j,i);
      q[4+a] = is_mhd ? b(m,a,k,j,i) : 0.0;
    }
  });
  DualArray2D<Real> means("cgm_profile_means", planes.cells[2], 6);
  Kokkos::Array<Real, 6> box_mean{};
  Real volume = 0.0;
  for (int k = 0; k < planes.cells[2]; ++k) {
    auto q = planes.Plane(0, 2, k);
    volume += q[0];
    for (int a = 0; a < 6; ++a) {
      means.h_view(k,a) = q[1+a];
      box_mean[a] += q[0]*q[1+a];
    }
  }
  for (int a = 0; a < 6; ++a) box_mean[a] /= volume;
  means.modify_host();
  means.sync_device();
  auto mean = means.d_view;
  Real dx = planes.spacing[0], dy = planes.spacing[1], dz = planes.spacing[2];
  // Second pass: direct residuals preserve weak turbulent energies in a strong mean.
  planes.Sum<20>(pm, KOKKOS_LAMBDA(int m, int k, int j, int i, int kg, Real *q) {
    Real rho = w(m,IDN,k,j,i), pgas = eos.IdealGasPressure(w(m,IEN,k,j,i));
    q[0] = 1.0;
    q[1] = rho;
    q[2] = pgas;
    q[3] = pgas/rho;
    q[10] = pgas/gm1;
    for (int a = 0; a < 3; ++a) {
      Real v = w(m,IVX+a,k,j,i), mag = is_mhd ? b(m,a,k,j,i) : 0.0;
      q[4+a] = v;
      q[7+a] = mag;
      q[11] += 0.5*rho*v*v;
      q[12] += 0.5*mag*mag;
      q[16] += 0.5*rho*SQR(v-mean(kg,a));
      q[17] += 0.5*SQR(mag-mean(kg,3+a));
      q[18] += 0.5*rho*SQR(v-box_mean[a]);
      q[19] += 0.5*SQR(mag-box_mean[3+a]);
    }
    // Same centered full-velocity curl as CGM history; ghost cells include physical BCs.
    Real wx = (w(m,IVZ,k,j+1,i)-w(m,IVZ,k,j-1,i))/(2*dy) -
              (w(m,IVY,k+1,j,i)-w(m,IVY,k-1,j,i))/(2*dz);
    Real wy = (w(m,IVX,k+1,j,i)-w(m,IVX,k-1,j,i))/(2*dz) -
              (w(m,IVZ,k,j,i+1)-w(m,IVZ,k,j,i-1))/(2*dx);
    Real wz = (w(m,IVY,k,j,i+1)-w(m,IVY,k,j,i-1))/(2*dx) -
              (w(m,IVX,k,j+1,i)-w(m,IVX,k,j-1,i))/(2*dy);
    q[13] = sqrt(wx*wx+wy*wy+wz*wz);
    q[14] = wx*wx+wy*wy;
    q[15] = wz*wz;
  });
  rows_.clear();
  const Real undefined = std::numeric_limits<Real>::quiet_NaN();
  for (int k = 0; k < planes.cells[2]; ++k) {
    auto q = planes.Plane(0, 2, k);
    std::vector<Real> row{planes.lower[2]+(k+0.5)*dz};
    row.insert(row.end(), q.begin(), q.begin()+13);
    row.insert(row.end(), q.begin()+16, q.end());
    row.insert(row.end(), {q[13], std::sqrt(q[14]+q[15]),
                           std::sqrt(q[14]), std::sqrt(q[15]),
                           q[17] > 0.0 ? q[16]/q[17] : undefined,
                           q[19] > 0.0 ? q[18]/q[19] : undefined,
                           q[12] > 0.0 ? q[2]/q[12] : undefined});
    rows_.push_back(row);
  }
}

void CgmProfilesOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin) {
  planar::WriteTable(pm, out_params,
      "# Horizontal (xy) volume averages at signed cell-center z; code units.\n"
      "# volume is the plane slab volume; energies are mean energy densities.\n"
      "# pl/vol subtract volume-weighted planar/whole-box velocity and B means.\n"
      "# Vorticity uses full velocity; vort_xy sums two horizontal components.\n"
      "# ek_em = ekin/emag; beta = mean_pgas/emag (total B); zero denominator = nan.\n",
      "z volume mean_rho mean_pgas mean_T vx vy vz Bx By Bz eth ekin emag "
      "ekin_pl emag_pl ekin_vol emag_vol vort_mean vort_rms vort_xy vort_z "
      "ek_em_pl ek_em_vol beta",
      [&](std::ostream &out) {
        for (const auto &row : rows_) {
          for (std::size_t n = 0; n < row.size(); ++n) {
            out << (n == 0 ? "" : " ") << row[n];
          }
          out << '\n';
        }
      });
  planar::Advance(pm, pin, out_params);
}
