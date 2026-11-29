//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file current_sheet_2zone.cpp
//  \ Problem generator for single Harris current sheet
//  Sets up different initial conditions selected by flag "iprob"
//    - iprob=1 : E_int = p_0 * rho / (gamma - 1) original single sheet
//    - iprob=2 : E_int = p/(gamma - 1)
//    - iprob=3 : rho = P^(1/gamma) force balance with density
//
// For iprob=3 a user BC callback handles post-t_switch boundaries.
// bc_mode controls which BC type is applied after t_switch:
//   bc_mode=1 : all-diode  (x1 diode, x2 diode)
//   bc_mode=2 : all-IC     (x1 IC-matching, x2 IC-matching)
//   bc_mode=3 : mixed      (x1 IC-matching, x2 diode)  [legacy default]
//   bc_mode=4 : upstream   (x1 IC-matching, x2 native mesh boundary flags)

// C/C++ headers
#include <algorithm>  // min, max
#include <cmath>      // sqrt()
#include <cstdio>     // fopen(), fprintf(), freopen()
#include <iostream>   // endl
#include <sstream>    // stringstream
#include <string>     // c_str()
#include <limits>
#include <fstream>
#include <array>
#include <stdexcept>
#include <iomanip>
#include <vector>
#include "outputs/outputs.hpp"
#include "utils/reconnection_null.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif
// Athena++ headers
#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "globals.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "driver/driver.hpp"
#include "pgen.hpp"
#include "reconnection_frame.hpp"

namespace {

struct CurrentSheet2ZoneBCData {
  int iprob;
  int bc_mode;  // 1=all-diode, 2=all-IC, 3=mixed, 4=IC x1/native x2
  Real b0, a0, bg, p0, t_switch;
  bool consistent_exhaust;
  bool consistent_upstream;
};

CurrentSheet2ZoneBCData cs2_bc = {0, 3, 0.0, 1.0, 0.0, 1.0, -1.0, false, false};
bool cs2_bc_switch_logged = false;

void CurrentSheet2ZoneBoundary(Mesh *pm);
void CurrentSheet2ZoneReservoirEnergy(Mesh *pm);
void CurrentSheet2ZoneConsistentExhaust(Mesh *pm);
void CurrentSheet2ZoneConsistentUpstream(Mesh *pm);
void ReconnectionHistory(HistoryData *data, Mesh *pm);
Real recon_eta, recon_norm;
std::string &ReconnectionFile() {
  static std::string filename;
  return filename;
}

} // namespace


//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::CurrentSheet2Zone()
//  \Sets initial conditions for single Harris current sheet

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  const bool characteristic_flux_exhaust =
      pin->GetOrAddBoolean("problem", "characteristic_flux_exhaust", false);
  const bool characteristic_flux_audit =
      pin->GetOrAddBoolean("problem", "characteristic_flux_audit", false);
  auto *cbc_mhd = pmy_mesh_->pmb_pack->pmhd;
  if (cbc_mhd != nullptr) {
    cbc_mhd->cbc_direct = characteristic_flux_exhaust;
    cbc_mhd->cbc_audit = characteristic_flux_audit;
    cbc_mhd->cbc_report_interval =
        pin->GetOrAddInteger("problem", "characteristic_flux_report_interval", 1000);
  } else if (characteristic_flux_exhaust || characteristic_flux_audit) {
    throw std::runtime_error("Characteristic exhaust flux requires MHD");
  }
  // read global parameters
  int iprob  = pin->GetInteger("problem", "iprob");
  Real d0 = pin->GetOrAddReal("problem", "d0", 1.0);
  Real ng = pin->GetOrAddReal("problem", "ng", 1.0);
  Real bb0 = pin->GetOrAddReal("problem", "b0", 1.0);
  Real a0 = pin->GetOrAddReal("problem", "a0", 1.0);
  Real bg = pin->GetOrAddReal("problem", "bg", 0.);
  Real kval = pin->GetOrAddReal("problem", "kval", 1.0);
  Real p0 = pin->GetOrAddReal("problem", "p0", 1.0); // defaulted to some value
  Real epsp = pin->GetOrAddReal("problem", "epsp", 0.0);
  Real t_switch = pin->GetOrAddReal("problem", "t_switch", -1.0);
  int bc_mode = pin->GetOrAddInteger("problem", "bc_mode", 3);
  const bool consistent_exhaust =
      pin->GetOrAddBoolean("problem", "consistent_exhaust", false);
  const bool consistent_upstream =
      pin->GetOrAddBoolean("problem", "consistent_upstream", false);
  const bool characteristic_upstream =
      pin->GetOrAddBoolean("problem", "characteristic_upstream", false);
  if (consistent_upstream) {
    // The exhaust guard below also enforces uniform 2D Newtonian ideal MHD
    // and mode 4. Both continuations are needed for consistent shared corners.
    if (!consistent_exhaust) {
      throw std::runtime_error("consistent_upstream requires consistent_exhaust");
    }
    for (int face = 0; face < 2; ++face) {
      const auto flag = pmy_mesh_->mesh_bcs[face];
      if (flag != BoundaryFlag::outflow && flag != BoundaryFlag::diode) {
        throw std::runtime_error("consistent_upstream requires outflow or diode x1 boundaries");
      }
    }
  }
  if (iprob == 3 && (bc_mode < 1 || bc_mode > 4)) {
    throw std::runtime_error("current_sheet_2zone requires bc_mode in [1,4]");
  }
  if (consistent_exhaust) {
    const auto *pack = pmy_mesh_->pmb_pack;
    if (iprob != 3 || bc_mode != 4 || !pmy_mesh_->two_d || pmy_mesh_->multilevel ||
        pack->pmhd == nullptr || !pack->pmhd->peos->eos_data.is_ideal ||
        pack->pcoord->is_special_relativistic || pack->pcoord->is_general_relativistic) {
      throw std::runtime_error(
          "consistent_exhaust requires uniform 2D Newtonian ideal MHD, iprob=3, bc_mode=4");
    }
    for (int face = 2; face < 4; ++face) {
      const auto flag = pmy_mesh_->mesh_bcs[face];
      if (flag != BoundaryFlag::outflow && flag != BoundaryFlag::diode) {
        throw std::runtime_error("consistent_exhaust requires outflow or diode x2 boundaries");
      }
    }
  }

  if (characteristic_upstream) {
    // Conditional fixed-reference reservoir on x1 only. Keep the native x2
    // prescription and both consistency repairs as the provisional fill.
    // ApplyPhysicalBCs calls CharacteristicGhosts AFTER the user callback, so
    // it owns the final x1 strips/corners; do not reset Harris energy afterward.
    if (iprob != 3 || bc_mode != 4 || !consistent_exhaust || !consistent_upstream ||
        t_switch != 0.0) {
      throw std::runtime_error(
          "characteristic_upstream requires iprob=3, bc_mode=4, both consistency "
          "options, and t_switch=0");
    }
    if (!std::isfinite(a0) || !(a0 > 0.0)) {
      throw std::runtime_error("characteristic_upstream requires finite positive sheet thickness a0");
    }
    if (!(pmy_mesh_->mesh_size.x1min < 0.0 && pmy_mesh_->mesh_size.x1max > 0.0)) {
      throw std::runtime_error("characteristic_upstream requires x1 boundaries on both sides of the sheet");
    }
    auto *mhd = pmy_mesh_->pmb_pack->pmhd;
    auto &cfg = mhd->characteristic_bc;
    const Real gamma = mhd->peos->eos_data.gamma;
    for (int face=0; face<2; ++face) {
      if (pmy_mesh_->mesh_bcs[face] != BoundaryFlag::outflow) {
        throw std::runtime_error("characteristic_upstream requires native outflow x1 flags");
      }
      cfg.enabled[face] = true;
      cfg.equilibrium_outflow[face] = false;
      cfg.pressure_only[face] = false;
      for (int n=0; n<8; ++n) cfg.reference[face][n] = 0.0;
      cfg.reference[face][0] = std::pow(p0, 1.0/gamma);
      cfg.reference[face][4] = p0;
      cfg.reference[face][6] = face == 0 ? -bb0 : bb0;
      cfg.reference[face][7] = bg;
      // The normal Bx is supplied separately by the evolved physical CT face.
    }
    mhd->ValidateCharacteristicBCs();
    if (global_variable::my_rank == 0) {
      std::cout << "Characteristic upstream reservoir: fixed incoming reference, "
                << "native consistent x2 exhaust" << std::endl;
    }
  }

  // For iprob==3, override the native mesh BCs with the chosen mode at t_switch.
  cs2_bc = {iprob, bc_mode, bb0, a0, bg, p0, t_switch,
            consistent_exhaust, consistent_upstream};
  if (iprob == 3) {
    // Force user BC execution even when mesh faces are physical (e.g., diode/outflow),
    // so the t_switch override can run.
    user_bcs = true;
    user_bcs_func = CurrentSheet2ZoneBoundary;
  }

  if (user_hist) {
    if (iprob != 3 || !pmy_mesh_->two_d || pmy_mesh_->multilevel) {
      throw std::runtime_error("Reconnection history requires uniform 2D iprob=3");
    }
    recon_eta = pin->GetReal("mhd", "ohmic_resistivity");
    const Real gamma = pmy_mesh_->pmb_pack->pmhd->peos->eos_data.gamma;
    recon_norm = bb0*bb0/std::sqrt(std::pow(p0, 1.0/gamma));
    if (!(recon_eta >= 0 && recon_norm > 0)) {
      throw std::runtime_error("Invalid reconnection rate normalization");
    }
    ReconnectionFile() = pin->GetString("job", "basename") + ".xpoints.csv";
    user_hist_func = ReconnectionHistory;
  }
  reconnection_frame::Init(pmy_mesh_, pin, restart);
  if (reconnection_frame::state.enabled) user_step_func = reconnection_frame::Step;
  if (restart) return;

  Real x1size = pmy_mesh_->mesh_size.x1max - pmy_mesh_->mesh_size.x1min;
  Real x2size = pmy_mesh_->mesh_size.x2max - pmy_mesh_->mesh_size.x2min;
  Real x3size = pmy_mesh_->mesh_size.x3max - pmy_mesh_->mesh_size.x3min;

  // capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto &size = pmbp->pmb->mb_size;



// initialize MHD variables ------------------------------------------------------------
if (pmbp->pmhd != nullptr) {
  EOS_Data &eos = pmbp->pmhd->peos->eos_data;
  Real gm1 = eos.gamma - 1.0;
  auto &u0 = pmbp->pmhd->u0;
  auto &b0 = pmbp->pmhd->b0;

  par_for("pgen_mhd", DevExeSpace(), 0, (pmbp->nmb_thispack - 1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i - is, nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    int nx2 = indcs.nx2;
    Real x2v = CellCenterX(j - js, nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k - ks, nx3, x3min, x3max);

    // compute cell-centered conserved variables
    u0(m, IDN, k, j, i) = (d0 / (pow(cosh(x1v / a0), 2.0)) + ng);
    if (iprob == 3){
      u0(m, IDN, k, j, i) = pow((pow(bb0, 2.0) / 2.0 / pow(cosh(x1v / a0), 2.0) + p0), 1.0/eos.gamma) ; // force balance condition
    }
    u0(m, IM1, k, j, i) = 0.0;
    u0(m, IM2, k, j, i) = 0.0;
    u0(m, IM3, k, j, i) = 0.0;

    Real delta_p = 0.0;
    if (iprob == 1) {
      if (eos.is_ideal) {
        u0(m, IEN, k, j, i) = p0 * u0(m, IDN, k, j, i) / gm1;
      }
    } else if (iprob == 2 || iprob == 3) {
      delta_p = epsp * ( tanh(200*x2v - 10) + tanh(-10-200*x2v)) * (tanh(200*x1v + 2) + tanh(2-200*x1v));
      u0(m, IPR, k, j, i) = (pow(bb0, 2.0) / 2.0 / pow(cosh(x1v / a0), 2.0) + p0) * (1+delta_p);
      if (eos.is_ideal) {
        u0(m, IEN, k, j, i) = (u0(m, IPR, k, j, i) / gm1  + 0.5 * pow(bb0 * tanh(x1v / a0), 2.0) + 0.5 * bg * bg);    // total energy = thermal + By^2/2 + Bz^2/2
      }
    }


    // Compute face-centered fields
    Real x1f = LeftEdgeX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real x1fp1 = LeftEdgeX(i + 1 - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real x2f = LeftEdgeX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real x2fp1 = LeftEdgeX(j + 1 - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real x3f = LeftEdgeX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    Real x3fp1 = LeftEdgeX(k + 1 - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);

    // Initialize magnetic fields
    b0.x1f(m, k, j, i) = 0.0;

    if (iprob == 1) {
      b0.x2f(m, k, j, i) = bb0 * tanh(x1v / a0) - bb0;
    } else if (iprob == 2) {
      b0.x2f(m, k, j, i) = bb0 * tanh(x1v / a0);
    } else if (iprob == 3) {
      b0.x2f(m, k, j, i) = bb0 * tanh(x1v / a0);
    }

    b0.x3f(m, k, j, i) = bg;

    // Boundary faces
    if (i == ie) {
      b0.x1f(m, k, j, i + 1) = 0.0;
    }

    if (j == je) {
      if (iprob == 1) {
        b0.x2f(m, k, j + 1, i) = bb0 * tanh(x1v / a0) - bb0;
      } else if (iprob == 2) {
        b0.x2f(m, k, j + 1, i) = bb0 * tanh(x1v / a0);
      } else if (iprob == 3) {
        b0.x2f(m, k, j + 1, i) = bb0 * tanh(x1v / a0);
      }
    }

    if (k == ke) {
      b0.x3f(m, k + 1, j, i) = bg;
    }
  });  // <-- End of KOKKOS_LAMBDA
}  // End initialization MHD variables

if (reconnection_frame::state.enabled) {
  reconnection_frame::TestPotentialField(pmy_mesh_);
  reconnection_frame::Boost(pmy_mesh_, reconnection_frame::state.velocity -
                                      reconnection_frame::state.lab_vy);
}
return;
}

namespace {

void CurrentSheet2ZoneBoundary(Mesh *pm) {
  if (cs2_bc.iprob != 3) return;
  if (pm->pmb_pack->pmhd == nullptr) return;
  if (!cs2_bc_switch_logged && cs2_bc.t_switch >= 0.0 && pm->time >= cs2_bc.t_switch) {
    if (global_variable::my_rank == 0) {
      const char* mode_str = (cs2_bc.bc_mode == 1) ? "all-diode" :
                             (cs2_bc.bc_mode == 2) ? "all-IC" :
                             (cs2_bc.bc_mode == 3) ? "IC-x1/diode-x2" :
                                                           "IC-x1/native-x2";
      std::cout << "### INFO in current_sheet_2zone.cpp"
                << ": switching BCs (" << mode_str << ") at t="
                << pm->time << " (t_switch=" << cs2_bc.t_switch << ")" << std::endl;
    }
    cs2_bc_switch_logged = true;
  }
  if (cs2_bc.t_switch < 0.0 || pm->time < cs2_bc.t_switch) return;

  auto &indcs = pm->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie = indcs.ie;
  int &js = indcs.js;  int &je = indcs.je;
  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;
  auto &size = pm->pmb_pack->pmb->mb_size;
  auto &u0 = pm->pmb_pack->pmhd->u0;
  auto &b0 = pm->pmb_pack->pmhd->b0;
  Real gamma = pm->pmb_pack->pmhd->peos->eos_data.gamma;
  Real gm1 = gamma - 1.0;
  Real inv_gamma = 1.0/gamma;
  int nmb = pm->pmb_pack->nmb_thispack;
  int bc_mode = cs2_bc.bc_mode;

  Real b0_amp = cs2_bc.b0;
  Real a0 = cs2_bc.a0;
  Real bg = cs2_bc.bg;
  Real p0 = cs2_bc.p0;
  const Real reservoir_vy = reconnection_frame::state.enabled ?
      reconnection_frame::state.lab_vy-reconnection_frame::state.velocity : 0.0;

  // ── x1 boundaries ───────────────────────────────────────────────────────────
  // bc_mode 1: diode (outflow copy + clip inward momentum)
  // bc_mode 2, 3 or 4: IC-matching (fill with analytical equilibrium)
  par_for("current_sheet_2zone_bc_x1", DevExeSpace(), 0,(nmb-1),0,(n3-1),0,(n2-1),
  KOKKOS_LAMBDA(int m, int k, int j) {
    int nx1 = indcs.nx1;
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;

    // inner x1 boundary
    if (mb_bcs.d_view(m,BoundaryFace::inner_x1) != BoundaryFlag::block) {
      for (int i=0; i<ng; ++i) {
        if (bc_mode == 1) {
          // diode: copy from active, clip inflow (vx > 0 entering domain from left)
          Real im1_active = u0(m,IM1,k,j,is);
          Real im1_bc = fmin(0.0, im1_active);
          Real dim1 = im1_active - im1_bc;
          u0(m,IDN,k,j,is-i-1) = u0(m,IDN,k,j,is);
          u0(m,IM1,k,j,is-i-1) = im1_bc;
          u0(m,IM2,k,j,is-i-1) = u0(m,IM2,k,j,is);
          u0(m,IM3,k,j,is-i-1) = u0(m,IM3,k,j,is);
          u0(m,IEN,k,j,is-i-1) = u0(m,IEN,k,j,is)
                                  - 0.5*dim1*dim1/u0(m,IDN,k,j,is);
          b0.x1f(m,k,j,is-i-1) = b0.x1f(m,k,j,is);
          b0.x2f(m,k,j,is-i-1) = b0.x2f(m,k,j,is);
          if (j == n2-1) {b0.x2f(m,k,j+1,is-i-1) = b0.x2f(m,k,j+1,is);}
          b0.x3f(m,k,j,is-i-1) = b0.x3f(m,k,j,is);
          if (k == n3-1) {b0.x3f(m,k+1,j,is-i-1) = b0.x3f(m,k+1,j,is);}
        } else {
          // IC-matching: fill with analytical equilibrium
          Real x1v = CellCenterX(-1-i, nx1, x1min, x1max);
          Real p_eq = 0.5*SQR(b0_amp)/SQR(cosh(x1v/a0)) + p0;
          Real d_eq = pow(p_eq, inv_gamma);
          Real by_eq = b0_amp*tanh(x1v/a0);

          u0(m,IDN,k,j,is-i-1) = d_eq;
          u0(m,IM1,k,j,is-i-1) = 0.0;
          u0(m,IM2,k,j,is-i-1) = d_eq*reservoir_vy;
          u0(m,IM3,k,j,is-i-1) = 0.0;
          u0(m,IEN,k,j,is-i-1) = p_eq/gm1 + 0.5*SQR(by_eq) + 0.5*SQR(bg);

          b0.x1f(m,k,j,is-i-1) = 0.0;
          b0.x2f(m,k,j,is-i-1) = by_eq;
          if (j == n2-1) {b0.x2f(m,k,j+1,is-i-1) = by_eq;}
          b0.x3f(m,k,j,is-i-1) = bg;
          if (k == n3-1) {b0.x3f(m,k+1,j,is-i-1) = bg;}
        }
      }
    }

    // outer x1 boundary
    if (mb_bcs.d_view(m,BoundaryFace::outer_x1) != BoundaryFlag::block) {
      for (int i=0; i<ng; ++i) {
        if (bc_mode == 1) {
          // diode: copy from active, clip inflow (vx < 0 entering domain from right)
          Real im1_active = u0(m,IM1,k,j,ie);
          Real im1_bc = fmax(0.0, im1_active);
          Real dim1 = im1_active - im1_bc;
          u0(m,IDN,k,j,ie+i+1) = u0(m,IDN,k,j,ie);
          u0(m,IM1,k,j,ie+i+1) = im1_bc;
          u0(m,IM2,k,j,ie+i+1) = u0(m,IM2,k,j,ie);
          u0(m,IM3,k,j,ie+i+1) = u0(m,IM3,k,j,ie);
          u0(m,IEN,k,j,ie+i+1) = u0(m,IEN,k,j,ie)
                                  - 0.5*dim1*dim1/u0(m,IDN,k,j,ie);
          b0.x1f(m,k,j,ie+i+2) = b0.x1f(m,k,j,ie+1);
          b0.x2f(m,k,j,ie+i+1) = b0.x2f(m,k,j,ie);
          if (j == n2-1) {b0.x2f(m,k,j+1,ie+i+1) = b0.x2f(m,k,j+1,ie);}
          b0.x3f(m,k,j,ie+i+1) = b0.x3f(m,k,j,ie);
          if (k == n3-1) {b0.x3f(m,k+1,j,ie+i+1) = b0.x3f(m,k+1,j,ie);}
        } else {
          // IC-matching: fill with analytical equilibrium
          Real x1v = CellCenterX(ie-is+1+i, nx1, x1min, x1max);
          Real p_eq = 0.5*SQR(b0_amp)/SQR(cosh(x1v/a0)) + p0;
          Real d_eq = pow(p_eq, inv_gamma);
          Real by_eq = b0_amp*tanh(x1v/a0);

          u0(m,IDN,k,j,ie+i+1) = d_eq;
          u0(m,IM1,k,j,ie+i+1) = 0.0;
          u0(m,IM2,k,j,ie+i+1) = d_eq*reservoir_vy;
          u0(m,IM3,k,j,ie+i+1) = 0.0;
          u0(m,IEN,k,j,ie+i+1) = p_eq/gm1 + 0.5*SQR(by_eq) + 0.5*SQR(bg);

          b0.x1f(m,k,j,ie+i+2) = 0.0;
          b0.x2f(m,k,j,ie+i+1) = by_eq;
          if (j == n2-1) {b0.x2f(m,k,j+1,ie+i+1) = by_eq;}
          b0.x3f(m,k,j,ie+i+1) = bg;
          if (k == n3-1) {b0.x3f(m,k+1,j,ie+i+1) = bg;}
        }
      }
    }
  });

  // Mode 4 restores only the upstream reservoir. ApplyPhysicalBCs has already
  // filled x2 ghosts using the native mesh flags. By default those exhaust values
  // remain intact. The optional consistency pass preserves their pressure while
  // extending normal magnetic faces with zero discrete ghost divergence.
  // The x1 fill above also sets the shared corner ghosts to the reservoir.
  if (bc_mode == 4) {
    if (cs2_bc.consistent_upstream) CurrentSheet2ZoneConsistentUpstream(pm);
    CurrentSheet2ZoneReservoirEnergy(pm);
    if (cs2_bc.consistent_exhaust) {
      CurrentSheet2ZoneConsistentExhaust(pm);
      // Reapply reservoir energy after the shared corner magnetic faces change.
      CurrentSheet2ZoneReservoirEnergy(pm);
    }
    return;
  }

  // ── x2 boundaries ───────────────────────────────────────────────────────────
  // bc_mode 1 or 3: diode (outflow copy + clip inward y-momentum)
  // bc_mode 2: IC-matching (fill with analytical equilibrium at x1 position)
  par_for("current_sheet_2zone_bc_x2", DevExeSpace(), 0,(nmb-1),0,(n3-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int i) {
    // inner x2 boundary
    if (mb_bcs.d_view(m,BoundaryFace::inner_x2) != BoundaryFlag::block) {
      for (int j=0; j<ng; ++j) {
        if (bc_mode == 2) {
          // IC-matching: fill with equilibrium at this x1 position
          int nx1 = indcs.nx1;
          Real x1v_cell = CellCenterX(i - is, nx1,
                                      size.d_view(m).x1min, size.d_view(m).x1max);
          Real p_eq = 0.5*SQR(b0_amp)/SQR(cosh(x1v_cell/a0)) + p0;
          Real d_eq = pow(p_eq, inv_gamma);
          Real by_eq = b0_amp*tanh(x1v_cell/a0);

          u0(m,IDN,k,js-j-1,i) = d_eq;
          u0(m,IM1,k,js-j-1,i) = 0.0;
          u0(m,IM2,k,js-j-1,i) = 0.0;
          u0(m,IM3,k,js-j-1,i) = 0.0;
          u0(m,IEN,k,js-j-1,i) = p_eq/gm1 + 0.5*SQR(by_eq) + 0.5*SQR(bg);

          b0.x1f(m,k,js-j-1,i) = 0.0;
          if (i == n1-1) {b0.x1f(m,k,js-j-1,i+1) = 0.0;}
          b0.x2f(m,k,js-j-1,i) = by_eq;
          b0.x3f(m,k,js-j-1,i) = bg;
          if (k == n3-1) {b0.x3f(m,k+1,js-j-1,i) = bg;}
        } else {
          // diode: copy from active, clip inflow (vy > 0 entering domain from bottom)
          u0(m,IDN,k,js-j-1,i) = u0(m,IDN,k,js,i);
          u0(m,IM1,k,js-j-1,i) = u0(m,IM1,k,js,i);
          Real im2_active_in = u0(m,IM2,k,js,i);
          Real im2_bc_in = fmin(0.0, im2_active_in);
          u0(m,IM2,k,js-j-1,i) = im2_bc_in;
          u0(m,IM3,k,js-j-1,i) = u0(m,IM3,k,js,i);
          // Correct energy for clipped IM2 kinetic energy
          Real dim2_in = im2_active_in - im2_bc_in;
          u0(m,IEN,k,js-j-1,i) = u0(m,IEN,k,js,i)
                                  - 0.5*dim2_in*dim2_in/u0(m,IDN,k,js,i);

          b0.x1f(m,k,js-j-1,i) = b0.x1f(m,k,js,i);
          if (i == n1-1) {b0.x1f(m,k,js-j-1,i+1) = b0.x1f(m,k,js,i+1);}
          b0.x2f(m,k,js-j-1,i) = b0.x2f(m,k,js,i);
          b0.x3f(m,k,js-j-1,i) = b0.x3f(m,k,js,i);
          if (k == n3-1) {b0.x3f(m,k+1,js-j-1,i) = b0.x3f(m,k+1,js,i);}
        }
      }
    }

    // outer x2 boundary
    if (mb_bcs.d_view(m,BoundaryFace::outer_x2) != BoundaryFlag::block) {
      for (int j=0; j<ng; ++j) {
        if (bc_mode == 2) {
          // IC-matching: fill with equilibrium at this x1 position
          int nx1 = indcs.nx1;
          Real x1v_cell = CellCenterX(i - is, nx1,
                                      size.d_view(m).x1min, size.d_view(m).x1max);
          Real p_eq = 0.5*SQR(b0_amp)/SQR(cosh(x1v_cell/a0)) + p0;
          Real d_eq = pow(p_eq, inv_gamma);
          Real by_eq = b0_amp*tanh(x1v_cell/a0);

          u0(m,IDN,k,je+j+1,i) = d_eq;
          u0(m,IM1,k,je+j+1,i) = 0.0;
          u0(m,IM2,k,je+j+1,i) = 0.0;
          u0(m,IM3,k,je+j+1,i) = 0.0;
          u0(m,IEN,k,je+j+1,i) = p_eq/gm1 + 0.5*SQR(by_eq) + 0.5*SQR(bg);

          b0.x1f(m,k,je+j+1,i) = 0.0;
          if (i == n1-1) {b0.x1f(m,k,je+j+1,i+1) = 0.0;}
          b0.x2f(m,k,je+j+2,i) = by_eq;
          b0.x3f(m,k,je+j+1,i) = bg;
          if (k == n3-1) {b0.x3f(m,k+1,je+j+1,i) = bg;}
        } else {
          // diode: copy from active, clip inflow (vy < 0 entering domain from top)
          u0(m,IDN,k,je+j+1,i) = u0(m,IDN,k,je,i);
          u0(m,IM1,k,je+j+1,i) = u0(m,IM1,k,je,i);
          Real im2_active_out = u0(m,IM2,k,je,i);
          Real im2_bc_out = fmax(0.0, im2_active_out);
          u0(m,IM2,k,je+j+1,i) = im2_bc_out;
          u0(m,IM3,k,je+j+1,i) = u0(m,IM3,k,je,i);
          // Correct energy for clipped IM2 kinetic energy
          Real dim2_out = im2_active_out - im2_bc_out;
          u0(m,IEN,k,je+j+1,i) = u0(m,IEN,k,je,i)
                                  - 0.5*dim2_out*dim2_out/u0(m,IDN,k,je,i);

          b0.x1f(m,k,je+j+1,i) = b0.x1f(m,k,je,i);
          if (i == n1-1) {b0.x1f(m,k,je+j+1,i+1) = b0.x1f(m,k,je,i+1);}
          b0.x2f(m,k,je+j+2,i) = b0.x2f(m,k,je+1,i);
          b0.x3f(m,k,je+j+1,i) = b0.x3f(m,k,je,i);
          if (k == n3-1) {b0.x3f(m,k+1,je+j+1,i) = b0.x3f(m,k+1,je,i);}
        }
      }
    }
  });
  if (bc_mode == 2 || bc_mode == 3) CurrentSheet2ZoneReservoirEnergy(pm);
}

// Preserve the prescribed reservoir tangential fields while extending normal
// ghost faces from the CT-evolved physical x1 face. The y-independent analytic
// By makes this constant Bx continuation. Run after the analytic x1 fill, before
// reservoir energy and x2 repair, so their shared corners remain consistent.
// No active cell or physical normal face is modified. This is not an absorber.
void CurrentSheet2ZoneConsistentUpstream(Mesh *pm) {
  auto *pack = pm->pmb_pack;
  const auto ind = pm->mb_indcs;
  const auto flags = pack->pmb->mb_bcs.d_view;
  const auto size = pack->pmb->mb_size.d_view;
  const auto bx = pack->pmhd->b0.x1f;
  const auto by = pack->pmhd->b0.x2f;
  par_for("current_sheet_consistent_upstream", DevExeSpace(), 0,pack->nmb_thispack-1,
          0,ind.nx2+2*ind.ng-1,
  KOKKOS_LAMBDA(int m, int j) {
    const int k = ind.ks;
    for (int side=0; side<2; ++side) {
      const auto flag = flags(m,side);
      if (flag != BoundaryFlag::outflow && flag != BoundaryFlag::diode) continue;
      const int sign = side == 0 ? -1 : 1;
      const int anchor = side == 0 ? ind.is : ind.ie;
      for (int g=1; g<=ind.ng; ++g) {
        const int i = anchor + sign*g;
        const int inner_face = i + (sign < 0);
        const int outer_face = i + (sign > 0);
        const Real transverse_div = (by(m,k,j+1,i) - by(m,k,j,i))/size(m).dx2;
        bx(m,k,j,outer_face) = bx(m,k,j,inner_face) - sign*size(m).dx1*transverse_div;
      }
    }
  });
}

// A consistency repair for the native x2 outflow/diode fill, not an absorbing BC.
// Keep native density, momenta and tangential fields. Continue the normal field
// from its CT-evolved physical face so each ghost cell has zero discrete div(B),
// then rebuild energy from the anchor's gas pressure and the actual ghost fields.
// Inflow information is still copied by native outflow; diode clipping is retained.
void CurrentSheet2ZoneConsistentExhaust(Mesh *pm) {
  auto *pack = pm->pmb_pack;
  const auto ind = pm->mb_indcs;
  const auto flags = pack->pmb->mb_bcs.d_view;
  const auto size = pack->pmb->mb_size.d_view;
  const auto u = pack->pmhd->u0;
  const auto bx = pack->pmhd->b0.x1f;
  const auto by = pack->pmhd->b0.x2f;
  const auto bz = pack->pmhd->b0.x3f;
  par_for("current_sheet_consistent_exhaust", DevExeSpace(), 0,pack->nmb_thispack-1,
          0,ind.nx1+2*ind.ng-1,
  KOKKOS_LAMBDA(int m, int i) {
    const int k = ind.ks;
    for (int side=0; side<2; ++side) {
      const auto flag = flags(m,2+side);
      if (flag != BoundaryFlag::outflow && flag != BoundaryFlag::diode) continue;
      const int sign = side == 0 ? -1 : 1;
      const int anchor = side == 0 ? ind.js : ind.je;
      const Real rho = u(m,IDN,k,anchor,i);
      const Real ba[3] = {0.5*(bx(m,k,anchor,i) + bx(m,k,anchor,i+1)),
                          0.5*(by(m,k,anchor,i) + by(m,k,anchor+1,i)),
                          0.5*(bz(m,k,anchor,i) + bz(m,k+1,anchor,i))};
      Real eint = u(m,IEN,k,anchor,i);
      for (int d=0; d<3; ++d) {
        const Real mom = u(m,IM1+d,k,anchor,i);
        eint -= 0.5*(SQR(mom)/rho + SQR(ba[d]));
      }
      for (int g=1; g<=ind.ng; ++g) {
        const int j = anchor + sign*g;
        const int inner_face = j + (sign < 0);
        const int outer_face = j + (sign > 0);
        const Real transverse_div = (bx(m,k,j,i+1) - bx(m,k,j,i))/size(m).dx1;
        by(m,k,outer_face,i) = by(m,k,inner_face,i) - sign*size(m).dx2*transverse_div;
        const Real bg[3] = {0.5*(bx(m,k,j,i) + bx(m,k,j,i+1)),
                            0.5*(by(m,k,j,i) + by(m,k,j+1,i)),
                            0.5*(bz(m,k,j,i) + bz(m,k+1,j,i))};
        const Real rhog = u(m,IDN,k,j,i);
        Real energy = eint;
        for (int d=0; d<3; ++d) {
          const Real mom = u(m,IM1+d,k,j,i);
          energy += 0.5*(SQR(mom)/rhog + SQR(bg[d]));
        }
        u(m,IEN,k,j,i) = energy;
      }
    }
  });
}

// Assemble reservoir energy only after BOTH directional field fills are complete.
// The physical normal faces remain CT-evolved, so their first ghost-cell averages
// need not equal the analytic Harris field. Using that analytic magnetic energy
// would change the prescribed gas pressure. This pass changes only ghost energy;
// it does not alter the existing magnetic continuation or enforce ghost div(B)=0.
void CurrentSheet2ZoneReservoirEnergy(Mesh *pm) {
  const auto ind = pm->mb_indcs;
  const int ng = ind.ng, is = ind.is, ie = ind.ie, js = ind.js, je = ind.je;
  const int n1 = ind.nx1 + 2*ng;
  const int n2 = ind.nx2 > 1 ? ind.nx2 + 2*ng : 1;
  const int n3 = ind.nx3 > 1 ? ind.nx3 + 2*ng : 1;
  const int nmb = pm->pmb_pack->nmb_thispack;
  const auto flags = pm->pmb_pack->pmb->mb_bcs.d_view;
  const auto size = pm->pmb_pack->pmb->mb_size.d_view;
  const auto u = pm->pmb_pack->pmhd->u0;
  const auto bx = pm->pmb_pack->pmhd->b0.x1f;
  const auto by = pm->pmb_pack->pmhd->b0.x2f;
  const auto bz = pm->pmb_pack->pmhd->b0.x3f;
  const Real gm1 = pm->pmb_pack->pmhd->peos->eos_data.gamma - 1.0;
  const Real amp = cs2_bc.b0, a0 = cs2_bc.a0, p0 = cs2_bc.p0;
  const bool moving_frame = reconnection_frame::state.enabled;
  // Include the translated reservoir kinetic energy in a moving frame.
  // Zero reservoir momentum is unchanged by the mode-3 diode corner copy.
  // Separate kernels avoid reading staggered faces while another thread fills
  // them, and serialize the shared x1/x2 corner energy assignments in mode 2.
  par_for("current_sheet_reservoir_energy_x1", DevExeSpace(), 0,nmb-1,0,n3-1,0,n2-1,
  KOKKOS_LAMBDA(int m, int k, int j) {
    for (int side=0; side<2; ++side) {
      if (flags(m,side) == BoundaryFlag::block) continue;
      for (int g=1; g<=ng; ++g) {
        const int i = side == 0 ? is-g : ie+g;
        const Real x = CellCenterX(i-is, ind.nx1, size(m).x1min, size(m).x1max);
        const Real pressure = p0 + 0.5*SQR(amp)/SQR(cosh(x/a0));
        const Real b1 = 0.5*(bx(m,k,j,i) + bx(m,k,j,i+1));
        const Real b2 = 0.5*(by(m,k,j,i) + by(m,k,j+1,i));
        const Real b3 = 0.5*(bz(m,k,j,i) + bz(m,k+1,j,i));
        u(m,IEN,k,j,i) = pressure/gm1 + 0.5*(SQR(b1) + SQR(b2) + SQR(b3));
        if (moving_frame) u(m,IEN,k,j,i) +=
            0.5*(SQR(u(m,IM1,k,j,i))+SQR(u(m,IM2,k,j,i))+SQR(u(m,IM3,k,j,i)))/
            u(m,IDN,k,j,i);
      }
    }
  });
  if (cs2_bc.bc_mode != 2) return;
  par_for("current_sheet_reservoir_energy_x2", DevExeSpace(), 0,nmb-1,0,n3-1,0,n1-1,
  KOKKOS_LAMBDA(int m, int k, int i) {
    const Real x = CellCenterX(i-is, ind.nx1, size(m).x1min, size(m).x1max);
    const Real pressure = p0 + 0.5*SQR(amp)/SQR(cosh(x/a0));
    for (int side=0; side<2; ++side) {
      if (flags(m,2+side) == BoundaryFlag::block) continue;
      for (int g=1; g<=ng; ++g) {
        const int j = side == 0 ? js-g : je+g;
        const Real b1 = 0.5*(bx(m,k,j,i) + bx(m,k,j,i+1));
        const Real b2 = 0.5*(by(m,k,j,i) + by(m,k,j+1,i));
        const Real b3 = 0.5*(bz(m,k,j,i) + bz(m,k+1,j,i));
        u(m,IEN,k,j,i) = pressure/gm1 + 0.5*(SQR(b1) + SQR(b2) + SQR(b3));
        if (moving_frame) u(m,IEN,k,j,i) +=
            0.5*(SQR(u(m,IM1,k,j,i))+SQR(u(m,IM2,k,j,i))+SQR(u(m,IM3,k,j,i)))/
            u(m,IDN,k,j,i);
      }
    }
  });
}

} // namespace



namespace {
// Diagnostic only: no changes to evolved fields. Host-side null search at
// history cadence.
void ReconnectionHistory(HistoryData *data, Mesh *pm) {
  auto *pack = pm->pmb_pack;
  auto bx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pack->pmhd->b0.x1f);
  auto by = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pack->pmhd->b0.x2f);
  auto &ind = pm->mb_indcs;
  std::vector<double> local;
  for (int m = 0; m < pack->nmb_thispack; ++m) {
    auto &s = pack->pmb->mb_size.h_view(m);
    for (int j = ind.js; j <= ind.je; ++j)
      for (int i = ind.is; i <= ind.ie; ++i) {
        double fx[4], fy[4], current[4];
        for (int v = 0; v < 2; ++v)
          for (int u = 0; u < 2; ++u) {
            int a = i + u, b = j + v, n = u + 2 * v;
            fx[n] = 0.5 * (bx(m, ind.ks, b, a) + bx(m, ind.ks, b - 1, a));
            fy[n] = 0.5 * (by(m, ind.ks, b, a) + by(m, ind.ks, b, a - 1));
            // Same staggered curl as diffusion/current_density.hpp.
            current[n] = (by(m, ind.ks, b, a) - by(m, ind.ks, b, a - 1)) / s.dx1 -
                         (bx(m, ind.ks, b, a) - bx(m, ind.ks, b - 1, a)) / s.dx2;
          }
        // A bilinear interpolant cannot vanish outside its corner value range.
        if (*std::min_element(fx, fx + 4) > 0 || *std::max_element(fx, fx + 4) < 0 ||
            *std::min_element(fy, fy + 4) > 0 || *std::max_element(fy, fy + 4) < 0)
          continue;
        for (auto z : reconnection::Nulls(fx, fy, s.dx1, s.dx2)) {
          double x = s.x1min + (i - ind.is + z.u) * s.dx1;
          double y = s.x2min + (j - ind.js + z.v) * s.dx2;
          // Physical boundaries are not interior topological saddles.
          if (x <= pm->mesh_size.x1min || x >= pm->mesh_size.x1max ||
              y <= pm->mesh_size.x2min || y >= pm->mesh_size.x2max)
            continue;
          double rate =
              recon_eta * reconnection::Bilinear(current).Eval(z.u, z.v) / recon_norm;
          double distance = std::min({x - pm->mesh_size.x1min, pm->mesh_size.x1max - x,
                                      y - pm->mesh_size.x2min, pm->mesh_size.x2max - y});
          local.insert(local.end(), {x, y, rate, distance, static_cast<double>(z.type)});
        }
      }
  }
  std::vector<double> all;
#if MPI_PARALLEL_ENABLED
  int send_count = static_cast<int>(local.size());
  std::vector<int> counts(global_variable::nranks), offsets(global_variable::nranks);
  MPI_Gather(&send_count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (global_variable::my_rank == 0) {
    int total = 0;
    for (int r = 0; r < global_variable::nranks; ++r) {
      offsets[r] = total;
      total += counts[r];
    }
    all.resize(total);
  }
  MPI_Gatherv(local.data(), send_count, MPI_DOUBLE, all.data(), counts.data(),
              offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#else
  all = local;
#endif
  data->nhist = reconnection_frame::state.enabled ? 13 : 7;
  const char *labels[] = {"n_X",     "R_X_mean", "R_X_std", "R_X_max",
                          "valid_X", "n_X_edge", "n_O", "frame_y", "frame_vy",
                          "tracked_x", "tracked_y", "tracked_lab_y", "track_valid"};
  for (int n = 0; n < data->nhist; ++n) {
    data->label[n] = labels[n];
    data->hdata[n] = 0;
  }
  // The existing history writer MPI_SUMs: only rank zero contributes global
  // statistics.
  if (global_variable::my_rank != 0) return;
  if (reconnection_frame::state.enabled) {
    const auto &f = reconnection_frame::state;
    data->hdata[7]=f.offset; data->hdata[8]=f.velocity;
    data->hdata[9]=f.x; data->hdata[10]=f.last_lab_y-f.offset;
    data->hdata[11]=f.last_lab_y;
    data->hdata[12]=f.acquired && f.missing_since<0;
  }
  std::vector<std::array<double, 4> > points, opoints;
  for (size_t n = 0; n < all.size(); n += 5) {
    auto &selected = all[n + 4] < 0 ? points : opoints;
    selected.push_back({all[n], all[n + 1], all[n + 2], all[n + 3]});
  }
  std::sort(opoints.begin(), opoints.end());
  data->hdata[6] = opoints.size();
  std::string ofile = ReconnectionFile().substr(0, ReconnectionFile().size() - 12) + ".opoints.csv";
  bool oheader = !std::ifstream(ofile).good();
  std::ofstream oout(ofile, std::ios::app);
  if (!oout) throw std::runtime_error("Cannot write O-point catalogue: " + ofile);
  oout << std::setprecision(17);
  if (oheader) oout << "time,cycle,n_O,x_O,y_O,distance_boundary\n";
  if (opoints.empty()) oout << pm->time << ',' << pm->ncycle << ",0,nan,nan,nan\n";
  for (auto p : opoints)
    oout << pm->time << ',' << pm->ncycle << ',' << opoints.size() << ',' << p[0] << ','
         << p[1] << ',' << p[3] << '\n';
  std::sort(points.begin(), points.end());  // Deterministic across MPI decompositions.
  double mean = 0, m2 = 0, maximum = 0, count = 0, near = 0;
  for (auto p : points) {
    double rate = std::abs(p[2]), delta = rate - mean;
    count += 1;
    mean += delta / count;
    m2 += delta * (rate - mean);
    maximum = std::max(maximum, rate);
    if (p[3] <= 2 * std::max(pm->mesh_size.dx1, pm->mesh_size.dx2)) near += 1;
  }
  double missing = std::numeric_limits<double>::quiet_NaN();
  data->hdata[0] = count;
  data->hdata[1] = count > 0 ? mean : missing;
  data->hdata[2] = count > 0 ? std::sqrt(std::max(0.0, m2 / count)) : missing;
  data->hdata[3] = count > 0 ? maximum : missing;
  data->hdata[4] = count > 0 ? 1 : 0;
  data->hdata[5] = near;
  bool header = !std::ifstream(ReconnectionFile()).good();
  std::ofstream out(ReconnectionFile(), std::ios::app);
  if (!out) throw std::runtime_error("Cannot write X-point catalogue: " + ReconnectionFile());
  out << std::setprecision(17);
  if (header) out << "time,cycle,n_X,x_X,y_X,rate_signed,distance_boundary\n";
  if (points.empty()) out << pm->time << ',' << pm->ncycle << ",0,nan,nan,nan,nan\n";
  for (auto p : points)
    out << pm->time << ',' << pm->ncycle << ',' << points.size() << ',' << p[0] << ','
        << p[1] << ',' << p[2] << ',' << p[3] << '\n';
}
}  // namespace
