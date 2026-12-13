//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Licensed under the 3-clause BSD License, see LICENSE file for details.
//========================================================================================
//! \file mhd_ct_budget.cpp
//! \brief Read-only attribution of the accepted cell-centered magnetic energy.
//!
//! At every stage, E_edge = A(-v x B) + A(E+v x B) + E_spatial, where A is
//! the four-cell arithmetic edge average. Curl each part and propagate its B
//! increment through the actual ARS registers. At the accepted endpoint,
//! Delta EB_p = sum_cells volume (B^n+B^{n+1}) dot Delta B_p / 2. These terms
//! sum to the change in the same cell-centered |B|^2/2 used by user histories.
//! E_spatial includes reconstruction, Riemann damping, and corner upwinding;
//! this reference-dependent partition does not isolate pure LLF dissipation.
//! Budget accumulators restart at zero for each invocation of the executable.

#include <fstream>
#include <iomanip>
#include <iostream>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "eos/eos.hpp"
#include "eos/resistive_srmhd.hpp"
#include "mhd.hpp"

using CTBudgetSum = array_sum::array_type<Real, 9>;
namespace Kokkos {
template <> struct reduction_identity<CTBudgetSum> {
  KOKKOS_FORCEINLINE_FUNCTION static CTBudgetSum sum() { return CTBudgetSum(); }
};
}  // namespace Kokkos

namespace mhd {
namespace {

// E = E_ideal + E_nonideal at cells. The four-cell arithmetic edge interpolation
// is an explicitly chosen diagnostic reference, not a replacement CT algorithm.
KOKKOS_INLINE_FUNCTION
void ReferenceEdgeE(const DvceArray5D<Real> &w, const DvceArray5D<Real> &bcc,
                    int m, int component, int k, int j, int i,
                    Real &ideal, Real &nonideal) {
  ideal = 0.0;
  Real electric = 0.0;
  for (int a=0; a<2; ++a) {
    for (int b=0; b<2; ++b) {
      const int ii = i - ((component == 1 || component == 2) ? a : 0);
      const int jj = j - (component == 0 ? a : component == 2 ? b : 0);
      const int kk = k - ((component == 0 || component == 1) ? b : 0);
      const int q = (component+1)%3, r = (component+2)%3;
      const Real u1 = w(m,IVX,kk,jj,ii), u2 = w(m,IVY,kk,jj,ii);
      const Real u3 = w(m,IVZ,kk,jj,ii);
      const Real lor = sqrt(1.0 + SQR(u1) + SQR(u2) + SQR(u3));
      ideal -= (w(m,IVX+q,kk,jj,ii)*bcc(m,r,kk,jj,ii)
                  - w(m,IVX+r,kk,jj,ii)*bcc(m,q,kk,jj,ii))/lor;
      electric += w(m,srrmhd::IRE1+component,kk,jj,ii);
    }
  }
  ideal *= 0.25;
  nonideal = 0.25*electric - ideal;
}

// Exactly the face CT stencil followed by arithmetic averaging to cell centers.
// Offset selects ideal (0), nonideal (3), or the actual synchronized edge E (6).
KOKKOS_INLINE_FUNCTION
void CellCurlIncrement(const DvceArray5D<Real> &e, int off, int m,
                       int k, int j, int i, Real dx, Real dy, Real dz,
                       Real dt, Real db[3]) {
  db[0] = -0.5*dt*dy*(e(m,off+2,k,j+1,i)+e(m,off+2,k,j+1,i+1)
                      -e(m,off+2,k,j,i)-e(m,off+2,k,j,i+1))
           +0.5*dt*dz*(e(m,off+1,k+1,j,i)+e(m,off+1,k+1,j,i+1)
                      -e(m,off+1,k,j,i)-e(m,off+1,k,j,i+1));
  db[1] = 0.5*dt*dx*(e(m,off+2,k,j,i+1)+e(m,off+2,k,j+1,i+1)
                     -e(m,off+2,k,j,i)-e(m,off+2,k,j+1,i))
          -0.5*dt*dz*(e(m,off,k+1,j,i)+e(m,off,k+1,j+1,i)
                     -e(m,off,k,j,i)-e(m,off,k,j+1,i));
  db[2] = -0.5*dt*dx*(e(m,off+1,k,j,i+1)+e(m,off+1,k+1,j,i+1)
                      -e(m,off+1,k,j,i)-e(m,off+1,k+1,j,i))
           +0.5*dt*dy*(e(m,off,k,j+1,i)+e(m,off,k+1,j+1,i)
                      -e(m,off,k,j,i)-e(m,off,k+1,j,i));
}
}  // namespace

// Capture the actual c=1 magnetic-jump contribution at each reconstructed face.
// No source, state, or evolution flux is changed. FOFC/battery extensions would
// require their own corresponding diagnostic corrections and are excluded here.
void MHD::PrepareCTJumpBudget() {
  if (force_fofc || presist != nullptr || pbier != nullptr) {
    std::cerr << "LLF CT budget excludes forced FOFC and extra EM source terms" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (ct_audit_faces.x1f.extent_int(1) != 2) {
    const int nmb=pmy_pack->nmb_thispack;
    const int n1=w0.extent_int(4), n2=w0.extent_int(3), n3=w0.extent_int(2);
    Kokkos::realloc(ct_audit_faces.x1f,nmb,2,n3,n2,n1+1);
    Kokkos::realloc(ct_audit_faces.x2f,nmb,2,n3,n2+1,n1);
    Kokkos::realloc(ct_audit_faces.x3f,nmb,2,n3+1,n2,n1);
    Kokkos::realloc(ct_budget_zero_w,nmb,nmhd+nscalars,n3,n2,n1);
    Kokkos::deep_copy(ct_budget_zero_w,0.0);
  }
  ct_audit_phase=3;
}

// This comparison runs once before the ordinary Fluxes task overwrites scratch
// fluxes and EMFs. Only a private primitive copy receives E=-v x B. The actual
// conserved/primitive state and magnetic fields are never updated by the audit.
// Seven face variants use the actual production reconstruction and single-state
// solvers; CornerE itself assembles their edges. Both native and common mass-flux
// signs are evaluated because GS07's choice of stencil depends on those signs.
void MHD::AuditCTOperators(Driver *d, int stage) {
  auto *pm = pmy_pack->pmesh;
  auto &in = pm->mb_indcs;
  const int nmb=pmy_pack->nmb_thispack;
  const int n1=w0.extent_int(4), n2=w0.extent_int(3), n3=w0.extent_int(2);
  Kokkos::realloc(ct_audit_faces.x1f,nmb,16,n3,n2,n1+1);
  Kokkos::realloc(ct_audit_faces.x2f,nmb,16,n3,n2+1,n1);
  Kokkos::realloc(ct_audit_faces.x3f,nmb,16,n3+1,n2,n1);
  auto original=w0;
  DvceArray5D<Real> shadow("ct_audit_shadow",nmb,nmhd+nscalars,n3,n2,n1);
  Kokkos::deep_copy(shadow, original);
  auto bcc=bcc0;
  par_for("ct_audit_ideal_E",DevExeSpace(),0,nmb-1,0,n3-1,0,n2-1,0,n1-1,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    const Real ux=shadow(m,IVX,k,j,i), uy=shadow(m,IVY,k,j,i);
    const Real uz=shadow(m,IVZ,k,j,i);
    const Real lor=sqrt(1.0+SQR(ux)+SQR(uy)+SQR(uz));
    shadow(m,srrmhd::IRE1,k,j,i)=(uz*bcc(m,1,k,j,i)-uy*bcc(m,2,k,j,i))/lor;
    shadow(m,srrmhd::IRE2,k,j,i)=(ux*bcc(m,2,k,j,i)-uz*bcc(m,0,k,j,i))/lor;
    shadow(m,srrmhd::IRE3,k,j,i)=(uy*bcc(m,0,k,j,i)-ux*bcc(m,1,k,j,i))/lor;
  });
  w0=shadow;
  ct_audit_phase=1;
  CalculateFluxes<MHD_RSolver::llf_srr>(d,stage);
  w0=original;
  ct_audit_phase=2;
  CalculateFluxes<MHD_RSolver::llf_srr>(d,stage);
  ct_audit_phase=0;

  DvceArray5D<Real> edges("ct_audit_edges",nmb,12,n3,n2,n1);
  auto a1=ct_audit_faces.x1f, a2=ct_audit_faces.x2f, a3=ct_audit_faces.x3f;
  auto f1=uflx.x1f, f2=uflx.x2f, f3=uflx.x3f;
  auto z1=e3x1, y1=e2x1, x2=e1x2, z2=e3x2, y3=e2x3, x3=e1x3;
  auto e=efld;
  auto size=pmy_pack->pmb->mb_size;
  const char *names[] = {"ideal_fast","ideal_center","ideal_c",
      "manifold_c","manifold_center","actual_c","actual_center"};
  std::ofstream out(ct_audit_file);
  if (!out) {
    std::cerr << "Cannot write CT operator audit " << ct_audit_file << std::endl;
    std::exit(EXIT_FAILURE);
  }
  out << std::setprecision(17)
      << "# One frozen stage, pre-edge synchronization; rates are dEB/dt.\n"
      << "# time " << pm->time << " cycle " << pm->ncycle << " stage " << stage
      << " recon " << static_cast<int>(recon_method) << "\n"
      << "# signs variant EB rate_total rate_face_mean rate_corner curl_rms "
         "curl_diff_from_ideal_rms emf_rms volume\n";
  // 'common' freezes all upwind signs to the manifold-c mass flux. 'native'
  // uses the ideal fast-MHD mass flux for the actual ideal solver (variant 0).
  // The other variants retain the common full-system c mass flux, independent of E.
  for (int signs=0;signs<2;++signs) {
    for (int v=0;v<7;++v) {
      const int offset=2*v;
      const int mass=(signs==1 && v==0) ? 15 : 14;
      par_for("ct_audit_face_variant",DevExeSpace(),0,nmb-1,
              in.ks-1,in.ke+1,in.js-1,in.je+1,in.is-1,in.ie+1,
      KOKKOS_LAMBDA(int m,int k,int j,int i) {
        z1(m,k,j,i)=a1(m,offset,k,j,i); y1(m,k,j,i)=a1(m,offset+1,k,j,i);
        x2(m,k,j,i)=a2(m,offset,k,j,i); z2(m,k,j,i)=a2(m,offset+1,k,j,i);
        y3(m,k,j,i)=a3(m,offset,k,j,i); x3(m,k,j,i)=a3(m,offset+1,k,j,i);
        f1(m,IDN,k,j,i)=a1(m,mass,k,j,i);
        f2(m,IDN,k,j,i)=a2(m,mass,k,j,i);
        f3(m,IDN,k,j,i)=a3(m,mass,k,j,i);
      });
      w0=(v<5) ? shadow : original;
      // The native ideal variant exercises the ideal CornerE reference branch.
      is_resistive_rel=!(signs==1 && v==0);
      CornerE(d,stage);
      par_for("ct_audit_edge_parts",DevExeSpace(),0,nmb-1,
              in.ks,in.ke+1,in.js,in.je+1,in.is,in.ie+1,
      KOKKOS_LAMBDA(int m,int k,int j,int i) {
        edges(m,0,k,j,i)=e.x1e(m,k,j,i);
        edges(m,1,k,j,i)=e.x2e(m,k,j,i);
        edges(m,2,k,j,i)=e.x3e(m,k,j,i);
        edges(m,3,k,j,i)=0.25*(x2(m,k-1,j,i)+x2(m,k,j,i)
                                        +x3(m,k,j-1,i)+x3(m,k,j,i));
        edges(m,4,k,j,i)=0.25*(y1(m,k-1,j,i)+y1(m,k,j,i)
                                        +y3(m,k,j,i-1)+y3(m,k,j,i));
        edges(m,5,k,j,i)=0.25*(z1(m,k,j-1,i)+z1(m,k,j,i)
                                        +z2(m,k,j,i-1)+z2(m,k,j,i));
        for (int c=0;c<3;++c) {
          edges(m,6+c,k,j,i)=edges(m,c,k,j,i)-edges(m,3+c,k,j,i);
          if (v==0) edges(m,9+c,k,j,i)=edges(m,c,k,j,i);
        }
      });
      CTBudgetSum sums;
      Kokkos::parallel_reduce("ct_audit_rates",
          Kokkos::MDRangePolicy<DevExeSpace,Kokkos::Rank<4>>(
              {0,in.ks,in.js,in.is},{nmb,in.ke+1,in.je+1,in.ie+1},{1,1,4,8}),
      KOKKOS_LAMBDA(int m,int k,int j,int i,CTBudgetSum &sum) {
        const Real dx=1.0/size.d_view(m).dx1, dy=1.0/size.d_view(m).dx2;
        const Real dz=1.0/size.d_view(m).dx3, vol=1.0/(dx*dy*dz);
        Real db[4][3];
        for (int p=0;p<4;++p) CellCurlIncrement(edges,3*p,m,k,j,i,dx,dy,dz,1.0,db[p]);
        CTBudgetSum cell;
        cell.the_array[7]=vol;
        for (int c=0;c<3;++c) {
          cell.the_array[0]+=0.5*vol*SQR(bcc(m,c,k,j,i));
          for (int p=0;p<3;++p) cell.the_array[1+p]+=vol*bcc(m,c,k,j,i)*db[p][c];
          cell.the_array[4]+=vol*SQR(db[0][c]);
          cell.the_array[5]+=vol*SQR(db[0][c]-db[3][c]);
          cell.the_array[6]+=vol*SQR(edges(m,c,k,j,i));
        }
        sum+=cell;
      },sums);
      out << (signs==0 ? "common" : "native") << " " << names[v];
      for (int p=0;p<4;++p) out << " " << sums.the_array[p];
      for (int p=4;p<7;++p) out << " " << sqrt(sums.the_array[p]/sums.the_array[7]);
      out << " " << sums.the_array[7] << "\n";
    }
  }
  // Ordinary Fluxes and CornerE overwrite every active scratch entry afterwards.
  // Restore all state handles/flags before returning to the actual evolution.
  w0=original;
  is_resistive_rel=true;
  ct_operator_audit=false;
  ct_audit_faces.x1f=DvceArray5D<Real>();
  ct_audit_faces.x2f=DvceArray5D<Real>();
  ct_audit_faces.x3f=DvceArray5D<Real>();
}

// The diagnostic increments start at zero each step. They obey exactly the same
// three-register linear operations as B, with zero initial-state register. A fourth
// component tracks synchronization and floating-point recombination discrepancies.
void MHD::BeginCTEnergyBudget(Driver *d, int stage) {
  if (ct_budget_llf && pmy_pack->pmesh->ecounter.nfofc != 0) {
    std::cerr << "LLF CT budget cannot attribute a step with activated FOFC" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &in = pmy_pack->pmesh->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
  if (!ct_budget_start.is_allocated()) {
    const int n1 = in.nx1+2*in.ng, n2 = in.nx2+2*in.ng, n3 = in.nx3+2*in.ng;
    Kokkos::realloc(ct_budget_start, nmb, 3, n3, n2, n1);
    Kokkos::realloc(ct_budget_inc, nmb, 15, n3, n2, n1);
    Kokkos::realloc(ct_budget_acc, nmb, 15, n3, n2, n1);
    Kokkos::realloc(ct_budget_edges, nmb, 12, n3, n2, n1);
  }
  auto start = ct_budget_start, inc = ct_budget_inc, acc = ct_budget_acc;
  auto b = b0;
  const Real delta = d->delta[stage-1];
  par_for("ct_budget_registers", DevExeSpace(), 0, nmb-1,
          in.ks, in.ke, in.js, in.je, in.is, in.ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    if (stage == 1) {
      start(m,0,k,j,i) = 0.5*(b.x1f(m,k,j,i)+b.x1f(m,k,j,i+1));
      start(m,1,k,j,i) = 0.5*(b.x2f(m,k,j,i)+b.x2f(m,k,j+1,i));
      start(m,2,k,j,i) = 0.5*(b.x3f(m,k,j,i)+b.x3f(m,k+1,j,i));
    }
    for (int n=0; n<15; ++n) {
      if (stage == 1) {
        inc(m,n,k,j,i) = 0.0;
        acc(m,n,k,j,i) = 0.0;
      } else {
        acc(m,n,k,j,i) += delta*inc(m,n,k,j,i);
      }
    }
  });
  auto edges = ct_budget_edges, w = w0, bcc = bcc0;
  auto e = efld;
  par_for("ct_budget_edges", DevExeSpace(), 0, nmb-1,
          in.ks, in.ke+1, in.js, in.je+1, in.is, in.ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    for (int c=0; c<3; ++c) {
      ReferenceEdgeE(w, bcc, m, c, k, j, i,
                    edges(m,c,k,j,i), edges(m,3+c,k,j,i));
    }
    edges(m,6,k,j,i) = e.x1e(m,k,j,i);
    edges(m,7,k,j,i) = e.x2e(m,k,j,i);
    edges(m,8,k,j,i) = e.x3e(m,k,j,i);
    for (int c=0;c<3;++c) edges(m,9+c,k,j,i)=0.0;
  });
  if (ct_budget_llf) {
    auto a1=ct_audit_faces.x1f, a2=ct_audit_faces.x2f, a3=ct_audit_faces.x3f;
    auto z1=e3x1, y1=e2x1, x2=e1x2, z2=e3x2, y3=e2x3, x3=e1x3;
    par_for("ct_budget_jump_faces",DevExeSpace(),0,nmb-1,
            in.ks-1,in.ke+1,in.js-1,in.je+1,in.is-1,in.ie+1,
    KOKKOS_LAMBDA(int m,int k,int j,int i) {
      z1(m,k,j,i)=a1(m,0,k,j,i); y1(m,k,j,i)=a1(m,1,k,j,i);
      x2(m,k,j,i)=a2(m,0,k,j,i); z2(m,k,j,i)=a2(m,1,k,j,i);
      y3(m,k,j,i)=a3(m,0,k,j,i); x3(m,k,j,i)=a3(m,1,k,j,i);
    });
    // CornerE is linear in face/cell E at fixed mass-flux upwind signs. With a
    // zero cell reference, it returns exactly the LLF face-jump contribution.
    // Keep actual edge E in channels 6:9 and restore it before the real CT update.
    auto original=w0;
    w0=ct_budget_zero_w;
    CornerE(d,stage);
    w0=original;
    par_for("ct_budget_jump_edges",DevExeSpace(),0,nmb-1,
            in.ks,in.ke+1,in.js,in.je+1,in.is,in.ie+1,
    KOKKOS_LAMBDA(int m,int k,int j,int i) {
      edges(m,9,k,j,i)=e.x1e(m,k,j,i);
      edges(m,10,k,j,i)=e.x2e(m,k,j,i);
      edges(m,11,k,j,i)=e.x3e(m,k,j,i);
      e.x1e(m,k,j,i)=edges(m,6,k,j,i);
      e.x2e(m,k,j,i)=edges(m,7,k,j,i);
      e.x3e(m,k,j,i)=edges(m,8,k,j,i);
    });
  }
}

void MHD::FinishCTEnergyBudget(Driver *d, int stage) {
  // Initialization also invokes ConToPrim with stage=0, before any CT update.
  if (stage < 1) return;
  auto *pm = pmy_pack->pmesh;
  auto &in = pm->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
  auto start = ct_budget_start, inc = ct_budget_inc, acc = ct_budget_acc;
  auto edges = ct_budget_edges, bcc = bcc0;
  auto &size = pmy_pack->pmb->mb_size;
  const Real g0 = d->gam0[stage-1], g2 = d->gam2[stage-1];
  const Real beta_dt = d->beta[stage-1]*pm->dt;
  const bool final = stage == d->nexp_stages;
  CTBudgetSum total;
  Kokkos::parallel_reduce("ct_budget_accepted",
      Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>(
          {0,in.ks,in.js,in.is}, {nmb,in.ke+1,in.je+1,in.ie+1}, {1,1,4,8}),
  KOKKOS_LAMBDA(int m, int k, int j, int i, CTBudgetSum &sum) {
    const Real dx = 1.0/size.d_view(m).dx1;
    const Real dy = 1.0/size.d_view(m).dx2;
    const Real dz = 1.0/size.d_view(m).dx3;
    Real db[4][3];
    for (int p=0; p<4; ++p) {
      CellCurlIncrement(edges, 3*p, m, k, j, i, dx, dy, dz, beta_dt, db[p]);
    }
    for (int c=0; c<3; ++c) {
      db[2][c] -= db[0][c]+db[1][c];
      Real tracked = 0.0;
      for (int p=0; p<4; ++p) {
        const int n = 3*p+c;
        inc(m,n,k,j,i) = g0*inc(m,n,k,j,i)+g2*acc(m,n,k,j,i)
                          + (p < 3 ? db[p][c] : 0.0);
        tracked += inc(m,n,k,j,i);
      }
      inc(m,9+c,k,j,i) += bcc(m,c,k,j,i)-start(m,c,k,j,i)-tracked;
      inc(m,12+c,k,j,i)=g0*inc(m,12+c,k,j,i)+g2*acc(m,12+c,k,j,i)+db[3][c];
    }
    if (final) {
      CTBudgetSum cell;
      const Real volume = 1.0/(dx*dy*dz);
      for (int c=0; c<3; ++c) {
        const Real before = start(m,c,k,j,i), after = bcc(m,c,k,j,i);
        cell.the_array[0] += 0.5*volume*SQR(before);
        cell.the_array[1] += 0.5*volume*SQR(after);
        cell.the_array[6] += 0.5*volume*(after-before)*(after+before);
        for (int p=0; p<4; ++p) {
          cell.the_array[2+p] += 0.5*volume*(before+after)*inc(m,3*p+c,k,j,i);
        }
        cell.the_array[8]+=0.5*volume*(before+after)*inc(m,12+c,k,j,i);
      }
      cell.the_array[7] = cell.the_array[6]-cell.the_array[2]-cell.the_array[3]
                          -cell.the_array[4]-cell.the_array[5];
      sum += cell;
    }
  }, total);
  if (!final) return;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, total.the_array, 9, MPI_ATHENA_REAL, MPI_SUM,
                MPI_COMM_WORLD);
#endif
  if (!ct_budget_started) ct_budget_cumulative[6] = total.the_array[0];
  ct_budget_cumulative[0] += total.the_array[6];
  for (int p=0; p<4; ++p) ct_budget_cumulative[1+p] += total.the_array[2+p];
  ct_budget_cumulative[5] += total.the_array[7];
  ct_budget_cum_llf += total.the_array[8];
  const int cycle = pm->ncycle+1;
  const Real time = pm->time+pm->dt;
  if (global_variable::my_rank == 0
      && (!ct_budget_started || cycle%ct_budget_stride == 0
          || time >= d->tlim || cycle == d->nlim)) {
    std::ofstream out(ct_budget_file, ct_budget_started ? std::ios::app : std::ios::out);
    if (!out) {
      std::cerr << "Cannot write CT budget " << ct_budget_file << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (!ct_budget_started) {
      out << "# cycle time dt EB_start EB_end dEB ideal nonideal edge_spatial "
             "sync_rk_roundoff residual cum_dEB cum_ideal cum_nonideal "
             "cum_edge_spatial cum_sync_rk_roundoff cum_residual EB_reference "
             "llf_jump edge_other cum_llf_jump cum_edge_other\n";
    }
    out << std::setprecision(17) << cycle << " " << time << " " << pm->dt;
    for (int p : {0,1,6,2,3,4,5,7}) out << " " << total.the_array[p];
    for (Real value : ct_budget_cumulative) out << " " << value;
    out << " " << total.the_array[8] << " " << total.the_array[4]-total.the_array[8]
        << " " << ct_budget_cum_llf << " " << ct_budget_cumulative[3]-ct_budget_cum_llf;
    out << "\n";
  }
  ct_budget_started = true;
}
}  // namespace mhd
