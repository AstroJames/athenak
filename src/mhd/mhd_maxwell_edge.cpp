//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Licensed under the 3-clause BSD License, see LICENSE file for details.
//========================================================================================
//! \file mhd_maxwell_edge.cpp
//! \brief Maxwell-wave edge construction for independently evolved cell E.
//!
//! For cyclic (c,q,r), E_c at the common edge is the mean of four reconstructed
//! face electric fields plus (Delta_q B_r - Delta_r B_q)/2. Magnetic jumps use
//! native face-normal B, not its cell average. These are the unit-speed Maxwell
//! characteristic jumps; there is no fluid-direction selector or tunable damping.
//! In a one-dimensional limit this reduces to the existing LLF face field.

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "mhd/mhd.hpp"
#include "mhd/maxwell_edge.hpp"

namespace mhd {

// Reserve stage data before flux reconstruction and FOFC. The GS stencil fits
// within the LLF face sweep. Maxwell also needs a wider transverse halo.
void MHD::PrepareMaxwellEdgeData() {
  const int nmb = pmy_pack->nmb_thispack;
  // The conserved/primitive and FOFC arrays may reserve more blocks than this
  // rank currently owns. Match that capacity for the stage-mask deep copy.
  const int nmb_alloc = w0.extent_int(0);
  const int n1 = w0.extent_int(4), n2 = w0.extent_int(3), n3 = w0.extent_int(2);
  if (maxwell_fofc.extent_int(0) != nmb_alloc || maxwell_fofc.extent_int(1) != n3
      || maxwell_fofc.extent_int(2) != n2 || maxwell_fofc.extent_int(3) != n1) {
    Kokkos::realloc(maxwell_fofc, nmb_alloc, n3, n2, n1);
    if (!use_fofc) Kokkos::deep_copy(maxwell_fofc, false);
  }
  if (pmy_pack->pmesh->one_d) return;

  if (maxwell_face_e.x1f.extent_int(0) != nmb
      || maxwell_face_e.x1f.extent_int(2) != n3
      || maxwell_face_e.x1f.extent_int(3) != n2
      || maxwell_face_e.x1f.extent_int(4) != n1+1) {
    Kokkos::realloc(maxwell_face_e.x1f, nmb, 2, n3, n2, n1+1);
    Kokkos::realloc(maxwell_face_e.x2f, nmb, 2, n3, n2+1, n1);
    Kokkos::realloc(maxwell_face_e.x3f, nmb, 2, n3+1, n2, n1);
  }
  if (use_gs_c) return;  // LLF_SRR saves the adjacent face means directly.
  const auto &in = pmy_pack->pmesh->mb_indcs;
  const bool three_d = pmy_pack->pmesh->three_d;
  const auto recon = recon_method;
  // WENO's two interface states need transverse offsets -3 through +2.
  // At the upper active edge this reaches the third transverse ghost cell.
  const int halo = (recon == ReconstructionMethod::wenoz ? 3
                   : recon == ReconstructionMethod::plm ? 2 : 1);
  const int kl = three_d ? in.ks-halo : in.ks;
  const int ku = three_d ? in.ke+halo : in.ke;
  auto w = w0;
  auto f1 = maxwell_face_e.x1f;
  auto f2 = maxwell_face_e.x2f;
  auto f3 = maxwell_face_e.x3f;
  par_for("maxwell_face_e1", DevExeSpace(), 0, nmb-1,
          kl, ku, in.js-halo, in.je+halo, in.is, in.ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real left, right;
    MaxwellEdgeStates(w, srrmhd::IRE3, m, k, j, i, 0, recon, left, right);
    f1(m,0,k,j,i) = 0.5*(left+right);
    MaxwellEdgeStates(w, srrmhd::IRE2, m, k, j, i, 0, recon, left, right);
    f1(m,1,k,j,i) = 0.5*(left+right);
  });
  par_for("maxwell_face_e2", DevExeSpace(), 0, nmb-1,
          kl, ku, in.js, in.je+1, in.is-halo, in.ie+halo,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real left, right;
    MaxwellEdgeStates(w, srrmhd::IRE1, m, k, j, i, 1, recon, left, right);
    f2(m,0,k,j,i) = 0.5*(left+right);
    MaxwellEdgeStates(w, srrmhd::IRE3, m, k, j, i, 1, recon, left, right);
    f2(m,1,k,j,i) = 0.5*(left+right);
  });
  if (three_d) {
    par_for("maxwell_face_e3", DevExeSpace(), 0, nmb-1,
            in.ks, in.ke+1, in.js-halo, in.je+halo, in.is-halo, in.ie+halo,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real left, right;
      MaxwellEdgeStates(w, srrmhd::IRE2, m, k, j, i, 2, recon, left, right);
      f3(m,0,k,j,i) = 0.5*(left+right);
      MaxwellEdgeStates(w, srrmhd::IRE1, m, k, j, i, 2, recon, left, right);
      f3(m,1,k,j,i) = 0.5*(left+right);
    });
  }
}

void MHD::MaxwellCornerE(DvceEdgeFld4D<Real> &out) {
  const auto &in = pmy_pack->pmesh->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
  const auto recon = recon_method;
  auto w = w0;
  auto flags = maxwell_fofc;
  const bool gs_c = use_gs_c;
  auto f1 = maxwell_face_e.x1f, f2 = maxwell_face_e.x2f, f3 = maxwell_face_e.x3f;
  auto b = b0;
  auto e = out;
  if (pmy_pack->pmesh->two_d) {
    const int ks = in.ks, ke = in.ke;
    auto e1f = e1x2, e2f = e2x1;
    // In 2D, E1 and E2 coincide with native face values. Copy them to both
    // degenerate z planes exactly as in the original CornerE implementation.
    par_for("maxwell_corner_e1_2d", DevExeSpace(), 0, nmb-1,
            in.js, in.je+1, in.is, in.ie,
    KOKKOS_LAMBDA(int m, int j, int i) {
      e.x1e(m,ks,j,i) = e1f(m,ks,j,i);
      e.x1e(m,ke+1,j,i) = e1f(m,ks,j,i);
    });
    par_for("maxwell_corner_e2_2d", DevExeSpace(), 0, nmb-1,
            in.js, in.je, in.is, in.ie+1,
    KOKKOS_LAMBDA(int m, int j, int i) {
      e.x2e(m,ks,j,i) = e2f(m,ks,j,i);
      e.x2e(m,ke+1,j,i) = e2f(m,ks,j,i);
    });
  } else if (pmy_pack->pmesh->three_d) {
    par_for("maxwell_corner_e1", DevExeSpace(), 0, nmb-1,
            in.ks, in.ke+1, in.js, in.je+1, in.is, in.ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      e.x1e(m,k,j,i) = MaxwellEdgeValue(w, flags, f2, f3, b.x2f, b.x3f,
                                       m, k, j, i, 0, recon, gs_c);
    });
    par_for("maxwell_corner_e2", DevExeSpace(), 0, nmb-1,
            in.ks, in.ke+1, in.js, in.je, in.is, in.ie+1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      e.x2e(m,k,j,i) = MaxwellEdgeValue(w, flags, f3, f1, b.x3f, b.x1f,
                                       m, k, j, i, 1, recon, gs_c);
    });
  } else {
    return;  // Native 1D CornerE remains the face-to-edge copy.
  }
  par_for("maxwell_corner_e3", DevExeSpace(), 0, nmb-1,
          in.ks, in.ke, in.js, in.je+1, in.is, in.ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    e.x3e(m,k,j,i) = MaxwellEdgeValue(w, flags, f1, f2, b.x1f, b.x2f,
                                     m, k, j, i, 2, recon, gs_c);
  });
}

}  // namespace mhd
