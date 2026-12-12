#ifndef MHD_MAXWELL_EDGE_HPP_
#define MHD_MAXWELL_EDGE_HPP_
//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Licensed under the 3-clause BSD License, see LICENSE file for details.
//========================================================================================
//! \file maxwell_edge.hpp
//! \brief Scalar reconstructions and the unit-speed Maxwell edge electric field.

#include "athena.hpp"
#include "eos/resistive_srmhd.hpp"
#include "reconstruct/plm.hpp"
#include "reconstruct/wenoz.hpp"

namespace mhd {

KOKKOS_INLINE_FUNCTION
Real MaxwellEdgeSample(const DvceArray4D<Real> &v, int component,
                       int m, int k, int j, int i, int axis, int offset) {
  (void)component;
  return v(m, k + (axis == 2 ? offset : 0), j + (axis == 1 ? offset : 0),
           i + (axis == 0 ? offset : 0));
}

KOKKOS_INLINE_FUNCTION
Real MaxwellEdgeSample(const DvceArray5D<Real> &v, int component,
                       int m, int k, int j, int i, int axis, int offset) {
  return v(m, component, k + (axis == 2 ? offset : 0),
           j + (axis == 1 ? offset : 0), i + (axis == 0 ? offset : 0));
}

// The interface lies between samples -1 and 0. The same scalar reconstruction
// is used normal to a face and transverse to an edge. E is not subject to the
// density/pressure floors applied by the primitive reconstruction wrappers.
template<typename View>
KOKKOS_INLINE_FUNCTION
void MaxwellEdgeStates(const View &v, int component, int m, int k, int j, int i,
                       int axis, ReconstructionMethod recon, Real &left, Real &right) {
  const Real c = MaxwellEdgeSample(v, component, m, k, j, i, axis, -1);
  const Real d = MaxwellEdgeSample(v, component, m, k, j, i, axis, 0);
  if (recon == ReconstructionMethod::dc) {
    left = c;
    right = d;
    return;
  }
  const Real b = MaxwellEdgeSample(v, component, m, k, j, i, axis, -2);
  const Real e = MaxwellEdgeSample(v, component, m, k, j, i, axis, 1);
  Real unused;
  if (recon == ReconstructionMethod::plm) {
    PLM(b, c, d, left, unused);
    PLM(c, d, e, unused, right);
  } else {  // WENO-Z; constructor rejects unsupported reconstruction methods.
    const Real a = MaxwellEdgeSample(v, component, m, k, j, i, axis, -3);
    const Real f = MaxwellEdgeSample(v, component, m, k, j, i, axis, 2);
    WENOZ(a, b, c, d, e, left, unused);
    WENOZ(b, c, d, e, f, unused, right);
  }
}

// For cyclic (c,q,r), a c-directed edge touches four cells with q/r offsets
// (0,0),(-1,0),(0,-1),(-1,-1). If any of them requires FOFC, use the donor-cell
// Maxwell edge field. Thus correcting a face cannot leave a high-order edge
// reconstruction around the same troubled cell.
KOKKOS_INLINE_FUNCTION
Real MaxwellEdgeValue(const DvceArray5D<Real> &w, const DvceArray4D<bool> &flags,
                      const DvceArray5D<Real> &eq, const DvceArray5D<Real> &er,
                      const DvceArray4D<Real> &bq, const DvceArray4D<Real> &br,
                      int m, int k, int j, int i, int c,
                      ReconstructionMethod recon, bool gs_c) {
  const int q = (c+1)%3, r = (c+2)%3;
  const int iq = i-(q == 0), jq = j-(q == 1), kq = k-(q == 2);
  const int ir = i-(r == 0), jr = j-(r == 1), kr = k-(r == 2);
  const int iqr = iq-(r == 0), jqr = jq-(r == 1), kqr = kq-(r == 2);
  const bool first_order = flags(m,k,j,i) || flags(m,kq,jq,iq)
                       || flags(m,kr,jr,ir) || flags(m,kqr,jqr,iqr);
  Real eql, eqr, erl, err, bql, bqr, brl, brr;
  if (first_order) {
    const Real e00 = w(m,srrmhd::IRE1+c,k,j,i);
    const Real eq0 = w(m,srrmhd::IRE1+c,kq,jq,iq);
    const Real e0r = w(m,srrmhd::IRE1+c,kr,jr,ir);
    const Real eqr_cell = w(m,srrmhd::IRE1+c,kqr,jqr,iqr);
    // Four-cell mean, grouped like the ordinary donor face means so forced
    // fallback reduces to the donor-cell edge construction term by term.
    eql = 0.5*(eqr_cell + e0r);
    eqr = 0.5*(eq0 + e00);
    erl = 0.5*(eqr_cell + eq0);
    err = 0.5*(e0r + e00);
    bql = MaxwellEdgeSample(bq, 0, m, k, j, i, r, -1);
    bqr = MaxwellEdgeSample(bq, 0, m, k, j, i, r, 0);
    brl = MaxwellEdgeSample(br, 0, m, k, j, i, q, -1);
    brr = MaxwellEdgeSample(br, 0, m, k, j, i, q, 0);
  } else {
    // Component 0 on a q face is E_(q+2)=E_c; component 1 on an r face
    // is E_(r+1)=E_c. Both are undamped means from normal reconstruction.
    if (gs_c) {
      // Symmetric GS transverse differences give half the sum of incident
      // undamped face means minus the four-cell mean. Add native jumps once.
      const int v = srrmhd::IRE1+c;
      const Real faces = eq(m,0,kr,jr,ir) + eq(m,0,k,j,i)
                       + er(m,1,kq,jq,iq) + er(m,1,k,j,i);
      const Real cells = w(m,v,kqr,jqr,iqr) + w(m,v,kq,jq,iq)
                       + w(m,v,kr,jr,ir) + w(m,v,k,j,i);
      MaxwellEdgeStates(bq, 0, m, k, j, i, r, recon, bql, bqr);
      MaxwellEdgeStates(br, 0, m, k, j, i, q, recon, brl, brr);
      return (0.5*faces - 0.25*cells) + (0.5*(brr-brl) - 0.5*(bqr-bql));
    }
    MaxwellEdgeStates(eq, 0, m, k, j, i, r, recon, eql, eqr);
    MaxwellEdgeStates(er, 1, m, k, j, i, q, recon, erl, err);
    MaxwellEdgeStates(bq, 0, m, k, j, i, r, recon, bql, bqr);
    MaxwellEdgeStates(br, 0, m, k, j, i, q, recon, brl, brr);
  }
  return 0.25*(eql + eqr + erl + err) + 0.5*(brr-brl) - 0.5*(bqr-bql);
}

}  // namespace mhd
#endif  // MHD_MAXWELL_EDGE_HPP_
