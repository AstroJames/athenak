#ifndef MHD_CT_OPERATOR_AUDIT_HPP_
#define MHD_CT_OPERATOR_AUDIT_HPP_
// Read-only capture at the actual reconstructed interfaces. No evolution flux
// is changed. Channels hold seven electric-field variants (Ez,Ey in the local
// cyclic basis), then the resistive and ideal mass fluxes for corner upwinding.
#include "athena.hpp"
#include "eos/resistive_srmhd.hpp"
#include "mhd/rsolvers/llf_mhd_singlestate.hpp"

namespace mhd {
KOKKOS_INLINE_FUNCTION
void CaptureCTAuditFaces(TeamMember_t const &member, const EOS_Data &eos,
    int phase, const DvceArray5D<Real> &audit, int m, int k, int j,
    int il, int iu, int ivx, const ScrArray2D<Real> &wl,
    const ScrArray2D<Real> &wr, const ScrArray2D<Real> &bl,
    const ScrArray2D<Real> &br, const DvceArray4D<Real> &bn,
    const DvceArray5D<Real> &flux, const DvceArray4D<Real> &ez,
    const DvceArray4D<Real> &ey) {
  const int axis = ivx-IVX, q=(axis+1)%3, r=(axis+2)%3;
  par_for_inner(member, il, iu, [&](int i) {
    const Real normal = bn(m,k,j,i);
    if (phase == 3) {
      audit(m,0,k,j,i)=0.5*(br(q,i)-bl(q,i));
      audit(m,1,k,j,i)=-0.5*(br(r,i)-bl(r,i));
      return;
    }
    const Real elz = wl(srrmhd::IRE1+r,i), erz = wr(srrmhd::IRE1+r,i);
    const Real ely = wl(srrmhd::IRE1+q,i), ery = wr(srrmhd::IRE1+q,i);
    if (phase == 2) {
      audit(m,10,k,j,i) = ez(m,k,j,i);
      audit(m,11,k,j,i) = ey(m,k,j,i);
      audit(m,12,k,j,i) = 0.5*(elz+erz);
      audit(m,13,k,j,i) = 0.5*(ely+ery);
      return;
    }
    MHDPrim1D l, rr;
    l.d=wl(IDN,i); rr.d=wr(IDN,i);
    l.e=wl(IEN,i); rr.e=wr(IEN,i);
    l.vx=wl(ivx,i); rr.vx=wr(ivx,i);
    l.vy=wl(IVX+q,i); rr.vy=wr(IVX+q,i);
    l.vz=wl(IVX+r,i); rr.vz=wr(IVX+r,i);
    l.by=bl(q,i); rr.by=br(q,i);
    l.bz=bl(r,i); rr.bz=br(r,i);
    MHDCons1D ideal_flux;
    SingleStateLLF_SRMHD(l, rr, normal, eos, ideal_flux);
    const Real gl=sqrt(1.0+SQR(l.vx)+SQR(l.vy)+SQR(l.vz));
    const Real gr=sqrt(1.0+SQR(rr.vx)+SQR(rr.vy)+SQR(rr.vz));
    const Real center_z=0.5*((l.vy*normal-l.vx*l.by)/gl
                              +(rr.vy*normal-rr.vx*rr.by)/gr);
    const Real center_y=0.5*((l.vx*l.bz-l.vz*normal)/gl
                              +(rr.vx*rr.bz-rr.vz*normal)/gr);
    const Real jump_z=0.5*(rr.by-l.by), jump_y=-0.5*(rr.bz-l.bz);
    audit(m,0,k,j,i)=ideal_flux.by;
    audit(m,1,k,j,i)=ideal_flux.bz;
    audit(m,2,k,j,i)=center_z;
    audit(m,3,k,j,i)=center_y;
    // Diagnostic combination only: ideal physical field with c=1 jump damping.
    audit(m,4,k,j,i)=center_z+jump_z;
    audit(m,5,k,j,i)=center_y+jump_y;
    audit(m,6,k,j,i)=ez(m,k,j,i);
    audit(m,7,k,j,i)=ey(m,k,j,i);
    audit(m,8,k,j,i)=0.5*(elz+erz);
    audit(m,9,k,j,i)=0.5*(ely+ery);
    audit(m,14,k,j,i)=flux(m,IDN,k,j,i);
    audit(m,15,k,j,i)=ideal_flux.d;
  });
}
}  // namespace mhd
#endif  // MHD_CT_OPERATOR_AUDIT_HPP_
