//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rsrmhd_maxwell_ohm.cpp
//! \brief Stationary 1D and moving oblique 3D Maxwell--Ohm mode regressions.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "eos/resistive_srmhd.hpp"
#include "mhd/mhd.hpp"
#include "pgen/pgen.hpp"

namespace {

void SRRMHDMaxwellOhmErrors(ParameterInput *pin, Mesh *pm);
void InitializeMovingMode(ParameterInput *pin, Mesh *pm);
void MovingModeErrors(ParameterInput *pin, Mesh *pm);
void InitializeOperatorProbe(ParameterInput *pin, Mesh *pm);
void MaxwellOperatorProbe(ParameterInput *pin, Mesh *pm, int stage);

Real SlowEigenvalue(const Real eta, const Real wavenumber) {
  const Real discriminant = 1.0 - 4.0*SQR(eta*wavenumber);
  if (!(discriminant > 0.0)) return 0.0;
  return -2.0*eta*SQR(wavenumber)/(1.0 + sqrt(discriminant));
}

} // namespace

//----------------------------------------------------------------------------------------
//! \brief Initialize a well-prepared slow eigenmode of Maxwell plus scalar Ohm.

void ProblemGenerator::ResistiveSRMHDMaxwellOhm(ParameterInput *pin,
                                                 const bool restart) {
  const bool probe=pin->GetOrAddBoolean("problem","operator_probe",false);
  if (probe || pin->GetOrAddBoolean("problem","operator_audit",false)) {
    operator_audit_func=[pin](Mesh *pm,int stage) {
      if (stage==1 && pm->ncycle==0) MaxwellOperatorProbe(pin,pm,stage);
    };
  }
  if (probe) {
    pgen_final_func=[](ParameterInput *pin,Mesh *pm) {MaxwellOperatorProbe(pin,pm,-1);};
    if (!restart) InitializeOperatorProbe(pin,pmy_mesh_);
    return;
  }
  if (pin->GetOrAddBoolean("problem", "moving_oblique", false)) {
    pgen_final_func=MovingModeErrors;
    if (!restart) InitializeMovingMode(pin,pmy_mesh_);
    return;
  }
  pgen_final_func = SRRMHDMaxwellOhmErrors;
  if (restart) return;

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  if (pmhd == nullptr || !(pmhd->is_resistive_rel) || !(pmy_mesh_->one_d)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "rsrmhd_maxwell_ohm requires one-dimensional "
              << "resistive SRMHD" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (pmhd->use_electric_ct) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "rsrmhd_maxwell_ohm currently diagnoses the "
              << "cell-centred electric-field path only" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (pmhd->resistivity_data.model != srrmhd::ResistivityModel::uniform
      || !(pmhd->resistivity > 0.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "rsrmhd_maxwell_ohm requires positive uniform "
              << "resistivity" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  const Real amplitude = pin->GetOrAddReal("problem", "amplitude", 1.0e-4);
  const Real density = pin->GetOrAddReal("problem", "density", 1.0);
  const Real pressure = pin->GetOrAddReal("problem", "pressure", 1.0);
  const int mode = pin->GetOrAddInteger("problem", "mode_number", 1);
  const Real length = pmy_mesh_->mesh_size.x1max - pmy_mesh_->mesh_size.x1min;
  const Real wavenumber = 2.0*M_PI*mode/length;
  const Real lambda = SlowEigenvalue(pmhd->resistivity, wavenumber);
  if (!(amplitude > 0.0) || !(density > 0.0) || !(pressure > 0.0)
      || mode <= 0 || !(lambda < 0.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "rsrmhd_maxwell_ohm requires positive amplitude, "
              << "density, pressure, and mode, with 2*eta*k < 1" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmbp->nmb_thispack;
  const Real gamma = pmhd->peos->eos_data.gamma;
  const Real xmin = pmy_mesh_->mesh_size.x1min;
  auto &mbsize = pmbp->pmb->mb_size;
  auto w = pmhd->w0;
  auto u = pmhd->u0;
  auto b = pmhd->b0;
  auto bcc = pmhd->bcc0;

  Kokkos::deep_copy(b.x1f, 0.0);
  Kokkos::deep_copy(b.x2f, 0.0);
  Kokkos::deep_copy(b.x3f, 0.0);
  par_for("pgen_srr_maxwell_ohm_by", DevExeSpace(), 0, nmb-1, ks, ke,
          js, je+1, is, ie, KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x = CellCenterX(i-is, indcs.nx1, mbsize.d_view(m).x1min,
                               mbsize.d_view(m).x1max);
    b.x2f(m, k, j, i) = amplitude*cos(wavenumber*(x - xmin));
  });

  par_for("pgen_srr_maxwell_ohm", DevExeSpace(), 0, nmb-1, ks, ke, js, je,
          is, ie, KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x = CellCenterX(i-is, indcs.nx1, mbsize.d_view(m).x1min,
                               mbsize.d_view(m).x1max);
    const Real phase = wavenumber*(x - xmin);
    const Real by = amplitude*cos(phase);
    const Real ez = (lambda/wavenumber)*amplitude*sin(phase);
    w(m, IDN, k, j, i) = density;
    w(m, IVX, k, j, i) = 0.0;
    w(m, IVY, k, j, i) = 0.0;
    w(m, IVZ, k, j, i) = 0.0;
    w(m, IEN, k, j, i) = pressure/(gamma - 1.0);
    w(m, srrmhd::IRE1, k, j, i) = 0.0;
    w(m, srrmhd::IRE2, k, j, i) = 0.0;
    w(m, srrmhd::IRE3, k, j, i) = ez;
    bcc(m, IBX, k, j, i) = 0.0;
    bcc(m, IBY, k, j, i) = by;
    bcc(m, IBZ, k, j, i) = 0.0;
  });
  pmhd->peos->PrimToCons(w, bcc, u, is, ie, js, je, ks, ke);
}

namespace {

// Cartesian Fourier-basis probe. B amplitudes are specified at cell centers;
// normal face amplitudes include the inverse arithmetic-averaging factor.
void InitializeOperatorProbe(ParameterInput *pin,Mesh *pm) {
  auto *pack=pm->pmb_pack;
  auto *mhd=pack->pmhd;
  if (!pm->three_d || pm->multilevel || !mhd || !mhd->is_resistive_rel
      || mhd->use_electric_ct || !mhd->use_ars443
      || mhd->relativistic_viscosity_data.enabled) {
    std::cerr << "Operator probe requires uniform 3D CC-E/ARS443 without viscosity\n";
    std::exit(EXIT_FAILURE);
  }
  Real kv[3],ev[3],bv[3],uv[3],bf[3];
  Real v2=0;
  const auto box=pm->mesh_size;
  const Real length[3]={box.x1max-box.x1min,box.x2max-box.x2min,box.x3max-box.x3min};
  const int nx[3]={pm->mesh_indcs.nx1,pm->mesh_indcs.nx2,pm->mesh_indcs.nx3};
  const Real amp=pin->GetOrAddReal("problem","amplitude",1.e-6);
  const Real phase=pin->GetOrAddReal("problem","probe_phase",0.0);
  for (int c=0;c<3;++c) {
    const std::string suffix=std::to_string(c+1);
    const int mode=pin->GetOrAddInteger("problem","probe_mode"+suffix,4);
    kv[c]=2*M_PI*mode/length[c];
    ev[c]=amp*pin->GetOrAddReal("problem","probe_e"+suffix,0.0);
    bv[c]=amp*pin->GetOrAddReal("problem","probe_b"+suffix,0.0);
    uv[c]=pin->GetOrAddReal("problem","probe_v"+suffix,0.0);
    v2+=SQR(uv[c]);
    if (2*std::abs(mode)>=nx[c]) std::exit(EXIT_FAILURE);
    bf[c]=bv[c]/cos(M_PI*mode/nx[c]);
  }
  if (v2>=1 || amp<=0) std::exit(EXIT_FAILURE);
  for (int c=0;c<3;++c) uv[c]/=sqrt(1-v2);
  auto in=pm->mb_indcs;
  auto size=pack->pmb->mb_size;
  auto w=mhd->w0,bcc=mhd->bcc0;
  auto b=mhd->b0;
  const Real gamma=mhd->peos->eos_data.gamma;
  par_for("operator_probe_faces",DevExeSpace(),0,pack->nmb_thispack-1,
      in.ks,in.ke+1,in.js,in.je+1,in.is,in.ie+1,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    const Real x=CellCenterX(i-in.is,in.nx1,size.d_view(m).x1min,size.d_view(m).x1max)-box.x1min;
    const Real y=CellCenterX(j-in.js,in.nx2,size.d_view(m).x2min,size.d_view(m).x2max)-box.x2min;
    const Real z=CellCenterX(k-in.ks,in.nx3,size.d_view(m).x3min,size.d_view(m).x3max)-box.x3min;
    const Real theta=kv[0]*x+kv[1]*y+kv[2]*z+phase;
    b.x1f(m,k,j,i)=bf[0]*cos(theta-0.5*kv[0]*size.d_view(m).dx1);
    b.x2f(m,k,j,i)=bf[1]*cos(theta-0.5*kv[1]*size.d_view(m).dx2);
    b.x3f(m,k,j,i)=bf[2]*cos(theta-0.5*kv[2]*size.d_view(m).dx3);
  });
  par_for("operator_probe_cells",DevExeSpace(),0,pack->nmb_thispack-1,
      in.ks,in.ke,in.js,in.je,in.is,in.ie,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    const Real x=CellCenterX(i-in.is,in.nx1,size.d_view(m).x1min,size.d_view(m).x1max)-box.x1min;
    const Real y=CellCenterX(j-in.js,in.nx2,size.d_view(m).x2min,size.d_view(m).x2max)-box.x2min;
    const Real z=CellCenterX(k-in.ks,in.nx3,size.d_view(m).x3min,size.d_view(m).x3max)-box.x3min;
    const Real wave=cos(kv[0]*x+kv[1]*y+kv[2]*z+phase);
    w(m,IDN,k,j,i)=1.0;w(m,IEN,k,j,i)=1.0/(gamma-1.0);
    for (int c=0;c<3;++c) {
      w(m,IVX+c,k,j,i)=uv[c];w(m,srrmhd::IRE1+c,k,j,i)=ev[c]*wave;
    }
    bcc(m,0,k,j,i)=0.5*(b.x1f(m,k,j,i)+b.x1f(m,k,j,i+1));
    bcc(m,1,k,j,i)=0.5*(b.x2f(m,k,j,i)+b.x2f(m,k,j+1,i));
    bcc(m,2,k,j,i)=0.5*(b.x3f(m,k,j,i)+b.x3f(m,k+1,j,i));
  });
  mhd->peos->PrimToCons(w,bcc,mhd->u0,in.is,in.ie,in.js,in.je,in.ks,in.ke);
}

// Project actual native flux divergence and CT curl, separately from advective
// charge and conductive sources. No state, flux, boundary or edge is changed.
void MaxwellOperatorProbe(ParameterInput *pin,Mesh *pm,int stage) {
  auto *pack=pm->pmb_pack;auto *mhd=pack->pmhd;
  if (!pm->three_d || pm->multilevel || mhd->use_electric_ct) std::exit(EXIT_FAILURE);
  auto w=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->w0);
  auto bc=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->bcc0);
  auto f1=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->uflx.x1f);
  auto f2=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->uflx.x2f);
  auto f3=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->uflx.x3f);
  auto e1=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->efld.x1e);
  auto e2=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->efld.x2e);
  auto e3=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->efld.x3e);
  auto size=Kokkos::create_mirror_view_and_copy(HostMemSpace(),pack->pmb->mb_size.d_view);
  auto in=pm->mb_indcs;
  const auto box=pm->mesh_size;
  const Real length[3]={box.x1max-box.x1min,box.x2max-box.x2min,box.x3max-box.x3min};
  Real kv[3];
  for (int c=0;c<3;++c) kv[c]=2*M_PI*pin->GetOrAddInteger("problem","probe_mode"+std::to_string(c+1),4)/length[c];
  Real sums[48]={};
  for (int m=0;m<pack->nmb_thispack;++m)
  for (int k=in.ks;k<=in.ke;++k) for (int j=in.js;j<=in.je;++j)
  for (int i=in.is;i<=in.ie;++i) {
    const Real dx=1/size(m).dx1,dy=1/size(m).dx2,dz=1/size(m).dx3;
    const Real vol=1/(dx*dy*dz);
    const Real x=CellCenterX(i-in.is,in.nx1,size(m).x1min,size(m).x1max)-box.x1min;
    const Real y=CellCenterX(j-in.js,in.nx2,size(m).x2min,size(m).x2max)-box.x2min;
    const Real z=CellCenterX(k-in.ks,in.nx3,size(m).x3min,size(m).x3max)-box.x3min;
    const Real theta=kv[0]*x+kv[1]*y+kv[2]*z;
    Real values[24]={};
    const Real lor=sqrt(1+SQR(w(m,IVX,k,j,i))+SQR(w(m,IVY,k,j,i))+SQR(w(m,IVZ,k,j,i)));
    const Real charge=srrmhd::CellCenteredCharge(w,m,k,j,i,dx,dy,dz,true,true);
    Real ve=0;
    for (int c=0;c<3;++c) ve+=w(m,IVX+c,k,j,i)*w(m,srrmhd::IRE1+c,k,j,i)/lor;
    for (int c=0;c<3;++c) {
      const int n=srrmhd::IRE1+c,q=(c+1)%3,r=(c+2)%3;
      values[c]=w(m,n,k,j,i);values[3+c]=bc(m,c,k,j,i);
      values[6+c]=-dx*(f1(m,n,k,j,i+1)-f1(m,n,k,j,i))
                   -dy*(f2(m,n,k,j+1,i)-f2(m,n,k,j,i))
                   -dz*(f3(m,n,k+1,j,i)-f3(m,n,k,j,i));
      values[12+c]=-charge*w(m,IVX+c,k,j,i)/lor;
      const Real vxb=(w(m,IVX+q,k,j,i)*bc(m,r,k,j,i)-w(m,IVX+r,k,j,i)*bc(m,q,k,j,i))/lor;
      values[18+c]=-lor/mhd->resistivity*(values[c]+vxb-ve*w(m,IVX+c,k,j,i)/lor);
    }
    values[9]=-0.5*dy*(e3(m,k,j+1,i)+e3(m,k,j+1,i+1)-e3(m,k,j,i)-e3(m,k,j,i+1))
                +0.5*dz*(e2(m,k+1,j,i)+e2(m,k+1,j,i+1)-e2(m,k,j,i)-e2(m,k,j,i+1));
    values[10]=0.5*dx*(e3(m,k,j,i+1)+e3(m,k,j+1,i+1)-e3(m,k,j,i)-e3(m,k,j+1,i))
                -0.5*dz*(e1(m,k+1,j,i)+e1(m,k+1,j+1,i)-e1(m,k,j,i)-e1(m,k,j+1,i));
    values[11]=-0.5*dx*(e2(m,k,j,i+1)+e2(m,k+1,j,i+1)-e2(m,k,j,i)-e2(m,k+1,j,i))
                +0.5*dy*(e1(m,k,j+1,i)+e1(m,k+1,j+1,i)-e1(m,k,j,i)-e1(m,k+1,j,i));
    for (int n=0;n<24;++n) {
      sums[2*n]+=2*vol*values[n]*cos(theta);
      sums[2*n+1]-=2*vol*values[n]*sin(theta);
    }
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE,sums,48,MPI_ATHENA_REAL,MPI_SUM,MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank==0) {
    const std::string name=pin->GetString("job","basename")+(stage<0 ? "-operator-final.dat" : "-operator.dat");
    std::ofstream out(name);
    out << std::setprecision(17) << "# time " << pm->time << "\n";
    out << "# group component real imag\n";
    const char *groups[4]={"state","flux_ct","charge","relax"};
    for (int group=0;group<(stage<0 ? 1 : 4);++group)
    for (int c=0;c<6;++c) out << groups[group] << " " << c << " "
        << sums[2*(6*group+c)] << " " << sums[2*(6*group+c)+1] << "\n";
  }
}

// Independent continuum reference for a transverse Fourier mode with uniform
// velocity v parallel to k. For ehat=-khat x bhat, Maxwell and scalar Ohm give
// Bdot=-ik E, Edot=(-ik+sigma*v) B-sigma E, sigma=Gamma/eta.
// Hence s^2+sigma*s+k^2+i*k*sigma*v=0 and E/B=i*s/k.
// Fluid feedback is O(amplitude^2), checked explicitly by the final diagnostics.
struct MovingData {
  Real amplitude,density,pressure,speed,lor,k,phase_k,origin,cell_amplitude;
  int mode;
  std::complex<Real> s, electric;
};

MovingData MovingParameters(ParameterInput *pin,Mesh *pm) {
  auto *mhd=pm->pmb_pack->pmhd;
  if (mhd==nullptr) {
    std::cerr << "moving Maxwell-Ohm mode requires MHD" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  MovingData a;
  a.amplitude=pin->GetOrAddReal("problem","amplitude",1.e-6);
  a.density=pin->GetOrAddReal("problem","density",1.0);
  a.pressure=pin->GetOrAddReal("problem","pressure",1.0);
  a.speed=pin->GetOrAddReal("problem","background_speed",0.2);
  a.mode=pin->GetOrAddInteger("problem","mode_number",4);
  const auto &box=pm->mesh_size;
  const Real length=box.x1max-box.x1min;
  if (!pm->three_d || pm->multilevel || std::abs(a.speed)>=1.0 || a.mode<=0
      || a.amplitude<=0.0 || a.density<=0.0 || a.pressure<=0.0
      || std::abs(box.x2max-box.x2min-length)>1.e-12
      || std::abs(box.x3max-box.x3min-length)>1.e-12
      || pm->mesh_indcs.nx1!=pm->mesh_indcs.nx2
      || pm->mesh_indcs.nx1!=pm->mesh_indcs.nx3
      || 2*a.mode>=pm->mesh_indcs.nx1
      || (mhd->is_resistive_rel
          && mhd->resistivity_data.model!=srrmhd::ResistivityModel::uniform)
      || mhd->use_electric_ct || mhd->relativistic_viscosity_data.enabled) {
    std::cerr << "moving Maxwell-Ohm mode requires a uniform cubic 3D ideal or "
                 "cell-E resistive box, no viscosity, and |speed|<1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  a.lor=1.0/sqrt(1.0-SQR(a.speed));
  a.phase_k=2.0*M_PI*a.mode/length;
  a.k=sqrt(3.0)*a.phase_k;
  a.origin=box.x1min+box.x2min+box.x3min;
  a.cell_amplitude=a.amplitude*cos(M_PI*a.mode/pm->mesh_indcs.nx1);
  const std::complex<Real> imaginary(0.0,1.0);
  if (mhd->is_resistive_rel) {
    const Real sigma=a.lor/mhd->resistivity;
    const auto q=SQR(a.k)+imaginary*a.k*sigma*a.speed;
    a.s=-2.0*q/(sigma+std::sqrt(sigma*sigma-4.0*q));
  } else {
    a.s=-imaginary*a.k*a.speed;
  }
  a.electric=imaginary*a.s/a.k;
  return a;
}

void InitializeMovingMode(ParameterInput *pin,Mesh *pm) {
  auto *pack=pm->pmb_pack;
  auto *mhd=pack->pmhd;
  const auto data=MovingParameters(pin,pm);
  const Real amplitude=data.amplitude, cell_amp=data.cell_amplitude;
  const Real phase_k=data.phase_k, origin=data.origin;
  const Real ere=data.electric.real(), eim=data.electric.imag();
  const Real density=data.density, pressure=data.pressure;
  const Real ux=data.lor*data.speed/sqrt(3.0);
  const Real gamma=mhd->peos->eos_data.gamma;
  const bool resistive=mhd->is_resistive_rel;
  auto in=pm->mb_indcs;
  auto size=pack->pmb->mb_size;
  auto b=mhd->b0;
  auto bcc=mhd->bcc0, w=mhd->w0;
  Kokkos::deep_copy(b.x1f,0.0);
  Kokkos::deep_copy(b.x2f,0.0);
  Kokkos::deep_copy(b.x3f,0.0);
  par_for("moving_mode_faces",DevExeSpace(),0,pack->nmb_thispack-1,
      in.ks,in.ke+1,in.js,in.je+1,in.is,in.ie+1,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    const Real x=CellCenterX(i-in.is,in.nx1,size.d_view(m).x1min,size.d_view(m).x1max);
    const Real y=CellCenterX(j-in.js,in.nx2,size.d_view(m).x2min,size.d_view(m).x2max);
    const Real z=CellCenterX(k-in.ks,in.nx3,size.d_view(m).x3min,size.d_view(m).x3max);
    const Real xf=LeftEdgeX(i-in.is,in.nx1,size.d_view(m).x1min,size.d_view(m).x1max);
    const Real yf=LeftEdgeX(j-in.js,in.nx2,size.d_view(m).x2min,size.d_view(m).x2max);
    b.x1f(m,k,j,i)=amplitude*cos(phase_k*(xf+y+z-origin))/sqrt(2.0);
    b.x2f(m,k,j,i)=-amplitude*cos(phase_k*(x+yf+z-origin))/sqrt(2.0);
  });
  par_for("moving_mode_cells",DevExeSpace(),0,pack->nmb_thispack-1,
      in.ks,in.ke,in.js,in.je,in.is,in.ie,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    const Real x=CellCenterX(i-in.is,in.nx1,size.d_view(m).x1min,size.d_view(m).x1max);
    const Real y=CellCenterX(j-in.js,in.nx2,size.d_view(m).x2min,size.d_view(m).x2max);
    const Real z=CellCenterX(k-in.ks,in.nx3,size.d_view(m).x3min,size.d_view(m).x3max);
    const Real phase=phase_k*(x+y+z-origin);
    w(m,IDN,k,j,i)=density;
    w(m,IEN,k,j,i)=pressure/(gamma-1.0);
    w(m,IVX,k,j,i)=ux; w(m,IVY,k,j,i)=ux; w(m,IVZ,k,j,i)=ux;
    const Real electric=cell_amp*(ere*cos(phase)-eim*sin(phase))/sqrt(6.0);
    if (resistive) {
      w(m,srrmhd::IRE1,k,j,i)=-electric;
      w(m,srrmhd::IRE2,k,j,i)=-electric;
      w(m,srrmhd::IRE3,k,j,i)=2.0*electric;
    }
    bcc(m,0,k,j,i)=0.5*(b.x1f(m,k,j,i)+b.x1f(m,k,j,i+1));
    bcc(m,1,k,j,i)=0.5*(b.x2f(m,k,j,i)+b.x2f(m,k,j+1,i));
    bcc(m,2,k,j,i)=0.0;
  });
  mhd->peos->PrimToCons(w,bcc,mhd->u0,in.is,in.ie,in.js,in.je,in.ks,in.ke);
}

void MovingModeErrors(ParameterInput *pin,Mesh *pm) {
  const auto a=MovingParameters(pin,pm);
  auto *pack=pm->pmb_pack;
  auto *mhd=pack->pmhd;
  auto in=pm->mb_indcs;
  const Real gamma=mhd->peos->eos_data.gamma;
  auto w=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->w0);
  auto b=Kokkos::create_mirror_view_and_copy(HostMemSpace(),mhd->bcc0);
  auto size=pack->pmb->mb_size.h_view;
  Real sum[6]={};  // B cos/sin, E cos/sin, nonideal E norm, volume
  Real maxes[3]={};
  for (int m=0;m<pack->nmb_thispack;++m) {
    const Real vol=size(m).dx1*size(m).dx2*size(m).dx3;
    for (int k=in.ks;k<=in.ke;++k) for (int j=in.js;j<=in.je;++j)
    for (int i=in.is;i<=in.ie;++i) {
      const Real x=CellCenterX(i-in.is,in.nx1,size(m).x1min,size(m).x1max);
      const Real y=CellCenterX(j-in.js,in.nx2,size(m).x2min,size(m).x2max);
      const Real z=CellCenterX(k-in.ks,in.nx3,size(m).x3min,size(m).x3max);
      const Real phase=a.phase_k*(x+y+z-a.origin);
      const Real bm=(b(m,0,k,j,i)-b(m,1,k,j,i))/sqrt(2.0);
      Real v[3],vxb[3],electric[3];
      Real lor=sqrt(1.0+SQR(w(m,IVX,k,j,i))+SQR(w(m,IVY,k,j,i))+SQR(w(m,IVZ,k,j,i)));
      for (int c=0;c<3;++c) v[c]=w(m,IVX+c,k,j,i)/lor;
      for (int c=0;c<3;++c) {
        vxb[c]=v[(c+1)%3]*b(m,(c+2)%3,k,j,i)-v[(c+2)%3]*b(m,(c+1)%3,k,j,i);
        electric[c]=mhd->is_resistive_rel ? w(m,srrmhd::IRE1+c,k,j,i) : -vxb[c];
        sum[4]+=vol*SQR(electric[c]+vxb[c]);
        maxes[0]=std::max(maxes[0],std::abs(v[c]-a.speed/sqrt(3.0)));
      }
      const Real em=(-electric[0]-electric[1]+2.0*electric[2])/sqrt(6.0);
      sum[0]+=2.0*vol*bm*cos(phase); sum[1]+=2.0*vol*bm*sin(phase);
      sum[2]+=2.0*vol*em*cos(phase); sum[3]+=2.0*vol*em*sin(phase);
      sum[5]+=vol;
      maxes[1]=std::max(maxes[1],std::abs(w(m,IDN,k,j,i)-a.density));
      maxes[2]=std::max(maxes[2],std::abs((gamma-1.0)*w(m,IEN,k,j,i)-a.pressure));
    }
  }
  int failures=pm->ecounter.neos_fail;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE,sum,6,MPI_ATHENA_REAL,MPI_SUM,MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE,maxes,3,MPI_ATHENA_REAL,MPI_MAX,MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE,&failures,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
#endif
  const std::complex<Real> magnetic(sum[0]/sum[5],-sum[1]/sum[5]);
  const std::complex<Real> electric(sum[2]/sum[5],-sum[3]/sum[5]);
  const auto exact=a.cell_amplitude*std::exp(a.s*pm->time);
  const Real ratio=std::abs(magnetic)/std::abs(exact);
  const Real phase_error=std::arg(magnetic/exact);
  const Real decay=pm->time>0.0 ? -log(std::abs(magnetic)/a.cell_amplitude)/pm->time : 0.0;
  if (global_variable::my_rank==0) {
    std::ofstream out(pin->GetString("job","basename")+"-moving.dat");
    out << "# nx cycle time eta speed mode s_real s_imag B_ratio phase_error "
           "E_relative_error decay_rate excess_decay dv drho dp failures nonideal_rms\n";
    out << std::setprecision(17) << pm->mesh_indcs.nx1 << " " << pm->ncycle << " "
        << pm->time << " " << (mhd->is_resistive_rel ? mhd->resistivity : 0.0)
        << " " << a.speed << " " << a.mode << " " << a.s.real() << " " << a.s.imag()
        << " " << ratio << " " << phase_error << " "
        << std::abs(electric-a.electric*exact)/std::abs(a.electric*exact)
        << " " << decay << " " << decay+a.s.real();
    for (Real v:maxes) out << " " << v;
    out << " " << failures << " " << sqrt(sum[4]/sum[5]) << "\n";
  }
}

//----------------------------------------------------------------------------------------
//! \brief Project the accepted fields onto the analytic Fourier eigenmode.

void SRRMHDMaxwellOhmErrors(ParameterInput *pin, Mesh *pm) {
  auto *pmhd = pm->pmb_pack->pmhd;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, ks = indcs.ks;
  const int nx1_global = pm->mesh_indcs.nx1;
  const Real amplitude = pin->GetOrAddReal("problem", "amplitude", 1.0e-4);
  const Real density = pin->GetOrAddReal("problem", "density", 1.0);
  const Real pressure = pin->GetOrAddReal("problem", "pressure", 1.0);
  const int mode = pin->GetOrAddInteger("problem", "mode_number", 1);
  const Real xmin = pm->mesh_size.x1min;
  const Real length = pm->mesh_size.x1max - xmin;
  const Real wavenumber = 2.0*M_PI*mode/length;
  const Real eta = pmhd->resistivity;
  const Real lambda = SlowEigenvalue(eta, wavenumber);
  const Real gamma = pmhd->peos->eos_data.gamma;
  auto w = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmhd->w0);
  auto bcc = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmhd->bcc0);
  auto mbsize = pm->pmb_pack->pmb->mb_size.h_view;

  Real b_amplitude = 0.0;
  Real e_amplitude = 0.0;
  Real velocity_max = 0.0;
  Real density_error = 0.0;
  Real pressure_error = 0.0;
  for (int m = 0; m < pm->pmb_pack->nmb_thispack; ++m) {
    const Real dx = mbsize(m).dx1;
    const Real projection_weight = 2.0*dx/length;
    for (int i = is; i <= ie; ++i) {
      const Real x = CellCenterX(i-is, indcs.nx1, mbsize(m).x1min,
                                 mbsize(m).x1max);
      const Real phase = wavenumber*(x - xmin);
      b_amplitude += projection_weight*bcc(m, IBY, ks, js, i)*cos(phase);
      e_amplitude += projection_weight*w(m, srrmhd::IRE3, ks, js, i)*sin(phase);
      velocity_max = std::max(velocity_max, std::abs(w(m, IVX, ks, js, i)));
      velocity_max = std::max(velocity_max, std::abs(w(m, IVY, ks, js, i)));
      velocity_max = std::max(velocity_max, std::abs(w(m, IVZ, ks, js, i)));
      density_error = std::max(density_error,
                               std::abs(w(m, IDN, ks, js, i) - density));
      const Real local_pressure = (gamma - 1.0)*w(m, IEN, ks, js, i);
      pressure_error = std::max(pressure_error,
                                std::abs(local_pressure - pressure));
    }
  }
#if MPI_PARALLEL_ENABLED
  Real projections[2] = {b_amplitude, e_amplitude};
  Real maxima[3] = {velocity_max, density_error, pressure_error};
  MPI_Allreduce(MPI_IN_PLACE, projections, 2, MPI_ATHENA_REAL, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, maxima, 3, MPI_ATHENA_REAL, MPI_MAX,
                MPI_COMM_WORLD);
  b_amplitude = projections[0];
  e_amplitude = projections[1];
  velocity_max = maxima[0];
  density_error = maxima[1];
  pressure_error = maxima[2];
#endif
  int failures = pm->ecounter.neos_fail;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif

  const Real b_exact = amplitude*exp(lambda*pm->time);
  const Real e_exact = (lambda/wavenumber)*b_exact;
  const Real h = pm->time/eta;
  const Real b_ratio = b_amplitude/b_exact;
  const Real e_ratio = e_amplitude/e_exact;
  const Real ohm_ratio = e_amplitude/(-eta*wavenumber*b_amplitude);
  if (global_variable::my_rank == 0) {
    const std::string basename = pin->GetString("job", "basename");
    std::ofstream errors(basename + "-errs.dat");
    errors << "# Nx1 Ncycle time eta h k lambda B B_exact E E_exact "
           << "B_ratio E_ratio E_over_etaJ vmax drho dp failures\n";
    errors << std::setprecision(17) << nx1_global << " " << pm->ncycle << " "
           << pm->time << " " << eta << " " << h << " " << wavenumber << " "
           << lambda << " " << b_amplitude << " " << b_exact << " "
           << e_amplitude << " " << e_exact << " " << b_ratio << " "
           << e_ratio << " " << ohm_ratio << " " << velocity_max << " "
           << density_error << " " << pressure_error << " " << failures << "\n";
  }
}

} // namespace
