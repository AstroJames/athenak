// Read-only stage and accepted-E balances for the ARS443 dynamo diagnostic.
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <iostream>
#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "eos/resistive_srmhd.hpp"
#include "mhd.hpp"

namespace mhd {
namespace {
template<typename W,typename B>
KOKKOS_INLINE_FUNCTION
void PhysicalOhm(const W &w,const B &b,Real eta,int m,int k,int j,int i,
                 Real source[3],Real &qohm) {
  const Real lor=sqrt(1+SQR(w(m,IVX,k,j,i))+SQR(w(m,IVY,k,j,i))+SQR(w(m,IVZ,k,j,i)));
  Real v[3],e[3],ve=0,delta2=0;
  for (int c=0;c<3;++c) {
    v[c]=w(m,IVX+c,k,j,i)/lor;e[c]=w(m,srrmhd::IRE1+c,k,j,i);ve+=v[c]*e[c];
  }
  for (int c=0;c<3;++c) {
    const int q=(c+1)%3,r=(c+2)%3;
    const Real delta=e[c]+v[q]*b(m,r,k,j,i)-v[r]*b(m,q,k,j,i);
    source[c]=-lor/eta*(delta-ve*v[c]);delta2+=SQR(delta);
  }
  qohm=SQR(lor)*(delta2-SQR(ve))/eta;
}
}  // namespace

bool MHD::EMStageAuditActive() const {
  const int cycle=pmy_pack->pmesh->ncycle+1;
  return em_stage_audit && cycle>=em_audit_first && cycle<=em_audit_last
      && (cycle==em_audit_first || cycle%em_audit_stride==0);
}

void MHD::CaptureEMFlux(Driver *d,int stage) {
  (void)d;
  if (!EMStageAuditActive()) return;
  if (resistivity_data.model!=srrmhd::ResistivityModel::uniform || presist || pbier) {
    std::cerr << "EM stage audit currently requires uniform eta and no extra EM terms\n";
    std::exit(EXIT_FAILURE);
  }
  auto &in=pmy_pack->pmesh->mb_indcs;
  const int nmb=pmy_pack->nmb_thispack;
  if (!em_audit_state.is_allocated()) {
    const int n1=w0.extent_int(4),n2=w0.extent_int(3),n3=w0.extent_int(2);
    Kokkos::realloc(em_audit_state,nmb,12,n3,n2,n1);
    Kokkos::realloc(em_audit_f,4,nmb,6,n3,n2,n1);
    Kokkos::realloc(em_audit_r,4,nmb,3,n3,n2,n1);
    Kokkos::realloc(em_audit_input,4,nmb,7,n3,n2,n1);
  }
  auto start=em_audit_state;auto f=em_audit_f,input=em_audit_input;
  auto w=w0;auto f1=uflx.x1f,f2=uflx.x2f,f3=uflx.x3f;
  auto size=pmy_pack->pmb->mb_size;
  const int s=stage-1;
  par_for("em_audit_flux",DevExeSpace(),0,nmb-1,in.ks,in.ke,in.js,in.je,in.is,in.ie,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    const Real dx=1/size.d_view(m).dx1,dy=1/size.d_view(m).dx2,dz=1/size.d_view(m).dx3;
    const Real q=srrmhd::CellCenteredCharge(w,m,k,j,i,dx,dy,dz,true,true);
    const Real lor=sqrt(1+SQR(w(m,IVX,k,j,i))+SQR(w(m,IVY,k,j,i))+SQR(w(m,IVZ,k,j,i)));
    for (int c=0;c<3;++c) {
      const int n=srrmhd::IRE1+c;
      f(s,m,c,k,j,i)=-dx*(f1(m,n,k,j,i+1)-f1(m,n,k,j,i))
                    -dy*(f2(m,n,k,j+1,i)-f2(m,n,k,j,i))
                    -dz*(f3(m,n,k+1,j,i)-f3(m,n,k,j,i));
      f(s,m,3+c,k,j,i)=-q*w(m,IVX+c,k,j,i)/lor;
      input(s,m,c,k,j,i)=w(m,n,k,j,i);
      if (s==0) start(m,c,k,j,i)=w(m,n,k,j,i);
    }
  });
}

void MHD::CaptureEMStar(Driver *d,int stage) {
  (void)d;(void)stage;
  if (!EMStageAuditActive()) return;
  auto &in=pmy_pack->pmesh->mb_indcs;auto state=em_audit_state,u=u0;
  par_for("em_audit_star",DevExeSpace(),0,pmy_pack->nmb_thispack-1,
      in.ks,in.ke,in.js,in.je,in.is,in.ie,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    for (int c=0;c<3;++c) state(m,3+c,k,j,i)=u(m,srrmhd::IRE1+c,k,j,i);
  });
}

void MHD::CaptureEMImplicit(Driver *d,int stage) {
  (void)d;
  if (!EMStageAuditActive()) return;
  auto &in=pmy_pack->pmesh->mb_indcs;
  auto state=em_audit_state;auto r=em_audit_r,input=em_audit_input;
  auto w=w0,b=bcc0;const Real eta=resistivity;const int s=stage-1;
  par_for("em_audit_implicit",DevExeSpace(),0,pmy_pack->nmb_thispack-1,
      in.ks,in.ke,in.js,in.je,in.is,in.ie,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    Real source[3],q;
    PhysicalOhm(w,b,eta,m,k,j,i,source,q);
    input(s,m,6,k,j,i)=q;
    for (int c=0;c<3;++c) {
      r(s,m,c,k,j,i)=source[c];
      state(m,6+c,k,j,i)=w(m,IVX+c,k,j,i);
      state(m,9+c,k,j,i)=w(m,srrmhd::IRE1+c,k,j,i);
      input(s,m,3+c,k,j,i)=w(m,srrmhd::IRE1+c,k,j,i);
    }
  });
}

void MHD::FinishEMStageAudit(Driver *d,int stage) {
  if (stage<1 || !EMStageAuditActive()) return;
  // Independent original Butcher pair, including the explicit zero first row.
  const Real ae[5][5]={{0,0,0,0,0},{.5,0,0,0,0},
      {11./18,1./18,0,0,0},{5./6,-5./6,.5,0,0},{.25,1.75,.75,-1.75,0}};
  const Real ai[5][5]={{0,0,0,0,0},{0,.5,0,0,0},
      {0,1./6,.5,0,0},{0,-.5,.5,.5,0},{0,1.5,-1.5,.5,.5}};
  auto &in=pmy_pack->pmesh->mb_indcs;
  auto st=em_audit_state;auto f=em_audit_f,r=em_audit_r,input=em_audit_input;
  auto w=w0,b=bcc0,vw=visc_w0;
  auto size=pmy_pack->pmb->mb_size;
  const bool visc=relativistic_viscosity_data.enabled;
  const Real eta=resistivity,dt=pmy_pack->pmesh->dt;
  const int s=stage-1;const bool final=stage==4;
  array_sum::GlobalSum sum;
  Kokkos::parallel_reduce("em_audit_finish",
      Kokkos::MDRangePolicy<DevExeSpace,Kokkos::Rank<4>>(
          {0,in.ks,in.js,in.is},{pmy_pack->nmb_thispack,in.ke+1,in.je+1,in.ie+1},{1,1,4,8}),
  KOKKOS_LAMBDA(int m,int k,int j,int i,array_sum::GlobalSum &total) {
    array_sum::GlobalSum a;
    const Real vol=size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    const Real lor=sqrt(1+SQR(w(m,IVX,k,j,i))+SQR(w(m,IVY,k,j,i))+SQR(w(m,IVZ,k,j,i)));
    Real source[3],qohm;PhysicalOhm(w,b,eta,m,k,j,i,source,qohm);
    a.the_array[0]=vol;a.the_array[5]=vol*qohm;
    if (visc) {
      srrmhd::ShearStress pi;
      pi.p11=vw(m,0,k,j,i);pi.p22=vw(m,1,k,j,i);pi.p33=vw(m,2,k,j,i);
      pi.p12=vw(m,3,k,j,i);pi.p13=vw(m,4,k,j,i);pi.p23=vw(m,5,k,j,i);
      a.the_array[13]=vol*SQR(srrmhd::ShearInvariantNorm(w(m,IVX,k,j,i),w(m,IVY,k,j,i),w(m,IVZ,k,j,i),pi));
    }
    for (int c=0;c<3;++c) {
      const int q=(c+1)%3,t=(c+2)%3;
      const Real e=w(m,srrmhd::IRE1+c,k,j,i);
      const Real ideal=-(w(m,IVX+q,k,j,i)*b(m,t,k,j,i)-w(m,IVX+t,k,j,i)*b(m,q,k,j,i))/lor;
      Real expected=st(m,c,k,j,i),df=0,dc=0,dr=0;
      for (int jstage=0;jstage<stage;++jstage) {
        expected+=dt*(ae[stage][jstage]*(f(jstage,m,c,k,j,i)+f(jstage,m,3+c,k,j,i))
                        +ai[stage][jstage+1]*r(jstage,m,c,k,j,i));
        if (final) {
          const Real aE=ae[4][jstage],aI=ai[4][jstage+1];
          df+=dt*aE*f(jstage,m,c,k,j,i);
          dc+=dt*aE*f(jstage,m,3+c,k,j,i);
          dr+=dt*aI*r(jstage,m,c,k,j,i);
          a.the_array[19]+=vol*dt*aE*input(jstage,m,c,k,j,i)*f(jstage,m,c,k,j,i);
          a.the_array[20]+=vol*dt*aE*input(jstage,m,c,k,j,i)*f(jstage,m,3+c,k,j,i);
          a.the_array[21]+=vol*dt*aI*input(jstage,m,3+c,k,j,i)*r(jstage,m,c,k,j,i);
        }
      }
      a.the_array[1]+=.5*vol*SQR(e);a.the_array[2]+=.5*vol*SQR(b(m,c,k,j,i));
      a.the_array[3]+=vol*SQR(ideal);a.the_array[4]+=vol*SQR(e-ideal);
      a.the_array[6]+=vol*SQR(source[c]);a.the_array[7]-=vol*e*source[c];
      a.the_array[8]+=vol*SQR(st(m,9+c,k,j,i)-st(m,3+c,k,j,i)-.5*dt*r(s,m,c,k,j,i));
      a.the_array[9]+=vol*SQR(e-expected);
      a.the_array[10]+=vol*SQR(w(m,IVX+c,k,j,i)-st(m,6+c,k,j,i));
      a.the_array[11]+=vol*SQR(e-st(m,9+c,k,j,i));
      a.the_array[12]+=vol*SQR(source[c]-r(s,m,c,k,j,i));
      a.the_array[23]+=vol*SQR(st(m,3+c,k,j,i));
      if (final) {
        const Real start=st(m,c,k,j,i),mid=.5*(e+start);
        a.the_array[14]+=vol*mid*(e-start);
        a.the_array[15]+=vol*mid*df;a.the_array[16]+=vol*mid*dc;a.the_array[17]+=vol*mid*dr;
        a.the_array[18]+=vol*mid*(e-start-df-dc-dr);
      }
    }
    if (final) for (int t=0;t<4;++t) a.the_array[22]+=vol*dt*ai[4][t+1]*input(t,m,6,k,j,i);
    total+=a;
  },sum);
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE,sum.the_array,64,MPI_ATHENA_REAL,MPI_SUM,MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank==0) {
    std::ifstream check(em_audit_file);const bool exists=check.good();check.close();
    std::ofstream out(em_audit_file,std::ios::app);
    if (!exists) out << "# cycle time dt stage volume EE EB idealE2 deltaE2 Qohm Jcond2 JdotE "
      "implicit_res2 tableau_res2 du_c2p2 dE_c2p2 dR_c2p2 pi2 dEE work_flux work_charge "
      "work_cond identity_res quad_flux quad_charge quad_cond quad_Qohm Estar2\n";
    out << std::setprecision(17) << pmy_pack->pmesh->ncycle+1 << " "
        << pmy_pack->pmesh->time << " " << dt << " " << stage;
    for (int n=0;n<24;++n) out << " " << sum.the_array[n];
    out << "\n";
  }
}
}  // namespace mhd
