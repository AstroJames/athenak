// Opt-in translating y window for the Newtonian Harris problem.
// During each step the grid frame is inertial. Between steps an exact uniform
// Galilean boost integrates the frame acceleration without remapping B.
#ifndef PGEN_RECONNECTION_FRAME_HPP_
#define PGEN_RECONNECTION_FRAME_HPP_
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "utils/reconnection_null.hpp"

namespace reconnection_frame {
struct State {
  bool enabled = false, track = true, acquired = false, test_potential = false;
  int interval = 8;
  double velocity = 0, offset = 0, last_time = 0, last_lab_y = 0;
  double x = 0, y = 0, missing_since = -1;
  double center_time = .02, filter_time = .01, radius = .25;
  double start_time = 0;
  double speed_limit = 0, missing_limit = 0, lab_vy = 0;
  double confirmation_time = 0, advantage = .05;
  double acceleration_limit = 0, settled_since = -1, control_time = 0;
  reconnection::MainXMemory main;
  std::string filename;
};
static State state;

inline void Save(ParameterInput *pin) {
  // SetReal uses default stream precision; use round-trip precision instead.
  const char *names[] = {"velocity", "offset", "last_time", "last_lab_y",
                        "x", "y", "missing_since", "challenger_x",
                        "challenger_lab_y", "challenger_since",
                        "settled_since", "control_time"};
  const double values[] = {state.velocity, state.offset, state.last_time,
                           state.last_lab_y, state.x, state.y, state.missing_since,
                           state.main.challenger_x, state.main.challenger_lab_y,
                           state.main.challenger_since, state.settled_since, state.control_time};
  for (int n=0; n<12; ++n) {
    std::ostringstream s;
    s << std::setprecision(17) << values[n];
    pin->SetString("xframe_state", names[n], s.str());
  }
  pin->SetBoolean("xframe_state", "acquired", state.acquired);
}

inline void Reference(Mesh *pm) {
  auto &cfg = pm->pmb_pack->pmhd->characteristic_bc;
  for (int face=0; face<2; ++face)
    cfg.reference[face][2] = state.lab_vy - state.velocity;
}

inline void Boost(Mesh *pm, double dv) {
  if (dv == 0) return;
  auto *pack = pm->pmb_pack;
  const auto ind = pm->mb_indcs;
  const auto u = pack->pmhd->u0;
  par_for("reconnection_frame_boost", DevExeSpace(), 0, pack->nmb_thispack-1,
          ind.ks, ind.ke, ind.js, ind.je, ind.is, ind.ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real rho = u(m,IDN,k,j,i), my = u(m,IM2,k,j,i);
    u(m,IEN,k,j,i) += -dv*my + .5*rho*dv*dv;
    u(m,IM2,k,j,i) = my - rho*dv;
  });
}

// Verification IC: a current-free linear X, advected by a uniform velocity.
// Used only for short interior tests before signals from the Harris boundaries
// arrive. It is never enabled in the reconnection input.
inline void TestPotentialField(Mesh *pm) {
  if (!state.test_potential) return;
  auto *pack=pm->pmb_pack;
  const auto ind=pm->mb_indcs;
  const auto size=pack->pmb->mb_size.d_view;
  const auto u=pack->pmhd->u0;
  const auto b=pack->pmhd->b0;
  const Real gm1=pack->pmhd->peos->eos_data.gamma-1;
  par_for("xframe_test_potential",DevExeSpace(),0,pack->nmb_thispack-1,
          ind.ks,ind.ke,ind.js,ind.je,ind.is,ind.ie,
  KOKKOS_LAMBDA(int m,int k,int j,int i) {
    const Real x=CellCenterX(i-ind.is,ind.nx1,size(m).x1min,size(m).x1max);
    const Real y=CellCenterX(j-ind.js,ind.nx2,size(m).x2min,size(m).x2max);
    u(m,IDN,k,j,i)=1;
    u(m,IM1,k,j,i)=u(m,IM2,k,j,i)=u(m,IM3,k,j,i)=0;
    u(m,IEN,k,j,i)=1/gm1+.005*(x*x+y*y);
    b.x1f(m,k,j,i)=.1*y; b.x2f(m,k,j,i)=.1*x; b.x3f(m,k,j,i)=0;
    if (i==ind.ie) b.x1f(m,k,j,i+1)=.1*y;
    if (j==ind.je) b.x2f(m,k,j+1,i)=.1*x;
    if (k==ind.ke) b.x3f(m,k+1,j,i)=0;
  });
}

// Search along the entire sheet, within radius in x of the previous site.
// A local y neighbourhood can lose the dominant X when a departing daughter
// pulls the window away. All ranks participate; only intersecting x strips
// inspect cells. Distance still resolves current ties and identity continuity.
inline std::vector<std::array<double, 4>> Candidates(Mesh *pm) {
  auto *pack = pm->pmb_pack;
  const auto ind = pm->mb_indcs;
  const double cx = state.acquired ? state.x : 0;
  const double cy = state.acquired ? state.last_lab_y-state.offset : 0;
  auto bx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pack->pmhd->b0.x1f);
  auto by = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pack->pmhd->b0.x2f);
  std::vector<double> local;
  for (int m=0; m<pack->nmb_thispack; ++m) {
    const auto s = pack->pmb->mb_size.h_view(m);
    if (s.x1max < cx-state.radius || s.x1min > cx+state.radius) continue;
    for (int j=ind.js; j<=ind.je; ++j) for (int i=ind.is; i<=ind.ie; ++i) {
      double fx[4], fy[4], current[4];
      for (int v=0; v<2; ++v) for (int u=0; u<2; ++u) {
        int a=i+u, b=j+v, n=u+2*v;
        fx[n]=.5*(bx(m,ind.ks,b,a)+bx(m,ind.ks,b-1,a));
        fy[n]=.5*(by(m,ind.ks,b,a)+by(m,ind.ks,b,a-1));
        current[n]=(by(m,ind.ks,b,a)-by(m,ind.ks,b,a-1))/s.dx1
                  -(bx(m,ind.ks,b,a)-bx(m,ind.ks,b-1,a))/s.dx2;
      }
      // Match the null solver's half-open edge tolerance. A strict sign test
      // can reject the owning cell when an edge null differs from zero only
      // by roundoff, while the neighbouring cell correctly excludes that edge.
      double scale=0;
      for (int n=0; n<4; ++n)
        scale=std::max(scale,std::max(std::abs(fx[n]),std::abs(fy[n])));
      const double edge_tol=1.e-10*scale;
      if (*std::min_element(fx,fx+4)>edge_tol ||
          *std::max_element(fx,fx+4)<-edge_tol ||
          *std::min_element(fy,fy+4)>edge_tol ||
          *std::max_element(fy,fy+4)<-edge_tol) continue;
      for (auto z : reconnection::XPoints(fx,fy,s.dx1,s.dx2)) {
        const double x=s.x1min+(i-ind.is+z.u)*s.dx1;
        const double y=s.x2min+(j-ind.js+z.v)*s.dx2;
        const double distance=std::hypot(x-cx,y-cy);
        if (std::abs(x-cx)>state.radius) continue;
        local.insert(local.end(), {x,y,std::abs(reconnection::Bilinear(current).Eval(z.u,z.v)),distance});
      }
    }
  }
  std::vector<double> all;
#if MPI_PARALLEL_ENABLED
  int count=local.size();
  std::vector<int> counts(global_variable::nranks), offsets(global_variable::nranks);
  MPI_Allgather(&count,1,MPI_INT,counts.data(),1,MPI_INT,MPI_COMM_WORLD);
  int total=0;
  for (int r=0; r<global_variable::nranks; ++r) {offsets[r]=total; total+=counts[r];}
  all.resize(total);
  MPI_Allgatherv(local.data(),count,MPI_DOUBLE,all.data(),counts.data(),offsets.data(),
                 MPI_DOUBLE,MPI_COMM_WORLD);
#else
  all=local;
#endif
  std::vector<std::array<double,4>> points;
  for (size_t n=0; n<all.size(); n+=4) points.push_back({all[n],all[n+1],all[n+2],all[n+3]});
  // Sort by physical coordinates first for deterministic tie handling across MPI layouts.
  std::sort(points.begin(),points.end());
  return points;
}

inline bool Step(Mesh *pm, ParameterInput *pin) {
  const double old_velocity=state.velocity;
  state.offset += old_velocity*pm->dt;
  if (pm->ncycle % state.interval != 0) {Save(pin); return false;}
  const double control_elapsed=pm->time-state.control_time;
  state.control_time=pm->time;
  bool valid=false, switched=false;
  int count=0;
  double current=0;
  if (state.track && pm->time>=state.start_time) {
    auto points=Candidates(pm);
    count=points.size();
    const size_t selected=reconnection::MainX(points,state.acquired,state.offset,
        pm->time,state.radius,state.confirmation_time,state.advantage,state.main);
    if (selected==points.size()) {
      state.settled_since=-1;
      if (state.missing_since<0) state.missing_since=pm->time;
      if (pm->time-state.missing_since>state.missing_limit)
        throw std::runtime_error("X-frame lost its main X without a confirmed replacement");
    } else {
      auto best=points.begin()+selected;
      auto nearest=points.begin();
      for (auto it=points.begin(); it!=points.end(); ++it)
        if ((*it)[3]<(*nearest)[3]) nearest=it;
      const double x=(*best)[0], y=(*best)[1], lab_y=y+state.offset;
      const double elapsed=pm->time-state.last_time;
      const double dx=pm->pmb_pack->pmb->mb_size.h_view(0).dx2;
      const bool continuous=state.acquired && state.missing_since<0 && elapsed>0 &&
          best==nearest &&
          (*best)[3] < std::max(4*dx,state.speed_limit*elapsed);
      // Do not turn a topology/identity jump into a large inferred velocity.
      switched=state.acquired && !continuous;
      double estimate=continuous ? (lab_y-state.last_lab_y)/elapsed : old_velocity;
      double target=std::clamp(estimate+y/state.center_time,
                               -state.speed_limit,state.speed_limit);
      if (state.acceleration_limit > 0) {
        // A pending remote challenger, loss or discontinuous identity is not a
        // request to accelerate the domain. Require a persistent local identity
        // before restoring feedback, including after initial acquisition.
        if (!continuous || state.main.challenger_since >= 0) {
          state.settled_since=-1;
        } else if (state.settled_since < 0) {
          state.settled_since=pm->time;
        }
        const bool settled=state.settled_since >= 0 &&
            pm->time-state.settled_since >= state.confirmation_time;
        state.velocity=reconnection::FrameVelocity(old_velocity,target,
            control_elapsed,state.filter_time,state.acceleration_limit,settled);
      } else {
        const double alpha=1-std::exp(-elapsed/state.filter_time);
        state.velocity=old_velocity+alpha*(target-old_velocity);
      }
      state.x=x; state.y=y; state.last_lab_y=lab_y; state.last_time=pm->time;
      state.acquired=true; state.missing_since=-1;
      current=(*best)[2]; valid=true;
    }
  }
  Reference(pm);
  Boost(pm,state.velocity-old_velocity);
  Save(pin);
  if (global_variable::my_rank==0) {
    const bool header=!std::ifstream(state.filename).good();
    std::ofstream f(state.filename,std::ios::app);
    if (!f) throw std::runtime_error("Cannot write X-frame diagnostics");
    if (header) f << "# cycle time offset_y frame_vy x_X y_X lab_y_X valid candidates identity_reset abs_Jz\n";
    f << std::setprecision(17) << pm->ncycle << ' ' << pm->time << ' '
      << state.offset << ' ' << state.velocity << ' ' << state.x << ' ' << state.y
      << ' ' << state.last_lab_y << ' ' << valid << ' ' << count << ' ' << switched
      << ' ' << current << '\n';
  }
  return state.velocity!=old_velocity;
}

inline void Init(Mesh *pm, ParameterInput *pin, bool restart) {
  state=State{};
  state.enabled=pin->GetOrAddBoolean("problem","xframe",false);
  if (!state.enabled) return;
  auto *pack=pm->pmb_pack;
  if (!pm->two_d || pm->multilevel || pack->pmhd==nullptr ||
      !pack->pmhd->peos->eos_data.is_ideal || pack->pmhd->nscalars ||
      pack->pcoord->is_special_relativistic || pack->pcoord->is_general_relativistic ||
      pack->pcoord->is_dynamical_relativistic ||
      pin->GetString("time","integrator")!="rk3" ||
      pin->GetInteger("problem","iprob")!=3 || pin->GetInteger("problem","bc_mode")!=4 ||
      !pin->GetBoolean("problem","characteristic_upstream") ||
      !pin->GetBoolean("problem","consistent_exhaust") ||
      !pin->GetBoolean("problem","consistent_upstream") ||
      pm->mesh_bcs[2]!=BoundaryFlag::outflow || pm->mesh_bcs[3]!=BoundaryFlag::outflow)
    throw std::runtime_error("X-frame requires uniform 2D Newtonian Harris/RK3, characteristic upstream and consistent outflow");
  state.track=pin->GetOrAddBoolean("problem","xframe_track",true);
  state.interval=pin->GetOrAddInteger("problem","xframe_interval",8);
  state.center_time=pin->GetOrAddReal("problem","xframe_center_time",.02);
  state.filter_time=pin->GetOrAddReal("problem","xframe_filter_time",.01);
  state.radius=pin->GetOrAddReal("problem","xframe_radius",.25);
  const double va=pin->GetReal("problem","b0")/
    std::sqrt(std::pow(pin->GetReal("problem","p0"),1/pack->pmhd->peos->eos_data.gamma));
  state.speed_limit=pin->GetOrAddReal("problem","xframe_speed_limit",2*va);
  state.missing_limit=pin->GetOrAddReal("problem","xframe_missing_limit",.1*12/va);
  state.start_time=pin->GetOrAddReal("problem","xframe_start_time",.1*12/va);
  state.confirmation_time=pin->GetOrAddReal("problem","xframe_confirmation_time",.02*12/va);
  state.advantage=pin->GetOrAddReal("problem","xframe_advantage",.05);
  state.acceleration_limit=pin->GetOrAddReal("problem","xframe_acceleration_limit",0);
  if (!std::isfinite(state.acceleration_limit) || state.acceleration_limit < 0)
    throw std::runtime_error("Invalid X-frame acceleration limit");
  state.control_time=pm->time;
  state.lab_vy=pin->GetOrAddReal("problem","xframe_test_lab_vy",0);
  state.test_potential=pin->GetOrAddBoolean("problem","xframe_test_potential_field",false);
  state.velocity=pin->GetOrAddReal("problem","xframe_initial_velocity",0);
  for (double q : {state.center_time,state.filter_time,state.radius,state.speed_limit,
                   state.missing_limit,state.confirmation_time,state.advantage})
    if (!(q>0) || !std::isfinite(q)) throw std::runtime_error("Invalid X-frame control parameter");
  if (state.interval<1 || !std::isfinite(state.velocity) || !std::isfinite(state.lab_vy))
    throw std::runtime_error("Invalid X-frame interval/initial velocity");
  // Persist calculated defaults at round-trip precision as well as state.
  for (auto item : {std::make_pair("xframe_speed_limit",state.speed_limit),
                    std::make_pair("xframe_missing_limit",state.missing_limit),
                    std::make_pair("xframe_start_time",state.start_time),
                    std::make_pair("xframe_confirmation_time",state.confirmation_time)}) {
    std::ostringstream value; value << std::setprecision(17) << item.second;
    pin->SetString("problem",item.first,value.str());
  }
  if (!std::isfinite(state.start_time) || state.start_time<0)
    throw std::runtime_error("Invalid X-frame start time");
  if (restart) {
    state.velocity=pin->GetReal("xframe_state","velocity");
    state.offset=pin->GetReal("xframe_state","offset");
    state.last_time=pin->GetReal("xframe_state","last_time");
    state.last_lab_y=pin->GetReal("xframe_state","last_lab_y");
    state.x=pin->GetReal("xframe_state","x"); state.y=pin->GetReal("xframe_state","y");
    state.missing_since=pin->GetReal("xframe_state","missing_since");
    state.acquired=pin->GetBoolean("xframe_state","acquired");
    // Old checkpoints have no pending challenger. New ones resume its timer.
    state.settled_since=pin->GetOrAddReal("xframe_state","settled_since",-1);
    state.control_time=pin->GetOrAddReal("xframe_state","control_time",pm->time);
    state.main.challenger_x=pin->GetOrAddReal("xframe_state","challenger_x",0);
    state.main.challenger_lab_y=pin->GetOrAddReal("xframe_state","challenger_lab_y",0);
    state.main.challenger_since=pin->GetOrAddReal("xframe_state","challenger_since",-1);
  }
  for (double q : {state.velocity,state.offset,state.last_time,state.last_lab_y,
                   state.x,state.y,state.missing_since,state.main.challenger_x,
                   state.main.challenger_lab_y,state.main.challenger_since,
                   state.settled_since,state.control_time})
    if (!std::isfinite(q)) throw std::runtime_error("Nonfinite X-frame restart state");
  state.filename=pin->GetString("job","basename")+".xframe.hst";
  Reference(pm);
  Save(pin);
}
}  // namespace reconnection_frame
#endif
