#include <cassert>
#include <algorithm>
#include <array>
#include <vector>
#include "utils/reconnection_null.hpp"
int main() {
  using Point=std::array<double,4>;
  std::vector<Point> p={{0,.001,20,.001},{0,-.09,100,.09}};
  // The nearer, departing daughter must not displace the stronger site.
  assert(reconnection::DominantX(p)==1);
  std::reverse(p.begin(),p.end());
  assert(reconnection::DominantX(p)==0);
  // Run 40, 6.1 t_A: native X catalogue within radius .25 of the old
  // controller position. Rates differ from |Jz| by one common constant.
  // The old nearest X is row 1; the dominant site is row 4.
  p={{-6.02503460e-5,.217433424,.00140779806,.216569909},
     {-4.62241355e-5,.00150724405,.00267960629,.000643734858},
     { 1.70538067e-4,.0915246734,.00396001534,.0906614243},
     { 1.76744906e-4,-.179830905,.00351895575,.180694560},
     { 2.09376785e-4,-.0975798135,.00427211377,.0984436669},
     { 2.17445670e-4,.0715659861,.00407959696,.0707029730}};
  assert(reconnection::DominantX(p)==4);
  // Potential-field X tests have zero current. Preserve nearest-site ties.
  p={{0,.01,0,.01},{0,-.02,0,.02}};
  assert(reconnection::DominantX(p)==0);
  // MPI order must not decide a physically tied result.
  p={{0,.01,100,.01},{0,-.01,100,.01},{0,.03,100,.03}};
  std::sort(p.begin(),p.end());
  do {assert(p[reconnection::DominantX(p)][1]==-.01);}
  while(std::next_permutation(p.begin(),p.end()));
  p={{0,.01,100,.01},{0,-.02,100+1e-13,.02}};
  assert(reconnection::DominantX(p)==0);
  p.clear();assert(reconnection::DominantX(p)==p.size());

  reconnection::MainXMemory memory;
  // Normal motion keeps the nearest main X through a short stronger peak.
  p={{0,.001,100,.001},{0,1,120,1}};
  assert(reconnection::MainX(p,true,0,1,.25,.2,.05,memory)==0);
  assert(reconnection::MainX(p,true,0,1.1,.25,.2,.05,memory)==0);
  p[1][2]=104;  // A 4% advantage does not displace the established main site.
  assert(reconnection::MainX(p,true,0,1.3,.25,.2,.05,memory)==0);
  assert(memory.challenger_since<0);
  p[1][2]=120;
  assert(reconnection::MainX(p,true,0,2,.25,.2,.05,memory)==0);
  // A pending handover survives a restart/state copy and a coordinate boost.
  auto resumed=memory;
  p[0][1]-=.3;p[1][1]-=.3;
  assert(reconnection::MainX(p,true,.3,2.1,.25,.2,.05,resumed)==0);
  assert(reconnection::MainX(p,true,.3,2.21,.25,.2,.05,resumed)==1);
  // A weak nearby daughter must not hide a stronger, persistent main site.
  memory={};p={{0,0,70,0},{0,.1,100,.1},{0,2,150,2}};
  assert(reconnection::MainX(p,true,0,3,.25,.2,.05,memory)==0);
  assert(reconnection::MainX(p,true,0,3.21,.25,.2,.05,memory)==2);
  // An unrelated higher peak must not restart the pending site's timer.
  memory={};p={{0,0,70,0},{0,1,100,1}};
  assert(reconnection::MainX(p,true,0,3.5,.25,.2,.05,memory)==0);
  p.push_back({0,2,150,2});
  assert(reconnection::MainX(p,true,0,3.6,.25,.2,.05,memory)==0);
  assert(reconnection::MainX(p,true,0,3.71,.25,.2,.05,memory)==1);
  // No instantaneous remote substitution if the main X disappears.
  memory={};p={{0,1,120,1}};
  assert(reconnection::MainX(p,true,0,4,.25,.2,.05,memory)==p.size());
  assert(reconnection::MainX(p,true,0,4.21,.25,.2,.05,memory)==0);
  // Remote handovers cannot directly accelerate a frame during uncertainty.
  double v=.4;
  assert(reconnection::FrameVelocity(v,-2.,1.,.02,.2,false)==v);
  // A large target step remains acceleration limited even at tiny CFL steps.
  for (double dt : {1.e-7, 1.e-4, .01, .1}) {
    const double next=reconnection::FrameVelocity(v,-2.,dt,.02,.2,true);
    assert(std::abs(next-v)<=.2*dt+1.e-15);
    assert(next<=v && next>=-2.);
  }
  // Repeated clipped updates deliver the same bound over physical time,
  // irrespective of the timestep and without overshooting the target.
  for (int steps : {10,100,1000}) {
    v=0;
    for (int k=0;k<steps;++k)
      v=reconnection::FrameVelocity(v,2.,1./steps,.02,.2,true);
    assert(std::abs(v-.2)<1.e-12);
  }
  assert(reconnection::FrameVelocity(.4,2.,0.,.02,.2,true)==.4);
}
