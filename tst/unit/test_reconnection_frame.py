from pathlib import Path
import json,sys,subprocess, numpy as np
from reconnection_restart_check import scan
import argparse
parser=argparse.ArgumentParser(description='Galilean frame, restart and MPI checks')
parser.add_argument('executable',type=Path)
parser.add_argument('--results',type=Path,required=True)
parser.add_argument('--input',type=Path)
args=parser.parse_args()
exe=args.executable.resolve()
source=args.input or Path(__file__).resolve().parents[2]/'inputs/reconnection/harris_beta1_xframe.athinput'
root=args.results.resolve();root.mkdir()
def run(name,extra=[],steps=64,restart=None,ranks=1):
 d=root/name;d.mkdir();(d/'input').write_text(source.read_text().replace('<problem>', '<problem>\nxframe_track=true\nxframe_initial_velocity=0\nxframe_test_lab_vy=0\nxframe_start_time=0\nxframe_test_potential_field=false',1))
 args=([str(exe)] if ranks==1 else ['mpirun','-np',str(ranks),'--oversubscribe',str(exe)])+(['-r',str(restart)] if restart else ['-i','input'])
 args+=['problem/xframe_start_time=0','mesh/nx1=128','mesh/nx2=128','meshblock/nx1=32','meshblock/nx2=32','mesh/x1min=-1','mesh/x1max=1','mesh/x2min=-1','mesh/x2max=1',f'time/nlim={steps}','time/tlim=2','time/ndiag=64','problem/characteristic_flux_report_interval=32','output1/dt=2','output2/dt=2','output3/dt=2','output4/dt=2','output5/dcycle=32']+extra
 (d/'command.json').write_text(json.dumps(args,indent=2))
 with (d/'run.log').open('w') as log:subprocess.run(args,cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
 rst=sorted((d/'rst').glob('*.rst'))[-1];result,q,header=scan(rst,True)
 events=d/'harris_beta1_upstream.log';assert not [s for s in events.read_text().splitlines() if s and not s.startswith('#')]
 print(name,'PASS',result['time'],flush=True)
 return rst,result,q,header

def payload(p):
 raw=p.read_bytes();return raw[raw.index(b'<par_end>\n')+10:]
base=run('base',['problem/xframe=false'])
co=run('comoving',['problem/xframe_track=false','problem/xframe_initial_velocity=0.3','problem/xframe_test_lab_vy=0.3'])
assert payload(base[0])==payload(co[0]),'Constant Galilean-equivalent fields differ'
q0=run('quiet_rest',['problem/xframe=false','problem/epsp=0','time/tlim=0.05'],steps=64)
q1=run('quiet_moving',['problem/xframe_track=false','problem/xframe_initial_velocity=0.3','problem/epsp=0','time/tlim=0.05'],steps=64)
q1[2][:,:,2]+=.3
err=float(abs(q1[2]-q0[2]).max())
core_err=float(abs(q1[2][32:-32,32:-32]-q0[2][32:-32,32:-32]).max());assert core_err<1e-8,core_err
a=scan(sorted((q0[0].parent).glob('*.rst'))[0],True)[1];b=scan(sorted((q1[0].parent).glob('*.rst'))[0],True)[1];b[:,:,2]+=.3
assert abs(a-b).max()<2e-15,abs(a-b).max()
move=['problem/xframe_test_lab_vy=0.25','problem/xframe_test_potential_field=true']
full=run('tracking',move,steps=64)
prefix=run('prefix',move,steps=32)
resume=run('resume',[],steps=64,restart=prefix[0])
assert payload(full[0])==payload(resume[0]),'Restart changes fields or clock'
pending_values={'challenger_x':.12345678901234567,
                'challenger_lab_y':-.9876543219876543,
                'challenger_since':prefix[1]['time']-.013456789}
pending=run('pending_save',[f'xframe_state/{k}={v:.17g}' for k,v in pending_values.items()],
            steps=33,restart=prefix[0])
section=pending[3].split('<xframe_state>')[1].split('<')[0]
saved={k.strip():v.strip().split('#')[0].strip() for k,v in
       (line.split('=',1) for line in section.splitlines() if '=' in line)}
assert all(float(saved[k])==v for k,v in pending_values.items()),saved
mpi=run('mpi_tracking',move,steps=64,ranks=4)
np.testing.assert_allclose(full[2],mpi[2],rtol=1e-12,atol=1e-12)
h=np.loadtxt(root/'tracking/harris_beta1_upstream.xframe.hst',ndmin=2)
assert np.isfinite(h).all() and h[-1,7]==1
assert abs(h[-1,5])<.25*(2/128),h[-1]
assert abs(h[-1,3]-.25)<.01,h[-1]
assert abs(h[-1,6]-.25*h[-1,1])<1e-4,h[-1]
late=run('delayed_acquisition',move+['problem/xframe_start_time=1.5',
    'mesh/x1min=-6','mesh/x1max=6','mesh/x2min=-6','mesh/x2max=6',
    'time/tlim=1.6'],steps=10000)
lh=np.loadtxt(root/'delayed_acquisition/harris_beta1_upstream.xframe.hst',ndmin=2)
lh=lh[lh[:,7]==1]
assert len(lh)>0,'Global sheet search failed to acquire a displaced X'
assert lh[0,5]>.25,'Fixture did not leave the old local search radius'
assert np.max(abs(lh[:,6]-.25*lh[:,1]))<1e-4,lh[-1]
report={'status':'PASS','quiet_full_difference':err,'quiet_interior_difference':core_err,
        'initial_boost_primitive_error':float(abs(a-b).max()),
        'equivalent_constant_frame':'BITWISE','restart':'BITWISE','MPI_ranks':4,
        'pending_handover_restart_state':'EXACT',
        'MPI_max_difference':float(abs(full[2]-mpi[2]).max()),
        'analytic_X_lab_error':float(abs(h[-1,6]-.25*h[-1,1])),
        'displaced_X_first_y':float(lh[0,5]),
        'displaced_X_lab_error':float(np.max(abs(lh[:,6]-.25*lh[:,1]))),
        'final_track':h[-1].tolist(),
        'scope':'Short interior linear potential-X test, before boundary arrival; not long-time boundary validation'}
print(json.dumps(report,indent=2),flush=True)
(root/'assessment.json').write_text(json.dumps(report,indent=2)+'\n')
