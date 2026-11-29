"""Repeated boosts of a quiet sheet, including reversal of both moving outlets.

Apply independently calculated boosts to native checkpoints between short
integration segments. This tests the boundary response to changing frame speed;
test_reconnection_frame.py separately tests the solver's actual boost callback.
Compare against a stationary native-outflow control in laboratory variables.
With --absorber, use production dx and compare the corrected original absorber
against a native control following the same frame-speed sequence.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

import numpy as np

from reconnection_restart_check import scan


def boost(source, destination, velocity):
    info, _, header = scan(source)
    old = float(re.search(r'<xframe_state>[\s\S]*?\nvelocity\s*=\s*(\S+)', header)[1])
    dv = velocity - old
    new = re.sub(r'(<xframe_state>[\s\S]*?\nvelocity\s*=\s*)\S+',
                 lambda m: m[1] + format(velocity, '.17g'), header, count=1)
    with source.open('rb') as src, destination.open('wb') as dst:
        dst.write(new.encode())
        src.seek(len(header.encode()))
        shutil.copyfileobj(src, dst)
    with destination.open('rb') as f:
        f.seek(len(new.encode()))
        meta = f.read(252)
        ng, nx, ny, nz = struct.unpack_from('<4i', meta, 156)
        assert nz == 1
        f.seek(len(new.encode()) + 252 + info['nmb'] * 20)
        stride, = struct.unpack('<Q', f.read(8))
        offset = f.tell()
    data = np.memmap(destination, mode='r+', dtype='u1')
    for mb in range(info['nmb']):
        u = np.ndarray((5, ny+2*ng, nx+2*ng), dtype='<f8', buffer=data,
                       offset=offset+mb*stride)[:, ng:ng+ny, ng:ng+nx]
        u[4] += -dv*u[2] + .5*u[0]*dv*dv
        u[2] -= dv*u[0]
    data.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable', type=Path)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--absorber', action='store_true')
    p.add_argument('--mpi-ranks', type=int, default=0)
    a = p.parse_args()
    root = a.results.resolve()
    root.mkdir()
    source = root/'input.athinput'
    source.write_text(a.input.read_text().replace('<problem>',
        '<problem>\nxframe_track=false\nxframe_initial_velocity=0', 1))
    speeds = [0., .25, 1., 2.82842712, 1., 0., -1., -2.82842712, -1., 0.]
    previous = {}
    rows = []
    cells, extent = (256, .5) if a.absorber else (128, 1.)
    prefix = ['mpiexec', '-n', str(a.mpi_ranks)] if a.mpi_ranks else []
    for segment, speed in enumerate(speeds):
        target = (segment+1)*.1
        for enabled in [False, True]:
            d = root/f'segment{segment:02d}_moving{int(enabled)}'
            d.mkdir()
            if segment:
                restart = d/'boosted.rst'
                boost(previous[enabled], restart, speed if enabled or a.absorber else 0.)
                start = ['-r', str(restart)]
            else:
                start = ['-i', str(source), 'problem/xframe=true',
                         'problem/xframe_initial_velocity=0', 'problem/epsp=0',
                         f'mesh/nx1={cells}', f'mesh/nx2={cells}', 'meshblock/nx1=32',
                         'meshblock/nx2=32', f'mesh/x1min={-extent}',
                         f'mesh/x1max={extent}',
                         f'mesh/x2min={-extent}', f'mesh/x2max={extent}']
            cbc = str(a.absorber and enabled).lower()
            cmd = prefix + [str(a.executable.resolve())] + start + [
                'problem/xframe_track=false',
                f'problem/characteristic_flux_exhaust={cbc}',
                'time/nlim=-1', f'time/tlim={target:.17g}', 'time/ndiag=100',
                'output1/dt=2', 'output2/dt=0', 'output3/dt=0', 'output4/dt=2',
                'output5/dcycle=1']
            (d/'command.json').write_text(json.dumps(cmd, indent=2))
            with (d/'run.log').open('w') as log:
                subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=1200)
            result = sorted((d/'rst').glob('*.rst'))[-1]
            info, q, _ = scan(result, True)
            assert info['time'] == target
            events = (d/'harris_beta1_upstream.log').read_text().splitlines()
            assert not [s for s in events if s and not s.startswith('#')]
            previous[enabled] = result
            if not enabled:
                reference = q
                continue
            if not a.absorber:
                q[:, :, 2] += speed
            scale = np.array([1, np.sqrt(2), np.sqrt(2), np.sqrt(2),
                              1, np.sqrt(2), np.sqrt(2), np.sqrt(2)]) if a.absorber else 1
            difference = (q-reference)/scale
            error = float(abs(difference).max())
            rms = float(np.sqrt(np.mean(difference**2)))
            # Different CFL steps give temporal truncation differences even in
            # a y-uniform sheet; this bounds spurious order-one boundary changes.
            assert error < (.01 if a.absorber else 1e-4), (segment, speed, error)
            if a.absorber:
                assert rms < .001 and info['p_min'] > .9 and info['rho_min'] > .9
            counts = np.array([np.loadtxt(f, ndmin=2)[-1, 19:]
                               for f in d.glob('cbc_flux.rank*.txt')]).sum(axis=0)
            if a.absorber:
                assert counts[0]+counts[3] > 0, 'Absorber was not exercised'
                assert counts[2] == counts[5] == 0, 'Invalid characteristic projection'
            else:
                assert np.all(counts == 0), 'custom boundary correction active'
            rows.append(dict(time=target, W=speed, lab_difference=error,
                             rms_difference=rms, p_min=info['p_min'],
                             scaled_divB=info['scaled_divB']))
            print(rows[-1], flush=True)
    scope = ('Prescribed boosts, matched moving native control, '
             'upstream-scaled differences'
             if a.absorber else 'Native outflow versus stationary laboratory control')
    report = dict(status='PASS', cases=rows, absorber=a.absorber, scope=scope)
    (root/'assessment.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
