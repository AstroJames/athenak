"""Quiet resistive sheet under constant boosts of both signs.

--absorber checks the corrected original common-flux boundary at production dx
against native controls with the same frame speed. Maximum/RMS differences are
bounded by 1%/0.1% of upstream field scales. The native-only check compares lab
fields across boosts with a 1e-4 absolute temporal-truncation tolerance.
These bounded tests do not establish indefinitely steady reconnection.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from reconnection_restart_check import scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--time', type=float, default=1.)
    parser.add_argument('--absorber', action='store_true')
    parser.add_argument('--mpi-ranks', type=int, default=0)
    parser.add_argument('--speeds', type=float, nargs='+',
                        default=[0., -.05, .05, -2., 2., -2.82842712, 2.82842712])
    args = parser.parse_args()
    root = args.results.resolve()
    root.mkdir()
    text = args.input.read_text().replace('<problem>',
        '<problem>\nxframe_track=false\nxframe_initial_velocity=0', 1)
    cells, extent = (256, .5) if args.absorber else (128, 1.)
    scale = np.array([1, np.sqrt(2), np.sqrt(2), np.sqrt(2),
                      1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    prefix = ['mpiexec', '-n', str(args.mpi_ranks)] if args.mpi_ranks else []
    rows = []
    reference = None
    for speed in args.speeds:
        for enabled in ([False, True] if args.absorber else [False]):
            folder = root / f'v{speed:g}_cbc{int(enabled)}'
            folder.mkdir()
            (folder / 'input').write_text(text)
            command = prefix + [str(args.executable.resolve()), '-i', 'input',
                'problem/xframe=true', 'problem/xframe_track=false',
                f'problem/xframe_initial_velocity={speed}', 'problem/epsp=0',
                f'problem/characteristic_flux_exhaust={str(enabled).lower()}',
                f'mesh/nx1={cells}', f'mesh/nx2={cells}',
                'meshblock/nx1=32', 'meshblock/nx2=32',
                f'mesh/x1min={-extent}', f'mesh/x1max={extent}',
                f'mesh/x2min={-extent}', f'mesh/x2max={extent}',
                'time/nlim=-1', f'time/tlim={args.time}', 'time/ndiag=100',
                'output1/dt=2', 'output2/dt=0', 'output3/dt=0',
                'output4/dt=2', 'output5/dcycle=1']
            (folder / 'command.json').write_text(json.dumps(command, indent=2))
            with (folder / 'run.log').open('w') as log:
                subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=1200)
            info, fields, _ = scan(sorted((folder / 'rst').glob('*.rst'))[-1], True)
            assert info['time'] == args.time
            events = (folder / 'harris_beta1_upstream.log').read_text().splitlines()
            active = [s for s in events if s and not s.startswith('#')]
            assert not active, 'EOS/FOFC event'
            assert info['p_min'] > .9 and info['rho_min'] > .9
            assert info['scaled_divB'] < 1e-10
            counts = np.array([np.loadtxt(p, ndmin=2)[-1, 19:]
                               for p in folder.glob('cbc_flux.rank*.txt')]).sum(axis=0)
            if enabled:
                assert counts[0] + counts[3] > 0, 'Absorber was not exercised'
                assert counts[2] == counts[5] == 0, 'Invalid characteristic projection'
                delta = (fields - reference) / scale
                maximum, rms = float(abs(delta).max()), float(np.sqrt(np.mean(delta**2)))
                assert maximum < .01 and rms < .001, (speed, maximum, rms)
            elif args.absorber:
                assert np.all(counts == 0)
                reference = fields
                continue
            else:
                assert np.all(counts == 0)
                fields[:, :, 2] += speed
                if reference is None:
                    assert speed == 0, 'Native cross-frame comparison must start at rest'
                    reference = fields.copy()
                delta = fields - reference
                maximum, rms = float(abs(delta).max()), float(np.sqrt(np.mean(delta**2)))
                assert maximum < 1e-4, (speed, maximum)
            row = dict(W=speed, info=info, max_difference=maximum, rms_difference=rms)
            rows.append(row)
            print(row, flush=True)
            (root / 'cases.json').write_text(json.dumps(rows, indent=2))
    scope = ('Finite-time quiet sheet; differences scaled to upstream rho,p,vA,B0'
             if args.absorber else 'Native laboratory fields with temporal truncation')
    report = dict(status='PASS', cases=rows, absorber=args.absorber,
                  cells=cells, dx=2*extent/cells, scope=scope)
    (root / 'assessment.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
