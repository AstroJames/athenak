"""Experimental characteristic boundary regression; PROBLEM=tests/boundary_wave.

ATHENA_CHARACTERISTIC_EXECUTABLE selects a prebuilt executable. Optional
ATHENA_CHARACTERISTIC_RESULTS retains cases and metrics outside the repository.
These checks validate normal packets and implementation consistency. They do NOT
certify a transparent nonlinear reconnection exhaust (see the boundary plan).
"""
import json
import logging
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

import numpy as np

logger = logging.getLogger('athena.test.characteristic_boundary')
_passed = False


def eigenvectors(bn=1., v=0.):
    """Independent primitive PDE Jacobian; no imported solver eigenvectors."""
    a = np.eye(7)*v
    a[0, 1] = a[1, 4] = 1
    a[1, 5], a[1, 6] = .7, .3
    a[2, 5] = a[3, 6] = -bn
    a[4, 1] = 5/3
    a[5, 1], a[6, 1] = .7, .3
    a[5, 2] = a[6, 3] = -bn
    speed, right = np.linalg.eig(a)
    order = np.argsort(speed)
    return speed[order], right[:, order]


def input_text(n=128, extent=1, plane='x', block=None, **settings):
    block = block or n
    nx, ny = ((n*extent, 1) if plane == 'x' else
              ((8, n*extent) if plane == 'y' else (n*extent, n*extent)))
    bx, by = ((block, 1) if plane == 'x' else
              ((8, block) if plane == 'y' else (block, block)))
    text = f'''<job>
basename = state
<mesh>
nghost = 4
nx1 = {nx}
x1min = {-.0625 if plane == 'y' else -extent/2}
x1max = {.0625 if plane == 'y' else extent/2}
ix1_bc = {'periodic' if plane == 'y' else 'outflow'}
ox1_bc = {'periodic' if plane == 'y' else 'outflow'}
nx2 = {ny}
x2min = {-extent/2}
x2max = {extent/2}
ix2_bc = {'periodic' if plane == 'x' else 'outflow'}
ox2_bc = {'periodic' if plane == 'x' else 'outflow'}
nx3 = 1
x3min = -0.5
x3max = 0.5
ix3_bc = periodic
ox3_bc = periodic
<meshblock>
nx1 = {bx}
nx2 = {by}
nx3 = 1
<time>
evolution = dynamic
integrator = rk3
cfl_number = 0.4
nlim = -1
tlim = 0.5
ndiag = 10000
<mhd>
eos = ideal
gamma = 1.6666666666666667
reconstruct = wenoz
rsolver = hlld
fofc = true
fofc_max_iterations = 1
resistivity = ohmic
ohmic_resistivity = 0
viscosity = 0
<problem>
mode = 6
vflow = 0
bn = 1
amp = 1e-5
transverse = 0
absorbing = true
probe_fofc = false
angle = {np.pi/2 if plane == 'y' else 0}
<output1>
file_type = rst
dt = 0.25
'''
    # CLI overrides avoid duplicate input keys and preserve restart provenance.
    args = [f'{key}={str(value).lower() if isinstance(value, bool) else value}'
            for key, value in settings.items()]
    return text, args


def load_case(folder, absorbing=True):
    fields, budgets, ghost, probes = [], [], [], []
    for path in folder.glob('state.rank*.dat'):
        fields.append(np.loadtxt(path))
        lines = path.read_text().splitlines()
        budgets.append([[float(x) for x in line.split()[4::2]]
                        for line in lines if line.startswith('# budget')])
        ghost += [float(line.split()[-1]) for line in lines
                  if line.startswith('# max_divB')]
        probes += [(int(line.split()[3]), int(line.split()[5])) for line in lines
                   if line.startswith('# fofc_probe')]
    data = np.concatenate(fields)
    data = data[np.lexsort((data[:, 0], data[:, 1]))]
    assert np.isfinite(data).all() and data[:, [2, 6]].min() > 0
    assert np.max(abs(data[:, -1])) < 1e-10, 'Active CT constraint'
    if absorbing:
        assert max(ghost) < 1e-10, 'Ghost CT constraint'
    total = np.sum(budgets, axis=0)  # rank-local internal transport cancels globally
    assert np.max(abs(total[:, -1])) < 2e-11*max(1, abs(total[:, 0]).max())
    log = (folder / 'run.log').read_text()
    assert all(int(x) == 0 for x in re.findall(r'projection_fallbacks=(\d+)', log))
    if probes:
        assert sum(p[0] for p in probes) > 0 and sum(p[1] for p in probes) == 0
        assert sum(map(int, re.findall(r'fofc_faces=(\d+)', log))) > 0
    return data


def run(**kwargs):
    global _passed
    _passed = False
    exe = Path(os.environ.get('ATHENA_CHARACTERISTIC_EXECUTABLE',
                              'build/src/athena')).resolve(strict=True)
    config = subprocess.check_output([str(exe), '-c'], text=True)
    mpi = bool(re.search(r'MPI parallelism:\s+ON', config))
    launcher = shlex.split(os.environ.get('ATHENA_CHARACTERISTIC_MPI_LAUNCHER',
                                         'mpiexec'))
    scratch = tempfile.TemporaryDirectory(prefix='characteristic-bcs-')
    root = Path(os.environ.get('ATHENA_CHARACTERISTIC_RESULTS', scratch.name))
    root.mkdir(parents=True, exist_ok=True)
    report = {'normal': [], 'checks': [], 'production_ready': False}

    def case(name, ranks=1, restart=None, **settings):
        folder = root / name
        folder.mkdir(exist_ok=True)
        text, overrides = input_text(**settings)
        inp = folder / 'test.athinput'
        inp.write_text(text)
        cmd = (launcher + ['-n', str(ranks)] if mpi else []) + [str(exe)]
        cmd += ['-i', str(inp)]
        if restart:
            cmd += ['-r', str(restart)]
        with (folder / 'run.log').open('w') as log:
            subprocess.run(cmd + overrides, cwd=folder, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=240)
        return load_case(folder, settings.get('problem/absorbing', True))

    # Each direction/family is compared to a causally separated larger domain.
    for plane in ('x', 'y'):
        for mode, v, bn in [(m, 0, 1) for m in (0, 1, 2, 4, 5, 6)] + [
                (3, .5, 1), (6, 0, 0), (0, 3, 1), (6, -3, 1)]:
            speed, right = eigenvectors(bn, v)
            left = np.linalg.inv(right)
            tlim = .8/abs(speed[mode])
            extent = int(np.ceil(2*(max(abs(speed))*tlim+.5)))
            extent += 1-extent % 2
            label = f'{plane}_m{mode}_v{v}_bn{bn}'
            settings = {'plane': plane, 'problem/mode': mode, 'problem/vflow': v,
                        'problem/bn': bn, 'time/tlim': tlim}
            initial = case(label+'_initial', **settings, **{'time/nlim': 0})
            ref = case(label+'_reference', extent=extent, **settings,
                       **{'problem/absorbing': False})
            ref = ref[abs(ref[:, int(plane == 'y')]) < .5]
            actual = case(label, **settings)
            idx = [2, 4, 3, 5, 6, 7, 9] if plane == 'y' else [2, 3, 4, 5, 6, 8, 9]
            signs = np.array([1, 1, -1, 1, 1, -1, 1]) if plane == 'y' else 1
            q0 = np.array([1, v, 0, 0, 1, .7, .3])
            incident = np.max(abs((initial[:, idx]*signs-q0) @ left.T))
            residual = (actual[:, idx]-ref[:, idx])*signs @ left.T
            ratio = float(np.max(abs(residual))/incident)
            assert ratio < .01, (label, ratio)
            report['normal'].append({'case': label, 'relative_amplitude': ratio})
            logger.info('%s: residual amplitude %.5g', label, ratio)

    settings = {'n': 32, 'plane': '2d', 'block': 16, 'problem/angle': .6,
                'problem/transverse': .12, 'time/tlim': .5,
                'mhd/ohmic_resistivity': 1.697056272e-5,
                'mhd/viscosity': 1.697056272e-5}
    uniform = case('uniform', **settings, **{'problem/amp': 0})
    np.testing.assert_allclose(uniform[:, 2:10], uniform[0, 2:10][None, :]
                               + np.zeros_like(uniform[:, 2:10]), atol=2e-13)
    reference = case('multiblock', **settings)
    single = case('singleblock', **dict(settings, block=32))
    np.testing.assert_allclose(single, reference, rtol=0, atol=3e-12)
    # Restart from the middle checkpoint, retaining the original final tlim.
    checkpoint = sorted((root/'multiblock/rst').glob('*.rst'))[1]
    restarted = case('restart', restart=checkpoint, **settings)
    np.testing.assert_allclose(restarted, reference, rtol=0, atol=3e-12)
    case('fofc', **settings, **{'time/nlim': 0, 'problem/probe_fofc': True})
    report['checks'] += ['uniform', 'finite_eta_nu', 'budgets', 'CT_ghost_corners',
                         'block_decomposition', 'restart', 'forced_FOFC_flux_and_EMF']
    if mpi:
        for ranks in (2, 4):
            actual = case(f'ranks{ranks}', ranks=ranks, **settings)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=3e-12)
        report['checks'].append('MPI_1_2_4_ranks')
    (root/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    _passed = True
    scratch.cleanup()


def analyze():
    return _passed


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    run()
    assert analyze()
