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


def primitive_jacobian(bn=1., v=0., bt=.7, bz=.3):
    """Independent primitive PDE Jacobian; no imported solver eigenvectors."""
    a = np.eye(7)*v
    a[0, 1] = a[1, 4] = 1
    a[1, 5], a[1, 6] = bt, bz
    a[2, 5] = a[3, 6] = -bn
    a[4, 1] = 5/3
    a[5, 1], a[6, 1] = bt, bz
    a[5, 2] = a[6, 3] = -bn
    return a


def eigenspaces(speed):
    """Group speeds indistinguishable at round-off, without naming their modes."""
    tol = 64*np.finfo(float).eps*max(1, np.max(abs(speed)))
    edges = [0] + (np.flatnonzero(np.diff(speed) > tol)+1).tolist() + [len(speed)]
    return [slice(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]


def eigenvectors(bn=1., v=0., bt=.7, bz=.3):
    """Use independent nullspace bases for repeated characteristic speeds.

    LAPACK's general eigensolver need not return independent vectors within a
    repeated eigenspace: the Bn=0 result previously had condition number 6e30.
    Keep the original normalized vectors for distinct speeds, and use SVD to
    obtain an orthonormal basis of each repeated-speed nullspace instead.
    """
    a = primitive_jacobian(bn, v, bt, bz)
    speed, right = np.linalg.eig(a)
    assert np.max(abs(speed.imag)) < 1e-12
    speed, right = speed.real, right.real
    order = np.argsort(speed)
    speed, right = speed[order], right[:, order]
    for group in eigenspaces(speed):
        count = group.stop-group.start
        if count > 1:
            value = np.mean(speed[group])
            _, _, vh = np.linalg.svd(a-value*np.eye(7))
            right[:, group] = vh[-count:].T
            speed[group] = value
    np.testing.assert_allclose(a @ right, right*speed, rtol=0, atol=2e-12)
    assert np.linalg.cond(right) < 10, 'Ill-conditioned diagnostic eigenbasis'
    return speed, right


def characteristic_amplitude(components, speed):
    """Peak amplitude, invariant under rotations within degenerate subspaces."""
    return max(np.linalg.norm(components[..., group], axis=-1).max()
               for group in eigenspaces(speed))


def check_diagnostic_basis():
    # Include zero/near-zero normal field and parallel-field coincident speeds.
    count = 0
    for bn in (0., -1e-14, 1e-14, -1e-10, 1e-10, -1., 1., -(5/3)**.5, (5/3)**.5):
        for bt, bz in ((0., 0.), (.7, .3), (1e-12, 0.)):
            for v in (0., .5, -3.):
                speed, right = eigenvectors(bn, v, bt, bz)
                values = np.arange(1., 8.)
                basis = right.copy()
                # An arbitrary orthogonal rotation must not change the reported
                # amplitude of a repeated eigenspace, whose labels are nonunique.
                for group in eigenspaces(speed):
                    k = group.stop-group.start
                    rotation, _ = np.linalg.qr(np.eye(k)+np.ones((k, k)))
                    basis[:, group] = right[:, group] @ rotation
                q = right @ values
                a = characteristic_amplitude(np.linalg.solve(right, q), speed)
                b = characteristic_amplitude(np.linalg.solve(basis, q), speed)
                np.testing.assert_allclose(a, b, rtol=2e-13, atol=2e-13)
                count += 1
    return count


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


def check_superfast_profile(case, root):
    """An all-outgoing outlet must not filter its transverse magnetic profile."""
    # Place a balanced island across the outlet at t=0. v_y=3 is superfast, so
    # every projected correction vanishes while Bx has resolved x curvature.
    overlay = "\n<problem>\nisland=true\nwidth=0.08\nbt=0\nbz=0.2\n"
    for n, x in enumerate((-.12, -.04, 0., .04, .12), 2):
        overlay += (f"\n<output{n}>\nfile_type=tab\nvariable=mhd_w_bcc\n"
                    f"id=profile{n}\ndata_format=%24.16e\ndt=10\n"
                    f"slice_x1={x}\nslice_x3=0\nghost_zones=true\n")
    case('superfast_profile', n=48, plane='2d', input_overlay=overlay,
         **{'mesh/x2max': .01, 'problem/angle': np.pi/2,
            'problem/vflow': 3., 'problem/amp': .8, 'time/nlim': 0})
    for n in range(2, 7):
        profile = np.loadtxt(root/'superfast_profile/tab'/
                             f'state.profile{n}.00000.tab')
        # Columns: gid,j,y,rho,vx,vy,vz,eint,Bx,By,Bz; normal By follows divB.
        active = profile[profile[:, 2] < .01][-1]
        ghosts = profile[profile[:, 2] > .01]
        assert len(ghosts) == 4 and abs(active[8]) > .01
        columns = [3, 4, 5, 6, 7, 8, 10]
        expected = np.broadcast_to(active[columns], (4, len(columns)))
        np.testing.assert_allclose(ghosts[:, columns], expected, rtol=0, atol=2e-13)


def check_stationary_face_symmetry(case):
    """A zero-mass-flux CT face must not choose a preferred donor side.

    HLLE has exactly zero transverse mass flux on the first step of this
    constant-density island. Compare opposite advection under a 180-degree
    rotation, before the disturbance reaches the native outer boundaries.
    """
    overlay = "\n<problem>\nisland=true\nwidth=0.08\nbt=0\nbz=0.2\n"
    settings = {'n': 32, 'extent': 3, 'plane': '2d', 'block': 32,
                'input_overlay': overlay, 'problem/angle': 0.,
                'problem/bn': 0., 'problem/amp': .8, 'problem/absorbing': False,
                'mhd/rsolver': 'hlle', 'time/nlim': 1}
    positive = case('stationary_face_positive', **settings, **{'problem/vflow': .5})
    negative = case('stationary_face_negative', **settings, **{'problem/vflow': -.5})
    negative = negative[::-1].copy()
    negative[:, [0, 1, 3, 4, 7, 8]] *= -1
    np.testing.assert_allclose(positive[:, :10], negative[:, :10], rtol=0, atol=2e-12)


def check_pressure_reservoir(case):
    """A pressure deficit must draw compatible inflow from a resting reservoir."""
    overlay = ("\n<problem>\npressure_pulse=true\nwidth=0.12\n"
               "bt=1.4142135623730951\nbz=0\n")
    settings = {'n': 64, 'input_overlay': overlay, 'problem/bn': 0.,
                'problem/amp': -.5, 'time/tlim': .25}
    initial = case('reservoir_initial', **settings, **{'time/nlim': 0})
    reference = case('reservoir_reference', extent=5, **settings,
                     **{'problem/absorbing': False})
    reference = reference[abs(reference[:, 0]) < .5]
    actual = case('reservoir_inflow', **settings)
    background = np.array([1., 0., 0., 0., 1., 0., np.sqrt(2.), 0.])
    norm = np.linalg.norm(initial[:, 2:10]-background)
    error = np.linalg.norm(actual[:, 2:10]-reference[:, 2:10])/norm
    assert error < .015, error
    assert actual[0, 3] > .05 and actual[-1, 3] < -.05
    assert actual[:, 2].mean() > 1.005  # replenishment without prescribed velocity


def check_equilibrium_outflow(case, root, mpi):
    """Implementation consistency of the opt-in y-outlet equilibrium model.

    This has no physical-accuracy acceptance threshold: that requires a matched
    larger-domain reference. load_case checks budgets, positivity and active/
    ghost CT constraints on every run, including the restarted invocation.
    """
    overlay = ("\n<problem>\nisland=true\nwidth=0.08\nbt=0\nbz=0.2\n"
               "equilibrium_outflow=true\nequilibrium_face=3\n")
    settings = {'n': 32, 'plane': '2d', 'block': 16, 'input_overlay': overlay,
                'problem/angle': np.pi/2, 'problem/vflow': .5, 'problem/bn': 0.,
                'problem/amp': .8, 'time/tlim': 1., 'mesh/nghost': 6}
    # Four layers truncate the composite WENO/FOFC, staggered-field lift, and
    # transverse-derivative stencil at an internal block/outlet junction.
    try:
        case('equilibrium_short_halo',
             **dict(settings, **{'mesh/nghost': 4, 'time/nlim': 0}))
    except subprocess.CalledProcessError:
        log = (root/'equilibrium_short_halo/run.log').read_text()
        assert '2D equilibrium outflow requires mesh/nghost >= 6' in log
    else:
        raise AssertionError('2D equilibrium outflow accepted an insufficient halo')
    reference = case('equilibrium_multiblock', **settings)
    single = case('equilibrium_singleblock', **dict(settings, block=32))
    np.testing.assert_allclose(single, reference, rtol=0, atol=3e-12)
    checkpoint = sorted((root/'equilibrium_multiblock/rst').glob('*.rst'))[1]
    restarted = case('equilibrium_restart', restart=checkpoint, **settings)
    np.testing.assert_allclose(restarted, reference, rtol=0, atol=3e-12)
    # Apply the forced fallback after the island has reached the outlet, so
    # the test exercises a nonuniform equilibrium ghost state and face EMF.
    forced = case('equilibrium_fofc', **settings, **{'problem/probe_fofc': True})
    np.testing.assert_allclose(forced, reference, rtol=0, atol=3e-12)
    case('equilibrium_diffusive', **settings,
         **{'mhd/ohmic_resistivity': 1.697056272e-5,
            'mhd/viscosity': 1.697056272e-5})
    checks = ['equilibrium_outflow_halo_validation', 'equilibrium_outflow_budget_CT',
              'equilibrium_outflow_blocks',
              'equilibrium_outflow_restart', 'equilibrium_outflow_forced_FOFC',
              'equilibrium_outflow_finite_eta_nu']
    if mpi:
        for ranks in (2, 4):
            actual = case(f'equilibrium_ranks{ranks}', ranks=ranks, **settings)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=3e-12)
        checks.append('equilibrium_outflow_MPI_1_2_4_ranks')
    return checks

def run(**kwargs):
    global _passed
    _passed = False
    basis_checks = check_diagnostic_basis()
    exe = Path(os.environ.get('ATHENA_CHARACTERISTIC_EXECUTABLE',
                              'build/src/athena')).resolve(strict=True)
    config = subprocess.check_output([str(exe), '-c'], text=True)
    mpi = bool(re.search(r'MPI parallelism:\s+ON', config))
    launcher = shlex.split(os.environ.get('ATHENA_CHARACTERISTIC_MPI_LAUNCHER',
                                         'mpiexec'))
    scratch = tempfile.TemporaryDirectory(prefix='characteristic-bcs-')
    root = Path(os.environ.get('ATHENA_CHARACTERISTIC_RESULTS', scratch.name))
    root.mkdir(parents=True, exist_ok=True)
    report = {'normal': [], 'checks': ['diagnostic_basis_and_subspace_invariance'],
              'diagnostic_backgrounds': basis_checks, 'production_ready': False}

    def case(name, ranks=1, restart=None, input_overlay="", **settings):
        folder = root / name
        folder.mkdir(exist_ok=True)
        text, overrides = input_text(**settings)
        inp = folder / 'test.athinput'
        inp.write_text(text+input_overlay)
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
            incident = characteristic_amplitude((initial[:, idx]*signs-q0) @ left.T,
                                                speed)
            residual = (actual[:, idx]-ref[:, idx])*signs @ left.T
            ratio = float(characteristic_amplitude(residual, speed)/incident)
            assert ratio < .01, (label, ratio)
            report['normal'].append({'case': label, 'relative_amplitude': ratio})
            logger.info('%s: residual amplitude %.5g', label, ratio)

    check_superfast_profile(case, root)
    report['checks'].append('superfast_ghost_profile_and_internal_energy')
    check_stationary_face_symmetry(case)
    report['checks'].append('stationary_face_CT_rotation_symmetry')
    check_pressure_reservoir(case)
    report['checks'].append('pressure_reservoir_emergent_inflow')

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
    report['checks'] += check_equilibrium_outflow(case, root, mpi)
    (root/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    _passed = True
    scratch.cleanup()


def analyze():
    return _passed


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    run()
    assert analyze()
