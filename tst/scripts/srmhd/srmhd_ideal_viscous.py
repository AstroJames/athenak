#!/usr/bin/env python3
"""Independent ideal-induction tests for causal viscous SRMHD (double precision)."""
import argparse
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from .rsrmhd_maxwell_edge_validation import Harness, compare
else:
    from rsrmhd_maxwell_edge_validation import Harness, compare


def reference(t, boost, b, nu, tau):
    """Linear transverse mode with lab-frame B_y=pi_xy=0 at t=0.

    In the comoving frame U = (v'_y, B'_y, pi'_xy). Momentum, ideal induction
    and causal relaxation give A d_t' U + C d_x' U + R U = 0. Transform both
    derivatives into the lab *before* evolving the lab Fourier coefficient.
    """
    w = 1.0 + 4.0/3.0  # rho=1, internal energy=1
    g = 1.0/np.sqrt(1.0 - boost**2)
    a = np.diag([w+b*b, 1., tau])
    c = np.array([[0., -b, 1.], [-b, 0., 0.], [w*nu, 0., 0.]])
    r = np.diag([0., 0., 1.])
    generator = -np.linalg.solve(a+boost*c, 2j*np.pi*(c+boost*a)+r/g)
    values, vectors = np.linalg.eig(generator)
    # Real part of -i exp(ikx) is the sine wave. B_y = g(B'_y - V B_x v'_y).
    initial = -1j*np.array([1., boost*b, 0.])
    u, by, pi = vectors @ (np.exp(t*values)*np.linalg.solve(vectors, initial))
    return np.array([u, g*(by-boost*b*u), g*pi])


def wave(h, boost, n, nu=.05, tau=.2, b=1.2, method='imex3_ars443'):
    amplitude = 1.e-4
    name = f'wave_{method}_{boost}_{b}_{nu}_{n}'
    state = h.run(name, 'tests/rsrmhd_viscous_boosted.athinput', {
        'mesh/nx1': n, 'meshblock/nx1': n//2, 'mhd/resistive_rel': False,
        'mhd/resistivity': 0., 'problem/background_b1': b, 'problem/amplitude': amplitude,
        'problem/boost_velocity': boost, 'mhd/shear_viscosity': nu,
        'mhd/shear_relaxation_time': tau, 'mhd/reconstruct': 'wenoz',
        'time/integrator': method, 'time/tlim': .4, 'time/nlim': -1,
        'time/ndiag': 1000, 'output98/dcycle': 10000})
    assert state.nvars == 11 and abs(state.time-.4) < 1.e-12
    amps = np.loadtxt(h.output/name/'rsrmhd_viscous_boosted-amps.dat')
    by = 2*np.mean(state.bcc[1].ravel()*np.exp(-2j*np.pi*(np.arange(n)+.5)/n))
    actual = np.array([amps[0]-1j*amps[1], by, amps[2]-1j*amps[3]])/amplitude
    expected = reference(state.time, boost, b, nu, tau)
    return abs(actual-expected)


def convergence(h):
    evidence = {}
    for v in (0., .4):
        errors = np.array([wave(h, v, n) for n in (32, 64, 128)])
        rates = np.log2(errors[:-1]/errors[1:])
        evidence[str(v)] = dict(errors=errors.tolist(), rates=rates.tolist())
        assert np.min(rates) > 1.85 and errors[-1].max() < 2.e-4, evidence
    for method in ('imex2', 'imex3'):
        err = wave(h, .4, 64, method=method)
        assert err.max() < 1.e-3, err
        evidence[method] = err.tolist()
    for nu, tau in ((0., .2), (1.e-5, 5.e-5)):
        err = wave(h, .4, 64, nu=nu, tau=tau)
        assert err.max() < 2.e-4, err
        evidence[f'nu_{nu}'] = err.tolist()
    return evidence


def relaxation(h):
    # For homogeneous shear at rest, each P_ij obeys dP/dt = -P/tau.
    # The four equal SDIRK diagonals give denominator (1+h/2)^4. Third
    # order and a zero stiff limit fix the cubic numerator uniquely.
    initial = np.array([.004, -.001, -.003, .002, -.0015, .01])
    errors = {}
    for ratio in (1, 10, 100, 1000):
        tau = .3/64/ratio
        name = f'relax_{ratio}'
        state = h.run(name, 'tests/rsrmhd_viscous_relaxation.athinput', {
            'time/nlim': 1, 'mhd/resistive_rel': False, 'mhd/resistivity': 0.,
            'mhd/shear_relaxation_time': tau, 'problem/background_b1': 1.2})
        assert state.cycle == 1 and np.isclose(state.time/tau, ratio)
        gain = (1.+ratio-ratio**3/6.)/(1.+.5*ratio)**4
        error = np.max(abs(state.cons[5:11, 0, 0]/initial[:, None]-gain))
        assert error < 1.e-11, error
        assert np.max(abs(state.cons[1:4])) < 1.e-13
        errors[ratio] = float(error)
    return errors


def check_ideal_state(directory):
    # Rebuild the *conserved* momentum and energy independently using ideal E.
    data = np.loadtxt(directory/'profile-profile.dat')
    state = np.loadtxt(directory/'state.dat')
    np.testing.assert_array_equal(state[:, :3], data[:, :3])
    v, b = data[:, 3:6], data[:, 6:9]
    rho, eint = data[:, 12], data[:, 13]
    d = state[:, 3]
    electric = -np.cross(v, b)
    np.testing.assert_allclose(state[:, 17:20], electric, atol=1.e-14, rtol=0.)
    pi = (state[:, 8:14]/d[:, None])[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(-1, 3, 3)
    pi0 = np.einsum('nij,nj->ni', pi, v)
    pi00 = (pi0*v).sum(axis=1)
    wlor2 = (rho+(4./3.)*eint)/(1.-(v*v).sum(axis=1))
    momentum = wlor2[:, None]*v + np.cross(electric, b) + pi0
    tau = wlor2-eint/3.-d+.5*(electric**2+b**2).sum(axis=1)+pi00
    assert abs(electric).max() > 1.e-6 and abs(pi).max() > 1.e-6
    error = max(abs(momentum-state[:, 4:7]).max(), abs(tau-state[:, 7]).max(),
                abs(pi.trace(axis1=1, axis2=2)-pi00).max())
    assert error < 1.e-10, error
    return float(error)


def boxes(h):
    fixture = 'tests/rsrmhd_coupled_restart.athinput'
    common = {'mhd/reconstruct': 'wenoz', 'mhd/fofc': True, 'mhd/resistive_rel': False,
              'mhd/resistivity': 0., 'problem/velocity_rms': .05,
              'problem/magnetic_configuration': 'random', 'problem/magnetic_rms': .03,
              'problem/plasma_beta': 0., 'problem/profile_name': 'profile',
              'problem/restart_state_name': 'state'}
    evidence = {}
    for name, resistive, viscous in (('ideal', False, False), ('resistive', True, False),
                                     ('both', True, True), ('viscous', False, True)):
        settings = dict(common, **{'mhd/resistive_rel': resistive,
                                   'mhd/relativistic_viscosity': viscous,
                                   'mhd/resistivity': .01 if resistive else 0.,
                                   'mhd/resistive_edge': 'maxwell' if resistive else 'gs07',
                                   'time/integrator': 'imex3_ars443' if resistive or viscous else 'rk3'})
        state = h.run(name, fixture, settings)
        assert state.nvars == 5 + 3*resistive + 6*viscous
        assert state.cycle == 8 and state.divergence() < 2.e-12
        history = np.loadtxt(h.output/name/(name+'.user.hst'))
        assert history.shape[1] == 48 and np.isfinite(history).all()
        energy = history[:, 20]-history[0, 20]-history[:, 21]+history[:, 42]
        mom = history[:, 17:20]-history[0, 17:20]-history[:, 22:25]+history[:, 43:46]
        assert abs(energy).max() < 2.e-10 and abs(mom).max() < 2.e-10
        assert history[-1, 21] > 0 and history[-1, 42] > 0
        for column, active in ((35, resistive), (36, viscous), (8, viscous)):
            if active:
                assert history[-1, column] > 0
            else:
                assert np.all(history[:, column] == 0.)
        evidence[name] = dict(nvars=state.nvars, energy=float(abs(energy).max()),
                              momentum=float(abs(mom).max()), divB=state.divergence(),
                              q_ohm=float(history[-1, 35]), q_visc=float(history[-1, 36]))
        if name == 'viscous':
            evidence[name]['state_error'] = check_ideal_state(h.output/name)
            split = h.run('split', fixture, dict(common, **{'time/nlim': 4}))
            restarted = h.run('restart', fixture, common, restart=split.path,
                              ranks=2 if h.args.mpi else 1)
            evidence[name]['restart'] = compare(state, restarted)
            fallback = h.run('fallback', fixture, dict(common, **{'mhd/fofc_force': True}))
            donor = h.run('donor', fixture, dict(common, **{'mhd/reconstruct': 'dc'}))
            assert np.max(abs(fallback.cons-state.cons)) > 1.e-8
            evidence[name]['forced_vs_donor'] = compare(fallback, donor)
            assert fallback.divergence() < 2.e-12
            evidence[name]['fallback_error'] = check_ideal_state(h.output/'fallback')
    return evidence


def localized(h):
    # Trigger the predictor locally with pfloor = 0.75 p_initial, without
    # forcing all faces. Compare across block boundaries and MPI ranks.
    fixture = 'tests/rsrmhd_viscous_kh.athinput'
    options = {'mesh/nx1': 16, 'mesh/nx2': 16,
               'meshblock/nx1': 16, 'meshblock/nx2': 16,
               'mhd/resistive_rel': False, 'mhd/resistivity': 0.,
               'mhd/reconstruct': 'wenoz', 'mhd/fofc': True,
               'mhd/shear_viscosity': .001, 'mhd/shear_relaxation_time': .05,
               'mhd/pfloor': .025, 'problem/shear_four_velocity': 3., 'problem/shear_width': .01,
               'problem/perturbation': .1, 'problem/pressure': .1/3.,  # e_int = 0.1
               'problem/background_b1': .13, 'problem/background_b2': -.07,
               'problem/background_b3': .11, 'problem/viscous_profile_name': 'none'}
    single = h.run('kh', fixture, options)
    count = h.results['runs'][-1]['events']['fofc']
    assert count > 0, count
    split = h.run('kh_blocks', fixture, dict(options, **{'meshblock/nx1': 8,
                                                         'meshblock/nx2': 8}),
                  ranks=2 if h.args.mpi else 1)
    assert max(single.divergence(), split.divergence()) < 2.e-12
    return dict(local_fofc=count, differences=compare(single, split))


def checks(args):
    h = Harness(args)
    for test in (relaxation, convergence, boxes, localized):
        h.check(test.__name__, lambda test=test: test(h))
    return all(c['passed'] for c in h.results['checks'])


_passed = False


def run(**kwargs):
    """Entry point for the standard serial AthenaK regression runner."""
    global _passed
    build = Path.cwd()/'build/src'
    scratch = Path(tempfile.mkdtemp(prefix='ideal-viscous-', dir=build))
    _passed = checks(argparse.Namespace(
        source=Path(__file__).resolve().parents[3], binary=build/'athena',
        output=scratch/'runs', threads=1, timeout=180, mpi=False, edge='gs07'))


def analyze():
    return _passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--mpi', action='store_true')
    parser.add_argument('--mpiexec', default='mpirun')
    parser.set_defaults(threads=1, timeout=180, edge='gs07')
    if not checks(parser.parse_args()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
