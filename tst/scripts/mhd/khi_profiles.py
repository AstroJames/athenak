"""Shared KHI planar output against the dev/khi-dynamo NumPy reference.

Build with -DPROBLEM=turb_cgm. A periodic driven MHD control tests all three
orientations and both shear-layer halves without requiring the KHI pgen.
"""
import logging
import os
from pathlib import Path
import subprocess

import numpy as np
import scripts.utils.athena as athena
from scripts.mhd.curl_outputs import assemble
from scripts.mhd.cgm_history import REPO

logger = logging.getLogger('athena' + __name__[7:])
PREFIX = 'KhiPlanes'


def run(nproc=1, block_size=16, **kwargs):
    for directory in (Path('build/src'), Path('build/src/bin')):
        for old in directory.glob(PREFIX + '*'):
            if old.is_file():
                old.unlink()
    text = (REPO / 'inputs/turbulence/cgm_turbulence_mhd.input').read_text()
    text = text.split('<output1>')[0].replace('= reflect', '= periodic')
    text = text.replace('nlow = 4', 'nlow = 1').replace('nhigh = 8', 'nhigh = 3')
    text = text.replace('<mhd>', '<mhd>\nviscosity = 0.0009765625\n'
                        'ohmic_resistivity = 0.0009765625')
    for number, kind in enumerate(('khi_hst', 'khi_profiles', 'bin'), 1):
        text += f'\n<output{number}>\nfile_type = {kind}\ndt = 1000\n'
        if kind == 'bin':
            text += 'variable = mhd_w_bcc\nid = prim\n'
    path = Path(f'build/src/{PREFIX}.athinput').resolve()
    path.write_text(text)
    args = [f'job/basename={PREFIX}', 'time/tlim=5', 'time/nlim=2',
            'problem/gravity=false', 'problem/cooling=false',
            'problem/thermostat=false']
    for a in (1, 2, 3):
        args += [f'mesh/nx{a}=32', f'mesh/x{a}min=-20', f'mesh/x{a}max=20',
                 f'meshblock/nx{a}={block_size}']
    try:
        if nproc == 1:
            athena.run(os.path.relpath(path, REPO / 'inputs'), args)
        else:
            subprocess.run(['mpiexec', '-n', str(nproc), './athena', '-i',
                            str(path), *args], cwd='build/src', check=True)
    finally:
        path.unlink(missing_ok=True)


def table(path, prefix):
    lines = path.read_text().splitlines()
    names = next(s[2:].split() for s in lines if s.startswith('# ' + prefix))
    return dict(zip(names, np.loadtxt(path, ndmin=2).T))


def derivative(a, axis):
    return (np.roll(a, -1, axis=axis) - np.roll(a, 1, axis=axis))/(2*1.25)


def reference(f):
    rho = f['dens']
    u = np.array([f['velx'], f['vely'], f['velz']])
    b = np.array([f['bcc1'], f['bcc2'], f['bcc3']])
    du = np.array([[derivative(u[a], 2-j) for j in range(3)] for a in range(3)])
    db = np.array([[derivative(b[a], 2-j) for j in range(3)] for a in range(3)])
    omega = np.array([du[2, 1]-du[1, 2], du[0, 2]-du[2, 0], du[1, 0]-du[0, 1]])
    current = np.array([db[2, 1]-db[1, 2], db[0, 2]-db[2, 0], db[1, 0]-db[0, 1]])
    div = np.trace(du, axis1=0, axis2=1)
    strain = (du + du.swapaxes(0, 1))/2
    for a in range(3):
        strain[a, a] -= div/3
    q = {'rho': rho, 'Eint': f['eint'], 'pressure': (2/3)*f['eint'],
         'Etot': f['eint'] + .5*(rho*np.sum(u*u, axis=0) + np.sum(b*b, axis=0)),
         'omega2': np.sum(omega*omega, axis=0), 'J2': np.sum(current*current, axis=0),
         'u_dot_omega': np.sum(u*omega, axis=0), 'B_dot_J': np.sum(b*current, axis=0),
         'u_dot_B': np.sum(u*b, axis=0),
         'stretch': np.einsum('i...,j...,ij...->...', b, b, du),
         'compression': -.5*np.sum(b*b, axis=0)*div,
         'ohmic_heat': np.sum(current*current, axis=0)/1024,
         'visc_heat': 2*rho*np.sum(strain*strain, axis=(0, 1))/1024, 'div_u': div}
    for a, axis in enumerate('xyz'):
        q['mom_' + axis] = rho*u[a]
        q['u' + axis] = u[a]
        q['B' + axis] = b[a]
        q['u' + axis + '2'] = u[a]**2
        q['B' + axis + '2'] = b[a]**2
        q['K' + axis] = .5*rho*u[a]**2
        q['omega_' + axis] = omega[a]
        q['J' + axis] = current[a]
    for a, c in ((1, 2), (2, 1), (2, 0), (0, 2), (0, 1), (1, 0)):
        q['u' + 'xyz'[a] + 'B' + 'xyz'[c]] = u[a]*b[c]
    return q


def extras(q):
    ke = sum(q['K' + a] for a in 'xyz')
    me = .5*sum(q['B' + a + '2'] for a in 'xyz')
    mean_me = .5*sum(q['B' + a]**2 for a in 'xyz')
    return {
        'emf_x': q['uyBz']-q['uzBy']-(q['uy']*q['Bz']-q['uz']*q['By']),
        'emf_y': q['uzBx']-q['uxBz']-(q['uz']*q['Bx']-q['ux']*q['Bz']),
        'emf_z': q['uxBy']-q['uyBx']-(q['ux']*q['By']-q['uy']*q['Bx']),
        'Ekin': ke, 'Emag': me, 'Emag_mean': mean_me, 'Emag_fluct': me-mean_me,
        'Kfluct_vol': ke-sum(q['u'+a]*q['mom_'+a] for a in 'xyz')
        + .5*q['rho']*sum(q['u'+a]**2 for a in 'xyz'),
        'Kfluct_Favre': ke-.5*sum(q['mom_'+a]**2 for a in 'xyz')/q['rho'],
    }


def analyze():
    root = Path('build/src')
    try:
        for number in (0, 1):
            fields = assemble(root / f'bin/{PREFIX}.prim.{number:05d}.bin')
            raw = reference(fields)
            profiles = table(root / f'{PREFIX}.khi_profiles.{number:05d}.tab',
                             'region axis')
            assert len(profiles) == 57
            for r, region in enumerate(('global', 'lower', 'upper')):
                selection = (slice(None) if r == 0 else
                             (slice(0, 16) if r == 1 else slice(16, 32)))
                local = {v: a[:, :, selection] for v, a in raw.items()}
                means = {v: a.mean() for v, a in local.items()}
                expected = dict(means, **extras(means))
                expected['volume'] = local['rho'].size*1.25**3
                hst = table(root / f'{PREFIX}.khi_{region}.hst', 'time dt')
                assert len(hst) == 71 and len(hst['time']) == 2
                for axis, plane in enumerate(('yz', 'xz', 'xy')):
                    avg = {v: a.mean(axis=tuple(d for d in range(3) if d != 2-axis))
                           for v, a in local.items()}
                    derived = extras(avg)
                    mask = (profiles['region'] == r) & (profiles['axis'] == axis)
                    coord = -20 + (np.arange(32) + .5)*1.25
                    if axis == 0:
                        coord = coord[selection]
                    np.testing.assert_allclose(profiles['coordinate'][mask], coord)
                    count = local['rho'].size/len(coord)
                    np.testing.assert_allclose(profiles['volume'][mask], count*1.25**3)
                    for key, value in dict(avg, **derived).items():
                        scale = max(float(np.max(abs(raw.get(key, raw['Etot'])))), 1e-12)
                        np.testing.assert_allclose(profiles[key][mask], value,
                                                   atol=3e-7*scale, rtol=3e-6,
                                                   err_msg=f'{r}/{axis}/{key}')
                    for c, component in enumerate('xyz', 1):
                        expected[f'Bmean2_{plane}_{c}'] = np.mean(avg['B'+component]**2)
                    for key in ('Kfluct_vol', 'Kfluct_Favre'):
                        expected[key+'_'+plane] = derived[key].mean()
                for key, value in expected.items():
                    scale = max(float(np.max(abs(raw.get(key, raw['Etot'])))), 1e-12)
                    np.testing.assert_allclose(hst[key][number], value,
                                               atol=3e-7*scale, rtol=3e-6, err_msg=key)
    except (AssertionError, OSError, ValueError, KeyError) as error:
        logger.warning('KHI planar regression failed: %s', error, exc_info=True)
        return False
    for directory in (root, root / 'bin'):
        for path in directory.glob(PREFIX + '*'):
            if path.is_file():
                path.unlink()
    return True
