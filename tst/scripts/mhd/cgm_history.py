"""Check the compact CGM history against independently integrated 3-D snapshots.

Build with -DPROBLEM=turb_cgm. Covers hydro, MHD, cold gas and a nonzero mean B;
run(nproc=...) additionally exercises history reductions across MPI ranks.
"""
import logging
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import scripts.utils.athena as athena
from scripts.mhd.curl_outputs import assemble

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'vis/python'))
import athena_read  # noqa: E402

logger = logging.getLogger('athena' + __name__[7:])
PREFIX = 'CGMHistory'
COLUMNS = ('time dt mass mean_rho mean_pgas mean_T mean_T_mid mean_T_atm '
           'fcold_mid mean_mach eth ekin emag cool_src heat_src '
           'disk_bal turb_src ekin_pl emag_pl ekin_vol emag_vol '
           'vort_mean vort_rms vort_xy vort_z').split()
CASES = [('hydro', 'hot', 1e6), ('mhd', 'hot', 1e6), ('hydro', 'cold', 1e7),
         ('mhd', 'mean', 1e6)]


def run(nproc=1, block_size=8, **kwargs):
    path = Path(f'build/src/{PREFIX}.athinput').resolve()
    try:
        for fluid, state, floor in CASES:
            text = (REPO / f'inputs/turbulence/cgm_turbulence_{fluid}.input').read_text()
            text = text.split('<output1>')[0]
            text = text.replace('nlow = 4', 'nlow = 1').replace('nhigh = 8', 'nhigh = 3')
            primitive = fluid + ('_w_bcc' if fluid == 'mhd' else '_w')
            text += ('\n<output1>\nfile_type = hst\nuser_hist_only = true\n'
                     'dt = 1000\ndata_format = %24.16e\n'
                     f'\n<output2>\nfile_type = bin\nvariable = {primitive}\n'
                     'id = prim\ndt = 1000\n')
            path.write_text(text)
            args = [f'job/basename={PREFIX}_{fluid}_{state}', 'time/tlim=5',
                    'time/nlim=4', 'time/integrator=rk3',
                    f'problem/temp_floor_cgs={floor}']
            if state == 'mean':
                args += ['spectral_ic/b_mean_x=0.03', 'spectral_ic/b_mean_y=-0.02',
                         'spectral_ic/b_mean_z=0.01']
            for axis, cells in ((1, 16), (2, 16), (3, 32)):
                args += [f'mesh/nx{axis}={cells}', f'meshblock/nx{axis}={block_size}']
            if nproc == 1:
                athena.run(os.path.relpath(path, REPO / 'inputs'), args)
            else:
                subprocess.run(['mpiexec', '-n', str(nproc), './athena', '-i',
                                str(path), *args], cwd='build/src', check=True)
    finally:
        path.unlink(missing_ok=True)


def analyze():
    root = Path('build/src')
    try:
        for fluid, state, floor in CASES:
            name = f'{PREFIX}_{fluid}_{state}'
            history_path = root / f'{name}.user.hst'
            assert np.loadtxt(history_path, ndmin=2).shape == (2, len(COLUMNS)), name
            hist = athena_read.hst(str(history_path))
            assert list(hist) == COLUMNS, (name, list(hist))
            assert all(np.isfinite(a).all() for a in hist.values()), name
            assert len(hist['time']) == 2 and hist['time'][-1] > 0, name
            assert hist['turb_src'][0] == 0 and hist['turb_src'][-1] > 0, name
            np.testing.assert_allclose(hist['disk_bal'], -hist['turb_src'], rtol=1e-14)
            np.testing.assert_allclose(hist['heat_src'], hist['cool_src'], rtol=1e-12)
            paths = sorted((root / 'bin').glob(f'{name}.prim.*.bin'))
            assert len(paths) == 2, (name, 'initial and final snapshots required')
            for row, path in enumerate(paths):
                fields = assemble(path)
                rho = fields['dens']
                eint = fields['eint']
                # Canonical inputs are Newtonian ideal gas with gamma = 5/3.
                pressure = (2.0/3.0)*eint
                temp = pressure/rho
                v2 = sum(fields['vel'+a]**2 for a in 'xyz')
                magnetic = (sum(fields[f'bcc{a}']**2 for a in (1, 2, 3)) / 2.0
                            if fluid == 'mhd' else np.zeros_like(rho))
                z = -100 + (np.arange(rho.shape[0])+0.5)*200/rho.shape[0]
                mid = abs(z) <= 10
                atm = abs(z) >= 5
                volume = 100*100*200
                dv = volume/rho.size
                # CGS scales and constants of the canonical CGM inputs.
                length = 3.0856775809623245e21
                mass, time = 2.938027326589103e38, 3.15576e13
                kb, mu, amu = 1.3806488e-16, 0.6, 1.660538921e-24
                density_unit = mass/length**3
                velocity_unit = length/time
                theta_floor = kb*floor/(mu*amu*velocity_unit**2)
                cooling = (0.75**2*1e-22*(density_unit/amu)**2
                           / (density_unit*velocity_unit**2/time))
                mask = np.where(abs(z) >= 5, np.tanh((abs(z)-5)/2.5), 0)
                cold = temp[mid] <= 1.01*theta_floor
                expected = {
                    'mass': rho.sum()*dv, 'mean_rho': rho.mean(),
                    'mean_pgas': pressure.mean(), 'mean_T': temp.mean(),
                    'mean_T_mid': temp[mid].mean(), 'mean_T_atm': temp[atm].mean(),
                    'fcold_mid': rho[mid][cold].sum()/rho[mid].sum(),
                    'mean_mach': np.sqrt(v2/((5.0/3.0)*temp)).mean(),
                    'eth': eint.sum()*dv, 'ekin': (0.5*rho*v2).sum()*dv,
                    'emag': magnetic.sum()*dv,
                    'cool_src': (cooling*rho**2*mask[:, None, None]).sum()*dv,
                }
                # Global finite differences cross former block/rank boundaries.
                # Reflecting z walls extend tangential velocities evenly.
                def derivative(field, axis):
                    spacing = (200, 100, 100)[axis]/field.shape[axis]
                    if axis == 0:
                        padded = np.pad(field, ((1, 1), (0, 0), (0, 0)), mode='edge')
                        return (padded[2:] - padded[:-2])/(2*spacing)
                    return (np.roll(field, -1, axis)
                            - np.roll(field, 1, axis))/(2*spacing)

                vx, vy, vz = (fields['vel'+a] for a in 'xyz')
                wx = derivative(vz, 1) - derivative(vy, 0)
                wy = derivative(vx, 0) - derivative(vz, 2)
                wz = derivative(vy, 2) - derivative(vx, 1)
                wxy2, wz2 = wx**2 + wy**2, wz**2
                expected.update(vort_mean=np.sqrt(wxy2 + wz2).mean(),
                                vort_rms=np.sqrt((wxy2 + wz2).mean()),
                                vort_xy=np.sqrt(wxy2.mean()), vort_z=np.sqrt(wz2.mean()))
                for suffix, axes in [('pl', (1, 2)), ('vol', (0, 1, 2))]:
                    dv2 = sum((fields['vel'+a] - fields['vel'+a].mean(
                        axis=axes, keepdims=True))**2 for a in 'xyz')
                    db2 = (sum((fields[f'bcc{a}'] - fields[f'bcc{a}'].mean(
                        axis=axes, keepdims=True))**2 for a in (1, 2, 3))
                           if fluid == 'mhd' else np.zeros_like(rho))
                    expected['ekin_'+suffix] = (0.5*rho*dv2).sum()*dv
                    expected['emag_'+suffix] = (0.5*db2).sum()*dv
                    if fluid == 'mhd' and row > 0:
                        np.testing.assert_allclose(
                            hist['ekin_'+suffix][row]/hist['emag_'+suffix][row],
                            expected['ekin_'+suffix]/expected['emag_'+suffix], rtol=6e-7)
                if fluid == 'mhd':
                    np.testing.assert_allclose(
                        (2.0/3.0)*hist['eth'][row]/hist['emag'][row],
                        pressure.mean()/magnetic.mean(), rtol=6e-7)
                    assert hist['emag_pl'][row] <= hist['emag_vol'][row]*(1+1e-12)
                    assert hist['emag_vol'][row] <= hist['emag'][row]*(1+1e-12)
                for key, value in expected.items():
                    # Snapshots are float32, whereas histories retain float64 precision.
                    np.testing.assert_allclose(hist[key][row], value, rtol=3e-7,
                                               atol=1e-14, err_msg=f'{name}/{row}/{key}')
            for key in ('vort_mean', 'vort_rms', 'vort_xy', 'vort_z'):
                assert hist[key][0] == 0 and hist[key][-1] > 0, (name, key)
            np.testing.assert_allclose(hist['vort_rms']**2,
                                       hist['vort_xy']**2 + hist['vort_z']**2, rtol=1e-13)
            assert (hist['vort_mean'] <= hist['vort_rms']*(1+1e-13)).all(), name
            assert hist['ekin'][-1] > 0 and hist['mean_mach'][-1] > 0, name
            assert hist['fcold_mid'][0] == (1.0 if state == 'cold' else 0.0), name
            if fluid == 'mhd':
                assert (hist['emag'] > 0).all(), name
            else:
                for key in ('emag', 'emag_pl', 'emag_vol'):
                    assert (hist[key] == 0).all(), name
    except (AssertionError, OSError, ValueError, KeyError) as error:
        logger.warning('CGM history regression failed: %s', error, exc_info=True)
        return False
    for directory in (root, root / 'bin'):
        for path in directory.glob(PREFIX + '*'):
            if path.is_file():
                path.unlink()
    return True
