#!/usr/bin/env python3
"""Across-sheet profiles y=y_X at exact snapshot/catalogue cycles (uniform 2D MHD).

Example:
  python reconnection_profiles.py RUN --output RUN/xpoint_profiles
  python reconnection_profiles.py RUN --output RUN/xpoint_profiles --latest

Each compressed NPZ stores fields[X, quantity, x], at_X[X, quantity], x, x_X,
y_X, signed online rates, boundary-extrapolation flags, and JSON metadata.
Only complete snapshots with an EXACT matching X-catalogue cycle are used.
Cuts use native cell-centre x coordinates over the full domain. Quantities are
interpolated from cell-centred snapshots, NOT exact solver-stage fluxes or the
staggered-field diagnostic. Near physical edges, at most half a cell of linear
extrapolation is necessary; this is flagged. Derivatives use centred differences
and second-order one-sided differences at the outermost cell centres.
"""
import argparse
import csv
import json
import os
import struct
from pathlib import Path

import numpy as np

import bin_convert


PRIMITIVES = ('dens', 'eint', 'velx', 'vely', 'velz', 'bcc1', 'bcc2', 'bcc3')


def parameters(header):
    result = {}
    block = ''
    for line in header:
        if line.startswith('<'):
            block = line.strip('<>')
        elif '=' in line:
            key, value = line.split('=', 1)
            result[f'{block}/{key.strip()}'] = value.strip()
    return result


def assemble(data):
    """Assemble uniform native-cell arrays; reject overlaps, holes and refinement."""
    nx, ny = data['Nx1'], data['Nx2']
    if data['Nx3'] != 1 or min(nx, ny) < 3:
        raise ValueError('Only uniform 2D snapshots with at least 3 cells/axis supported')
    dx = (data['x1max']-data['x1min'])/nx
    dy = (data['x2max']-data['x2min'])/ny
    fields = {name: np.empty((ny, nx)) for name in PRIMITIVES}
    cover = np.zeros((ny, nx), dtype=bool)
    for m, g in enumerate(data['mb_geometry']):
        shape = np.asarray(data['mb_data']['dens'][m])[0].shape
        my, mx = shape
        if not (np.isclose((g[1]-g[0])/mx, dx) and
                np.isclose((g[3]-g[2])/my, dy)):
            raise ValueError('Nonuniform/refined mesh not supported')
        i = round((g[0]-data['x1min'])/dx)
        j = round((g[2]-data['x2min'])/dy)
        region = np.s_[j:j+my, i:i+mx]
        if cover[region].any() or cover[region].shape != shape:
            raise ValueError('Overlapping or out-of-bounds mesh block')
        cover[region] = True
        for name in PRIMITIVES:
            fields[name][region] = np.asarray(data['mb_data'][name][m])[0]
    if not cover.all():
        raise ValueError('Incomplete snapshot coverage')
    x = data['x1min']+(np.arange(nx)+.5)*dx
    y = data['x2min']+(np.arange(ny)+.5)*dy
    return x, y, fields


def interpolate(field, x, y, xq, yq):
    """Bilinear interpolation, with explicitly bounded half-cell edge extrapolation."""
    dx, dy = x[1]-x[0], y[1]-y[0]
    if (np.any(xq < x[0]-.500001*dx) or np.any(xq > x[-1]+.500001*dx) or
            np.any(yq < y[0]-.500001*dy) or np.any(yq > y[-1]+.500001*dy)):
        raise ValueError('Query lies outside physical domain')
    i = np.clip(np.floor((xq-x[0])/dx).astype(int), 0, len(x)-2)
    j = np.clip(np.floor((yq-y[0])/dy).astype(int), 0, len(y)-2)
    u, v = (xq-x[i])/dx, (yq-y[j])/dy
    return ((1-u)*(1-v)*field[j, i]+u*(1-v)*field[j, i+1]+
            (1-u)*v*field[j+1, i]+u*v*field[j+1, i+1])


def safe_ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    out = np.full(a.shape, np.nan)
    np.divide(a, b, out=out, where=b != 0)
    return out


def quantities(fields, grads, gamma, eta, nu, b0, rho0):
    """Pointwise Newtonian MHD quantities, mu0=1, dz=0 (all in code units)."""
    rho, eint = fields['dens'], fields['eint']
    p = (gamma-1)*eint
    if np.any(rho <= 0) or np.any(p <= 0):
        raise ValueError('Nonpositive density or gas pressure in profile')
    v = np.stack([fields[k] for k in ('velx', 'vely', 'velz')], axis=-1)
    b = np.stack([fields[k] for k in ('bcc1', 'bcc2', 'bcc3')], axis=-1)
    j = np.stack([grads['bcc3'][1], -grads['bcc3'][0],
                  grads['bcc2'][0]-grads['bcc1'][1]], axis=-1)
    ideal = -np.cross(v, b)
    ohmic = eta*j
    e = ideal+ohmic
    b2, v2 = np.sum(b*b, axis=-1), np.sum(v*v, axis=-1)
    cs, va = np.sqrt(gamma*p/rho), np.sqrt(b2/rho)
    divv = grads['velx'][0]+grads['vely'][1]
    # 3D deviatoric strain with dz=0; isotropic kinematic shear viscosity.
    sxx, syy, szz = grads['velx'][0]-divv/3, grads['vely'][1]-divv/3, -divv/3
    sxy = .5*(grads['velx'][1]+grads['vely'][0])
    sxz, syz = .5*grads['velz'][0], .5*grads['velz'][1]
    qvisc = 2*rho*nu*(sxx*sxx+syy*syy+szz*szz+2*(sxy*sxy+sxz*sxz+syz*syz))
    result = dict(rho=rho, pgas=p, eint=eint, p_over_rho=p/rho,
                  entropy_proxy=p/rho**gamma, pmag=b2/2, ptotal=p+b2/2,
                  Bmag=np.sqrt(b2), speed=np.sqrt(v2), cs=cs, vA=va,
                  beta=safe_ratio(2*p, b2), Mach_sonic=np.sqrt(v2)/cs,
                  Mach_Alfven=safe_ratio(np.sqrt(v2), va),
                  div_v=divv, vort_z=grads['vely'][0]-grads['velx'][1],
                  div_B=grads['bcc1'][0]+grads['bcc2'][1],
                  Q_ohmic=eta*np.sum(j*j, axis=-1), Q_viscous=qvisc,
                  JdotE=np.sum(j*e, axis=-1),
                  pressure_work=-p*divv,
                  dp_dx=(gamma-1)*grads['eint'][0],
                  dp_dy=(gamma-1)*grads['eint'][1],
                  E_z_norm=e[..., 2]/(b0*b0/np.sqrt(rho0)))
    for prefix, array in [('v', v), ('B', b), ('J', j), ('E', e),
                          ('E_ideal', ideal), ('E_ohmic', ohmic),
                          ('mass_flux', rho[..., None]*v),
                          ('Poynting', np.cross(e, b)),
                          ('Lorentz', np.cross(j, b))]:
        for a, axis in enumerate('xyz'):
            result[f'{prefix}_{axis}'] = array[..., a]
    return result


def extract(x, y, fields, points, gamma, eta, nu, b0, rho0):
    # Last sample is the X-point itself; first nx samples span the whole sheet.
    xq = np.column_stack((np.broadcast_to(x, (len(points), len(x))), points[:, 0]))
    yq = np.broadcast_to(points[:, 1, None], xq.shape)
    sampled = {k: interpolate(a, x, y, xq, yq) for k, a in fields.items()}
    grads = {}
    for name in ('eint', 'velx', 'vely', 'velz', 'bcc1', 'bcc2', 'bcc3'):
        gy, gx = np.gradient(fields[name], y[1]-y[0], x[1]-x[0], edge_order=2)
        grads[name] = (interpolate(gx, x, y, xq, yq),
                       interpolate(gy, x, y, xq, yq))
    result = quantities(sampled, grads, gamma, eta, nu, b0, rho0)
    names = list(result)
    values = np.stack(list(result.values()), axis=1)
    extrapolated = (xq < x[0]) | (xq > x[-1]) | (yq < y[0]) | (yq > y[-1])
    return names, values[:, :, :-1], values[:, :, -1], extrapolated


def load_catalogue(path):
    cycles = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            # A live writer may be partway through its final row. Retry next pass.
            if any(row.get(k) in (None, '') for k in
                   ('cycle', 'n_X', 'time', 'x_X', 'y_X', 'rate_signed')):
                continue
            cycles.setdefault(int(row['cycle']), []).append(row)
    return cycles


def process(path, cycles, outdir):
    before = path.stat()
    data = bin_convert.read_binary(str(path))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Snapshot changed while being read')
    cycle = data['cycle']
    if cycle not in cycles:
        raise ValueError(f'No exact-cycle X-point catalogue for cycle {cycle}')
    rows = cycles[cycle]
    n = int(rows[0]['n_X'])
    if len(rows) != max(1, n) or any(int(row['n_X']) != n for row in rows):
        raise ValueError('Duplicate/inconsistent catalogue sample (possible restart overlap)')
    pars = parameters(data['header'])
    gamma, eta, nu, b0, p0 = (float(pars[k]) for k in
                             ['mhd/gamma', 'mhd/ohmic_resistivity', 'mhd/viscosity',
                              'problem/b0', 'problem/p0'])
    rho0 = p0**(1/gamma)
    points = np.array([[float(r['x_X']), float(r['y_X'])] for r in rows if n]).reshape(n, 2)
    online_rates = np.array([float(r['rate_signed']) for r in rows if n])
    exact_time = float(rows[0]['time'])
    # Binary time uses six significant decimal digits. Join by exact integer cycle, not rounded time.
    if not np.isclose(exact_time, data['time'], rtol=5.1e-6, atol=1e-12):
        raise ValueError('Snapshot/catalogue times inconsistent despite matching cycle')
    x, y, fields = assemble(data)
    del data
    names, profiles, at_x, extrapolated = extract(x, y, fields, points,
                                                 gamma, eta, nu, b0, rho0)
    meta = dict(source=str(path), source_size=before.st_size,
                source_mtime_ns=before.st_mtime_ns, cycle=cycle, time=exact_time,
                t_A=(x[-1]-x[0]+x[1]-x[0])*np.sqrt(rho0)/abs(b0),
                gamma=gamma, eta=eta, nu=nu, n_X=n, direction='x at fixed y_X',
                coordinates='code units; x_relative = x - x_X',
                velocities='simulation frame, not X-point-comoving velocities',
                normalization='initial upstream B0*vA0; all other quantities in code units',
                p_over_rho='temperature proxy, not Kelvin',
                beta_and_Mach_Alfven='NaN where B is exactly zero',
                derivatives='second-order cell-centred differences; one-sided at edges',
                electric_field='reconstructed physical -v cross B + eta curl B; not CT EMF',
                heating='continuum estimates from snapshot gradients, not solver budgets',
                boundary='linear extrapolation over at most half a cell, explicitly flagged',
                nulls='online staggered-field coordinates; cell-centred B there need not be zero')
    dest = outdir/(path.stem+'.xprofiles.npz')
    tmp = dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, x=x, x_X=points[:, 0], y_X=points[:, 1],
                        names=np.asarray(names), fields=profiles, at_X=at_x,
                        online_rate_signed=online_rates,
                        boundary_extrapolated=extrapolated,
                        metadata=json.dumps(meta))
    os.replace(tmp, dest)
    return dict(file=dest.name, cycle=cycle, time=exact_time, n_X=n,
                bytes=dest.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--latest', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    catalogues = list(args.run.glob('*.xpoints.csv'))
    if len(catalogues) != 1:
        raise ValueError('Expected exactly one X-point catalogue in run directory')
    cycles = load_catalogue(catalogues[0])
    paths = sorted((args.run/'bin').glob('*.state.*.bin'), reverse=args.latest)
    results, skipped = [], []
    for path in paths:
        dest = args.output/(path.stem+'.xprofiles.npz')
        if dest.exists() and not args.latest:
            with np.load(dest, allow_pickle=False) as previous:
                saved = json.loads(str(previous['metadata']))
            current = path.stat()
            if (saved['source_size'], saved['source_mtime_ns']) == (
                    current.st_size, current.st_mtime_ns):
                continue
        try:
            result = process(path, cycles, args.output)
        except (ValueError, EOFError, KeyError, IndexError, struct.error) as exc:
            skipped.append(dict(source=str(path), reason=str(exc)))
            continue
        results.append(result)
        print(json.dumps(result), flush=True)
        if args.latest:
            break
    (args.output/'extraction_report.json').write_text(json.dumps(
        dict(written=results, skipped=skipped), indent=2))
    if not results and not list(args.output.glob('*.npz')):
        raise RuntimeError('No profiles extracted; see extraction_report.json')


if __name__ == '__main__':
    main()
