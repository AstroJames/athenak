#!/usr/bin/env python3
"""Executable gates for the opt-in native-face Maxwell edge construction.

Run directly with --binary, --source and --output. All generated inputs,
checkpoints, commands, and measurements stay in the requested output directory.
The native reader checks the documented restart layout, active cell coverage,
and duplicate faces. Manufactured modes are written only to fresh test fixtures.
The DC Fourier/ARS443 reference is independent of AthenaK reconstruction and
low-storage evolution code. A separate finite-field coupled case tests the
conserved total energy, not merely a magnetic norm.
"""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import traceback

import numpy as np


def parameters(text):
    result, block = {}, None
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].strip()
        if line.startswith('<'):
            block = line.strip('<>')
            result.setdefault(block, {})
        elif '=' in line and block:
            key, value = line.split('=', 1)
            result[block][key.strip()] = value.strip()
    return result


def set_parameters(par, overrides):
    par = copy.deepcopy(par)
    for name, value in overrides.items():
        block, key = name.split('/', 1)
        par.setdefault(block, {})[key] = str(value).lower() if isinstance(value, bool) else str(value)
    return par


def write_input(path, par):
    path.write_text('\n'.join('<'+b+'>\n'+'\n'.join(k+' = '+v for k, v in p.items())
                              for b, p in par.items() if b != 'par_end')+'\n')


class Native:
    """Double-precision, uniform Cartesian MHD restart reader, no AMR."""

    def __init__(self, path):
        self.path = Path(path)
        self.raw = self.path.read_bytes()
        end = self.raw.index(b'<par_end>\n') + 10
        self.par = parameters(self.raw[:end].decode())
        cursor = end
        self.blocks, self.level = struct.unpack_from('=2i', self.raw, cursor)
        cursor += 8
        self.region = struct.unpack_from('=9d', self.raw, cursor)
        cursor += 72
        self.global_indcs = struct.unpack_from('=19i', self.raw, cursor)
        cursor += 76
        self.indcs = struct.unpack_from('=19i', self.raw, cursor)
        cursor += 76
        self.time, self.dt, self.cycle = struct.unpack_from('=ddi', self.raw, cursor)
        cursor += 20
        self.locations = np.frombuffer(self.raw, '<i4', self.blocks*4, cursor).reshape(-1, 4)
        cursor += 20*self.blocks  # locations and float cost array
        self.shape = np.array(self.global_indcs[1:4][::-1])
        self.block_shape = np.array(self.indcs[1:4][::-1])
        self.ng = self.indcs[0]
        self.storage = np.where(self.block_shape > 1, self.block_shape+2*self.ng, 1)
        self.origin = np.array([self.indcs[8], self.indcs[6], self.indcs[4]])
        assert np.all(self.locations[:, 3] == self.level)
        assert np.prod(self.shape // self.block_shape) == self.blocks
        physics = self.par['mhd']
        enabled = lambda key: physics.get(key, 'false').lower() in ('true', '1')
        assert not (enabled('electric_ct') and enabled('resistive_rel'))
        assert int(physics.get('nscalars', '0')) == 0
        self.nvars = 8 if enabled('resistive_rel') else 5
        if enabled('relativistic_viscosity'):
            self.nvars += 6
        self.nforce = 0
        if 'turb_driving' in self.par:
            self.nforce = 3*(1+int(self.par['turb_driving'].get('num_components', 1)))
        count = int(np.prod(self.storage))
        self.face_shapes = []
        for axis in range(3):
            shape = self.storage.copy()
            shape[2-axis] += 1
            self.face_shapes.append(shape)
        self.size = 8*((self.nvars+self.nforce)*count +
                       sum(int(np.prod(s)) for s in self.face_shapes))
        self.start = len(self.raw)-self.blocks*self.size
        assert self.start >= cursor+8
        assert struct.unpack_from('=Q', self.raw, self.start-8)[0] == self.size
        self.cons = np.empty((self.nvars, *self.shape))
        self.force = np.empty((self.nforce, *self.shape))
        self.faces, covered_faces = [], []
        for axis in range(3):
            shape = self.shape.copy()
            shape[2-axis] += 1
            self.faces.append(np.zeros(shape))
            covered_faces.append(np.zeros(shape, dtype=bool))
        covered = np.zeros(self.shape, dtype=np.uint8)
        self.shared_error = 0.0
        active = tuple(slice(int(o), int(o+n)) for o, n in zip(self.origin, self.block_shape))
        for m, location in enumerate(self.locations):
            lower = location[:3][::-1]*self.block_shape
            target = tuple(slice(int(o), int(o+n)) for o, n in zip(lower, self.block_shape))
            covered[target] += 1
            offset = self.start + m*self.size
            cons = np.frombuffer(self.raw, '<f8', self.nvars*count, offset).reshape(self.nvars, *self.storage)
            self.cons[(slice(None),)+target] = cons[(slice(None),)+active]
            offset += self.nvars*count*8
            for axis, shape in enumerate(self.face_shapes):
                length = int(np.prod(shape))
                face = np.frombuffer(self.raw, '<f8', length, offset).reshape(shape)
                fa, ft = list(active), list(target)
                a = 2-axis
                fa[a] = slice(self.origin[a], self.origin[a]+self.block_shape[a]+1)
                ft[a] = slice(lower[a], lower[a]+self.block_shape[a]+1)
                values = face[tuple(fa)]
                duplicate = covered_faces[axis][tuple(ft)]
                if np.any(duplicate):
                    self.shared_error = max(self.shared_error, float(np.max(abs(
                        self.faces[axis][tuple(ft)][duplicate]-values[duplicate]))))
                self.faces[axis][tuple(ft)] = values
                covered_faces[axis][tuple(ft)] = True
                offset += length*8
            if self.nforce:
                force = np.frombuffer(self.raw, '<f8', self.nforce*count, offset).reshape(self.nforce, *self.storage)
                self.force[(slice(None),)+target] = force[(slice(None),)+active]
        assert np.all(covered == 1) and all(np.all(x) for x in covered_faces)
        assert np.isfinite(self.cons).all() and all(np.isfinite(x).all() for x in self.faces)
        self.bcc = np.stack([.5*(np.take(b, np.arange(self.shape[2-c]), axis=2-c)
                                  +np.take(b, np.arange(1, self.shape[2-c]+1), axis=2-c))
                             for c, b in enumerate(self.faces)])

    def divergence(self):
        div = np.zeros(self.shape)
        for c, b in enumerate(self.faces):
            if self.shape[2-c] > 1:
                dx = (self.region[3+c]-self.region[c])/self.shape[2-c]
                div += np.diff(b, axis=2-c)/dx
        return float(np.max(abs(div)))


def compare(a, b, exact=False, weak=False):
    assert a.cycle == b.cycle and abs(a.time-b.time) < 1e-13
    errors = {}
    for key, x, y in [('conserved', a.cons, b.cons), ('forcing', a.force, b.force)] + [
            ('B'+str(c), a.faces[c], b.faces[c]) for c in range(3)]:
        assert x.shape == y.shape
        if not x.size:
            continue
        errors[key] = float(np.max(abs(x-y)))
        if exact:
            assert np.array_equal(x, y), (key, errors[key])
        else:
            atol = 2e-17 if weak and key.startswith('B') else 3e-12
            assert np.allclose(x, y, rtol=3e-12, atol=atol), (key, errors[key])
    if weak:
        errors['electric'] = float(np.max(abs(a.cons[5:8]-b.cons[5:8])))
        assert errors['electric'] < 2e-17
    return errors


def seed_mode(template, output, modes, velocity=(0., 0., 0.), amplitude=1e-6):
    h = Native(template)
    assert h.nvars == 8 and not h.nforce
    raw = bytearray(h.raw)
    modes, velocity = np.array(modes), np.array(velocity)
    n = h.shape[::-1]
    # Equal x/y wave numbers make (Bx,By,Bz)=(1,-1,0) discretely solenoidal.
    assert modes[0] == modes[1] and n[0] == n[1]
    bvec = np.array([1., -1., 0.])
    null = np.any(2*abs(modes) == n)
    for m, location in enumerate(h.locations):
        faces = []
        for c, shape in enumerate(h.face_shapes):
            z, y, x = np.indices(shape)
            idx = [x-h.origin[2]+location[0]*h.block_shape[2],
                   y-h.origin[1]+location[1]*h.block_shape[1],
                   z-h.origin[0]+location[2]*h.block_shape[0]]
            if null:
                parity = sum(i for i, k in zip(idx, modes) if k != 0) % 2
                face = amplitude*bvec[c]*(1-2*parity)
            else:
                coord = [i+.5 for i in idx]
                coord[c] = coord[c]-.5
                phase = .37 + 2*np.pi*sum(k*q/nn for k, q, nn in zip(modes, coord, n))
                face = amplitude*bvec[c]*np.cos(phase)
            faces.append(face)
        bcc = np.stack([.5*(np.take(b, np.arange(h.storage[2-c]), axis=2-c)
                             +np.take(b, np.arange(1, h.storage[2-c]+1), axis=2-c))
                        for c, b in enumerate(faces)])
        lor = 1/np.sqrt(1-float(velocity@velocity))
        cons = np.zeros((8, *h.storage))
        cons[0] = lor
        cons[1:4] = (5*lor*lor*velocity)[:, None, None, None]
        cons[4] = 5*lor*lor-1-lor+.5*np.sum(bcc*bcc, axis=0)
        offset = h.start+m*h.size
        for array in [cons]+faces:
            buf = np.asarray(array, '<f8').tobytes()
            raw[offset:offset+len(buf)] = buf
            offset += len(buf)
    output.write_bytes(raw)
    new = Native(output)
    assert new.cycle == 0 and new.divergence() < 1e-17
    return new


def cross(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def mode_projection(state, modes, amplitude=1e-6):
    n = state.shape[-1]
    z, y, x = np.indices(state.shape)
    phase = .37+2*np.pi*(modes[0]*(x+.5)+modes[1]*(y+.5)+modes[2]*(z+.5))/n
    measured = [2*np.mean(state.cons[5+c]*np.exp(-1j*phase))/amplitude for c in range(3)]
    for c in range(3):
        lo = np.take(state.faces[c], np.arange(state.shape[2-c]), axis=2-c)
        measured.append(2*np.mean(lo*np.exp(-1j*(phase-np.pi*modes[c]/n)))/amplitude)
    return np.array(measured)


def dc_reference(modes, n, dt, steps, eta):
    """Independent periodic native Maxwell symbol + original ARS443 tableau."""
    theta = 2*np.pi*np.array(modes)/n
    s, c = np.sin(theta/2), np.cos(theta/2)
    d = 2*n*s
    nu = float(d@s)
    matrix = np.block([[-nu*np.eye(3), 1j*cross(d*c)@np.diag(c)],
                       [-1j*np.diag(c)@cross(d*c), cross(d)@cross(s)]])
    stiff = np.diag([-1/eta]*3+[0]*3)
    ae = np.array([[0, 0, 0, 0, 0], [.5, 0, 0, 0, 0],
                   [11/18, 1/18, 0, 0, 0], [5/6, -5/6, .5, 0, 0],
                   [.25, 7/4, 3/4, -7/4, 0]])
    ai = np.array([[0, 0, 0, 0, 0], [0, .5, 0, 0, 0],
                   [0, 1/6, .5, 0, 0], [0, -.5, .5, .5, 0],
                   [0, 1.5, -1.5, .5, .5]])
    stages, eye = [], np.eye(6, dtype=complex)
    for i in range(5):
        rhs = eye.copy()
        for j in range(i):
            rhs += dt*(ae[i, j]*matrix+ai[i, j]*stiff)@stages[j]
        stages.append(np.linalg.solve(eye-dt*ai[i, i]*stiff, rhs))
    # Physical-position Fourier coefficients, normalized to initial field amplitude.
    initial = np.array([0, 0, 0, 1, -1, 0], complex)
    return np.linalg.matrix_power(stages[-1], steps)@initial


def gs_c_wave_error(state):
    """Diagonal transverse wave reduced to one periodic phase coordinate i+j.

    The two face B components are opposite, E has only a z component. Each
    transverse GS slope contributes half the sum of its two candidate slopes.
    Use full ARS explicit rows in the nonconducting limit (eta=1e20).
    """
    def left(a, b, c, d, e):
        beta = np.array([13/12*(a-2*b+c)**2 + .25*(a-4*b+3*c)**2,
                         13/12*(b-2*c+d)**2 + .25*(b-d)**2,
                         13/12*(c-2*d+e)**2 + .25*(3*c-4*d+e)**2])
        weights = np.array([1., 6., 3.])[:, None]*(1+((beta[0]-beta[2])/(beta+1e-42))**2)
        poly = np.array([2*a-7*b+11*c, -b+5*c+2*d, 2*c+5*d-e])
        return np.sum(weights*poly, axis=0)/(6*np.sum(weights, axis=0))

    def pair(field):
        stencil = [np.roll(field, k) for k in (3, 2, 1, 0, -1, -2)]
        return left(*stencil[:5]), left(*stencil[:0:-1])

    def rhs(y):
        e, b = y
        u, v = pair(e)
        bl, br = pair(b)
        face = .5*(u+v)
        low = np.roll(face, 1)
        slope_hi = .5*((face-e)+(low-np.roll(e, 1)))
        # Low and high slopes must use cells on the corresponding side.
        slope_lo = .5*((face-np.roll(e, 1))+(low-np.roll(e, 2)))
        edge = .5*(face+low+slope_hi+slope_lo) - (br-bl)
        cl, cr = pair(.5*(b+np.roll(b, -1)))
        flux = .5*(cl+cr-v+u)
        return n*np.array([2*(flux-np.roll(flux, -1)), edge-np.roll(edge, -1)])

    n = state.shape[-1]
    phase = .37+4*np.pi*(np.arange(n)+.5)/n
    y = 1.e-6*np.array([np.zeros(n), np.cos(phase)])
    rows = [(.5,), (11/18, 1/18), (5/6, -5/6, .5), (.25, 7/4, 3/4, -7/4)]
    for _ in range(state.cycle):
        stage, derivatives = y, []
        for row in rows:
            derivatives.append(rhs(stage))
            stage = y+state.dt*sum(a*d for a, d in zip(row, derivatives))
        y = stage
    j, i = np.indices((n, n))
    e, b = y[:, (i+j) % n]
    return float(max(np.max(abs(state.cons[7, 0]-e)),
                     np.max(abs(state.faces[0][0, :, :n]-b)),
                     np.max(abs(state.faces[1][0, :n, :]+b)))/1.e-6)


class Harness:
    def __init__(self, args):
        self.args = args
        self.source = args.source.resolve()
        self.binary = args.binary.resolve()
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.results = {'binary': str(self.binary),
                        'sha256': hashlib.sha256(self.binary.read_bytes()).hexdigest(),
                        'checks': [], 'runs': []}

    def save(self):
        (self.output/'results.json').write_text(json.dumps(self.results, indent=2)+'\n')

    def run(self, name, input_file, overrides, ranks=1, restart=None, binary=None):
        directory = self.output/name
        directory.mkdir()
        par = parameters((self.source/'inputs'/input_file).read_text())
        # AthenaK accepts exactly one restart output and one event log output.
        par = {b: p for b, p in par.items() if not (
            b.startswith('output') and p.get('file_type') in ('rst', 'log'))}
        common = {'job/basename': name, 'time/integrator': 'imex3_ars443',
                  'time/cfl_number': .3, 'time/nlim': 8, 'time/tlim': 100.,
                  'time/ndiag': 1, 'mesh/nghost': 4,
                  'mhd/resistive_edge': getattr(self.args, 'edge', 'maxwell'), 'mhd/fofc_force': False,
                  'output98/file_type': 'rst', 'output98/dcycle': 4,
                  'output98/dt': -1, 'output98/file_number': 0,
                  'output99/file_type': 'log', 'output99/dcycle': 1}
        par = set_parameters(par, dict(common, **overrides))
        write_input(directory/'input.athinput', par)
        cmd = [str(binary or self.binary)]
        if restart:
            cmd += ['-r', str(restart)]
        cmd += ['-i', str(directory/'input.athinput')]
        if ranks > 1 or getattr(self.args, 'always_mpi', False):
            cmd = [self.args.mpiexec, '-n', str(ranks)] + cmd
        env = os.environ.copy()
        env['OMP_NUM_THREADS'] = str(self.args.threads)
        env['OMP_PROC_BIND'] = 'false'
        record = {'name': name, 'command': cmd, 'ranks': ranks}
        (directory/'command.json').write_text(json.dumps(record, indent=2)+'\n')
        with (directory/'solver.log').open('w') as stream:
            proc = subprocess.run(cmd, cwd=directory, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT, timeout=self.args.timeout)
        record['returncode'] = proc.returncode
        self.results['runs'].append(record)
        self.save()
        assert proc.returncode == 0, (name, (directory/'solver.log').read_text()[-2000:])
        checkpoints = sorted((directory/'rst').glob('*.rst'))
        assert checkpoints, name
        state = Native(checkpoints[-1])
        record.update(cycle=state.cycle, time=state.time, divB=state.divergence(),
                      shared_face_error=state.shared_error)
        event_path = directory/(name+'.log')
        if event_path.exists():
            lines = [x for x in event_path.read_text().splitlines() if x.strip() and not x.startswith('#')]
            values = np.array([list(map(float, x.split())) for x in lines])
            if values.size:
                record['events'] = {key: float(values[:, i].sum()) for i, key in
                    [(1, 'dfloor'), (2, 'efloor'), (3, 'tfloor'), (4, 'vceil'), (5, 'failure'), (7, 'fofc')]}
                assert all(record['events'][key] == 0 for key in ['dfloor', 'efloor', 'tfloor', 'vceil', 'failure']), record
        self.save()
        return state

    def check(self, name, function):
        try:
            evidence = function()
            record = {'name': name, 'passed': True, 'evidence': evidence}
        except Exception as error:
            record = {'name': name, 'passed': False, 'error': repr(error)}
            (self.output/(name+'-failure.txt')).write_text(traceback.format_exc())
        self.results['checks'].append(record)
        self.save()
        print(json.dumps(record), flush=True)
        return record['passed']

    def mode_case(self, name, dimension, modes, reconstruction='wenoz', ranks=1,
                  block=16, velocity=(0., 0., 0.), eta=1e20, force=False, steps=8):
        n = 16
        overrides = {'mesh/nx1': n, 'mesh/nx2': n, 'mesh/nx3': n if dimension == 3 else 1,
                     'meshblock/nx1': block, 'meshblock/nx2': block,
                     'meshblock/nx3': block if dimension == 3 else 1,
                     'mhd/reconstruct': reconstruction, 'mhd/fofc': force,
                     'mhd/resistivity': eta, 'mhd/fofc_force': force, 'time/nlim': 0}
        for c in (1, 2, 3):
            overrides.update({f'mesh/x{c}min': 0, f'mesh/x{c}max': 1,
                              f'mesh/ix{c}_bc': 'periodic', f'mesh/ox{c}_bc': 'periodic'})
        fixture_input = 'tests/rsrmhd_charged_vortex.athinput'
        template = self.run(name+'_template', fixture_input, overrides, ranks=ranks)
        fixture = self.output/(name+'_fixture.rst')
        initial = seed_mode(template.path, fixture, modes, velocity)
        overrides['time/nlim'] = steps
        final = self.run(name, fixture_input, overrides, ranks=ranks, restart=fixture)
        return initial, final

    def mode_gates(self):
        records = {}
        for dimension in (2, 3):
            modes = (2, 2, 2 if dimension == 3 else 0)
            for method in ('dc', 'wenoz'):
                name = f'mode{dimension}_{method}'
                initial, final = self.mode_case(name, dimension, modes, method)
                records[name] = final
                if (dimension == 2 and method == 'wenoz'
                        and getattr(self.args, 'edge', 'maxwell') == 'gs_c'):
                    err = gs_c_wave_error(final)
                    assert err < 5e-10, err
                    self.results.setdefault('mode_reference_errors', {})['gs_c_wenoz'] = err
                assert final.divergence() < 2e-16
                if method == 'dc':
                    predicted = dc_reference(modes, 16, final.dt, final.cycle, 1e20)
                    measured = mode_projection(final, modes)
                    err = float(np.max(abs(measured-predicted)))
                    assert err < 5e-10, (name, err, measured, predicted)
                    self.results.setdefault('mode_reference_errors', {})[name] = err
                _, split = self.mode_case(name+'_blocks', dimension, modes, method, block=8)
                compare(final, split, weak=True)
                if self.args.mpi:
                    _, parallel = self.mode_case(name+'_mpi', dimension, modes, method, block=8, ranks=2)
                    compare(split, parallel, weak=True)
                    if dimension == 3 and method == 'wenoz':
                        _, uneven = self.mode_case(name+'_mpi3', dimension, modes, method,
                                                   block=8, ranks=3)
                        compare(split, uneven, weak=True)
            _, forced = self.mode_case(f'mode{dimension}_forced', dimension, modes,
                                       'wenoz', force=True)
            compare(records[f'mode{dimension}_dc'], forced, weak=True)
            # Passive uniform velocity must not alter transverse vacuum Maxwell fields.
            velocity = np.array(modes, float)
            velocity *= 1e-4/np.linalg.norm(velocity)
            _, moving = self.mode_case(f'mode{dimension}_moving', dimension, modes,
                                       velocity=velocity)
            stationary = records[f'mode{dimension}_wenoz']
            assert max(np.max(abs(a-b)) for a, b in zip(stationary.faces, moving.faces)) < 2e-17
            assert np.max(abs(stationary.cons[5:8]-moving.cons[5:8])) < 2e-17
            # The exact multidimensional averaging null must no longer be invariant.
            initial, null = self.mode_case(f'null{dimension}', dimension,
                                          (8, 8, 0), 'dc', steps=4)
            norm = lambda h: sum(np.sum(b*b) for b in h.faces)
            gain = norm(null)/norm(initial)
            assert gain < 1e-4, (dimension, gain)
            self.results.setdefault('null_gains', {})[str(dimension)] = gain
        return {'reference': self.results.get('mode_reference_errors'),
                'null_gains': self.results.get('null_gains'), 'mpi': self.args.mpi}

    def stiff_modes(self):
        errors = {}
        for dimension in (2, 3):
            modes = (2, 2, 2 if dimension == 3 else 0)
            for h in (1., 40.3436, 1000.):
                eta = (.3/16)/h
                name = f'stiff{dimension}_h{h:g}'
                _, state = self.mode_case(name, dimension, modes, 'dc', eta=eta)
                predicted = dc_reference(modes, 16, state.dt, state.cycle, eta)
                error = float(np.max(abs(mode_projection(state, modes)-predicted)))
                assert error < 5e-10, (name, error)
                assert state.divergence() < 2e-16
                errors[name] = error
        return errors

    def one_dimensional(self):
        common = {'mesh/nx1': 32, 'meshblock/nx1': 32, 'mhd/fofc': False,
                  'mhd/resistivity': .001, 'time/nlim': 8, 'time/tlim': 100.}
        gs = self.run('oned_gs07', 'tests/rsrmhd_maxwell_ohm.athinput',
                      dict(common, **{'mhd/resistive_edge': 'gs07'}))
        candidate = self.run('oned_'+getattr(self.args, 'edge', 'maxwell'), 'tests/rsrmhd_maxwell_ohm.athinput', common)
        return compare(gs, candidate, exact=True)

    def coupled(self):
        common = {'mesh/nghost': 4, 'mhd/electric_ct': False,
                  'mhd/reconstruct': 'wenoz', 'mhd/fofc': True,
                  'time/nlim': 8, 'problem/velocity_rms': .05,
                  'problem/magnetic_configuration': 'random',
                  'problem/magnetic_rms': .03, 'problem/plasma_beta': 0.,
                  'problem/profile_name': 'profile', 'problem/restart_state_name': 'state',
                  'turb_driving/num_components': 1}
        fixture = 'tests/rsrmhd_coupled_restart.athinput'
        continuous = self.run('coupled_reference', fixture, common)
        split = self.run('coupled_split', fixture, dict(common, **{'time/nlim': 4}))
        restarted = self.run('coupled_restart', fixture, common, restart=split.path)
        errors = compare(continuous, restarted)
        history = np.loadtxt(continuous.path.parent.parent/'coupled_reference.user.hst')
        assert history.shape[1] == 48
        residual = history[:, 20]-history[0, 20]-history[:, 21]+history[:, 42]
        momentum = history[:, 17:20]-history[0, 17:20]-history[:, 22:25]+history[:, 43:46]
        assert np.max(abs(residual)) < 2e-10 and np.max(abs(momentum)) < 2e-10
        assert history[-1, 21] > 0 and history[-1, 42] > 0
        assert np.max(history[:, 8]) > 0  # evolved viscous stress is exercised
        assert continuous.divergence() < 2e-12
        if self.args.mpi:
            parallel = self.run('coupled_mpi_reference', fixture, common, ranks=2)
            compare(continuous, parallel)
            redistributed = self.run('coupled_mpi_restart', fixture, common, ranks=2, restart=split.path)
            compare(parallel, redistributed)
        return {'restart_errors': errors, 'energy_residual': float(np.max(abs(residual))),
                'momentum_residual': float(np.max(abs(momentum))), 'mpi': self.args.mpi}

    def ideal_unchanged(self):
        if self.args.baseline is None:
            return {'available': False, 'reason': 'No pre-change executable supplied'}
        common = {'time/integrator': 'rk3', 'time/nlim': 8, 'mesh/nx1': 32,
                  'meshblock/nx1': 32, 'mhd/resistive_edge': 'gs07',
                  'mhd/rsolver': 'llf', 'mhd/reconstruct': 'wenoz'}
        # The baseline ignores the new input option; compare its original default path.
        a = self.run('ideal_new', 'srmhd/mub1.athinput', common)
        b = self.run('ideal_old', 'srmhd/mub1.athinput', common, binary=self.args.baseline.resolve())
        return compare(a, b, exact=True)

    def localized_fofc(self):
        # A cold, sharp shear layer produces localized fallback without forcing
        # the flags. It crosses the x-block interfaces, including corner halos.
        common = {'mesh/nx1': 16, 'mesh/nx2': 16,
                  'meshblock/nx1': 16, 'meshblock/nx2': 16,
                  'time/nlim': 8, 'mhd/resistivity': .01,
                  'mhd/reconstruct': 'wenoz', 'mhd/fofc': True,
                  'mhd/shear_viscosity': .001, 'mhd/shear_relaxation_time': .05,
                  'problem/shear_four_velocity': 3., 'problem/shear_width': .01,
                  'problem/perturbation': .1, 'problem/pressure': .1/3.,  # e_int = 0.1
                  'problem/background_b1': .13, 'problem/background_b2': -.07,
                  'problem/background_b3': .11,
                  'problem/viscous_diagnostic_name': 'test',
                  'problem/viscous_profile_name': 'none'}
        fixture = 'tests/rsrmhd_viscous_kh.athinput'
        single = self.run('localized_single', fixture, common)
        count = self.results['runs'][-1]['events']['fofc']
        assert count > 0, 'No natural FOFC activation; this is missing coverage'
        split_args = dict(common, **{'meshblock/nx1': 8, 'meshblock/nx2': 8})
        split = self.run('localized_blocks', fixture, split_args)
        errors = compare(single, split)
        assert single.divergence() < 2e-12 and split.divergence() < 2e-12
        if self.args.mpi:
            parallel = self.run('localized_mpi2', fixture, split_args, ranks=2)
            compare(split, parallel)
            uneven = self.run('localized_mpi3', fixture, split_args, ranks=3)
            compare(split, uneven)
        # A longitudinal wave puts the viscous predictor on shared 1D faces.
        fixture = 'tests/rsrmhd_viscous_longitudinal.athinput'
        args = {'mesh/nx1': 64, 'meshblock/nx1': 64, 'time/nlim': 1, 'mhd/fofc': True,
                'mhd/pfloor': .33237, 'mhd/resistivity': .01, 'mhd/shear_viscosity': .08,
                'problem/amplitude': .1}
        one = self.run('longitudinal_single', fixture, args)
        assert self.results['runs'][-1]['events']['fofc'] > 0
        many = self.run('longitudinal_blocks', fixture, {**args, 'meshblock/nx1': 8})
        compare(one, many)
        # Reading a partially updated neighbour breaks reflection symmetry.
        linear = self.run('longitudinal_linear', fixture, {
            'mesh/nx1': 64, 'meshblock/nx1': 64, 'mhd/linearized_shear_target_1d': True})
        mx = linear.cons[1, 0, 0]
        assert np.max(abs(mx + mx[::-1])) < 1.e-12
        return {'natural_fofc_count': count, 'block_errors': errors, 'mpi': self.args.mpi}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--edge', choices=['maxwell', 'gs_c'], default='maxwell')
    parser.add_argument('--mpi', action='store_true')
    parser.add_argument('--always-mpi', action='store_true',
                        help='Launch even one-rank runs through the MPI wrapper')
    parser.add_argument('--mpiexec', default='mpirun')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--sections', nargs='+', default=['oned', 'modes', 'stiff', 'coupled', 'ideal', 'localized'])
    args = parser.parse_args()
    harness = Harness(args)
    methods = {'oned': harness.one_dimensional, 'modes': harness.mode_gates,
               'coupled': harness.coupled, 'ideal': harness.ideal_unchanged,
               'localized': harness.localized_fofc, 'stiff': harness.stiff_modes}
    for section in args.sections:
        harness.check(section, methods[section])
    sys.exit(0 if all(c['passed'] for c in harness.results['checks']) else 1)


_REGRESSION_RESULTS = None


def run(**kwargs):
    """Entry point for AthenaK's existing Python regression runner (serial)."""
    global _REGRESSION_RESULTS
    scratch = Path(tempfile.mkdtemp(prefix='maxwell-edge-', dir=Path.cwd()/'build/src'))
    args = argparse.Namespace(binary=Path.cwd()/'build/src/athena',
                              source=Path(__file__).resolve().parents[3],
                              output=scratch/'runs', baseline=None, mpi=False,
                              always_mpi=False, mpiexec='mpirun', threads=1, timeout=240)
    harness = Harness(args)
    for name, method in [('oned', harness.one_dimensional), ('modes', harness.mode_gates),
                         ('stiff', harness.stiff_modes), ('coupled', harness.coupled),
                         ('localized', harness.localized_fofc)]:
        harness.check(name, method)
    _REGRESSION_RESULTS = harness.output/'results.json'


def analyze():
    if _REGRESSION_RESULTS is None:
        return False
    report = json.loads(_REGRESSION_RESULTS.read_text())
    return all(check['passed'] for check in report['checks'])


if __name__ == '__main__':
    main()
