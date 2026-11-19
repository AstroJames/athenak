"""Check reservoir ghosts and independent native exhaust BCs in an Athena run.

Usage: python test_reconnection_boundaries.py /path/to/current_sheet_2zone/athena
The pressure depression drives inward flow at both short-box exhausts, so the
diode checks exercise clipping rather than an already outward-only state.
"""
from pathlib import Path
import subprocess
import struct
import sys
import tempfile

import numpy as np


def run(executable, root, exhaust, mode=4, pressure_probe=False,
        consistent=False, exhaust_probe=False):
    directory = root / f"mode{mode}_{exhaust}"
    directory.mkdir()
    source = f"""<job>
basename = boundary
<mesh>
nghost = 4
nx1 = 64
x1min = -0.5
x1max = 0.5
ix1_bc = outflow
ox1_bc = outflow
nx2 = 32
x2min = -0.06
x2max = 0.06
ix2_bc = {exhaust}
ox2_bc = {exhaust}
nx3 = 1
x3min = -0.5
x3max = 0.5
ix3_bc = periodic
ox3_bc = periodic
<meshblock>
nx1 = 64
nx2 = 32
nx3 = 1
<time>
evolution = dynamic
integrator = rk3
cfl_number = 0.4
nlim = 12
tlim = 1
ndiag = 12
<mhd>
eos = ideal
gamma = 1.6666666666666667
reconstruct = wenoz
rsolver = hlld
fofc = true
fofc_max_iterations = 1
resistivity = ohmic
ohmic_resistivity = 1.697056272e-5
viscosity = 1.697056272e-5
<problem>
iprob = 3
b0 = 1.41421356
a0 = 0.125
bg = 0.2
p0 = 1
epsp = 0.2
t_switch = 0
bc_mode = {mode}
consistent_exhaust = {str(consistent).lower()}
"""
    for n, (axis, variable) in enumerate(
            [(1, "mhd_u"), (2, "mhd_u"), (1, "mhd_bcc"), (2, "mhd_bcc")], 1):
        source += f"""<output{n}>
file_type = tab
variable = {variable}
id = q{n}
data_format = %24.16e
dt = 1
slice_x{3-axis} = 0.0
slice_x3 = 0.0
ghost_zones = true
"""
    if pressure_probe or exhaust_probe:
        source = source.replace('nlim = 12', 'nlim = 0')
        source += '<output5>\nfile_type = rst\ndt = 1\n'
    (directory / "test.athinput").write_text(source)
    with (directory / "run.log").open("w") as log:
        subprocess.run([str(executable), "-i", "test.athinput"], cwd=directory,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if pressure_probe or exhaust_probe:
        # Perturb a native checkpoint, then apply BCs without advancing time.
        # This makes the retained physical normal field deliberately nonzero.
        path = sorted((directory/'rst').glob('*.rst'))[-1]
        raw, before = read_restart(path)
        u, bx, by, bz = before
        old_bsq = cell_bsq(bx, by, bz)
        old_ke = 0.5*np.sum(u[1:4]**2, axis=0)/u[0]
        if exhaust_probe:
            # Discretely solenoidal affine perturbation with nonzero transverse
            # derivative, plus inward flow at BOTH y boundaries. This exercises
            # the normal-field recurrence and diode energy reconstruction.
            xf = -0.5+(np.arange(73)-4)/64
            yc = -0.06+(np.arange(40)-4+0.5)*0.12/32
            yf = -0.06+(np.arange(41)-4)*0.12/32
            bx[:] = 0.6 + 0.7*xf[None, None, :] + 0.2*yc[None, :, None]
            by[:] += 0.3 - 0.7*yf[None, :, None]
            u[1] = 0.3*u[0]
            u[2] = -5*yc[None, :, None]*u[0]
            u[3] = 0.1*u[0]
        else:
            bx[:] = 0.6
            by[:] += 0.3
        u[4] += 0.5*(cell_bsq(bx, by, bz)-old_bsq)
        u[4] += 0.5*np.sum(u[1:4]**2, axis=0)/u[0] - old_ke
        modified = directory/'perturbed.rst'
        modified.write_bytes(raw)
        active_u = u[:, :, 4:-4, 4:-4].copy()
        normal_bx = bx[:, 4:-4, [4, 68]].copy()
        normal_by = by[:, [4, 36], 4:-4].copy()
        active_b = [bx[:, 4:-4, 4:-4].copy(), by[:, 4:-4, 4:-4].copy(),
                    bz[:, 4:-4, 4:-4].copy()]
        with (directory/'restart.log').open('w') as log:
            subprocess.run([str(executable), '-r', str(modified), 'time/nlim=0'],
                           cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
        _, after = read_restart(sorted((directory/'rst').glob('*.rst'))[-1])
        u, bx, by, bz = after
        np.testing.assert_array_equal(u[:, :, 4:-4, 4:-4], active_u)
        np.testing.assert_array_equal(bx[:, 4:-4, [4, 68]], normal_bx)
        np.testing.assert_array_equal(by[:, [4, 36], 4:-4], normal_by)
        for got, expected in zip([bx[:, 4:-4, 4:-4], by[:, 4:-4, 4:-4],
                                  bz[:, 4:-4, 4:-4]], active_b):
            np.testing.assert_array_equal(got, expected)
        return after
    arrays = [np.loadtxt(directory / f"tab/boundary.q{n}.00001.tab")
              for n in range(1, 5)]
    for data in arrays:
        assert np.isfinite(data).all()
    return arrays


def read_restart(path):
    """Decode only this test's one-block, double-precision 64x32 MHD restart."""
    raw = bytearray(path.read_bytes())
    start = raw.index(b'<par_end>')+10
    assert struct.unpack_from('=i', raw, start)[0] == 1
    # nmb/root, RegionSize, mesh and block RegionIndcs, time/dt/cycle,
    # one LogicalLocation and cost, then uint64 per-block payload size.
    offset = start+8+72+2*76+16+4+16+4
    shapes = [(5, 1, 40, 72), (1, 40, 73), (1, 41, 72), (2, 40, 72)]
    sizes = [int(np.prod(s)) for s in shapes]
    assert struct.unpack_from('=Q', raw, offset)[0] == 8*sum(sizes)
    offset += 8
    assert len(raw) == offset+8*sum(sizes)
    arrays = []
    for shape, count in zip(shapes, sizes):
        arrays.append(np.frombuffer(raw, dtype='=f8', count=count, offset=offset).reshape(shape))
        offset += 8*count
    return raw, arrays


def cell_bsq(bx, by, bz):
    return (0.5*(bx[:, :, :-1]+bx[:, :, 1:]))**2 + \
           (0.5*(by[:, :-1, :]+by[:, 1:, :]))**2 + \
           (0.5*(bz[:-1, :, :]+bz[1:, :, :]))**2


def check_reservoir_pressure(arrays, mode):
    u, bx, by, bz = arrays
    assert all(np.isfinite(a).all() for a in arrays)
    pressure = (2/3)*(u[4]-0.5*np.sum(u[1:4]**2, axis=0)/u[0]
                      -0.5*cell_bsq(bx, by, bz))
    x = -0.5+(np.arange(72)-4+0.5)/64
    expected = np.broadcast_to(1+0.5*1.41421356**2/np.cosh(x/0.125)**2, pressure.shape)
    ghosts = np.zeros(pressure.shape, dtype=bool)
    ghosts[:, :, :4] = ghosts[:, :, -4:] = True
    if mode == 2:
        ghosts[:, :4, :] = ghosts[:, -4:, :] = True
    np.testing.assert_allclose(pressure[ghosts], expected[ghosts], rtol=2e-14)
    np.testing.assert_allclose(u[0][ghosts], expected[ghosts]**(3/5), rtol=2e-14)
    np.testing.assert_array_equal(u[1:4, ghosts], 0)


def check_consistent_exhaust(arrays, diode=False):
    u, bx, by, bz = arrays
    assert all(np.isfinite(a).all() for a in arrays)
    pressure = (2/3)*(u[4]-0.5*np.sum(u[1:4]**2, axis=0)/u[0]
                      -0.5*cell_bsq(bx, by, bz))
    div = (bx[:, :, 1:]-bx[:, :, :-1])*64 + \
          (by[:, 1:, :]-by[:, :-1, :])*(32/0.12)
    yghosts = np.zeros(div.shape, dtype=bool)
    yghosts[:, :4, :] = yghosts[:, -4:, :] = True
    # Includes physical x/y corners. Upstream x ghosts at active y need not be
    # divergence-free: only the exhaust continuation is repaired here.
    assert np.max(np.abs(div[yghosts])) < 2e-12
    for side, anchor, rows in [(-1, 4, slice(0, 4)), (1, 35, slice(36, 40))]:
        want = np.broadcast_to(pressure[:, anchor:anchor+1, 4:-4], (1, 4, 64))
        np.testing.assert_allclose(pressure[:, rows, 4:-4], want, rtol=2e-14)
        for component in (0, 1, 3):
            want = np.broadcast_to(u[component, :, anchor:anchor+1, 4:-4], (1, 4, 64))
            np.testing.assert_array_equal(u[component, :, rows, 4:-4], want)
        want = u[2, :, anchor:anchor+1, 4:-4]
        assert np.all(side*want < 0), 'Probe must produce inward flow on both sides'
        want = np.zeros((1, 4, 64)) if diode else np.broadcast_to(want, (1, 4, 64))
        np.testing.assert_array_equal(u[2, :, rows, 4:-4], want)
        np.testing.assert_array_equal(
            bx[:, rows, 4:69], np.broadcast_to(bx[:, anchor:anchor+1, 4:69], (1, 4, 65)))
        np.testing.assert_array_equal(
            bz[:, rows, 4:-4], np.broadcast_to(bz[:, anchor:anchor+1, 4:-4], (2, 4, 64)))
    check_reservoir_pressure(arrays, 4)


def check_consistent_rejections(executable, root, source):
    cases = {
        'mode3': ('bc_mode = 4', 'bc_mode = 3'),
        'one_dimensional': ('nx2 = 32', 'nx2 = 1'),
        'reflecting_exhaust': ('ix2_bc = outflow', 'ix2_bc = reflect'),
    }
    for name, (old, new) in cases.items():
        directory = root/name
        directory.mkdir()
        (directory/'test.athinput').write_text(source.replace(old, new))
        result = subprocess.run([str(executable), '-i', 'test.athinput'],
                                cwd=directory, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert result.returncode != 0 and 'consistent_exhaust requires' in result.stdout


def check_upstream(arrays):
    u, _, b, _ = arrays
    ghosts = np.abs(u[:, 2]) > 0.5
    x = u[ghosts, 2]
    pressure = 1 + 0.5 * 1.41421356**2 / np.cosh(x / 0.125)**2
    by = 1.41421356 * np.tanh(x / 0.125)
    np.testing.assert_allclose(u[ghosts, 3], pressure**(3/5), rtol=2e-14)
    np.testing.assert_array_equal(u[ghosts, 4:7], 0)
    np.testing.assert_allclose(u[ghosts, 7],
                               pressure / (2/3) + np.sum(b[ghosts, 3:6]**2, axis=1)/2,
                               rtol=2e-14)
    np.testing.assert_allclose(b[ghosts, 4], by, rtol=2e-14)
    np.testing.assert_allclose(b[ghosts, 5], 0.2, rtol=2e-14)


def check_exhaust(arrays, diode=False, legacy=False):
    _, u, _, b = arrays
    clipped = 0
    for side, active in [(-1, 4), (1, 35)]:
        ghosts = u[:, 2] * side > 0.06
        expected = u[active, 3:].copy()
        if diode and side * expected[2] < 0:
            clipped += 1
            if legacy:
                expected[4] -= 0.5 * expected[2]**2 / expected[0]
            expected[2] = 0
        np.testing.assert_allclose(u[ghosts, 3:],
                                   np.broadcast_to(expected, (4, 5)), rtol=2e-14)
        # Tangential B is copied. The normal boundary face stays CT-evolved.
        for column in (3, 5):
            np.testing.assert_allclose(b[ghosts, column], b[active, column],
                                       rtol=2e-14, atol=1e-15)
    if diode:
        assert clipped == 2, "Test must drive backflow at both exhaust boundaries"
    else:
        assert u[4, 5] > 0 and u[35, 5] < 0, "Outflow test must contain backflow"


def main():
    executable = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="reconnection-bcs-") as name:
        root = Path(name)
        for exhaust, mode in [("outflow", 4), ("diode", 4), ("outflow", 3)]:
            arrays = run(executable, root, exhaust, mode)
            check_upstream(arrays)
            check_exhaust(arrays, diode=(exhaust == "diode" or mode == 3),
                          legacy=(mode == 3))
            print(f"PASS: reservoir + {exhaust}, mode {mode}")
        for mode in (2, 3, 4):
            probe_root = root/f'pressure_mode{mode}'
            probe_root.mkdir()
            arrays = run(executable, probe_root, 'outflow', mode, pressure_probe=True)
            check_reservoir_pressure(arrays, mode)
            print(f'PASS: reservoir pressure with evolved normal fields, mode {mode}')
        for exhaust in ('outflow', 'diode'):
            probe_root = root/f'consistent_{exhaust}'
            probe_root.mkdir()
            arrays = run(executable, probe_root, exhaust, consistent=True,
                         exhaust_probe=True)
            check_consistent_exhaust(arrays, diode=(exhaust == 'diode'))
            print(f'PASS: consistent {exhaust}, affine magnetic field and backflow')
        source = (root/'consistent_outflow/mode4_outflow/test.athinput').read_text()
        check_consistent_rejections(executable, root, source)
        print('PASS: consistent exhaust rejects unsupported modes/dimensions/flags')


if __name__ == "__main__":
    main()
