"""Check reservoir ghosts and independent native exhaust BCs in an Athena run.

Usage: python test_reconnection_boundaries.py /path/to/current_sheet_2zone/athena
The pressure depression drives inward flow at both short-box exhausts, so the
diode checks exercise clipping rather than an already outward-only state.
"""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def run(executable, root, exhaust, mode=4):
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
    (directory / "test.athinput").write_text(source)
    with (directory / "run.log").open("w") as log:
        subprocess.run([str(executable), "-i", "test.athinput"], cwd=directory,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    arrays = [np.loadtxt(directory / f"tab/boundary.q{n}.00001.tab")
              for n in range(1, 5)]
    for data in arrays:
        assert np.isfinite(data).all()
    return arrays


def check_upstream(arrays):
    u, _, b, _ = arrays
    ghosts = np.abs(u[:, 2]) > 0.5
    x = u[ghosts, 2]
    pressure = 1 + 0.5 * 1.41421356**2 / np.cosh(x / 0.125)**2
    by = 1.41421356 * np.tanh(x / 0.125)
    np.testing.assert_allclose(u[ghosts, 3], pressure**(3/5), rtol=2e-14)
    np.testing.assert_array_equal(u[ghosts, 4:7], 0)
    np.testing.assert_allclose(u[ghosts, 7],
                               pressure / (2/3) + by**2/2 + 0.2**2/2, rtol=2e-14)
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


if __name__ == "__main__":
    main()
