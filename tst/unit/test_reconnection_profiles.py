"""Analytic checks of profile interpolation and physical derived quantities."""
from pathlib import Path
import sys
import unittest
from unittest import mock
import tempfile
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'vis/python'))
import reconnection_profiles as rp


class Profiles(unittest.TestCase):
    def setUp(self):
        self.x = (np.arange(32)+.5)/16-1
        self.y = (np.arange(24)+.5)/12-1
        x, y = np.meshgrid(self.x, self.y)
        self.x0, self.y0 = .137, -.073
        self.fields = dict(dens=x*0+2, eint=x*0+3, velx=2*x, vely=-y,
                           velz=.5*x+.7*y, bcc1=y-self.y0, bcc2=3*(x-self.x0),
                           bcc3=.3*(x-self.x0)+.4*(y-self.y0))

    def extract(self, points):
        return rp.extract(self.x, self.y, self.fields, np.asarray(points).reshape(-1, 2),
                          5/3, .2, .1, np.sqrt(2), 1)

    def test_off_grid_cut_and_curl(self):
        names, cut, at, extrap = self.extract([[self.x0, self.y0]])
        q = dict(zip(names, at[0]))
        for key, expected in [('J_x', .4), ('J_y', -.3), ('J_z', 2),
                              ('pgas', 2), ('div_v', 1), ('vort_z', 0),
                              ('Q_ohmic', .85), ('E_z', .4), ('E_z_norm', .2)]:
            self.assertAlmostEqual(q[key], expected, places=12)
        np.testing.assert_allclose(cut[0, names.index('B_y')], 3*(self.x-self.x0))
        np.testing.assert_allclose(cut[0, names.index('B_x')], 0, atol=1e-14)
        strain = (2-1/3)**2+(-1-1/3)**2+(-1/3)**2+2*(.25**2+.35**2)
        self.assertAlmostEqual(q['Q_viscous'], 2*2*.1*strain, places=12)
        self.assertFalse(extrap.any())

    def test_edge_extrapolation_is_flagged_and_linear_exact(self):
        names, cut, at, extrap = self.extract([[.1, .99]])
        self.assertTrue(extrap.all())
        np.testing.assert_allclose(cut[0, names.index('B_x')], .99-self.y0)
        self.assertAlmostEqual(at[0, names.index('J_z')], 2, places=12)
        with self.assertRaises(ValueError):
            self.extract([[.1, 1.1]])

    def test_no_nulls_and_zero_field_ratios(self):
        names, cut, at, extrap = self.extract([])
        self.assertEqual(cut.shape, (0, len(names), len(self.x)))
        a = rp.safe_ratio(np.array([2., 0.]), np.array([0., 1.]))
        self.assertTrue(np.isnan(a[0]))
        self.assertEqual(a[1], 0)

    def test_mhd_energy_identity(self):
        names, cut, _, _ = self.extract([[self.x0, self.y0]])
        q = dict(zip(names, cut[0]))
        work = sum(q['v_'+a]*q['Lorentz_'+a] for a in 'xyz')
        np.testing.assert_allclose(q['JdotE'], work+q['Q_ohmic'], atol=1e-13)
        np.testing.assert_allclose(q['E_z'], q['E_ideal_z']+q['E_ohmic_z'])

    def test_exact_cycle_join_with_rounded_binary_time(self):
        header = ['<mhd>', 'gamma=1.6666666666666667', 'ohmic_resistivity=.2',
                  'viscosity=.1', '<problem>', 'b0=1.41421356', 'p0=1']
        data = dict(Nx1=len(self.x), Nx2=len(self.y), Nx3=1,
                    x1min=-1, x1max=1, x2min=-1, x2max=1,
                    mb_geometry=[[-1, 1, -1, 1, -.5, .5]],
                    mb_data={k: [a[None, :, :]] for k, a in self.fields.items()},
                    header=header, cycle=7, time=10.1235)
        rows = [dict(cycle='7', time='10.123456', n_X='1', x_X=str(self.x0),
                     y_X=str(self.y0), rate_signed='.2')]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'test.state.00001.bin'
            source.write_bytes(b'fixture')
            with mock.patch.object(rp.bin_convert, 'read_binary', return_value=data):
                result = rp.process(source, {7: rows}, Path(tmp))
                with np.load(Path(tmp)/result['file']) as output:
                    self.assertEqual(json.loads(str(output['metadata']))['time'], 10.123456)
                    self.assertEqual(output['fields'].shape, (1, 51, len(self.x)))
                with self.assertRaises(ValueError):
                    rp.process(source, {8: rows}, Path(tmp))


if __name__ == '__main__':
    unittest.main()
