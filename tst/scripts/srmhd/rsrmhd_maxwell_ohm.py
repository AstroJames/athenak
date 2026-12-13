"""Forced-equilibrium diagnostic using a linear Maxwell--Ohm slow mode."""

import logging
import os

import numpy as np
import scripts.utils.athena as athena

logger = logging.getLogger('athena' + __name__[7:])

_DT = 1.0/128.0
_H_VALUES = (1.0, 10.0, 60.0)
_INTEGRATORS = ('imex3', 'imex2', 'imex3_ars443')


def run(**kwargs):
    logger.debug('Running test ' + __name__)
    for integrator in _INTEGRATORS:
        for h in _H_VALUES:
            basename = 'rsrmhd_maxwell_ohm_{}_h{}'.format(
                integrator, int(h))
            filename = 'build/src/' + basename + '-errs.dat'
            if os.path.exists(filename):
                os.remove(filename)
            athena.run('tests/rsrmhd_maxwell_ohm.athinput', [
                'job/basename=' + basename,
                'time/integrator=' + integrator,
                'mhd/resistivity=' + repr(_DT/h),
            ])
    # A moving three-dimensional mode tests the spatial/Ohm coupling that a
    # stationary one-dimensional eigenmode cannot cover. The reference is the
    # continuum Maxwell/Ohm matrix, independent of the IMEX implementation.
    for nx in (32, 64):
        athena.run('tests/rsrmhd_moving_oblique.athinput', [
            'job/basename=rsrmhd_moving_n'+str(nx),
            'mesh/nx1='+str(nx), 'mesh/nx2='+str(nx), 'mesh/nx3='+str(nx)])


def analyze():
    logger.debug('Analyzing test ' + __name__)
    passed = True
    electric_ratios = {}
    for integrator in _INTEGRATORS:
        electric_ratios[integrator] = {}
        for h in _H_VALUES:
            basename = 'rsrmhd_maxwell_ohm_{}_h{}'.format(
                integrator, int(h))
            row = np.loadtxt('build/src/' + basename + '-errs.dat')
            if row.shape != (18,) or not np.all(np.isfinite(row)):
                logger.warning('%s diagnostics are invalid: %s', basename, row)
                return False
            nx1, ncycle, time, eta, measured_h = row[:5]
            failures = row[17]
            if (nx1 != 64 or ncycle != 1 or abs(time - _DT) > 1.0e-14
                    or abs(eta - _DT/h) > 1.0e-16
                    or abs(measured_h - h) > 1.0e-12 or failures != 0):
                logger.warning('%s metadata are wrong: %s', basename, row)
                return False
            b_ratio, e_ratio = row[11:13]
            electric_ratios[integrator][h] = e_ratio
            if abs(b_ratio - 1.0) > 2.0e-4:
                logger.warning('%s magnetic amplitude misses the slow mode: %s',
                               basename, b_ratio)
                passed = False
            if max(row[14:17]) > 2.0e-8:
                logger.warning('%s fluid background is not linear/passive: %s',
                               basename, row[14:17])
                passed = False
            if integrator == 'imex3_ars443' and abs(e_ratio - 1.0) > 0.05:
                logger.warning('%s accepted E is off the Maxwell--Ohm slow mode: %s',
                               basename, e_ratio)
                passed = False

    logger.warning('Accepted electric-field ratios: %s', electric_ratios)
    return _analyze_moving() and passed


def _analyze_moving():
    passed = True
    moving_errors = []
    for nx in (32, 64):
        row = np.loadtxt('build/src/rsrmhd_moving_n%d-moving.dat' % nx)
        if row.shape != (18,) or not np.all(np.isfinite(row)):
            logger.warning('Invalid moving-mode diagnostics: %s', row)
            return False
        if row[0] != nx or abs(row[2]-0.25) > 1e-12 or row[16] != 0:
            return False
        eta, speed, mode = row[3:6]
        k = 2*np.pi*mode*np.sqrt(3)
        sigma = 1/np.sqrt(1-speed**2)/eta
        matrix = np.array([[0, -1j*k], [-1j*k+sigma*speed, -sigma]], complex)
        slow = max(np.linalg.eigvals(matrix), key=lambda s: s.real)
        if abs(complex(row[6], row[7])-slow) > 1e-9:
            return False
        if max(row[13:16]) > 1e-8 or row[8] <= 0:
            return False
        moving_errors.append(abs(row[8]-1))
        reference_rms = (abs(1j*slow/k-speed)*1e-6*np.cos(np.pi*mode/nx)
                         *np.exp(slow.real*row[2])*row[8]/np.sqrt(2))
        if abs(row[17]/reference_rms-1) > 0.02:
            logger.warning('Accepted moving-mode E misses Ohmic slow relation: %s', row)
            passed = False
    if moving_errors[1] > 0.02 or moving_errors[1] > moving_errors[0]/4:
        logger.warning('Moving-mode magnetic error does not converge: %s', moving_errors)
        passed = False

    return passed
