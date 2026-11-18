#!/usr/bin/env python3
"""Plot an across-sheet X-point profile NPZ with Matplotlib's configured style."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--index', type=int, default=0, help='X-point index in this snapshot')
    parser.add_argument('--half-width', type=float, default=.25)
    parser.add_argument('--rc', type=Path, help='Explicit matplotlibrc path')
    args = parser.parse_args()
    if args.rc:
        matplotlib.rc_file(args.rc)
    with np.load(args.profile, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
        if not 0 <= args.index < meta['n_X']:
            raise ValueError('Requested X-point index not present')
        x0, y0 = data['x_X'][args.index], data['y_X'][args.index]
        x = data['x']-x0
        q = dict(zip(data['names'], data['fields'][args.index]))
    panels = [
        ('Thermodynamics', [('rho', r'$\rho$'), ('pgas', r'$p$'),
                            ('p_over_rho', r'$p/\rho$')]),
        ('Magnetic field', [('B_x', r'$B_x$'), ('B_y', r'$B_y$'), ('B_z', r'$B_z$')]),
        ('Velocity', [('v_x', r'$v_x$'), ('v_y', r'$v_y$'), ('v_z', r'$v_z$')]),
        ('Pressure balance', [('pgas', r'$p$'), ('pmag', r'$B^2/2$'),
                              ('ptotal', r'$p+B^2/2$')]),
        ('Current', [('J_z', r'$J_z$')]),
        ('Electric field', [('E_z', r'$E_z$'), ('E_ideal_z', r'$-(\mathbf{v}\times\mathbf{B})_z$'),
                            ('E_ohmic_z', r'$\eta J_z$')]),
        ('Heating', [('Q_ohmic', r'$\eta J^2$'), ('Q_viscous', r'$Q_\nu$')]),
        ('Energy transfer', [('JdotE', r'$\mathbf{J}\cdot\mathbf{E}$'),
                             ('pressure_work', r'$-p\nabla\cdot\mathbf{v}$')]),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(12, 14), sharex=True)
    for ax, (title, curves) in zip(axes.flat, panels):
        selected = np.abs(x) <= args.half_width
        for key, label in curves:
            ax.plot(x[selected], q[key][selected], label=label)
        ax.axvline(0, color='0.5', linestyle=':', linewidth=1)
        ax.set_xlim(-args.half_width, args.half_width)
        ax.margins(y=.4)
        ax.text(.03, .95, title, transform=ax.transAxes, va='top')
        ax.legend(loc='upper right')
        ax.grid(False, which='both')
    axes[-1, 0].set_xlabel(r'$x-x_X$')
    axes[-1, 1].set_xlabel(r'$x-x_X$')
    axes[-1, 1].text(.03, .05,
                     rf'$t/t_A={meta["time"]/meta["t_A"]:.2f}$'+'\n'+
                     rf'$(x_X,y_X)=({x0:.3f},{y0:.3f})$',
                     transform=axes[-1, 1].transAxes, va='bottom')
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == '__main__':
    main()
