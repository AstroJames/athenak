"""Check the opt-in common flux with production dx and upstream/diffusion.

Usage: python test_reconnection_common_flux.py ATHENA --results DIRECTORY
Optional --reference ATHENA compares against a frozen, previously tested build.
The short reduced-domain runs check implementation, not long-time absorption.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def payload(path):
    raw = path.read_bytes()
    return raw[raw.index(b'<par_end>\n') + len(b'<par_end>\n'):]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(executable, root, name, enabled=False, audit=False, steps=64, restart=None):
    directory = root / name
    directory.mkdir()
    source = Path(__file__).resolve().parents[2] / 'inputs/reconnection/harris_beta1_upstream.athinput'
    text = source.read_text()
    # The baseline omits both options, which also tests their default-off path.
    if enabled or audit:
        text = text.replace('<problem>', '<problem>\n'
                            f'characteristic_flux_exhaust={str(enabled).lower()}\n'
                            f'characteristic_flux_audit={str(audit).lower()}\n'
                            'characteristic_flux_report_interval=8')
    text += '\n<output5>\nfile_type=log\ndcycle=8\n'
    (directory / 'input.athinput').write_text(text)
    args = [str(executable)]
    if restart:
        args += ['-r', str(restart)]
    else:
        args += ['-i', 'input.athinput']
    args += ['mesh/nx1=256', 'mesh/nx2=256',
             'mesh/x1min=-0.5', 'mesh/x1max=0.5',
             'mesh/x2min=-0.5', 'mesh/x2max=0.5',
             f'time/nlim={steps}', 'time/tlim=1', 'time/ndiag=64',
             'output1/dt=1', 'output2/dt=1', 'output3/dt=1', 'output4/dt=1']
    (directory / 'command.json').write_text(json.dumps(args, indent=2) + '\n')
    with (directory / 'run.log').open('w') as log:
        result = subprocess.run(args, cwd=directory, stdout=log,
                                stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, directory / 'run.log'
    events = directory / 'harris_beta1_upstream.log'
    assert events.exists()
    assert not [line for line in events.read_text().splitlines()
                if line.strip() and not line.startswith('#')], events
    history = np.loadtxt(directory / 'harris_beta1_upstream.mhd.hst')
    assert np.isfinite(history).all()
    restarts = sorted((directory / 'rst').glob('*.rst'))
    assert restarts
    report = directory / 'cbc_flux.rank000000.txt'
    if enabled or audit:
        flux = np.atleast_2d(np.loadtxt(report))
        assert flux.shape[1] == 25 and np.isfinite(flux).all()
        assert flux[-1, 0] == steps
        assert np.all(np.diff(flux[:, 3:], axis=0) >= 0)
        assert np.all(flux[:, [21, 24]] == 0), 'Invalid characteristic projections'
        if enabled:
            assert np.all(flux[-1, [19, 22]] > 0), 'Correction never exercised'
            start_cycle = 32 if restart else 0
            for offset in (19, 22):
                assert flux[-1, offset:offset+3].sum() == 3*256*(steps-start_cycle)
    else:
        assert not report.exists(), 'Default-off path created CBC diagnostics'
    print(f'PASS: {name}', flush=True)
    return restarts[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    exe = args.executable.resolve()
    root = args.results.resolve()
    root.mkdir()
    off = run(exe, root, 'default_off')
    audit = run(exe, root, 'audit_only', audit=True)
    on = run(exe, root, 'enabled', enabled=True, audit=True)
    assert payload(off) == payload(audit), 'Diagnostic changed native evolution'
    assert payload(on) != payload(off), 'Enabled method did not change evolution'
    prefix = run(exe, root, 'prefix', enabled=True, audit=True, steps=32)
    resumed = run(exe, root, 'resumed', enabled=True, audit=True, restart=prefix)
    assert payload(on) == payload(resumed), 'Restart changed clocks/field payload'
    totals = lambda name: np.atleast_2d(np.loadtxt(root / name / 'cbc_flux.rank000000.txt'))[-1, 3:]
    np.testing.assert_allclose(totals('prefix') + totals('resumed'), totals('enabled'),
                               rtol=2e-12, atol=2e-14)
    results = {'status': 'PASS', 'executable_sha256': digest(exe),
               'audit_only_native_payload': 'BITWISE',
               'enabled_restart_payload': 'BITWISE',
               'segment_transport_additivity': 'PASS',
               'events': 0, 'invalid_projections': 0,
               'scope': '256^2, sixteen blocks, production dx, 64 RK3 steps, '
                        'validated upstream and original finite eta=nu; not an absorption test.'}
    if args.reference:
        ref = args.reference.resolve()
        for name, enabled in [('reference_off', False), ('reference_on', True)]:
            final = run(ref, root, name, enabled=enabled, audit=enabled)
            assert payload(final) == payload(on if enabled else off), name
            if enabled:
                np.testing.assert_array_equal(totals(name), totals('enabled'))
        results['reference_sha256'] = digest(ref)
        results['reference_enabled_and_default_off_payloads'] = 'BITWISE'
        results['reference_accepted_transport_and_counts'] = 'BITWISE'
    (root / 'assessment.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
