"""Run from the article directory. The supplied paper configuration uses unit D,J,T."""
import argparse
import hashlib
import json
import platform
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from base import amplitudes, save
from solver import decay, information, solve
from validation import (check, compare, decay_controls, direct_controls, execution, read,
                        reversal_controls, write_rows)


def trajectory(out, kind, r, t, y, A, Q):
    """Store each node with its outgoing rate, plus fixed-volume coordinates."""
    m = np.where(t < 1, r, -r if kind == 'reverse' else 0.)
    m[-1] = 0.
    columns = 't_over_T,t,y,y_over_yT,m_next'
    values = [t, t, y, y/A, m]
    if kind == 'stop' and r in (1, 10, 100):
        duration = Q/r
        columns += ',t_fixed_Q,y_fixed_Q'
        values.extend([t*duration, y*np.sqrt(duration)])
    np.savetxt(out/f'{kind}_{r:g}.csv', np.column_stack(values), delimiter=',',
               header=columns, comments='', fmt='%.17g')


def baseline(folder):
    config = json.loads((folder/'config.json').read_text())
    rates = [10, .1, 1, 100, 1000]
    b = read(folder/'execution.csv')
    check(config['run_id'] == folder.name and all(config[k] == 1 for k in ('D','J','T'))
          and config['trajectory_intervals'] == 100
          and sorted(config['trajectory_rates']) == sorted(rates) and len(b) == 505,
          "expected the reviewed base-001 conventions")
    amps, _ = amplitudes(np.array(rates, float), config['quadrature_nodes'])
    for r, A in zip(rates, amps):
        rows = b[b['r'] == r]
        tau = np.linspace(0, 1, 101)
        for key, expected in [('t', tau), ('t_over_T', tau), ('y', A*np.sqrt(tau)),
                              ('y_over_yT', np.sqrt(tau))]:
            check(np.allclose(rows[key], expected, atol=1e-12, rtol=1e-12),
                  f"unexpected base trajectory at r={r}, column {key}")
    return b, dict(zip(rates, amps))


def paper(c, out):
    b, amps = baseline(Path('runs')/c['input'])
    grids = c['grids']
    nodes = c['history_nodes']
    n = grids[-1]
    check(len(grids) >= 2 and grids == sorted(set(grids)) and n >= 100
          and n % 100 == 0 and c['fixed_Q'] > 0, "invalid resolution or volume")
    checks = [execution(b, r, k, nodes) for r in amps for k in grids]
    write_rows(out/'execution_checks.csv', checks)
    worst = max(row['max_rel'] for row in checks if row['n'] == n)
    check(worst < .02 and all(row['abs_zero'] == 0 for row in checks),
          "general execution check failed")
    # Include the 101 reference times and the snapshots on sheets 10 and 17.
    buy = np.arange(n+1)/n
    stops, trips, direct = [], [], []
    for r, A in amps.items():
        first = A*np.sqrt(buy)
        if r != 1000:
            end = 4 if r == 100 else 5
            dense = 1 + (end-1)*np.linspace(0, 1, n+1)[1:]**2
            extra = [] if r == 100 else np.geomspace(5, 100, 161)
            after = np.unique(np.round(np.r_[dense, extra, 1.0001, 1.01, 1.5, 2, 4], 13))
            if r != 100:
                after = np.union1d(after, [10., 100.])
            y = decay(after, r, A, c['decay_nodes'])
            check(y[-1] > 0 and np.all(np.diff(np.r_[A, y]) < 0), "invalid decay")
            stops.append(decay_controls(r, A, after, y, c['decay_nodes']))
            trajectory(out, 'stop', r, np.r_[buy, after], np.r_[first, y], A, c['fixed_Q'])
        if r in (1, 10, 1000):
            previous = None
            for k in grids:
                t = 1 + np.linspace(0, 1, k+1)**4
                y = solve(t, np.full(k, -r), nodes=nodes, stopped=(r, A),
                          decay_nodes=c['decay_nodes'])
                row, previous = reversal_controls(r, A, t, y, previous)
                trips.append(row)
                if r == 10:
                    direct.extend(direct_controls(k, A, t, y, read(out/'stop_10.csv'), nodes))
            trajectory(out, 'reverse', r, np.r_[buy, t[1:]], np.r_[first, y[1:]], A, c['fixed_Q'])
    write_rows(out/'direct_checks.csv', direct)
    write_rows(out/'decay_checks.csv', stops)
    write_rows(out/'roundtrip.csv', trips)
    mechanical = read(out/'stop_1.csv')
    p = c['figure7']
    check(p['m'] == p['T'] == 1 and p['zeta'] > 0, "Fig. 7 needs stop_1")
    info = information(mechanical['t'], **p)
    save(out/'components.csv', 't_over_T,t,mechanical,information,total',
         mechanical['t_over_T'], mechanical['t'], mechanical['y'], info, info+mechanical['y'])
    gap = max(abs(row[key]-row[key+'_direct']) for row in direct if row['n'] == n
              for key in ('stop', 'reversal'))
    check(gap < .02, "unrestricted cross-check failed")
    return dict(max_execution_relative=worst, max_direct_gap_r10=gap,
                max_abs_pdf_delta=compare(out, c['run_id']),
                permanent_price=p['gamma']*p['m']*p['T'])


def custom(c, out):
    edges = [0., *c['ends']]
    check(len(edges) == len(c['rates'])+1 and len(edges) > 1, "one rate per phase")
    n = c['steps_per_phase']
    t = np.r_[0., np.concatenate([a + (b-a)*np.linspace(0, 1, n+1)[1:]**2
                                  for a, b in zip(edges, edges[1:])])]
    m = np.repeat(c['rates'], n)
    y = solve(t, m, D=c['D'], J=c['J'])
    save(out/'trajectory.csv', 't,y,m_next', t, y, np.r_[m, 0.])
    return dict(signed_volume=np.sum(m*np.diff(t)), steps=len(m))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--id', help='new run ID for a repeat')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    c = json.loads(args.config.read_text())
    if args.quick:
        if 'input' not in c:
            parser.error('--quick is for the paper config')
        c['grids'] = [100, 200]
        c['run_id'] += '-quick'
    run = c['run_id'] = args.id or c['run_id']
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run):
        parser.error('invalid run ID')
    dst = Path('runs')/run
    if dst.exists():
        parser.error(f'{dst} exists. Choose a fresh --id')
    files = [Path('src')/f'{name}.py' for name in ('solver','dynamics','validation','base')]
    inputs = [Path('requirements.txt')]
    if 'input' in c:
        inputs += [Path('runs')/c['input']/name for name in ('config.json','execution.csv')]
        inputs += [Path('reference/dynamics.csv'), Path('materials/article.pdf'),
                   Path('src/plot_dynamics.py'), Path('style.mplstyle')]
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files+inputs}
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        out = Path(tmp)/'result'
        out.mkdir()
        (out/'config.json').write_text(json.dumps(c, indent=2)+'\n')
        results = paper(c, out) if 'input' in c else custom(c, out)
        (out/'checks.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
        log = ['python '+' '.join(sys.argv), datetime.now(timezone.utc).isoformat(),
               f'Python {platform.python_version()}, NumPy {np.__version__}, {platform.machine()}',
               f"Input: {c.get('input', 'custom schedule')}. Source archive, SHA-256 below.",
               'Numerical checks only. PDF readings approximate. Independent review pending.',
               *[f'{value}  {key}' for key, value in hashes.items()]]
        if 'input' in c:
            log.append(f'Plot command: python src/plot_dynamics.py {dst}')
        (out/'log.txt').write_text('\n'.join(log)+'\n')
        out.rename(dst)
    print(dst, json.dumps(results))


if __name__ == '__main__':
    main()
