"""Numerical controls independent of the plotting code."""
import csv
from math import pi, sqrt

import numpy as np

from solver import decay, gauss, solve


def read(path):
    return np.genfromtxt(path, names=True, delimiter=',')


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def execution(reference, r, n, nodes):
    """Start from an empty trading history. Compare only at role 3's timestamps."""
    b = reference[reference['r'] == r]
    t = np.linspace(0, 1, n+1)**3
    y = solve(t, np.full(n, r), nodes=nodes)
    estimate = np.interp(b['t'], t, y)
    err = estimate[1:] / b['y'][1:] - 1
    return dict(r=r, n=n, abs_zero=abs(estimate[0] - b['y'][0]),
                max_rel=np.max(abs(err)), quarter_y=estimate[25], stop_y=y[-1],
                stop_rel=err[-1], first_cell_rel=y[1]/(b['y'][-1]*sqrt(t[1]))-1)


def direct_buy(t, x, r, A):
    """Original Eq. (16), s = v². Avoid as a root test in a flat book."""
    v, w = gauss(192)
    lag = t - v*v
    return r * np.sum(w*v/np.sqrt(pi*lag) * np.exp(-(x-A*v)**2/(4*lag)))


def decay_controls(r, A, times, y, nodes):
    probes = np.array([1.0001, 1.01, 1.5, 2, 4] + ([5, 10, 100] if r != 100 else []))
    z = np.interp(probes, times, y)
    fine = decay(probes, r, A, nodes*2)
    diff = np.max(abs(z-fine))/A
    residual = max(abs(direct_buy(t, x, r, A)-x) for t, x in zip(probes[2:], z[2:]))
    check(diff < 1e-7 and residual < 1e-7, f"Eq. (16) control failed at r={r}")
    return dict(r=r, max_normalized_quadrature_delta=diff,
                max_direct_residual_price=residual, initial_ratio=(1-z[0]/A)/.01,
                tail_ratio=z[-1]*sqrt(4*pi*100)/r if r != 100 else '')


def reversal_controls(r, A, times, y, previous):
    """Closure and cost over both legs. Integrate the exact buy analytically."""
    n = len(y)-1
    dt = np.diff(times)
    volume = r - r * dt.sum()
    cost = r * (2*A/3 - np.trapezoid(y, times))
    check(abs(volume) < 1e-10 and cost > 0 and y[-1] < 0 and np.all(np.diff(y) < 0),
          f"round trip failed at r={r}, n={n}")
    delay = np.interp(0, y[::-1], times[::-1]) - 1
    common = np.linspace(1.001, 2, 1000)
    z = np.interp(common, times, y/A)
    delta = '' if previous is None else np.max(abs(z-previous))
    row = dict(r=r, n=n, net_volume=volume, cost=cost, cost_over_Q_yT=cost/(r*A),
               delay_over_T=delay, end_over_yT=y[-1]/A, max_delta_from_1p001=delta)
    return row, z


def compare(out, run_id):
    """Compare saved values in paper units, including disputed points."""
    rows = []
    with open('reference/dynamics.csv') as f:
        for record in csv.DictReader(f):
            fig, curve = record['figure'], record['curve']
            t = float(record['t_over_T'])
            if fig == '7':
                data = read(out/'components.csv')
                values = data[curve]/data['mechanical'][data['t'] == 1][0]
                r = 1
            else:
                r = float(curve)
                kind = 'stop' if fig == '3' else 'reverse'
                data = read(out/f'{kind}_{curve}.csv')
                values = data['y_over_yT']
            computed = np.interp(t, data['t_over_T'], values)
            ref = float(record['pdf_approx'])
            rows.append(dict(panel=f'Fig. {fig} ' + ('inset' if t > 5 else 'main'),
                             curve=curve, r=r, t_over_T=t, unit='price / (A sqrt(DT))',
                             pdf_approx=ref, computed=computed, delta=computed-ref,
                             run_id=run_id))
    write_rows(out/'comparison.csv', rows)
    return {fig: max(abs(row['delta']) for row in rows if row['panel'] == fig)
            for fig in sorted({row['panel'] for row in rows})}


def direct_controls(n, A, times, y, stop, nodes):
    """Independent Eq. (9) march through t=1 at r=10, without a branch constraint."""
    u = np.linspace(0, 1, n+1)
    t = np.r_[u**2, 1+u[1:]**2]
    sell = solve(t, np.repeat([10., -10.], n), nodes=nodes)[n:]/A
    rest = solve(t, np.repeat([10., 0.], n), nodes=nodes)[n:]/A
    probes = [1.01, 1.1, 1.5, 2.]
    rows = []
    for z in probes:
        reverse_value = np.interp(z, times, y/A)
        stopped_value = np.interp(z, stop['t'], stop['y_over_yT'])
        rows.append(dict(n=n, r=10, t_over_T=z, stop=stopped_value,
                         stop_direct=np.interp(z, t[n:], rest), reversal=reverse_value,
                         reversal_direct=np.interp(z, t[n:], sell)))
    return rows
