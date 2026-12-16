"""Conditioning and grid audit of the earliest Fig. 4 prices at m0/J=100."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from math import erf, erfc
from pathlib import Path
import platform
import re
import shlex
import sys
import tempfile

import numpy as np
import pdfplumber

from book_figure4 import ARTICLE, amplitude, bisect, heat, mid_price, rows_to_csv, tail
from book_figure4_quotes import CALIBRATION, POINTS_X, paths
from check import buy


RATE = 100
POINT = 1.01
ORDERS = (96, 192, 384)
GRID_AUDIT = Path('runs/book-figure4-quotes-001/metrics.csv')
PHASES = np.arange(16)/16
SPACINGS = (.25, .5, 1., 2.)
COURANT = (.025, .05, .125, .25, .49)
COMBINATION_ALPHA = .025
COMBINATION_PHASE = .5


def terminal_book(x, A):
    g = tail(x)
    c = tail(A)/A
    return np.where(x <= A, (g-c*x)/(1+c), g/c-x)


def gauss_cell_mass(grid, h, x, t):
    """Integrate the heat kernel over each cell without subtracting CDFs near one."""
    width = 2*np.sqrt(t-1)
    a, b = (grid-h/2-x)/width, (grid+h/2-x)/width

    def evaluate(function, values):
        return np.fromiter(map(function, values), float, count=len(values))

    return .5*np.where(a >= 0, evaluate(erfc, a)-evaluate(erfc, b),
                       np.where(b <= 0, evaluate(erfc, -b)-evaluate(erfc, -a),
                                evaluate(erf, b)-evaluate(erf, a)))


def cell_root(t, grid, h, initial, A):
    def balance(x):
        return np.dot(gauss_cell_mass(grid, h, x, t), initial)

    return bisect(balance, 0., A)


def euler_root(t, grid, h, initial, alpha):
    n = int(np.ceil((t-1)/(alpha*h*h)))
    ratio = (t-1)/(n*h*h)
    values = initial.copy()
    for _ in range(n):
        values[1:-1] = (1-2*ratio)*values[1:-1] + ratio*(values[:-2]+values[2:])
    i = np.flatnonzero(values <= 0)[0]
    return grid[i-1]+h*values[i-1]/(values[i-1]-values[i])


def pdf_pad(x, y, at, pad):
    top, bottom = CALIBRATION[RATE]
    dx, dy = 4*pad/POINTS_X, 1.2*pad/(bottom-top)
    mask = (x > at-dx) & (x < at+dx)
    values = np.r_[np.interp([at-dx, at+dx], x, y), y[mask]]
    return float(min(values)-dy), float(max(values)+dy)


def audit(page, h_scaled):
    x, y = paths(page, RATE)['mid']
    A = amplitude(RATE, 192)
    h = h_scaled*A
    t = 1+2*(POINT-1)
    exacts = np.array([mid_price(np.array([t]), A, n)[0] for n in ORDERS])/A
    exact = exacts[1]
    observed = np.interp(POINT, x, y)
    matched = bisect(lambda u: heat(u, A*observed, A, 192), 1.001, 1.3)
    stable_balance = float(heat(t, A*observed, A, 192))
    slope = float((heat(t, A*exact+1e-4, A, 192)-heat(t, A*exact-1e-4, A, 192))/2e-4)
    grid_rows, direct_rows = [], []
    for factor in SPACINGS:
        H = h*factor
        for phase in PHASES:
            grid = (np.arange(np.floor(-10/H), np.ceil((A+10)/H))+phase)*H
            signed = terminal_book(grid, A)
            stable_cell = cell_root(t, grid, H, signed, A)/A
            # Store a rounded unsigned perturbation, then subtract the stationary contribution.
            rounded = (grid+signed)-grid
            rounded_cell = cell_root(t, grid, H, rounded, A)/A
            grid_rows.extend(dict(method=name, step_multiple=factor, phase=phase, courant='', price=value)
                             for name, value in [('cell', stable_cell), ('rounded_cell', rounded_cell)])
            for name, book in [('explicit_euler', signed), ('rounded_euler', rounded)]:
                grid_rows.extend(dict(method=name, step_multiple=factor, phase=phase, courant=a,
                                      price=euler_root(t, grid, H, book, a)/A) for a in COURANT)
    resolution = float(np.spacing(A*observed))
    for order in (48, *ORDERS, 768):
        at = A*np.array([observed, exact, .85, .86, .87, .88, .89])
        integral = RATE*buy(np.full_like(at, t), at, A, order)[0]
        for p, residual in zip(at, integral-at):
            direct_rows.append(dict(order=order, price=p/A, direct_balance=residual,
                                    stable_balance=heat(t, p, A, 192), direct_over_ulp=residual/resolution))
    controls = np.array([1.001, 1.005, POINT, 1.015, 1.02, 1.03, 1.05, 1.08, 1.1])
    tau = np.unique(np.r_[controls, 1+np.linspace(.027, np.sqrt(.12), 120)**2])
    model = mid_price(1+2*(tau-1), A, 192)/A
    fine_h = h/4
    grid = (np.arange(np.floor(-10/fine_h), np.ceil((A+10)/fine_h))+.5)*fine_h
    initial = terminal_book(grid, A)
    euler_grid = (np.arange(np.floor(-10/h), np.ceil((A+10)/h))+COMBINATION_PHASE)*h
    euler_book = (euler_grid+terminal_book(euler_grid, A))-euler_grid
    combined = np.array([euler_root(1+2*(now-1), euler_grid, h, euler_book, COMBINATION_ALPHA)/A
                         for now in tau])
    curve_rows = []
    for i, now in enumerate(tau):
        effective = 1+2*(now-1)
        rounded = cell_root(effective, grid, fine_h, (grid+initial)-grid, A)/A
        curve_rows.append(dict(t_over_T=now, pdf=np.interp(now, x, y), stable=model[i],
                               rounded=rounded, rounded_euler=combined[i]))
    after_peak = (x > 1) & (x < 1.12)
    pdf_rows = [dict(t_over_T=u, price=v) for u, v in zip(x[after_peak], y[after_peak])]
    probes = dict(rate=RATE, at=POINT, effective=t, amplitude=A, pdf=float(observed), model=float(exact),
                  difference=float(exact-observed), vector_range=pdf_pad(x, y, POINT, .05),
                  visual_range=pdf_pad(x, y, POINT, .55), time_matching_pdf=float(matched),
                  book_balance_at_pdf=stable_balance, slope_at_model_zero=slope, floating_ulp=resolution,
                  grid_step_scaled=h_scaled, difference_grid_steps=float((exact-observed)/h_scaled),
                  stable_quadrature_span=float(np.ptp(exacts)))
    selected = np.searchsorted(tau, controls)
    observed_controls = np.interp(controls, x, y)
    probes['control_times'] = controls.tolist()
    probes['control_rms_stable'] = float(np.sqrt(np.mean((model[selected]-observed_controls)**2)))
    probes['control_rms_rounded_euler'] = float(np.sqrt(np.mean((combined[selected]-observed_controls)**2)))
    probes['rounded_euler_at_point'] = float(combined[np.searchsorted(tau, POINT)])
    for name in ('cell', 'rounded_cell', 'explicit_euler', 'rounded_euler'):
        values = [row['price'] for row in grid_rows if row['method'] == name]
        probes[name+'_range'] = [float(min(values)), float(max(values))]
    return curve_rows, pdf_rows, grid_rows, direct_rows, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', default='book-figure4-early-001')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.id):
        parser.error('invalid run ID')
    dst = Path('runs')/args.id
    if dst.exists():
        parser.error(f'{dst} exists. Choose a fresh --id.')
    source = np.genfromtxt(GRID_AUDIT, delimiter=',', names=True, dtype=None, encoding='utf-8')
    h_scaled = source['step_over_yT'][(source['r'] == RATE) & (source['side'] == 'bid')].item()
    with pdfplumber.open(ARTICLE) as doc:
        curve, pdf, grid, direct, summary = audit(doc.pages[8], h_scaled)
    inputs = [ARTICLE, GRID_AUDIT, Path(__file__), Path('audit/book_figure4.py'),
              Path('audit/book_figure4_quotes.py'), Path('audit/check.py'), Path('audit/requirements.txt'),
              Path('audit/plot_book_figure4_early.py'), Path('reference/read_book.py'), Path('style.mplstyle')]
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        out = Path(tmp)/'early'
        out.mkdir()
        rows_to_csv(out/'early_prices.csv', curve)
        rows_to_csv(out/'pdf_vertices.csv', pdf)
        rows_to_csv(out/'grid_checks.csv', grid)
        rows_to_csv(out/'direct_balance.csv', direct)
        (out/'checks.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
        (out/'config.json').write_text(json.dumps(dict(run_id=args.id, pdf_page=9, at=POINT,
            input=[str(ARTICLE), str(GRID_AUDIT)], post_stop_factor=2, orders=ORDERS,
            spacings=SPACINGS, courant=COURANT, phases=PHASES.tolist(),
            combined_courant=COMBINATION_ALPHA, combined_phase=COMBINATION_PHASE), indent=2)+'\n')
        hashes = [f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}' for path in inputs]
        (out/'log.txt').write_text('\n'.join([
            shlex.join(['python', *sys.argv]), datetime.now(timezone.utc).isoformat(),
            f'Python {platform.python_version()}, NumPy {np.__version__}, pdfplumber {pdfplumber.__version__}',
            f'Plot command: python audit/plot_book_figure4_early.py {dst}', *hashes])+'\n')
        out.rename(dst)
    print(dst, json.dumps(summary))


if __name__ == '__main__':
    main()
