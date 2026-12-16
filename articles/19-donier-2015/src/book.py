"""Recover the latent book and effective quotes from archived constant buys."""
import argparse
import csv
import hashlib
import json
import platform
import re
import shlex
import sys
import tempfile
from datetime import datetime, timezone
from math import erf, erfc, pi, sqrt
from pathlib import Path

import numpy as np

from solver import gauss, root, tail
from validation import check, read, write_rows


RATES = (1, 10, 100)
SNAPSHOTS = (.01, .1, 1.)
REFERENCE = Path('reference/book.csv')


def load_stop(path, r, J, Q, *, fixed_volume=False):
    """Validate the role-4 contract and return t, y, T in the requested units."""
    data = read(path)
    t, y, rate, tau = (data[key] for key in ('t', 'y', 'm_next', 't_over_T'))
    n = np.searchsorted(tau, 1.)
    check(0 < n < len(t) and tau[n] == 1 and tau[-1] >= 4, f'{path}: missing buy or stop history')
    T = t[n]
    check(t[0] == y[0] == 0
          and np.all(np.diff(t) > 0) and np.isfinite(y).all()
          and np.all(rate[:n] == r*J) and np.all(rate[n:] == 0)
          and np.allclose(t/T, tau, rtol=1e-12, atol=1e-13)
          and np.allclose(y[:n+1], y[n]*np.sqrt(tau[:n+1]), rtol=1e-12, atol=1e-13),
          f'{path}: expected a constant buy followed by a stop at t/T=1')
    if fixed_volume:
        duration = Q / (r*J)
        physical_t, physical_y = data['t_fixed_Q'], data['y_fixed_Q']
        check(np.allclose(physical_t, tau*duration, rtol=1e-12, atol=1e-13)
              and np.allclose(physical_y, y*sqrt(duration/T), rtol=1e-12, atol=1e-13)
              and abs(np.dot(rate[:-1], np.diff(physical_t))-Q) <= 1e-12*Q,
              f'{path}: inconsistent fixed-volume conversion')
        return physical_t, physical_y, duration
    return t, y, T


class Book:
    """Eq. (8) at one timestamp. The archived outgoing rate stops at T."""

    def __init__(self, t, times, prices, T, m, D, J, nodes, *, bisect_panels=False):
        self.liquidity = J/D
        q, w = gauss(nodes)
        cutoff = np.arcsin(sqrt(min(1., T/t))) if t else 0.
        # s=t sin²θ removes the singular kernel and makes the buy history smooth.
        # Refine toward the upper endpoint for x close to the moving zero.
        edges = cutoff*np.r_[0., 1-2.**-np.arange(1, 21), 1.]
        if bisect_panels:
            edges = np.sort(np.r_[edges, (edges[:-1]+edges[1:])/2])
        widths = np.diff(edges)
        theta = (edges[:-1, None] + widths[:, None]*q).ravel()
        weights = (widths[:, None]*w).ravel()
        lag = sqrt(t)*np.cos(theta)
        source_times = sqrt(t)*np.sin(theta)
        self.past = np.interp(source_times, np.sqrt(times), prices) if t else np.array([])
        self.inverse_width = .5/(sqrt(D)*lag) if t else np.array([])
        self.weights = m*sqrt(t/(pi*D))*np.sin(theta)*weights if t else np.array([])
        self.mass_weights = self.weights*sqrt(pi*D)*lag if t else np.array([])

    def excess(self, x):
        z = (np.asarray(x)[..., None]-self.past)*self.inverse_width
        return np.sum(self.weights*np.exp(-z*z), axis=-1)

    def phi(self, x):
        return self.excess(x) - self.liquidity*x

    def mass(self, mid, depth, side):
        """Eq. (11) integrated over price analytically for each Gaussian."""
        x = mid + side*depth
        arg0 = (mid-self.past)*self.inverse_width
        arg1 = (x-self.past)*self.inverse_width
        erf0 = np.fromiter(map(erf, arg0), float, count=len(arg0))
        erf1 = np.fromiter(map(erf, arg1), float, count=len(arg1))
        return self.liquidity*depth*(depth/2 + side*mid) - np.dot(self.mass_weights, erf1-erf0)

    def quote(self, mid, q, side):
        depth = sqrt(2*q/self.liquidity) + abs(mid)
        while self.mass(mid, depth, side) < q:
            depth *= 2
        depth = root(lambda d: q-self.mass(mid, d, side), 0., depth)
        return mid + side*depth, abs(self.mass(mid, depth, side)-q)


def similarity(x, t, A, D, J):
    """Independent solution of the piecewise ODE (39), with F(A)=AJ/m."""
    scale = sqrt(D*t)
    z = x/scale
    h = np.fromiter(map(tail, z), float, count=len(z))
    c = tail(A)/A
    return scale*(J/D)*np.where(z <= A, (h-c*z)/(1+c), h/c-z)


def run(c, out):
    folder = Path('runs')/c['input']
    parent = json.loads((folder/'config.json').read_text())
    base = Path('runs')/parent['input']/'config.json'
    units = json.loads(base.read_text())
    D, J, Q = units['D'], units['J'], parent['fixed_Q']
    nodes = c['time_nodes']
    check(parent['run_id'] == folder.name and all(k > 0 for k in (D, J, Q)), 'invalid source config')
    q = c['q_over_Q']*Q
    check(q > 0 and nodes >= 2, 'expected a positive quote volume and at least two nodes')
    quote_rows, profile_rows = [], []
    diagnostic = dict(max_abs_phi_at_mid=0., max_relative_quote_mass_error=0.,
                      max_scaled_quote_quadrature_delta=0., max_abs_similarity_delta=0.,
                      max_abs_scaling_collapse_error=0., early_relaxation=[])
    inputs = [folder/'config.json', base, REFERENCE, Path('materials/article.pdf')]
    for r in RATES:
        path = folder/f'stop_{r}.csv'
        inputs.append(path)
        t, y, T = load_stop(path, r, J, Q, fixed_volume=True)
        peak = y[np.searchsorted(t, T)]
        before = np.flatnonzero(t <= T)
        after = np.flatnonzero((t >= T) & (t <= 4*T*(1+1e-12)))
        indices = np.unique(np.r_[before[np.rint((len(before)-1)*np.linspace(0, 1, 121)**2).astype(int)],
                                  after[np.linspace(0, len(after)-1, 151).astype(int)]])
        for i in indices:
            book = Book(t[i], t, y, T, r*J, D, J, nodes)
            bid, bid_error = book.quote(y[i], q, -1)
            ask, ask_error = book.quote(y[i], q, 1)
            diagnostic['max_abs_phi_at_mid'] = max(diagnostic['max_abs_phi_at_mid'], abs(book.phi(y[i])))
            diagnostic['max_relative_quote_mass_error'] = max(
                diagnostic['max_relative_quote_mass_error'], bid_error/q, ask_error/q)
            check(bid < y[i] < ask, f'quote ordering failed at r={r}, t={t[i]}')
            quote_rows.append(dict(r=r, t=t[i], t_over_T=t[i]/T, T=T, Q=Q, q=q,
                                   bid=bid, price=y[i], ask=ask, y_T=peak,
                                   bid_scaled=bid/peak, price_scaled=y[i]/peak, ask_scaled=ask/peak))
            if i in indices[::10] or t[i] == T:
                refined = Book(t[i], t, y, T, r*J, D, J, 2*nodes)
                delta = max(abs(refined.quote(y[i], q, -1)[0]-bid),
                            abs(refined.quote(y[i], q, 1)[0]-ask))/peak
                diagnostic['max_scaled_quote_quadrature_delta'] = max(
                    diagnostic['max_scaled_quote_quadrature_delta'], delta)
        if r == 100:
            continue
        t, y, T = load_stop(path, r, J, Q)
        A = y[np.searchsorted(t, T)]/sqrt(D*T)
        for lag in (.0001, .01):
            price = np.interp((1+lag)*T, t, y)
            diagnostic['early_relaxation'].append(dict(r=r, lag_over_T=lag,
                leading_coefficient=(1-price/(A*sqrt(D*T)))/sqrt(lag)))
        span = 4 if r == 1 else 6
        terminal = Book(T, t, y, T, r*J, D, J, nodes)
        for time in SNAPSHOTS:
            i = np.searchsorted(t, time-1e-14)
            check(np.isclose(t[i], time, rtol=0, atol=1e-13), f'missing snapshot {time}')
            x = np.unique(np.r_[np.linspace(-span, span, 1201), y[i]])
            book = Book(t[i], t, y, T, r*J, D, J, nodes)
            excess = book.excess(x)*D/J
            phi = excess-x
            ref = similarity(x, t[i], A, D, J)*D/J
            diagnostic['max_abs_similarity_delta'] = max(diagnostic['max_abs_similarity_delta'],
                                                        float(np.max(abs(phi-ref))))
            u = np.linspace(-5, 6, 301)
            scale = sqrt(D*t[i])
            end_scale = sqrt(D*T)
            collapse = np.max(abs(book.excess(u*scale)/scale-terminal.excess(u*end_scale)/end_scale))
            diagnostic['max_abs_scaling_collapse_error'] = max(
                diagnostic['max_abs_scaling_collapse_error'], float(collapse))
            profile_rows.extend(dict(r=r, t=t[i], x=xx, y=y[i], phi_D_over_J=pp,
                                     excess_D_over_J=ee, similarity_phi_D_over_J=rr)
                                for xx, pp, ee, rr in zip(x, phi, excess, ref))
    check(diagnostic['max_relative_quote_mass_error'] < 1e-7
          and diagnostic['max_abs_phi_at_mid'] < 1e-6
          and diagnostic['max_scaled_quote_quadrature_delta'] < 1e-6
          and diagnostic['max_abs_similarity_delta'] < 1e-6
          and diagnostic['max_abs_scaling_collapse_error'] < 1e-9, 'book checks failed')
    write_rows(out/'quotes.csv', quote_rows)
    write_rows(out/'profiles.csv', profile_rows)
    compare(out, c['run_id'])
    return diagnostic, inputs


def compare(out, run_id):
    quotes, profiles = read(out/'quotes.csv'), read(out/'profiles.csv')
    comparisons = []
    with REFERENCE.open() as f:
        for item in csv.DictReader(f):
            fig, r, x = int(item['figure']), int(item['r']), float(item['abscissa'])
            if fig == 4:
                rows = quotes[quotes['r'] == r]
                value = np.interp(x, rows['t_over_T'], rows[item['curve']+'_scaled'])
            else:
                rows = profiles[(profiles['r'] == r) & np.isclose(profiles['t'], float(item['curve']))]
                value = np.interp(x, rows['x'], rows['phi_D_over_J' if fig == 5 else 'excess_D_over_J'])
            comparisons.append(dict(item, computed=value, delta=value-float(item['pdf_approx']), run_id=run_id))
    write_rows(out/'comparison.csv', comparisons)


def execute(config, run_id, calculation, source_files):
    c = json.loads(config.read_text())
    c['run_id'] = run_id or c['run_id']
    check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', c['run_id']), 'invalid run ID')
    dst = Path('runs')/c['run_id']
    if dst.exists():
        raise FileExistsError(f'{dst} exists. Choose a fresh --id.')
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        out = Path(tmp)/'result'
        out.mkdir()
        diagnostic, inputs = calculation(c, out)
        (out/'config.json').write_text(json.dumps(c, indent=2)+'\n')
        (out/'checks.json').write_text(json.dumps(diagnostic, indent=2, allow_nan=False)+'\n')
        tracked = [config, Path('style.mplstyle'), *map(Path, source_files), *inputs]
        hashes = [f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}' for path in tracked]
        (out/'log.txt').write_text('\n'.join([
            shlex.join(['python', *sys.argv]), datetime.now(timezone.utc).isoformat(),
            f'Python {platform.python_version()}, NumPy {np.__version__}, {platform.machine()}',
            f'Input: {c["input"]}. Source archive, SHA-256 below.', *hashes,
            f'Plot command: python src/plot_book.py {dst}',
        ])+'\n')
        out.rename(dst)
    print(dst, json.dumps(diagnostic))


def cli(calculation, source_files):
    parser = argparse.ArgumentParser(description=sys.modules['__main__'].__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--id', help='fresh run ID')
    args = parser.parse_args()
    execute(args.config, args.id, calculation, source_files)


BOOK_SOURCES = ('src/book.py', 'src/solver.py', 'src/validation.py', 'src/plot_book.py')

if __name__ == '__main__':
    cli(run, (*BOOK_SOURCES, 'reference/read_book.py'))
