"""Audit Fig. 4 by diffusing the Appendix C terminal book. No production solver imports."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from math import erfc
from pathlib import Path
import platform
import re
import shlex
import sys
import tempfile

import numpy as np
import pdfplumber

from check import amplitude, rule

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'reference'))
from read_book import points


RATES = (1, 10, 100)
QUOTE_PROBES = (1.25, 2., 3.8)
ORDERS = (96, 192)
CUTOFF = 14.
SOURCE = Path('runs/dynamics-001')
REPLICA = Path('runs/book-001')
ARTICLE = Path('materials/article.pdf')


def tail(x):
    z = np.asarray(x)
    complement = np.fromiter(map(erfc, .5*z.ravel()), float, count=z.size).reshape(z.shape)
    return np.exp(-z*z/4)/np.sqrt(np.pi) - .5*z*complement


def heat(t, x, A, nodes):
    """Eq. (7) for t>1, D=J=T=1. Diffuse signed density, split at the kink."""
    t, x = np.broadcast_arrays(t, x)
    width = 2*np.sqrt(t-1)[..., None]
    x = x[..., None]
    kink = np.clip((A-x)/width, -CUTOFF, CUTOFF)
    u, w = rule(nodes)
    left = -CUTOFF+(kink+CUTOFF)*u
    right = kink+(CUTOFF-kink)*u
    z_left, z_right = x+width*left, x+width*right
    c = tail(A)/A
    phi_left = (tail(z_left)-c*z_left)/(1+c)
    phi_right = tail(z_right)/c-z_right
    mass = ((kink+CUTOFF)*np.exp(-left*left)*phi_left
            + (CUTOFF-kink)*np.exp(-right*right)*phi_right)
    return (mass*w).sum(axis=-1)/np.sqrt(np.pi)


def bisect(balance, lo, hi):
    lo, hi = np.asarray(lo), np.asarray(hi)
    if np.any(balance(lo) < 0) or np.any(balance(hi) > 0):
        raise ArithmeticError('root bracket does not straddle the zero')
    for _ in range(46):
        mid = (lo+hi)/2
        positive = balance(mid) > 0
        lo = np.where(positive, mid, lo)
        hi = np.where(positive, hi, mid)
    return (lo+hi)/2


def mid_price(t, A, nodes):
    return bisect(lambda x: heat(t, x, A, nodes), np.zeros_like(t), np.full_like(t, A))


def volume(t, y, depth, side, A, nodes):
    u, w = rule(nodes//2)
    return -side*depth*np.dot(w, heat(t, y+side*depth*u, A, nodes))


def quote(t, y, q, side, A, nodes):
    depth = bisect(lambda d: q-volume(t, y, d, side, A, nodes), 0., A+2*np.sqrt(2*q))
    return y+side*depth


def pdf_curves(page, r, times):
    upper, lower = {100: (97.446, 172.996), 10: (172.996, 248.546), 1: (248.546, 324.146)}[r]
    values = {}
    for name, color in [('price', 'green'), ('bid', 'blue'), ('ask', 'red')]:
        x, y = points(page, (194.658, upper, 421.308, lower), color, (0, 4), (0, 1.2))
        values[name] = np.interp(times, x, y)
    return values


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def rows_to_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(page, tau):
    replica = read(REPLICA/'quotes.csv')
    dense, comparison, summary = [], [], []
    for r in RATES:
        low, high = ORDERS
        A = amplitude(r, high)
        twice = 1+2*(tau-1)
        figure = pdf_curves(page, r, tau)
        nominal = mid_price(tau, A, high)/A
        faster = mid_price(twice, A, high)/A
        # Invert the diffusion for each plotted green vertex sample, keeping the buy history fixed.
        observed_mid = A*figure['price']
        inferred_time = bisect(lambda t: heat(t, observed_mid, A, high),
                               1+.8*(tau-1), 1+3*(tau-1))
        factors = (inferred_time-1)/(tau-1)
        factor = float(np.median(factors))
        adjusted = mid_price(1+factor*(tau-1), A, high)/A
        fine_gap = max(np.max(abs(nominal-mid_price(tau, A, low)/A)),
                       np.max(abs(faster-mid_price(twice, A, low)/A)))
        archive = read(SOURCE/f'stop_{r}.csv')
        archive_probes = np.array([1.0001, 1.01, 1.5, 2., 4.])
        archived = np.interp(archive_probes, archive['t'], archive['y_over_yT'])
        archive_error = np.max(abs(archived-mid_price(archive_probes, A, high)/A))
        dense.extend(dict(r=r, t_over_T=t, pdf_price=pdf, nominal_price=y,
                          double_elapsed_price=y2, implied_elapsed_factor=k)
                     for t, pdf, y, y2, k in zip(tau, figure['price'], nominal, faster, factors))
        table = replica[replica['r'] == r]
        at = np.array(QUOTE_PROBES)
        pdf = pdf_curves(page, r, at)
        nominal_quotes, twice_quotes, fit_quotes = [], [], []
        quote_quadrature_gap = 0.
        for i, t in enumerate(at):
            record = dict(r=r, t_over_T=t)
            low_mid = mid_price(t, A, low)
            observed = A*pdf['price'][i]
            fit_time = bisect(lambda z: heat(z, observed, A, high), 1+.8*(t-1), 1+3*(t-1))
            record['mid_matched_elapsed_factor'] = (fit_time-1)/(t-1)
            for run, elapsed in [('nominal', t), ('double_elapsed', 1+2*(t-1)), ('mid_matched', fit_time)]:
                y = mid_price(elapsed, A, high)
                record[run+'_price'] = y/A
                for name, side in [('bid', -1), ('ask', 1)]:
                    # In these units Q=r. The threshold is a fraction of this volume.
                    result = quote(elapsed, y, .001*r, side, A, high)/A
                    record[f'{run}_{name}'] = result
            for name, side in [('bid', -1), ('ask', 1)]:
                record['pdf_'+name] = pdf[name][i]
                record['replica_'+name] = np.interp(t, table['t_over_T'], table[name+'_scaled'])
                low_quote = quote(t, low_mid, .001*r, side, A, low)/A
                quote_quadrature_gap = max(quote_quadrature_gap, abs(low_quote-record['nominal_'+name]))
                depth = side*(pdf[name][i]-pdf['price'][i])*A
                if depth <= 0:
                    raise ArithmeticError('inconsistent digitised quote order')
                record['pdf_implied_q_over_Q_'+name] = volume(fit_time, observed, depth, side, A, high)/r
                nominal_quotes.append(record['nominal_'+name]-pdf[name][i])
                twice_quotes.append(record['double_elapsed_'+name]-pdf[name][i])
                fit_quotes.append(record['mid_matched_'+name]-pdf[name][i])
            record['pdf_price'] = pdf['price'][i]
            comparison.append(record)
        quote_error = max(abs(row['nominal_'+name]-row['replica_'+name])
                          for row in comparison if row['r'] == r for name in ('bid', 'ask'))
        if max(fine_gap, quote_quadrature_gap, archive_error) > 1e-8 or quote_error > 1e-4:
            raise ArithmeticError(f'independent comparison failed for r={r}')
        summary.append(dict(r=r, green_samples=len(tau), median_elapsed_factor=factor,
                            min_elapsed_factor=float(np.min(factors)), max_elapsed_factor=float(np.max(factors)),
                            rms_price_nominal=rms(nominal-figure['price']),
                            rms_price_double_elapsed=rms(faster-figure['price']),
                            rms_price_median_elapsed=rms(adjusted-figure['price']),
                            rms_quotes_nominal=rms(np.array(nominal_quotes)),
                            rms_quotes_double_elapsed=rms(np.array(twice_quotes)),
                            rms_quotes_mid_matched=rms(np.array(fit_quotes)),
                            max_normalized_archive_delta=float(archive_error),
                            max_normalized_quote_delta=float(quote_error),
                            max_quadrature_price_delta=float(fine_gap),
                            max_quadrature_quote_delta=float(quote_quadrature_gap)))
    return dense, comparison, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', default='book-figure4-audit-001')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.id):
        parser.error('invalid run ID')
    dst = Path('runs')/args.id
    if dst.exists():
        parser.error(f'{dst} exists. Choose a fresh --id.')
    t = np.linspace(1.1, 3.9, 57)
    with pdfplumber.open(ARTICLE) as doc:
        dense, compare, summary = audit(doc.pages[8], t)
    paths = [ARTICLE, Path(__file__), Path('audit/check.py'), Path('audit/requirements.txt'),
             Path('reference/read_book.py'), Path('audit/plot_book_figure4.py'), Path('style.mplstyle'),
             SOURCE/'config.json', REPLICA/'config.json', REPLICA/'quotes.csv',
             *(SOURCE/f'stop_{r}.csv' for r in RATES)]
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        out = Path(tmp)/'audit'
        out.mkdir()
        rows_to_csv(out/'prices.csv', dense)
        rows_to_csv(out/'quote_checks.csv', compare)
        rows_to_csv(out/'metrics.csv', summary)
        (out/'config.json').write_text(json.dumps(dict(
            run_id=args.id, input=[SOURCE.name, REPLICA.name], r=RATES, units=dict(D=1, J=1, T=1),
            quote_probes=QUOTE_PROBES, q_over_Q=.001, pdf_page=9,
            first_t=float(t[0]), last_t=float(t[-1]), n=len(t), orders=ORDERS,
            gaussian_cutoff=CUTOFF), indent=2)+'\n')
        hashes = [f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}' for path in paths]
        (out/'log.txt').write_text('\n'.join([
            shlex.join(['python', *sys.argv]), datetime.now(timezone.utc).isoformat(),
            f'Python {platform.python_version()}, NumPy {np.__version__}, pdfplumber {pdfplumber.__version__}',
            f'Plot command: python audit/plot_book_figure4.py {dst}', *hashes])+'\n')
        out.rename(dst)
    print(dst)


if __name__ == '__main__':
    main()
