"""Fixed-size bid probe across execution rates, in units Q = D = J = 1."""
import csv
from functools import lru_cache
from math import erfc, exp, pi, sqrt
from pathlib import Path

import numpy as np

from base import amplitudes
from book import similarity
from solver import gauss, root, tail

Q_PROBE = 0.001


@lru_cache(None)
def nodes(n):
    return gauss(n)


def distances(r, n=64, q=Q_PROBE):
    """Full, linear and quadratic-profile bid distances at T (Appendix C)."""
    T = 1 / r
    A = float(amplitudes(np.array([float(r)]), n)[0][0])
    mid = A * sqrt(T)
    c = tail(A) / A
    slope = (0.5 * erfc(A / 2) + c) / (1 + c)
    linear = sqrt(2 * q / slope)
    u, w = nodes(n)

    def remaining(d):
        return q - d * (w @ similarity(mid - d * u, T, A, 1, 1))

    full = root(remaining, 0, linear + mid)
    # Second derivative on the bid side only. Integrate the Taylor polynomial
    # from zero to d, then invert its volume without using the full distance.
    curvature = exp(-A*A/4) / (2 * sqrt(pi*T) * (1+c))
    corrected = root(lambda d: q - slope*d*d/2 - curvature*d**3/6, 0, 2*linear)
    return full, linear, corrected


def error(r, n=64):
    full, linear, _ = distances(r, n)
    return linear / full - 1


def crossing(n=64, *, corrected=False):
    def balance(r):
        full, linear, quadratic = distances(r, n)
        estimate = quadratic if corrected else linear
        return 0.10 - (estimate / full - 1)

    return root(balance, 1., 10., tol=1e-9)


if __name__ == '__main__':
    out = Path(__file__).resolve().parents[1] / 'report' / 'rate_sweep.csv'
    with out.open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['r', 'T', 'q_over_Q', 'relative_error', 'relative_error_128_nodes'])
        for r in sorted([*range(1, 11), crossing()]):
            writer.writerow([r, 1/r, Q_PROBE, error(r), error(r, 128)])

    with out.with_name('curvature.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['r', 'q_over_Q', 'full', 'linear', 'quadratic',
                         'linear_error_pct', 'quadratic_error_pct'])
        for q in (0.0001, Q_PROBE, 0.01):
            for r in range(1, 11):
                full, linear, quadratic = distances(r, q=q)
                writer.writerow([r, q, full, linear, quadratic,
                                 100*(linear/full-1), 100*(quadratic/full-1)])
    print('10% crossings at q/Q = 0.001:', crossing(), crossing(corrected=True))
