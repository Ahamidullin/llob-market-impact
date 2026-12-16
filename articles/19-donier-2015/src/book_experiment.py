"""Measure the 10% bid linearisation boundary at the end of a constant buy."""
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np

from book import BOOK_SOURCES, Book, cli, load_stop, similarity
from solver import gauss, root, tail
from validation import check, write_rows


def relative_error(q, bid_depth, slope):
    return sqrt(2*q/slope)/bid_depth(q)-1


def find_boundary(bounds, Q, target, bid_depth, slope):
    lo, hi = np.log(np.array(bounds)*Q)
    balance = lambda log_q: target-relative_error(np.exp(log_q), bid_depth, slope)
    if balance(lo) < 0 or balance(hi) > 0:
        raise ValueError(f'error threshold not bracketed by q/Q in {bounds}')
    return float(np.exp(root(balance, lo, hi))/Q)


def run(c, out):
    replication = Path('runs')/c['input']
    replica_config = replication/'config.json'
    replica_checks = replication/'checks.json'
    replica_quotes = replication/'quotes.csv'
    source = json.loads(replica_config.read_text())
    folder = Path('runs')/source['input']
    parent_config = folder/'config.json'
    parent = json.loads(parent_config.read_text())
    base_config = Path('runs')/parent['input']/'config.json'
    base = json.loads(base_config.read_text())
    D, J, Q = base['D'], base['J'], parent['fixed_Q']
    threshold = c['target_error']
    bounds = c['q_over_Q_range']
    reference_q = source['q_over_Q']
    phases = [*np.geomspace(*bounds, c['curve_points']), reference_q]
    inputs = [replica_config, replica_checks, replica_quotes, parent_config, base_config,
              Path('notes/book-experiment-plan.md'), Path('materials/article.pdf')]
    summary, curve = [], []
    baseline = None
    for r in c['rates']:
        path = folder/f'stop_{r}.csv'
        inputs.append(path)
        t, y, T = load_stop(path, r, J, Q, fixed_volume=True)
        mid = y[np.searchsorted(t, T)]
        A = mid/sqrt(D*T)
        const = tail(A)/A
        slope = (J/D)*(.5*erfc(A/2)+const)/(1+const)
        nominal = Book(T, t, y, T, r*J, D, J, source['time_nodes'])
        fine = Book(T, t, y, T, r*J, D, J, source['time_nodes'], bisect_panels=True)

        def depth(q):
            return mid-nominal.quote(mid, q, -1)[0]

        def refined_depth(q):
            return mid-fine.quote(mid, q, -1)[0]

        def ode_depth(q):
            # Independent integration in price of the decaying similarity solution.
            u, w = gauss(64)

            def balance(depth):
                phi = similarity(mid-depth*u, T, A, D, J)
                return q-depth*np.dot(w, phi)

            return root(balance, 0., sqrt(2*q/slope)+abs(mid))

        critical, refined, ode = (find_boundary(bounds, Q, threshold, f, slope)
                                  for f in (depth, refined_depth, ode_depth))
        baseline = critical if baseline is None else baseline
        robustness = max(abs(refined-critical), abs(ode-critical))/critical
        check(robustness < c['max_relative_check_delta'], f'boundary failed cross-check at r={r}')
        summary.append(dict(scenario=f'constant-buy-{r}', r=r, T=T, Q=Q, target_error=threshold,
                            q_critical_over_Q=critical, delta_vs_baseline=critical-baseline,
                            relative_delta_vs_baseline=critical/baseline-1,
                            refined_q_critical_over_Q=refined, ode_q_critical_over_Q=ode,
                            robustness=robustness, bid_slope=slope, q_reference_over_Q=reference_q,
                            relative_error_at_q_reference=relative_error(Q*reference_q, depth, slope),
                            run_id=c['run_id'],
                            trajectory_run=source['input'], trajectory_file=path.name))
        for q_fraction in sorted({*phases, critical}):
            dist = depth(q_fraction*Q)
            linear = sqrt(2*q_fraction*Q/slope)
            curve.append(dict(r=r, q_over_Q=q_fraction, bid_distance=dist,
                              linear_bid_distance=linear, relative_error=linear/dist-1))
    change = summary[1]['relative_delta_vs_baseline']
    margin = c['max_relative_check_delta']
    conclusion = 'supported' if change < -margin else 'opposite' if change > margin else 'inconclusive'
    write_rows(out/'experiment.csv', summary)
    write_rows(out/'error_curve.csv', curve)
    return dict(conclusion=conclusion, max_robustness=max(row['robustness'] for row in summary)), inputs


if __name__ == '__main__':
    cli(run, (*BOOK_SOURCES, 'src/book_experiment.py'))
