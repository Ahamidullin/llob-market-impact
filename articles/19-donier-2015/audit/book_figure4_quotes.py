"""Compare quote volume and price-grid conventions at the Figure 4 PDF vertices."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import re
import shlex
import sys
import tempfile

import numpy as np
import pdfplumber

from book_figure4 import ARTICLE, RATES, amplitude, bisect, heat, points, rows_to_csv, rule


NODES = 96
FRACTION = .001
WINDOW = (1.1, 3.96)
PROBES = np.array([1.25, 2., 3.8])
POINTS_X = 421.308-194.658
CALIBRATION = {100: (97.446, 172.996), 10: (172.996, 248.546), 1: (248.546, 324.146)}
PADS = {'vector': .05, 'visual': .55}  # PDF points, including half the stroke for visual reading
SIDES = (('bid', -1), ('ask', 1))


def paths(page, r):
    top, bottom = CALIBRATION[r]
    return {key: points(page, (194.658, top, 421.308, bottom), color, (0, 4), (0, 1.2))
            for key, color in [('mid', 'green'), ('bid', 'blue'), ('ask', 'red')]}


def matched_time(t, y, A):
    return bisect(lambda u: heat(u, y, A, NODES), 1+.8*(t-1), 1+3*(t-1))


def continuous_fraction(t, y, quote, side, A, r):
    depth = side*(quote-y)
    u, w = rule(NODES//2)
    density = heat(t[..., None], y[..., None]+side*depth[..., None]*u, A, NODES)
    return -side*depth*np.sum(w*density, axis=-1)/r


def pdf_uncertainty(t, observed, curve, green, side, A, r, pad):
    """Perturb both coordinates conservatively, then realign the middle price."""
    top, bottom = CALIBRATION[r]
    dx, dy = 4*pad/POINTS_X, 1.2*pad/(bottom-top)
    low_mid = A*(np.interp(t+dx, *green)-dy)
    high_mid = A*(np.interp(t-dx, *green)+dy)
    y = low_mid[:, None] + (high_mid-low_mid)[:, None]*np.linspace(0, 1, 5)
    quote = A*np.column_stack((np.interp(t+dx, *curve), np.interp(t-dx, *curve)))
    low_quote = np.minimum(quote.min(axis=1), observed)-A*dy
    high_quote = np.maximum(quote.max(axis=1), observed)+A*dy
    span = np.column_stack((low_quote, high_quote))
    fitted = matched_time(t[:, None], y, A)
    q = continuous_fraction(fitted[..., None], y[..., None], span[:, None, :], side, A, r)
    return q.min(axis=(1, 2)), q.max(axis=(1, 2))


def levels(t, y, pdf, h, side, A, r):
    """Sum densities on observed half-step lattice and invert for a fixed q."""
    on_grid = np.rint(pdf/h-.5).astype(int)
    lookup = np.floor if side == -1 else np.ceil
    first = lookup(y/h-.5).astype(int)
    offset = side*(on_grid-first)
    j = np.arange(offset.max()+12)
    prices = (first[:, None]+side*j+.5)*h
    depth = side*(prices-y[:, None])
    density = -side*heat(t[:, None], prices, A, NODES)
    cum = h*np.cumsum(density, axis=1)/r
    at_vertex, predicted = [], []
    for omit in range(3):
        volumes = np.pad(cum, ((0, 0), (omit, 0)))[:, :len(j)]
        if np.any(volumes[:, -1] < FRACTION):
            raise ArithmeticError('q outside quote grid')
        at_vertex.append(volumes[np.arange(len(y)), offset])
        predicted.append(y+side*np.array([np.interp(FRACTION, q, d) for q, d in zip(volumes, depth)]))
    return at_vertex, predicted


def summarize(page):
    vertex_rows, bounds_rows, summary = [], [], []
    for r in RATES:
        A = amplitude(r, 2*NODES)
        panel = paths(page, r)
        vertices = {name: np.column_stack(panel[name]) for name, _ in SIDES}
        vertices = {name: rows[(rows[:, 0] > WINDOW[0]) & (rows[:, 0] < WINDOW[1])]
                    for name, rows in vertices.items()}
        steps = {name: abs(np.polyfit(np.arange(len(rows)), rows[:, 1], 1)[0])
                 for name, rows in vertices.items()}
        step = np.mean(list(steps.values()))
        h = step*A
        # Same times for both sides, so interval overlap is directly testable.
        mid = A*np.interp(PROBES, *panel['mid'])
        tau = matched_time(PROBES, mid, A)
        for name, side in SIDES:
            time, pdf_normalized = vertices[name].T
            pdf = A*pdf_normalized
            mid_at_vertex = A*np.interp(time, *panel['mid'])
            fitted = matched_time(time, mid_at_vertex, A)
            q = continuous_fraction(fitted, mid_at_vertex, pdf, side, A, r)
            depth = bisect(lambda d: FRACTION-continuous_fraction(
                fitted, mid_at_vertex, mid_at_vertex+side*d, side, A, r), 0*time, 0*time+A+2*np.sqrt(2*FRACTION*r))
            continuous = mid_at_vertex+side*depth
            offset = side*(pdf-continuous)/h
            grid_q, quote = levels(fitted, mid_at_vertex, pdf, h, side, A, r)
            lattice_error = pdf_normalized-step*(np.rint(pdf_normalized/step-.5)+.5)
            for i, t in enumerate(time):
                vertex_rows.append(dict(r=r, side=name, t_over_T=t, matched_t_over_T=fitted[i],
                    pdf_quote=pdf_normalized[i], model_quote=continuous[i]/A,
                    outward_error_in_steps=offset[i], lattice_residual=lattice_error[i],
                    continuous_q_over_Q=q[i], **{f'grid_omit_{k}_q_over_Q': arr[i]
                                                for k, arr in enumerate(grid_q)},
                    **{f'grid_omit_{k}_quote': arr[i]/A for k, arr in enumerate(quote)}))
            probes = A*np.interp(PROBES, *panel[name])
            at_probe = continuous_fraction(tau, mid, probes, side, A, r)
            bands = {key: pdf_uncertainty(PROBES, probes, panel[name], panel['mid'], side, A, r, pad)
                     for key, pad in PADS.items()}
            for i, t in enumerate(PROBES):
                bounds_rows.append(dict(r=r, side=name, t_over_T=t, q_over_Q=at_probe[i],
                    **{f'{key}_{bound}': band[j][i] for key, band in bands.items()
                       for j, bound in enumerate(('min', 'max'))}))
            # Select the end-cell rule on early vertices and score it after t/T=2.
            early = time < 2
            early_rms = [np.mean((pdf[early]-arr[early])**2) for arr in quote]
            chosen = int(np.argmin(early_rms))
            summary.append(dict(r=r, side=name, vertices=len(time), step_over_yT=step,
                individual_step_over_yT=steps[name], max_lattice_residual=np.max(abs(lattice_error)),
                min_outward_steps=np.min(offset), median_outward_steps=np.median(offset),
                max_outward_steps=np.max(offset), median_continuous_q_over_Q=np.median(q),
                rms_continuous=np.sqrt(np.mean(((pdf-continuous)/A)**2)),
                early_selected_omit=chosen, late_vertices=np.count_nonzero(~early),
                late_rms_continuous=np.sqrt(np.mean(((pdf[~early]-continuous[~early])/A)**2)),
                late_rms_grid=np.sqrt(np.mean(((pdf[~early]-quote[chosen][~early])/A)**2)),
                **{f'median_grid_omit_{k}_q_over_Q': np.median(arr) for k, arr in enumerate(grid_q)},
                **{f'rms_grid_omit_{k}': np.sqrt(np.mean(((pdf-arr)/A)**2))
                   for k, arr in enumerate(quote)}))
    return vertex_rows, bounds_rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', default='book-figure4-quotes-001')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.id):
        parser.error('invalid run ID')
    dst = Path('runs')/args.id
    if dst.exists():
        parser.error(f'{dst} exists. Choose a fresh --id.')
    with pdfplumber.open(ARTICLE) as doc:
        vertices, bounds, metrics = summarize(doc.pages[8])
    inputs = [ARTICLE, Path(__file__), Path('audit/book_figure4.py'), Path('audit/check.py'),
              Path('audit/requirements.txt'), Path('audit/plot_book_figure4_quotes.py'),
              Path('reference/read_book.py'), Path('style.mplstyle')]
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        out = Path(tmp)/'quotes'
        out.mkdir()
        rows_to_csv(out/'vertices.csv', vertices)
        rows_to_csv(out/'pdf_uncertainty.csv', bounds)
        rows_to_csv(out/'metrics.csv', metrics)
        (out/'config.json').write_text(json.dumps(dict(run_id=args.id, pdf_page=9,
            input='book-figure4-audit-001 (method) + bundled PDF (curves)', r=RATES,
            q_over_Q=FRACTION, t_over_T_window=WINDOW, probes=PROBES.tolist(),
            pdf_point_perturbation=PADS, quadrature_nodes=NODES), indent=2)+'\n')
        hashes = [f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}' for path in inputs]
        (out/'log.txt').write_text('\n'.join([
            shlex.join(['python', *sys.argv]), datetime.now(timezone.utc).isoformat(),
            f'Python {platform.python_version()}, NumPy {np.__version__}, pdfplumber {pdfplumber.__version__}',
            f'Plot command: python audit/plot_book_figure4_quotes.py {dst}', *hashes])+'\n')
        out.rename(dst)
    print(dst)


if __name__ == '__main__':
    main()
