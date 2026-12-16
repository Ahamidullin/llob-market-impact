"""Overlay PDF paths, the archive, and a fixed post-stop time/grid diagnostic."""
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

from book_figure4 import ARTICLE, REPLICA, amplitude, heat, mid_price, rms, rows_to_csv
from book_figure4_quotes import CALIBRATION, FRACTION, NODES, SIDES, paths
from read_book import PALETTE


GRID_AUDIT = Path('runs/book-figure4-quotes-001')
RATES = (100, 10, 1)
NAMES = ('bid', 'ask', 'mid')
MAIN_TIMES = np.linspace(1.1, 3.9, 57)
EARLY_TIMES = np.linspace(1.01, 1.09, 17)


def grid_quote(t, y, h, side, omit, A, r):
    """Interpolate the same endpoint-cell sum as in the quote audit at fixed q/Q."""
    lookup = np.floor if side == -1 else np.ceil
    first = lookup(y/h-.5).astype(int)
    width = int(np.ceil((A+2*np.sqrt(2*FRACTION*r))/h))+omit+2
    result = np.empty_like(y)
    for i in range(0, len(t), 24):
        sub = slice(i, i+24)
        centres = (first[sub, None]+side*np.arange(width)+.5)*h
        density = -side*heat(t[sub, None], centres, A, NODES)
        masses = h*np.cumsum(density, axis=1)/r
        volumes = np.pad(masses[:, :width-omit], ((0, 0), (omit, 0)))
        if np.any(volumes[:, -1] < FRACTION):
            raise ArithmeticError(f'q outside the grid at r={r}')
        result[sub] = [np.interp(FRACTION, row, levels) for row, levels in zip(volumes, centres)]
    return result


def curves_rows(r, name, series, t, y, segment=0):
    return [dict(r=r, curve=name, series=series, segment=segment, t_over_T=x, price_over_yT=v)
            for x, v in zip(t, y)]


def pdf_segments(page, r, name):
    """Preserve separate PDF strokes around the left axis and clipped contours."""
    color = PALETTE[{'bid': 'blue', 'ask': 'red', 'mid': 'green'}[name]]
    top, bottom = CALIBRATION[r]
    for shape in page.curves + page.lines:
        if shape['stroking_color'] != color:
            continue
        x, y = np.array(shape['pts']).T
        if (min(x) < 194.657 or max(x) > 421.309 or min(y) < top-.001 or max(y) > bottom+.001
                or (len(x) == 2 and y[0] == y[1] and 20 < shape['width'] < 28
                    and top < y[0] < top+36)):
            continue
        yield 4*(x-194.658)/(421.308-194.658), 1.2*(bottom-y)/(bottom-top)



def summarize(page, archived, settings):
    curves, residuals, metrics = [], [], []
    sample = np.unique(np.r_[1+3*np.linspace(.001, 1, 241)**2, EARLY_TIMES, MAIN_TIMES])
    effective = 1+2*(sample-1)
    for r in RATES:
        replica = archived[archived['r'] == r]
        pdf = paths(page, r)
        A = amplitude(r, 2*NODES)
        mid = mid_price(effective, A, NODES)
        adjusted = {'mid': mid/A}
        for name, side in SIDES:
            setting, = settings[(settings['r'] == r) & (settings['side'] == name)]
            step = setting['step_over_yT']
            omit = setting['early_selected_omit']
            adjusted[name] = grid_quote(effective, mid, step*A, side, omit, A, r)/A
        for name in NAMES:
            column = ('price' if name == 'mid' else name)+'_scaled'
            for segment, (x, y) in enumerate(pdf_segments(page, r, name)):
                curves.extend(curves_rows(r, name, 'pdf', x, y, segment))
            curves.extend(curves_rows(r, name, 'replica', replica['t_over_T'], replica[column]))
            curves.extend(curves_rows(r, name, 'variant', sample, adjusted[name]))
            for window, t in [('after_stop', MAIN_TIMES), ('near_stop', EARLY_TIMES)]:
                reference = np.interp(t, *pdf[name])
                base = np.interp(t, replica['t_over_T'], replica[column])
                model = adjusted[name][np.searchsorted(sample, t)]
                delta_base, delta_model = base-reference, model-reference
                for values in zip(t, reference, base, model, delta_base, delta_model):
                    residuals.append(dict(r=r, curve=name, window=window, **dict(zip(
                        ['t_over_T', 'pdf', 'replica', 'variant', 'replica_minus_pdf', 'variant_minus_pdf'], values))))
                worst = np.argmax(abs(delta_model))
                metrics.append(dict(r=r, curve=name, window=window, n=len(t),
                    replica_rms=rms(delta_base), variant_rms=rms(delta_model),
                    replica_max_abs=np.max(abs(delta_base)), variant_max_abs=abs(delta_model[worst]),
                    variant_t_at_max=t[worst], variant_mean=np.mean(delta_model)))
    return curves, residuals, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', default='book-figure4-overlay-001')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.id):
        parser.error('invalid run ID')
    dst = Path('runs')/args.id
    if dst.exists():
        parser.error(f'{dst} exists. Choose a fresh --id.')
    quote_input = REPLICA/'quotes.csv'
    grid_input = GRID_AUDIT/'metrics.csv'
    archived = np.genfromtxt(quote_input, delimiter=',', names=True)
    settings = np.genfromtxt(grid_input, delimiter=',', names=True, dtype=None, encoding='utf-8')
    with pdfplumber.open(ARTICLE) as doc:
        curves, residuals, metrics = summarize(doc.pages[8], archived, settings)
    inputs = [ARTICLE, quote_input, grid_input, Path(__file__), Path('audit/book_figure4.py'),
              Path('audit/book_figure4_quotes.py'), Path('audit/check.py'), Path('audit/requirements.txt'),
              Path('audit/plot_book_figure4_overlay.py'), Path('reference/read_book.py'), Path('style.mplstyle')]
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        out = Path(tmp)/'overlay'
        out.mkdir()
        rows_to_csv(out/'curves.csv', curves)
        rows_to_csv(out/'residuals.csv', residuals)
        rows_to_csv(out/'metrics.csv', metrics)
        (out/'config.json').write_text(json.dumps(dict(run_id=args.id,
            input=[str(quote_input), str(grid_input), str(ARTICLE)], pdf_page=9,
            post_stop_time_multiplier=2, q_over_Q=FRACTION, quadrature_nodes=NODES,
            after_stop=[MAIN_TIMES[0], MAIN_TIMES[-1], len(MAIN_TIMES)],
            near_stop=[EARLY_TIMES[0], EARLY_TIMES[-1], len(EARLY_TIMES)]), indent=2)+'\n')
        hashes = [f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}' for path in inputs]
        (out/'log.txt').write_text('\n'.join([
            shlex.join(['python', *sys.argv]), datetime.now(timezone.utc).isoformat(),
            f'Python {platform.python_version()}, NumPy {np.__version__}, pdfplumber {pdfplumber.__version__}',
            f'Plot command: python audit/plot_book_figure4_overlay.py {dst}', *hashes])+'\n')
        out.rename(dst)
    print(dst)


if __name__ == '__main__':
    main()
