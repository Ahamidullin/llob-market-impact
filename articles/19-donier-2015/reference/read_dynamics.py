"""Optional extraction from the supplied vector PDF. Run from article directory."""
import csv
from pathlib import Path

import numpy as np
import pdfplumber  # extraction only, version 0.11.9


def read(doc):
    # PDF points from the left and top of each sheet. Calibrate on tick marks.
    for figure, page, labels in [(3, 8, ['0.1', '1', '10']),
                                 (7, 13, ['total', 'mechanical', 'information'])]:
        paths = doc.pages[page-1].curves
        for i, label in enumerate(labels):
            x, y = np.array(paths[2*i]['pts'] + paths[2*i+1]['pts']).T
            for t in (1, 1.5, 2, 5):
                value = np.interp(t, 5*(x-194.658)/226.65, (324.146-y)/206.1)
                yield figure, label, t, round(value, 4)
            x, y = np.array(paths[6+i]['pts']).T
            x0, width, decade = (308.008, 113.3, 87.1) if figure == 3 else (330.708, 90.6, 69.7)
            for t in (10, 100):
                log_y = np.interp(np.log10(t), 2*(x-x0)/width, (97.446-y)/decade)
                yield figure, label, t, round(10**log_y, 4)
    finite = [p for p in doc.pages[10].curves if any(p['stroking_color'])]
    for label, path in zip(['1', '10', '1000'], finite, strict=True):
        x, y = np.array(path['pts']).T
        time, price = (x-243.698)/79.825, (155.418-y)/83.
        for t in (1.1, 1.5, 2):
            yield 6, label, t, round(np.interp(t, time, price), 4)


if __name__ == '__main__':
    with pdfplumber.open('materials/article.pdf') as doc:
        with Path('reference/dynamics.csv').open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['figure', 'curve', 't_over_T', 'pdf_approx'])
            writer.writerows(read(doc))
