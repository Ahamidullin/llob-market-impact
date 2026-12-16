"""Read approximate Figure 4/5/8 values from the bundled PDF vector paths."""
import csv
from pathlib import Path

import numpy as np
import pdfplumber

PALETTE = {
    'blue': (0., .379883, .679688),
    'green': (.370117, .609375, .209961),
    'red': (.869141, .0900879, .120117),
}


def points(page, bounds, color, xlim, ylim):
    left, top, right, bottom = bounds
    xy = []
    for shape in page.curves + page.lines:
        if shape['stroking_color'] != PALETTE[color]:
            continue
        for x, y in shape['pts']:
            if left <= x <= right and top <= y <= bottom:
                xy.append((x, y))
    # The legend is separated from the sampling positions. Exclude its line
    # segments entirely when they are identified by their two endpoints.
    legend = {(x, y) for shape in page.lines if shape['stroking_color'] == PALETTE[color]
              and 20 < shape['width'] < 28 and top < shape['top'] < top + 36
              for x, y in shape['pts']}
    data = np.array(sorted(set(xy) - legend))
    x, inverse = np.unique(data[:, 0].round(5), return_inverse=True)
    y = np.bincount(inverse, weights=data[:, 1]) / np.bincount(inverse)
    return (xlim[0] + np.diff(xlim)[0]*(x-left)/(right-left),
            ylim[0] + np.diff(ylim)[0]*(bottom-y)/(bottom-top))


def readings(doc):
    for r, top, bottom in [(100, 97.446, 172.996), (10, 172.996, 248.546), (1, 248.546, 324.146)]:
        for name, color in [('bid','blue'), ('ask','red'), ('price','green')]:
            x, y = points(doc.pages[8], (194.658, top, 421.308, bottom), color, (0,4), (0,1.2))
            for k in [.1, .5, 1, 1.25, 2, 3.8]:
                # At T use the x position of the green turning vertex in the PDF.
                at = (251.308-194.658)*4/(421.308-194.658) if k == 1 else k
                yield [4,9,r,name,k,f'{np.interp(at,x,y):.6f}']
    specs = [
        (5,10,1,(-1,1),(-.5,1),[-.6,-.25,0,.13,.30,.8]),
        (5,10,10,(-5,5),(-4,6),[-3,-.4,.15,.45,1.1,2.4,3.8]),
        (8,17,1,(-4,4),(0,.6),[-.4,-.14,0,.06,.16,.5,1.5]),
        (8,17,10,(-6,6),(0,4),[-1,-.3,0,.25,.45,1.1,2.5,3.7,4.2]),
    ]
    for f, page, r, xlim, ylim, xs in specs:
        bounds = ((126.648,97.437,285.298,256.137) if r == 1
                  else (330.698,97.487,489.298,256.087))
        for t, color in [(.01,'green'), (.1,'red'), (1,'blue')]:
            x,y = points(doc.pages[page-1],bounds,color,xlim,ylim)
            for k in xs:
                if x.min()+.01 < k < x.max()-.01:
                    yield [f,page,r,f'{t:g}',k,f'{np.interp(k,x,y):.6f}']


if __name__ == '__main__':
    with pdfplumber.open('materials/article.pdf') as doc, Path('reference/book.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['figure', 'pdf_page', 'r', 'curve', 'abscissa', 'pdf_approx'])
        w.writerows(readings(doc))
