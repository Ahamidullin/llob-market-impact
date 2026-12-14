"""Rebuild role 4 panels using saved tables, without running a solver."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


BLUE, RED, GREEN, ORANGE = '#0061ad', '#dc1821', '#538d27', '#ed8b16'


def table(path):
    return np.genfromtxt(path, names=True, delimiter=',')


def panel(end=5):
    fig, ax = plt.subplots(figsize=(6, 5.85), layout='constrained')
    ax.set(xlim=(0, end), ylim=(0, 1.1), xlabel=r'$t/T$',
           ylabel=r'$\mathcal{I}(Q,t)\,/\,(A\sqrt{DT})$')
    ax.set_box_aspect(1)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    return fig, ax


def inset(ax, size):
    small = ax.inset_axes([1-size, 1-size, size, size])
    small.set(xscale='log', yscale='log', xlim=(1, 100), ylim=(.05, 1.1))
    small.set_xticks([1, 10, 100], ['1', '10', '100'])
    small.set_yticks([.1, 1], ['0.1', '1'])
    small.tick_params(labelsize=9)
    small.get_xticklabels()[-1].set_ha('right')
    small.set_xlabel(r'$t/T$', fontsize=9, labelpad=2)
    return small


def export(fig, out, number):
    for fmt in ['png', 'pdf']:
        fig.savefig(out/f'figure{number}.{fmt}', dpi=220, bbox_inches='tight',
                    metadata={'CreationDate': None} if fmt == 'pdf' else {})
    plt.close(fig)


def relaxation(out):
    fig, ax = panel()
    small = inset(ax, .5)
    for r, color in [(.1, GREEN), (1, RED), (10, BLUE)]:
        data = table(out/f'stop_{r}.csv')
        for target in (ax, small):
            target.plot(data['t'], data['y_over_yT'], color=color, lw=1.65,
                        ls=(0, (5, 2)) if r == 1 else '-', label=rf'$m_0/J={r}$')
    t = np.geomspace(1, 100)
    small.plot(t, t**(-.5), ':', lw=1.4, color='black', label=r'$(t/T)^{-1/2}$')
    small.legend(handles=small.lines[-1:], loc='upper right', frameon=False, fontsize=9)
    ax.legend(loc='lower right', frameon=False, fontsize=10)
    export(fig, out, 3)


def reversal(out):
    fig, ax = panel(2)
    ax.set_box_aspect(1.14)
    ax.set(ylim=(-1.1, 1.1), yticks=np.arange(-1, 1.1, .5), xticks=np.arange(0, 2.1, .5))
    ax.axhline(0, color='.25', ls=':', lw=1)
    ax.axvline(1, color='.6', lw=.9, ls='--')
    t = np.linspace(0, 2, 4001)
    weak = np.sqrt(t) - 2*np.sqrt(np.maximum(0, t-1))
    ax.plot(t, weak, ':', color='black', lw=1.5, label=r'$m_0/J\to 0$  (linear)')
    for r, color in [(1, BLUE), (10, RED), (1000, ORANGE)]:
        data = table(out/f'reverse_{r}.csv')
        ax.plot(data['t'], data['y_over_yT'], color=color, label=rf'$m_0/J={r}$')
    # Draw the jump separately from the right limit at the switch.
    u = np.linspace(0, 1, 1001)
    ax.plot(np.r_[u, 1+u], np.r_[np.sqrt(u), -np.sqrt(u)], '-.', color='.15',
            lw=1.05, label=r'$m_0/J\to\infty$  (limit)')
    ax.legend(loc='lower left', frameon=False, fontsize=9)
    export(fig, out, 6)


def components(out):
    data = table(out/'components.csv')
    peak = data['mechanical'][data['t'] == 1][0]
    fig, ax = panel()
    small = inset(ax, .40)
    for key, color in [('total', BLUE), ('mechanical', RED), ('information', GREEN)]:
        for target in (ax, small):
            target.plot(data['t'], data[key]/peak, color=color, label=key.title(), lw=1.7)
    ax.legend(loc='upper left', bbox_to_anchor=(.22, 1), frameon=False, fontsize=9)
    export(fig, out, 7)


def comparison(out):
    """Show the two largest disagreements at the published scales."""
    with (out/'comparison.csv').open() as f:
        rows = [row for row in csv.DictReader(f) if row['curve'] == '10']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    for ax, name, panel, description in [
            (axes[0], 'stop', 'Fig. 3 inset', 'Decay after the stop'),
            (axes[1], 'reverse', 'Fig. 6 main', 'Reversal after the switch')]:
        path = table(out/f'{name}_10.csv')
        ax.plot(path['t'], path['y_over_yT'], color=BLUE, label='Eq. (9)')
        points = [(float(row['t_over_T']), float(row['pdf_approx']))
                  for row in rows if row['panel'] == panel]
        ax.scatter(*zip(*points), facecolor='white', edgecolor=RED, linewidth=1.5,
                   zorder=3, clip_on=False, label='PDF readings (approx.)')
        ax.set(title=description, xlabel=r'$t/T$', ylabel=r'$y / y_T$')
        ax.legend(loc='upper right', frameon=False, fontsize=9)
    axes[0].set(xscale='log', yscale='log', xlim=(1, 105), ylim=(.045, 1.1))
    axes[1].set(xlim=(1, 2.035), ylim=(-1.05, 1.1))
    axes[1].axhline(0, color='.3', ls=':', lw=1)
    fig.suptitle(r'$m_0/J=10$   ·   Numerical checks against Figures 3 and 6', fontsize=13)
    export(fig, out, '_comparison')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    folder = parser.parse_args().run
    plt.style.use('style.mplstyle')
    relaxation(folder)
    reversal(folder)
    components(folder)
    comparison(folder)
