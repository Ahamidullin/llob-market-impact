"""Export role 5 figures from saved numerical tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_dynamics import BLUE, GREEN, RED, export
from validation import read


COLORS = (GREEN, RED, BLUE)


def quotes(folder):
    rows = read(folder/'quotes.csv')
    fig, axes = plt.subplots(3, 1, figsize=(5.65, 5.85), sharex=True)
    fig.subplots_adjust(hspace=0, left=.18, right=.97, top=.91, bottom=.11)
    fig.suptitle(r'$\mathcal{I}(Q,t)\,(DT)^{-1/2}A^{-1}$', y=.965)
    for ax, r in zip(axes, (100, 10, 1)):
        data = rows[rows['r'] == r]
        for name, color in [('bid', BLUE), ('ask', RED), ('price', GREEN)]:
            ax.plot(data['t_over_T'], data[name+'_scaled'], color=color, label=name.title(), lw=1.6)
        ax.set(xlim=(0, 4), ylim=(0, 1.2), yticks=[0, .5, 1], ylabel=rf'$m_0/J={r}$')
        ax.set_yticklabels(['0', '0.5', '1'])
        ax.tick_params(top=True, right=True)
        ax.legend(loc='upper right', frameon=False, fontsize=9, markerfirst=False)
    axes[-1].set(xlabel=r'$t/T$', xticks=range(5))
    export(fig, folder, 4)


def profiles(folder, excess):
    rows = read(folder/'profiles.csv')
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 4.1), layout='constrained')
    limits = [(-4, 4, 0, .6), (-6, 6, 0, 4)] if excess else [(-1, 1, -.5, 1), (-5, 5, -4, 6)]
    ticks = [np.arange(-4, 5), np.arange(-6, 7, 2)] if excess else [np.arange(-1, 1.1, .5), np.arange(-4, 5, 2)]
    key = 'excess_D_over_J' if excess else 'phi_D_over_J'
    for ax, r, (left, right, bottom, top), xticks in zip(axes, (1, 10), limits, ticks):
        for time, color in zip((.01, .1, 1), COLORS):
            data = rows[(rows['r'] == r) & np.isclose(rows['t'], time)]
            ax.plot(data['x'], data[key], color=color, label=rf'$t={time:g}$', lw=1.65)
        ax.set(xlim=(left, right), ylim=(bottom, top), xticks=xticks, xlabel=r'$x$')
        ax.set_box_aspect(1)
        ax.tick_params(top=True, right=True)
        if excess:
            ax.plot([0, top], [0, top], 'k:', lw=1.3, zorder=1)
        else:
            ax.axhline(0, color='black', ls=':', lw=1.3, zorder=1)
            ax.set_title(rf'$m_0/J={r}$', fontsize=11)
        ax.legend(loc='upper left' if excess else 'upper right', frameon=False, fontsize=9,
                  markerfirst=False)
    axes[0].set_ylabel(r'$D\phi/J+x$' if excess else r'$D\phi/J$')
    export(fig, folder, 8 if excess else 5)


def extension(folder):
    rows = read(folder/'error_curve.csv')
    summary = read(folder/'experiment.csv')
    threshold = summary['target_error'][0]
    fig, ax = plt.subplots(figsize=(7.1, 4.6), layout='constrained')
    ax.axhline(100*threshold, color='.35', ls=':', lw=1.25, label=f'Порог {100*threshold:g}%')
    for row, color in zip(summary, (BLUE, RED)):
        r = row['r']
        data = rows[rows['r'] == r]
        ax.plot(100*data['q_over_Q'], 100*data['relative_error'], color=color, label=rf'$m_0/J={r:g}$')
        point = (100*row['q_critical_over_Q'], 100*threshold)
        ax.scatter(*point, color=color, zorder=3)
        label = f'{point[0]:.3g}'.replace('.', ',') + '%'
        ax.annotate(label, point, xytext=(0, 9 if r == 1 else -11), textcoords='offset points',
                    ha='center', va='bottom' if r == 1 else 'top', color=color, fontsize=11)
    ax.set(xscale='log', yscale='log', xlabel=r'Запрашиваемый объём $q/Q$, %',
           ylabel='Ошибка линейной оценки bid, %')
    ax.legend(loc='upper left', frameon=False)
    export(fig, folder, '_experiment')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    folder = parser.parse_args().run
    plt.style.use('style.mplstyle')
    if (folder/'error_curve.csv').is_file():
        extension(folder)
    else:
        quotes(folder)
        profiles(folder, False)
        profiles(folder, True)
