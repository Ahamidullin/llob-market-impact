"""Plot the implied quote volumes from Figure 4 on the observed price lattice."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw(folder):
    rows = np.genfromtxt(folder/'vertices.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
    metrics = np.genfromtxt(folder/'metrics.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
    plt.style.use('style.mplstyle')
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.1), sharex=True, sharey=True, layout='constrained')
    for ax, r in zip(axes, (100, 10, 1)):
        ax.axhline(.1, color='.37', ls=':', lw=1.2)
        for side, color in [('bid', '#0061ad'), ('ask', '#dc1821')]:
            data = rows[(rows['r'] == r) & (rows['side'] == side)]
            omit = metrics['early_selected_omit'][(metrics['r'] == r) & (metrics['side'] == side)].item()
            ax.plot(data['t_over_T'], 100*data['continuous_q_over_Q'], color=color, label=side)
            ax.plot(data['t_over_T'], 100*data[f'grid_omit_{omit}_q_over_Q'], color=color, ls='--', lw=1.4)
        ax.set(title=rf'$m_0/J={r}$', xlabel=r'$t/T$', xlim=(1.08, 4), ylim=(.088, .275))
    axes[0].set_ylabel(r'Объём до котировки $q/Q$, %')
    fig.legend(handles=[axes[0].lines[1], axes[0].lines[3],
                        plt.Line2D([0], [0], color='.2', ls='-'),
                        plt.Line2D([0], [0], color='.2', ls='--'),
                        axes[0].lines[0]],
               labels=['bid', 'ask', 'Интеграл (11)', 'Сумма по сетке', 'Порог 0,1%'], frameon=False,
               loc='outside lower center', ncols=5)
    for fmt in ('png', 'pdf'):
        fig.savefig(folder/f'figure4_quote_grid.{fmt}', dpi=220,
                    metadata={'CreationDate': None} if fmt == 'pdf' else {})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    draw(parser.parse_args().run)
