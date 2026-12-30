"""Draw the curves for Figures 1 and 2 from the CSV files made by exclusion.py."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(folder, name):
    with (folder / (name+'.csv')).open(encoding='utf-8') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def series(ax, rows, x, y, ports):
    for n in ports:
        group = [r for r in rows if r['N'] == n]
        ax.plot([r[x] for r in group], [r[y] for r in group], label=f'N = {n}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('reproduction'))
    folder = parser.parse_args().output_dir
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    data = read(folder, 'thresholds')
    a.bar([r['N'] for r in data], [r['critical_weight'] for r in data],
          color='teal', alpha=.3, label='Exact exclusion')
    for d in (2, 3, 4):
        a.axhline(1/d, ls='--', lw=1, color='0.4')
        a.text(2.05, 1/d+.01, f'1/{d}')
    a.set(xlim=(1.8, 10.6), ylim=(0, 1), xlabel='Number of ports N',
          ylabel='Largest Schmidt weight', xticks=range(2, 11))
    series(b, read(folder, 'pure_error'), 'largest_weight', 'minimum_error', (2,3,4,5,8))
    b.set(xlabel='Largest Schmidt weight (qubits)', ylabel='Minimum exclusion error')
    for ax in (a, b):
        ax.legend()
    fig.savefig(folder/'pure_exclusion.pdf', metadata={'CreationDate': None})
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    series(ax, read(folder, 'information'), 'normalized_error', 'bits', (3,4,6,10))
    data = read(folder, 'pbm')
    ax.scatter([r['normalized_error'] for r in data], [r['bits'] for r in data],
               marker='D', color='crimson', label='PBM (qubits)', zorder=5)
    ax.set(xlabel='Normalized exclusion error', ylabel='Minimum information (bits)')
    ax.legend()
    fig.savefig(folder/'information.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
