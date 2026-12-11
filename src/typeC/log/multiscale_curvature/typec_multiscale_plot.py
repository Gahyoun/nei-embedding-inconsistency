"""Plot the multiscale Type C curvature measurements from JSON Lines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np


SIGN_TOL = 1e-8
COLORS = ('#1960a3', '#bf5b38', '#242834')


def load_rows(paths):
    return [json.loads(line) for p in paths for line in Path(p).read_text(encoding='utf-8').splitlines() if line]


def primary(rows):
    return [r for r in rows if r['dose'] == 'unit' and r['shortcut'] != 'high' and r['valid']]


@plt.rc_context({'font.family': 'DejaVu Sans', 'mathtext.default': 'it', 'axes.unicode_minus': False})
def make_figure(rows):
    rows = primary(rows)
    fig, axs = plt.subplots(3, 1, figsize=(3.75, 7.15), layout='constrained')
    for ax, title in zip(axs, ('(a) Square lattices', '(b) Type A empirical networks', '(c) Random geometric graphs')):
        ax.set_title(title, loc='left', fontsize=10, pad=6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8, direction='in')
        ax.grid(axis='y', color='#dadfe6', lw=0.65, alpha=0.65)
        ax.set_axisbelow(True)
    grid = sorted((r for r in rows if r['family'] == 'grid'), key=lambda r:r['side'])
    sizes = np.array([r['side'] for r in grid])
    for key, color, glyph in zip(('direct', 'relax', 'delta'), COLORS, ('o', 's', 'D')):
        values = sizes*np.array([r[key] for r in grid])
        axs[0].plot(sizes, values, color=color, lw=1, alpha=0.65)
        axs[0].scatter(sizes, values, color=color, marker=glyph, s=15, linewidths=0, alpha=0.65, zorder=3)
    axs[0].axhline(0, color='#8793a5', lw=0.7, alpha=0.65)
    axs[0].set(xlabel='Lattice side $L$', ylabel=r'$L\,\Delta(C/N)$', xticks=sizes)

    for scope, color in zip(('subset', 'whole'), (COLORS[1], COLORS[0])):
        real = [r for r in rows if r['family'] == 'real' and r['scope'] == scope]
        if scope == 'subset':
            axs[1].scatter([r['n'] for r in real], [r['delta'] for r in real], s=14,
                           facecolors='none', edgecolors=color, linewidths=0.7, alpha=0.4)
        else:
            axs[1].scatter([r['n'] for r in real], [r['delta'] for r in real], s=19,
                           color=color, linewidths=0, alpha=0.65, zorder=4)
    axs[1].axhline(0, color='#8793a5', lw=0.7, alpha=0.65)
    axs[1].set(xscale='log', yscale='symlog', xlabel='Vertices $N$', ylabel=r'Net $\Delta(C/N)$',
               xticks=[32, 64, 128, 256, 512, 1024, 2048])
    axs[1].set_yscale('symlog', linthresh=1e-4)
    ticks = [-0.01, -0.001, -0.0001, 0, 0.0001, 0.001, 0.01, 0.1]
    axs[1].set_yticks(ticks, labels=[f'{value:g}' for value in ticks])

    cohorts = [('RGG-MST', 'log-degree'), ('RGG-radius-order', 'log-degree'), ('RGG-MST', 'fixed-degree')]
    for (family, rule), color, glyph in zip(cohorts, COLORS, ('o', 's', 'D')):
        rgg = [r for r in rows if r['family'] == family and r['rgg_rule'] == rule]
        nvals = sorted({r['n'] for r in rgg})
        rates = [np.mean([r['delta'] < -SIGN_TOL for r in rgg if r['n'] == n]) for n in nvals]
        axs[2].plot(nvals, rates, color=color, lw=0.9, alpha=0.65)
        if rule == 'fixed-degree':
            axs[2].scatter(nvals, rates, marker=glyph, s=16, facecolors='none', edgecolors=color,
                           alpha=0.4, linewidths=0.85)
        else:
            axs[2].scatter(nvals, rates, color=color, marker=glyph, s=16, linewidths=0, alpha=0.65)
    axs[2].set(xscale='log', xlabel='Vertices $N$', ylabel='Softening fraction', ylim=(-0.045, 1.045),
               xticks=[36, 64, 100, 196, 400, 625, 1024], yticks=[0,.25,.5,.75,1])
    for ax in axs[1:]:
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fig = make_figure(load_rows(args.inputs))
    fig.savefig(args.output, dpi=320)


if __name__ == '__main__':
    main()
