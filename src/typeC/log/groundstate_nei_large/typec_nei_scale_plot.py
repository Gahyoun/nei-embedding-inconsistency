"""Plot the finite-size exact results and the dimension lifts."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def make_figure(rows):
    cycle = [r for r in rows if r['family']=='cycle']
    complete = [r for r in rows if r['family']=='complete']
    bipartite = [r for r in rows if r['family']=='bipartite']
    limit = next(r for r in rows if r['family']=='cycle-limit')
    shades = {'lattice':'#536174','real':'#af4c2d','rgg':'#215f9a','ER':'#238071','SBM':'#805496'}
    with plt.rc_context({'font.family':'DejaVu Sans','mathtext.default':'it','axes.unicode_minus':False}):
        fig, axes = plt.subplots(3,1,figsize=(3.75,6.9),layout='constrained')
        ax=axes[0]
        benchmarks = ((cycle,'Cycles','o',shades['rgg']),(complete,'Complete','s',shades['real']),
                      (bipartite,'Complete bipartite','^',shades['ER']))
        for group,label,marker,color in benchmarks:
            ax.plot([r['n'] for r in group],[r['nei'] for r in group],color=color,alpha=.65,lw=.9)
            ax.scatter([r['n'] for r in group],[r['nei'] for r in group],color=color,marker=marker,alpha=.65,s=15,linewidths=0,label=label)
        ax.axhline(limit['nei'],color=shades['rgg'],alpha=.65,lw=.65,ls='--')
        ax.axhline(.5,color=shades['real'],alpha=.65,lw=.65,ls='--')
        ax.set(xscale='log',xlabel='Vertices $N$',ylabel='Ground-state NEI',ylim=(.175,.53))
        ax.legend(loc='center right',frameon=False,fontsize=7)

        bx,cx=axes[1:]
        classes = (('lattice','s','Lattice'),('real','o','Type A'),('rgg','^','RGG'),('ER','D','ER'),('SBM','v','SBM'))
        for family,marker,label in classes:
            cases=[r for r in rows if r['family']==family or (family=='rgg' and r['family'].startswith('RGG'))]
            for flag in (True,False):
                group=[r for r in cases if bool(r['pairs_certified']) == flag]
                plotted = {'color':shades[family],'alpha':.65,'linewidths':0} if flag else {
                    'facecolors':'none','edgecolors':shades[family],'alpha':.4,'linewidths':.9}
                bx.scatter([r['n'] for r in group],[r['warm_gain'] for r in group],marker=marker,s=18,
                           label=label if group and (flag or not any(r['pairs_certified'] for r in cases)) else None,**plotted)
                cx.scatter([max(1e-9,r['terminal_nei']) for r in group],[r['warm_gain'] for r in group],
                           marker=marker,s=18,**plotted)
        bx.set(xscale='log',xlabel='Vertices $N$',ylabel='Stress reduction',ylim=(0,.78))
        bx.legend(frameon=False,ncol=5,loc='upper center',fontsize=6.2,columnspacing=.85,handletextpad=.35)
        cx.set(xscale='log',xlabel='Restart NEI',ylabel='Stress reduction',ylim=(0,.78),xlim=(3e-10,.24))
        cx.set_xticks([1e-9,1e-6,1e-4,1e-2,.1],labels=[r'$\leq10^{-9}$',r'$10^{-6}$',r'$10^{-4}$',r'$10^{-2}$',r'$10^{-1}$'])
        for ax in (bx,cx):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        for ax,title in zip(axes,('(a) Exact ground states','(b) Adding and relaxing one coordinate','(c) Restart variability and stress reduction')):
            ax.set_title(title,loc='left',fontsize=9.5)
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(direction='in',labelsize=8)
            ax.grid(axis='y',alpha=.3,lw=.5)
            ax.set_axisbelow(True)
    return fig


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[json.loads(line) for p in args.inputs for line in p.read_text(encoding='utf-8').splitlines() if line]
    make_figure(rows).savefig(args.output,dpi=320)
