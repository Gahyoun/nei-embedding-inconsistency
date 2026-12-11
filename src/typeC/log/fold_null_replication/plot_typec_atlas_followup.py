from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FAMILIES=('real','ER','degree','degree+T','SBM','DC-SBM','RGG-MST')
LABELS=('Real links','ER','Degree','Degree + T','SBM','DC-SBM','RGG–MST')
COLORS=('#af5145','#315f9c','#446479')


def lines_at(real,eta):
    base=real['before']['nei']
    return [(s['after']['nei']-base,s['ci'],c['link']['label']) for c in real['links'] for s in c['strengths']
            if abs(s['eta']-eta)<1e-10 and s['status']=='measured']


def draw(fold,replication,sweep,output):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.7,'pdf.fonttype':42})
    fig,axs=plt.subplots(3,1,figsize=(3.75,6.35),gridspec_kw={'height_ratios':[1,1.08,1.29]})
    fig.subplots_adjust(left=.285,right=.965,top=.949,bottom=.074,hspace=.68)
    ax=axs[0]
    h=np.array([x['h'] for x in fold['points']])
    for i,(key,law,label,p) in enumerate([
        ('minimum_curvature','curvature_asymptotic','Curvature', '1/2'),
        ('barrier','barrier_asymptotic','Barrier','3/2'),
    ]):
        actual=np.array([x[key] for x in fold['points']])
        fitted=np.array([x[law] for x in fold['points']])
        scale=fitted[0]/h[0]**(1/2 if i==0 else 3/2)
        color=COLORS[i]
        ax.loglog(h,fitted/scale,color=color,alpha=.65,linestyle='--',linewidth=.8)
        ax.scatter(h,actual/scale,marker='o',s=12,facecolors=color if i==0 else 'none',
                   edgecolors='none' if i==0 else color,alpha=.65 if i==0 else .4,linewidths=0 if i==0 else .7,
                   label=label+rf' $\propto h^{{{p}}}$')
    ax.set_title('(a) Fold in the open square lattice',loc='left',fontsize=8,pad=4)
    ax.set_xlabel(r'Distance to fold $h=w_c-w$')
    ax.set_ylabel('Scaled curvature\nand barrier')
    ax.legend(loc='lower right',frameon=False,fontsize=7,handletextpad=.45)

    ax=axs[1]
    for case in sweep['links'][1:]+sweep['links'][:1]:
        base=sweep['before']['nei']
        xs=[100*p['eta'] for p in case['strengths'] if p['status']=='measured']
        ys=[100*(p['after']['nei']-base) for p in case['strengths'] if p['status']=='measured']
        first=case['link']['label']=='original highlighted link'
        color=COLORS[0] if first else '#a5b3be'
        ax.plot(xs,ys,alpha=.65,linewidth=1.1 if first else .67,color=color,zorder=3 if first else 2)
        if first:
            ax.scatter(xs,ys,s=16,facecolor=color,edgecolor='none',alpha=.65,zorder=4)
    ax.axhline(0,color='.4',alpha=.65,linewidth=.6)
    ax.set(xlabel=r'Shortest-path perturbation $\eta$ (%)',ylabel=r'$\Delta$NEI ($10^{-2}$)')
    ax.set_title('(b) 13 links in ENZYMES-g296',loc='left',fontsize=8,pad=4)

    ax=axs[2]
    ax.axvline(0,color='.4',alpha=.65,linewidth=.6)
    eta=.19516708396821178
    labels=[]
    for j,(family,label) in enumerate(zip(FAMILIES,LABELS)):
        graphs=[r for r in replication if r['graph']['family']==family]
        values=[r for g in graphs for r in lines_at(g,eta)]
        labels.append(f'{label} {len(values)}/{13 if family=="real" else len(graphs)}')
        if not values:
            continue
        jitter=np.linspace(-.18,.18,len(values)) if len(values)>1 else [0.]
        for q,(value,_,tag) in zip(jitter,values):
            highlighted=tag=='original highlighted link'
            color=COLORS[0] if family=='real' else COLORS[2]
            ax.scatter(100*value,j+q,s=17,facecolor=color if highlighted else 'none',
                       edgecolor='none' if highlighted else color,alpha=.65 if highlighted else .4,
                       linewidth=0 if highlighted else .8,zorder=3)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(6.5,-.5)
    ax.set_title(r'(c) Same perturbation $\eta=19.52\%$',loc='left',fontsize=8,pad=4)
    ax.set_xlabel(r'$\Delta$NEI ($10^{-2}$)')
    for ax in axs:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(output,dpi=320)
    plt.close(fig)


def read_lines(file):
    return [json.loads(x) for x in file.read_text(encoding='utf-8').splitlines()]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('fold',type=Path)
    parser.add_argument('replication',type=Path)
    parser.add_argument('sweep',type=Path)
    parser.add_argument('output',type=Path)
    p=parser.parse_args()
    draw(json.loads(p.fold.read_text(encoding='utf-8')),read_lines(p.replication),
         json.loads(p.sweep.read_text(encoding='utf-8')),p.output)
