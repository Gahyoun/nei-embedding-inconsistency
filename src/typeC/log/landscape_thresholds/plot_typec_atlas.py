from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FAMILIES=('real','ER','degree','degree+T','SBM','DC-SBM','RGG-MST')
LABELS=('Real','ER','Degree','Degree + T','SBM','DC-SBM','RGG–MST')


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]


def line(ax,result,color):
    rows=result['points']
    x=100*np.array([p['eta'] for p in rows])
    y=100*np.array([p['nei']-rows[0]['nei'] for p in rows])
    ci=100*np.asarray([p['delta_from_first_ci'] for p in rows])
    ax.fill_between(x,ci[:,0],ci[:,1],color=color,alpha=.12,linewidth=0)
    ax.plot(x,y,linewidth=1.05,color=color,alpha=.65)
    ax.scatter(x,y,facecolor=color,edgecolor='none',alpha=.65,s=15,zorder=3)
    ax.axhline(0,color='.4',linewidth=.65,alpha=.65)
    ax.set_ylabel(r'$\Delta$NEI ($10^{-2}$)')
    ax.set_xlabel(r'Shortest-path perturbation $\eta$ (%)')


def plot(zoom,matched,output,fold=None):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.7,'pdf.fonttype':42})
    fig,axs=plt.subplots(3,1,figsize=(3.75,6.3),gridspec_kw={'height_ratios':[1,1.35,1]})
    fig.subplots_adjust(left=.26,right=.95,top=.953,bottom=.075,hspace=.74)
    lattice=next(x for x in zoom if x['family']=='regular')
    rgg=next(x for x in zoom if x['family']=='RGG-MST')
    line(axs[0],lattice,'#315f9c')
    marker=next(x for x in lattice['points'] if x['w']==2.)
    axs[0].axvline(100*marker['eta'],alpha=.65,color='.45',linewidth=.8,linestyle=':')
    if fold:
        axs[0].axvline(100*fold['eta'],alpha=.65,color='#775582',linewidth=.8,linestyle='--')
    axs[0].set_title('(a) Open square lattice, $3\\times5$',fontsize=8,loc='left')
    guide='Dashed · fold\nDotted · path switch' if fold else 'Dotted · path switch'
    axs[0].text(.04,.88,guide,transform=axs[0].transAxes,fontsize=7,va='top')

    mid=axs[1]
    sample={p['family']:p for p in matched if p['cohort']=='ENZYMES-g296'}
    for j,name in enumerate(FAMILIES):
        r=sample[name]
        value=100*(r['after']['nei']-r['before']['nei'])
        lo,hi=100*np.asarray(r['ci'])
        color='#b4473b' if name=='real' else '#45586c'
        mid.hlines(j,lo,hi,color=color,alpha=.65,linewidth=.8)
        mid.scatter(value,j,s=19,facecolor=color if name=='real' else 'none',
                    edgecolor='none' if name=='real' else color,alpha=.65 if name=='real' else .4,
                    linewidth=0 if name=='real' else .8)
    mid.set_yticks(range(len(LABELS)),LABELS)
    mid.invert_yaxis()
    mid.axvline(0,alpha=.65,color='.4',linewidth=.65)
    mid.set_title('(b) ENZYMES-g296 and matched networks',fontsize=8,loc='left')
    mid.set_xlabel(r'$\Delta$NEI at $\eta=19.52\%$ ($10^{-2}$)')

    ax=axs[2]
    line(ax,rgg,'#16856f')
    event=rgg['crossing']
    if event:
        x=100*event['eta']
        ax.axvline(x,color='#775582',alpha=.65,linewidth=.8,linestyle='--')
    for p in rgg['points']:
        if p['w'] in rgg['kink_costs']:
            ax.axvline(100*p['eta'],alpha=.3,color='.5',linewidth=.65,linestyle=':')
    ax.set_title('(c) RGG–MST matched to ENZYMES-g295',fontsize=8,loc='left')
    ax.text(.04,.86,'Dashed · energy-rank crossing',transform=ax.transAxes,fontsize=7)
    for ax in axs:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(output,dpi=320)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('zoom',type=Path)
    parser.add_argument('matched',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--fold',type=Path)
    args=parser.parse_args()
    fold = json.loads(args.fold.read_text(encoding='utf-8')) if args.fold else None
    plot(json.loads(args.zoom.read_text(encoding='utf-8')),read_jsonl(args.matched),args.output,fold)
