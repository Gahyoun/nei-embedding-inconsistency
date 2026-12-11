from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SERIES=(('mid-ends','Middle row ends','#315f9c','o'),
        ('edge-ends','Boundary row ends','#a4503a','s'),
        ('interior-span4','Interior, span 4','#188170','^'))


def plot(data,output):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.7,'pdf.fonttype':42})
    fig,axs=plt.subplots(3,1,figsize=(3.75,5.85),gridspec_kw={'height_ratios':[1.12,1,1]})
    fig.subplots_adjust(left=.205,right=.965,top=.952,bottom=.075,hspace=.56)
    ax=axs[0]
    for name,label,c,m in SERIES:
        cells=[x for x in data['cases'] if x['width']==3 and x['placement']==name and x['folds']]
        L=np.array([x['length'] for x in cells])
        w=np.array([x['folds'][0]['w'] for x in cells])
        ax.scatter([x['length'] for x in cells for s in x['folds'][1:]],
                   [s['w'] for x in cells for s in x['folds'][1:]],marker=m,s=10,
                   facecolors='none',edgecolors=c,alpha=.4,linewidths=.55)
        ax.plot(L,w,color=c,alpha=.65,linewidth=.7)
        ax.scatter(L,w,marker=m,s=19,facecolors=c,edgecolors='none',alpha=.65,label=label)
    ax.legend(loc='upper left',fontsize=7,frameon=False,handletextpad=.4)
    ax.set(xlabel='Strip length $L$',ylabel=r'Fold cost $w_c$')
    ax.set_title(r'(a) Open $3\times L$ strips',loc='left',fontsize=8,pad=4)

    ax=axs[1]
    for name,label,c,m in SERIES[:2]:
        cells=[x for x in data['cases'] if x['width']==3 and x['placement']==name and x['folds']]
        sizes=np.array([x['ell'] for x in cells])
        rho=np.array([x['folds'][0]['w']/x['ell'] for x in cells])
        if name=='mid-ends':
            model=np.polyfit(1/sizes[:-2],rho[:-2],1)
            z=np.linspace(.0,.25,80)
            ax.plot(z,np.polyval(model,z),color=c,alpha=.65,linewidth=.8,linestyle='--')
            ax.scatter(1/sizes[:-2],rho[:-2],marker=m,s=20,facecolors=c,edgecolors='none',alpha=.65,label=label)
            ax.scatter(1/sizes[-2:],rho[-2:],marker=m,s=26,facecolors='none',edgecolors=c,alpha=.4,linewidths=.8)
        else:
            ax.scatter(1/sizes,rho,marker=m,s=16,facecolors='none',edgecolors=c,alpha=.4,linewidths=.8,label=label)
    ax.set(xlabel=r'Inverse span $1/(L-1)$',ylabel=r'$w_c/(L-1)$',xlim=(-.004,.262))
    ax.set_title('(b) Largest detected fold at each size',loc='left',fontsize=8,pad=4)

    ax=axs[2]
    exact=data['metric_scaling']
    L=np.array([r['length'] for r in exact['points']])
    for col,style in zip(('mid','edge'),SERIES[:2]):
        _,_,c,m=style
        val=np.array([r[col] for r in exact['points']])
        ax.plot(1/L,100*val,linewidth=.75,color=c,alpha=.65)
        ax.scatter(1/L,100*val,s=17,marker=m,facecolors=c if col=='mid' else 'none',
                   edgecolors='none' if col=='mid' else c,alpha=.65 if col=='mid' else .4)
    ax.axhline(100*exact['end_to_end_limit'],alpha=.65,color='.45',linestyle='--',linewidth=.7)
    ax.set(xlabel=r'Inverse length $1/L$',ylabel=r'Metric change $\eta$ (%)')
    ax.set_title(r'(c) Exact metric change at cost ratio $0.65$',loc='left',fontsize=8,pad=4)
    for a in axs:
        a.spines[['top','right']].set_visible(False)
    fig.savefig(output,dpi=320)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    plot(json.loads(a.source.read_text(encoding='utf-8')),a.output)
