import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import FixedLocator, StrMethodFormatter

P=Path(__file__).resolve().parent
def load(name):
    return [json.loads(line) for line in (P/f'pre_{name}.jsonl').read_text().splitlines() if line]
S=json.loads((P/'pre_summary.json').read_text())
upper=load('upper')
large=load('large_early')+load('large_750')+load('large_1000')
C,R,A='#27618d','#a34639','#53646c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.labelsize':8,'pdf.fonttype':42})
fig,ax=plt.subplots(2,1,figsize=(3.75,4.86))
fig.subplots_adjust(left=.19,right=.96,bottom=.10,top=.96,hspace=.52)
colors=[C,R]
for records,color,label,marker in [(upper,C,r'$n\leq200$','o'),(large,R,r'$n=250$–$1000$','s')]:
    points=[t for r in records for t in r['data']
            if r['lo']-t['k'] in (0,1,2,4,8) and t.get('gap',0)>0]
    ax[0].scatter([p['gap_pred'] for p in points],[p['gap'] for p in points],
        marker=marker,s=12,facecolors=to_rgba(color,.65),edgecolors='none',label=label)
lim=(3.5e-4,3000)
ax[0].plot(lim,lim,linestyle='--',color=A,alpha=.65,lw=.9,zorder=0)
ax[0].set(xscale='log',yscale='log',xlabel=r'Predicted stress gap $\lambda^2/(4\Gamma)$',
          ylabel='Measured stress gap',xlim=lim,ylim=lim)
ax[0].legend(frameon=False,fontsize=7,loc='upper left',borderpad=.3)
n,y=np.array([[r['n'],r['rho']] for r in S['cases']]).T
train=(n>=50)&(n<=200)
hold=n>=250
q=np.linspace(0,.021,350)
ax[1].plot(q,np.polyval(S['fit'],q),color=C,alpha=.65,lw=1.1,label='two size corrections')
ax[1].scatter(1/n[train],y[train],s=21,facecolors='none',edgecolors=to_rgba(C,.4),linewidths=.9,label='fit sizes')
ax[1].scatter(1/n[hold],y[hold],s=18,facecolors=to_rgba(R,.65),edgecolors='none',label='held-out sizes')
ax[1].set(xlabel=r'$1/n$',ylabel=r'Boundary $\hat{\rho}_c(n)$',xlim=(-.0003,.021),ylim=(.268,.286))
ax[1].xaxis.set_major_locator(FixedLocator([0,.005,.010,.015,.020]))
ax[1].xaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
ax[1].legend(frameon=False,fontsize=6.7,loc='upper right',borderpad=.25,labelspacing=.25)
for i, panel in enumerate(ax):
    panel.text(-.175,1.045,f'({chr(97+i)})',fontweight='bold',transform=panel.transAxes)
    panel.tick_params(width=.8,labelsize=7.5)
fig.savefig(P/'typec_rank_stack.png',dpi=300)
out=P.parent/'outputs'
out.mkdir(exist_ok=True)
fig.savefig(out/'typec-finite-size-scaling.pdf')
