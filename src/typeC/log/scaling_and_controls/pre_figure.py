import json,math
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
P=Path(__file__).resolve().parent
def lines(name):
    with (P/f'pre_{name}.jsonl').open() as f:
        return [json.loads(line) for line in f if line.strip()]
upper=lines('upper')
large=lines('large_early')+lines('large_750')+lines('large_1000')
cases=[]
points=[]
for rec in sorted(upper+large,key=lambda r:r['n']):
    n,lo,hi=rec['n'],rec['lo'],rec['hi']
    by={x['k']:x for x in rec['data']}
    a,b=by[lo],by[hi]
    get=lambda x: x.get('lambda2',x.get('lambda'))
    lam_a,lam_b=get(a),get(b)
    assert lam_a<0<lam_b and a['rank3_cert']>0
    rho=(a['rho']*lam_b-b['rho']*lam_a)/(lam_b-lam_a)
    cases.append(dict(n=n,lo=lo,hi=hi,rho=rho,bracket=[b['rho'],a['rho']],lambda_lo=lam_a,
        lambda_hi=lam_b,lambda3=a['rank3_cert'],gap=a['gap'],angle=a.get('angle')))
    for k,x in by.items():
        if 'gap_pred' not in x or x['gap']<=0 or x['rho']<=rho:
            continue
        assert x['rank3_cert']>0
        points.append(dict(n=n,k=k,j=lo-k,tau=x['rho']-rho,gap=x['gap'],pred=x['gap_pred'],
                           z2=x['rank3_sigma2'],z2_pred=x['amp2_pred'],rho=x['rho'],angle=x.get('angle')))
n,y=np.array([[r['n'],r['rho']] for r in cases]).T
train=(n>=50)&(n<=200)
hold=n>=250
fit=np.polyfit(1/n[train],y[train],2)
lin=np.polyfit(1/n[train],y[train],1)
hold2=float(np.max(abs(np.polyval(fit,1/n[hold])-y[hold])))
hold1=float(np.max(abs(np.polyval(lin,1/n[hold])-y[hold])))
sel=[t for t in points if t['j']<=1]
metrics=[]
for key,power,scale in [('gap',2,4),('z2',1,3)]:
    a=np.array([(t['tau'],t[key]/t['n']**scale) for t in sel if 50<=t['n']<=200])
    b=np.array([(t['tau'],t[key]/t['n']**scale) for t in sel if t['n']>=250])
    log_a=np.log(a)
    A=float(np.exp(np.mean(log_a[:,1]-power*log_a[:,0])))
    exponent=float(np.polyfit(log_a[:,0],log_a[:,1],1)[0])
    rel=np.abs(A*b[:,0]**power/b[:,1]-1)
    metrics.append(dict(key=key,coef=A,exp=exponent,median=float(np.median(rel)),maximum=float(max(rel)),
                        ntrain=len(a),nhold=len(b)))
regimes=[]
for ks in [{0},{1,2,3},{4,6,8},{12}]:
    a=[t for t in points if t['j'] in ks and t['n']<=200]
    errs=[abs(t['pred']/t['gap']-1) for t in a]
    err2=[abs(t['z2_pred']/t['z2']-1) for t in a]
    regimes.append(dict(indices=sorted(ks),count=len(a),median=float(np.median(errs)),max=max(errs),
                        amp_med=float(np.median(err2)),amp_max=max(err2)))
interior=large[-1]['interior']
assert len(interior)==6 and all(r['rank3_cert']>0 and r['grad3']<1e-7 for r in interior)
stats=dict(cases=cases,fit=list(fit),lin=list(lin),hold2=hold2,hold1=hold1,metrics=metrics,
           regimes=regimes,interior=interior,npoints=len(points),rho1000=float(np.polyval(fit,.001)))
with (P/'pre_summary.json').open('w') as f:
    json.dump(stats,f,indent=2)
print(metrics,regimes,hold2,hold1,len(points))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelsize':9})
fig,axs=plt.subplots(2,2,figsize=(7.0,5.35),layout='constrained')
C='#27618d'; R='#a34639'; A='#53646c'
ax=axs[0,0]
q=np.linspace(0,.022,500)
ax.plot(q,np.polyval(fit,q),color=C,lw=1.4,alpha=.65,label=r'fit, $50\leq n\leq200$')
ax.plot(q,np.polyval(lin,q),color=A,lw=1,alpha=.65,linestyle='--',label='linear correction')
ax.scatter(1/n[train],y[train],s=25,facecolors='none',edgecolors=to_rgba(C,.4),zorder=3)
ax.scatter(1/n[hold],y[hold],s=23,facecolors=to_rgba(R,.65),edgecolors='none',zorder=3,label=r'held out, $250$–$1000$')
ax.set(xlabel=r'$1/n$',ylabel=r'Interpolated boundary $\hat{\rho}_c(n)$',xlim=(-.0003,.022),ylim=(.267,.286))
ax.legend(frameon=False,fontsize=7,loc='lower left')
ax=axs[0,1]
for keep,color,marker,label in [(lambda s:s['n']<=200,C,'o',r'$n\leq 200$'),
                                 (lambda s:s['n']>=250,R,'s',r'$n=250$–$1000$')]:
    vals=[r for r in points if keep(r) and r['j'] in (0,1,2,4,8)]
    ax.scatter([t['pred'] for t in vals],[t['gap'] for t in vals],marker=marker,
               s=14,facecolors=to_rgba(color,.65),edgecolors='none',label=label)
xlo=min(t['gap'] for t in points)*.6
xhi=max(t['gap'] for t in points)*1.5
ax.plot([xlo,xhi],[xlo,xhi],color=A,lw=1,alpha=.65,linestyle='--')
ax.set(xscale='log',yscale='log',xlabel=r'Predicted gap $\lambda^2/(4\Gamma)$',
       ylabel=r'Measured $F(X_2)-F(X_3)$')
ax.legend(frameon=False,fontsize=7)
ax=axs[1,0]
for keep,color,marker in [(lambda s:50<=s['n']<=200,C,'o'),(lambda s:s['n']>=250,R,'s')]:
    vals=[t for t in sel if keep(t)]
    ax.scatter([t['tau'] for t in vals],[t['gap']/t['n']**4 for t in vals],s=17,facecolors=to_rgba(color,.65),edgecolors='none',marker=marker)
shown=[t['tau'] for t in sel if t['n']>=50]
t=np.geomspace(min(shown)*.8,max(shown)*1.2,150)
ax.plot(t,metrics[0]['coef']*t*t,color=A,lw=1,alpha=.65,linestyle='--',label=r'fixed exponent $2$')
ax.set(xscale='log',yscale='log',xlabel=r'$\rho-\hat{\rho}_c(n)$',ylabel=r'Gap divided by $n^4$')
ax.legend(frameon=False,fontsize=7)
ax=axs[1,1]
for rec,color in [(large[-2],C),(large[-1],R)]:
    vals=sorted([x for x in rec['data'] if 'angle' in x],key=lambda x:x['rho'])
    ax.scatter([x['rho'] for x in vals],[x['angle'] for x in vals],
               s=16,facecolors=to_rgba(color,.65),edgecolors='none',label=f"$n={rec['n']}$")
ax.axvline(cases[-1]['rho'],linewidth=1,linestyle='--',color=A,alpha=.65)
ax.set(xscale='log',xlabel=r'$\rho=L/(k+1)$',ylabel=r'Tail tilt $\alpha$ (degrees)',ylim=(-.3,11.5))
ax.xaxis.set_major_locator(FixedLocator([.3,.5,1,2,4]))
ax.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.legend(frameon=False,fontsize=7,loc='lower right')
for i,ax in enumerate(axs.flat):
    ax.text(-.15,1.04,f'({chr(97+i)})',fontweight='bold',transform=ax.transAxes)
fig.savefig(P/'pre_rank_scaling.png',dpi=220)
fig.savefig(P.parent/'outputs'/'typec-finite-size-scaling.pdf')
