"""Summarize detected folds and test sensitivity of inverse-length extrapolations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from typec_wide_strip import Grid


def read_cases(paths):
    aliases = {'mid-ends':'middle','edge-ends':'edge','interior-span4':'interior4'}
    cases = {}
    for path in paths:
        for line in path.read_text(encoding='utf8').splitlines():
            sample = json.loads(line)
            width, length, position = sample['width'], sample['length'], sample['placement']
            position = aliases.get(position, position)
            if position not in ('middle','edge','interior4'):
                continue
            key = width, length, position
            case = cases.setdefault(key, dict(width=width,length=length,placement=position,
                                              n=width*length,attempts=0,folds=[]))
            case['attempts'] += sample['attempts']
            for original in sample['folds']:
                f = dict(original)
                if not any(abs(f['w']-v['w'])<1e-5 and abs(f['stress']-v['stress'])<1e-3 for v in case['folds']):
                    f['q'] = f['w']/(length-1)
                    mode = np.asarray(f['mode']).reshape(width,length,2)
                    weight = np.sum(mode**2,axis=(0,2))
                    f['mode_columns'] = float(weight.sum()**2/(weight@weight))
                    f['mode_peak'] = int(np.argmax(weight))
                    f['record'] = path.name
                    case['folds'].append(f)
            case['folds'].sort(key=lambda f:-f['w'])
    return [cases[k] for k in sorted(cases)]


def series(cases, width, placement, mode_fraction=0.):
    return [(r['length'],f['q']) for r in cases if r['width']==width and r['placement']==placement
            and (f:=next((v for v in r['folds'] if v['mode_columns']>=mode_fraction*r['length']),None))]


def fit(points, degree=1, power=1.):
    if len(points)<degree+2:
        return None
    L,q = np.asarray(points).T
    X = np.polynomial.polynomial.polyvander((L-1)**(-power),degree)
    coeff = np.linalg.lstsq(X,q,rcond=None)[0]
    return dict(intercept=float(coeff[0]),coefficients=coeff.tolist(),power=power,n=len(L),
                lengths=L.astype(int).tolist(), rmse=float(np.sqrt(np.mean((X@coeff-q)**2))))


def compare_models(cases, placement, minimum, mode_fraction=0., power=1.):
    points = [(w,L,q) for w in range(4,7) for L,q in series(cases,w,placement,mode_fraction) if L>=minimum]
    if any(Counter(w for w,_,_ in points)[w]<3 for w in range(4,7)):
        return None
    W,L,y = np.asarray(points).T
    holdout_mask = np.zeros(len(y),dtype=bool)
    for w in range(4,7):
        ix = np.flatnonzero(W==w)
        holdout_mask[ix[np.argmax(L[ix])]] = True
    groups = W[:,None]==np.arange(4,7)
    slopes = groups*(L-1)[:,None]**(-power)
    result = {}
    for name, X in (('shared',np.column_stack([np.ones(len(y)),slopes])),
                    ('separate',np.column_stack([groups,slopes]))):
        b = np.linalg.lstsq(X,y,rcond=None)[0]
        trained = np.linalg.lstsq(X[~holdout_mask],y[~holdout_mask],rcond=None)[0]
        result[name] = dict(n=len(y),intercepts=b[:X.shape[1]-3].tolist(),
                            rmse=float(np.sqrt(np.mean((X@b-y)**2))),
                            holdout_rmse=float(np.sqrt(np.mean((X[holdout_mask]@trained-y[holdout_mask])**2))),
                            heldout=[[int(w),int(l),float(qq),float(p)] for w,l,qq,p in
                                     zip(W[holdout_mask],L[holdout_mask],y[holdout_mask],X[holdout_mask]@trained)])
    return result


def unit_limit_model(cases, minimum=65, mode_fraction=.3):
    rows = [(w,L,q) for w in (4,5,6) for L,q in series(cases,w,'edge',mode_fraction) if L>=minimum]
    if any(Counter(w for w,_,_ in rows)[w]<3 for w in (4,5,6)):
        return None
    W,L,q = np.asarray(rows).T
    groups = W[:,None] == np.arange(4,7)
    holdout = np.array([L[i]==max(L[W==w]) for i,w in enumerate(W)])
    X = np.column_stack([groups/np.sqrt(L-1)[:,None], groups/(L-1)[:,None]])
    b = np.linalg.lstsq(X, q-1, rcond=None)[0]
    train = np.linalg.lstsq(X[~holdout], q[~holdout]-1, rcond=None)[0]
    return dict(coefficients=b.tolist(),n=len(q),rmse=float(np.sqrt(np.mean((1+X@b-q)**2))),
                holdout_rmse=float(np.sqrt(np.mean((1+X[holdout]@train-q[holdout])**2))),
                heldout=[[int(w),int(l),float(y),float(p)] for w,l,y,p in
                         zip(W[holdout],L[holdout],q[holdout],1+X[holdout]@train)])


def distance_check(width,length,row,q=.7,w_local=3.5):
    # Exact row and column gap sums without constructing the embedding problem.
    k = np.arange(1,length,dtype=float)
    rr = np.arange(width)
    vert = abs(rr[:,None]-rr)
    extra = abs(rr[:,None]-row)+abs(rr-row)-vert
    denom = np.sum((length-k)*np.sum((k+vert[...,None])**2,axis=(0,1)))+length*np.sum(vert**2)/2
    end_s = np.maximum(2*k-(1+q)*(length-1)-extra[...,None],0)
    end_eta = np.sqrt(np.sum(end_s**2*(length-k))/denom)
    a,b = length//2-2,length//2+2
    # A horizontal savings of 4 occurs for i <= a and j >= b.
    # A savings of 2 occurs when one endpoint is one step inside [a,b].
    count = [(a+1)*(length-b), a+1+length-b]
    loc_s = np.maximum(np.array([4,2])-w_local-extra[...,None],0)
    loc_eta = np.sqrt(np.sum(loc_s**2*count)/denom)
    C = np.sqrt(3*np.sum(np.maximum(4-w_local-extra,0)**2))/width
    return dict(width=width,length=length,row=row,q=q,w_local=w_local,end_eta=end_eta,
                end_limit=(1-q)**2/2, local_eta=loc_eta, length_local_eta=length*loc_eta,
                local_limit=C)


def summarize(cases):
    fits = {p:{str(w):{str(c): {label:fit([(L,q) for L,q in series(cases,w,p) if L>=c],degree,power)
                               for label,degree,power in (('1',1,1.),('2',2,1.),('sqrt',1,.5))}
                      for c in (25,33,49,65,81)}
                      for w in (3,4,5,6)} for p in ('middle','edge')}
    comparisons = {p:{str(c):compare_models(cases,p,c) for c in (33,49,65,81)} for p in ('middle','edge')}
    mode_series = {p:{str(w):{str(t):series(cases,w,p,t) for t in (.2,.3,.4)}
                      for w in (3,4,5,6)} for p in ('middle','edge')}
    edge_extended = {str(t):{str(c):compare_models(cases,'edge',c,t) for c in (49,65,81)}
                     for t in (.2,.3,.4)}
    edge_half_power = {str(t):{str(c):compare_models(cases,'edge',c,t,.5) for c in (49,65,81)}
                       for t in (.2,.3,.4)}
    controls=[distance_check(w,L,r) for w in (3,4,5,6) for L in (65,129,257,513,1025,2049,8193,32769)
              for r in (0,w//2)]
    for w in (4,5,6):
        for L in (18,19):
            for p,r in [('edge',0),('middle',w//2),('interior4',w//2)]:
                g=Grid(w,L,p)
                for q,local_cost in ((.3,.75),(.7,1.5),(.92,3.5)):
                    cost=local_cost if p=='interior4' else q*(L-1)
                    direct=np.linalg.norm(g.d-g.targets(cost))/np.linalg.norm(g.d)
                    summed=distance_check(w,L,r,q,local_cost)['local_eta' if p=='interior4' else 'end_eta']
                    np.testing.assert_allclose(direct,summed,atol=2e-15,rtol=0)
    return dict(cases=cases,fits=fits,comparisons=comparisons,mode_series=mode_series,
                edge_extended_comparisons=edge_extended,edge_half_power_comparisons=edge_half_power,
                edge_unit_limit_model=unit_limit_model(cases),distance_controls=controls)


def verify_folds(cases):
    """Rebuild the projected equations with pair forces and scalar derivatives."""
    worst = dict(gradient=0., hessian_mode=0., a=0., b=0., stress_relative=0.)
    checked = 0
    for row in cases:
        P = Grid(row['width'],row['length'],row['placement'])
        i,j = P.i,P.j
        for f in row['folds']:
            X, v = np.asarray(f['positions']), np.asarray(f['mode'])
            M, z = X[i]-X[j], v[i]-v[j]
            r = np.linalg.norm(M,axis=1)
            u = M/r[:,None]
            d = P.targets(f['w'])
            np.testing.assert_allclose(np.linalg.norm(v),1,atol=1e-10,rtol=0)
            along = np.sum(z*u,axis=1)
            orthogonal = z-along[:,None]*u
            grad = 2*(r-d)[:,None]*u
            Hv = 2*(z-(d/r)[:,None]*orthogonal)
            force = np.zeros_like(X)
            mode_force = np.zeros_like(X)
            for a,b,sign in ((i,j,1),(j,i,-1)):
                np.add.at(force,a,sign*grad)
                np.add.at(mode_force,a,sign*Hv)
            dv = -2*(P.s>f['w'])@along
            cubic = np.sum(6*d/r**2*along*np.sum(orthogonal*orthogonal,axis=1))
            out = dict(gradient=np.max(abs(force)), hessian_mode=np.max(abs(mode_force)),
                       a=min(abs(dv-f['a']),abs(dv+f['a'])), b=min(abs(cubic-f['b']),abs(cubic+f['b'])),
                       stress_relative=abs(np.sum((r-d)**2)-f['stress'])/max(1.,f['stress']))
            assert out['gradient']<2e-6 and out['hessian_mode']<2e-6, (row['width'],row['length'],out)
            assert out['a']<1e-6 and out['b']<1e-6 and out['stress_relative']<1e-11
            assert f['curvature'][1]>1e-5 and abs(f['curvature'][0])<2e-6
            if 'branch_curvature' in f:
                assert f['branch_curvature'][0]>0>f['branch_curvature'][1]
            else:
                assert all(v['stable']>0>v['saddle'] for v in f['branch_verification'])
            worst = {k:float(max(v,out[k])) for k,v in worst.items()}
            checked += 1
    return dict(count=checked,maximum_errors=worst)


def plot(result, path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,
                         'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42})
    fig, axes = plt.subplots(4,1,figsize=(3.75,8.3),layout='constrained')
    colors={3:'#646e79',4:'#3071b5',5:'#dd7337',6:'#298778'}
    marks={3:'d',4:'o',5:'s',6:'^'}
    for i,(ax,p) in enumerate(zip(axes,('middle','edge','interior4'))):
        for w in range(3,7):
            rows = [r for r in result['cases'] if r['width']==w and r['placement']==p and r['folds']]
            if not rows:
                continue
            X=[r['length'] for r in rows]
            qty='w' if i==2 else 'q'
            y=[r['folds'][0][qty] for r in rows]
            color=colors[w]
            ax.plot(X,y,c=color,alpha=.65,lw=.9)
            ax.scatter(X,y,s=17,marker=marks[w],c=color,alpha=.65,linewidths=0,zorder=3,label=f'W = {w}')
            ax.scatter([r['length'] for r in rows for f in r['folds'][1:]],
                       [f[qty] for r in rows for f in r['folds'][1:]],s=12,marker=marks[w],
                       facecolors='none',edgecolors=color,alpha=.4,linewidths=.63,zorder=2)
        ax.set_title(f'({chr(97+i)}) '+['Middle-row end link','Boundary-row end link','Middle-row 4-hop link'][i],loc='left')
        ax.set_ylabel(r'$w_c$' if i==2 else r'$w_c/(L-1)$')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',lw=.4,alpha=.35)
        if i==2:
            ax.axhline(4,color='#777777',lw=.75,ls=':',alpha=.65)
        ax.set_xscale('log')
    axes[0].legend(frameon=False,loc='lower right',ncols=2,fontsize=6.7,handletextpad=.2,columnspacing=.5)
    axes[2].set_xlabel(r'Strip length $L$')
    from matplotlib.ticker import FixedLocator, ScalarFormatter, NullLocator
    max_l=max(r['length'] for r in result['cases'])
    limits = (4.7,max_l*1.09)
    for ax in axes[:3]:
        ax.set_xlim(*limits)
        ax.xaxis.set_major_locator(FixedLocator([l for l in (9,17,33,65,129,257) if l<=max_l]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis='x',labelbottom=ax is axes[2])
    ax = axes[3]
    ax.set_title('(d) Boundary fold with extended mode',loc='left')
    ax.set_xlabel(r'$(L-1)^{-1/2}$')
    ax.set_ylabel(r'$q_c$')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',lw=.4,alpha=.35)
    for w in (4,5,6):
        points = [(L,q) for L,q in series(result['cases'],w,'edge',.30) if L>=65]
        model = fit(points,power=.5)
        if model is None:
            continue
        L, y = np.array(points).T
        x = 1/np.sqrt(L-1)
        beta, slope = model['coefficients']
        for xs,ls in [(np.linspace(0,min(x)),':'),(np.linspace(min(x),max(x)),'-')]:
            ax.plot(xs,beta+slope*xs,c=colors[w],alpha=.65,lw=.9,ls=ls)
        ax.scatter(x,y,s=17,marker=marks[w],c=colors[w],alpha=.65,linewidths=0,zorder=3)
    ax.axhline(1,color='#777777',lw=.65,ls=':',alpha=.65)
    ax.set_xlim(-.002,.133)
    fig.savefig(path,dpi=240)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('sources',type=Path,nargs='+')
    parser.add_argument('--figure',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    result=summarize(read_cases(args.sources))
    if args.verify:
        result['verification']=verify_folds(result['cases'])
    args.output.write_text(json.dumps(result,allow_nan=False,separators=(',',':')),encoding='utf8')
    if args.figure:
        plot(result,args.figure)
