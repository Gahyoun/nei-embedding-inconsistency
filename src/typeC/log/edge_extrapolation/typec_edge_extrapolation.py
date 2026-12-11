"""Held-out boundary-fold forecasts and exact pair-distance controls."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from typec_edge_holdout import baseline_predictions
from typec_wide_scaling_analysis import compare_models, fit, read_cases, unit_limit_model
from typec_wide_strip import Grid


def endpoint_response(width, length, row, cost):
    ell = length-1
    k = np.arange(1,length,dtype=float)
    rr = np.arange(width)
    vert = abs(rr[:,None]-rr)
    extra = abs(rr[:,None]-row)+abs(rr-row)-vert
    savings = np.maximum(ell-cost-2*(ell-k)-extra[...,None],0.)
    pairs = int(np.sum(np.count_nonzero(savings>0,axis=(0,1))*(length-k)))
    denominator = np.sum((length-k)*np.sum((k+vert[...,None])**2,axis=(0,1)))
    denominator += length*np.sum(vert**2)/2
    eta = np.sqrt(np.sum((length-k)*np.sum(savings**2,axis=(0,1)))/denominator)
    return pairs,float(eta)


def describe(case, fold, source):
    W,L = case['width'],case['length']
    w = fold['w']
    count, eta = endpoint_response(W,L,0,w)
    X = np.array(fold['positions']).reshape(W,L,2).mean(axis=0)
    X -= X.mean(axis=0)
    height = np.linalg.svd(X,compute_uv=False)[-1]/np.sqrt(L)
    if 'affected_pairs' in fold:
        assert count == fold['affected_pairs']
    np.testing.assert_allclose(eta,fold['eta'],atol=2e-14,rtol=1e-12)
    return dict(width=W,length=L,w=w,q=w/(L-1),source=source,eta=eta,
                effective_height=float(height),height_scaled=float(height/np.sqrt(L)),
                cost_saving_scaled=(L-1-w)/np.sqrt(L-1),affected_pairs=count,
                affected_fraction=count/(W*L*(W*L-1)/2),
                mode_fraction=fold['mode_columns']/L, overlap=fold.get('previous_mode_overlap'),
                shape_error=fold.get('previous_shape_error'), curvature=fold['curvature'],
                fold_residual=fold.get('fold_mode_residual'),kink_gap=fold.get('gap'))


def select_baseline(original, min_length=65, min_mode=.3):
    selected = []
    for case in original:
        if case['width'] not in (4,5,6) or case['placement']!='edge' or case['length']<min_length:
            continue
        f = next((f for f in case['folds'] if f['mode_columns']>=min_mode*case['length']),None)
        if f:
            selected.append(dict(case,folds=[f]))
    return selected


def model_table(cases):
    powers = (1.,.5,.4,.6)
    outputs = {str(p):compare_models(cases,'edge',65,.3,p) for p in powers}
    outputs['unit_limit']=unit_limit_model(cases)
    return outputs


def analyze(baseline_path, probes):
    baseline_bytes=baseline_path.read_bytes()
    baseline=select_baseline(json.loads(baseline_bytes)['cases'])
    cases=read_cases(probes)
    incomplete=set()
    for path in probes:
        for line in path.read_text(encoding='utf8').splitlines():
            raw=json.loads(line)
            if raw.get('outcome')=='stopped':
                incomplete.add((raw['width'],raw['length']))
    for W,L,c in [(4,22,19.18),(5,19,14.3),(6,24,22.2),(6,91,70.1)]:
        g = Grid(W,L,'edge')
        short=g.d-g.targets(c)
        count,eta=endpoint_response(W,L,0,c)
        assert count==np.count_nonzero(short)
        np.testing.assert_allclose(eta,np.linalg.norm(short)/np.linalg.norm(g.d),atol=2e-15,rtol=0)
    observations=[describe(r,r['folds'][0],'baseline') for r in baseline]
    heldout=[]
    for case in cases:
        W,L=case['width'],case['length']
        if not case['folds']:
            continue
        row=describe(case,case['folds'][0],'holdout')
        p=baseline_predictions(baseline,W,L)
        row.update(predictions=p, errors={k:v-row['q'] for k,v in p.items()})
        heldout.append(row)
    rows=observations+heldout
    models={
        g:{m:float(np.sqrt(np.mean([r['errors'][m]**2 for r in heldout if g=='all' or r['width']==int(g)])))
           for m in heldout[0]['predictions']} for g in ['all','4','5','6']
    }
    result=dict(baseline_sha256=sha256(baseline_bytes).hexdigest(),observations=rows,holdout_rmse=models,
                all_sizes_models=model_table([*baseline,*[r for r in cases if r['folds']]]),
                baseline_models=model_table(baseline),
                failures=[{'width':r['width'],'length':r['length']} for r in cases if not r['folds']
                          and (r['width'],r['length']) not in incomplete],
                incomplete=[dict(width=w,length=L) for w,L in sorted(incomplete)])
    return result, baseline


def figure(result, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, ScalarFormatter, NullLocator
    plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7})
    fig, axes = plt.subplots(3,1,figsize=(3.75,5.9),layout='constrained')
    colors={4:'#3071b5',5:'#dd7337',6:'#298778'}
    markers={4:'o',5:'s',6:'^'}
    for w in (4,5,6):
        c, marker = colors[w], markers[w]
        rows=sorted((r for r in result['observations'] if r['width']==w),key=lambda r:r['length'])
        a,b=[[r for r in rows if r['source']==p] for p in ('baseline','holdout')]
        x=np.array([r['length'] for r in rows]); xi=1/np.sqrt(x-1)
        m = fit([(r['length'],r['q']) for r in a],power=.5)
        y0,dy=m['coefficients']
        cut=1/np.sqrt(max(r['length'] for r in a)-1)
        axes[0].plot([cut,max(xi)],[y0+dy*cut,y0+dy*max(xi)],c=c,lw=.9,alpha=.65)
        axes[0].plot([min(xi),cut],[y0+dy*min(xi),y0+dy*cut],c=c,lw=.9,ls='--',alpha=.65)
        for i, (ax, label) in enumerate(zip(axes,['q','eta','height_scaled'])):
            def coords(group):
                return ([1/np.sqrt(r['length']-1) if i==0 else r['length'] for r in group],
                        [r[label]*(r['length']-1) if i==1 else r[label] for r in group])
            if i:
                xx, yy = coords(rows)
                ax.plot(xx,yy,c=c,lw=.9,alpha=.65)
            xx,yy=coords(a)
            ax.scatter(xx,yy,s=18,facecolors='none',edgecolors=c,linewidths=.75,marker=marker,alpha=.4)
            xx,yy=coords(b)
            ax.scatter(xx,yy,s=19,c=c,linewidths=0,marker=marker,alpha=.65,label=f'W = {w}')
    axes[0].set_title('(a) Frozen fit and new folds',loc='left')
    axes[0].set_xlabel(r'$(L-1)^{-1/2}$')
    axes[0].set_ylabel(r'$w_c/(L-1)$')
    axes[0].legend(loc='upper right',frameon=False,fontsize=6.6,handletextpad=.1,ncols=3,columnspacing=.25)
    axes[1].set_title('(b) Shortest-path perturbation at the fold',loc='left')
    axes[1].set_ylabel(r'$(L-1)\eta_c$')
    axes[2].set_title('(c) Transverse extent at the fold',loc='left')
    axes[2].set_ylabel(r'$h_{\mathrm{rms}}/\sqrt{L}$')
    axes[2].set_xlabel(r'Strip length $L$')
    max_l=max(r['length'] for r in result['observations'])
    for ax in axes[1:]:
        ax.set_xscale('log')
        ax.set_xlim(58,max_l*1.1)
        ax.xaxis.set_major_locator(FixedLocator([L for L in (65,129,257,513) if L<=max_l]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
    axes[1].tick_params(axis='x',labelbottom=False)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',lw=.4,alpha=.35)
    fig.savefig(path,dpi=240)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('result',type=Path)
    parser.add_argument('inputs',type=Path,nargs='+')
    parser.add_argument('--figure',type=Path)
    parser.add_argument('--snapshot',type=Path)
    a=parser.parse_args()
    results,baseline=analyze(a.baseline,a.inputs)
    a.result.write_text(json.dumps(results,allow_nan=False,separators=(',',':')),encoding='utf8')
    if a.snapshot:
        a.snapshot.write_text(json.dumps({'cases':baseline},separators=(',',':')),encoding='utf8')
    if a.figure:
        figure(results,a.figure)
