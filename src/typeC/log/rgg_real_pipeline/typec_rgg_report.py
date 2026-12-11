"""Summarize RGG contrasts with a stratified bootstrap over whole graphs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FAMILIES=('RGG-MST','RGG-radius-order')


def load(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]


def key(row):
    return row['graph']['family'],row['graph']['rep']


def one_sample(rows, fit_tag):
    kept=[]
    for r in rows:
        if r['status']!='measured':
            continue
        near,far=r['links']
        assert near['hop']==far['hop'] and r['max_phi_gap']<=r['config']['phi_tol']+1e-12
        formatted=[]
        for left,right in zip(near['conditions'],far['conditions'],strict=True):
            assert left['eta']==right['eta']
            L,R=left['response'],right['response']
            diff=R['nei']-L['nei']
            between=R['between']-L['between']; within=R['within']-L['within']
            np.testing.assert_allclose(diff,between+within,atol=2e-14,rtol=0)
            formatted.append(dict(eta=left['eta'],near=L['delta_nei'],far=R['delta_nei'],difference=diff,
                                  between=between,within=within,phi_gap=abs(left['phi']-right['phi'])))
        kept.append(dict(family=r['graph']['family'],rep=r['graph']['rep'],hop=near['hop'],
                         span=far['score']-near['score'],near_length=near['score'],far_length=far['score'],
                         fit=fit_tag,max_phi_gap=r['max_phi_gap'],doses=formatted))
    return sorted(kept,key=lambda r:(r['family'],r['rep']))


def summaries(rows, draws=20000):
    rng=np.random.default_rng(184863)
    dose_count=len(rows[0]['doses'])
    by_family=[[r for r in rows if r['family']==f] for f in FAMILIES]
    out=[]
    for j in range(dose_count):
        vectors=[np.array([[r['doses'][j][k] for k in ('near','far','difference','between','within')]
                          for r in group]) for group in by_family]
        if any(not len(v) for v in vectors):
            raise ValueError('Each generation protocol must have at least one matched graph.')
        boot=[a[rng.integers(len(a),size=(draws,len(a)))].mean(axis=1) for a in vectors]
        means=[a.mean(axis=0) for a in vectors]
        for family,data,pred,mean in zip((*FAMILIES,'pooled'),(*vectors,np.concatenate(vectors)),
                                         (*boot,np.mean(boot,axis=0)),(*means,np.mean(means,axis=0))):
            ci=np.quantile(pred,[.025,.975],axis=0)
            row=dict(family=family,eta=rows[0]['doses'][j]['eta'],n=len(data),positive=int((data[:,2]>0).sum()))
            for k,index in zip(('near','far','difference','between','within'),range(5)):
                row[k]=dict(mean=float(mean[index]),ci=ci[:,index].tolist())
            out.append(row)
    return out


def report(initial, confirm, smoke):
    init=load(initial); checked=load(confirm)
    assert len(init)==len(checked)
    primary=one_sample(checked,'64'); replicate=one_sample(init,'24')
    for a,b in zip(sorted(init,key=key),sorted(checked,key=key),strict=True):
        assert key(a)==key(b) and a['graph']==b['graph']
        if 'links' in a and 'links' in b:
            for x,y in zip(a['links'],b['links'],strict=True):
                assert (x['u'],x['v'],x['hop'])==(y['u'],y['v'],y['hop'])
                assert [(p['w'],p['eta'],p['phi']) for p in x['conditions']]==[(p['w'],p['eta'],p['phi']) for p in y['conditions']]
    config=checked[0]['config']
    result=dict(config=config,graph_shape=[checked[0]['graph'][k] for k in ('n','m')],
                attempted={f:sum(r['graph']['family']==f for r in checked) for f in FAMILIES},
                screen=summaries(replicate),confirm=summaries(primary),primary_rows=primary,screen_rows=replicate,
                median_span=float(np.median([r['span'] for r in primary])),
                max_phi_gap=max(r['max_phi_gap'] for r in primary),
                generator_draws={f:max(r['graph']['draws_used'] for r in checked if r['graph']['family']==f) for f in FAMILIES})
    result['smoke']=[dict(cohort=r['graph']['cohort'],status=r['status'],
                          n=r['graph']['n'],m=r['graph']['m'],eligible=sum(r['eligible'].values()))
                     for r in sorted(load(smoke),key=lambda r:r['graph']['cohort'])]
    return result


def figure(result, path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7})
    colors={'RGG-MST':'#276ca5','RGG-radius-order':'#b76340','pooled':'#283346'}
    labels={'RGG-MST':'MST + short edges','RGG-radius-order':'Radius-order','pooled':'Pooled'}
    fig,(a,b)=plt.subplots(2,1,figsize=(3.75,4.65),layout='constrained')
    ticks=[]
    first=0
    for f in FAMILIES:
        data=[r for r in result['primary_rows'] if r['family']==f]
        for j,r in enumerate(sorted(data,key=lambda t:t['span'])):
            ypos=first+j
            a.hlines(ypos,r['near_length'],r['far_length'],color=colors[f],linewidth=.65,alpha=.65)
            a.scatter(r['near_length'],ypos,s=10,facecolor='none',edgecolor=colors[f],alpha=.4,linewidth=.7)
            a.scatter(r['far_length'],ypos,s=10,color=colors[f],alpha=.65,linewidth=0)
        ticks.append(first+(len(data)-1)/2)
        first+=len(data)+3
    a.set_yticks(ticks,[labels[f] for f in FAMILIES])
    a.set_title('(a) Matched links within each graph',loc='left')
    a.set_xlabel('Geometric endpoint distance')
    for j,f in enumerate((*FAMILIES,'pooled')):
        rows=[r for r in result['confirm'] if r['family']==f]
        x=np.array([r['eta']*100 for r in rows])+(j-1)*.22
        y=np.array([r['difference']['mean'] for r in rows])
        ci=np.array([r['difference']['ci'] for r in rows])
        b.plot(x,y,c=colors[f],alpha=.65,lw=.9)
        b.vlines(x,ci[:,0],ci[:,1],color=colors[f],alpha=.65,lw=1)
        b.scatter(x,y,color=colors[f],s=21,alpha=.65,linewidth=0,label=labels[f])
    b.axhline(0,c='#667085',alpha=.65,lw=.7,ls=':')
    b.set_xticks(sorted({r['eta']*100 for r in result['confirm']}))
    b.set_xlabel(r'Matched distance perturbation $\eta$ (%)')
    b.set_ylabel(r'NEI difference, far $-$ near')
    b.set_title('(b) Differences across independent graphs',loc='left')
    b.legend(loc='best',frameon=False,fontsize=6.4)
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(path,dpi=240)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('screen',type=Path)
    p.add_argument('confirm',type=Path)
    p.add_argument('smoke',type=Path)
    p.add_argument('summary',type=Path)
    p.add_argument('--figure',type=Path)
    a=p.parse_args()
    result=report(a.screen,a.confirm,a.smoke)
    a.summary.write_text(json.dumps(result,allow_nan=False,separators=(',',':')),encoding='utf8')
    if a.figure:
        figure(result,a.figure)
    for r in result['confirm']:
        print(r['family'],r['eta'],r['n'],r['positive'],r['difference'],r['between'],r['within'])
