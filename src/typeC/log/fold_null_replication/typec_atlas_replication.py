from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from typec_atlas_models import FAMILIES,edge_sample,geometric,record,switched
from typec_atlas_refine import bootstrap
from typec_atlas_scan import cost_for_eta,make_plan,pair_effect,solution
from typec_braess import add_distance,graph_for,metric


NAME='ENZYMES-g296'
STRENGTHS=(.12,.19516708396821178)


def draw(original,family,rep):
    g=graph_for(original)
    blocks=original['block_labels']
    seed=210528+100*rep+FAMILIES.index(family)
    rng=np.random.default_rng(seed)
    if family in ('ER','SBM'):
        new,description=edge_sample(g,blocks if family=='SBM' else [0]*len(g),rng,attempts=300)
    elif family=='RGG-MST':
        new,description=geometric(len(g),g.number_of_edges(),rng)
    else:
        new,description=switched(g,rng,blocks=blocks if family=='DC-SBM' else None,preserve_triangles=family=='degree+T')
    return record(NAME,family,new,blocks,description,g,rep)


def real_links(D,reference):
    rows=[dict(reference,label='original highlighted link')]
    rng=np.random.default_rng(45232)
    i,j=np.triu_indices(len(D),1)
    d=D[i,j]
    cutoff=np.quantile(d[d>1],.8,method='higher')
    possible=np.flatnonzero((d>=cutoff)&((i!=reference['u'])|(j!=reference['v'])))
    for idx in rng.choice(possible,size=min(128,len(possible)),replace=False):
        u,v=int(i[idx]),int(j[idx])
        capacity=float(np.linalg.norm(np.maximum(pair_effect(D,u,v)[i,j]-1,0))/np.linalg.norm(d))
        if capacity < STRENGTHS[0]:
            continue
        rows.append(dict(u=u,v=v,hop=float(D[u,v]),eta_max=capacity,label=f'additional link {len(rows)}'))
        if len(rows)==13:
            break
    return rows


def evaluate(g,reference,restarts):
    family,rep=g['family'],g['rep']
    rng=np.random.default_rng(901286+rep+300*(FAMILIES.index(family) if family in FAMILIES else 6))
    D=metric(graph_for(g))
    i,j=np.triu_indices(len(D),1)
    d=D[i,j]
    norm=np.linalg.norm(d)
    if family=='real':
        selected=real_links(D,reference)
    else:
        candidates=make_plan(g,641673+50*rep+FAMILIES.index(family))['links']
        selected=[dict(next((x for x in candidates if x['band']=='long'),candidates[0]),label='max-capacity sampled long link')]
    starts=np.random.default_rng(951136).random((restarts,len(D),2))
    baseline,before=solution(D,starts)
    results=[]
    for link in selected:
        u,v=link['u'],link['v']
        effect=pair_effect(D,u,v)[i,j]
        strengths=[]
        for eta in STRENGTHS:
            if link['eta_max']+1e-12<eta:
                strengths.append(dict(eta=eta,status='unreachable'))
                continue
            w=cost_for_eta(effect,norm,eta,link['hop'],link['eta_max'])
            D1=add_distance(D,u,v,w)
            s=(D-D1)[i,j]
            np.testing.assert_allclose(np.linalg.norm(s)/norm,eta,atol=3e-12,rtol=0)
            end,after=solution(D1,starts)
            ci,pci=bootstrap(before[3],after[3],before[5],after[5],rng)
            strengths.append(dict(eta=eta,w=w,status='measured',after=end,ci=ci,best_hit_ci=pci,
                                  affected=int(np.sum(s>1e-10)),path_gain=float(s.sum()/d.sum())))
        results.append(dict(link={k:link[k] for k in ('u','v','hop','eta_max','label')},strengths=strengths))
    return dict(graph=g,restarts=restarts,before=baseline,links=results)


def execute(catalog,screen,output,reps,restarts,workers):
    original=next(g for g in catalog['graphs'] if g['cohort']==NAME and g['family']=='real')
    reference=next(link for g in screen if g['cohort']==NAME and g['family']=='real' for link in g['links'] if 'common_eta' in link)
    plans=[(family,rep) for family in FAMILIES for rep in range(1,reps+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool,output.open('w',encoding='utf-8') as f:
        futures=[pool.submit(draw_evaluate,original,reference,a,b,restarts) for a,b in plans]
        futures.append(pool.submit(evaluate,original,reference,restarts))
        for job in as_completed(futures):
            r=job.result()
            f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
            f.flush()
            first=r['links'][0]['strengths']
            print(r['graph']['family'],r['graph']['rep'],[(p['eta'],round(p['after']['nei']-r['before']['nei'],5)
                                                            if p['status']=='measured' else p['status']) for p in first],flush=True)


def draw_evaluate(original,reference,family,rep,restarts):
    return evaluate(draw(original,family,rep),reference,restarts)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('catalog',type=Path)
    ap.add_argument('screen',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--draws',type=int,default=8)
    ap.add_argument('--restarts',type=int,default=80)
    ap.add_argument('--workers',type=int,default=7)
    p=ap.parse_args()
    execute(json.loads(p.catalog.read_text(encoding='utf-8')),
            [json.loads(s) for s in p.screen.read_text(encoding='utf-8').splitlines()],p.output,p.draws,p.restarts,p.workers)
