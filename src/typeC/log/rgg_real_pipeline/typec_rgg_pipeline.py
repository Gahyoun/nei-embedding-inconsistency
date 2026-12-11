"""Matched graph-metric interventions for geometric and empirical networks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from typec_atlas_models import FAMILIES, block_counts, edge_sample, record, switched, triangles
from typec_atlas_scan import cost_for_eta, pair_effect, solution
from typec_braess import add_distance, graph_for, metric
from typec_braess_landscape import local_spectrum


def geometric_graph(n, m, seed, family, attempts=3000):
    if not n-1 <= m <= n*(n-1)//2:
        raise ValueError('The edge budget cannot support this connected simple graph.')
    rng = np.random.default_rng(seed)
    i,j = np.triu_indices(n,1)
    for draw in range(1, attempts+1):
        xy = rng.random((n,2))
        lengths = pdist(xy)
        order = np.argsort(lengths)
        g = nx.empty_graph(n)
        if family == 'RGG-MST':
            tree = minimum_spanning_tree(squareform(lengths)).tocoo()
            g.add_edges_from(zip(tree.row.tolist(),tree.col.tolist()))
        for a in order:
            if g.number_of_edges() == m:
                break
            g.add_edge(int(i[a]),int(j[a]))
        if nx.is_connected(g):
            return g,xy.tolist(),draw
    raise RuntimeError(f'{family} exhausted its connectivity draws ({n=}, {m=}, {seed=})')


def suites(n, m, draws, master):
    for f,family in enumerate(('RGG-MST','RGG-radius-order')):
        for rep in range(1, draws+1):
            seed=int(np.random.SeedSequence([master,f,rep]).generate_state(1)[0])
            g,xy,used=geometric_graph(n,m,seed,family)
            yield dict(cohort='square',family=family,rep=rep,n=n,m=m,edges=list(g.edges),
                       coordinates=xy,draws_used=used,graph_seed=seed)


def real_controls(originals, draws, master):
    for original in originals:
        yield original
        g=graph_for(original)
        blocks=original['block_labels']
        ident=int.from_bytes(sha256(original['cohort'].encode()).digest()[:4],'little')
        for rep in range(1,draws+1):
            for z,family in enumerate(FAMILIES):
                seed=int(np.random.SeedSequence([master,ident,z,rep]).generate_state(1)[0])
                rng=np.random.default_rng(seed)
                coords=None
                if family=='RGG-MST':
                    null,coords,_=geometric_graph(len(g),g.number_of_edges(),seed,family)
                    method='Euclidean MST then shortest available pairs'
                elif family in ('ER','SBM'):
                    null,method=edge_sample(g,blocks if family=='SBM' else [0]*len(g),rng)
                else:
                    null,method=switched(g,rng,blocks=blocks if family=='DC-SBM' else None,
                                         preserve_triangles=family=='degree+T')
                if family=='SBM':
                    assert block_counts(g,blocks)==block_counts(null,blocks)
                if family=='degree+T':
                    assert triangles(g)==triangles(null)
                out=record(original['cohort'],family,null,blocks,method,g,rep)
                yield dict(out,coordinates=coords,graph_seed=seed)


def candidates(D, doses, score, mode, rng, cap):
    i,j=np.triu_indices(len(D),1)
    d=D[i,j]
    norm=np.linalg.norm(d)
    groups={}
    for hop in np.unique(d[d>1]):
        offsets=np.flatnonzero(d==hop)
        bins=[offsets] if mode=='geometry' else [offsets[score[offsets]==a] for a in (0,1)]
        pool=np.concatenate([rng.choice(b,len(b) if cap==0 else min(cap,len(b)),replace=False) for b in bins])
        entries=[]
        for k in pool:
            u,v=int(i[k]),int(j[k])
            effect=pair_effect(D,u,v)[i,j]
            reach=float(np.linalg.norm(np.maximum(effect-1,0))/norm)
            if reach+1e-12<doses[-1]:
                continue
            conditions=[]
            for eta in doses:
                w=cost_for_eta(effect,norm,eta,hop,reach)
                s=np.maximum(effect-w,0)
                conditions.append(dict(eta=eta,w=float(w),phi=float(np.mean(s>1e-10)),
                                       path_gain=float(np.sum(s)/np.sum(d))))
            entries.append(dict(u=u,v=v,hop=int(hop),score=float(score[k]),capacity=reach,conditions=conditions))
        groups[int(hop)] = entries
    return groups


def match_pair(groups, mode, phi_tol, min_span):
    best=None
    for entries in groups.values():
        if len(entries)<2:
            continue
        a=sorted(entries,key=lambda x:(x['score'],x['u'],x['v']))
        score=np.array([x['score'] for x in a])
        phi=np.array([[p['phi'] for p in x['conditions']] for x in a])
        overlap=np.max(abs(phi[:,None,:]-phi[None,:,:]),axis=2)
        spread=score[None,:]-score[:,None]
        valid=(overlap<=phi_tol+1e-12)&(spread>=min_span)
        for i,j in zip(*np.nonzero(valid)):
            key=(spread[i,j],-overlap[i,j]) if mode=='geometry' else (-overlap[i,j],min(a[i]['capacity'],a[j]['capacity']))
            if best is None or key>best[0]:
                best=key,a[i],a[j],float(overlap[i,j])
    return None if best is None else (best[1],best[2],best[3])


def spectrum(D, response, geometry):
    X,F,_,R,_,_=response
    i=int(np.argmin(F))
    if X.shape[-1] != 2 or np.linalg.matrix_rank(X[i]-X[i].mean(axis=0)) < 2 or np.min(pdist(X[i]))<1e-8:
        return None
    result=local_spectrum(D,X[i])
    result['representative']='best observed terminal'
    if geometry is not None:
        euclidean=pdist(geometry)
        result['scale_free_geometry_error']=float(np.linalg.norm(R[i]/np.linalg.norm(R[i])-euclidean/np.linalg.norm(euclidean)))
    return result


def analyze_graph(g, config):
    D=metric(graph_for(g))
    i,j=np.triu_indices(len(D),1)
    mode=config['contrast']
    if mode=='geometry':
        scores=pdist(g['coordinates'])
    else:
        blocks=np.array(g['block_labels'])
        scores=(blocks[i]!=blocks[j]).astype(int)
    ident=':'.join(str(g[x]) for x in ('cohort','family','rep'))
    stamp=int.from_bytes(sha256(ident.encode()).digest()[:4],'little')
    select_rng=np.random.default_rng(np.random.SeedSequence([config['design_seed'],stamp]))
    groups=candidates(D,config['doses'],scores,mode,select_rng,config['cap'])
    paired=match_pair(groups,mode,config['phi_tol'],config['min_span'] if mode=='geometry' else 1.)
    result=dict(graph=g,config=config,eligible={str(h):len(v) for h,v in groups.items()})
    if paired is None:
        reason='no_matched_pair' if any(groups.values()) else 'dose_unreachable'
        return dict(result,status=reason)
    low,high,gap=paired
    initial_rng=np.random.default_rng(np.random.SeedSequence([config['fit_seed'],stamp]))
    starts=initial_rng.random((config['restarts'],len(D),config['dim']))
    base,_=solution(D,starts)
    for link in (low,high):
        for point in link['conditions']:
            D1=add_distance(D,link['u'],link['v'],point['w'])
            np.testing.assert_allclose(np.linalg.norm((D-D1)[i,j])/np.linalg.norm(D[i,j]),point['eta'],atol=3e-12,rtol=0)
            stats,response=solution(D1,starts)
            stats['delta_nei']=stats['nei']-base['nei']
            point['response']=stats
            if config['diagnostics'] and point['eta']==config['doses'][-1]:
                point['spectrum']=spectrum(D1,response,g.get('coordinates'))
    maxgrad=max([base['relative_gradient']]+[p['response']['relative_gradient'] for link in (low,high) for p in link['conditions']])
    return dict(result,status='measured' if maxgrad<=1e-5 else 'nonstationary',base=base,links=[low,high],
                max_phi_gap=gap,largest_relative_gradient=maxgrad)


def write_rows(out, graphs, config, workers):
    with out.open('w',encoding='utf8') as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(analyze_graph,g,config) for g in graphs]
        for done in as_completed(tasks):
            r=done.result()
            stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
            stream.flush()
            g=r['graph']
            print(g['cohort'],g['family'],g['rep'],r['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=('rgg','real'),required=True)
    p.add_argument('--catalog',type=Path)
    p.add_argument('--cohorts',nargs='*')
    p.add_argument('--n',type=int,default=36)
    p.add_argument('--m',type=int,default=84)
    p.add_argument('--draws',type=int)
    p.add_argument('--doses',type=float,nargs='+',default=[.06,.12])
    p.add_argument('--phi-tol',type=float,default=.04)
    p.add_argument('--min-span',type=float,default=.08)
    p.add_argument('--cap',type=int,default=128)
    p.add_argument('--restarts',type=int,default=24)
    p.add_argument('--dim',type=int,default=2)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--design-seed',type=int,default=710175)
    p.add_argument('--fit-seed',type=int,default=742914)
    p.add_argument('--diagnostics',action='store_true')
    a=p.parse_args()
    doses=sorted(set(a.doses))
    if doses[0]<=0 or doses[-1]>=1 or a.restarts<2 or not 0<=a.phi_tol<=1 or a.cap<0:
        p.error('Doses must be in (0,1), with a valid tolerance, at least two starts and a nonnegative cap.')
    if a.mode=='rgg':
        graphs=suites(a.n,a.m,a.draws if a.draws is not None else 18,a.design_seed)
        contrast='geometry'
    else:
        if a.catalog is None:
            p.error('--catalog is required for real graphs.')
        source=json.loads(a.catalog.read_text(encoding='utf8'))
        originals=[g for g in source['graphs'] if g['family']=='real' and (not a.cohorts or g['cohort'] in a.cohorts)]
        if not originals:
            p.error('No real graphs match the cohort list.')
        graphs=real_controls(originals,a.draws if a.draws is not None else 0,a.design_seed)
        contrast='community'
    config=dict(contrast=contrast,doses=doses,phi_tol=a.phi_tol,min_span=a.min_span,cap=a.cap,
                restarts=a.restarts,dim=a.dim,design_seed=a.design_seed,fit_seed=a.fit_seed,diagnostics=a.diagnostics)
    write_rows(a.output,graphs,config,a.workers)
