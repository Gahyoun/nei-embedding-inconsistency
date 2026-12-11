from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path

import numpy as np

from typec_atlas_refine import bootstrap
from typec_atlas_scan import cost_for_eta,pair_effect,solution
from typec_braess import add_distance,graph_for,metric


def run(graph,link,index,restarts):
    D=metric(graph_for(graph))
    d=D[np.triu_indices(len(D),1)]
    u,v=link['u'],link['v']
    strength=link['common_eta']
    D1=add_distance(D,u,v,cost_for_eta(pair_effect(D,u,v)[np.triu_indices(len(D),1)],
                                     np.linalg.norm(d),strength,link['hop'],link['eta_max']))
    starts=np.random.default_rng(10291+len(D)).random((restarts,len(D),2))
    before,a=solution(D,starts)
    after,b=solution(D1,starts)
    ci,bci=bootstrap(a[3],b[3],a[5],b[5],np.random.default_rng(1017+index))
    return dict(cohort=graph['cohort'],family=graph['family'],n=graph['n'],m=graph['m'],u=u,v=v,eta=strength,
                hop=link['hop'],affected=int(np.sum((D-D1)[np.triu_indices(len(D),1)]>1e-10)),
                before=before,after=after,ci=ci,best_hit_ci=bci,restarts=restarts)


def main(data,screen,output,restarts,workers):
    g=json.loads(data.read_text(encoding='utf-8'))['graphs']
    rows=[json.loads(line) for line in screen.read_text(encoding='utf-8').splitlines()]
    with ProcessPoolExecutor(max_workers=workers) as pool,output.open('w',encoding='utf-8') as f:
        select=[(g[r['index']],link,r['index']) for r in rows if r['cohort'] in ('eco-foodweb-baydry','ENZYMES-g296')
                for link in r['links'] if 'common_eta' in link]
        for fut in as_completed([pool.submit(run,a,b,i,restarts) for a,b,i in select]):
            row=fut.result()
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            f.flush()
            print(row['cohort'],row['family'],[round(x,6) for x in row['ci']],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('screen',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--restarts',type=int,default=96)
    ap.add_argument('--workers',type=int,default=4)
    p=ap.parse_args()
    main(p.data,p.screen,p.output,p.restarts,p.workers)
