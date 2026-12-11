import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from typec_atlas_refine import bootstrap
from typec_atlas_scan import solution
from typec_braess import add_distance,graph_for,metric


def validate(graph,record):
    D=metric(graph_for(graph))
    starts=np.random.default_rng(61023+record['index']).random((96,len(D),2))
    base,a=solution(D,starts)
    comparisons=[]
    for l,link in enumerate(record['links']):
        D1=add_distance(D,link['u'],link['v'],1.)
        after,b=solution(D1,starts)
        c,p=bootstrap(a[3],b[3],a[5],b[5],np.random.default_rng(33022+2*record['index']+l))
        comparisons.append(dict(band=link['band'],u=link['u'],v=link['v'],hop=link['hop'],eta=link['eta_max'],
                                nei_after=after['nei'],best_hit_after=after['best_hit'],ci=c,best_hit_ci=p))
    return dict(cohort=graph['cohort'],n=graph['n'],m=graph['m'],restarts=len(starts),
                before=base,links=comparisons)


def run(catalog,scan):
    g=catalog['graphs']
    cases=sorted((x for x in scan if x['family']=='regular'),key=lambda r:r['index'])
    with ProcessPoolExecutor(max_workers=5) as pool:
        tasks=[pool.submit(validate,g[r['index']],r) for r in cases]
        return [f.result() for f in tasks]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('catalog',type=Path)
    parser.add_argument('scan',type=Path)
    parser.add_argument('output',type=Path)
    arg=parser.parse_args()
    g=json.loads(arg.catalog.read_text(encoding='utf-8'))
    s=[json.loads(x) for x in arg.scan.read_text(encoding='utf-8').splitlines()]
    arg.output.write_text(json.dumps(run(g,s),ensure_ascii=False,indent=2),encoding='utf-8')
