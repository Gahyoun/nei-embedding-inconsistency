#!/usr/bin/env python3
"""쌍 단위 greedy navigation (node0, 2026-09-25) 의 요약과 기하 대비.

입력  data/nav_pair_summary.json (nav_pair/*_nav.npz 의 스칼라),
      Hessian-basin measure/data/nei-hess500-summary.csv (frame 84 = 88 - power 4, net<->stem),
      Hessian-basin measure/data/nei-landscape-scalars.csv (I, in_frame)
출력  data/nav_pair_analysis.json

nu_pair = I_nav / [2 f(1-f)]   (f = 쌍 평균 성공률)
  Hamming 거리가 평균 성공률이 허용하는 최대 (모든 쌍이 같은 f 일 때) 의 몇 할인가.
  평균 성공률의 운동학을 뺀 쌍 단위 기능 inconsistency. 0 이면 모든 경로의 결과가 지도와 무관.
"""
import csv, json, os
import numpy as np
from scipy.stats import spearmanr

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
D = os.path.join(R, '..', 'Hessian-basin measure', 'data')
nav = json.load(open(os.path.join(R, 'data', 'nav_pair_summary.json')))
hs = {x['stem']: x for x in csv.DictReader(open(os.path.join(D, 'nei-hess500-summary.csv')))}
ls = {x['name']: x for x in csv.DictReader(open(os.path.join(D, 'nei-landscape-scalars.csv')))}
rows = []
for stem, v in nav.items():
    h = hs.get(stem)
    if h is None:
        continue
    l = ls.get(h['net']) or ls.get(stem)
    if l is None or l.get('in_frame') != 'True':
        continue
    f = v['f_mean']
    rows.append(dict(net=h['net'], stem=stem, cat=h['cat'], N=v['N'], I=float(l['I']),
                     flip=v['flip'], I_nav=v['I_nav'], I_geo_P=v['I_geo_P'], f=f,
                     nu_pair=v['I_nav'] / (2 * f * (1 - f)) if 0 < f < 1 else None,
                     cv_ps=v['cv_ps']))
n = len(rows)
def rho(a, b):
    m = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    r = spearmanr(*zip(*m)); return dict(rho=float(r[0]), p=float(r[1]), n=len(m))
col = lambda k: [r[k] for r in rows]
q = lambda k: [float(x) for x in np.nanpercentile([r[k] for r in rows if r[k] is not None], [0, 25, 50, 75, 100])]
road = [r for r in rows if r['cat'] == 'Road']; non = [r for r in rows if r['cat'] != 'Road']
S = dict(n=n, n_road=len(road),
         flip_quartiles=q('flip'), nu_pair_quartiles=q('nu_pair'), I_nav_quartiles=q('I_nav'),
         flip_median_road=float(np.median([r['flip'] for r in road])),
         flip_median_nonroad=float(np.median([r['flip'] for r in non])),
         n_flip_zero=sum(r['flip'] == 0 for r in rows),
         rho_Inav_Igeo=rho(col('I_nav'), col('I_geo_P')),
         rho_nupair_Igeo=rho(col('nu_pair'), col('I_geo_P')),
         rho_flip_Igeo=rho(col('flip'), col('I_geo_P')),
         rho_nupair_f=rho(col('nu_pair'), col('f')),
         rho_Inav_f=rho(col('I_nav'), col('f')),
         rho_Igeo_I=rho(col('I_geo_P'), col('I')))
json.dump(dict(summary=S, networks=rows), open(os.path.join(R, 'data', 'nav_pair_analysis.json'), 'w'), indent=1)
print(json.dumps(S, indent=1))
