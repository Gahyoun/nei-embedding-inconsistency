#!/usr/bin/env python3
"""navigation 흔들림의 평균 효과 점검.

p_s 는 target n_t 개 x source N-1 개 쌍의 평균이라, 쌍 하나의 상대 요동인 sqrt(I) 와
바로 견주면 평균에 의한 축소가 섞인다. 종단 사이 변동을 target 하나 단위로 다시 재고
(q_t = target t 로 가는 source 의 성공 비율), target 사이 상관으로 얼마나 줄었는지 본다.

  cv_ps      CV[p_s]                       (기존 R_nav 의 분자)
  cv_target  target 별 CV[q_t] 의 평균       (평균을 한 단계 덜 한 값)
  vif_t      Var(p_s) / (sum_t Var(q_t) / n_t^2)   1 이면 target 사이 독립

입력  Hessian-basin measure/data/nav/*_nav.npz (ps_pair), nei-navigability-full.csv
출력  data/nav_averaging_check.json
"""
import csv, glob, json, os
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', '..', 'Hessian-basin measure', 'data')
rows = {x['net']: x for x in csv.DictReader(open(os.path.join(D, 'nei-navigability-full.csv')))
        if x['in_frame'] == 'True'}
files = {os.path.basename(f)[:-8]: f for f in glob.glob(os.path.join(D, 'nav', '*_nav.npz'))}
out = []
for net, x in rows.items():
    hit = None
    for k in (k for k in files if k.startswith(net.split('.')[0][:12])):
        d = np.load(files[k])
        if int(d['N']) == int(x['N']):
            hit = d; break
    if hit is None:
        continue
    PS = hit['ps_pair']; ps = PS.mean(1); M, nt = PS.shape
    if ps.mean() == 0:
        continue
    m0 = PS.mean(0); vt = PS.var(0)
    cvt = float(np.nanmean(np.where(m0 > 0, PS.std(0) / np.maximum(m0, 1e-300), np.nan)))
    out.append(dict(net=net, cat=x['cat'], N=int(hit['N']), n_t=int(nt),
                    sqrtI=float(x['sqrtI']), cv_ps=float(ps.std() / ps.mean()), cv_target=cvt,
                    vif_t=float(ps.var() / (vt.sum() / nt ** 2)) if vt.sum() > 0 else None))
a = np.array([[o['cv_ps'], o['cv_target'], o['sqrtI']] for o in out])
summ = dict(n=len(out),
            median_cv_ps=float(np.median(a[:, 0])), median_cv_target=float(np.nanmedian(a[:, 1])),
            median_cv_target_over_sqrtI=float(np.nanmedian(a[:, 1] / a[:, 2])),
            frac_cv_target_below_sqrtI=float(np.nanmean(a[:, 1] / a[:, 2] < 1)),
            median_cv_ps_over_sqrtI=float(np.median(a[:, 0] / a[:, 2])),
            vif_t_quartiles=[float(v) for v in np.nanpercentile(
                [o['vif_t'] for o in out if o['vif_t'] is not None], [0, 25, 50, 75, 100])])
json.dump(dict(summary=summ, networks=out), open(os.path.join(os.path.dirname(__file__), '..', 'data',
          'nav_averaging_check.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
