"""endpoint_audit_summary.py -- summary of endpoint_audit.json against the two earlier records of the same 196 cells
(survey_p2 = 'old', rerun_sizes = 'new'). Output endpoint_audit_summary.json."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.join(HERE, '..', 'NEI-typeC-p1p5-review-2026-11-27')
p0 = {**json.load(open(os.path.join(R0, 'survey_p2.json'))), **json.load(open(os.path.join(R0, 'restarts_p2p5.json')))['survey']}
gs = json.load(open(os.path.join(HERE, 'rerun_sizes.json')))
A = json.load(open(os.path.join(HERE, 'endpoint_audit.json')))
HTOL = -1e-8
rows = []
for key, c in A.items():
    E = [e for e in c['new']['endpoints'] if e['valid']]
    share = np.mean([e['at_gs'] for e in E])
    off = [e for e in E if not e['at_gs']]
    rows.append(dict(key=key, M=len(E), share=float(share), share_old=p0[key]['share_gs'], share_new=gs[key]['share_gs'],
                     dF_old=c['new']['F_min'] - p0[key]['F_min'], dF_new=c['new']['F_min'] - gs[key]['F_min'],
                     saddles=sum(e['hmin'] is not None and e['hmin'] < HTOL for e in E),
                     saddles_off_gs=sum(e['hmin'] is not None and e['hmin'] < HTOL for e in off),
                     ratio_lt1=sum(e['ratio'] < 1 for e in E), ratio_min=min(e['ratio'] for e in E),
                     s2s1_min=min(e['s2s1'] for e in E), hmin_min=min(e['hmin'] for e in E if e['hmin'] is not None),
                     hmin_off_gs=[e['hmin'] for e in off], gmax_max=max(e['gmax'] for e in E)))
r = lambda f: [x for x in rows if f(x)]
eq = lambda a, b: abs(a - b) < 1e-9
out = dict(cells=len(rows), endpoints=sum(x['M'] for x in rows),
           saddles_total=sum(x['saddles'] for x in rows), ratio_lt1_total=sum(x['ratio_lt1'] for x in rows),
           ratio_min=min(x['ratio_min'] for x in rows), s2s1_min=min(x['s2s1_min'] for x in rows),
           hmin_min=min(x['hmin_min'] for x in rows), gmax_max=max(x['gmax_max'] for x in rows),
           max_abs_dF_vs_new=max(abs(x['dF_new']) for x in rows), max_abs_dF_vs_old=max(abs(x['dF_old']) for x in rows),
           share_matches_new=len(r(lambda x: eq(x['share'], x['share_new']))), share_matches_old=len(r(lambda x: eq(x['share'], x['share_old']))),
           share1=len(r(lambda x: x['share'] == 1)), share1_new=len(r(lambda x: x['share_new'] == 1)), share1_old=len(r(lambda x: x['share_old'] == 1)),
           off_gs_endpoints=sum(len(x['hmin_off_gs']) for x in rows),
           off_gs_min_hmin=min([h for x in rows for h in x['hmin_off_gs'] if h is not None], default=None),
           mismatches=[{a: x[a] for a in ('key', 'share', 'share_old', 'share_new')} for x in r(lambda x: not eq(x['share'], x['share_new']))][:20])
print(json.dumps(out, indent=1))
json.dump(dict(summary=out, cells=rows), open(os.path.join(HERE, 'endpoint_audit_summary.json'), 'w'), indent=1)
