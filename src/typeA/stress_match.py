"""Stress-conditioned real-vs-null contrast for the 63 non-road networks (2026-11-25): tests whether real networks are less inconsistent only because they embed better.
sigma = F*/S_Delta (normalized raw stress, S_Delta = sum of squared target distances); real: median over the first 50 terminals (frus50),
null: one value per realization (50 deg + 50 gnm). I: census NEI (real Ibar, null per realization).
Inputs: data/stress/{typeB_null_frustration,typeB_null_realizations,typeB_network_scalars}.csv
Output: stress_match.json (+ printed summary).
bio-SC-LC and bio-DM-CX were re-embedded with ell = 1/w; their rows in results/typeA/stress_match_63.csv come from that rerun."""
import json, os, numpy as np, pandas as pd
from scipy import stats
B = os.environ.get("NEI_STRESS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "stress"))
NF = pd.read_csv(f"{B}/typeB_null_frustration.csv").set_index("net")
RZ = pd.read_csv(f"{B}/typeB_null_realizations.csv")
SC = pd.read_csv(f"{B}/typeB_network_scalars.csv").drop_duplicates("net").set_index("net")
NF = NF[NF.full & (NF.cat != "Road") & (NF.index != "Osaka")]
assert len(NF) == 63, len(NF)
RZ = RZ[RZ.net.isin(NF.index)].copy(); RZ["lF"], RZ["lI"] = np.log10(RZ.F), np.log10(RZ.I)
RZ["lN"] = np.log10(RZ.net.map(SC.N))
out = {}
rows = []
for net, r in NF.iterrows():
    rec = dict(net=net, cat=r["cat"], N=int(SC.N[net]), sF=r.frus50, I=r.Ibar)
    for t in ("deg", "gnm"):
        o = RZ[(RZ.net == net) & (RZ.typ == t)]
        rec[f"sF_{t}"] = float(o.F.median()); rec[f"I_{t}"] = float(o.I.mean())
        rec[f"Fbelow_all_{t}"] = bool(r.frus50 < o.F.min()); rec[f"Fabove_all_{t}"] = bool(r.frus50 > o.F.max())
        rec[f"zF_{t}"] = float((np.log10(r.frus50) - o.lF.mean()) / o.lF.std(ddof=1))
        # within-network: log I vs log sigma over own realizations, evaluated at the real sigma (extrapolation unless |zF| small)
        sl, ic = np.polyfit(o.lF, o.lI, 1); rec[f"wslope_{t}"] = float(sl)
        rec[f"wres_{t}"] = float(np.log10(r.Ibar) - (ic + sl * np.log10(r.frus50)))
        rec[f"wrho_{t}"] = float(stats.spearmanr(o.lF, o.lI)[0])
    rows.append(rec)
T = pd.DataFrame(rows).set_index("net")
for t in ("deg", "gnm"):
    T[f"rF_{t}"] = T.sF / T[f"sF_{t}"]; T[f"C_{t}"] = T.I / T[f"I_{t}"]
lN = np.log10(T.N)

def knn(t_pool, use_N, k=50):
    P = RZ[RZ.typ.isin(t_pool)]; res = []
    sF, sN = P.lF.std(), P.lN.std()
    for net, r in T.iterrows():
        Q = P[P.net != net]
        d = np.abs(Q.lF.values - np.log10(r.sF)) / sF
        if use_N: d = np.hypot(d, (Q.lN.values - np.log10(r.N)) / sN)
        kk = np.argsort(d)[:k]
        res.append((np.log10(r.I) - np.median(Q.lI.values[kk]), np.abs(Q.lF.values[kk] - np.log10(r.sF)).max(), Q.net.values[kk]))
    return res

summ = {}
for t in ("deg", "gnm"):
    rF, C = T[f"rF_{t}"], T[f"C_{t}"]; lrF, lC = np.log10(rF), np.log10(C)
    s = dict(n=len(T), F_lt1=int((rF < 1).sum()), F_med=float(rF.median()), F_below_all=int(T[f"Fbelow_all_{t}"].sum()),
             F_above_all=int(T[f"Fabove_all_{t}"].sum()), C_lt1=int((C < 1).sum()), C_med=float(C.median()),
             rho=float(stats.spearmanr(lrF, lC)[0]), rho_p=float(stats.spearmanr(lrF, lC)[1]), zF_med=float(T[f"zF_{t}"].median()))
    s["win"] = {}
    for w in (0.05, 0.1, 0.2, 0.3, 0.5):
        m = (rF >= 1 / (1 + w)) & (rF <= 1 + w)
        s["win"][w] = dict(n=int(m.sum()), lt1=int((C[m] < 1).sum()), med=float(C[m].median()) if m.any() else None,
                           sign_p=float(stats.binomtest(int((C[m] < 1).sum()), int(m.sum())).pvalue) if m.any() else None)
    b = np.polyfit(lrF, lC, 1); b2 = np.polyfit(lC, lrF, 1); ts = stats.theilslopes(lC, lrF)
    xm, ym = lrF.mean(), lC.mean(); sxx, syy, sxy = ((lrF - xm) ** 2).mean(), ((lC - ym) ** 2).mean(), ((lrF - xm) * (lC - ym)).mean()
    so = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    s["C_at_F1"] = dict(ols=float(10 ** b[1]), inverse=float(10 ** (-b2[1] / b2[0])), orth=float(10 ** (ym - so * xm)), theilsen=float(10 ** ts[1]))
    # within-network conditioning, only where the real sigma lies inside the own-null range (no extrapolation)
    inside = (~T[f"Fbelow_all_{t}"]) & (~T[f"Fabove_all_{t}"])
    s["within"] = dict(n_inside=int(inside.sum()), res_lt0_inside=int((T.loc[inside, f"wres_{t}"] < 0).sum()),
                       res_med_inside=float(T.loc[inside, f"wres_{t}"].median()) if inside.any() else None,
                       res_lt0_all=int((T[f"wres_{t}"] < 0).sum()), wslope_med=float(T[f"wslope_{t}"].median()),
                       wrho_med=float(T[f"wrho_{t}"].median()))
    summ[t] = s
for name, pool, useN in (("pool_all", ("deg", "gnm"), False), ("pool_deg", ("deg",), False), ("pool_deg_N", ("deg",), True), ("pool_all_N", ("deg", "gnm"), True)):
    R = knn(pool, useN); d = np.array([x[0] for x in R]); win = np.array([x[1] for x in R])
    ok = win < 0.1
    summ[name] = dict(n=len(d), lt0=int((d < 0).sum()), med=float(np.median(d)), p=float(stats.binomtest(int((d < 0).sum()), len(d)).pvalue),
                      n_tight=int(ok.sum()), lt0_tight=int((d[ok] < 0).sum()), med_tight=float(np.median(d[ok])) if ok.any() else None,
                      p_tight=float(stats.binomtest(int((d[ok] < 0).sum()), int(ok.sum())).pvalue) if ok.any() else None,
                      ratio_med=float(10 ** np.median(d)))
    T[f"knn_{name}"] = d
summ["logC_deg_med"] = float(np.log10(T.C_deg).median())
T.to_csv("stress_match_pernet.csv", float_format="%.6g")
json.dump(summ, open("stress_match.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
