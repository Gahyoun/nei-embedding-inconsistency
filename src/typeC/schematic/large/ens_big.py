"""Restart-sampling convergence for the low-capture families.

Re-runs the ens2 analysis with RMAX restarts per (G,p) and reports every statistic on the
nested prefixes R in RS of the same restart sequence, so convergence in R is read directly.
Targets: path+shortcut, tree, ER, RGG (ens2 graphs plus extra seeds) and the ens2 cases
that had fewer than 5 ground-state hits.

Usage: python ens_big.py RMAX [WORKERS]   -> ens_big.json (appended per graph, restartable)
"""
import numpy as np, networkx as nx, json, sys, os, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, '..', 'ens.py')).read().split('cases=')[0])
exec(open(os.path.join(HERE, '..', 'ens2.py')).read().split("def work")[0].split("exec(src)")[1])

UNRESOLVED = {'5x5', '4x5', 'Dodeca', 'Q4', 'W10'}
LOW = {'path+shortcut', 'tree', 'ER', 'RGG'}


def targets():
    C = [c for c in cases() if c[0] in LOW or c[1] in UNRESOLVED]
    for n in (12, 16, 20):
        for s in (3, 4, 5, 6):
            r = np.random.default_rng(100 * n + s); C.append(('tree', f'T{n}s{s}', nx.from_prufer_sequence(list(r.integers(0, n, n - 2)))))
            C.append(('ER', f'ER{n}s{s}', conn(lambda t: nx.gnp_random_graph(n, 0.3, seed=1000 * n + 10 * s + t))))
            C.append(('RGG', f'RGG{n}s{s}', conn(lambda t: nx.random_geometric_graph(n, 0.45, seed=1000 * n + 10 * s + t))))
    for n, k in ((25, 10), (30, 12)): C.append(('path+shortcut', f'P{n}+(0,{k})', path_sc(n, k)))
    return C


def summarize(D, res, Fi, R):
    res = res[:R]; Fs = np.array([r[0] for r in res]); Fmin = Fs.min()
    gsi = [i for i in range(len(res)) if Fs[i] <= Fmin * (1 + 1e-7) + 1e-10]
    tabs = {}
    for i in gsi:
        key = None
        for k, v in tabs.items():                       # merge tables equal to 1e-8 (rounding splits)
            if np.max(np.abs(res[v[0]][1] - res[i][1])) < 1e-6: key = k; break
        if key is None: tabs[i] = [i]
        else: tabs[key].append(i)
    T = [res[v[0]][1] for v in tabs.values()]; cnt = [len(v) for v in tabs.values()]
    row = dict(R=R, F_p=float(Fmin), gs_hits=len(gsi), hit_gs=len(gsi) / R, n_tables=len(T),
               I_uniform=nei(T) if len(T) > 1 else 0.0, I_basin=nei(T, cnt) if len(T) > 1 else 0.0,
               I_restart=nei([r[1] for r in res]), n_distinct_F=int(len(np.unique(np.round(Fs / max(Fmin, 1e-9), 6)))))
    if len(T) > 1:
        Q, Fbar, rhs, sc = ratio(D, T); eta = np.sqrt((Q - Fi) / (Q - Fbar))
        row.update(eta=float(eta), rhs=float(rhs), capture=float((rhs - 1) / (eta - 1)) if eta > 1 + 1e-12 else None)
    return row


def work(args):
    (fam, nm, G), RMAX = args
    global rng
    rng = np.random.default_rng(abs(hash(nm)) % 2 ** 32)
    G = nx.convert_node_labels_to_integers(G); nx.set_edge_attributes(G, 1.0, 'weight'); D = Dmat(G); n = len(D); t0 = time.time()
    Fi = np.nanmin([run(D, n - 1)[0] for _ in range(40)])
    RS = [R for R in (500, 2000, 5000, 20000, 50000, 100000) if R < RMAX] + [RMAX]
    out = []
    for p in (1, 2, 3):
        res = [run(D, p) for _ in range(RMAX)]
        res = [r for r in res if np.isfinite(r[0]) and np.all(np.isfinite(r[1]))]
        RS_ = [R for R in RS if R < len(res)] + [len(res)]   # last level = all valid restarts (NaN runs dropped)
        conv = [summarize(D, res, Fi, R) for R in RS_]
        out.append(dict(family=fam, graph=nm, n=n, m=G.number_of_edges(), p=p, F_inf=float(Fi), R_valid=len(res), conv=conv))
    print(nm, n, round(time.time() - t0), 's', [(r['p'], r['conv'][0]['n_tables'], r['conv'][-1]['n_tables'], r['conv'][-1].get('capture')) for r in out], flush=True)
    return out


if __name__ == '__main__':
    RMAX = int(sys.argv[1]); WK = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    fn = 'ens_big.json'; out = json.load(open(fn)) if os.path.exists(fn) else []
    done = {r['graph'] for r in out}
    C = [c for c in targets() if c[1] not in done]; C.sort(key=lambda c: -c[2].number_of_nodes())
    print(len(C), 'graphs to run', flush=True)
    with Pool(WK) as P:
        for rows in P.imap_unordered(work, [(c, RMAX) for c in C]):
            out += rows; json.dump(out, open(fn, 'w'), indent=1)
    print('ENSDONE', len(out))
