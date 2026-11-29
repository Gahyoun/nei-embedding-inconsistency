"""Analysis A on real networks: distance-shell standardized contrast vs. the degree-preserving null.

Per network:
  real : census protocol, seeds 1000..1000+M_REAL-1 (first blocks of the census seed order)
  null : R independent connected double-edge-switch chains (6E attempted steps), each embedded
         with seeds 1000..1049 (M = 50), as in the census null estimator
Outputs one JSON + one NPZ per network in out/.
"""
import json, os, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("NEI_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/src/nulls")
import census_run as CR  # noqa: E402
import graph_null_ensemble as GN  # noqa: E402
import load_nr  # noqa: E402
import nei_extra as ne  # noqa: E402

RAW = os.environ.get("NEI_RAW", "data/raw").rstrip("/") + "/"
OUT = os.environ.get("NEI_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
M_REAL, M_NULL, R, WORKERS = int(os.environ.get("M_REAL", 100)), 50, int(os.environ.get("R", 10)), int(os.environ.get("WORKERS", 4))


def dist(G):
    return shortest_path(nx.to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes())),
                         unweighted=True, directed=False)


def embed(D, seeds):
    with ProcessPoolExecutor(WORKERS, initializer=CR.init, initargs=(D,)) as ex:
        res = list(ex.map(CR.one_run, seeds, chunksize=1))
    X = np.stack([r[0] for r in res])
    iu = np.triu_indices(D.shape[0], 1)
    S = float((D[iu] ** 2).sum())
    return X, dict(frus=[r[1] / S for r in res], eta=[r[2] / np.sqrt(S) for r in res],
                   msg=Counter(r[3].split(":")[0] + ":" + r[3].split(":")[-1].strip()[:40] for r in res))


def main(name):
    t0 = time.time()
    G = load_nr.load(load_nr.find_file(RAW + name))
    N, E = G.number_of_nodes(), G.number_of_edges()
    D = dist(G)
    Xr, infor = embed(D, list(range(1000, 1000 + M_REAL)))
    blocks = [Xr[i:i + 50] for i in range(0, M_REAL, 50)]

    nulls, jac, infon, edges_null = [], [], [], []
    for r in range(R):
        H = GN.degree_preserving_connected_null(G, n_samples=1, burnin_attempts=6 * E,
                                                thinning_attempts=0, seed=20261122 + r)["graphs"][0]
        H = nx.convert_node_labels_to_integers(H, ordering="sorted")
        Dn = dist(H)
        Xn, inf = embed(Dn, list(range(1000, 1000 + M_NULL)))
        nulls.append((Xn, Dn))
        infon.append(inf)
        jac.append(ne.edge_jaccard(G.edges(), H.edges()))
        edges_null.append(np.array(H.edges()))

    res = ne.shell_contrast(blocks, D, nulls, weighted=False)
    iu = np.triu_indices(N, 1)
    out = dict(
        network=name, N=N, E=E, M_real=M_REAL, R=R,
        I_hat50_first=float(ne.pair_ratios(blocks[0]).mean()),
        mean_dG_real=float(D[iu].mean()),
        mean_dG_null=float(np.mean([d[np.triu_indices(d.shape[0], 1)].mean() for _, d in nulls])),
        C_plain=res["C_plain"], C_shell=res["C_shell"], C_shell_nw=res["C_shell_nw"],
        coverage=res["coverage"],
        per_shell={k: [float(x) for x in v] for k, v in res["per_shell"].items()},
        frus_real_med=float(np.median(infor["frus"])),
        frus_null_med=float(np.median([np.median(i["frus"]) for i in infon])),
        eta_real_med=float(np.median(infor["eta"])),
        lbfgs_msg_real=dict(infor["msg"]),
        lbfgs_msg_null=dict(sum((i["msg"] for i in infon), Counter())),
        jaccard_deg=jac, secs=round(time.time() - t0, 1),
    )
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/{name}.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/{name}.npz", X_real=Xr, X_null=np.stack([x for x, _ in nulls]),
                        edges_real=np.array(G.edges()),
                        **{f"edges_null_{r}": e for r, e in enumerate(edges_null)})
    print(f"{name:24s} N={N:4d} C_plain={out['C_plain']:.3f} C_shell={out['C_shell']:.3f} "
          f"C_shell_nw={out['C_shell_nw']:.3f} <d> {out['mean_dG_real']:.2f}/{out['mean_dG_null']:.2f} "
          f"I50={out['I_hat50_first']:.4f} {out['secs']}s", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        if os.path.exists(f"{OUT}/{n}.json"):
            continue
        try:
            main(n)
        except Exception as e:  # keep going
            print(f"{n} FAILED: {e!r}", flush=True)
