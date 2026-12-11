"""Same-mode curvature before, during and after one shortcut intervention."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import zipfile

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.spatial.distance import cdist

from typec_braess import add_distance
from typec_rgg_pipeline import geometric_graph


HERE = Path(__file__).resolve().parent
SIZES = (36, 64, 100, 196, 400)
GRID_SIDES = (8, 12, 16, 20, 24, 32, 36)
NEW_SOURCES = {
    'ca-netscience': 'ca/ca-netscience',
    'ca-GrQc': 'ca/ca-GrQc',
    'inf-USAir97': 'inf/inf-USAir97',
    'inf-euroroad': 'inf/inf-euroroad',
    'fb-pages-food': 'soc/fb-pages-food',
    'soc-hamsterster': 'soc/soc-hamsterster',
    'bio-celegans': 'bio/bio-celegans',
    'socfb-Caltech36': 'socfb/socfb-Caltech36',
    'ia-email-univ': 'ia/ia-email-univ',
    'power-eris1176': 'power/power-eris1176',
    'tech-routers-rf': 'tech/tech-routers-rf',
    'web-polblogs': 'web/web-polblogs',
    'bn-mouse-kasthuri-v4': 'bn/bn-mouse-kasthuri_graph_v4',
    'bn-fly-drosophila-1': 'bn/bn-fly-drosophila_medulla_1',
}
MATCHED_ETA = 0.0025


def fit(d, x, warm=False):
    n, dimensions = x.shape
    diag = np.diag_indices(n)

    def ratios(z):
        r = cdist(z, z)
        r[diag] = 1.0
        return r, d / np.maximum(r, 1e-13)

    def objective(flat):
        z = flat.reshape(n, dimensions)
        r, a = ratios(z)
        r[diag] = 0.0
        residual = (r - d).ravel()
        g = 2 * (n * (z - z.mean(axis=0)) - a.sum(axis=1)[:, None] * z + a @ z)
        return 0.5 * (residual @ residual), g.ravel()

    x = x - x.mean(axis=0)
    if not warm:
        for _ in range(30):
            _, a = ratios(x)
            x = (a.sum(axis=1)[:, None] * x - a @ x) / n
    result = minimize(objective, x.ravel(), jac=True, method='L-BFGS-B',
                      options={'ftol': 2e-15, 'gtol': 5e-9, 'maxiter': 1200, 'maxcor': 16})
    y = result.x.reshape(n, dimensions)
    return y - y.mean(axis=0), float(result.fun), float(np.max(np.abs(result.jac)))


def initial_layout(d, seed):
    b = -0.5 * d ** 2
    means = b.mean(axis=0)
    b = b - means[:, None] - means[None, :] + means.mean()
    vals, vecs = eigh(b, subset_by_index=(len(d) - 2, len(d) - 1), check_finite=False)
    rng = np.random.default_rng(seed)
    return vecs * np.sqrt(np.maximum(vals, 0)) + 1e-4 * rng.normal(size=vecs.shape)


def distance_geometry(x):
    r = cdist(x, x)
    np.fill_diagonal(r, 1.0)
    if r.min() <= 1e-12:
        raise ValueError('Colliding layout points')
    return r


def transverse(x, d, r):
    n = len(x)
    q, _ = np.linalg.qr(np.column_stack((np.ones(n), x)), mode='reduced')
    omega = (1.0 - d / r) / n
    np.fill_diagonal(omega, 0)
    diag = omega.sum(axis=1)
    pin = 1 + np.max(np.abs(diag) + np.abs(omega).sum(axis=1))

    def matvec(v):
        rigid = q @ (q.T @ v)
        keep = v - rigid
        product = diag * keep - omega @ keep
        return product - q @ (q.T @ product) + pin * rigid

    op = LinearOperator((n, n), matvec=matvec, dtype=float)
    start = np.random.default_rng(117).normal(size=n)
    vals, vectors = eigsh(op, k=2, which='SA', tol=1e-11, v0=start, maxiter=6*n)
    v = vectors[:, 0]
    residual = np.linalg.norm(op @ v - vals[0] * v)
    return float(vals[0]), float(vals[1] - vals[0]), v, float(residual)


def representative_links(d, seed):
    left, right = np.nonzero(np.triu(d == 2.0, 1))
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(left), min(64, len(left)), replace=False)
    choices = []
    for i in selected:
        u, v = int(left[i]), int(right[i])
        changed = int(np.count_nonzero(add_distance(d, u, v) < d) // 2)
        choices.append((changed, u, v))
    choices.sort()
    if not choices:
        raise ValueError('No original two-hop nonedge')
    targets = {'median': choices[(len(choices)-1)//2], 'high': choices[round(0.9*(len(choices)-1))]}
    return {key: (u, v) for key, (_, u, v) in targets.items()}


def calculate(graph, meta, seed, grid_xy=None, link_kinds=('median',)):
    n = len(graph)
    adj = nx.to_scipy_sparse_array(graph, nodelist=range(n), weight=None, format='csr')
    d = shortest_path(adj, directed=False, unweighted=True)
    if not np.isfinite(d).all():
        raise ValueError('Input graph is disconnected')
    graph_scale = n * d.mean()
    x, f0, grad0 = fit(d, grid_xy if grid_xy is not None else initial_layout(d, seed))
    if grad0 / graph_scale > 1e-6:
        x, f0, grad0 = fit(d, x, warm=True)
    r0 = distance_geometry(x)
    c0, gap0, v0, err0 = transverse(x, d, r0)
    pair_factor = (v0[:, None] - v0[None, :]) ** 2 / (2 * n)
    baseline_error = abs(float(np.sum((1 - d/r0) * pair_factor)) - c0)
    if baseline_error > 1e-9:
        raise ArithmeticError('The eigenvalue and pair sum disagree')
    dnorm = np.linalg.norm(d)
    if grid_xy is None:
        all_links = representative_links(d, seed + 1)
        links = {kind: all_links[kind] for kind in link_kinds}
    else:
        side = int(round(np.sqrt(n)))
        mid = side // 2 - 1
        links = {'central': (mid*side+mid, (mid+1)*side+mid+1)}
    results = []
    for kind, (u, v) in links.items():
        unit_distance = add_distance(d, u, v)
        mask = unit_distance < d
        changed = int(mask.sum() // 2)
        eta_max = np.sqrt(2*changed) / dnorm
        if grid_xy is not None:
            predicted = side**4 / 16
            denominator = np.sqrt(side**4*(side**2-1)/6 + side**2*(side**2-1)**2/9)
            if changed != predicted or not np.isclose(eta_max, side**2/(4*denominator)):
                raise ArithmeticError('Grid pair-count or scale check failed')
        doses = [('half', 1.5), ('unit', 1.0)]
        if kind != 'high' and MATCHED_ETA <= eta_max:
            doses.append(('matched', 2 - MATCHED_ETA/eta_max))
        if grid_xy is not None:
            doses.extend([('quarter', 1.75), ('three_quarters', 1.25)])
        for dose, cost in doses:
            dw = d - (2-cost)*mask
            if not np.allclose(dw, add_distance(d, u, v, cost), atol=1e-12, rtol=0):
                raise ArithmeticError('Two-hop shortest-path update check failed')
            y, f1, grad1 = fit(dw, x, warm=True)
            if grad1 / graph_scale > 1e-6:
                y, f1, grad1 = fit(dw, y, warm=True)
            r1 = distance_geometry(y)
            c1, gap1, v1, err1 = transverse(y, dw, r1)
            direct = float(np.sum((d - dw) / r0 * pair_factor))
            relax_terms = dw * (1/r0 - 1/r1) * pair_factor
            relax = float(relax_terms.sum())
            same_mode = float(np.sum((1 - dw/r1) * pair_factor))
            balance = abs(same_mode - c0 - direct - relax)
            grad = max(grad0, grad1) / graph_scale
            valid = grad <= 1e-6 and max(err0, err1, balance) < 1e-8 and direct >= -1e-13
            results.append(dict(meta, n=n, m=graph.number_of_edges(), seed=seed,
                                shortcut=kind, u=u, v=v, dose=dose, cost=cost,
                                eta=(2-cost)*eta_max, eta_max=eta_max,
                                changed_pairs=changed, jump_fraction=2*changed/(n*(n-1)),
                                c0=c0, c_fixed=c0+direct, c_relaxed=same_mode, direct=direct,
                                relax=relax, relax_unchanged=float(relax_terms[~mask].sum()),
                                delta=direct+relax, lambda1=c1, lambda_delta=c1-c0,
                                gap0=gap0, gap1=gap1, alignment=float(abs(v0 @ v1)),
                                participation0=float(1/(n*np.sum(v0**4))),
                                stress0=f0, stress1=f1, grad=grad, residual=max(err0,err1),
                                balance=balance, valid=bool(valid)))
    return results


def from_zip(path):
    with zipfile.ZipFile(path) as archive:
        files = [f for f in archive.namelist() if f.lower().endswith(('.mtx', '.edges', '.txt', '.csv'))
                 and not any(t in f.lower() for t in ('readme','read_me','license','node'))]
        if not files:
            raise ValueError(f'No edge list in {path.name}')
        entry = max(files, key=lambda f: archive.getinfo(f).file_size)
        lines = archive.read(entry).decode('utf-8-sig', errors='replace').splitlines()
    graph = nx.Graph()
    need_dimensions = entry.lower().endswith('.mtx')
    for line in lines:
        line = line.strip()
        if not line:
            continue
        comment = line.startswith(('%', '#'))
        fields = line.lstrip('%#').replace(',', ' ').split()
        if need_dimensions and len(fields) == 3 and fields[0] == fields[1] and all(x.isdecimal() for x in fields):
            need_dimensions = False
            continue
        if comment:
            continue
        if need_dimensions:
            raise ValueError(f'Missing Matrix Market dimensions in {path.name}')
        if len(fields) < 2:
            continue
        try:
            a, b = int(fields[0]), int(fields[1])
        except ValueError:
            continue
        if a != b:
            graph.add_edge(a, b)
    return graph.subgraph(max(nx.connected_components(graph), key=len)).copy()


def real_sources():
    with (HERE / 'axis_source_networks.csv').open(encoding='utf-8-sig', newline='') as file:
        names = {row[0]: (int(row[4]), int(row[5]), row[6]) for row in list(csv.reader(file))[1:] if row[1] == 'non-road'}
    catalog = json.loads((HERE / 'typec_atlas_catalog.json').read_text(encoding='utf-8'))
    real_graphs = [row for row in catalog['graphs'] if row['family'] == 'real']
    for idx, row in enumerate(real_graphs):
        name = row['cohort']
        yield idx, name, nx.Graph(row['edges']), names[name], 'Type C catalog'
    for idx, (name, url_path) in enumerate(NEW_SOURCES.items(), start=len(real_graphs)):
        path = HERE / 'typec_multiscale_sources' / (name + '.zip')
        if path.exists():
            url = 'https://nrvis.com/download/data/' + url_path + '.zip'
            yield idx, name, from_zip(path), names[name], url


def induced_prefix(graph, count, seed):
    rng = np.random.default_rng(seed)
    seen = set()
    selected = [sorted(graph)[int(rng.integers(len(graph)))]]
    seen.add(selected[0])
    for node in selected:
        neighbors = sorted(set(graph[node]) - seen)
        rng.shuffle(neighbors)
        new = neighbors[:count-len(selected)]
        selected.extend(new)
        seen.update(new)
        if len(selected) == count:
            break
    return graph.subgraph(selected).copy()


def cases(section, repeats, offset=0, rgg_sizes=SIZES, networks=()):
    if section == 'grid':
        for side in GRID_SIDES:
            points = np.indices((side, side)).reshape(2, -1).T.astype(float)
            g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(side, side), ordering='sorted')
            yield g, {'family': 'grid', 'name': f'{side}x{side}', 'side': side}, 8000+side, points, ()
        return
    if section.startswith('rgg'):
        family = 'RGG-MST' if section in ('rgg-mst','rgg-fixed') else 'RGG-radius-order'
        for n in rgg_sizes:
            m = round(n * (14/3 if section=='rgg-fixed' else 1.23*np.log(n)+0.26) / 2)
            for rep in range(offset, offset + repeats):
                seed = 15000 + 89*n + (99 if family == 'RGG-radius-order' else 0) + rep
                g, _, draws = geometric_graph(n, m, seed, family)
                yield g, {'family': family, 'name': f'{family}-{n}-{rep}', 'draws': draws,
                          'rgg_rule': 'fixed-degree' if section == 'rgg-fixed' else 'log-degree'}, seed, None, ('median',)
        return
    for idx, name, g, (expected_n, expected_m, weight), provenance in real_sources():
        if networks and name not in networks:
            continue
        if (len(g), g.number_of_edges()) != (expected_n, expected_m):
            print(f'MISMATCH {name} {(len(g), g.number_of_edges())} != {(expected_n, expected_m)}', flush=True)
            continue
        common = {'family': 'real', 'name': name, 'original_n': len(g), 'original_m': g.number_of_edges(),
                  'type_a_weight': weight, 'source': provenance}
        if section == 'real-whole' and len(g) <= 2200:
            yield nx.convert_node_labels_to_integers(g, ordering='sorted'), dict(common, scope='whole'), 42000+idx, None, ('median','high')
        if section in ('real-subset', 'real-subset-wide'):
            sizes = (32, 64, 96) if section == 'real-subset' else (128, 256, 512, 1024)
            for rep in range(repeats):
                seed = 43500 + 17*idx + rep
                for n in (n for n in sizes if n < len(g)):
                    sub = induced_prefix(g, n, seed)
                    yield nx.convert_node_labels_to_integers(sub, ordering='sorted'), dict(common, scope='subset', rep=rep), seed, None, ('median',)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('section', choices=('grid','rgg-mst','rgg-radius','rgg-fixed','real-whole','real-subset','real-subset-wide'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--n', nargs='+', type=int, default=SIZES)
    parser.add_argument('--network', nargs='+', default=())
    args = parser.parse_args()
    with args.output.open('w', encoding='utf-8') as out:
        for g, meta, seed, xy, kinds in cases(args.section, args.repeats, args.offset, args.n, args.network):
            for row in calculate(g, meta, seed, xy, kinds):
                out.write(json.dumps(row, allow_nan=False) + '\n')
            out.flush()
            print(args.section, meta['name'], len(g), flush=True)


if __name__ == '__main__':
    main()
