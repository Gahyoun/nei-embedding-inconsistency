"""Exact cycle/complete-graph results and restart-level dimension certificates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist

from typec_braess import fit
from typec_multiscale_curvature import fit as dense_fit, real_sources, transverse
from typec_rgg_pipeline import geometric_graph


RGG_SIZES = (64, 196, 400, 1024)
REAL_NAMES = ('ENZYMES-g296','inf-USAir97','bio-celegans','fb-pages-food','socfb-Caltech36',
              'inf-euroroad','ia-email-univ','power-eris1176','bn-fly-drosophila-1','tech-routers-rf')


def cycle_stress(n):
    k = np.arange(1,n,dtype=float)
    distances = np.minimum(k,n-k)
    q = n/2 * (distances @ distances)
    s = distances @ np.sin(np.pi*k/n)
    f1 = (n**4-16)/120 if n % 2 == 0 else (n*n-1)*(n*n-4)/120
    return f1, q-s*s, q


def cycle_coordinates(n):
    k = np.arange(n+1,dtype=np.int64)
    b = np.minimum(k,n-k)
    cut_times_three = 3*b*(n*n//4)-b**3+b
    return -np.diff(cut_times_three)/(3*n)


def cycle_statistics(n, seed, draws=8192):
    x = cycle_coordinates(n)
    f1,f2,q = cycle_stress(n)
    h = np.arange(1,n//2+1)
    cut = np.minimum(np.arange(1,n),np.arange(n-1,0,-1))
    gaps = np.diff(x)
    gap_by_cut = np.bincount(cut,weights=gaps)
    mu = (2/n)*(np.cumsum(np.arange(len(gap_by_cut))*gap_by_cut)[h]
                + h*(gap_by_cut.sum()-np.cumsum(gap_by_cut)[h]))
    multiplicity = np.full(len(h),n)
    if n % 2 == 0:
        multiplicity[-1] //= 2
    pair_count = n*(n-1)//2
    rng = np.random.default_rng(seed)
    exhaustive = n <= 16
    if exhaustive:
        draws = 2**(n-2)
    batches = []
    batch_size = 128
    rotations = np.arange(batch_size)[:,None]
    for start in range(0,draws,batch_size):
        count = min(batch_size,draws-start)
        if exhaustive:
            left = (np.arange(start,start+count)[:,None] >> np.arange(n-1)[None,:]) & 1
        else:
            left = rng.integers(0,2,size=(count,n-1),dtype=np.int8)
        left_end = np.cumsum(left,axis=1)
        right_end = np.arange(1,n)-left_end
        label = np.where(left, -left_end, right_end) % n
        coords = np.empty((count,n))
        coords[:,0] = x[0]
        coords[rotations[:count],label] = x[1:]
        frequency = np.fft.rfft(coords,axis=1)
        corr = np.fft.irfft(np.abs(frequency)**2,n=n,axis=1)[:,h]
        batches.append(np.mean(2/n*(x@x-corr),axis=0))
    second = np.mean(batches,axis=0)
    np.testing.assert_allclose(multiplicity@second, q-f1, rtol=1e-12,atol=1e-9)
    nei_batches = (np.array(batches)/mu**2-1)@multiplicity/pair_count
    rho = np.sqrt(second)
    rms_f = multiplicity @ (rho-h)**2
    rms_scale = (multiplicity*h) @ rho/(multiplicity@second)
    if n == 4:
        np.testing.assert_allclose([nei_batches.mean(),rms_f],[49/216,22-2*(np.sqrt(21)+np.sqrt(38))],atol=1e-13)
    se = 0.0 if exhaustive else nei_batches.std(ddof=1)/np.sqrt(len(batches))
    return dict(family='cycle',n=n,nei=float(nei_batches.mean()),nei_mc_se=float(se),enumerated=exhaustive,
                rms_rank=n-1,f1=f1,f2=f2,q=q,rms_f=float(rms_f),rms_scaled_f=float(multiplicity@(rms_scale*rho-h)**2),
                draws=draws,batch_size=batch_size,half_hop_nei=float(second[-1]/mu[-1]**2-1))


def complete_statistics(n):
    q = n*(n-1)/2
    mean = 2*(n+1)/(3*n)
    return dict(family='complete',n=n,q=q,f1=q*(1-mean),nei=(n-2)/(2*(n+1)),
                rms_f=q*(1-np.sqrt(mean))**2,rms_scaled_f=0,rms_rank=n-1,optimal_rank=n-1,
                f2_upper=q-(1/np.tan(np.pi/(2*n)))**2)


def multipartite_statistics(parts, m):
    n = parts*m
    within = parts*m*(m-1)//2
    across = parts*(parts-1)*m*m//2
    q = 4*within+across
    mean_within = 2*(parts+1)*(m+1)/(3*n)
    second_within = 4*((parts+1)**2*m*(m+1)+parts**2-1)/(6*n*n)
    mean_across = 2*(parts+1)/(3*parts)
    second_same_block = 4*parts*(parts+1)/(6*n*n)
    second_across = ((m-1)*second_within+second_same_block)/m
    var_within = second_within/mean_within**2-1
    var_across = second_across/mean_across**2-1
    nei = (within*var_within+across*var_across)/(within+across)
    radius_within,radius_across = np.sqrt(second_within),np.sqrt(second_across)
    norm = within*second_within+across*second_across
    dot = 2*within*radius_within+across*radius_across
    scale = dot/norm
    alpha = np.sqrt(1-1/m)
    f1 = q - 2*within*mean_within - across*mean_across
    return dict(family='bipartite' if parts==2 else 'multipartite',n=n,part_size=m,parts=parts,q=q,
                f1=f1,nei=float(nei),rms_rank=n-1,optimal_rank=n-parts,
                rms_f=float(within*(radius_within-2)**2+across*(radius_across-1)**2),
                rms_scaled_f=float(within*(scale*radius_within-2)**2+across*(scale*radius_across-1)**2),
                f2_upper=float(q-(1/np.tan(np.pi/(2*m))+1/np.tan(np.pi/(2*n)))**2),
                global_f=float(within*across/(within+alpha**2*across)*(2*alpha-1)**2))


def cycle_limit():
    def shape(h):
        return 4*(16*h**3-20*h*h+5)/15

    nei = 4/np.sqrt(3)*np.log(2+np.sqrt(3)) + 12/5*np.log(2/3) - 9/5
    integral = 2*quad(lambda h:shape(h)/(1-4*h*h/3)**2-1,0,.5,epsabs=1e-13)[0]
    np.testing.assert_allclose(nei,integral,rtol=1e-13)
    dot = quad(lambda h:h*h*np.sqrt(shape(h)),0,.5,epsabs=1e-13)[0]
    return dict(family='cycle-limit',nei=float(nei),f1_over_q=.2,f2_over_q=float(1-96/np.pi**4),
                rms_over_q=float(24*(1/24+1/30-2*dot)),rms_scaled_over_q=float(1-720*dot*dot))


def start_layout(d, p):
    gram = -0.5*d*d
    mu = gram.mean(axis=0)
    gram = gram-mu[:,None]-mu[None,:]+mu.mean()
    eigenvalues, vectors = eigh(gram,subset_by_index=(len(d)-p,len(d)-1),check_finite=False)
    return vectors*np.sqrt(np.maximum(eigenvalues,1e-8))


def scaled_fit(d, target, start, warm=False):
    solver = dense_fit if len(start) >= 1150 else fit
    x, _, gradient = solver(d,start,warm)
    r = pdist(x)
    if start.shape[1] == 3 and gradient/len(x) > 1e-5 and r.min() >= 1e-9:
        x, _, gradient = dense_fit(d,x,warm=True)
        r = pdist(x)
    if r.min() < 1e-9:
        rng = np.random.default_rng(81021+start.shape[1]*len(start))
        for jitter in (1e-5,1e-3,1e-2):
            x, _, gradient = dense_fit(d,x+jitter*rng.normal(size=x.shape),warm=True)
            r = pdist(x)
            if r.min() >= 1e-9:
                break
        else:
            raise ArithmeticError('Collapsed vertices after seeded perturbations')
    scale = (target @ r)/(r @ r)
    x *= scale
    r *= scale
    error = r-target
    return x, r, float(error @ error), gradient


def lift_candidate(x, r, target, mode):
    z = mode-mode.mean()
    z /= np.linalg.norm(z)
    difference_sq = pdist(z[:,None])**2
    omega = 1-target/r
    curvature = float(omega@difference_sq)
    if curvature >= 0:
        return None
    bound = float((target/(4*r**3))@(difference_sq**2))
    u = -curvature/(2*bound)
    f0 = (r-target)@(r-target)
    witness = np.sqrt(r*r+u*difference_sq)-target
    gain = curvature**2/(4*bound)
    assert f0-witness@witness >= gain-1e-10*max(1,f0)

    def derivative(t):
        return float((1-target/np.sqrt(r*r+t*difference_sq))@difference_sq)

    high = max(u,1e-8)
    while derivative(high) < 0:
        high *= 2
    optimum = brentq(derivative,0,high)
    lifted = np.column_stack((x,np.sqrt(optimum)*z))
    residual = pdist(lifted)-target
    return {'x':lifted,'energy':float(residual@residual),'curvature':curvature,'bound':gain}


def rel_nei(rows):
    distances = np.stack(rows)
    return float(np.mean(distances.var(axis=0)/distances.mean(axis=0)**2))


def study(graph, record, reps, seed):
    graph = nx.convert_node_labels_to_integers(graph,ordering='sorted')
    n = len(graph)
    adjacency = nx.to_scipy_sparse_array(graph,nodelist=range(n),weight=None,format='csr')
    d = shortest_path(adjacency,directed=False,unweighted=True)
    d /= d.mean()
    upper = np.triu_indices(n,1)
    target = d[upper]
    q = float(target@target)
    start = start_layout(d,3)
    rng = np.random.default_rng(seed)
    solutions = []
    for i in range(reps):
        if i == 0:
            x = start[:,1:]
        elif i % 3 == 1:
            x = start[:,1:]+.30*rng.normal(size=(n,2))
        else:
            x = rng.normal(size=(n,2))
        solutions.append(scaled_fit(d,target,x))
    solutions.sort(key=lambda s:s[2])
    x,r,f,grad = solutions[0]
    assert r.min() > 1e-10
    w = np.zeros((n,n))
    w[upper] = 1-target/r
    w += w.T
    diagonal = w.sum(axis=1)
    base_span, _ = np.linalg.qr(np.column_stack((np.ones(n),x)),mode='reduced')
    useful = []
    condition_passed = 0
    paired_margins = []
    for y,s,g,_ in solutions[1:]:
        margin = float((target/r) @ (s-r)**2)-(g-f)
        m = y.T @ (diagonal[:,None]*y-w@y)
        assert abs(np.trace(m)+margin) <= 1e-9*max(1,q)
        paired_margins.append(margin/q)
        if margin > 1e-9*q:
            condition_passed += 1
            residual = y-base_span@(base_span.T@y)
            projected = residual.T@(diagonal[:,None]*residual-w@residual)
            mode = residual@np.linalg.eigh(projected)[1][:,0]
            if np.linalg.norm(mode) > 1e-10:
                candidate = lift_candidate(x,r,target,mode)
                if candidate is not None and candidate['bound'] > 1e-6*f:
                    useful.append(candidate)
    r_square = np.ones((n,n))
    r_square[upper] = r
    r_square[(upper[1],upper[0])] = r
    minimum, _, mode, eigen_residual = transverse(x,d,r_square)
    spectral = lift_candidate(x,r,target,mode)
    if spectral is None:
        raise ArithmeticError('No negative transverse direction for this sample')
    paired = min(useful,key=lambda v:v['energy']) if useful else None
    chosen = paired if paired is not None else spectral
    _,_,warm_energy,grad_warm = scaled_fit(d,target,chosen['x'],warm=True)
    _,_,direct_energy,grad_direct = scaled_fit(d,target,start)
    near = [s for s in solutions if s[2]-f <= .001*f]
    return dict(record,n=n,m=graph.number_of_edges(),seed=seed,restarts=reps,
                best_p2=f/q,terminal_nei=rel_nei([s[1] for s in solutions]),near_count=len(near),
                near_nei=rel_nei([s[1] for s in near]),
                pairs_condition_passed=condition_passed,pairs_certified=len(useful),max_pair_margin=max(paired_margins),
                paired_lift_gain=None if paired is None else (f-paired['energy'])/f,
                paired_bound=None if paired is None else paired['bound']/f,
                spectral_lift_gain=(f-spectral['energy'])/f,
                warm_gain=(f-warm_energy)/f,direct_gain=(f-direct_energy)/f,
                curvature_over_n=minimum,eigen_residual=eigen_residual,
                grad_p2_over_n=grad/n,grad_warm_over_n=grad_warm/n,grad_direct_over_n=grad_direct/n)


def cases(section):
    if section == 'lattice':
        for side in (8,14,20,32):
            yield nx.grid_2d_graph(side,side), {'family':'lattice','name':f'{side}x{side} grid'}, 58000+side
    elif section in ('real','real-other'):
        for idx,name,graph,(n,m,weight),source in real_sources():
            selected = (name in REAL_NAMES) == (section == 'real')
            if selected and (len(graph),graph.number_of_edges()) == (n,m):
                yield graph, {'family':'real','name':name,'original_weight':weight,'source':source}, 60000+idx
    elif section in ('er','sbm'):
        family = section.upper()
        for n in RGG_SIZES:
            m = round(n*(1.23*np.log(n)+.26)/2)
            for i in range(4):
                seed = 71000+11*n+i+100*(section=='sbm')
                rng = np.random.default_rng(seed)
                if section == 'sbm':
                    left,right = np.triu_indices(n,1)
                    same = left//(n//4)==right//(n//4)
                    within,between = np.flatnonzero(same),np.flatnonzero(~same)
                    internal_edges = round(.75*m)
                for draw in range(1,1001):
                    if section == 'er':
                        graph = nx.gnm_random_graph(n,m,seed=int(rng.integers(2**32)))
                    else:
                        graph = nx.empty_graph(n)
                        pairs = np.concatenate((rng.choice(within,internal_edges,replace=False),
                                                rng.choice(between,m-internal_edges,replace=False)))
                        graph.add_edges_from(zip(left[pairs],right[pairs]))
                    if nx.is_connected(graph):
                        break
                else:
                    raise RuntimeError(f'No connected {family} draw at N={n}')
                yield graph,{'family':family,'name':f'{family}-{n}-{i}','generation_draws':draw},seed
    else:
        family = 'RGG-MST' if section == 'rgg-mst' else 'RGG-radius-order'
        for n in RGG_SIZES:
            for i in range(4):
                m = round(n*(1.23*np.log(n)+.26)/2)
                seed = 63000+11*n+i+100*(family=='RGG-radius-order')
                graph,_,draws = geometric_graph(n,m,seed,family)
                yield graph, {'family':family,'name':f'{family}-{n}-{i}','generation_draws':draws},seed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('section',choices=('exact','lattice','real','real-other','rgg-mst','rgg-radius','er','sbm'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--only',nargs='+',default=())
    args=parser.parse_args()
    with args.output.open('w',encoding='utf-8') as out:
        if args.section == 'exact':
            rows = [cycle_statistics(n,57000+n) for n in (4,16,64,128,256,257,512,1024,1025,2048,4096,8192)]
            rows += [complete_statistics(n) for n in (4,16,64,256,1024,2048,8192)]
            rows += [multipartite_statistics(2,n//2) for n in (4,16,64,256,1024,2048,8192)]
            rows += [multipartite_statistics(4,n//4) for n in (16,64,256,1024,2048,8192)]
            rows.append(cycle_limit())
            for row in rows:
                print(json.dumps(row,allow_nan=False),file=out,flush=True)
            return
        for graph,record,seed in cases(args.section):
            if args.only and record['name'] not in args.only:
                continue
            row = study(graph,record,8 if len(graph)<=1024 else 6,seed)
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
            print(record['name'],len(graph),row['pairs_certified'],f"{row['warm_gain']:.4f}",flush=True)


if __name__ == '__main__':
    main()
