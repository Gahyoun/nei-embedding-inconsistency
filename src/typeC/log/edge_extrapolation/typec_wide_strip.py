"""Numerical simple folds of p=2 raw stress on open rectangular grids."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, LinAlgError, solve
from scipy.linalg.lapack import dgeqrf, dormqr, dsytrf, dsytrs
from scipy.optimize import minimize
from scipy.spatial.distance import pdist


class Grid:
    def __init__(self, width, length, placement):
        self.width, self.length, self.placement = width, length, placement
        self.n = width * length
        self.i, self.j = np.triu_indices(self.n, 1)
        xy = np.array(list(np.ndindex(width, length)))
        r, c = width // 2, length // 2
        if placement == 'middle':
            a, b = (r, 0), (r, length - 1)
        elif placement == 'edge':
            a, b = (0, 0), (0, length - 1)
        elif placement == 'interior4':
            a, b = (r, c - 2), (r, c + 2)
        else:
            raise ValueError(placement)
        self.endpoints = a, b
        to_a = abs(xy - a).sum(axis=1)
        to_b = abs(xy - b).sum(axis=1)
        self.d = abs(xy[self.i] - xy[self.j]).sum(axis=1).astype(float)
        self.s = self.d - np.minimum(to_a[self.i] + to_b[self.j], to_b[self.i] + to_a[self.j])
        self.hop = int(sum(abs(np.subtract(a, b))))
        self.i = self.i.astype(np.intp)
        self.j = self.j.astype(np.intp)

    def targets(self, w):
        return self.d - np.maximum(self.s - w, 0)

    def _sum(self, v):
        return (np.bincount(self.i, v, self.n) - np.bincount(self.j, v, self.n))

    def _laplacian(self, weights):
        block = np.zeros((self.n, self.n))
        block[self.i, self.j] = block[self.j, self.i] = -weights
        np.fill_diagonal(block, -block.sum(axis=1))
        return block

    def parts(self, x, w, order=2, v=None, targets=None):
        i, j, n = self.i, self.j, self.n
        u, t = x[0, i] - x[0, j], x[1, i] - x[1, j]
        r = np.sqrt(u*u + t*t)
        inv_r = 1 / np.maximum(r, 1e-12)
        u, t = u*inv_r, t*inv_r
        d = self.targets(w) if targets is None else targets
        dr = 2*(r-d)
        g = np.r_[self._sum(dr*u), self._sum(dr*t)]
        if order == 1:
            return (r-d) @ (r-d), g
        z = 2*d*inv_r
        H = np.empty((2*n, 2*n), order='F')
        H[:n, :n] = self._laplacian(2-z*t*t)
        H[n:, n:] = self._laplacian(2-z*u*u)
        H[n:, :n] = H[:n, n:] = self._laplacian(z*u*t)
        if order == 2:
            return g, H
        active = (self.s > w).astype(float)
        gw = np.r_[self._sum(-2*active*u), self._sum(-2*active*t)]
        h, k = v[0,i]-v[0,j], v[1,i]-v[1,j]
        parallel = u*h + t*k
        perp = -t*h + u*k
        hw_scale = -2*active*inv_r*perp
        hw = np.r_[self._sum(-t*hw_scale), self._sum(u*hw_scale)]
        if order == 3:
            return g, H, gw, hw
        z *= inv_r
        T = np.empty_like(H)
        T[:n, :n] = self._laplacian(z*(parallel*t*t-2*perp*u*t))
        T[n:, n:] = self._laplacian(z*(parallel*u*u+2*perp*u*t))
        T[n:, :n] = T[:n, n:] = self._laplacian(z*(-parallel*u*t+perp*(u*u-t*t)))
        return g, H, gw, hw, T

    def minimize(self, X, w):
        d = self.targets(w)
        def fg(x):
            return self.parts(x.reshape(2, -1), w, 1, targets=d)
        xr = X - X.mean(axis=1, keepdims=True)
        opt = minimize(fg, xr.ravel(), jac=True, method='L-BFGS-B',
                       options={'maxiter':420,'ftol':3e-15,'gtol':2e-8,'maxcor':18})
        return opt.x.reshape(2, -1), float(opt.fun), float(np.max(abs(opt.jac)))

    def gradient_and_mode(self, x, w, v):
        i, j = self.i, self.j
        u, t = x[0,i]-x[0,j], x[1,i]-x[1,j]
        r = np.sqrt(u*u+t*t)
        inv = 1/np.maximum(r,1e-12)
        u, t = u*inv, t*inv
        d = self.targets(w)
        z = 2*(r-d)
        h, k = v[0,i]-v[0,j], v[1,i]-v[1,j]
        perp = 2*d*inv*(-t*h+u*k)
        return (np.r_[self._sum(z*u), self._sum(z*t)],
                np.r_[self._sum(2*h+t*perp), self._sum(2*k-u*perp)])


class Gauge:
    def __init__(self, x):
        self.n = x.shape[1]
        x = x-x.mean(axis=1,keepdims=True)
        n = self.n
        tangent = np.stack([np.r_[np.ones(n), np.zeros(n)], np.r_[np.zeros(n), np.ones(n)],
                            np.r_[-x[1], x[0]]], axis=1)
        self.q, self.tau, _, code = dgeqrf(tangent)
        if code:
            raise ValueError(code)
        self.base = x

    def rotate(self, a, side, transpose):
        side, transpose = side.encode(), transpose.encode()
        _, wk, _ = dormqr(side, transpose, self.q, self.tau, a, -1)
        out, _, code = dormqr(side, transpose, self.q, self.tau, a, int(wk[0]), overwrite_c=True)
        if code:
            raise ValueError(code)
        return out

    def reduced(self, a):
        if a.ndim == 1:
            return self.rotate(a[:, None], 'L', 'T')[3:, 0]
        return self.rotate(self.rotate(a, 'L', 'T'), 'R', 'N')[3:, 3:]

    def lifted(self, a):
        return self.rotate(np.r_[np.zeros(3), a][:, None], 'L', 'N')[:, 0].reshape(2, -1)


def bordered_step(g, H, gw, q, hw, T):
    n = len(g)
    K = np.empty((n+1, n+1), order='F')
    K[:n,:n], K[:n,n], K[n,:n], K[n,n] = H, q, q, 0
    rhs = np.zeros((n+1,4))
    rhs[:n,0], rhs[:n,1], rhs[n,2], rhs[:n,3], rhs[n,3] = -g, -gw, 1, -H@q, (1-q@q)/2
    L, pivots, code = dsytrf(K, lwork=64*(n+1), overwrite_a=True)
    if code:
        raise LinAlgError(f'symmetric factorization failed at {code}')
    inv, code = dsytrs(L,pivots,rhs,overwrite_b=True)
    if code:
        raise LinAlgError(f'bordered solve failed at {code}')
    x0, xw, xq, v0 = inv[:-1,:].T
    l0, lw, lq, lv = inv[-1,:]
    m = T@xq
    dw, alpha = np.linalg.solve([[lw, lq], [m@xw+xq@hw, m@xq]], [-l0, lv-m@x0])
    dx = x0+xw*dw+xq*alpha
    dv, code = dsytrs(L,pivots,np.r_[-T@dx-hw*dw, 0.][:,None],overwrite_b=True)
    if code:
        raise LinAlgError(f'bordered solve failed at {code}')
    dv = v0 + dv[:-1,0]
    return dx, dv, dw


def solve_fold(grid, x, w, hint=None, limit=26, verify=True, diagnostics=None):
    def failure(stage, **values):
        if diagnostics is not None:
            diagnostics.update(stage=stage,w=float(w),**values)
        return None

    A = Gauge(x)
    g, H = grid.parts(A.base, w)
    H = A.reduced(H)
    e, v = eigh(H, subset_by_index=(0, 2), check_finite=False)
    if e[0]<-max(1e-4, .004*grid.n) and hint is None:
        return failure('indefinite initial Hessian',curvatures=e.tolist())
    q = v[:,0]
    if hint is not None:
        q2 = A.reduced(hint.ravel())
        overlaps = np.abs(v.T @ q2)
        if overlaps.max() > .3*np.linalg.norm(q2):
            q = v[:,overlaps.argmax()]
    y = np.zeros_like(q)
    for iteration in range(limit):
        X = A.base+A.lifted(y)
        g, H, gw, hw, T = grid.parts(X, w, 4, A.lifted(q))
        g, H, gw, hw, T = map(A.reduced, (g, H, gw, hw, T))
        F = np.r_[g, H@q, q@q-1]
        error = np.linalg.norm(F)
        if np.max(np.abs(F)) < 4e-8:
            break
        try:
            dy, dq, dw = bordered_step(g, H, gw, q, hw, T)
        except (LinAlgError, ValueError):
            return failure('bordered system',iteration=iteration,error=float(error))
        step = min(1., 0.18*grid.hop/max(abs(dw), 1e-12), 1.25/max(np.linalg.norm(dq), 1e-12))
        for _ in range(9):
            z, s, cost = y+step*dy, q+step*dq, w+step*dw
            if 1 < cost < grid.hop:
                Z = A.base + A.lifted(z)
                gg, hv = grid.gradient_and_mode(Z, cost, A.lifted(s))
                FF = np.r_[A.reduced(gg), A.reduced(hv), s@s-1]
                if np.linalg.norm(FF) < (1-0.04*step)*error:
                    y,q,w = z,s,cost
                    break
            step *= 0.5
        else:
            return failure('line search',iteration=iteration,error=float(error))
    else:
        return failure('iteration limit',error=float(error))
    # Recompute eigenvalues in the gauge orthogonal to rigid motion at X.
    B = Gauge(X)
    curv, modes = eigh(B.reduced(grid.parts(X,w)[1]), subset_by_index=(0,2), check_finite=False)
    mode = B.lifted(modes[:,0])
    gv,hv,gw,_,T = grid.parts(X,w,4,mode)
    fold_gradient = float(max(abs(gv)))
    mode_residual = float(max(abs(hv@mode.ravel())))
    a = mode.ravel() @ gw
    b = mode.ravel() @ T @ mode.ravel()
    gap = float(np.min(abs(w-np.unique(np.r_[1,grid.hop,grid.s[(grid.s>1)&(grid.s<grid.hop)]]))))
    rr = pdist(X.T)
    if (curv[1]<1e-5 or abs(curv[0])>2e-6 or abs(a)<1e-5 or abs(b)<1e-5
        or gap<3e-6 or rr.min()<1e-6 or fold_gradient>2e-6 or mode_residual>2e-6):
        return failure('fold verification',curvatures=curv.tolist(),a=float(a),b=float(b),
                       kink_gap=gap,min_distance=float(rr.min()),gradient=fold_gradient,mode_residual=mode_residual)
    del H, T, hv
    delta = min(1e-4, gap/5) * -np.sign(a*b)
    confirmation = []
    if verify:
        for sign in (np.sign(b), -np.sign(b)):
            Y = X + sign*np.sqrt(-2*a*delta/b)*mode
            for _ in range(12):
                gv,hv = grid.parts(Y,w+delta)
                gr = B.reduced(gv)
                if max(abs(gr))<7e-9:
                    break
                dr = solve(B.reduced(hv), gr, assume_a='sym', check_finite=False)
                Y -= B.lifted(dr)
            else:
                return failure('neighboring branch correction',cost=float(w+delta))
            CY = Gauge(Y).reduced(hv)
            ey = eigh(CY, subset_by_index=(0,1), eigvals_only=True, check_finite=False)
            if ey[0]*sign*b <= 1e-8 or ey[1] < 1e-5 or max(abs(gv))>2e-6:
                return failure('neighboring branch inertia',cost=float(w+delta),curvatures=ey.tolist())
            confirmation.append(float(ey[0]))
    d = grid.targets(w)
    return dict(w=float(w), q=float(w/(grid.length-1)), hop_ratio=float(w/grid.hop), a=float(a), b=float(b),
                curvature=curv.tolist(), residual=float(max(fold_gradient,max(abs(F)))),
                fold_mode_residual=mode_residual,
                stable_side=int(np.sign(delta)), gap=gap, branch_curvature=confirmation,
                branch_w=float(w+delta), iteration=iteration, stress=float(np.sum((rr-d)**2)),
                eta=float(np.linalg.norm(grid.d-d)/np.linalg.norm(grid.d)), positions=X.T.tolist(), mode=mode.T.tolist())


def transfer(array, width, length, placement, scale):
    source = np.asarray(array)
    W, L, _ = source.shape
    if placement == 'edge':
        rs = np.arange(width)*(W-1)/(width-1)
    else:
        rs = np.interp(np.arange(width), [0,width//2,width-1], [0,W//2,W-1])
    if placement == 'interior4':
        cols = np.interp(np.arange(length), [0,length//2-2,length//2+2,length-1], [0,L//2-2,L//2+2,L-1])
    else:
        cols = np.linspace(0,L-1,length)
    out = []
    for r in rs:
        j = min(int(r),W-2)
        row = source[j]*(1-(r-j))+source[j+1]*(r-j)
        out.append(np.stack([np.interp(cols,np.arange(L),p) for p in row.T], axis=1))
    return np.array(out).reshape(-1,2).T*scale


def seeds(width,length,placement,references):
    for record in references:
        W,L = record['width'],record['length']
        for f in record['folds'][:3]:
            layout = np.array(f['positions']).reshape(W,L,2)
            scaling = (length-1)/(L-1) if placement!='interior4' else (length/L)**.38
            X = transfer(layout,width,length,placement,scaling)
            # A displacement along the previously certified soft mode stays on
            # the side of the minimum as the old cost is lowered.
            amount = np.sign(f['b']) * np.asarray(f['mode']).reshape(W,L,2)
            mode = transfer(amount,width,length,placement,1.)
            mode /= max(np.linalg.norm(mode),1e-12)
            guess = f['w']*scaling if placement!='interior4' else f['w']
            yield X, mode, guess, [W,L,record['placement'],f['w']]


def investigate(case, references, budget, direct=0):
    width,length,placement = case
    grid = Grid(*case)
    rng = np.random.default_rng(812825+813*width+761*length+9*('middle','edge','interior4').index(placement))
    folds, tried, seen = [],0,[]

    def record(f, source, w0, method):
        if f is None or f['stable_side']!=-1:
            return
        if any(abs(f['w']-row['w'])<1e-5 and abs(f['stress']-row['stress'])<1e-3 for row in folds):
            return
        f.update(source=source, start_w=float(w0), method=method)
        folds.append(f)

    seed_list = list(seeds(*case,references))
    for X, mode, guess, source in seed_list[:direct]:
        w0 = float(np.clip(guess, 1.015, grid.hop-.015))
        tried += 1
        record(solve_fold(grid,X,w0,mode,limit=19),source,w0,'direct transfer')
    shifts = [0.025,0.075,0.14,0.005,-.025,.25]
    for shift in shifts:
        for X, mode, guess, source in seed_list:
            if tried>=budget:
                break
            w0 = np.clip(guess - shift*grid.hop, 1.015, grid.hop-.015)
            Y, F, grad = grid.minimize(X+(.10+.018*grid.hop)*mode,w0)
            if grad>max(.002,grid.n*1e-5):
                continue
            if any(abs(w0-w1)<1e-6 and abs(F-F1)<1e-5 for w1,F1 in seen):
                continue
            seen.append((w0,F))
            tried += 1
            f = solve_fold(grid,Y,w0)
            record(f,source,w0,'transfer')
        if tried>=budget or (folds and shift>=.075):
            break
    if not folds:
        for ix in range(budget):
            if placement == 'interior4':
                w0 = [2.45,3.35,2.85,1.5,3.65,3.05][ix%6]
            else:
                w0 = max(1.015,grid.hop*[.51,.62,.42,.69,.32,.57][ix%6])
            Z = rng.normal(size=(2,grid.n))
            if seed_list and ix%2:
                Z = seed_list[ix%len(seed_list)][0] + .11*grid.hop*Z
            Y,F,grad = grid.minimize(Z,w0)
            if grad>max(.002,grid.n*1e-5):
                continue
            tried += 1
            record(solve_fold(grid,Y,w0), None,w0,'restart')
            if folds:
                break
    return dict(width=width,length=length,placement=placement,n=grid.n,ell=grid.hop,ends=grid.endpoints,
                attempts=tried,folds=sorted(folds,key=lambda f:-f['w']))


def load(paths):
    names = {'mid-ends':'middle','edge-ends':'edge','interior-span4':'interior4'}
    rows=[]
    for path in paths:
        if path.exists():
            for line in path.read_text(encoding='utf8').splitlines():
                row = json.loads(line)
                row['placement'] = names.get(row['placement'],row['placement'])
                if row['folds']:
                    rows.append(row)
    return rows


def select(case, rows, max_sources):
    W,L,placement = case
    same = [r for r in rows if r['placement']==placement and (r['width'],r['length'])!=(W,L)]
    def distance(r):
        # Nearest normalized length is useful across widths; preserve at least
        # one same-width continuation when a smaller strip has been solved.
        w,l = r['width'],r['length']
        return (1 if w!=W else 0) + 1.8*abs(np.log(l/L)) + .14*abs(w-W)
    selected = {}
    for r in sorted(same,key=distance):
        selected.setdefault((r['width'],r['length']),r)
    return list(selected.values())[:max_sources]


def mode_fraction(row, fold):
    mode = np.asarray(fold['mode']).reshape(row['width'],row['length'],2)
    weight = np.sum(mode**2,axis=(0,2))
    return float(weight.sum()**2/(weight@weight)/row['length'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--reference',type=Path,nargs='*',default=[])
    p.add_argument('--widths',type=int,nargs='+',default=[4,5,6])
    p.add_argument('--lengths',type=int,nargs='+',required=True)
    p.add_argument('--placements',nargs='+',default=['middle','edge','interior4'])
    p.add_argument('--budget',type=int,default=8)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--sources',type=int,default=4)
    p.add_argument('--direct',type=int,default=0)
    p.add_argument('--mode-fraction',type=float)
    a=p.parse_args()
    rows=load(a.reference)
    if a.mode_fraction is not None:
        for row in rows:
            row['folds'] = [f for f in row['folds'] if mode_fraction(row,f)>=a.mode_fraction]
        rows = [row for row in rows if row['folds']]
    tasks=[(w,l,z) for w in a.widths for l in a.lengths for z in a.placements]
    with ProcessPoolExecutor(max_workers=a.workers) as pool,a.output.open('w',encoding='utf8') as out:
        jobs=[pool.submit(investigate,c,select(c,rows,a.sources),a.budget,a.direct) for c in tasks]
        for job in as_completed(jobs):
            r=job.result()
            out.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
            out.flush()
            print(*(r[k] for k in ['width','length','placement','attempts']),
                  [round(f['w'],7) for f in r['folds']],flush=True)


if __name__=='__main__':
    main()
