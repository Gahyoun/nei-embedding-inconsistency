"""Unconstrained p=2m/3 raw-stress searches with the hub fixed at zero."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def triangle(m):
    theta = np.arange(3)*2*np.pi/3
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    radius = (1+2*np.sqrt(3)+(m-3)*np.sqrt(2))/(m+1)
    return radius*np.kron(np.eye(m//3), directions)


def value_gradient(x, pairs, target):
    p = x.shape[1]
    full = np.vstack((np.zeros(p), x))
    i, j = pairs
    displacement = full[i]-full[j]
    distance = np.linalg.norm(displacement, axis=1)
    residual = distance-target
    g = 2*(residual/np.maximum(distance, 1e-15))[:,None]*displacement
    grad = np.zeros_like(full)
    np.add.at(grad, i, g)
    np.add.at(grad, j, -g)
    return residual@residual, grad[1:]


def run(m, count):
    rng = np.random.default_rng(8123+m)
    x0 = triangle(m)
    p = x0.shape[1]
    pairs = np.triu_indices(m+1,1)
    target = np.where(pairs[0] == 0, 1., 2.)
    f0 = value_gradient(x0, pairs, target)[0]

    def fun(flat):
        f, gradient = value_gradient(flat.reshape(m,p), pairs,target)
        return f, gradient.ravel()

    best = f0
    best_x = x0
    by_kind = {}
    optima = {}
    for kind in ("normal", "broad_radial", "triangle_perturbation", "projection", "long_pair"):
        hits = 0
        values = []
        for _ in range(count):
            z = rng.normal(size=(m,p))
            if kind == "broad_radial":
                z *= np.exp(rng.normal(0,1.2,size=(m,1)))
            elif kind == "triangle_perturbation":
                z = x0+rng.uniform(.05,1)*z
            elif kind == "projection":
                q,_ = np.linalg.qr(rng.normal(size=(m,p)))
                z = q + .2*z
            elif kind == "long_pair":
                z[0] = -z[1]*rng.uniform(1.,2.5)
            sol = minimize(fun, z.ravel(), jac=True, method="L-BFGS-B",
                           options=dict(ftol=2e-15,gtol=2e-10,maxiter=1300,maxcor=15))
            values.append(float(sol.fun))
            hits += int(abs(sol.fun-f0)<1e-8)
            rounded = round(float(sol.fun),8)
            optima[rounded] = optima.get(rounded,0)+1
            if sol.fun < best:
                best,best_x = sol.fun,sol.x.reshape(m,p).copy()
        by_kind[kind] = dict(hits=hits, min=min(values), max=max(values))
    return dict(m=m,p=p,triangle=float(f0),best=float(best),best_x=best_x.tolist(),by_kind=by_kind,
                optima=sorted(optima.items()))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--count",type=int,default=100)
    args=ap.parse_args()
    results=[]
    for m in (6,9,12):
        row=run(m,args.count)
        results.append(row)
        print({k:v for k,v in row.items() if k != "best_x"},flush=True)
        args.output.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
