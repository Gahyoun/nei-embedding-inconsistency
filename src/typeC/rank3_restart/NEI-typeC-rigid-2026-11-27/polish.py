"""polish.py -- Newton polish of every terminal (rigid modes pinned), so that basin identity and the
Hessian are read at a true stationary point. Writes terminals_<net>_p<p>_pol.npz (2026-11-27)."""
import sys, os
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np, time
from multiprocessing import Pool
from run_terminals import stress_grad
from analyze import hessian, rigid_basis
H = os.path.dirname(os.path.abspath(__file__))

def newton(X, D):
    n, p = X.shape; F, g = stress_grad(X.ravel(), D, p)
    for it in range(40):
        if np.abs(g).max() < 1e-9: break
        Hm = hessian(X, D); G = rigid_basis(X); s = np.abs(np.diag(Hm)).mean()
        dx = np.linalg.solve(Hm + s * G @ G.T, -g); t = 1.0
        while t > 1e-6:
            Xn = X + t * dx.reshape(n, p); Fn, gn = stress_grad(Xn.ravel(), D, p)
            if Fn <= F + 1e-9 * abs(F): break
            t /= 2
        else: break
        X, F, g = Xn - Xn.mean(0), Fn, gn
    return X, F, np.abs(g).max()

if __name__ == '__main__':
    p = int(sys.argv[1]); seed = int(sys.argv[2])
    for net in ['sbm_strong', 'sbm_mod', 'er']:
        z = dict(np.load(os.path.join(H, f'terminals_{net}_p{p}_s{seed}.npz')))
        with Pool(8) as pool: out = pool.starmap(newton, [(x, z['D']) for x in z['X']])
        z['X'] = np.stack([o[0] for o in out]); z['F'] = np.array([o[1] for o in out]); z['gmax'] = np.array([o[2] for o in out])
        np.savez_compressed(os.path.join(H, f'terminals_{net}_p{p}_s{seed}_pol.npz'), **z)
        print(seed, net, p, 'gmax max', z['gmax'].max(), 'n>1e-8', int((z['gmax'] > 1e-8).sum()), flush=True)
