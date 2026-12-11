"""ring2chord_p2.py -- more planar restarts (seeds 60000+, 600 runs) for C_32+(0,8)+(6,18) to test the planar best 416.4876."""
import os, sys, numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ring2chord import Dmat, R0
if __name__ == '__main__':
    sys.path.insert(0, R0); os.chdir(R0)
    from fix_k1_n75 import solve as gsolve
    from wbridge import solve
    from multiprocessing import Pool
    D = Dmat(32, [(0, 8), (6, 18)]); W = np.ones_like(D) - np.eye(32)
    with Pool(3) as pool:
        for name, fn in (('orig', solve), ('guard', gsolve)):
            o = pool.map(fn, [(D, W, 2, 60_000 + s) for s in range(300)])
            F = np.array([x[1] for x in o if np.isfinite(x[1]) and x[2] < 1e-7])
            lv = np.unique(np.round(F, 4))
            print(name, 'valid', len(F), 'min', F.min(), 'share at min', np.mean(F < F.min() + 1e-7), 'lowest levels', lv[:6], flush=True)
