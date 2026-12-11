"""Converse counterexample for the one-dimension-up theorem: weighted triangle with edge costs 1, 1, 3/2.
1D: exact order enumeration (rationals); 2D: exact realization; lift path F(t) of the middle vertex."""
import itertools
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import minimize_scalar
D = {(0, 1): Fr(1), (1, 2): Fr(1), (0, 2): Fr(3, 2)}
for perm in itertools.permutations(range(3)):
    if perm[0] > perm[-1]: continue
    m = perm[1]; e0, e1 = sorted(set(range(3)) - {m})
    e = D[tuple(sorted((e0, m)))] + D[tuple(sorted((m, e1)))] - D[(e0, e1)]
    print('order', perm, 'F1 =', e * e / 3)          # three-point line: residuals e/3 each
# 1D optimum x = (0, 5/6, 5/3); omega_ij = 1 - D_ij/r_ij = (-1/5, -1/5, +1/10)
w = {(0, 1): Fr(-1, 5), (1, 2): Fr(-1, 5), (0, 2): Fr(1, 10)}
z = (0, 1, 0)
print('transverse curvature of lifting vertex 2:', sum(v * (z[i] - z[j]) ** 2 for (i, j), v in w.items()), '(F ~ 1/12 - (2/5) t^2)')
F = lambda t: minimize_scalar(lambda a: 2 * (np.hypot(a, t) - 1) ** 2 + (2 * a - 1.5) ** 2, bounds=(0, 2), method='bounded', options=dict(xatol=1e-12)).fun
print('F(0) =', F(0.0), ' F(t*) =', F(np.sqrt(1 - 0.75 ** 2)), ' t* =', np.sqrt(7) / 4)
