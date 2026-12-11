"""Exact arithmetic checks for the five-vertex Type C example.

The proof uses unit-weight raw stress and the centered Gram cone. These
checks isolate the transition and verify the energy bound and one endpoint
tangent certificate used in the proof. No numerical minimizer is imported.
"""

from fractions import Fraction as F
from itertools import combinations
from math import isqrt


PAIRS = tuple(combinations(range(5), 2))


def sqrt_interval(x, digits=30):
    scale = 10**digits
    k = isqrt(x.numerator * scale**2 // x.denominator)
    return F(k, scale), F(k + 1, scale)


def gap_interval(c):
    # omega is the small root of (3-c)(1+omega^2)=(c^2+11)omega.
    b = c*c + 11
    lo, hi = sqrt_interval(b*b - 4*(3-c)**2)
    left, right = 2*(3-c)/(b+hi), 2*(3-c)/(b+lo)

    def gap(omega):
        return 4*omega*(2+omega)/(1-omega)**2 - (c-1)**2

    return gap(left), gap(right)


def pair_intervals(a, b, height_outer, height_inner, c, hub=1):
    x = ((0, 0), (a, height_outer), (b, -height_inner),
         (-b, -height_inner), (-a, height_outer))
    targets = {(0, i): hub for i in range(1, 5)}
    targets.update({(1, 4): c, (1, 3): 2, (2, 4): 2})
    result = []
    for i, j in PAIRS:
        s = sum((x[i][k] - x[j][k])**2 for k in (0, 1))
        lo, hi = sqrt_interval(F(s))
        result.append((i, j, s, F(targets.get((i, j), 1)), lo, hi))
    return result


def stress_interval(data):
    low = high = F(0)
    for _, _, _, target, lo, hi in data:
        left, right = (lo-target)**2, (hi-target)**2
        low += 0 if lo <= target <= hi else min(left, right)
        high += max(left, right)
    return low, high


def laplacian_add(matrix, i, j, weight):
    matrix[i][i] += weight
    matrix[j][j] += weight
    matrix[i][j] -= weight
    matrix[j][i] -= weight


def positive_ldl(matrix):
    for k in range(len(matrix)):
        pivot = matrix[k][k]
        assert pivot > 0
        for i in range(k+1, len(matrix)):
            for j in range(k+1, len(matrix)):
                matrix[i][j] -= matrix[i][k]*matrix[k][j]/pivot


def verify():
    c_left = F('1.8738429930480792')
    c_right = F('1.8738429930480793')
    assert gap_interval(c_left)[0] > 0 > gap_interval(c_right)[1]

    # At these coordinates only the (1,4) loss depends on c. Its maximum
    # for c in [37/20,2] is attained at 37/20.
    universal_trial = pair_intervals(F(1), F(4,7), F(1,6), F(5,6), F(37,20))
    assert stress_interval(universal_trial)[1] < F(1,10)

    # c=2. The following tangent plane is valid at the rational trial T
    # with r14(T)=2, whether or not T is stationary. For centered G with
    # stress at most 1/10, tr(G)=sum_ij(r_ij^2)/5 < 11.
    pinned = pair_intervals(F(1), F('.573974'), F('.168605'), F('.822366'), F(2))
    mu, epsilon = F('.036764'), F('.00001')
    ldl = [[epsilon if i == j else F(0) for j in range(5)] for i in range(5)]
    tangent_at_trial_upper = F(0)
    for i, j, s, target, lower, _ in pinned:
        laplacian_add(ldl, i, j, 1-target/lower)
        tangent_at_trial_upper += s - target*lower
    laplacian_add(ldl, 1, 4, mu)
    positive_ldl(ldl)
    lower_bound = stress_interval(pinned)[0] - tangent_at_trial_upper - 4*mu - 11*epsilon
    assert lower_bound > F('.0737')

    # A feasible competitor with r14>2 beats the restricted lower bound.
    free = pair_intervals(F('1.025'), F('.570'), F('.142'), F('.828'), F(2))
    assert stress_interval(free)[1] < F('.0703')


if __name__ == '__main__':
    verify()
    print('1.8738429930480792 < c_* < 1.8738429930480793')
    print('Uniform trial stress < 0.1 on [1.85, 2]')
    print('At c=2: stress > 0.0737 if r14 <= 2; a feasible trial has stress < 0.0703')
