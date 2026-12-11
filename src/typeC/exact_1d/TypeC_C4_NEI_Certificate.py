"""Exact checks for the labelled one-dimensional ground states of C4."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import sqrt


PAIRS = tuple(combinations(range(4), 2))


def graph_distance(i, j):
    gap = abs(i-j)
    return min(gap, 4-gap)


def distances(x):
    return tuple(Fraction(abs(x[i]-x[j])) for i,j in PAIRS)


def stress(r):
    return sum((r_ij-graph_distance(i,j))**2 for (i,j),r_ij in zip(PAIRS,r))


def states():
    energies = Counter()
    distance_tables = set()
    for order in permutations(range(4)):
        x = [Fraction(0)]*4
        for k,vertex in enumerate(order):
            force = sum(graph_distance(vertex,j) for j in order[:k])
            force -= sum(graph_distance(vertex,j) for j in order[k+1:])
            x[vertex] = Fraction(force,4)
        assert all(x[i] <= x[j] for i,j in zip(order,order[1:]))
        r = distances(x)
        energy = stress(r)
        energies[energy] += 1
        if energy == 2:
            distance_tables.add(r)
    assert energies == {Fraction(2):16,Fraction(4):8}
    assert len(distance_tables) == 8
    return distance_tables


def verify():
    relative_variances = []
    for k, values in enumerate(zip(*states())):
        mean = sum(values)/8
        mean_squared = sum(r*r for r in values)/8
        relative_variance = mean_squared/(mean*mean)-1
        if graph_distance(*PAIRS[k]) == 1:
            assert (mean,mean_squared,relative_variance) == (1,Fraction(21,16),Fraction(5,16))
        else:
            assert (mean,mean_squared,relative_variance) == (Fraction(3,2),Fraction(19,8),Fraction(1,18))
        relative_variances.append(relative_variance)
    assert sum(relative_variances)/6 == Fraction(49,216)
    assert Fraction(21,16)-Fraction(19,8)/2 == Fraction(1,8)

    x = (-1,Fraction(-1,2),1,Fraction(1,2))
    y = (Fraction(1,2),-1,Fraction(-1,2),1)
    base,vertical = distances(x),distances(y)
    assert stress(base) == stress(vertical) == 2
    for (i,j),r,s in zip(PAIRS,base,vertical):
        assert (r*r+s*s)/2 == Fraction(5*graph_distance(i,j),4)
    quadratic = summand = Fraction(0)
    for (i,j),r,s in zip(PAIRS,base,vertical):
        d = graph_distance(i,j)
        quadratic += (1-d/r)*s*s
        summand += d*s**4/(4*r**3)
    assert quadratic == Fraction(-25,3) and summand == Fraction(12235,432)
    assert -quadratic/(2*summand) == Fraction(360,2447)
    assert quadratic**2/(4*summand) == Fraction(1500,2447)


if __name__ == '__main__':
    verify()
    print('8 labelled ground-state distance tables, stress 2, NEI 49/216')
    print('RMS of all eight: ',22-2*(sqrt(21)+sqrt(38)))
    print('RMS of two:       ',22-4*(sqrt(5)+sqrt(10)))
    print('Optimal square:   ',6-4*sqrt(2))
    print('Certified one-coordinate improvement at least 1500/2447')
