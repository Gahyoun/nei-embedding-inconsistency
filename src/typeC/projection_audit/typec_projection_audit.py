"""Replay the three Type C controls and certify stress bounds with rational arithmetic."""

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import networkx as nx
import numpy as np
import scipy

COORDINATE_SCALE = 10**12
DISTANCE_SCALE = 10**14
LAPLACIAN_SCALE = 10**13
BOUND_SCALE = 10**12
CASES = ("grid64", "er64", "shortcut12_k5")


def sqrt_interval(value):
    units = math.isqrt(value.numerator * DISTANCE_SCALE**2 // value.denominator)
    return Fraction(units, DISTANCE_SCALE), Fraction(units + 1, DISTANCE_SCALE)


def rational_coordinates(coordinates):
    return np.asarray(np.rint(coordinates * COORDINATE_SCALE), dtype=np.int64).astype(object)


def distance_intervals(coordinates, pairs):
    denominator = COORDINATE_SCALE**2
    return [
        sqrt_interval(Fraction(sum(value**2 for value in coordinates[i] - coordinates[j]), denominator))
        for i, j in pairs
    ]


def stress_interval(intervals, targets):
    lower = Fraction(0)
    upper = Fraction(0)
    for d, (a, b) in zip(targets, intervals, strict=True):
        squares = ((a - d)**2, (b - d)**2)
        lower += 0 if a <= d <= b else min(squares)
        upper += max(squares)
    return lower, upper


def bareiss_pivot_signs(matrix):
    """Signs of diagonal factors from integer-preserving symmetric elimination."""
    a = [row.copy() for row in matrix]
    previous = 1
    for k, row in enumerate(a):
        pivot = row[k]
        if pivot == 0:
            yield 0
            return
        yield 1 if (pivot > 0) == (previous > 0) else -1
        for i in range(k + 1, len(a)):
            for j in range(i, len(a)):
                numerator = a[i][j] * pivot - row[i] * row[j]
                a[i][j], remainder = divmod(numerator, previous)
                if remainder:
                    raise ArithmeticError("Bareiss division must be exact")
        previous = pivot


def lower_laplacian(pairs, targets, distance_lowers, n):
    laplacian = [[0 for _ in range(n)] for _ in range(n)]
    for (i, j), d, q_lower in zip(pairs, targets, distance_lowers, strict=True):
        weight = math.floor(LAPLACIAN_SCALE * (1 - d / q_lower))
        laplacian[i][i] += weight
        laplacian[j][j] += weight
        laplacian[i][j] -= weight
        laplacian[j][i] -= weight
    return laplacian


def laplacian_shift(laplacian):
    eigenvalue = np.linalg.eigvalsh(np.array(laplacian, dtype=float))[0]
    shift = max(1, math.ceil(-eigenvalue) + 2)
    while True:
        shifted = [row.copy() for row in laplacian]
        for i in range(len(laplacian)):
            shifted[i][i] += shift
        if all(sign > 0 for sign in bareiss_pivot_signs(shifted)):
            return Fraction(shift, LAPLACIAN_SCALE)
        shift *= 2


def gram_eigenvalue_lowers(coordinates):
    n = len(coordinates)
    centered = n * coordinates - coordinates.sum(axis=0)
    covariance = centered.T @ centered
    diagonal = sorted((int(v) for v in np.diag(covariance)), reverse=True)
    radius = max(sum(abs(v) for v in row) - abs(row[i]) for i, row in enumerate(covariance))
    return [Fraction(max(v - radius, 0), (n * COORDINATE_SCALE)**2) for v in diagonal]


def gram_tails_lower(coordinates):
    squares = [value**2 for value in gram_eigenvalue_lowers(coordinates)]
    tail = sum(squares)
    for square in squares:
        yield tail
        tail -= square


def rank_upper_certificate(coordinates, pairs, targets, r_uppers):
    """Localize the optimal Gram matrix and certify positive stress eigenvalues."""
    n = len(coordinates)
    intervals = distance_intervals(coordinates, pairs)
    laplacian = lower_laplacian(pairs, targets, (a for a, _ in intervals), n)
    epsilon = laplacian_shift(laplacian)
    beta = min(d / (b * (r + b)**2)
               for d, r, (_, b) in zip(targets, r_uppers, intervals, strict=True))
    singular_lower = sqrt_interval(gram_eigenvalue_lowers(coordinates)[-1])[0]
    if not singular_lower:
        return n - 1, None

    # S = (I - P)(Omega_lower + epsilon I)(I - P) is a PSD
    # complement to the rounded trial Gram matrix. Bound ||Omega - S||_F.
    q_rounding_error = 2 * sum(
        1 - d / b + Fraction(laplacian[i][j], LAPLACIAN_SCALE)
        for (i, j), d, (_, b) in zip(pairs, targets, intervals, strict=True)
    )
    lx = np.array(laplacian, dtype=object) @ coordinates
    lx_squared = Fraction(sum(value**2 for value in lx.ravel()), (LAPLACIAN_SCALE * COORDINATE_SCALE)**2)
    projection_error = 3 * sqrt_interval(lx_squared)[1] / singular_lower
    gram_radius = (q_rounding_error + epsilon * sqrt_interval(Fraction(n))[1] + projection_error) / (2 * beta)

    # A pair squared distance is the Gram quadratic form on e_i-e_j.
    r_squares_lower = [a**2 - 2 * gram_radius for a, _ in intervals]
    if min(r_squares_lower) <= 0:
        return n - 1, gram_radius
    r_lowers = [sqrt_interval(value)[0] for value in r_squares_lower]
    if min(r_lowers) <= 0:
        return n - 1, gram_radius
    near_laplacian = lower_laplacian(pairs, targets, r_lowers, n)
    # Fix the last vertex to zero and subtract a positive diagonal unit.
    reduced = [row[:-1] for row in near_laplacian[:-1]]
    for i, row in enumerate(reduced):
        row[i] -= 1
    positive = sum(sign > 0 for sign in bareiss_pivot_signs(reduced))
    return n - 1 - positive, gram_radius


def certify(distances, principal_coordinates, planar_trials):
    n = len(distances)
    pairs = list(itertools.combinations(range(n), 2))
    targets = [int(distances[i, j]) for i, j in pairs]
    c = sum(d**2 for d in targets)
    high = rational_coordinates(principal_coordinates)
    intervals = distance_intervals(high, pairs)
    upper_high = stress_interval(intervals, targets)[1]
    planar_upper_bounds = {
        label: stress_interval(distance_intervals(rational_coordinates(x), pairs), targets)[1]
        for label, x in planar_trials.items()
    }
    upper_planar = min(planar_upper_bounds.values())
    laplacian = lower_laplacian(pairs, targets, (a for a, _ in intervals), n)
    epsilon = laplacian_shift(laplacian)
    lower_high = sum(d**2 - d * q_high for d, (_, q_high) in zip(targets, intervals, strict=True))
    lower_high -= epsilon * Fraction(c, n)

    error_upper = sqrt_interval(upper_planar)[1]
    triangle_error_upper = sqrt_interval(2 * upper_planar / (n - 2))[1]
    distance_sums = distances.sum(axis=1)
    r_uppers = []
    for (i, j), d in zip(pairs, targets, strict=True):
        triangle_mean = Fraction(int(distance_sums[i] + distance_sums[j]) - 2 * d, n - 2)
        r_uppers.append(min(d + error_upper, triangle_mean + triangle_error_upper))
    beta = min(d / (b * (r + b)**2)
               for d, r, (_, b) in zip(targets, r_uppers, intervals, strict=True))
    tails = list(gram_tails_lower(high))
    lower_planar = lower_high + 2 * beta * tails[2]
    # For each p >= 2 the same planar trial is feasible, so the bound on
    # each optimum's pair distance used to compute beta remains valid.
    last_excluded_rank = max((p for p, tail in enumerate(tails) if p >= 2
                              and lower_high + 2 * beta * tail > upper_high), default=1)
    rank_lower = last_excluded_rank + 1
    rank_upper, gram_radius = rank_upper_certificate(high[:, :rank_lower], pairs, targets, r_uppers)
    if lower_planar > upper_planar or lower_high > upper_high or rank_lower > rank_upper:
        raise ArithmeticError("A verified lower bound exceeds a feasible upper bound")

    def down(x):
        return str(Fraction(math.floor(x * BOUND_SCALE), BOUND_SCALE))

    def up(x):
        return str(Fraction(math.ceil(x * BOUND_SCALE), BOUND_SCALE))

    return {
        "collapse_stress": c,
        "low_high": down(lower_high),
        "up_high": up(upper_high),
        "low_planar": down(lower_planar),
        "up_planar": up(upper_planar),
        "gap_lower": down(max(0, lower_planar - upper_high)),
        "gap_upper": up(upper_planar - lower_high),
        "optimal_rank_lower": rank_lower,
        "optimal_rank_upper": rank_upper,
        "optimal_gram_frobenius_radius_upper": None if gram_radius is None else up(gram_radius),
        "gap_lower_at_last_excluded_rank": down(max(0, lower_high + 2 * beta * tails[last_excluded_rank] - upper_high)),
        "planar_upper_by_trial": {label: up(value) for label, value in planar_upper_bounds.items()},
        "laplacian_shift": str(epsilon),
        "beta_lower": down(beta),
        "gram_tail_squared_lower": down(tails[2]),
    }


def rank_three_certificate(coordinates):
    from scipy.optimize import root
    from typec_check import certify as interval_check
    from typec_check import data, derivatives, fix_gauge

    incidence, targets = data(12, 5)
    x, mask = fix_gauge(coordinates)
    free = mask.ravel()

    def derivatives_in_gauge(values):
        x[mask] = values
        _, gradient, hessian, _ = derivatives(x, incidence, targets, second=True)
        return gradient[free], hessian[np.ix_(free, free)]

    solution = root(derivatives_in_gauge, x[mask], jac=True, tol=3e-11)
    _, hessian = derivatives_in_gauge(solution.x)
    proof = io.StringIO()
    with contextlib.redirect_stdout(proof):
        interval_check(x, mask, incidence, targets, hessian, min_gram_bound="0.025")
    return x - x.mean(axis=0), proof.getvalue().strip()


def replay(case, core, archived):
    if case == "shortcut12_k5":
        graph = nx.path_graph(12)
        graph.add_edge(0, 5)
        restarts, reference = 64, None
    else:
        family = {"grid64": "grid", "er64": "ER"}[case]
        graph = core.make(family, 64, seed=0)
        reference = next(row for row in archived
                         if row["N"] == 64 and row["fam"] == family and row["gamma"] == 0)
        restarts = reference["R"]
    d = core.dist(graph)
    n = len(d)
    problem = core.Prob(d, 0)
    random_trials = []
    for seed in range(100, 100 + restarts):
        initial = np.random.default_rng(seed).uniform(size=(n, 2)) * np.sqrt(n)
        smooth = problem.smacof(initial, iters=1500, tol=1e-9)
        trial, value = problem.polish(smooth, maxiter=2500)
        random_trials.append((value, trial))
    best_value, best = min(random_trials, key=lambda item: item[0])
    rng = np.random.default_rng(7)
    dimension = 3 if reference is None else n - 1
    initial = np.column_stack([best, rng.standard_normal((n, dimension - 2)) * 1e-2 * np.sqrt(n)])
    high, _ = problem.polish(problem.smacof(initial))
    rank_proof = None
    if case == "shortcut12_k5":
        high, rank_proof = rank_three_certificate(high)
    left, singular_values, _ = np.linalg.svd(high - high.mean(axis=0), full_matrices=False)
    principal = left * singular_values
    raw = principal[:, :2]
    i, j = np.triu_indices(n, 1)
    r = np.linalg.norm(raw[i] - raw[j], axis=1)
    a = np.dot(d[i, j], r) / np.dot(r, r)
    scaled = a * raw
    polished, _ = problem.polish(problem.smacof(scaled, iters=1500, tol=1e-9), maxiter=2500)
    trials = {"raw_projection": raw, "scaled_projection": scaled,
              "planar_reoptimization": polished, "random_restart_best": best}

    q = np.linalg.norm(high[i] - high[j], axis=1)
    omitted_squared = np.sum((principal[i, 2:] - principal[j, 2:])**2, axis=1)
    prices = d[i, j] / q * (r - q)**2
    residual = np.sum((1 - d[i, j] / q) * (r**2 - q**2))
    high_stress = core.stress(high, d, problem.W)
    stress_by_trial = {label: core.stress(x, d, problem.W) for label, x in trials.items()}
    metadata = {
        "n": n, "m": graph.number_of_edges(), "gamma": 0,
        "coordinate_dimension": dimension,
        "sv_relative_threshold": 1e-3, "effective_rank": int(sum(singular_values > 1e-3 * singular_values[0])),
        "singular_values": singular_values.tolist(),
        "gradient_norm": float(np.linalg.norm(problem.fg(high.ravel(), dimension)[1])),
        "high_stress": high_stress, "projection_scale": a, "planar_stress_by_trial": stress_by_trial,
        "stress_by_random_trial": [value for value, _ in random_trials],
        "stationary_formula_projection_cost": float(prices.sum()),
        "stationarity_residual_in_projection": float(residual),
        "stress_identity_absolute_error": float(abs(stress_by_trial["raw_projection"] - high_stress - prices.sum() - residual)),
        "quartic_pair_formula_absolute_error": float(np.max(abs(prices - d[i, j] * omitted_squared**2 / (q * (q + r)**2)))),
        "archived_section_2f": None if reference is None else {
            key: reference[key] for key in ("N", "M", "gamma", "Q", "F2best", "F2mean", "F_P", "rank_eff", "lmin_P_rel")
        },
        "rank_three_interval_proof": rank_proof,
        "random_restart_observed_best": best_value,
    }
    return d, principal, trials, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("typec_projection_source") / "task")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--verify-only", action="store_true", help="recompute exact bounds from the saved coordinate arrays")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if not args.verify_only:
        sys.path.insert(0, str(args.source.resolve()))
        import core

        records = args.source / "res2.jsonl"
        archived = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()]

    report = {}
    for case in args.case or CASES:
        coordinate_path = args.output / (case + ".npz")
        if args.verify_only:
            with np.load(coordinate_path) as data:
                trials = {name: data[name] for name in data.files if name not in ("distances", "principal")}
                bounds = certify(data["distances"], data["principal"], trials)
                if case == "shortcut12_k5":
                    _, proof = rank_three_certificate(data["principal"])
                    print(proof, flush=True)
            saved = json.loads((args.output / "results.json").read_text(encoding="utf-8"))
            if saved["cases"][case]["certificate"] != bounds:
                raise ArithmeticError(f"{case}: reconstructed rational bounds differ")
            print(case, "verified", flush=True)
            continue
        print(case, "replaying archived protocol", flush=True)
        distances, principal, trials, metadata = replay(case, core, archived)
        metadata["certificate"] = certify(distances, principal, trials)
        np.savez_compressed(coordinate_path, distances=distances, principal=principal, **trials)
        report[case] = metadata
        print(case, "certified", metadata["certificate"]["gap_lower"], flush=True)

    if report:
        provenance = {
            "project_commit": "9f854d3514ccfd0124b9b14ad684f64e4693077f",
            "source_sha256": {name: hashlib.sha256((args.source / name).read_bytes()).hexdigest()
                              for name in ("core.py", "run2.py", "res2.jsonl")},
            "dependencies": {"numpy": np.__version__, "scipy": scipy.__version__, "networkx": nx.__version__},
            "bounds": "Exact rational values, rounded outwards to 1e-12 when serialized.",
            "cases": report,
        }
        (args.output / "results.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
