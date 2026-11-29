"""Summarize stored Hessian artifacts locally; no optimizer or remote access.

Usage: python code/hessian_tests.py --input-dir /path/to/hess/out
The n_neg field records negative modes detected at the upstream threshold.
Its absence of detections is not strict-minimum certification. A separate
positive-curvature-margin count is emitted only with --positive-margin.
"""
import argparse
import json
import math
from pathlib import Path


def json_safe(value):
    """Serialize undefined numerical diagnostics as JSON null, never NaN/Inf."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def inertia_summary(n_neg, lambda_tilde_min=None, *, positive_margin=None):
    """Distinguish no detected negative modes from a positive curvature margin."""
    counts = [float(x) for x in n_neg]
    valid = [math.isfinite(x) and x >= 0 and x.is_integer() for x in counts]
    if positive_margin is not None and (
            not math.isfinite(positive_margin) or positive_margin <= 0):
        raise ValueError("positive_margin must be finite and positive")
    margins = None if lambda_tilde_min is None else [float(x) for x in lambda_tilde_min]
    if margins is not None and len(margins) != len(counts):
        raise ValueError("inertia and minimum-curvature arrays must have equal length")
    result = {
        "n_no_negative_detected": sum(ok and x == 0 for ok, x in zip(valid, counts)),
        "n_negative_detected": sum(ok and x > 0 for ok, x in zip(valid, counts)),
        "n_inertia_unavailable": sum(not ok for ok in valid),
        "n_strict": None,
        "n_strict_status": "unavailable: n_neg == 0 does not establish strict-minimum stationarity or positive curvature",
        "curvature_selection": "n_neg == 0 at upstream detection threshold",
        "negative_detection_threshold": None,
        "negative_detection_threshold_status": "not specified by this summary; consult upstream artifact provenance",
        "n_positive_curvature_margin": None,
        "positive_curvature_margin_threshold": positive_margin,
        "positive_curvature_margin_definition": "n_neg == 0 and finite normalized lambda_min > declared threshold; curvature only, not stationarity certification",
    }
    if positive_margin is not None and margins is not None:
        result["n_positive_curvature_margin"] = sum(
            ok and x == 0 and math.isfinite(lam) and lam > positive_margin
            for ok, x, lam in zip(valid, counts, margins))
    return result


def main():
    import numpy as np
    from scipy.stats import spearmanr

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("~/hess/out").expanduser())
    parser.add_argument("--positive-margin", type=float, default=None,
                        help="Explicit positive threshold for normalized lambda_min; not a minimum certificate")
    args = parser.parse_args()
    inertia_summary([], positive_margin=args.positive_margin)

    def mle_alpha(x, xc):
        x = x[(x > 0) & (x <= xc)]
        if len(x) < 20:
            return np.nan, len(x)
        return len(x) / np.sum(np.log(xc / x)), len(x)

    out = []
    for path in sorted(args.input_dir.glob("*.npz")):
        with np.load(path, allow_pickle=True) as z:
            lam = np.asarray(z["lam_low"], float)
            mp = np.asarray(z["mean_pos"], float)[:, None]
            terminal_count, mode_count = lam.shape
            n = np.asarray(z["leverage"]).shape[1]
            w = np.sqrt(np.clip(lam / mp, 0, None))
            res = dict(file=path.stem, N=int(n), T=int(terminal_count), K=int(mode_count))
            for kwin in (16, 32):
                if mode_count < kwin + 1:
                    res[f"alpha{kwin}"] = None
                    continue
                xc = np.min(w[:, kwin])
                a, count = mle_alpha(w[:, :kwin + 1].ravel(), xc)
                res[f"alpha{kwin}"] = None if np.isnan(a) else float(a)
                res[f"n{kwin}"] = int(count)
            pr = np.asarray(z["pr"], float)
            res["pr_lowest_med"] = float(np.nanmedian(pr[:, 0]))
            res["pr_soft_med"] = float(np.nanmedian(pr))
            fs = np.asarray(z["frac_short"], float)
            lt = np.asarray(z["lam_tilde_min"], float)
            sf = np.asarray(z["soft_frac"], float)
            nn = np.asarray(z["n_neg"])
            no_negative = nn == 0
            res.update(frac_short_med=float(np.median(fs)),
                       lam_tilde_med=float(np.median(lt[no_negative])) if no_negative.any() else None,
                       soft_frac_med=float(np.median(sf)),
                       **inertia_summary(nn, lt, positive_margin=args.positive_margin))
            if no_negative.sum() >= 10 and np.ptp(fs[no_negative]) > 0:
                r1 = spearmanr(fs[no_negative], lt[no_negative])
                r2 = spearmanr(fs[no_negative], sf[no_negative])
                res.update(rho_fs_lt=float(r1.correlation), p_fs_lt=float(r1.pvalue),
                           rho_fs_sf=float(r2.correlation), p_fs_sf=float(r2.pvalue))
        out.append(res)
    print(json.dumps(json_safe(out), allow_nan=False))


if __name__ == "__main__":
    main()
