# Smoke test result (2026-11-22)

Environment: Python 3.11, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, networkx 3.6.1, macOS, 9 workers.

| run | N | E | M | NEI (this run) | archived value | wall time |
|---|---|---|---|---|---|---|
| ca-netscience, seeds 1000–1049 | 352 | 707 | 50 | 0.02663 | 0.0266 (first 50-run block, `results/typeA/block_audit_165.csv`) | 13 s |
| same, stress S | | | | 0.1565 | 0.156 | |
| one degree-preserving realization (6E attempted switches, seed 20261122) | 352 | 707 | 50 | 0.1096 | null mean over 50 realizations 0.0891 (`census_165_nei_vs_nulls.csv`) | 13 s |

The real-network run reproduces the archived first-block NEI and stress to the printed precision.
The single null realization is one draw from an ensemble whose mean is 0.0891; it is not expected to match it.
Gradient norm after polishing: median 1.6e-8 (real) and 2.2e-8 (null), relative to sqrt(S_Delta).
