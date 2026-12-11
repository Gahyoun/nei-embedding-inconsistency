# Rank-3 restart survey and solver dependence ($P_n+(0,k)$, $p=2$–$5$)

Folder names are kept as they were used because the modules import each other by relative path:
`NEI-typeC-p1p5-review-2026-11-27/restarts_p2p5.py` loads `wbridge.py` and `toy2.py` from
`NEI-typeC-twoblock-2026-11-27/`, which load `analyze.py` from `NEI-typeC-rigid-2026-11-27/`.
Needs numpy, scipy, networkx, scikit-learn, mpmath (interval checks), matplotlib (figures).

| folder / script | content | output |
|---|---|---|
| `NEI-typeC-rigid-2026-11-27/` | Procrustes alignment, Hessian, rigid-mode basis (`analyze.py`) | — |
| `NEI-typeC-twoblock-2026-11-27/` | census pipeline SMACOF → L-BFGS → Newton polish (`wbridge.py`) | — |
| `restarts_p2p5.py` | 14 table graphs at $p=2$–$5$; survey of $P_n+(0,k)$, $n\le16$ | `restarts_p2p5.json` |
| `extend_survey.py`, `add_small_n.py` | survey extended to $n\le50$ ($p=2$) | `restarts_p2p5.json` |
| `survey_full.py`, `run_full.sh` | rank map $n=3$–$100$; arrival share $p=2$ ($n\le100$), $p=3,4,5$ ($n\le50$) | `survey_rank.json`, `survey_p{2,3,4,5}.json` |
| `run_k1.py`, `fix_k1_n75.py` | $k=1$ cells and the $r_{ij}=0$ guard in the Guttman transform (`solve`) | `survey_k1.json`, `survey_k1_fix.json` |
| `interval_rank3.py`, `interval_verify.py` | interval certificates of rank 3 | `interval_rank3_n12_k5.json` |
| `rank3_shape/` | shape of the rank-3 global minimum (see `RESULT_2026-11-29.md`) | `shape.json`, `angle_sweep.json` |
| `decay/` | decay decomposition | `decay_decomposition.json` |
| `fig_survey.py`, `fig_mirror.py` | survey figures | — |
| `review1206/rerun55.py` | 55 cells with fewer than 120 valid restarts, guarded solver, same seeds | `rerun55.json` |
| `review1206/rerun_sizes.py` | all $p=2$ cells at $n=75,85,97$ (251) with the guarded solver | `rerun_sizes.json` |
| `review1206/compare_solvers.py` | original vs guarded solver cell by cell; Spearman tables A/B/C | `compare_solvers.json` |
| `review1206/tol_recount.py` | zero count of terminal NEI against the threshold $\tau$, both solvers | `tol_recount.json` |
| `review1206/audit2.py`, `coincide.py`, `ring2chord*.py`, `mu2_exact.py`, `wheel_planar_limit.py` | review checks | `*.json` |

`review1206/` reads the survey files from `../NEI-typeC-p1p5-review-2026-11-27/`. Rerunning
`rerun_sizes.py` took about 70 min on 3 workers; `compare_solvers.py` and `tol_recount.py` only read
the archived JSON.

## Terminal NEI = 0: 156 → 69 is not a counting tolerance

Terminal NEI is computed over all valid endpoints, so the zero threshold $\tau$ is the only tolerance
in the count. Over the 196 cells with 120 valid restarts in both solvers (`tol_recount.json`):

| $\tau$ | original solver | guarded solver |
|---|---|---|
| $10^{-30}$ | 61 | 64 |
| $10^{-25}$ – $10^{-5}$ | **156** | **69** |
| $10^{-4}$ | 164 | 69 |
| $10^{-3}$ | 185 | 113 |

Both counts are flat over twenty decades, and in both solvers NEI = 0 holds exactly when every
restart reaches the ground state. 91 cells move from 0 to positive (guarded arrival share median
0.975, minimum 0.908), 4 move the other way. The change comes from endpoints that reach a different
basin, not from where the zero line is drawn.
