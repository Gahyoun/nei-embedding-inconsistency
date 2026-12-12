# Type C: exact ground states, dimension gain, and restart sampling

Reproduction code for Type C (manuscript in preparation): exact 1D ground states of raw stress,
the ground-state NEI and the dimension gain it certifies, the RMS ensemble bound, the stress-matrix
criterion, restart convergence, Landau coefficients, weighted stress, lattice rank, and the
saturation dimension of the paper A networks.

Every folder is self-contained as it was used. Scripts write their output to the working directory
unless stated otherwise. Comments and folder READMEs are partly in Korean. Origins and md5 of every
script are in `MANIFEST.csv`. `typec.html:<file>` there names the download that the Type C page
carried for that section.

## Main text

| section | folder | entry point |
|---|---|---|
| 1. 1D coordinates, number of ground states, NEI | `exact_1d/` | `TypeC_C4_NEI_Certificate.py` (4-cycle tables), `typec_hand_calculations.py` (interval checks, needs `mpmath`), `typec_triangle_search.py OUT`, `TypeC_Star_Triangle_Global_Proof.tex` |
| star limit $K_{1,m}$, $m\to\infty$ | `exact_1d/star_limit/` | see its `README.md` |
| 2c. ground-state NEI and dimension gain | `triangle/` | `triangle.py`, `fig_triangle_col.py` |
| 2d. RMS ensemble bound | `bridge_netscience/` | `bridge.py` (uses `ca-netscience_real.npz`) |
| 2d′, 2d″, census figures C1–C16 | `schematic/` | below |
| 2e. distance-weighted stress | `weighted_stress/` | see `README.txt` |
| 2f. lattice rank and planar gap | `projection_audit/` | `typec_projection_audit.py --output . --verify-only` |
| 2g. paper A networks under four nulls | `typeA_nonroad/` | see `README.txt`; needs `src/nulls` and `figures/typeB` on `PYTHONPATH` |
| 3′. Landau coefficients | `landau/` | `landau.py`, `direct.py` |
| rank-3 restart survey ($n\le100$, $p=2$–$5$) and solver dependence ($n=75,85,97$) | `rank3_restart/` | see its `README.md` |

### `schematic/`: census, exact enumeration, restart convergence

```bash
mkdir -p out && cd out
python ../src/typeC/schematic/ens.py [R]                  # p=2 ratio bound, 5 graphs      -> ens.json
python ../src/typeC/schematic/ens2.py                     # 78-graph census, p=1,2,3       -> ens2.json
python ../src/typeC/schematic/lw.py                       # stress-matrix criterion        -> lw.json
python ../src/typeC/schematic/lw2.py                      # criterion on the census        -> lw2.json
python ../src/typeC/schematic/pc.py N                     # shortcut-path rank transition  -> pc_N.json
python ../src/typeC/schematic/wh.py K                     # wheel W_K stability window     -> wh_K.json
python ../src/typeC/schematic/large/exact1d.py 4 12       # exact p=1 by order enumeration -> exact1d.json
python ../src/typeC/schematic/large/ens_big.py 20000 8    # restart convergence, R<=2e4    -> ens_big.json
python ../src/typeC/schematic/c4_contrast.py              # (a,1,a,1) 4-cycle contrast example
cd .. && python figures/typeC/fig_schematic.py           # 18 schematic figures (page C1–C16) -> out/typeC
```

`large/run_large.sh` runs the long jobs (wheel $k\le200$, restart convergence, exact $n=13,14$);
the exact $C_{14}$ enumeration alone took 2.7 h on 10 cores. Archived outputs are in
`results/typeC/schematic/`; `lw3.json` merges `lw2.json` with the exact $p=1$ rows of
`exact1d.json`. `fig_schematic.py` reads only these files and reproduces the archived figures
pixel for pixel.

### Solver dependence of terminal NEI

At $n=75,85,97$ (196 cells with 120 valid restarts in both solvers) the guarded solver lowers the
number of cells with terminal NEI $=0$ from 156 to 69, with the lowest stress unchanged to $10^{-14}$.
The zero threshold $\tau$ is the only tolerance in this count, and both numbers are flat for
$\tau=10^{-25}$–$10^{-5}$. In both solvers NEI $=0$ holds exactly when all 120 restarts reach the ground
state; 91 cells move from 0 to positive (guarded arrival share median 0.975), 4 the other way. The
change comes from endpoints that reach a different basin, not from the threshold. Script and table:
`rank3_restart/review1206/tol_recount.py`, `tol_recount.json`, and `rank3_restart/README.md`.

## Research log (`log/`)

Studies from the log panel of the Type C page. Some are earlier versions of results in the main
text; their READMEs state scope and status.

| folder | content |
|---|---|
| `scaling_and_controls/` | certified stress intervals, controls, hypercubes |
| `research_kit/` | analytic solutions and data, notebooks |
| `fold_null_replication/` | fold and null replication |
| `landscape_thresholds/` | landscape thresholds, lattice branch |
| `grid_fold_finite_size/` | grid fold finite-size scaling |
| `edge_extrapolation/` | edge extrapolation and hold-out |
| `rgg_real_pipeline/` | RGG and empirical-network pipeline |
| `multiscale_curvature/` | multiscale curvature |
| `five_vertex/` | 5-vertex certificate and extension |
| `groundstate_nei_large/` | ground-state NEI at scale |
| `scale/` | rank and planar gap scans |

`log/scale/core.py` and `projection_audit/.../core.py` read empirical networks from
`$NEI_DATA_ROOT` (default `data/raw`, see `data/README.md`).

## Not included

- Terminal coordinates, PDFs and PNGs. The few `.npz`/`.npy` files that scripts read as input
  are included.
- The wheel rim certificates (`w4_rim.py`, `w_cert.py`) of the review checks, which depend on a
  module outside the page downloads.
