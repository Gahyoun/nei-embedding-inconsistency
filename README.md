# nei-embedding-inconsistency

Code and derived data for two manuscripts by Gahyoun Gim and Sang Hoon Lee
(Gyeongsang National University):

- **A:** *Network embedding inconsistency isolates structural information beyond density, degrees, and modules*, [arXiv:2612.00875](https://arxiv.org/abs/2612.00875)
- **B:** *The stress landscape behind the reproducibility of network embeddings*, [arXiv:2612.14982](https://arxiv.org/abs/2612.14982)

and reproduction code for **Type C** (in preparation): exact ground states of raw stress, the ground-state NEI and the dimension gain it certifies, and restart sampling (`src/typeC/README.md`).

Each network is embedded repeatedly by minimizing the raw stress of metric multidimensional
scaling from independent uniform random starts (SMACOF followed by L-BFGS-B). The network
embedding inconsistency (NEI) is the mean squared coefficient of variation of labeled pair
distances across the terminal configurations. Paper A compares the NEI of 165 empirical networks
with degree-preserving, ER-derived, block-model, and clustering-matched randomizations and with
greedy routing; paper B resolves the same terminal ensembles by Hessian spectra, spectral classes,
and modules.

## Install

```bash
conda env create -f environment.yml      # includes graph-tool for the block-model partitions
conda activate nei
# or: pip install -r requirements.txt   (no graph-tool)
export PYTHONPATH=$PWD/src/census:$PWD/src/nulls:$PWD/src/typeA:$PWD/src/typeB:$PWD/figures/typeA:$PWD/figures/typeB
export NEI_DATA_ROOT=$PWD/data/raw       # downloaded networks, see data/README.md
export HONE=$PWD/data                    # root used by the type B aggregation scripts
```

The census ran with Python 3.10, numpy 1.26.4, scipy 1.12.0, scikit-learn 1.4.1.post1, and
networkx 3.2.1; later null and Hessian runs used numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1,
and networkx 3.6.1. The smoke test below reproduces the archived values under the newer versions.

## Quick start

```bash
bash tests/smoke_test.sh data/raw/ca-netscience.edges
```

This embeds ca-netscience 50 times with the census protocol (seeds 1000–1049) and one
degree-preserving randomization, in about 30 s on 9 cores. The real-network NEI is 0.0266, the
archived value of the first 50-run block (`tests/SMOKE_RESULT.md`).

The full census call is

```bash
python src/census/nei_sweep_v2.py --paths-file paths.txt --out census.csv -M 500 -p 2 \
       --max-iter 500 --eps 1e-10 --gtol 1e-12
```

with one network file per line in `paths.txt`. Terminal coordinates are written to `--art-dir`
as `.npz` (not included in this repository).

## Protocol

| item | value |
|---|---|
| energy | raw stress $F=\sum_{i<j}(d_{ij}-d^{\rm G}_{ij})^2$, unit pair weights |
| dimension | $p=2$ (A also $p=3,4,5$) |
| starts | $M=500$ per network, i.i.d. uniform on $[0,1]^p$, seeds $1000+m$ |
| relaxation | SMACOF (≤500 iterations, relative decrease $<10^{-10}$), then L-BFGS-B (gtol $10^{-12}$, ftol $10^{-18}$) |
| null comparisons | $M=50$ per realization; real network as the mean of ten disjoint 50-run blocks |
| degree-preserving null | connected double-edge-switch chain, $6E$ attempted steps, $R=50$ |
| ER-derived null | connected $G(N,E)$ or matched giant component, $R=50$ |
| block-model nulls | nested-SBM partitions (graph-tool, 10 restarts); switch chains with target $5E$ accepted moves and cap $400E$ proposals, $R=5$–10 |
| clustering-matched null | degree-preserving chain constrained to $\bar C$ and triangle count, $R=10$ |

## Layout

| path | content |
|---|---|
| `src/census/` | census embedding and NEI (`nei_sweep_v2.py`, chunk/merge drivers, GPU variant, network loader `run_nei_unified.py`) |
| `src/nulls/` | null generators: degree-preserving and ER-derived (`graph_null_ensemble.py`, `null_census.py`, `fastswitch.py`), block models (`t3_*.py`), clustering-matched (`clu_*.py`), archived SMACOF (`arch_mds.py`) |
| `src/typeA/` | model-graph sweep, ensemble moments, greedy routing, distance-shell contrast (`run_shell_contrast.py`), stress-matched contrast (`stress_match.py`), geometric-mean contrast (`geo_contrast.py`) |
| `src/typeB/` | Hessian spectra, local quadratic residual, spectral classes, module split and orientation states, aggregation (`*63.py`, `mod_r5m50.py`, `pl_r5m50.py`) |
| `src/typeC/` | Type C, one self-contained folder per section plus the research log; index and run commands in `src/typeC/README.md` |
| `figures/` | figure builders for A, B, and C (`figures/typeC/fig_schematic.py`); figure style in `figures/typeB/fig_style.py`, category colours and markers in `nei_style.py` |
| `data/` | `networks.csv` (165 networks, sources, edge-length conventions), `sources.bib`, `figures/` (inputs of the figure builders), `stress/` (inputs of `stress_match.py`) |
| `results/typeA/` | per-network tables of paper A: census against both nulls, block audit, protocol check, intra/inter-module scatter, block and clustering nulls, distance-shell contrast, stress-matched contrast and its window table, geometric-mean contrast, model networks, lattice dimension |
| `results/typeB/` | per-network tables of paper B (spectral classes over 19 resolutions, landscape observables, compression pool, matched residuals, module rows, sign tests) |
| `results/typeC/` | archived outputs of `src/typeC/schematic/` (census, exact $p=1$, restart convergence, wheel windows), read by `figures/typeC/fig_schematic.py` |
| `MANIFEST.csv` | origin and md5 of every script; files marked `paths only` differ from the archived copy only in replacing absolute paths by environment variables |

## Figures and tables

Run figure builders from the repository root; outputs go to `out/`.

**Paper A**

| item | builder | data |
|---|---|---|
| dimension sweep (`dim_sweep_stacked`) | `figures/typeA/plot_dim_sweep_stacked.py` | `data/figures/dim_sweep.jsonl` |
| NEI against degree and the two contrasts (`typeA_fig3_stack`) | `figures/typeA/build_fig3_stack.py out` | `results/typeA/census_165_nei_vs_nulls.csv`, `block_audit_165.csv` |
| greedy routing (`fig_navigation`) | `figures/typeA/build_fig_navigation.py` | `data/figures/nav_pair_analysis.json` (from `src/typeA/nav_pair_analysis.py`) |
| model networks (`violin_plot_stacked`, `model_dimensionality_m500`) | `figures/typeA/plot_models_m500.py` | `data/figures/model_sweep_m500.jsonl`, `model_rij_p2_m500.npz`; table `results/typeA/model_networks_N100.csv` |
| pair heterogeneity against degree (`S_vs_degree`) | `figures/typeA/build_fig3_stack.py out` | as above |
| saturation in $M$ (`fig_saturation_nonroad`, `fig_saturation_road`) | `figures/typeA/plot_saturation_v2.py` | `data/figures/nei-saturation-*.csv` |
| road networks (`typeA_figS_road_stack`) | `figures/typeA/build_road_stack.py out` | `results/typeA/census_165_nei_vs_nulls.csv` |
| empirical dimension (`fig_dim_empirical`) | `figures/typeA/build_fig_dim_empirical.py data/figures/fig_dim_empirical_values.csv figures/typeB/nei_style.py out` | values from `build_dim_values.py` |
| route-level panel (supplementary) | `figures/typeA/plot_nav_pair.py` | `data/figures/nav_pair_*.json` |

| table | file |
|---|---|
| edge-length conventions | `data/networks.csv` (`edge_length`) |
| empirical networks and road networks against both nulls | `results/typeA/census_165_nei_vs_nulls.csv` (`marks`: `*` Benjamini–Hochberg, `a` affected input, `†` numerical floor) |
| block audit | `results/typeA/block_audit_165.csv` |
| protocol check | `results/typeA/protocol_check_25.csv` |
| lattice dimension | `results/typeA/lattice_dimension_stress.csv` |
| intra- and inter-module scatter | `results/typeA/intra_inter_module_63.csv` |
| distance-shell contrast | `results/typeA/shell_contrast_25.csv` (`src/typeA/run_shell_contrast.py`) |
| stress window | `results/typeA/stress_window.csv`, per network `stress_match_63.csv` (`src/typeA/stress_match.py`) |
| block-model and clustering nulls | `results/typeA/block_and_clustering_nulls_63.csv` |
| model networks | `results/typeA/model_networks_N100.csv` |
| geometric-mean contrast | `results/typeA/geomean_contrast_60.csv` (`src/typeA/geo_contrast.py`) |

bio-SC-LC and bio-DM-CX use edge length $1/w$; their rows come from the rerun with that convention.
In `geomean_contrast_60.csv` their stored terminals predate that rerun (column `note`), and inf-USAir97 is excluded.

**Paper B**

| item | builder | data |
|---|---|---|
| local quadratic residual | `figures/typeB/build_figSM_C_bound_sub20_rb.py` | `results/typeB/typeB_kappa_bound_*.csv` |
| spectral classes, non-road and road | `figures/typeB/basin_band.py` (`bands3`) | `typeB_neff_19eps.csv`, `typeB_A_19eps.csv`, `typeB_results_165.csv` |
| NEI against compression | `figures/typeB/null_fig.py` | `typeB_compression_pool.csv`, `typeB_matched_compression_residual.csv` |
| softest mode | `figures/typeB/scat_k.py` | `typeB_results_165.csv` |
| landscape observables (table) | `src/typeB/final63.py` | `typeB_results_165.csv`, `typeB_results_signtests.csv`, `typeB_loco_signtests.csv` |
| module ladder (table) | `src/typeB/build_tab.py` | `typeB_module_rows_R5M50.csv` |
| replica separation | — | `typeB_delta_sep_M50.tsv` |

## Notes

- `results/typeB/typeB_delta_sep_M50.tsv` (replica separation) has no generating script in this repository yet.
- The census loader treats the first line of a plain edge list as a header. Thirteen networks
  therefore ran one edge short (two for rt-lolgop); the supplemental material of paper A documents the effect, and
  `nei_sweep_v2.py` is kept unchanged so that the archived runs remain reproducible.
- Comments in some scripts are in Korean.
- Type C: terminal NEI depends on solver details. At $n=75,85,97$ a collision-guarded solver lowers the cells with terminal NEI $=0$ from 156 to 69 at unchanged lowest stress; the count is flat for zero thresholds $10^{-25}$–$10^{-5}$, so the change is in the endpoints, not the threshold (`src/typeC/rank3_restart/review1206/tol_recount.py`).
- Finite-run mixing of the switch chains is not certified; the supplemental material of paper A reports the audits.

## License and citation

GNU General Public License v3.0 (GPL-3.0-only; see `LICENSE`). If you use this code, please cite the two manuscripts (`CITATION.cff`). Paper A is available as arXiv:2612.00875.
