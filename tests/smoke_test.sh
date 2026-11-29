#!/usr/bin/env bash
# Smoke test: census protocol on ca-netscience (first 50 seeds) and one degree-preserving null.
# Usage: bash tests/smoke_test.sh /path/to/ca-netscience.edges
set -euo pipefail
RP="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$RP/src/census:$RP/src/nulls:$RP/src/typeA:$RP/src/typeB:$RP/figures/typeA:$RP/figures/typeB"
OUT="${OUT:-$RP/out/smoke}"; mkdir -p "$OUT"; cd "$OUT"
cp "$1" ca-netscience.edges
echo "$OUT/ca-netscience.edges" > paths.txt
python "$RP/src/census/nei_sweep_v2.py" --paths-file paths.txt --out real_M50.csv --art-dir art -M 50
python - <<'EOF'
import networkx as nx, run_nei_unified as U, graph_null_ensemble as GN
G = U.load_network('ca-netscience.edges'); G = G[0] if isinstance(G, tuple) else G
G = nx.Graph(G.subgraph(max(nx.connected_components(G), key=len))); E = G.number_of_edges()
H = GN.degree_preserving_connected_null(G, n_samples=1, burnin_attempts=6 * E, thinning_attempts=0, seed=20261122)['graphs'][0]
with open('ca-netscience_deg_r0.edges', 'w') as f:
    f.write('source target\n'); [f.write(f'{u} {v}\n') for u, v in H.edges()]
EOF
echo "$OUT/ca-netscience_deg_r0.edges" > paths_null.txt
python "$RP/src/census/nei_sweep_v2.py" --paths-file paths_null.txt --out null_M50.csv --art-dir art -M 50
