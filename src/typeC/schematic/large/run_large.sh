#!/usr/bin/env bash
# Type C large-scale runs (written for a 10-core Apple-silicon machine; caffeinate is macOS-only). Usage:  bash src/typeC/schematic/large/run_large.sh
# Results go to $OUT (default out/typeC/large); progress in $OUT/*.log. Safe to re-run: finished graphs are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; CMP="$HERE/.."
OUT="${OUT:-$PWD/out/typeC/large}"; mkdir -p "$OUT"/{exact,ens,wh}
NCPU="${NCPU:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)}"
RMAX="${RMAX:-20000}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
if [ ! -x "$OUT/.venv/bin/python" ]; then python3 -m venv "$OUT/.venv"; "$OUT/.venv/bin/pip" -q install numpy scipy networkx; fi
PY="$OUT/.venv/bin/python -W ignore"
echo "cores=$NCPU RMAX=$RMAX out=$OUT"
caffeinate -i bash -c "
  set -e
  # (3) wheel W_k stability window, large k  (one k per process)
  cd '$OUT/wh' && printf '%s\n' 200 180 150 120 100 90 80 72 60 50 48 40 36 | xargs -P $NCPU -I{} sh -c '[ -f wh_{}.json ] || $PY \"$CMP/wh.py\" {}' > wh.log 2>&1
  echo WHDONE >> wh.log
  # (2) restart-sampling convergence, low-capture families
  cd '$OUT/ens' && $PY '$HERE/ens_big.py' $RMAX $NCPU > ens.log 2>&1
  # (1) exact p=1 for n=13-14 (n<=12: run exact1d.py 4 12 separately)
  cd '$OUT/exact' && $PY '$HERE/exact1d.py' 13 14 $NCPU > exact.log 2>&1
  echo ALLDONE > '$OUT/DONE'
" > "$OUT/run.log" 2>&1 &
echo "started (pid $!). Watch: tail -f $OUT/*/*.log"
