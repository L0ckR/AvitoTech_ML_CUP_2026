#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_native
cache=.cache/target040/dec04_neural
while [[ ! -s "$host/e125-density-slot-open" && ! -e "$host/e125-density-slot-open" ]]; do sleep 4; done
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
taskset -c 0-3 .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec04_neural.density
cp "$cache/e125-density/result.json" "$host/e125-density-slot-done.pending"
mv "$host/e125-density-slot-done.pending" "$host/e125-density-slot-done"
