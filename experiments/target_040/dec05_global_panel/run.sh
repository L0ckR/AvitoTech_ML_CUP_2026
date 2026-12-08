#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_global_panel
py=.cache/target040/fdx16p20/locked-env/bin/python
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_global_panel
mkdir -p "$host"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
exec 8>"$host/run.lock"
flock 8
if [[ ! -s "$host/panel.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.panel"; fi
if [[ ! -s "$host/cached.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.evaluate" cached; fi
if [[ ! -s "$host/adapted-test.npy" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.train"; fi
if [[ ! -s "$host/nested.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.evaluate" nested; fi
