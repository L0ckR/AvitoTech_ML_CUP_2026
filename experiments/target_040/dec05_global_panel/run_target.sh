#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_global_panel
py=.cache/target040/fdx16p20/locked-env/bin/python
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
out=$host/dec05_global_panel
experiments/target_040/dec05_global_panel/run.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
exec 8>"$out/run.lock"
flock 8
if [[ ! -s "$out/target/results.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.target"; fi
if [[ -s "$host/dec05_global_e125/results.json" && ! -s "$out/neural.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.neural"; fi
if [[ -s "$out/neural.json" && ! -s "$out/quarter.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.quarter"; fi
if [[ ! -s "$out/volume.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.volume"; fi
