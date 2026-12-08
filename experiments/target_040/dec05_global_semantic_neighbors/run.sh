#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_global_semantic_neighbors
py=.cache/target040/fdx16p20/locked-env/bin/python
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
out=$host/dec05_global_semantic_neighbors
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
exec 8>"$out/run.lock"
flock 8
if [[ ! -s "$out/features.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.features"; fi
if [[ ! -s "$out/uniform/true-test.npy" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.train"; fi
if [[ ! -s "$out/results.json" ]]; then taskset -c 12,14 "$py" -u -m "$pkg.evaluate"; fi
