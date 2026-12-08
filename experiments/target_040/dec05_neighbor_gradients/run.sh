#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_neighbor_gradients
py=.cache/target040/fdx16p20/locked-env/bin/python
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_neighbor_gradients
mkdir -p "$out"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps" AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml" OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUDA_VISIBLE_DEVICES=""
exec 8>"$out/run.lock"
flock 8
for stage in bank transfer evaluate; do taskset -c 12-15 "$py" -u -m "$pkg.$stage"; done
taskset -c 12-15 "$py" -u -m "$pkg.daycheck"
taskset -c 12-15 "$py" -u -m "$pkg.amplitude"
