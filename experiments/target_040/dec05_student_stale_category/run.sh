#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_student_stale_category
py=.cache/target040/fdx16p20/locked-env/bin/python
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_student_stale_category
mkdir -p "$out"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps" AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml" OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
exec 8>"$out/run.lock"
flock 8
for stage in infer evaluate; do taskset -c 12-15 "$py" -u -m "$pkg.$stage"; done
for split in val test; do taskset -c 12-15 "$py" -u -m "$pkg.bands" "$split"; done
taskset -c 12-15 "$py" -u -m "$pkg.stochastic"
