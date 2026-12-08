#!/usr/bin/env bash
# The shared coordinator runs this after the rich trajectory pilot.
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_e125_packed
runtime=.cache/target040/fdx16p20/locked-env/bin/python
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_e125_packed
mkdir -p "$out"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2
exec 8>"$out/queue.lock"
flock 8
if [[ ! -s "$out/panel.json" ]]; then CUDA_VISIBLE_DEVICES="" "$runtime" -u -m "$pkg.panel"; fi
if [[ ! -s "$out/preflight.json" ]]; then CUDA_VISIBLE_DEVICES="" "$runtime" -u -m "$pkg.preflight"; fi
if [[ ${1:-} == --preflight ]]; then exit; fi
if [[ ! -s "$out/results.json" ]]; then
    "$runtime" -u -m "$pkg.train" | tee -a "$out/train.log"
    CUDA_VISIBLE_DEVICES="" "$runtime" -u -m "$pkg.evaluate" | tee -a "$out/eval.log"
fi
