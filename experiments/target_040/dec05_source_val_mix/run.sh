#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_source_val_mix
py=.cache/target040/fdx16p20/locked-env/bin/python
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_source_val_mix
mkdir -p "$out"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -s "$out/ordered/test.npy" ]]; then "$py" -u -m "$pkg.train"; fi
if [[ ! -s "$out/results.json" ]]; then "$py" -u -m "$pkg.evaluate"; fi
if [[ ! -s "$out/strict-cohort-transfer/results.json" && -s "$(dirname "$out")/dec04_native/panel-density160/covis/comparison/strict_gradient-test.npy" ]]; then
    "$py" -u -m "$pkg.cohort"
fi
