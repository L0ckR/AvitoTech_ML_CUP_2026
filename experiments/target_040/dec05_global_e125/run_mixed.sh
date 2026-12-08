#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUDA_VISIBLE_DEVICES=""
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_global_e125/scaled-65536-e4
if [[ ${1:-} == --after-64k ]]; then
    while [[ ! -s "$out/results.json" ]]; do sleep 12; done
fi
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec05_global_e125.mixed_scale
