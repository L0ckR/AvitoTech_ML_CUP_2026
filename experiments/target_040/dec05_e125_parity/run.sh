#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_e125_parity
py=.cache/target040/fdx16p20/locked-env/bin/python
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_e125_parity
mkdir -p "$host"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export POLARS_MAX_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for stage in parity schedule precision mini; do
    if [[ -s "$host/$stage.json" ]]; then continue; fi
    if [[ "$stage" == parity || "$stage" == schedule ]]; then
        CUDA_VISIBLE_DEVICES="" "$py" -u -m "$pkg.$stage"
    else
        "$py" -u -m "$pkg.$stage"
    fi
done
