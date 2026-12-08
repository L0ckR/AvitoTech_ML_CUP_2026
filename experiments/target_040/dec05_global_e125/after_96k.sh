#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_global_e125/scaled-98304-e4
if [[ ${1:-} == --after-fit ]]; then
    while [[ ! -s "$out/results.json" ]] || systemctl --user is-active --quiet avito-dec05-global-e125-96k.service; do sleep 12; done
fi
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec05_global_e125.compare_96k
