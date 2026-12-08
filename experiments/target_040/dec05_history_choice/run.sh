#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=1
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
p=.cache/target040/fdx16p20/locked-env/bin/python
d=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_history_choice
while [[ ! -s "$d/data.json" ]]; do sleep 3; done
"$p" -u -m experiments.target_040.dec05_history_choice.model
"$p" -u -m experiments.target_040.dec05_history_choice.evaluate
