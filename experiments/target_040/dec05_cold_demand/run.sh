#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=2
py=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec05_cold_demand
dest=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_cold_demand
if [[ ! -s "$dest/source.json" ]]; then "$py" -u -m "$pkg.features"; fi
"$py" -u -m "$pkg.model"
"$py" -u -m "$pkg.evaluate"
"$py" -u -m "$pkg.conditional"
