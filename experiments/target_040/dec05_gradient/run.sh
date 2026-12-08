#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=2
py=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec05_gradient
dest=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_gradient
if [[ ! -s "$dest/selection.json" ]]; then "$py" -u -m "$pkg.select"; fi
"$py" -u -m "$pkg.rank"
"$py" -u -m "$pkg.native_inputs"
"$py" -u -m "$pkg.strong"
