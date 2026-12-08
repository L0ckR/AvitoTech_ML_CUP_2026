#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=1
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export AVITO_COLLAB_CACHE=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_bounded_features/disjoint
py=.cache/target040/fdx16p20/locked-env/bin/python
"$py" -u -m experiments.target_040.dec04_bounded_features.disjoint
"$py" -u -m experiments.target_040.dec04_bounded_features.tree disjoint
