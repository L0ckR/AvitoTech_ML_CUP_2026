#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 POLARS_MAX_THREADS=1
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
p=.cache/target040/fdx16p20/locked-env/bin/python
module=$1
shift
exec "$p" -u -m "experiments.target_040.dec05_competitors.$module" "$@"
