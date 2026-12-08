#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
"$p" -u -m experiments.target_040.dec05_pair_pool.fit
exec "$p" -u -m experiments.target_040.dec05_pair_pool.evaluate
