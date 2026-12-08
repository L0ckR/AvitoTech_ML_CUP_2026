#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 POLARS_MAX_THREADS=1
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec05_release.replay "$@"
