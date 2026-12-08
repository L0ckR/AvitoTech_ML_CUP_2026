#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache=.cache/target040/dec04_neural
arch=${1:-sequence}
while [[ ! -s "$cache/$arch/exports.json" ]]; do sleep 8; done
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 6,7 .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec04_neural.sequence_anchors "$arch"
