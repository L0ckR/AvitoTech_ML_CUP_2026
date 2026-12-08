#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
num_threads=${AVITO_MOTION_THREADS:-2}
export OPENBLAS_NUM_THREADS="$num_threads" MKL_NUM_THREADS="$num_threads" OMP_NUM_THREADS="$num_threads" POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS="$num_threads"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
module=$1
shift
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m "experiments.target_040.dec05_item_motion.$module" "$@"
