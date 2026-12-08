#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=1
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
if [[ "${1:-}" == "--after-sequence" ]]; then
    while [[ ! -s .cache/target040/dec04_neural/e125-checkpoints/oof-metrics.json ]]; do sleep 8; done
fi
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec04_native.distill
