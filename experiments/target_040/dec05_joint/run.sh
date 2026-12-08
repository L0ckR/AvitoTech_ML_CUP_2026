#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=1
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
p=.cache/target040/fdx16p20/locked-env/bin/python
"$p" -u -m experiments.target_040.dec05_joint.train
exec "$p" -u -m experiments.target_040.dec05_joint.gradient
