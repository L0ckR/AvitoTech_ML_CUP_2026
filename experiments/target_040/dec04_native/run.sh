#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
if [[ "${1:-}" == "--after-e125" ]]; then
    shift
    while [[ ! -s .cache/target040/dec04_neural/e125/oof-metrics.json ]]; do sleep 8; done
fi
d=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_fdx_audit
if [[ "${!#}" == "exam-uniform" && -e "$d/decay-requested" && ! -s "$d/decay-complete.json" ]]; then
    bash experiments/target_040/dec05_fdx_audit/run_decay.sh > "$d/decay.log" 2>&1 || echo "See weight decay comparison in $d/decay.log" >&2
fi
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec04_native.train "$@"
