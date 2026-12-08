#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
if [[ ${1:-} == --after-student ]]; then
    ready=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_native/distilled/exam-student/source.json
    echo "Waiting for $ready"
    while [[ ! -s "$ready" ]]; do sleep 30; done
    echo "Student source forecasts are ready"
    set -- --student
fi
for stage in roster fit evaluate shrink; do
    "$p" -u -m "experiments.target_040.dec05_source_meta.$stage" "$@"
done
