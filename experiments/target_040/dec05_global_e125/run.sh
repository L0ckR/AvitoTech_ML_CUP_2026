#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_global_e125
unset GLOBAL_E125_SIZE GLOBAL_E125_EPOCHS
case "${1:-}" in
    --scale-panels)
        [[ $# == 1 ]]
        CUDA_VISIBLE_DEVICES="" exec "$p" -u -m experiments.target_040.dec05_global_e125.scale
        ;;
    --scaled)
        [[ $# == 3 && ( $2 == 65536 || $2 == 98304 ) && ( $3 == 1 || $3 == 4 ) ]]
        export GLOBAL_E125_SIZE="$2" GLOBAL_E125_EPOCHS="$3"
        out="$out/scaled-${2}-e${3}"
        ;;
    "") ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
exec 8>"$out/run.lock"
flock 8
if [[ ! -s "$out/results.json" ]]; then
    train=train
    if [[ -v GLOBAL_E125_SIZE ]]; then train=scaled_train; fi
    "$p" -u -m "experiments.target_040.dec05_global_e125.$train"
    "$p" -u -m experiments.target_040.dec05_global_e125.evaluate
fi
