#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
if [[ ${1:-} == --after-pair ]]; then
    while systemctl --user is-active --quiet avito-dec05-global-native-pair.service || systemctl --user is-active --quiet avito-dec05-student-trajectory-queued.service; do sleep 25; done
fi
for area in dec05_student_trajectory dec05_student_seeds; do
    mkdir -p "$host/$area/five-epochs"
    opts=()
    if [[ $area == dec05_student_trajectory ]]; then opts=(--trajectory); fi
    if [[ ! -s "$host/$area/five-epochs/exam-replica/source.json" ]]; then
        "$p" -u -m experiments.target_040.dec05_student_seeds.extend "${opts[@]}" > "$host/$area/five-epochs/train.log" 2>&1
    fi
done
"$p" -u -m experiments.target_040.dec05_student_seeds.transfer --five
"$p" -u -m experiments.target_040.dec05_student_seeds.transfer --five --trajectory
