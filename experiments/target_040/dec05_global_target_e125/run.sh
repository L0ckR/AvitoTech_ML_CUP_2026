#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
base=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
if [[ ${1:-} == --after-compare ]]; then
    while [[ ! -s "$base/dec05_global_e125/scaled-98304-e4/scaling-comparison/results.json" ]] || systemctl --user is-active --quiet avito-dec05-global-e125-96k-compare.service; do sleep 12; done
fi
out="$base/dec05_global_target_e125"
mkdir -p "$out"
exec 8>"$out/run.lock"
flock 8
p=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec05_global_target_e125
"$p" -u -m "$pkg.fit" protocol
for phase in forward fold0 fold1 fold2 fold3 fold4; do
    for task in train val; do "$p" -u -m "$pkg.fit" "$task" "$phase"; done
    if [[ $phase == forward ]]; then
        "$p" -u -m "$pkg.fit" test forward
        "$p" -u -m "$pkg.evaluate" --forward
    fi
done
"$p" -u -m "$pkg.evaluate"
