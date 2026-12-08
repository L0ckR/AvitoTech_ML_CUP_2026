#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
area="$host/dec05_global_native"
mkdir -p "$area"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec05_global_native
exec 8>"$area/run.lock"
flock 8
"$p" -u -m "$pkg.panel"
if [[ ${1:-} == --after-student ]]; then
    until [[ -s "$host/dec05_student_trajectory/results.json" ]] && ! systemctl --user is-active --quiet avito-dec05-student-trajectory-queued.service; do sleep 30; done
fi
for arm in adapted uniform; do
    log="$area/$arm.log"
    if ! "$p" -u -m "$pkg.launch" "$arm" > "$log" 2>&1; then
        if ! /usr/bin/grep -Eqi 'out of memory|CUDA error: out of memory' "$log"; then cat "$log" >&2; exit 1; fi
        cp "$log" "$area/$arm-oom.log"
        "$p" -u -m "$pkg.launch" "$arm" --free-mib 12288 >> "$log" 2>&1
    fi
done
"$p" -u -m "$pkg.evaluate"
