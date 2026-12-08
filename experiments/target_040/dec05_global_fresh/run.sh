#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
area="$host/dec05_global_fresh"
mkdir -p "$area"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec05_global_fresh
exec 8>"$area/run.lock"
flock 8
"$p" -u -m "$pkg.panel"
"$p" -u -m "$pkg.teachers"
if [[ ${1:-} == --after-expanded ]]; then
    for unit in avito-dec05-global-native-pair avito-dec05-full-student-schedule avito-dec05-expanded-distillation; do
        while systemctl --user is-active --quiet "$unit.service"; do sleep 25; done
        systemctl --user show "$unit.service" -p Result --no-pager || true
    done
    for result in "$host/dec05_global_native/results.json" "$host/dec05_student_expand/expanded-six-teachers/results.json"; do
        if [[ -s "$result" ]]; then echo "Earlier experiment receipt present: $result"; else echo "Earlier experiment receipt missing after GPU release: $result"; fi
    done
fi
for arm in control student; do
    log="$area/$arm.log"
    if ! "$p" -u -m "$pkg.train" "$arm" > "$log" 2>&1; then
        if ! /usr/bin/grep -Eqi 'out of memory|CUDA error: out of memory' "$log"; then cat "$log" >&2; exit 1; fi
        cp "$log" "$area/$arm-oom.log"
        "$p" -u -m "$pkg.train" "$arm" --free-mib 12288 >> "$log" 2>&1
    fi
    "$p" -u -m "$pkg.evaluate" "$arm"
done
"$p" -u -m "$pkg.evaluate" final
