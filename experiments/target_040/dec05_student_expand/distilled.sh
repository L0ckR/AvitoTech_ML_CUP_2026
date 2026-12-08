#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$root"
export PYTHONPATH="$root/.cache/target040/reference:$root/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$root/.cache/target040/fdx16p20/paths.toml"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=1
p="$root/.cache/target040/fdx16p20/locked-env/bin/python"
if [[ "${1:-}" == "--after-running" ]]; then
    while systemctl --user is-active --quiet avito-dec05-subslate-views.service; do sleep 15; done
fi
"$p" -u -m experiments.target_040.dec05_student_expand.distilled targets
if [[ "${1:-}" == "--after-running" ]]; then
    while systemctl --user is-active --quiet avito-dec05-full-student-schedule.service; do sleep 20; done
fi
"$p" -u -m experiments.target_040.dec05_student_expand.distilled train
"$p" -u -m experiments.target_040.dec05_student_expand.distilled evaluate
