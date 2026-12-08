#!/usr/bin/env bash
# Switch at the first finished, scored checkpoint, then run the validated density cohort.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_native
trainer_pid=$(cat "$d/queue.pid")
trainer_active() {
    [[ -r "/proc/$trainer_pid/stat" ]] && [[ $(awk '{print $3}' "/proc/$trainer_pid/stat") != Z ]]
}
while [[ ! -s "$d/exam-adapted/source.json" ]] && trainer_active; do sleep 3; done
if [[ ! -s "$d/exam-adapted/source.json" ]]; then
    recovery=()
    if [[ -s "$d/exam-adapted/source.pt" ]]; then recovery+=(--score-only); fi
    experiments/target_040/dec04_native/run.sh "${recovery[@]}" exam-adapted > "$d/first-resume.log" 2>&1
fi
if trainer_active; then
    command=$(tr '\0' ' ' < "/proc/$trainer_pid/cmdline")
    if [[ "$command" != *"experiments.target_040.dec04_native.train exam-adapted base-adapted base-uniform"* ]]; then
        echo "Unexpected first-stage process $trainer_pid" >&2
        exit 1
    fi
    kill -TERM "$trainer_pid"
    while [[ -r "/proc/$trainer_pid/stat" ]] && [[ $(awk '{print $3}' "/proc/$trainer_pid/stat") != Z ]]; do sleep 1; done
fi
printf 'first native source complete\n' > "$d/e125-density-slot-open.tmp"
mv "$d/e125-density-slot-open.tmp" "$d/e125-density-slot-open"
while [[ ! -s "$d/e125-density-slot-done" ]]; do sleep 3; done
if [[ ! -s "$d/warm-production/results.json" || ! -s "$d/warm-previous20/results.json" ]]; then
    experiments/target_040/dec04_native/run_warm.sh > "$d/warm-production.log" 2>&1 || echo "Warm source experiment failed, see its log" >&2
fi
if [[ -s "$d/../dec05_joint/gradient-ready" ]]; then
    while [[ ! -s "$d/../dec05_gradient/e125/fit.json" ]]; do sleep 8; done
fi
if [[ ! -s "$d/panel-density160/covis/exam-adapted/source.json" ]]; then
    experiments/target_040/dec04_native/run.sh --covis --panel panel-density160 exam-adapted > "$d/density-native.log" 2>&1
fi
if [[ ! -s "$d/panel-density160/covis/exam-uniform/source.json" ]]; then
    experiments/target_040/dec04_native/run.sh --covis --panel panel-density160 exam-uniform > "$d/uniform-native.log" 2>&1
fi
