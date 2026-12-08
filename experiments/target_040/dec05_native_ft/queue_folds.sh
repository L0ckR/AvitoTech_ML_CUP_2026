#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_native_ft
mkdir -p "$out"
printf 'student forward then completed CPU folds\n' > "$out/coordinator-active"
if [[ -f "$out/gpu-student-planned" ]]; then
    until [[ -s "$out/uniform/temporal-results.json" ]]; do sleep 8; done
    exec experiments/target_040/dec05_native_ft/run.sh uniform oof cpu
fi
until [[ -s "$out/uniform/temporal-results.json" && -s "$out/student/temporal-results.json" ]]; do sleep 8; done
for model in uniform student; do
    if [[ ! -s "$out/$model/results.json" ]]; then experiments/target_040/dec05_native_ft/run.sh "$model" oof cpu; fi
done
