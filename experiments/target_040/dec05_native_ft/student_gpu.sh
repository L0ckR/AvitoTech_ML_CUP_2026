#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
hostdir=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
out=$hostdir/dec05_native_ft
mkdir -p "$out/student"
touch "$out/gpu-student-planned"
while systemctl --user is-active --quiet avito-dec05-teacher-gate-student.service || [[ ! -s "$hostdir/dec05_teacher_gate/student/results.json" ]]; do sleep 4; done
until [[ -s "$hostdir/dec04_native/distilled/exam-student/source.json" ]]; do sleep 4; done
smi=$(command -v nvidia-smi || true)
if [[ -z "$smi" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then smi=/usr/lib/wsl/lib/nvidia-smi; fi
if [[ -n "$smi" ]]; then
    while [[ $("$smi" --query-gpu=memory.free --format=csv,noheader,nounits -i 0) -lt 3000 ]]; do sleep 6; done
fi
exec experiments/target_040/dec05_native_ft/run.sh student all cuda
