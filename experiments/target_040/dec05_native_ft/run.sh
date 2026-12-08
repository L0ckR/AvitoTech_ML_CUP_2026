#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps" AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2
s=${1:-uniform}; stage=${2:-all}; device=${3:-cpu}
out=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_native_ft
locks="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/avito-dec05-native-ft"
mkdir -p "$out/$s" "$locks"
if [[ "$s" == student ]]; then
    until [[ -s /mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_native/distilled/exam-student/source.json ]]; do sleep 8; done
fi
if [[ "$device" == cpu ]]; then export CUDA_VISIBLE_DEVICES=; fi
exec 9>"$locks/$s.lock"
flock 9
exec flock "$locks/$device.lock" .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec05_native_ft.run "$s" "$stage" "$device"
