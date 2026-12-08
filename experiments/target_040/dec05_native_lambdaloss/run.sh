#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
stage=${1:-all}
root=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_native_lambdaloss
mkdir -p "$root" "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/avito-dec05-native-ft"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=1
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/avito-dec05-native-ft/cuda.lock"
flock 9
while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) < 2250 )); do sleep 7; done
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec05_native_lambdaloss.train "$stage" >>"$root/run.log" 2>&1
