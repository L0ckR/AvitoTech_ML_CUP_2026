#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
stage=${1:-all}
host_root=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
out="$host_root/dec05_native_epoch5"
mkdir -p "$out" "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/avito-dec05-native-ft"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=1
python_bin=.cache/target040/fdx16p20/locked-env/bin/python
if [[ ! -s "$out/source-audit.json" ]]; then CUDA_VISIBLE_DEVICES= "$python_bin" -m experiments.target_040.dec05_native_epoch5.prepare; fi
if [[ ! -s "$out/batch-audit.json" ]]; then CUDA_VISIBLE_DEVICES= "$python_bin" -m experiments.target_040.dec05_native_epoch5.batches; fi
until [[ -s "$host_root/dec05_native_lambdaloss/results.json" && -s "$host_root/dec05_student_trajectory/results.json" ]]; do sleep 8; done
while systemctl --user is-active --quiet avito-dec05-student-trajectory-queued.service; do sleep 5; done
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/avito-dec05-native-ft/cuda.lock"
flock 9
while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) < 2250 )); do sleep 7; done
exec "$python_bin" -u -m experiments.target_040.dec05_native_epoch5.train "$stage" >>"$out/run.log" 2>&1
