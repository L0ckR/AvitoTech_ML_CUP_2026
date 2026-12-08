#!/usr/bin/env bash
# Called synchronously after source-only SASRec exports in queue_sequence.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
pkg=experiments.target_040.dec05_native_trajectory
python_bin=.cache/target040/fdx16p20/locked-env/bin/python
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
out=$host/dec05_native_trajectory
seq=$host/dec04_neural/sequence
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
mkdir -p "$out"
if [[ ${1:-} == --smoke ]]; then
    CUDA_VISIBLE_DEVICES="" "$python_bin" -u -m "$pkg.smoke"
    exit
fi
exec 8>"$out/pilot.lock"
flock 8
for file in pretrain.json encoder-epoch3.pt exports.json val-low.npy test-low.npy; do
    if [[ ! -s "$seq/$file" ]]; then
        echo "Awaiting sequence prerequisite $seq/$file" >&2
        exit 1
    fi
done
if [[ ! -s "$out/test-predictions.json" || ! -s "$out/val-predictions.json" ]]; then
    "$python_bin" -u -m "$pkg.pilot" | tee -a "$out/pilot.log"
fi
if [[ ! -s "$out/results.json" ]]; then
    CUDA_VISIBLE_DEVICES="" "$python_bin" -u -m "$pkg.evaluate" | tee -a "$out/eval.log"
fi
