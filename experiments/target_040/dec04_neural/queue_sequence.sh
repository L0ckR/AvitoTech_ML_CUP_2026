#!/usr/bin/env bash
# Continue the shared-GPU experiment order after the last native ranker publishes its scores.
set -euo pipefail
cd "$(dirname "$0")/../../.."
gate=${1:-/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_native/panel-density160/covis/exam-uniform/source.json}
cache=.cache/target040/dec04_neural
mkdir -p "$cache"
exec 9>"$cache/sequence.queue.lock"
flock -n 9 || exit 1
while [[ ! -s "$gate" ]]; do sleep 8; done
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python_bin=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec04_neural
native=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_native
for side in density uniform; do
    member=exam-adapted
    if [[ "$side" == uniform ]]; then member=exam-uniform; fi
    if [[ ! -s "$native/panel-density160/covis/$member/teacher-choice.json" ]]; then
        "$python_bin" -u -m experiments.target_040.dec05_checkpoints.replay "$side"
    fi
done
if [[ -x experiments/target_040/dec05_e125_sampling/run.sh ]]; then
    experiments/target_040/dec05_e125_sampling/run.sh
fi
if [[ ! -s "$cache/sequence/pretrain.json" || ! -s "$cache/sequence/encoder-epoch3.pt" || ! -s "$cache/sequence/val-sequence.npy" || ! -s "$cache/sequence/test-sequence.npy" ]]; then
    "$python_bin" -u -m "$pkg.pretrain" --epochs 3
fi
if [[ -x experiments/target_040/dec05_native_trajectory/run.sh ]]; then
    experiments/target_040/dec05_native_trajectory/run.sh
fi
if [[ -x experiments/target_040/dec05_e125_packed/run.sh ]]; then
    experiments/target_040/dec05_e125_packed/run.sh
fi
if [[ ! -s "$native/distilled/exam-student/source.json" ]]; then
    experiments/target_040/dec04_native/run_student.sh
fi
for stage in source temporal oof; do
    scores="$cache/sequence-ranker/$stage"
    if [[ -s "$scores-metrics.json" && -s "$scores-val.npy" && -s "$scores-test.npy" ]]; then continue; fi
    "$python_bin" -u -m "$pkg.train" "$stage" --arch sequence-ranker --source-epochs 2 --use-epoch 2
done
