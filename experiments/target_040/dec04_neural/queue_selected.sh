#!/usr/bin/env bash
# Run buyer-level adaptation of the early-selected E125 after the shared GPU is free.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache=.cache/target040/dec04_neural
gate=${1:-"$cache/sequence-ranker/oof-metrics.json"}
exec 9>"$cache/selected.queue.lock"
flock -n 9 || exit 1
while [[ ! -s "$gate" ]]; do sleep 8; done
export PYTHONPATH="$PWD/.cache/target040/reference"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python_bin=.cache/target040/fdx16p20/locked-env/bin/python
for stage in temporal oof; do
    scores="$cache/e125-checkpoints/$stage"
    if [[ -s "$scores-metrics.json" && -s "$scores-val.npy" && -s "$scores-test.npy" ]]; then continue; fi
    "$python_bin" -u -m experiments.target_040.dec04_neural.train "$stage" --arch e125 --adapt-selected
done
