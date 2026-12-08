#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python_bin=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec04_neural
arch=${1:-content}
case "$arch" in
    content) epochs=3 ;;
    e125) epochs=5 ;;
    sequence-ranker)
        "$python_bin" -u -m "$pkg.pretrain" --epochs 3
        epochs=2
        ;;
    content-target|e125-target)
        for mode in temporal oof; do
            "$python_bin" -u -m "$pkg.target" "$mode" --arch "${arch%-target}"
        done
        exit 0
        ;;
    *) echo "Choose content, e125, sequence-ranker, content-target or e125-target." >&2; exit 2 ;;
esac
for mode in source temporal oof; do
    "$python_bin" -u -m "$pkg.train" "$mode" --arch "$arch" --source-epochs "$epochs" --use-epoch "$epochs"
done
