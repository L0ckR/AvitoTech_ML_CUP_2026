#!/usr/bin/env bash
# Score frozen sequence encoders with source-only offsets. The identity ablation follows the student.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache=.cache/target040/dec04_neural
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
arch=${1:-sequence}
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python_bin=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec04_neural
case "$arch" in
    sequence)
        while [[ ! -s "$cache/sequence/test-sequence.npy" ]]; do sleep 8; done
        ;;
    sequence-id8)
        while [[ ! -s "$host/dec04_native/distilled/exam-student/source.json" || ! -s "$cache/e125-checkpoints/oof-metrics.json" ]]; do sleep 8; done
        if [[ ! -s "$cache/$arch/encoder-epoch3.pt" || ! -s "$cache/$arch/pretrain.json" ]]; then
            "$python_bin" -u -m "$pkg.pretrain" --epochs 3 --id-min-frequency 8
        elif [[ ! -s "$cache/$arch/val-sequence.npy" || ! -s "$cache/$arch/test-sequence.npy" ]]; then
            "$python_bin" -u -m "$pkg.pretrain" --epochs 3 --id-min-frequency 8 --score-only
        fi
        ;;
    *) echo "Choose sequence or sequence-id8." >&2; exit 2 ;;
esac
for offset in content historical-full; do
    if [[ -s "$cache/$arch/probe-$offset/metrics.json" ]]; then continue; fi
    anchor="$cache/content/source-{split}.npy"
    if [[ "$offset" == historical-full ]]; then anchor=".cache/target040/fdx-pilot-all/fdx-{split}.npy"; fi
    taskset -c 4,5 "$python_bin" -u -m "$pkg.sequence_probe" "$arch" --anchor "$anchor" --tag "$offset"
done
