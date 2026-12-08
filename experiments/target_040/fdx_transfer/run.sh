#!/usr/bin/env bash
# Rebuild the FDX signal and extend the LambdaMART features in the previous ensemble.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mode=${1:-pilot}
cache=.cache/target040
case "$mode" in
  pilot)
    student=${FDX_STUDENT_DIR:-$cache/fdx-pilot-dec02}
    output=${FDX_TRANSFER_DIR:-$cache/fdx-transfer-replay}
    size=(--feeds 32768 --width 128 --epochs 3)
    ;;
  20pct)
    student=${FDX_STUDENT_DIR:-$cache/fdx-20pct}
    output=${FDX_TRANSFER_DIR:-$cache/fdx-transfer-20pct}
    size=(--feeds 630242 --width 128 --epochs 3 --sample-seed 20261202 --seed 951 --resume-epochs)
    ;;
  full)
    student=${FDX_STUDENT_DIR:-$cache/fdx-pilot-all}
    output=${FDX_TRANSFER_DIR:-$cache/fdx-transfer-all}
    size=(--feeds 0 --width 192 --epochs 10 --resume-epochs)
    ;;
  *)
    echo "Usage: $0 [pilot|20pct|full]" >&2
    exit 2
    ;;
esac
export PYTHONPATH="$PWD/$cache/reference"
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
export AVITO_PATHS="$PWD/$cache/fdx16p20/paths.toml"
fdx_python="$cache/fdx16p20/locked-env/bin/python"
graph_python="$cache/runtime/bin/python"
pkg=experiments.target_040.fdx_transfer
student_pkg=experiments.target_040.fdx_pilot
cached() {
    [[ "$mode" == 20pct ]] && "$fdx_python" -m "$pkg.release20" --student "$student" --run "$output" --check "$1"
}
if ! cached student; then
    "$fdx_python" -u -m "$student_pkg.train" --output "$student" "${size[@]}" \
        --history 256 --max-candidates 8192 --max-feeds 128 --stage baseline teacher fdx
fi
if [[ "$mode" == 20pct ]]; then
    if ! cached adapted; then
        "$fdx_python" -u -m "$student_pkg.adapt" --output "$student" --checkpoint "$student/fdx.pt" \
            --trajectory "$cache/trajectory/causal-65536/encoder192/step-6336"
    fi
    if ! cached standalone; then
        "$fdx_python" -u -m "$student_pkg.standalone" --source "$student" --output "$output/standalone"
    fi
    PYTHONPATH="$PYTHONPATH:$PWD/$cache/fdx-pilot-eval-deps" \
        "$fdx_python" -u -m "$pkg.student_comparison" --student "$student" --standalone "$output/standalone"
fi

export AVITO_PATHS="$PWD/experiments/target_040/reference_inputs/paths.toml"
export NUMBA_NUM_THREADS=6
if ! cached temporal; then
    "$graph_python" -u -m "$pkg.tree" chronological --arm fdx_logits --threads 6 --pilot "$student" --run "$output/tree"
fi
if ! cached oof; then
    "$graph_python" -u -m "$pkg.tree" oof-test --threads 6 --pilot "$student" --run "$output/tree"
fi
if ! cached public; then
    "$graph_python" -u -m "$pkg.public" --candidate tree --run "$output"
fi

export PYTHONPATH="$PYTHONPATH:$PWD/$cache/fdx-pilot-eval-deps"
if [[ "$mode" == 20pct ]]; then
    "$fdx_python" -u -m "$pkg.release20" --student "$student" --run "$output"
    exit 0
fi
"$fdx_python" -m "$pkg.verify" --val "$output/tree/tree-temporal-val.parquet" --report "$output/tree/tree-temporal.json" \
    --pair control=score --out "$output/tree/tree-temporal-verification.json"
"$fdx_python" -m "$pkg.verify" --val "$output/tree/tree-oof-val.parquet" --report "$output/tree/tree-oof.json" \
    --pair control=score --submission "$output/tree/submission-tree.parquet" --test-predictions "$output/tree/tree-test-raw.parquet" \
    --out "$output/tree/tree-oof-verification.json"
echo "$output/public/submission.parquet"
