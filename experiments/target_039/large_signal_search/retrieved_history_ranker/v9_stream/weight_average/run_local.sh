#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  smoke|driver|evaluate) module="$1" ;;
  *) echo "Expected smoke, driver or evaluate" >&2; exit 2 ;;
esac
shift
archive=/home/lockr/.cache/uv/archive-v0
export CUDA_VISIBLE_DEVICES="" NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
export PYTHONPATH="$archive/YlZ_jnpoza7LlFKBJ5Ytn:$archive/P00iYLfLiy03jQVgLo3_s:$archive/uAteMaP_esekXqsZYxSlj:/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m "experiments.target_039.large_signal_search.retrieved_history_ranker.v9_stream.weight_average.$module" "$@"
