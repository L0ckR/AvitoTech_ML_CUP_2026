#!/usr/bin/env bash
# Reuse the local offline CPython 3.12, CUDA PyTorch and Numba wheels.
set -euo pipefail
case "${1:-}" in
  learn|predict|check|report|replay_resume|context_cache|context_benchmark|full_epochs) module="$1" ;;
  *) echo "Usage: bash run_local.sh {learn|predict|check|report|replay_resume|context_cache|context_benchmark|full_epochs} [arguments]" >&2; exit 2 ;;
esac
shift
archive=/home/lockr/.cache/uv/archive-v0
numpy312="$archive/YlZ_jnpoza7LlFKBJ5Ytn"
numba312="$archive/P00iYLfLiy03jQVgLo3_s"
llvm312="$archive/uAteMaP_esekXqsZYxSlj"
extra=/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages
export PYTHONPATH="$numpy312:$numba312:$llvm312:$extra${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m "experiments.target_039.large_signal_search.retrieved_history_ranker.v9_stream.$module" "$@"
