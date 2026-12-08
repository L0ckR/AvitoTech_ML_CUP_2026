#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    run|evaluate|folds|progress|stage_series|checkpoint_pool|chronological_mix.compare|swa_source) module="$1" ;;
    *) echo "Usage: bash run_local.sh {run|evaluate|folds|progress|stage_series|checkpoint_pool|chronological_mix.compare|swa_source} [arguments]" >&2; exit 2 ;;
esac
shift
archive=/home/lockr/.cache/uv/archive-v0
graph_env=/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages
fold_env=/tmp/avito-grouped-roster-venv/lib/python3.12/site-packages
export PYTHONPATH="$archive/YlZ_jnpoza7LlFKBJ5Ytn:$archive/P00iYLfLiy03jQVgLo3_s:$archive/uAteMaP_esekXqsZYxSlj:$graph_env:$fold_env${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m "experiments.target_039.large_signal_search.retrieved_history_ranker.grouped_adaptation.$module" "$@"
