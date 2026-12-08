#!/usr/bin/env bash
set -euo pipefail
wheel=/home/lockr/.cache/uv/archive-v0
export PYTHONPATH="$wheel/YlZ_jnpoza7LlFKBJ5Ytn:$wheel/P00iYLfLiy03jQVgLo3_s:$wheel/uAteMaP_esekXqsZYxSlj:/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m "experiments.target_039.large_signal_search.retrieved_history_ranker.v9_stream.packed61.$1" "${@:2}"
