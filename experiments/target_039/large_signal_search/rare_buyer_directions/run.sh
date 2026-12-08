#!/bin/bash
set -euo pipefail
archive=/home/lockr/.cache/uv/archive-v0
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$archive/YlZ_jnpoza7LlFKBJ5Ytn:$archive/P00iYLfLiy03jQVgLo3_s:$archive/uAteMaP_esekXqsZYxSlj:/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
case "$1" in
  fit|val|test) exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m experiments.target_039.large_signal_search.rare_buyer_directions.model "$1" ;;
  select|verify|release) exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m experiments.target_039.large_signal_search.rare_buyer_directions.evaluate "$1" ;;
  audit) exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m experiments.target_039.large_signal_search.rare_buyer_directions.audit ;;
  *) exit 2 ;;
esac
