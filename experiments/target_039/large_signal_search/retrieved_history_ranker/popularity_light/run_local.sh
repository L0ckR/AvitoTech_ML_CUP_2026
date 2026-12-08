#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  arm|evaluate|forecast|queue|smoke) module="$1" ;;
  *) echo "Usage: bash run_local.sh {arm|evaluate|forecast|queue|smoke} [arguments]" >&2; exit 2 ;;
esac
shift
archive=/home/lockr/.cache/uv/archive-v0
extra=/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages
export PYTHONPATH="$archive/YlZ_jnpoza7LlFKBJ5Ytn:$archive/P00iYLfLiy03jQVgLo3_s:$archive/uAteMaP_esekXqsZYxSlj:$extra${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m "experiments.target_039.large_signal_search.retrieved_history_ranker.popularity_light.$module" "$@"
