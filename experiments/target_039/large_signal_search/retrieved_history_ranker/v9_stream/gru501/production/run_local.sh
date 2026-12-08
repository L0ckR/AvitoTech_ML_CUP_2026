#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Anchor module resolution when the persistent launcher is run outside the repository.
repo=$(cd -- "$here/../../../../../../.." && pwd)
cd -- "$repo"
wheel=/home/lockr/.cache/uv/archive-v0
export PYTHONPATH="$wheel/YlZ_jnpoza7LlFKBJ5Ytn:$wheel/P00iYLfLiy03jQVgLo3_s:$wheel/uAteMaP_esekXqsZYxSlj:/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
action=${1:?expected a production module name, launch or status}
shift
case "$action" in
  launch|status) set -- "--$action" "$@"; action=driver ;;
  worker|predict|evaluate|cpu|audit|driver) ;;
  *) echo "Unknown GRU production action: $action" >&2; exit 2 ;;
esac
exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m "experiments.target_039.large_signal_search.retrieved_history_ranker.v9_stream.gru501.production.$action" "$@"
