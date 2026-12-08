#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$here/../../../../../.."
wheel=/home/lockr/.cache/uv/archive-v0
export PYTHONPATH="$wheel/YlZ_jnpoza7LlFKBJ5Ytn:$wheel/P00iYLfLiy03jQVgLo3_s:$wheel/uAteMaP_esekXqsZYxSlj:/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUDA_VISIBLE_DEVICES=""
module=${1:?Expected roster, detector_overlap, compact, score, v9 or metrics}
shift
case "$module" in roster|detector_overlap|compact|score|v9|metrics) ;; *) exit 2 ;; esac
exec /tmp/avito-ml-cup-2026/venv/bin/python -u -m "experiments.target_039.large_signal_search.retrieved_history_ranker.performance_audit.source_holdout.$module" "$@"
