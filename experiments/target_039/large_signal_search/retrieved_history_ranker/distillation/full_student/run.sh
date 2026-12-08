#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
runner=/tmp/avito-ml-cup-2026/venv/bin/python
pkg=experiments.target_039.large_signal_search.retrieved_history_ranker.distillation.full_student
result=experiments/target_039/large_signal_search/retrieved_history_ranker/distillation/full_student/trained.json
while [[ ! -f "$result" ]]; do
    "$runner" -u -m "$pkg.fit"
done
exec nice -n 8 "$runner" -u -m "$pkg.evaluate"
