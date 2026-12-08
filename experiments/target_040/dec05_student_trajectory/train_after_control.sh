#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
ready="$host/dec05_student_trajectory/train.json"
while [[ ! -s "$host/dec05_student_seeds/results.json" || ! -s "$ready" ]] || ! /usr/bin/grep -Fq '"sha256":' "$ready"; do
    sleep 20
done
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 OMP_NUM_THREADS=2
exec .cache/target040/fdx16p20/locked-env/bin/python -u -m experiments.target_040.dec05_student_seeds.replica --trajectory
