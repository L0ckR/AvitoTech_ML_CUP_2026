#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
marker=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec05_global_pair/results.json
echo "Waiting for both $marker and completion of avito-dec05-global-pair.service"
while [[ ! -s "$marker" ]] || systemctl --user is-active --quiet avito-dec05-global-pair.service; do
    sleep 12
done
echo "PairRanker released GPU. Starting the 65536-per-arm experiment."
exec experiments/target_040/dec05_global_e125/run.sh --scaled 65536 4
