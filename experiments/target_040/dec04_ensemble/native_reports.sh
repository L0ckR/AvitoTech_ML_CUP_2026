#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
base=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
p=.cache/target040/fdx16p20/locked-env/bin/python
ready=(warm-external/results.json exam-adapted/source.json warm-production/results.json warm-previous20/results.json panel-density160/covis/exam-adapted/source.json)
experiments=(historical-distilled-donors strict-first-native historical-source-warm previous20-source-warm strict-native-density)
for ((i=0;i<${#ready[@]};i++)); do
    (
        while [[ ! -s "$base/dec04_native/${ready[i]}" ]]; do sleep 8; done
        stage=${experiments[i]}
        "$p" -u -m experiments.target_040.dec04_ensemble.mixer "$stage"
        dst="experiments/target_040/dec04_ensemble"
        cp "$base/dec04_ensemble/$stage/metrics.json" "$dst/$stage.json"
        if [[ ! -e "$dst/artifacts/$stage" ]]; then ln -s "$base/dec04_ensemble/$stage" "$dst/artifacts/$stage"; fi
    ) &
done
wait
