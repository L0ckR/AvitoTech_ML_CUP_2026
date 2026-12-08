#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2
d=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
p=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec04_exposure
out="$d/dec04_exposure/global-panel"
if [[ ! -s "$out/train/info.json" ]]; then
    "$p" -u -m "$pkg.matrix" train --panel "$d/dec04_native/global-panel.npz" --output "$out"
fi
arms=(uniform uniform_corrected adapted corrected)
for arm in "${arms[@]}"; do
    if [[ ! -s "$out/$arm.lgb" ]]; then "$p" -u -m "$pkg.fit" fit "$arm" --output "$out"; fi
done
"$p" -u -m "$pkg.fit" predict "${arms[@]}" --output "$out"
