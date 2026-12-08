#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2
py=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec04_count
dest=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_count
if [[ ! -s "$dest/test/strict.json" ]]; then "$py" -u -m "$pkg.data"; fi
for f in full old20 strict; do
    if [[ ! -s "$dest/$f/results.json" ]]; then "$py" -u -m "$pkg.experts" "$f"; fi
done
if [[ ! -s "$dest/strict/pure.json" ]]; then "$py" -u -m "$pkg.pure"; fi
if [[ ! -s "$dest/transfer/results.json" ]]; then "$py" -u -m "$pkg.transfer"; fi
if [[ ! -s "$dest/trees-full/results.json" ]]; then "$py" -u -m "$pkg.trees"; fi
