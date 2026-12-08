#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 POLARS_MAX_THREADS=2 NUMBA_NUM_THREADS=2
py=.cache/target040/fdx16p20/locked-env/bin/python
pkg=experiments.target_040.dec04_shift
dest=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_shift
if [[ ! -s "$dest/sample.json" ]]; then
    "$py" -u -m "$pkg.sample"
elif [[ ! -s "$dest/train/info.json" ]]; then
    "$py" -u -c 'from experiments.target_040.dec04_shift.sample import OUT, matrix; import numpy as np; matrix.build("train",len(np.load(OUT/"build.npz")["roster"]),OUT/"build.npz",OUT)'
fi
for arm in uniform recent random density joint; do
    if [[ ! -s "$dest/$arm-fit.json" ]]; then "$py" -u -m "$pkg.rank" train "$arm"; fi
done
"$py" -u -m "$pkg.rank" evaluate
if [[ ! -s "$dest/candidate.json" ]]; then "$py" -u -m "$pkg.candidate"; fi
if [[ ! -s "$dest/size-matched/results.json" ]]; then "$py" -u -m "$pkg.matched"; fi
if [[ ! -s "$dest/panel-density160.json" ]]; then "$py" -u -m "$pkg.native_panel"; fi
