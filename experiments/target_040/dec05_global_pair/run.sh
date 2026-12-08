#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/.cache/target040/reference:$PWD/.cache/target040/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then export PATH="$PATH:/usr/lib/wsl/lib"; fi
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
p=.cache/target040/fdx16p20/locked-env/bin/python
hostdir=/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026
out=$hostdir/dec05_global_pair
control=$hostdir/dec05_global_e125
unit=avito-dec05-global-e125.service
unset GLOBAL_E125_SIZE GLOBAL_E125_EPOCHS
case "$#" in
    0) ;;
    2)
        [[ "$1" == --scaled && "$2" == 65536 ]]
        export GLOBAL_E125_SIZE=65536 GLOBAL_E125_EPOCHS=4
        out="$out/scaled-65536-e4"
        control="$control/scaled-65536-e4"
        unit=avito-dec05-global-e125-64k.service
        ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
exec 8>"${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/avito-dec05-global-pair.lock"
flock 8
while systemctl --user is-active --quiet "$unit" || [[ ! -s "$control/results.json" ]]; do sleep 3; done
if [[ ! -s "$out/results.json" ]]; then
    "$p" -u -m experiments.target_040.dec05_global_pair.train
    "$p" -u -m experiments.target_040.dec05_global_pair.evaluate
fi
