#!/usr/bin/env bash
# Retrain the base and apply the 80/10/10 recipe measured on ODS.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache=.cache/target040
student=${FDX_STUDENT_DIR:-$cache/fdx-pilot-all}
output=${FDX_TRANSFER_DIR:-$cache/fdx-transfer-all}
export AVITO_RANKER_RAM_INPUTS=${AVITO_RANKER_RAM_INPUTS:-1}
export AVITO_RANKER_DROP_SOURCE_CACHE=${AVITO_RANKER_DROP_SOURCE_CACHE:-1}
export AVITO_RANKER_HOST_GATHER=${AVITO_RANKER_HOST_GATHER:-1}
./experiments/target_040/fdx_transfer/run.sh full
export AVITO_PATHS="$PWD/experiments/target_040/reference_inputs/paths.toml"
export PYTHONPATH="$PWD/$cache/reference:$PWD/$cache/fdx-pilot-eval-deps"
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
release_args=()
if [[ -n ${FDX_RELEASE_DIR:-} ]]; then
    release_args+=(--out "$FDX_RELEASE_DIR")
fi
"$cache/fdx16p20/locked-env/bin/python" -u -m experiments.target_040.fdx_transfer.full_release \
    --student "$student" --run "$output" "${release_args[@]}"
touch "$output/.full-complete"
