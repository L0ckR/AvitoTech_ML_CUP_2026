#!/usr/bin/env bash
# Scale the measured small FDX with the project's prepared competition data.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export AVITO_PATHS="$PWD/.cache/target040/fdx16p20/paths.toml"
export PYTHONPATH="$PWD/.cache/target040/reference"
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
pilot_python=.cache/target040/fdx16p20/locked-env/bin/python
pilot_module=experiments.target_040.fdx_pilot
full_dir="${FDX_OUTPUT:-.cache/target040/fdx-pilot-all}"
trajectory_dir=.cache/target040/trajectory/causal-65536/encoder192/step-6336
for required in "$pilot_python" "$AVITO_PATHS" "$trajectory_dir/val.parquet" "$trajectory_dir/test.parquet"; do
  if [[ ! -s "$required" ]]; then
    echo "Missing prepared input: $required" >&2
    exit 1
  fi
done

"$pilot_python" -u -m "$pilot_module.train" --output "$full_dir" \
  --feeds 0 --epochs 10 --width 192 --history 256 --max-candidates 8192 --max-feeds 128 \
  --stage baseline teacher fdx "$@"
"$pilot_python" -u -m "$pilot_module.adapt" --output "$full_dir" --checkpoint "$full_dir/fdx.pt" \
  --trajectory "$trajectory_dir"
"$pilot_python" -u -m "$pilot_module.standalone" --source "$full_dir" --output "$full_dir/standalone"
echo "$full_dir/standalone/submission.parquet"
