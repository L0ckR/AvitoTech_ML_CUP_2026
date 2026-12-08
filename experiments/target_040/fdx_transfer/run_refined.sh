#!/usr/bin/env bash
# Apply the FDX-prior refinement after preparing the corresponding run.sh mode.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mode=${1:-20pct}
cache=.cache/target040
case "$mode" in
  20pct) student=$cache/fdx-20pct; parent=$cache/fdx-transfer-20pct ;;
  full) student=$cache/fdx-pilot-all; parent=$cache/fdx-transfer-all ;;
  *) echo "Usage: $0 [20pct|full]" >&2; exit 2 ;;
esac
student=${FDX_STUDENT_DIR:-$student}
parent=${FDX_TRANSFER_DIR:-$parent}
work=$cache/fdx-refine-$mode/prior-tree
export PYTHONPATH="$PWD/$cache/reference:$PWD/$cache/fdx-pilot-eval-deps"
export AVITO_PATHS="$PWD/experiments/target_040/reference_inputs/paths.toml"
export POLARS_MAX_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
pkg=experiments.target_040.fdx_transfer
"$cache/runtime/bin/python" -u -m "$pkg.refine_tree" --pilot "$student" --parent "$parent/tree" --out "$work"
"$cache/fdx16p20/locked-env/bin/python" -u -m "$pkg.refine_release" \
    --student "$student" --run "$parent" --work "$work" --output "experiments/target_040/fdx_transfer/refined-$mode"
