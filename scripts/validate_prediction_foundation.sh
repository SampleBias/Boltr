#!/usr/bin/env bash
# Offline correctness checks. Does not download weights, contact an MSA server,
# provision a Pod, deploy code, or run a full biological prediction.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

prediction_python="${BOLTR_VALIDATION_PYTHON:-python3}"
"${prediction_python}" -m unittest discover -s scripts -p 'test_*.py'
bash -n scripts/regression_compare_predict.sh
git diff --check
cargo test --workspace --locked --offline -j "${BOLTR_BUILD_JOBS:-1}"

if [[ "${BOLTR_VALIDATE_TCH:-0}" == 1 ]]; then
    # Configure LIBTORCH and its runtime library path before invoking this script.
    # Only these two backend Python-reference tensor fixtures are checked in.
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
    BOLTR_RUN_MSA_GOLDEN=1 BOLTR_RUN_PAIRFORMER_GOLDEN=1 \
        cargo test --workspace --all-features --locked --offline -j "${BOLTR_BUILD_JOBS:-1}"
else
    echo "Native backend not checked; set BOLTR_VALIDATE_TCH=1 with a compatible LibTorch installation."
fi

echo "Foundation checks passed. Full checkpoint parity, GPU capacity and scientific quality are separate acceptance gates."
