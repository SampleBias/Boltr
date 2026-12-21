#!/usr/bin/env bash
# Source from repo root:  source scripts/env_libtorch_cuda.sh
# Sets LIBTORCH to third_party/libtorch (CUDA cu132 2.15.0) and extends LD_LIBRARY_PATH.
# Requires: unpacked LibTorch at third_party/libtorch (see DEVELOPMENT.md Path A).

set -euo pipefail
_THIS="${BASH_SOURCE[0]:-$0}"
ROOT="$(cd "$(dirname "$_THIS")/.." && pwd)"
export LIBTORCH="${BOLTR_LIBTORCH:-$ROOT/third_party/libtorch}"
# PyTorch 2.15 Linux LibTorch distributions use the C++11 ABI by default.
export LIBTORCH_CXX11_ABI="${LIBTORCH_CXX11_ABI:-1}"
unset LIBTORCH_USE_PYTORCH
if [[ ! -f "$LIBTORCH/lib/libtorch_cuda.so" ]]; then
  echo "Missing $LIBTORCH/lib/libtorch_cuda.so — download cu132 LibTorch 2.15.0 into third_party/libtorch (DEVELOPMENT.md)." >&2
  exit 1
fi
export LD_LIBRARY_PATH="$LIBTORCH/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
