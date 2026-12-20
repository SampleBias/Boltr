#!/usr/bin/env bash
# Create repo-local .venv with a PyTorch version whose **C++ headers match tch 0.27**
# (torch-sys bundles libtch generated for LibTorch / PyTorch 2.15.0).
#
# - Uses Python 3.13 / 3.12 / 3.11: official PyTorch 2.15 wheels + stable ABI for tch.
# - Pins torch==2.15.0 so C++ compile of libtch succeeds (bypassing the version *string* check is NOT enough).
#
# Run:  bash scripts/bootstrap_dev_venv.sh
#       bash scripts/bootstrap_dev_venv.sh --force   # remove existing .venv first
#       BOLTR_INSTALL_BOLTZ=0 bash scripts/bootstrap_dev_venv.sh   # skip upstream boltz PyPI CLI (faster CI / tch-only)
#
# Then: scripts/cargo-tch test -p boltr-backend-tch --features tch-backend

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Must match boltr-backend-tch's tch (torch-sys) expected LibTorch API.
TORCH_PIN="${BOLTR_TORCH_VERSION:-2.15.0}"

WANT_FORCE=0
if [[ "${1:-}" == "--force" ]]; then
  WANT_FORCE=1
  shift || true
fi

pick_venv_python() {
  if [[ -n "${BOLTR_VENV_PYTHON:-}" ]]; then
    if command -v "$BOLTR_VENV_PYTHON" >/dev/null 2>&1; then
      echo "$BOLTR_VENV_PYTHON"
      return
    fi
    echo "BOLTR_VENV_PYTHON=$BOLTR_VENV_PYTHON not found" >&2
    exit 1
  fi
  local p
  for p in python3.12 python3.11 python3.13; do
    if command -v "$p" >/dev/null 2>&1; then
      echo "$p"
      return
    fi
  done
  echo "No python3.11 / python3.12 / python3.13 on PATH." >&2
  echo "tch 0.27 requires PyTorch ${TORCH_PIN} headers." >&2
  echo "  • Or skip Python torch: DEVELOPMENT.md Path A (LibTorch ${TORCH_PIN} zip), unset LIBTORCH_USE_PYTORCH." >&2
  exit 1
}

VPY="$(pick_venv_python)"
echo "Using $VPY for .venv ($(command -v "$VPY"))"

if ! "$VPY" -c 'import sys; v=sys.version_info; raise SystemExit(0 if v.major==3 and 11<=v.minor<=13 else 1)'; then
  echo "ERROR: $VPY must be Python 3.11, 3.12, or 3.13 for tch 0.27 + torch ${TORCH_PIN}." >&2
  exit 1
fi

# Only remove .venv after we know a compatible interpreter exists (so --force can't strand you with no venv).
if [[ "$WANT_FORCE" -eq 1 ]]; then
  rm -rf .venv
fi

if [[ ! -d .venv ]]; then
  "$VPY" -m venv .venv
fi

if ! .venv/bin/python -c 'import sys; v=sys.version_info; raise SystemExit(0 if v.major==3 and 11<=v.minor<=13 else 1)'; then
  VNOW="$(.venv/bin/python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
  echo "ERROR: Existing .venv uses Python ${VNOW}, not 3.11–3.13." >&2
  echo "Recreate it:  bash scripts/bootstrap_dev_venv.sh --force" >&2
  exit 1
fi

.venv/bin/pip install -U pip
# torch-sys probes Python via torch.utils.cpp_extension → requires setuptools (not always pulled by torch wheels).
# omegaconf: Lightning/Boltz .ckpt unpickling (torch.load) resolves OmegaConf types in the checkpoint.
# numpy: safetensors.torch serializes tensors through NumPy when exporting checkpoints.
# Keep NumPy <2 so the optional upstream `boltz` CLI remains dependency-compatible.
.venv/bin/pip install setuptools wheel "torch==${TORCH_PIN}" safetensors omegaconf "numpy<2"
# Upstream Python `boltz` CLI: needed for `boltr predict --preprocess boltz|auto`. Opt out: BOLTR_INSTALL_BOLTZ=0
if [[ "${BOLTR_INSTALL_BOLTZ:-1}" != "0" ]]; then
  .venv/bin/pip install boltz
fi

echo
echo "Installed setuptools, torch==${TORCH_PIN}, safetensors, omegaconf, numpy into $ROOT/.venv"
if [[ "${BOLTR_INSTALL_BOLTZ:-1}" != "0" ]]; then
  echo "Installed upstream boltz CLI into $ROOT/.venv (skip next time: BOLTR_INSTALL_BOLTZ=0)"
fi
.venv/bin/python -c "import torch; print('torch:', torch.__version__, 'python:', __import__('sys').version.split()[0])"
echo
echo "Build:"
echo "  scripts/cargo-tch test -p boltr-backend-tch --features tch-backend"
echo "Or:"
echo "  source .venv/bin/activate && export LIBTORCH_USE_PYTORCH=1 && cargo test -p boltr-backend-tch --features tch-backend"
