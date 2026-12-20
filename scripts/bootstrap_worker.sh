#!/usr/bin/env bash
# Prepare the pinned native worker on a Linux Runpod with NVIDIA CUDA 13.2 support.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
cache="${BOLTZ_CACHE:-$root/cache}"
profile="${BOLTR_ASSET_PROFILE:-structure}"
python="${BOLTR_VENV_PYTHON:-python3}"
if [[ "$profile" != structure && "$profile" != full ]]; then
    echo "BOLTR_ASSET_PROFILE must be structure or full" >&2
    exit 2
fi
if [[ -z "${RUNPOD_POD_ID:-}" && "${BOLTR_RUNPOD_WORKER:-}" != 1 ]]; then
    echo "Run this setup on the Runpod worker." >&2
    exit 2
fi
command -v cargo >/dev/null
bash scripts/ensure_openssl_build_deps.sh
if [[ ! -x .venv/bin/python ]]; then
    "$python" -m venv .venv
fi
py="$root/.venv/bin/python"
"$py" -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13), "worker requires Python 3.11-3.13"'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu132 'torch==2.15.0+cu132'
"$py" -m pip install setuptools wheel 'numpy<2' 'safetensors==0.5.3' 'omegaconf==2.3.0' 'rdkit==2025.3.5'
"$py" -c 'import torch; assert torch.__version__ == "2.15.0+cu132" and torch.cuda.is_available(), "worker requires PyTorch 2.15.0+cu132 and CUDA"'
ref_venv="${BOLTR_BOLTZ_VENV:-$root/.venv-boltz}"
BOLTR_BOLTZ_VENV="$ref_venv" BOLTR_BOLTZ_PYTHON="$python" BOLTR_BOLTZ_TORCH_VERSION=2.4.1 bash scripts/bootstrap_boltz_gpu_venv.sh
ref_venv="$(realpath "$ref_venv")"
"$ref_venv/bin/python" -c 'import torch; from importlib.metadata import version; assert version("boltz") == "2.2.1" and torch.cuda.is_available()'
export PATH="$root/.venv/bin:$PATH"
export LIBTORCH_USE_PYTORCH=1
unset LIBTORCH_BYPASS_VERSION_CHECK
torch_lib="$("$py" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')"
export LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --locked --release -p boltr-cli --features tch
bin="$(realpath "${CARGO_TARGET_DIR:-$root/target}/release/boltr")"
export BOLTR_EXPORT_PYTHON="$py"
"$bin" doctor --json --require-device cuda
"$bin" download --version boltz2 --profile "$profile" --require-export --cache-dir "$cache"
"$py" "$root/scripts/prepare_worker_chemistry.py" "$cache"

# SSH does not activate a virtualenv. Publish the worker entry point with the same runtime.
mkdir -p "$root/bin"
wrapper="$(mktemp "$root/bin/.boltr.XXXXXXXX")"
trap 'rm -f "$wrapper"' EXIT
{
    echo '#!/usr/bin/env bash'
    echo 'set -eu'
    printf 'export PATH=%q:%q:"$PATH"\n' "$root/.venv/bin" "$ref_venv/bin"
    printf 'export BOLTR_BOLTZ_PYTHON=%q\n' "$ref_venv/bin/python"
    printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$torch_lib"
    printf 'if [[ -z "${BOLTZ_CACHE:-}" ]]; then export BOLTZ_CACHE=%q; fi\n' "$(realpath "$cache")"
    printf 'exec %q "$@"\n' "$bin"
} > "$wrapper"
chmod 755 "$wrapper"
mv -f "$wrapper" "$root/bin/boltr"
printf 'Worker executable %s\nCache %s\n' "$root/bin/boltr" "$cache"
