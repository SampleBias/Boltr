#!/usr/bin/env bash
# Evaluate the fixture matrix against the configured Runpod CUDA worker.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FIXTURES="$ROOT/boltr-io/tests/fixtures/parity"
OUT="${1:-$ROOT/target/predict_parity}"
BOLTR="${BOLTR:-boltr}"
flags=(--device cuda --recycling-steps 3 --sampling-steps 200)
if [[ "${BOLTR_PARITY_SMOKE:-0}" == 1 ]]; then
    flags=(--device cuda --recycling-steps 0 --sampling-steps 5)
fi
if [[ -n "${BOLTR_PARITY_EXTRA_MOLS_DIR:-}" ]]; then
    flags+=(--extra-mols-dir "$BOLTR_PARITY_EXTRA_MOLS_DIR")
fi

mkdir -p "$OUT"
if [[ -n "${RUNPOD_POD_ID:-}" || "${BOLTR_RUNPOD_WORKER:-}" == 1 ]]; then
    "$BOLTR" doctor --require-device cuda
else
    "$BOLTR" doctor --remote --require-device cuda
fi

run_one() {
    local id="$1" mode="$2" expected_error="$3"
    shift 3
    local dest="$OUT/${id}_${mode}"
    mkdir "$dest"
    mkdir "$dest/input"
    cp "$FIXTURES/$id.yaml" "$dest/input/"
    if [[ -f "$FIXTURES/$id.cif" ]]; then
        cp "$FIXTURES/$id.cif" "$dest/input/"
    fi
    local cmd=("$BOLTR" predict "$dest/input/$id.yaml" --output "$dest/output"
        --preprocess "$mode" "${flags[@]}" "$@")
    if [[ -n "$expected_error" ]]; then
        if "${cmd[@]}" >"$dest/capability.log" 2>&1; then
            echo "Unexpected success for $id" >&2
            return 1
        fi
        grep -F -- "$expected_error" "$dest/capability.log"
        return
    fi
    "${cmd[@]}"
    python3 - "$dest/output/$id" "$id" <<'PYTHON'
import json
import sys
from pathlib import Path

record = Path(sys.argv[1])
receipt = json.loads((record / "boltr_predict_complete.txt").read_text())
if (
    receipt.get("status") != "predict_step_complete"
    or receipt.get("structure_source") != "native_diffusion"
    or not receipt.get("device", "").startswith("cuda")
    or not (record / f"{sys.argv[2]}_model_0.cif").is_file()
):
    raise SystemExit(f"Incomplete native CUDA result in {record}")
PYTHON
}

run_one protein_minimal native ""
if [[ "${BOLTR_PARITY_SMOKE:-0}" != 1 ]]; then
    run_one protein_minimal boltz ""
    run_one template_complex boltz ""
fi
run_one protein_ligand_affinity boltz "affinity prediction is not supported" --affinity
run_one constrained_complex boltz "native constraint/potential gradients are not implemented" --use-potentials
