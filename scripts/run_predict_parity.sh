#!/usr/bin/env bash
# Full (slow) prediction parity runs for the four fixtures in
# boltr-io/tests/fixtures/parity/. Requires: boltr --features tch, boltz on PATH,
# Boltz2 checkpoints in BOLTZ_CACHE or ~/.cache/boltr.
#
# Usage (from repo root):
#   scripts/run_predict_parity.sh [OUT_DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FIXTURE_DIR="$ROOT/boltr-io/tests/fixtures/parity"
OUT="${1:-$ROOT/target/predict_parity}"
BOLTR="${BOLTR:-boltr}"

if ! command -v "$BOLTR" >/dev/null 2>&1 && [[ "$BOLTR" == "boltr" ]]; then
  echo "error: boltr not on PATH (build with: scripts/cargo-tch build -p boltr-cli --features tch --release)" >&2
  exit 1
fi
if ! command -v boltz >/dev/null 2>&1; then
  echo "error: upstream boltz CLI not on PATH" >&2
  exit 1
fi

mkdir -p "$OUT"

stage_input() {
  local dest="$1"
  mkdir -p "$dest/input"
  cp -a "$FIXTURE_DIR/." "$dest/input/"
}

run_one() {
  local id="$1"
  local tag="$2"
  shift 2
  local dest="$OUT/${id}_${tag}"
  stage_input "$dest"
  local yaml="$dest/input/${id}.yaml"
  echo "==> $id/$tag: $BOLTR predict $yaml $*"
  "$BOLTR" predict "$yaml" --output "$dest/output" "$@"
}

run_one protein_minimal native --preprocess native --recycling-steps 3 --sampling-steps 200
run_one protein_minimal boltz --preprocess boltz --recycling-steps 3 --sampling-steps 200
run_one protein_ligand_affinity boltz --preprocess boltz --affinity --recycling-steps 3 --sampling-steps 200
run_one template_complex boltz --preprocess boltz --recycling-steps 3 --sampling-steps 200
run_one constrained_complex boltz --preprocess boltz --use-potentials --recycling-steps 3 --sampling-steps 200

echo "wrote $OUT (compare boltr_predict_args.json / boltr_predict_complete.txt / structures per docs/PREDICTION_PARITY_BASELINE.md)"
