# Prediction Parity Baseline

This document is the **opt-in fixture matrix** for Boltr vs upstream Boltz/Boltz2.
Compare with the same YAML, checkpoint family, preprocess artifacts, and inference
settings **before** changing model behavior.

Checked-in inputs live in [`boltr-io/tests/fixtures/parity/`](../boltr-io/tests/fixtures/parity/).
Machine-readable copy: [`manifest.json`](../boltr-io/tests/fixtures/parity/manifest.json).

## Fixture Matrix

| Fixture | YAML | Purpose | Preferred preprocess | CLI extras | Required outputs |
| --- | --- | --- | --- | --- | --- |
| `protein_minimal` | [`protein_minimal.yaml`](../boltr-io/tests/fixtures/parity/protein_minimal.yaml) | Protein-only structure smoke and confidence ranking | `native` and `boltz` | — | structure, `boltr_predict_complete.txt`, resolved predict args |
| `protein_ligand_affinity` | [`protein_ligand_affinity.yaml`](../boltr-io/tests/fixtures/parity/protein_ligand_affinity.yaml) | Boltz2 affinity path, ligand mask, MW correction | `boltz` | `--affinity` | structure, affinity JSON, selected sample metadata |
| `template_complex` | [`template_complex.yaml`](../boltr-io/tests/fixtures/parity/template_complex.yaml) + [`template_complex.cif`](../boltr-io/tests/fixtures/parity/template_complex.cif) | Template feature parity | `boltz` | — | structure, template usage status, confidence metrics |
| `constrained_complex` | [`constrained_complex.yaml`](../boltr-io/tests/fixtures/parity/constrained_complex.yaml) | Potentials / steering | `boltz` | `--use-potentials` | structure |

`protein_minimal` sets `msa: empty` so native preprocess is an explicit single-sequence opt-in.
The other three fixtures are **not** native-eligible (ligand, templates, or constraints).

## Current Boltr Status

- Inference path: `load_input` → collate → `Boltz2Model::predict_step`.
- CLI defaults match Boltz predict: recycling `3`, sampling steps `200`, diffusion samples `1`.
- `--quality-preset` adds diffusion samples `2`, serial sampling, and high-fidelity Boltz preprocess.
- Templates: YAML `templates:` is accepted; `TemplateV2Module` is built when the checkpoint has `use_templates`. Dummy all-zero templates contribute zero pair bias.
- Potentials: `--use-potentials` is accepted. Residue-constraint keys and FK resampling are wired; several potential **gradients** are still stubs (chiral/stereo/planar/VDW/template).
- Affinity: single-output Rust path; paired/ensemble affinity fields are an open parity decision.
- Confidence ranking runs when `diffusion_samples > 1` (or PAE/PDE / `BOLTR_ENABLE_NATIVE_CONFIDENCE=1`).
- RunPod uses the same CLI; it should not change numerics except through device, timeout, or transfer failures.

## Comparison Checklist

For each fixture, store the upstream and Boltr command lines plus:

- resolved predict args (`recycling_steps`, `sampling_steps`, `diffusion_samples`, `max_parallel_samples`)
- preprocess mode and whether upstream Boltz produced the bundle
- selected structure sample and ranking metric
- confidence availability and key confidence scores
- affinity value, binary probability, MW correction status, and selected sample
- completion status (`predict_step_complete` vs fallback/reference status)

## Opt-In Gate

Always-on CI only checks that fixtures parse and this document names them.

Full comparison is GPU- and checkpoint-dependent:

```bash
# Fixture parse + CLI summary smoke (requires `boltz` on PATH)
BOLTR_RUN_PREDICT_PARITY=1 scripts/cargo-tch test -p boltr-cli --features tch --test predict_parity

# Same gate, plus boltr-io schema checks (no GPU)
cargo test -p boltr-io --test parity_fixtures

# Full Boltz preprocess + Boltr predict (GPU, checkpoints, slow)
scripts/run_predict_parity.sh
```

Hold recycling `3` / sampling `200` unless you are debugging. The cargo opt-in native smoke for `protein_minimal` uses `0` / `5` only so it can finish on CPU.
