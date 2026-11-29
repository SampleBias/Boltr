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
- Affinity, steering and full PDE requests return capability errors. The fixture matrix records the requested artifacts for future qualification.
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

The default checks verify fixture presence, schema and documentation. Run the opt-in smoke from a workstation with a Runpod connection profile. It submits the small protein fixture to the GPU with 0 recycles and 5 steps, checks the native CUDA receipt and structure, and exercises the affinity and steering capability errors.

```sh
cargo test --locked -p boltr-io --test parity_fixtures
BOLTR_RUN_PREDICT_PARITY=1 cargo test --locked -p boltr-cli --test predict_parity
```

The full matrix uses 3 recycles and 200 sampling steps. Set `BOLTR` to the workstation client and `BOLTR_PARITY_EXTRA_MOLS_DIR` to the worker chemistry directory if needed. Choose a fresh output directory. The script preserves the downloaded files and capability logs.

```sh
BOLTR=./target/release/boltr scripts/run_predict_parity.sh results/fixture-matrix
```

These are capability and artifact checks. Accuracy comparisons require the paired evaluator and reference structures.
