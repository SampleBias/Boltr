# Milestone 2 — checkpoint architecture and pre-load validation

Date: 2026-09-16. Follows [milestone 1](IMPLEMENTATION_STATUS.md) and the
[approved phased review](PREDICTION_REVIEW_AND_PLAN.md). Local, uncommitted work;
no push, deployment, GPU rental or system-permission changes.

## Outcome and acceptance boundary

The native production route now builds its supported graph from validated,
checkpoint-bound settings, and audits weights before copying them into that graph.
This closes a concrete configuration/loading unit of phase 1. **It does not close
full-model parity, scientific accuracy, or GPU performance acceptance.**

Previously, MSA and Pairformer options were silently dropped, and the input
embedder borrowed the score network's encoder depth/head count. A checkpoint could
therefore be evaluated with the wrong attention configuration even when weight
names and some shapes happened to match. The non-default fixture deliberately
uses different embedder and score-encoder settings to detect this regression.

## Implemented mappings

| Checkpoint settings | Native path now controlled |
| --- | --- |
| `embedder_args.atom_encoder_depth/heads` | Input embedder, independently of diffusion |
| `pairformer_args` | Trunk depth, sequence heads, pairwise width/heads, dropout and sequence post-normalization |
| `msa_args` | MSA width/depth, paired-feature input width, dropout and pairwise attention dimensions |
| `template_args` with explicit V2 | Template dimensions/depth, bins/distances, dropout and pairwise attention settings |
| `fix_sym_check`, `cyclic_pos_enc` | Relative-position encoder |
| `conditioning_cutoff_min/max` | Contact conditioning |
| Confidence Pairformer settings | Depth/heads, pairwise dimensions, dropout and post-normalization |
| Confidence `boundaries` | Registered non-trainable buffer, loaded from checkpoint instead of discarded |
| Diffusion process settings | Sampling-step count; absent reverse alignment now follows the reference constructor's `false` default |

The checkpoint route also uses the reference's default `use_no_atom_char=false`.
Diagnostic constructors keep their existing smoke-test defaults. These two routes
are intentionally different: production must use `Boltz2Model::from_hparams` or
`from_hparams_json`, not the permissive `with_all_options` diagnostic constructor.

Required constructor dimensions and encoder/MSA settings cannot silently default
from unrelated modules. Explicit atom-feature width must match the feature flags.
Malformed values, conflicting dimensions, invalid head divisibility/window sizes,
and unknown options in active nested architecture dictionaries fail early.

Unsupported branches explicitly rejected include template V1, MSA subsampling,
extra embedder method/modified/cyclic/molecule-type conditioning, score-network
post-normalization, confidence extra input/product branches, and affinity-enabled
checkpoint construction. Non-default top-level distogram bounds/aggregation are
also gated. These are compatibility restrictions, **not new implementations**.
Training activation-checkpointing flags do not enable inference memory savings.
Top-level training/validation metadata remains preserved, not interpreted as
native inference features. This is not a universal certificate for every upstream
checkpoint revision or every feature combination.

## Weight audit and host-memory behavior

`checkpoint::audit_safetensors` reports missing, incompatible and unexpected
tensors, plus verified aliases. It validates tensor shapes, exact dtypes, offset
continuity, byte counts and file length before model loading. Production requires
no unexplained tensors; there is no blanket allowance for presumed training state.

The only extra registrations accepted are the known transformer
`output_projection.0.{weight,bias}` aliases of a used
`output_projection_linear.{weight,bias}` tensor, with matching metadata **and
byte-identical payloads**. Unknown or differing duplicates fail.

Name/shape audits read only the bounded header. Alias comparisons use two 64 KiB
buffers. A sparse 1 GiB test checks the header-only path without creating a 1 GiB
payload buffer. This removes full-file host allocations for metadata inspection;
it is not a measured end-to-end speedup or VRAM reduction. The CPU diagnostic still
allocates a model, and the subsequent tch weight loader still reads weights.

The audit does not scan every numerical weight for finiteness, authenticate a
publisher, or make loading transactional against concurrent file replacement.
Keep checkpoint bundles immutable during a run. The existing production manifest
checks still bind checkpoint and hparams bytes by SHA-256.

Exporter safeguards now reject key collisions after prefix removal, empty tensor
sets/names, nonfinite or lossy hparams, and stringified architecture dictionaries.
OmegaConf nested inside ordinary dictionaries is recursively resolved. Exporting
Lightning files still requires explicitly trusted local pickle inputs; no unknown
checkpoint was deserialized during this milestone.

## Validation

Passed locally: both default-feature and all-feature workspace suites, including
100 native-backend unit tests, five architecture integration tests, and the enabled
MSA/Pairformer Python-reference comparisons; all 15 Python helper tests;
`git diff --check`. Existing compiler warnings remain. No golden tensor or
numerical tolerance was loosened.

Run the same offline gate, with compatible `LIBTORCH` and runtime library paths:

```bash
BOLTR_VALIDATION_PYTHON=.venv-validation/bin/python \
BOLTR_VALIDATE_TCH=1 bash scripts/validate_prediction_foundation.sh
```

Coverage added:

- Non-default graph dimensions, independent embedder/score encoder settings,
  confidence buffer registration, and strict self-export/reload equality.
- Rejection of malformed/unsupported configs before touching an invalid CUDA device.
- Independent shape and dtype failures; missing and unexplained tensor failures;
  alias equality/mismatch; corrupt headers, offsets and truncated/trailing payloads.
- Rejected strict loads leave all existing model weights unchanged at preflight.
- Existing Python-reference MSA and Pairformer fixtures now also run through the
  checkpoint-configured model constructor, with unchanged fixtures/tolerances.
- Four pure-Python exporter tests, including mocked nested OmegaConf conversion;
  these do not replace a real Torch/Lightning export test.

`nondefault_native.json` is synthetic, not a published checkpoint. Full-model,
input-embedder, template and diffusion numerical acceptance remain incomplete.
The live RunPod test remains ignored without an authorized running Pod.

For an explicit CPU diagnostic against available assets:

```bash
cargo run -p boltr-backend-tch --features tch-backend --locked --offline \
  --bin verify_boltz2_safetensors -- \
  --hparams /absolute/path/model.hparams.json --json \
  /absolute/path/model.safetensors
```

`--hparams` enables strict auditing and cannot be combined with manual architecture
overrides. This diagnostic does **not** verify manifest hashes; production
`boltr predict` does. Its JSON report is not a prediction-success receipt.
Production also writes `boltr_architecture.json` for resolved trunk/embedder/template
and conditioning settings; the bound hparams remain the complete configuration
record, including diffusion and confidence settings.

## Next execution units

1. Audit the actual trusted checkpoint and canonical chemistry distribution.
   No full Boltz-2 checkpoint/CCD distribution was found in the inspected local
   locations. Supply paths to existing assets before real-model acceptance runs.
   If the audit rejects a real option/key, implement and test that branch; do not
   remove the key or widen the allowlist simply to make loading succeed.
2. Generate missing upstream intermediate fixtures with fixed chemistry,
   externally shared noise/augmentation, and mixed protein/ligand/template inputs.
   Compare embedder, each recycle, denoising stages and confidence outputs.
3. Remove the upstream preprocessing route's duplicate full prediction, then
   complete atomic per-run results and candidate provenance.
4. Only after correctness gates, benchmark the selected local GPU or authorized
   Pod: stage latency, peak RAM/VRAM, failures and a held-out quality panel. Hardware
   selection and paid-compute authorization remain separate user decisions.

Constructor behavior was traced against the checked-in `boltz-reference` sources
at repository baseline `9a0e336`, not an assumed current upstream release. Existing
Python-reference fixtures were reused unchanged. No structural accuracy, binding
accuracy, or GPU capacity improvement is claimed by this milestone.
