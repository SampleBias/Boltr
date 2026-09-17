# Prediction improvement implementation — milestone 1

Current continuation: [milestone 2 — checkpoint architecture and pre-load
validation](MILESTONE_2_ARCHITECTURE.md). This document preserves the milestone-1
snapshot; the continuation records the newer implementation and remaining gates.

Date: 2026-09-16. Repository: `SampleBias/boltr`, based on `9a0e336`.
Scope: local implementation following approval of [the review and plan](PREDICTION_REVIEW_AND_PLAN.md).

## Outcome and boundary

This milestone implements correctness guards and algebraic/microbatch memory
improvements. It is **not** a completed seven-phase programme or a validated
production model. No speedup, lower measured VRAM, improved structural accuracy,
or binding-affinity accuracy is claimed. No Pod was provisioned, no deployment
performed, no GPU/system configuration changed, and no changes pushed.

Several formerly accepted requests now fail explicitly because the previous path
could silently omit requested work or report diagnostic/fallback output as a
native prediction. This is an intentional compatibility change.

## Phase ledger

| Phase | Implemented in this milestone | Still required to close the phase |
| --- | --- | --- |
| 0 — baseline | Cargo lockfile; checkpoint/hparams hash binding; fail-closed output comparator; native completion provenance | Pin actual model/reference/chemistry distributions; shared external noise/augmentation fixtures; atomic complete run manifest and stage timing; full checkpoint baseline |
| 1 — correctness | NUL-delimited server A3M parsing preserving homologues; name-based chemistry and production validation; input/artifact cache receipts; runtime MSA cap; template loading/validation; original-input MSA conditioning and additive trunk update; reject incomplete weights | Paired server MSA; complete architecture option mapping and unused-weight audit; validated full canonical/ligand assets; conformer sampling/augmentation parity; remaining feature/model goldens; input-isolated atomic caches |
| 2 — results | Reference confidence ranking; always-on production confidence; selected-sample IDs; pLDDT propagation into PDB/mmCIF; explicit failures instead of native/upstream/reference substitution; reject unsupported affinity/constraints/PDE | Correct ligand frames; separate affinity graph/ensemble/state; correct potential gradients; full PDE and requested candidate export; coordinate-hashed score provenance after QC |
| 3 — memory/work | Actual triangle attention outer-axis chunks; MSA normalization matmul; bounded denoiser and confidence calls; avoid duplicate Rust MSA fetch on upstream route; remove ineffective Python allocator-clear subprocess | Preprocessing-only adapter or explicit upstream engine; OPM outer-product/transition chunks; persistent caches; peak-VRAM benchmarks; robust worker-level OOM recovery |
| 4 — execution | No precision or GPU runtime policy changed | Hardware-specific runtime upgrade where needed; selective precision/fused kernels with parity; sampler/alignment/QC profiling |
| 5 — quality/cost | No tuning claims or reduced-quality defaults introduced | Held-out monomer/complex/ligand panels; confidence calibration; matched-budget sample/recycle/step/MSA experiments |
| 6 — local/RunPod | `doctor --require-device cpu/cuda/cuda:N` runs a tensor operation and fails when required hardware is unavailable; RunPod launch preflight requires CUDA | Pinned GPU image; persistent verified assets; selective transfer; acknowledged cancellation; recovery and failure-log retrieval; live cross-host tests |

## Changed execution path

```text
Validate CLI counts/device
  -> retire old completion markers (preserve timestamped copies)
  -> reject currently unsupported requested native capabilities
  -> verify input-bound preprocess receipt, or regenerate preprocessing
  -> verify checkpoint and matching hparams hashes
  -> construct graph and require every enabled model parameter
  -> validate chemistry/templates and construct capped MSA features
  -> trunk recycling using original s_inputs for MSA conditioning
  -> diffusion: global noise/resampling, bounded denoiser evaluations
  -> bounded confidence -> confidence ranking -> geometry QC
  -> selected structure/confidence/optional PAE -> native completion marker
```

The upstream preprocessing route still runs a complete upstream prediction before
the native stage. The duplicate engine cost is **not yet fixed**. Upstream files
are no longer promoted to native success when native prediction fails.

### Input and cache behavior

- Server A3M query blocks are delimited by NUL, not every FASTA header. Real
  homologues, insertion annotations, numeric homologue IDs and CRLF are retained.
- `.boltr_bundle_identity.json` binds the canonical YAML path/content, record ID,
  referenced MSA/template files, and materialized artifacts. Wrong-input, edited,
  corrupt and unreceipted bundles cannot be reused. A native bundle truncated to
  a smaller MSA cap cannot satisfy a larger later request.
- This remains a **flat, single-writer cache beside the input**. Use separate
  input directories and output directories for concurrent jobs. Receipts do not
  yet bind every external asset or upstream version and are not signatures.
- Upstream staging must be empty; symlinked bundles require keeping their backing
  staging directory. Missing requested structure/MSA/template artifacts are errors.
- Only the built-in ALA reference has an exact chemistry fixture. Production now
  requires explicit CCD JSON for other residues/molecules instead of placeholders.
  Supplied CCD overrides the built-in provider and is checked for atom identity,
  lengths, valid elements, finite coordinates/charges, and collapsed conformers.
  These checks establish data integrity, **not** scientific correctness of arbitrary
  supplied chemistry. Model-specific asset validation remains necessary.

### Outputs and unsupported features

- Ranking is `(4 * complex_pLDDT + ipTM) / 5`; pTM replaces ipTM when the ipTM vector
  is effectively zero. Ties are stable. Production needs finite usable confidence.
- Native failure and all-sample QC failure return errors. Missing native backend
  returns an error even if diagnostic summaries were written.
- Native affinity, requested constraint/potential steering, and full PDE export
  are explicitly unsupported at this milestone. Normal template pair-bias inputs
  require loaded usable features and a template-enabled model.
- `model_0` remains the **selected** sample; its original sample ID is recorded in
  confidence/completion metadata. Saving all requested samples remains unfinished.
- PDB and mmCIF confidence values are populated from the selected confidence head;
  zero confidence is preserved as zero, not rewritten as 100.
- Confidence describes the raw diffusion coordinates before optional QC relaxation.
  It has not been recomputed on the relaxed coordinates.
- Previous completion markers are archived before new preprocessing/model work.
  Old structures may remain as diagnostics on failure, but without a current
  native-success marker. This is not a replacement for atomic per-job publication.

### Memory guarantees and limits

- Triangle attention chunks the outer token axis while retaining all keys and
  correctly broadcast pair biases. It does not sparsify attention.
- MSA normalization uses `mask.transpose(1,2) @ mask` instead of the
  `[batch, msa_depth, tokens, tokens, 1]` mask-product allocation. The separate
  `[batch, tokens, tokens, hidden, hidden]` outer product still needs chunking.
- Denoiser microbatching caps model-call batch size without splitting the global
  particle population or moving random draws inside chunks. Model routing must
  forward the cap for both fast and extended samplers; this is tested directly.
- Confidence chunks before repeating pair features. Its bounded path currently
  supports one input per invocation, as used by the CLI. Output matrices for all
  samples still accumulate, so the cap is **not** a universal VRAM limit.
- Tests use FP32 CPU execution. Small floating-point differences between batch
  shapes can be amplified by sampler alignment; bitwise equivalence is not promised.
  Real-checkpoint and CUDA checks remain mandatory.

## Validation record

Local validation uses Rust plus CPU LibTorch 2.3 (`tch` 0.16) and an isolated
`.venv-validation` with NumPy 2.5.3. No full model weights, Python Boltz/RDKit runtime,
or working CUDA runtime were available for production validation.

Checks exercised:

Final result: `validate_prediction_foundation.sh` completed with exit 0 for both
feature configurations. The native run included 95 backend, 148 I/O, 29 CLI and
21 web unit tests, plus integration suites and the two explicitly enabled
backend reference goldens. All 11 Python tests passed. The live RunPod test was
ignored; disabled/missing full-model goldens are not counted as scientific validation.
Existing unused-code compiler warnings remain.

On this CPU-LibTorch build, `doctor --json --require-device cpu` returned 0 and
`--require-device cuda:0` returned 1 with CUDA unavailable, as required. This is
not a test of a CUDA-enabled RunPod image.

Coverage:

- Workspace unit/integration tests, including CLI and web/RunPod command construction.
- Explicitly enabled **MSA and Pairformer Python-reference layer goldens**.
- Name/order chemistry checks, rejection of placeholders/malformed assets,
  missing constraints, real runtime MSA caps, and stale/wrong-input bundle receipts.
- Chunked versus full triangle attention, zero/soft-mask OPM normalization,
  multi-input denoiser evaluations with nonzero learned updates, five samples with
  uneven caps, fast/extended sampler paths, and confidence heads.
- Checkpoint sidecar tampering, nonzero exit for unsupported prediction modes,
  required-device failure and selected-sample confidence writing.
- Eight comparator tests and three mocked chemistry-export contract tests.
  The latter do not validate a real RDKit asset distribution.

The legacy Rust-native `trunk_smoke_collate.safetensors` was regenerated because
its source NPZ has blank atom names. Exactly `ref_pos`, `ref_element` and
`ref_chirality` changed to unresolved diagnostic values. A new production-rejection
test covers that input. **No Python-reference golden or tolerance was loosened.**

Full-model parity tests are still opt-in/incomplete; a passing default suite does
not establish structural accuracy. Input-embedder/trunk-init tensor fixture files
are absent here, and template/diffusion opt-ins are not complete numerical tests.
The live RunPod integration test remains ignored without an authorized Pod.

Reproduce offline checks after configuring the matching LibTorch runtime:

```bash
BOLTR_VALIDATION_PYTHON=.venv-validation/bin/python \
BOLTR_VALIDATE_TCH=1 bash scripts/validate_prediction_foundation.sh
```

Set `LIBTORCH` to the compatible LibTorch root and `LD_LIBRARY_PATH` to its `lib`
directory if your installation requires it. Native and non-native feature builds
are tested sequentially because they share the CLI executable output path.

On the intended inference host, separately run:

```bash
boltr doctor --json --require-device cuda:0
```

This must fail on a CPU-only build/host; plain `doctor --json` remains inspection-only.

## Migration and next execution units

1. **Prepare verified assets.** Re-export the trusted Lightning checkpoint with
   `scripts/export_checkpoint_to_safetensors.py`. Keep `.safetensors`, sibling
   `.hparams.json` and `.manifest.json` together. Old loose cache-wide hparams are
   diagnostic-only. SHA-256 binds files but does not authenticate their publisher.
2. **Prepare actual chemistry.** `scripts/export_reference_chemistry.py` converts
   explicitly trusted local Boltz/RDKit molecule pickles to CCD JSON. It requires
   `--trust-local-pickles`, explicit molecule codes, and an explicit conformer ID
   for multi-conformer assets. Never load untrusted pickles. Pass the resulting
   directory with `--extra-mols-dir`. Fixed-conformer export is a deterministic
   baseline policy, not upstream per-residue conformer-sampling parity.
3. **Regenerate old preprocess bundles.** Use one input per directory while the
   flat-cache design remains. Old unreceipted bundles are intentionally rejected.
4. **Finish architecture/feature parity before GPU tuning.** Audit every constructor
   option against the real checkpoint; account for unused inference tensors and
   weight aliases; add mixed-residue, charged/chiral ligand and real template fixtures;
   complete paired MSA and externally supplied noise/augmentation paths.
5. **Remove duplicate prediction and complete result contracts.** Implement a pinned
   preprocessing-only adapter or explicit upstream engine; publish per-job manifests
   atomically; finish candidate exports, ligand frames, affinity and guidance parity.
6. **Measure on selected hardware.** Once assets and a local GPU or authorized Pod
   are available, run the panel/matrix in the approved review: record stage time,
   peak VRAM/RAM, quality and failures before BF16/fused-kernel or sampling changes.
   GPU choice and spending limit remain user decisions, not implicit approval to rent.

Native predictions should remain experimental until these scientific acceptance
gates pass. Unsupported cases should use a separately verified upstream workflow;
this milestone does not add an `--engine upstream` switch.
