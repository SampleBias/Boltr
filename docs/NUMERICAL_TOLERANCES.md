# Numerical tolerances (registry)

Central reference for `rtol` / `atol` used in golden and integration tests. Policy aligns with [TENSOR_CONTRACT.md](TENSOR_CONTRACT.md) §6.5.

## Convention

For float tensors we use the usual bound:

\[
|a - b| \le \mathrm{atol} + \mathrm{rtol} \cdot \max(|a|, |b|, \epsilon)
\]

MSA, Pairformer, template, and denoiser tests use elementwise `Tensor::allclose` with the Python tensor as the reference. The input embedder and trunk initialization tests compare maximum errors. Featurizer tests in `boltr-io` use elementwise `atol + rtol * |b|` unless noted.

## `boltr-io` — featurizer goldens

| Area | rtol | atol | Location |
|------|------|------|----------|
| Token features (`process_token_features`) | `1e-5` | `1e-6` | [`token_features_golden.rs`](../boltr-io/src/featurizer/token_features_golden.rs) |
| MSA features | `1e-5` | `1e-6` | [`msa_features_golden.rs`](../boltr-io/src/featurizer/msa_features_golden.rs) |
| Atom features | `1e-4` | `1e-5` | [`atom_features_golden.rs`](../boltr-io/src/featurizer/atom_features_golden.rs) |

## `boltr-io` — post-collate parity

| Test | atol (f32) | rtol (f32) | Notes |
|------|------------|------------|--------|
| `post_collate_trunk_smoke_matches_golden_allclose` | `1e-6` | `1e-5` | [`post_collate_golden.rs`](../boltr-io/tests/post_collate_golden.rs) vs `trunk_smoke_collate.safetensors` |

Argument order in [`compare_inference_collate_to_safetensors`](../boltr-io/src/inference_collate_serialize.rs): `(coll, golden_bytes, f32_atol, f32_rtol)`.

## `boltr-backend-tch` module goldens (LibTorch)

All use `rtol = 1e-4`, `atol = 1e-5` unless a test file says otherwise:

| Golden | Test file |
|--------|-----------|
| MSAModule | [`msa_module_golden.rs`](../boltr-backend-tch/tests/msa_module_golden.rs) |
| PairformerLayer | [`pairformer_golden.rs`](../boltr-backend-tch/tests/pairformer_golden.rs) |
| Masked template pair bias | [`template_diffusion_goldens.rs`](../boltr-backend-tch/tests/template_diffusion_goldens.rs) |
| Preconditioned denoiser and one reverse-diffusion update | [`diffusion.rs`](../boltr-backend-tch/src/boltz2/diffusion.rs) |
| Trunk init (`rel_pos`, `s_init`) | [`trunk_init_golden.rs`](../boltr-backend-tch/tests/trunk_init_golden.rs) |
| Input embedder | [`input_embedder_golden.rs`](../boltr-backend-tch/tests/input_embedder_golden.rs) |

Run `scripts/cargo-tch test -p boltr-backend-tch --features tch-backend`. For the optional trunk initialization and input embedder comparisons, generate the fixtures and set their respective environment flags. [Fixture guide](../boltr-backend-tch/tests/fixtures/README.md)

The confidence frame fixture runs by default in backend library tests:

| Quantity | rtol | atol | Location |
|----------|------|------|----------|
| Predicted frame indices and validity masks | exact | exact | [`confidence_utils.rs`](../boltr-backend-tch/src/boltz2/confidence_utils.rs) vs [`confidence_frames_golden/`](../boltr-backend-tch/tests/fixtures/confidence_frames_golden/) |
| pTM, ipTM, ligand/protein ipTM and directional chain-pair ipTM | `1e-5` | `1e-7` | Same reference fixture; sampled geometry includes invalid frames and padding |
| Confidence sample chunking | `1e-4` | `1e-5` | [`confidence.rs`](../boltr-backend-tch/src/boltz2/confidence.rs), mixed protein/ligand inputs |

### Released-checkpoint CUDA replay

Run the capture on a Runpod GPU with Boltz 2.2.1 and an untemplated, unconstrained input. The capture uses one sample, one recycle, 12 sampler steps, float32 math and unfused reference kernels. It records each Gaussian draw, rigid transform, conditioning tensor, denoised coordinate set and confidence output during that prediction.

```sh
python scripts/export_structure_replay.py case.yaml "$BOLTZ_CACHE/boltz2_conf.ckpt" "$BOLTZ_CACHE" capture
export BOLTR_REPLAY_FIXTURE="$PWD/capture/structure_replay.safetensors"
export BOLTR_REPLAY_CHECKPOINT="$BOLTZ_CACHE/boltz2_conf.safetensors"
bash scripts/cargo-tch test --locked --release -p boltr-backend-tch --features tch-backend --lib replay_release_diffusion_and_confidence -- --ignored --nocapture
```

The test uses the captured trunk tensors and verifies the release export hashes. It compares conditioning, each individual denoiser and update with its captured upstream inputs, and the final coordinates from the uninterrupted native sampler with identical draws. Confidence uses the upstream coordinates and predicted distogram to isolate its stack and heads. The log reports shape agreement, maximum and mean absolute error, and the fraction of elements outside tolerance for each comparison. Window indexing and coordinate handoff must match exactly. Confidence TM scores use `rtol=1e-5, atol=1e-7`. Other float activations use `rtol=1e-4, atol=1e-5`.

## End-to-end regression (`boltr` vs `boltz`)

Default env-based tolerances in [`scripts/regression_compare_predict.sh`](../scripts/regression_compare_predict.sh) and [`scripts/regression_tol.env.example`](../scripts/regression_tol.env.example). These are **looser** than layer goldens: full-pipeline outputs vary with dtype, ordering, and writer details.

| Quantity | Default rtol | Default atol |
|----------|--------------|--------------|
| Coordinates / generic float NPZ keys | `1e-3` | `1e-4` |
| Keys whose name contains `plddt` | `1e-3` | `1e-2` |
| PAE / PDE NPZ (in-script) | `1e-3` | `1e-2` |

Override via env or optional tol-file (see script header).

## Changing tolerances

1. Prefer tightening goldens after fixing a real bug, not loosening without cause.
2. Update this file and the matching `#[test]` / const when changing a checked-in policy.
3. For new tests, add a row here in the appropriate section.
