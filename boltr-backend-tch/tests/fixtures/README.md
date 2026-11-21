# Backend test fixtures (`boltr-backend-tch`)

**Status:** See **[`TODO.md`](../../../TODO.md) §5** for backend graph completion; this folder holds **pinned weights** and **Python numerical references**.

Safetensors / JSON used by **LibTorch** (`tch`) tests. Run tests via [`scripts/cargo-tch`](../../../scripts/cargo-tch) so `torch-sys` resolves Python’s LibTorch.

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| [`boltz2_smoke/`](boltz2_smoke/) | Minimal pinned weights for strict load / smoke. |
| [`hparams/`](hparams/) | Hyperparameter JSON samples for [`Boltz2Hparams`](../../src/boltz_hparams.rs). |
| [`msa_module_golden/`](msa_module_golden/) | MSAModule I/O and weights with nonzero residual updates. |
| [`pairformer_golden/`](pairformer_golden/) | Padded Pairformer layer and trunk recycling regression. |
| [`template_golden/`](template_golden/) | Partially masked and absent templates with nonzero residual weights. |
| [`diffusion_golden/`](diffusion_golden/) | Preconditioned denoiser output and the updated coordinates from one interior sampler step with a padded atom window. |
| [`confidence_frames_golden/`](confidence_frames_golden/) | Predicted frames, validity masks and pTM/ipTM scores from the bundled Python reference; default library test. |
| [`trunk_init_golden/`](trunk_init_golden/) | `rel_pos` / `s_init` init golden — opt-in test. |
| [`input_embedder_golden/`](input_embedder_golden/) | Full input embedder forward golden — opt-in test. |

Regenerate the template and diffusion references together with `PYTHONPATH=boltz-reference/src python scripts/export_template_diffusion_goldens.py`.

## Default vs opt-in tests

- `cargo test -p boltr-backend-tch --features tch-backend --lib` — library tests (CI smoke).
- Integration-style tests under `tests/*.rs` (e.g. [`collate_predict_trunk.rs`](../collate_predict_trunk.rs)) run with the same feature flag when LibTorch is available.
- MSA, Pairformer, template, and denoiser comparisons run with `tch-backend`. The input embedder and trunk initialization fixtures have separate opt-in checks.

## See also

- [NUMERICAL_TOLERANCES.md](../../../docs/NUMERICAL_TOLERANCES.md) — rtol/atol for goldens.
- [TENSOR_CONTRACT.md](../../../docs/TENSOR_CONTRACT.md) — tensor naming and checkpoint export.
