# Helper scripts

Python utilities for checkpoint export, golden tensors, and layout checks. **Rust** is the shipped inference path; these scripts support parity work and fixture regeneration.

**Project checklist:** implementation status and parity gates are tracked in **[`TODO.md`](../TODO.md)** (master) and summarized in the **[root `README.md`](../README.md#project-status-high-level-checklist)**.

## Requirements

| Script group | Typical `pip install` |
|--------------|----------------------|
| Checkpoint / safetensors | `torch`, `safetensors`, `numpy` |
| Golden exports from `boltz.model` | `torch`, `safetensors`, full **`boltz`** with `boltz.data` on `PYTHONPATH` (or `BOLTZ_SRC` where documented) — model-only [`boltz-reference/`](../boltz-reference/) is **not** enough for data/featurizer imports |
| NumPy-only / layout | `numpy` (+ `safetensors` where noted) |

LibTorch tests: use [`cargo-tch`](cargo-tch) so `torch-sys` finds Python’s torch.

## Runpod worker cache

Run the worker setup in the checkout on the pod with Python 3.11–3.13 and Rust 1.89 or newer. By default it installs the released structure checkpoint, the Boltz2 molecule archive, verified Safetensors and sibling hyperparameters, and reference chemistry for 20 canonical amino acids. It publishes the CUDA worker under `bin/boltr`. Set `BOLTZ_CACHE` to a persistent volume to retain the cache across worker replacements. [Worker bootstrap](bootstrap_worker.sh)

```sh
bash scripts/bootstrap_worker.sh
```

The bootstrap calls `boltr download --profile structure --require-export` once. Subsequent runs verify the publisher SHA-256 checksums before reusing downloads. The exporter verifies the source checkpoint, output weights, hyperparameters and key-prefix setting before reusing its manifest. A failed transfer leaves the previous file in place. Re-running setup repairs an interrupted or stale export. The native worker uses PyTorch 2.15.0+cu132, and a separate environment runs Boltz 2.2.1 with PyTorch 2.4.1. [Boltz2 asset revision](https://huggingface.co/boltz-community/boltz-2/tree/6fdef46d763fee7fbb83ca5501ccceff43b85607)

`BOLTR_ASSET_PROFILE=full bash scripts/bootstrap_worker.sh` additionally prepares the affinity checkpoint and legacy CCD file. The existing `boltr download --version boltz2` command keeps its full asset selection and best-effort export. `--require-export` makes export failure a command failure. The canonical JSON uses conformer 0 from the released archive. The worker reads per-input chemistry when supplied, then falls back to its canonical cache. [Canonical chemistry export](prepare_worker_chemistry.py)

## Index

| Script | Purpose |
|--------|---------|
| [`export_checkpoint_to_safetensors.py`](export_checkpoint_to_safetensors.py) | Trusted Lightning `.ckpt` → `.safetensors` plus hash-bound hparams/manifest; recursive config validation and prefix-collision rejection |
| [`export_reference_chemistry.py`](export_reference_chemistry.py) | Explicitly trusted local RDKit molecule pickles → fixed-conformer CCD JSON; not a full conformer-parity implementation |
| [`validate_prediction_foundation.sh`](validate_prediction_foundation.sh) | Offline regression checks; optional CPU LibTorch/layer-golden checks, no full model or paid compute |
| [`export_hparams_from_ckpt.py`](export_hparams_from_ckpt.py) | Hyperparameters JSON from checkpoint |
| [`compare_ckpt_safetensors_counts.py`](compare_ckpt_safetensors_counts.py) | Diff key counts ckpt vs safetensors (Makefile helper) |
| [`export_pairformer_golden.py`](export_pairformer_golden.py) | PairformerLayer weights + I/O golden |
| [`export_template_diffusion_goldens.py`](export_template_diffusion_goldens.py) | Masked template and fixed-noise denoiser reference fixtures |
| [`export_confidence_frames_golden.py`](export_confidence_frames_golden.py) | Predicted frame validity and pTM/ipTM scores from the bundled Boltz reference |
| [`export_msa_module_golden.py`](export_msa_module_golden.py) | MSAModule golden |
| [`export_trunk_init_golden.py`](export_trunk_init_golden.py) | Trunk init (`rel_pos`, `s_init`) golden |
| [`export_input_embedder_golden.py`](export_input_embedder_golden.py) | Input embedder forward golden |
| [`dump_collate_golden.py`](dump_collate_golden.py) | Synthetic trunk smoke collate (torch + safetensors) |
| [`dump_full_collate_golden.py`](dump_full_collate_golden.py) | Full **`Boltz2InferenceDataModule.collate()`** → safetensors (requires full Boltz). Optional manual CI reminder: [`dump-full-collate-golden.yml`](../.github/workflows/dump-full-collate-golden.yml) |
| [`dump_collate_two_example_golden.py`](dump_collate_two_example_golden.py) | Two-example MSA collate parity |
| [`dump_atom_features_golden.py`](dump_atom_features_golden.py) | `process_atom_features` golden |
| [`dump_msa_features_golden.py`](dump_msa_features_golden.py) | `process_msa_features` golden |
| [`dump_token_features_ala_golden.py`](dump_token_features_ala_golden.py) | ALA token features (often `BOLTZ_SRC`) |
| [`gen_structure_v2_numpy_golden.py`](gen_structure_v2_numpy_golden.py) | StructureV2-style npz for tests |
| [`gen_ambiguous_atoms_json.py`](gen_ambiguous_atoms_json.py) | Extract `ambiguous_atoms` from upstream `const.py` → JSON |
| [`verify_constraints_npz_layout.py`](verify_constraints_npz_layout.py) | Validate residue-constraints npz layout |
| [`verify_msa_npz_golden.py`](verify_msa_npz_golden.py) | MSA npz golden check (CI: [`msa-npz-golden.yml`](../.github/workflows/msa-npz-golden.yml)) |
| [`regression_compare_predict.sh`](regression_compare_predict.sh) | Optional `boltz` vs `boltr` predict regression (`BOLTR_REGRESSION=1`) |
| [`run_predict_parity.sh`](run_predict_parity.sh) | Full GPU/Boltz runs of the four parity fixtures ([`docs/PREDICTION_PARITY_BASELINE.md`](../docs/PREDICTION_PARITY_BASELINE.md)) |
| [`regression_compare_outputs.py`](regression_compare_outputs.py) | Comparator used by the shell script above |
| [`regression_tol.env.example`](regression_tol.env.example) | Example tolerance env vars |
| [`cargo-tch`](cargo-tch) | Run `cargo` with dev venv (LibTorch / torch-sys) |
| [`with_dev_venv.sh`](with_dev_venv.sh) | Low-level venv wrapper |
| [`bootstrap_dev_venv.sh`](bootstrap_dev_venv.sh) | Create `.venv` for tch work; **`pip install boltz`** by default (`BOLTR_INSTALL_BOLTZ=0` to skip) |

## See also

- [Milestone 2: strict architecture resolution and CPU checkpoint auditing](../docs/MILESTONE_2_ARCHITECTURE.md)
- [docs/TENSOR_CONTRACT.md](../docs/TENSOR_CONTRACT.md)
- [docs/NUMERICAL_TOLERANCES.md](../docs/NUMERICAL_TOLERANCES.md)
- [boltr-io/tests/fixtures/README.md](../boltr-io/tests/fixtures/README.md)
