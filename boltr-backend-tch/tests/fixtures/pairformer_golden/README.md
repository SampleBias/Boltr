# Pairformer layer numerical golden

`PairformerLayer` (Boltz2 `AttentionPairBiasV2`, triangle mult/attn fallback, transitions) vs Python with `use_kernels=False` and `chunk_size_tri_attn=None`.

## Regenerate fixture

From repo root (venv with `torch`, `safetensors`, `numpy`, …):

```bash
PYTHONPATH=boltz-reference/src python scripts/export_pairformer_golden.py
```

Writes `pairformer_layer_golden.safetensors` (weights under `layers.0.*` + `golden.*` tensors).

## Run the Rust check

The fixture uses seeded nonzero residual projections and two sequence lengths in a padded batch. The feature-enabled test compares outputs from both the layer and the trunk recycling path.

```bash
scripts/cargo-tch test -p boltr-backend-tch --features tch-backend --test pairformer_golden
```
