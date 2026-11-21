# MSAModule golden (`§5.4`)

The fixture uses seeded nonzero output projections, varied MSA inputs and padding. Both Rust construction paths must match the Python output element by element. Regenerate it when the Python reference or the fixture inputs change.

```bash
# From repo root; needs a Python with torch + safetensors (see DEVELOPMENT.md if pip/torch missing).
PYTHONPATH=boltz-reference/src python3 scripts/export_msa_module_golden.py
```

Rust tests only need LibTorch (CPU zip + `LIBTORCH` is enough — PyTorch in Python is **not** required unless you use `LIBTORCH_USE_PYTORCH=1`). See [DEVELOPMENT.md](../../../../DEVELOPMENT.md) Path A vs B.

```bash
scripts/cargo-tch test -p boltr-backend-tch --features tch-backend msa_module_allclose_python_golden
```

**Python export deps:** Boltz pulls `numpy`, `scipy`, `einops`, etc. A minimal venv can use:

```bash
.venv/bin/pip install numpy scipy einops
```
