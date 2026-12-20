# Phase 2+3 A100 80 GB Verification & Head-to-Head Benchmark Evidence

This directory stores the reproducible verification logs, 183-run scored JSON artifacts, summary CSV, and comparison figures from benchmarking **Boltr Phase 2+3** (`feat/phase2-efficiency-accuracy-gpu-bench`, HEAD `b98fe31`) against **Boltr Phase 1** (`e3c7d55`) and **upstream Boltz 2.2.1** (both default `cuequivariance` CUDA kernels ON and `--no_kernels`) on an **NVIDIA A100-SXM4-80GB** GPU.

## Contents

- [`benchmark_table_snapshot.csv`](benchmark_table_snapshot.csv) — All 183 scored A100 benchmark runs (`seed=42, n=1` cold & warm across 10 post-cutoff targets, physical potentials across 4 ligand/heterodimer targets, and 3-seed × 5-sample warm runs).
- [`replay/`](replay/) — Gate 1 released-checkpoint FP32 CUDA replay logs (`replay_9smt.txt`, `replay_9wgh.txt`, 100/100 checks passing on each) and `phase2_phase3_tests.txt` (`phase2_perf_parity` 6/6 and `phase3_potentials_parity` 2/2).
- [`figures/`](figures/) — High-resolution PNG and vector SVG comparison charts generated from the 183-row table via [`benchmarks/phase2_panel/analyze_benchmarks.py`](../../../benchmarks/phase2_panel/analyze_benchmarks.py).
- [`runs/`](runs/) — All 183 per-run scored JSON records (wall times, internal Rust stage timings, peak VRAM, Cα-lDDT, TM-score, DockQ, symmetry-aware ligand RMSD, confidence scores, and QC outcomes).

## Environment & Provenance

| Component | Version / Identity |
| --- | --- |
| GPU | NVIDIA A100-SXM4-80GB (12 vCPUs, 170 GB RAM, CUDA Driver 580.178.04) |
| Branch | `feat/phase2-efficiency-accuracy-gpu-bench` (leaving `main` and Phase 1 PR #2 untouched) |
| Boltr Phase 1 baseline | `e3c7d55` (release binary, `--features tch`, PyTorch `2.3.0+cu121`) |
| Boltr Phase 2+3 head | `f91ed50` / `b98fe31` (release binary, `--features tch`, PyTorch `2.3.0+cu121`) |
| Upstream Boltz | `boltz==2.2.1` on PyTorch `2.7.1+cu126`, `cuequivariance==0.6.1` (verified active on A100 BF16 with 0 fallback warnings) |
| Checkpoint | `boltz2_conf.ckpt` (`090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`) exported strictly to 5,102 safetensors (`c31b7f2ccb6e3cb4311d276778515aeadd40ea19d1f7527eee4333f416f251a9`) |
| Protocol | `recycling_steps=3`, `sampling_steps=200`, `step_scale=1.5`, `max_msa_seqs=8192`, identical YAMLs/MSAs/templates from `benchmarks/phase2_panel/panel.json` |

## Gate 1: Exact FP32 Replay Parity

Under default `--precision fp32` (fast kernels OFF), Boltr Phase 2+3 reproduces upstream Boltz 2.2.1 on the released structure checkpoint with zero regression:

- **9SMT**: **100 / 100** checks passed, 12-step propagated coordinate `max_abs = 0.000000000 Å` ([`replay/replay_9smt.txt`](replay/replay_9smt.txt)).
- **9WGH**: **100 / 100** checks passed, 12-step propagated coordinate `max_abs = 0.000000000 Å` ([`replay/replay_9wgh.txt`](replay/replay_9wgh.txt)).

## Summary Results

### 10-Case Post-Cutoff Panel (`seed=42, diffusion_samples=1`) & 3-Seed Multi-Sample (`n=5`, warm)

| Configuration | Completion (`n=1`) | Cold median (s) | Cold 10-case total (s) | Warm `n=1` (s/target) | Warm `n=5`, 3 seeds (s/target) | Peak cold VRAM (GiB) | Peak warm VRAM (GiB) | Mean 10-case Cα-lDDT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Boltz-2.2.1 (cuEquiv kernels ON) | 10/10 | 79.03 | 802.28 | 24.03 | 37.40 ± 0.04 | 14.49 | 22.65 | 0.871 |
| Boltz-2.2.1 (`--no_kernels`) | 10/10 | 73.19 | 811.23 | 30.40 | — | 14.68 | 22.56 | 0.871 |
| Boltr Phase 1 (FP32, `e3c7d55`) | 7/10 | 31.18* | 346.06* | 24.40* | — | 16.41* | 28.58* | 0.829* |
| Boltr Phase 2+3 (FP32 + cache) | 10/10 | 34.98 | 386.59 | 30.42 | 27.97 ± 0.04 | 15.62 | 14.62 | 0.875 |
| Boltr Phase 2+3 (`bf16-trunk` + SDPA) | 10/10 | 29.56 | 347.05 | 26.35 | 24.48 ± 0.01 | 15.38 | 18.01 | 0.874 |
| Boltr Phase 2+3 (`bf16` + SDPA) | 10/10 | 28.06 | 325.00 | 24.47 | 14.90 ± 0.01 | 11.17 | 13.41 | 0.875 |

*Phase 1 (`e3c7d55`) failed on the 3 ligand/template targets (`9xrk`, `9xjq`, `9lvn_tmpl`); values marked `*` cover its 7 completed protein-only targets. On `9smt` cold start, the file-identity checkpoint receipt eliminated `12.12 s` of SHA-256 hashing (`27.39 s` with `--verify-checkpoint` vs `15.25 s` cached FP32 and `14.12 s` cached `bf16` + SDPA).*

### Multi-Seed `n=5` Accuracy (Seeds 42, 43, 44; Warm)

| Target & Metric | Boltz-2.2.1 (cuEquiv) | Boltr P2+3 (FP32) | Boltr P2+3 (`bf16-trunk` + SDPA) | Boltr P2+3 (`bf16` + SDPA) |
| --- | --- | --- | --- | --- |
| `9smt` Cα-lDDT | 0.811 ± 0.002 | 0.808 ± 0.005 | 0.808 ± 0.004 | 0.808 ± 0.004 |
| `9wgh` Cα-lDDT | 0.470 ± 0.021 | 0.472 ± 0.023 | 0.472 ± 0.006 | 0.456 ± 0.033 |
| `9scd` Cα-lDDT | 0.875 ± 0.008 | 0.874 ± 0.003 | 0.873 ± 0.007 | 0.866 ± 0.003 |
| `9scd` DockQ | 0.621 ± 0.050 | 0.616 ± 0.031 | 0.596 ± 0.047 | 0.575 ± 0.024 |
| `9xrk` Ligand RMSD (Å) | 0.510 ± 0.018 | 0.506 ± 0.027 | 0.491 ± 0.013 | 0.522 ± 0.015 |
| Throughput (s / target) | 37.40 ± 0.04 | 27.97 ± 0.04 | 24.48 ± 0.01 | 14.90 ± 0.01 |

### Physical Potentials (`--use-potentials` vs `--use_potentials`)

| Target | Metric | Boltr P2+3 (`bf16-trunk` + SDPA + pot) | Boltz-2.2.1 (cuEquiv + pot) | Speedup |
| --- | --- | --- | --- | --- |
| `33zj` (`n=1`, cold) | Wall / DockQ | `25.88 s` / `0.744` | `83.99 s` / `0.737` | 3.25× |
| `9scd` (`n=1`, cold) | Wall / DockQ | `41.91 s` / `0.651` | `94.22 s` / `0.675` | 2.25× |
| `9xjq` (`n=1`, cold) | Wall / Ligand RMSD | `49.85 s` / `1.91 Å` | `88.76 s` / `7.04 Å` | 1.78× |
| `9xrk` (`n=1`, cold) | Wall / Ligand RMSD | `50.42 s` / `0.53 Å` | `99.45 s` / `0.47 Å` | 1.97× |
| `9xrk` (`n=5`, 3 seeds, warm) | Wall / Ligand RMSD | `86.55 ± 0.12 s` / `0.509 ± 0.036 Å` | `140.81 ± 0.24 s` / `0.512 ± 0.011 Å` | 1.63× |

### Figures

![A100 latency scaling and warm batch throughput](figures/a100_latency_scaling.png)

![Boltr cold-start stage breakdown on A100](figures/a100_stage_breakdown.png)

![Multi-modality and multi-seed structure accuracy on A100](figures/a100_accuracy_comparison.png)

![Peak GPU VRAM and ligand pose accuracy on A100](figures/a100_vram_and_ligand.png)

## A100 GPU Defects Found & Repaired Before Benchmarking

Real multi-modality A100 runs exposed six defects not caught by CPU monomer tests, repaired in commits `f91ed50` and `b98fe31`:

1. **BF16 `TriangleAttention` mask cancellation** (`boltr-backend-tch/src/layers/triangular_attention.rs`): `mask_expanded * 1e9 - 1e9` rounded `1.0 * 1e9` to `998,244,352` in BF16, producing `-1,753,088` at unmasked positions and wiping out pair biases inside BF16 SDPA (`9smt` Cα-lDDT collapsed `0.809 -> 0.165`). Replaced with `(&mask_expanded - 1.0) * self.inf` + CUDA BF16 regression test.
2. **Ligand CCD JSON `leaving_atom` type** (`boltr-cli/src/upstream_features.py`): RDKit's `atom.HasProp("leaving_atom")` returned integer `0` instead of boolean `false`, breaking serde parsing on ligand inputs. Wrapped with `bool(...)`.
3. **Template manifest `Infinity` JSON** (`boltr-cli/src/upstream_features.py`): Python's `json.dump()` wrote bare `Infinity` for unforced template thresholds; sanitized non-finite floats to RFC-8259 `null`.
4. **Packed `rdkit_bounds_constraints` byte offsets** (`boltr-io/src/residue_constraints.rs`): Fixed 18-byte record offsets (`base + 10` / `base + 14` instead of `base + 12` / `base + 16`).
5. **Stale residue-constraint bail guard & QC export policy** (`boltr-cli/src/predict_tch.rs`): Removed the pre-Stage-3 bail guard blocking ligand constraints, threaded `--qc-policy` into `write_structure_file_with_policy`, and guarded auto-discovered sibling `constraints/` directories per record in mixed directory batches.
6. **Template `1v0r.cif` non-CCD `WO5` ion** (`benchmarks/phase2_panel/panel.json`): Stripped non-polymer crystallization ligands/waters from `1v0r.cif` while retaining all 493 polymer chain-A residues so both upstream Boltz 2.2.1 and Boltr parse `9lvn_tmpl` identically.
