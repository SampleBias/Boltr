# Fused CUDA Pairformer Triangle Kernels — A100 80 GB Verification & Benchmark Evidence

This directory records the A100-SXM4-80GB microbenchmarks, 64-run end-to-end panel benchmarks, Gate 1 FP32 replay log, and independent `compute-sanitizer` / VERS / QC verification summary for Boltr's opt-in fused CUDA Pairformer kernels (`--features tch,cuda-kernels`, branch `feat/phase2-fused-cuda-triangle-kernels`, commits `e9e655e`..`fc5486f`).

## Contents

- [`figures/a100_cuda_tri_speedup.png`](figures/a100_cuda_tri_speedup.png) & [`.svg`](figures/a100_cuda_tri_speedup.svg) — Latency, throughput, and peak VRAM comparison against Boltz-2.2.1 (with active `cuequivariance 0.6.1` kernels) and prior Boltr BF16+SDPA.
- [`microbench/microbench_n857.txt`](microbench/microbench_n857.txt) — Isolated `N = 857, C = 128, H = 4, D = 32` A100 kernel timings (`TriangleAttention` 34.65 ms → 8.88 ms, **3.90×**; `TriangleMultiplication` core 17.61 ms → 4.38 ms, **4.02×**).
- [`replay/replay_9smt_cuda_tri.txt`](replay/replay_9smt_cuda_tri.txt) — Gate 1 released-checkpoint FP32 replay on `9SMT` (`--features tch-backend,cuda-kernels`, `--fast-kernels` off): **100 / 100** checks pass with `0.000000000 Å` propagated 12-step coordinate error.
- [`runs/`](runs/) — All 64 per-run scored JSON records (`boltr_p2_bf16_cuda_tri` and `boltr_p2_bf16_trunk_cuda_tri` across 10-case cold `n=1`, 10-case warm `n=1`, and 4-target × 3-seed warm `n=5`) plus [`runs/summary.json`](runs/summary.json).

## Build & Provenance

| Component | Details |
| --- | --- |
| GPU | NVIDIA A100-SXM4-80GB (12 vCPUs, 170 GB RAM) |
| Build command | `BOLTR_CUDA_ARCHS=80,86,89,90 cargo build --release --locked -p boltr-cli --features tch,cuda-kernels` |
| CUDA toolchain | `nvcc 12.9.86`, fatbin verified with `cuobjdump` (`sm_80/86/89/90` cubins + `sm_90` PTX), single `libcudart.so.12` |
| LibTorch / Rust | `rustc 1.100.1`, `tch 0.16.1` linked against PyTorch `2.3.0+cu121`; `Cargo.lock` unchanged |
| Verified commits | `922acfc` (64-run benchmark), `fc5486f` (VERS/QC F1–F7 hardening + independent GPU `compute-sanitizer` & `9sin` spot-check) |
| Protocol | Identical to [`../a100-phase2/README.md`](../a100-phase2/README.md): `recycling_steps=3`, `sampling_steps=200`, `step_scale=1.5`, `max_msa_seqs=8192`, 10 post-cutoff 2025–2026 RCSB targets |

## Headline A100 Performance Results

| Configuration (`seed=42, n=1` & 3-seed `n=5`) | 857-tok `9sin` trunk (s) | 857-tok `9sin` cold wall (s) | 10-case cold median (s) | 10-case cold total (s) | Warm `n=1` (s/target) | Warm `n=5`, 3 seeds (s/target) | Peak warm VRAM (GiB) | Mean 10-case Cα-lDDT | QC Pass (`n=1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boltz-2.2.1 (cuEquiv 0.6.1 ON) | — | 99.94 | 79.03 | 802.28 | 24.03 | 37.40 | 22.65 | 0.871 | — |
| Boltr P2 (`bf16` + SDPA, prior) | 88.44 | 104.72 | 28.06 | 325.00 | 24.47 | 14.90 | 13.41 | 0.875 | 9/10 |
| **Boltr P2 (`bf16-trunk` + CUDA tri)** | **18.00** | **41.45** | **21.68** | **225.20** | **15.08** | **21.41** | **17.28** | **0.875** | **10/10** |
| **Boltr P2 (`bf16` + CUDA tri)** | **18.00** | **31.65** | **18.72** | **203.38** | **12.82** | **11.45** | **12.62** | **0.875** | **10/10** |

*Independent re-check on hardened commit `fc5486f` measured `9sin` cold wall `31.25 s`, trunk `17.97 s`, Cα-lDDT `0.9093`, and peak VRAM `11,391 MiB` (`11.12 GiB`).*

![A100 fused CUDA triangle kernel latency, throughput, and VRAM comparison](figures/a100_cuda_tri_speedup.png)

## Independent Verification Summary (`fc5486f`)

An independent verifier session cloned a clean read-only snapshot of exact commit `fc5486ffa2c9737aa180b17844b9cd4d1583eee2` on an A100-SXM4-80GB host and confirmed:

- **27 / 27 feature-diff CPU + GPU checks PASS** (`source_unchanged = true`, `Cargo.lock` untouched, all 7 prior static findings F1–F7 closed, 0 critical / 0 high / 0 medium feature defects).
- **`compute-sanitizer --tool memcheck`**: **0 memory errors** across direct CUDA ABI tests (including non-square `I != J`, `B = 2` TriMul, and BF16 `mul_sigmoid`) and production/edge Pairformer tests.
- **`compute-sanitizer --tool racecheck`**: **0 errors and 0 shared-memory hazards/warnings** across both suites.
- **Independent Gate 1 FP32 `9SMT` replay**: **100 / 100** checks pass, `0.000000000 Å` propagated 12-step coordinate error.
- **Transparent workspace audit note**: `cargo-audit 0.23.0` reported 24 pre-existing inherited vulnerabilities (including `RUSTSEC-2026-0369` on `zip`) and 16 warnings on the untouched `Cargo.lock` inherited from `main` (`6f74ac8`); remediating inherited lockfile dependencies is tracked separately from this kernel change.
