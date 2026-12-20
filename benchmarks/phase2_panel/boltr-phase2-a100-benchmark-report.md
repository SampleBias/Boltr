---
qualia: writeup
---

# Boltr Efficiency, Accuracy, and A100 Head-to-Head Benchmark Against Boltz-2.2.1

## Summary

Boltr is a native Rust implementation of the Boltz-2 biomolecular structure prediction model built on LibTorch (`tch-rs`). Earlier evaluation established exact single-precision (FP32) graph parity with upstream Boltz 2.2.1 on two small empty-MSA monomers (~128 residues), but left three gaps unaddressed: per-job startup verification consumed nearly half of single-input runtime, FP32-only attention and unchunked pairwise tensors limited throughput and memory capacity on larger complexes, and several scientific features (A3M header taxonomy extraction, analytical gradients for inference-time physical potentials, and non-destructive geometry quality control) were incomplete or disabled.

On branch `feat/phase2-efficiency-accuracy-gpu-bench` (commits `e3c7d55` through `b98fe31`, leaving `main` and Phase 1 PR #2 untouched), we implemented opt-in mixed-precision execution (`--precision fp32|bf16-trunk|bf16`), fused scaled dot-product attention and batched-GEMM triangle multiplication (`--fast-kernels`), real tensor chunking, a file-identity verified checkpoint receipt (`--verify-checkpoint` to force full SHA-256 re-hashing), native A3M taxonomy parsing, complete analytical gradients for all nine Boltz-2 physical and restraint potentials, and a non-destructive geometry quality-control policy (`--qc-policy advisory|relax|strict`).

On an NVIDIA A100-SXM4-80GB GPU, the updated Boltr build (`b98fe31`) preserves 100 of 100 released-checkpoint FP32 replay checks on both `9SMT` and `9WGH` with 0.0 Å propagated 12-step coordinate error [[claim:C-938aecaa5cff]]. Across a 10-target post-cutoff benchmark panel spanning monomers, deep MSAs, templates, heterodimers, protein-ligand complexes, and an 857-residue scaling case (183 measured A100 runs [[claim:C-f097aa058bb5]]), Boltr increases completion from 7 of 10 targets in the Phase 1 baseline (`e3c7d55`) to 10 of 10 [[claim:C-5db944ad70e2]]. Compared against upstream Boltz 2.2.1 running with verified active `cuequivariance 0.6.1` triangle kernels [[claim:C-98f819ec464c]], Boltr in full BF16 with fused attention (`--precision bf16 --fast-kernels`) cuts median cold-start wall time by 2.82x (28.1 s vs 79.0 s), matches warm 10-target single-sample batch throughput (24.47 s vs 24.03 s/target) at 41% lower peak batch GPU memory (13.4 GiB vs 22.7 GiB) [[claim:C-b24851d5030a]], and runs 2.51x faster on warm 5-sample multi-seed batches (14.9 s vs 37.4 s/target) [[claim:C-b86aea54eb47]]. Keeping the diffusion denoiser in FP32 (`--precision bf16-trunk --fast-kernels`, mirroring upstream Boltz-2's `autocast` boundary) achieves 1.53x faster 5-sample throughput while preserving full FP32-grade interface accuracy and a 10 of 10 geometry quality-control pass rate [[claim:C-1016883ec203]]. Native analytical physical potentials (`--use-potentials`) run 1.63x to 2.18x faster than Boltz 2.2.1 `--use_potentials` with comparable or lower ligand heavy-atom RMSD [[claim:C-b86aea54eb47]].

## Background and Changes Implemented

Prior workspace profiling showed that per-job checkpoint SHA-256 verification and weight loading consumed roughly 65% of short-job wall time on an L4 GPU [[claim:C-4e02090a4a1c]], that explicit FP32 attention casts and unchunked pairwise layers limited denoising speed and long-sequence memory [[claim:C-8d1aeae5f1a3]], that the geometry quality-control gate could discard valid predictions or substitute relaxed coordinates while confidence outputs still described unrelaxed coordinates [[claim:C-2cd7df1530c4]], and that cross-chain A3M taxonomy extraction and analytical potential gradients remained unimplemented [[claim:C-8591859f0f0c]]. Affinity prediction was excluded from this phase by scope agreement.

### Efficiency Upgrades

1. **Opt-in precision modes (`--precision fp32|bf16-trunk|bf16`)**: Because `tch 0.16.1` / `torch-sys 0.16.1` exposes no autocast dtype setter (needed to select BF16 instead of CUDA's default FP16 under `tch::autocast`) [[claim:C-eefdbcc56f56]], precision casting is applied explicitly to selected `VarStore` parameter groups after strict FP32 checkpoint loading. Default `--precision fp32` without fast kernels leaves all operations unchanged for bit-exact replay. Mode `bf16-trunk` casts Pairformer, MSA, and Template trunk weights to BF16 while keeping input embeddings, diffusion conditioning, the 200-step diffusion denoiser, rigid alignment, and confidence heads in FP32. Mode `bf16` additionally casts the diffusion denoiser score network and confidence Pairformer stack to BF16 while keeping EDM sampler updates, Fourier time phases, Kabsch alignment, and confidence metric heads in FP32.
2. **Fused SDPA and batched-GEMM triangle kernels (`--fast-kernels` / `--use-sdpa`)**: Wired `Tensor::scaled_dot_product_attention` across `AttentionPairBiasV2`, `TriangleAttention`, `PairformerModule`, `DiffusionTransformer`, `AtomAttentionEncoder`/`Decoder`, and `ConfidenceModule`, and added a batched-GEMM path in `TriangleMultiplicationOutgoing`/`Incoming`. All fast kernels remain opt-in so default FP32 replay is unaltered.
3. **Real tensor chunking and allocation cleanup**: Implemented outer-axis chunking in `Transition::forward` (activating for sequences longer than 256 tokens), MSA-depth chunked batched matrix multiplication in `PairWeightedAveraging`, and adaptive chunking in `OuterProductMeanMsa`. Removed unconditional `rand_like` dropout mask allocations during inference (`training == false`) in `PairformerLayer`, `PairformerNoSeqLayer`, and `MsaLayerBlock`.
4. **File-identity checkpoint verification receipt**: Added a sibling receipt file storing checkpoint size, modification timestamp, Unix device/inode, and manifest SHA-256 digests (`boltr-cli/src/checkpoint_bundle.rs`), plus a 2 MiB streaming read buffer in `boltr_io::sha256_file`. Unchanged checkpoints skip redundant 2.3 GB re-hashing on subsequent cold invocations, while any file-identity mismatch, hparams change, or explicit `--verify-checkpoint` (`BOLTR_VERIFY_CHECKPOINT=1`) forces full SHA-256 verification and fails closed on tampering.

### Scientific Accuracy and Pipeline Parity Upgrades

1. **Native A3M header taxonomy extraction**: Implemented `extract_a3m_taxonomy_id` in `boltr-io/src/a3m.rs` to extract positive NCBI/UniRef taxonomy IDs from standard FASTA/A3M headers (`OX=`, `TaxID=`, `tax_id=`, `taxonomy=`, `taxon=`, `taxid:`, `taxid|`) while leaving query rows and numeric ColabFold query/bitscore fields untouched. Verified end-to-end with `construct_paired_msa` cross-chain pairing tests.
2. **Analytical gradients for all nine Boltz-2 potentials**: Replaced zero-gradient stubs and repaired inverted `where_self` mask logic in `boltr-backend-tch/src/boltz2/potentials/compute.rs` across `Connections`, `PoseBusters` (bond, angle, and steric clash bounds), tiled memory-bounded `VdwOverlap`, `ChiralAtom`, `StereoBond`, `PlanarBond` (both improper dihedrals), `Contact` (negation mask and exact union-softmin derivative), `SymmetricChainCom`, and `TemplateReference`. Verified all nine potentials against central finite differences (`< 5e-3`) and an end-to-end FK-steering `predict_step` test, then lifted the CLI guard blocking `--use-potentials`, YAML `constraints`, and forced templates.
3. **Non-destructive geometry quality-control policy (`--qc-policy advisory|relax|strict`)**: Set `advisory` as the default CLI export policy so non-finite or all-zero catastrophic coordinates remain hard-rejected while finite structures export unmodified native diffusion coordinates matching their confidence JSON provenance alongside full `.qc.json` diagnostics. Legacy hard-gate (`strict`) and relaxation (`relax`) modes remain available via CLI flag.
4. **A100 GPU integration defects identified and repaired**: Real multi-modality GPU testing exposed six defects that CPU monomer tests could not catch, all repaired in commits `f91ed50` and `b98fe31`:
   - **BF16 `TriangleAttention` mask cancellation**: Computing `mask_expanded * 1e9 - 1e9` in BF16 rounded `1.0 * 1e9` to `998,244,352`, producing a bias of `-1,753,088` (BF16 ULP `16,384`) at every unmasked key position and collapsing `9SMT` Cα-lDDT from `0.809` to `0.165` under BF16 SDPA [[claim:C-8485644422ed]]. Replacing the expression with `(&mask - 1.0) * 1e9` eliminated the cancellation completely.
   - **Ligand and template native pipeline fixes**: Fixed RDKit `HasProp("leaving_atom")` returning integer `0` instead of boolean in `upstream_features.py`, sanitized non-RFC-8259 `Infinity` tokens in Boltz template `manifest.json` to JSON `null`, fixed 18-byte packed `rdkit_bounds_constraints` byte offsets (`base+10`/`base+14`) in `residue_constraints.rs`, removed a stale pre-Stage-3 residue-constraint guard in `predict_tch.rs`, and honored `--qc-policy` inside `write_structure_file_with_policy` with per-record auto-constraints lookup in mixed directory batches.

## Experimental Protocol

All GPU verification and benchmarks ran on a single NVIDIA A100-SXM4-80GB node (12 vCPUs, 170 GB RAM; total measured benchmark compute time 119.89 minutes across the 183-row matrix excluding builds and bootstrap [[claim:C-0358a2871ae7]]). Both engines used the identical released Boltz-2 structure checkpoint (`boltz2_conf.ckpt`, SHA-256 `090e82ac...`, exported strictly to 5,102 safetensors weights, SHA-256 `c31b7f2c...`). Upstream Boltz 2.2.1 ran on PyTorch 2.7.1+cu126 with `cuequivariance 0.6.1` kernels verified active on A100 BF16 with zero fallback warnings [[claim:C-98f819ec464c]]. Both Boltr release builds (`e3c7d55` Phase 1 baseline and `b98fe31` Phase 2+3 head) linked PyTorch 2.3.0+cu121 via `tch 0.16.1`.

We curated a 10-target post-cutoff RCSB PDB benchmark panel (released 2025–2026, after Boltz-2's training cutoff, containing only canonical protein residues plus target ligands) with identical YAML inputs, pre-fetched ColabFold unpaired A3M and paired CSV MSAs, and template `1V0R` (non-polymer `WO5` tungstate ion stripped while preserving all 493 chain-A residues):

- **Empty-MSA monomers**: `9smt` (127 tokens), `9wgh` (128 tokens)
- **Populated-MSA monomers**: `9smt_msa` (127 tokens), `9lvn` (502 tokens)
- **Templated monomer**: `9lvn_tmpl` (502 tokens + `1V0R`)
- **Protein-protein heterodimers (paired MSAs)**: `33zj` (335 tokens), `9scd` (340 tokens)
- **Protein-ligand complexes**: `9xrk` (260 tokens, chiral ligand `O5F`), `9xjq` (315 tokens, ligand `A1E0I`)
- **Long-sequence scaling probe**: `9sin` (857 tokens)

All runs shared `recycling_steps=3`, `sampling_steps=200`, `step_scale=1.5`, and `max_msa_seqs=8192`. Cold runs invoked a separate CLI process per target; warm runs passed a directory containing all panel targets so each engine loaded model weights once and reported amortized wall time per target (`total_batch_wall / N_targets`) plus per-target internal stage timings. Every structure was evaluated with `benchmarks/phase2_panel/score_structure.py` on four metrics: Cα-lDDT (all-residue local distance difference test, 0–1), TM-score (0–1), heterodimer DockQ (0–1) and interface lDDT, and symmetry-aware heavy-atom ligand RMSD (Å) after protein pocket superposition. All 183 benchmark runs are recorded in the shared comparison table [[claim:C-47d44ed879e3]] [[claim:C-f097aa058bb5]].

## Results

### Gate 1: Released-Checkpoint FP32 Replay

Under default `--precision fp32` with fast kernels disabled, the final Phase 2+3 build passes 100 of 100 released-checkpoint replay checks on `9SMT` [[claim:C-1a66d11574bf]] and 100 of 100 checks on `9WGH` [[claim:C-832674b6a953]], with 0.0 Å maximum propagated 12-step coordinate error against upstream Boltz 2.2.1 [[claim:C-938aecaa5cff]]. All CPU workspace gates (`cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `boltr-backend-tch`, `boltr-cli`, and `boltr-io` suites) also pass at HEAD `b98fe31`.

### Latency, Scaling, and Memory

Across all 10 targets at `seed=42, diffusion_samples=1`, Boltr Phase 2+3 achieves 10 of 10 completion in every precision configuration, whereas Boltr Phase 1 (`e3c7d55`) completed only 7 of 10 (failing on both ligands `9xrk`/`9xjq` and templated `9lvn_tmpl`) [[claim:C-5db944ad70e2]].

| Configuration | Engine / Revision | Completion (`n=1`) | Cold median wall (s) | Cold 10-case total (s) | Warm `n=1` (s/target) | Warm `n=5`, 3 seeds (s/target) | Peak cold VRAM (GiB) | Peak warm batch VRAM (GiB) | Mean 10-case Cα-lDDT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Boltz-2.2.1 (cuEquiv kernels) | Boltz 2.2.1 | 10/10 | 79.03 | 802.28 | 24.03 | 37.40 ± 0.05 | 14.49 | 22.65 | 0.871 |
| Boltz-2.2.1 (`--no_kernels`) | Boltz 2.2.1 | 10/10 | 73.19 | 811.23 | 30.40 | — | 14.68 | 22.56 | 0.871 |
| Boltr Phase 1 (FP32) | `e3c7d55` | 7/10 | 31.18* | 346.06* | 24.40* | — | 16.41* | 28.58* | 0.829* |
| Boltr Phase 2+3 (FP32 + cache) | `b98fe31` | 10/10 | 34.98 | 386.59 | 30.42 | 27.97 ± 0.04 | 15.62 | 14.62 | 0.875 |
| Boltr Phase 2+3 (`bf16-trunk` + SDPA) | `b98fe31` | 10/10 | 29.56 | 347.05 | 26.35 | 24.48 ± 0.02 | 15.38 | 18.01 | 0.874 |
| Boltr Phase 2+3 (`bf16` + SDPA) | `b98fe31` | 10/10 | 28.06 | 325.00 | 24.47 | 14.90 ± 0.01 | 11.17 | 13.41 | 0.875 |

Table: Aggregate A100 80 GB latency, GPU memory, and Cα-lDDT across the 10-case post-cutoff panel (`seed=42, n=1`) and 4-target multi-sample warm batches (`9smt`, `9wgh`, `9scd`, `9xrk`; 3 seeds × `n=5`). Values marked `*` for Boltr Phase 1 reflect only its 7 completed targets (excluding `9xrk`, `9xjq`, and `9lvn_tmpl`); across that exact 7-target overlap, cold median wall time dropped from 31.18 s (Phase 1) to 18.51 s (Phase 2+3 FP32), 17.20 s (`bf16-trunk`), and 16.50 s (`bf16`). [live] [[claim:C-47d44ed879e3]]

[[figure:C-b31704839b08]]

Figure: Cold-start per-target wall time across all 10 post-cutoff targets sorted by sequence length (Panel A) and warm directory-batch amortized throughput for 10-target `n=1` and 4-target 3-seed `n=5` batches (Panel B) on an A100 80 GB. Gaps in the Phase 1 line mark the three targets where `e3c7d55` failed (`9xrk`, `9xjq`, `9lvn_tmpl`).

Three latency regimes emerge clearly from the A100 measurements:

- **Single-target cold starts (127–502 tokens)**: Boltr Phase 2+3 (`bf16` + SDPA) runs 2.0x to 5.6x faster per target than Boltz-2.2.1 with active `cuequivariance` kernels (`14.0–41.3 s` vs `73.4–80.9 s`), yielding a 2.82x median speedup across all 10 targets [[claim:C-b24851d5030a]]. Even in bit-exact FP32, the file-identity checkpoint receipt cuts `9smt` verification from `12.12 s` (`--verify-checkpoint`) to `0.00045 s`, reducing `9smt` FP32 cold wall time 1.82x from `27.73 s` to `15.25 s` [[claim:C-5db944ad70e2]].
- **Warm multi-sample batches (`n=5`, `max_parallel_samples=5`)**: When diffusion sampling dominates amortized batch compute, Boltr pulls decisively ahead of Boltz-2.2.1 with active `cuequivariance` kernels (`37.40 ± 0.05 s/target`): full FP32 reaches `27.97 ± 0.04 s/target` (1.34x faster), `bf16-trunk` + SDPA reaches `24.48 ± 0.02 s/target` (1.53x faster), and full `bf16` + SDPA reaches `14.90 ± 0.01 s/target` (2.51x faster) [[claim:C-b86aea54eb47]].
- **Long-sequence trunk crossover (`9sin`, 857 tokens)**: At 857 residues, Boltz-2.2.1 with active `cuequivariance` kernels holds a 4.8 s cold edge over Boltr `bf16` + SDPA (`99.94 s` vs `104.72 s`), whereas Boltz-2 `--no_kernels` slows to `136.05 s` [[claim:C-b24851d5030a]]. The stage breakdown shows why: Boltr's BF16+SDPA cut 200-step denoising on `9sin` by 2.69x (`12.60 s` to `4.68 s`), but Pairformer trunk compute still accounts for `88.44 s` (84% of total `9sin` runtime) because `TriangleAttention` executes a chunked outer loop in Rust/LibTorch rather than a fused CUDA triangle kernel [[claim:C-5db944ad70e2]].

[[figure:C-d2d7ebf97dc2]]

Figure: Boltr cold-start stage timings across four representative sequence lengths (`9smt`, `9scd`, `9lvn`, `9sin`). Removing 12.1–12.9 s of redundant SHA-256 hashing dominates short-job gains, BF16+SDPA compresses both trunk (1.40x–1.54x at 340–502 tokens) and 200-step diffusion (up to 2.69x at 857 tokens), and `O(N^3)` Pairformer trunk compute accounts for 84% of runtime at 857 tokens.

### Structure, Interface, and Ligand Accuracy

Across all 10 post-cutoff targets (`seed=42, n=1`), Boltr Phase 2+3 matches or slightly exceeds Boltz-2.2.1 on global backbone quality (mean Cα-lDDT `0.875` for FP32 and `bf16`, `0.874` for `bf16-trunk`, vs `0.871` for Boltz-2.2.1; mean TM-score `0.847–0.848` vs `0.840`) [[claim:C-b86aea54eb47]].

[[figure:C-5e49b18904e4]]

Figure: Per-target Cα-lDDT across all 10 post-cutoff targets at `seed=42, n=1` (Panel A; `×` marks the three targets where Phase 1 failed) and 3-seed × 5-sample warm multi-sample accuracy (mean ± SD across seeds 42, 43, 44; Panel B).

Multi-seed 5-sample runs (`seeds 42, 43, 44`) reveal an important precision distinction between `bf16-trunk` and full `bf16` denoising:

| Target & Metric (3 seeds × `n=5`, warm) | Boltz-2.2.1 (cuEquiv) | Boltr P2+3 (FP32) | Boltr P2+3 (`bf16-trunk` + SDPA) | Boltr P2+3 (`bf16` + SDPA) |
| --- | --- | --- | --- | --- |
| `9smt` Cα-lDDT | 0.811 ± 0.002 | 0.808 ± 0.005 | 0.808 ± 0.004 | 0.808 ± 0.004 |
| `9wgh` Cα-lDDT | 0.470 ± 0.021 | 0.472 ± 0.023 | 0.472 ± 0.006 | 0.456 ± 0.033 |
| `9scd` Cα-lDDT | 0.875 ± 0.008 | 0.874 ± 0.003 | 0.873 ± 0.007 | 0.866 ± 0.003 |
| `9scd` DockQ | 0.621 ± 0.050 | 0.616 ± 0.031 | 0.596 ± 0.047 | 0.575 ± 0.024 |
| `9xrk` Ligand RMSD (Å) | 0.510 ± 0.018 | 0.506 ± 0.027 | 0.491 ± 0.013 | 0.522 ± 0.015 |
| Warm throughput (s / target) | 37.40 ± 0.05 | 27.97 ± 0.04 | 24.48 ± 0.02 | 14.90 ± 0.01 |

Table: Three-seed (`42, 43, 44`), 5-sample warm benchmark comparison across four core targets. Keeping the diffusion denoiser in FP32 (`bf16-trunk`) stays within seed uncertainty of both FP32 and Boltz-2.2.1 on every metric while cutting runtime 1.53x; moving the denoiser to BF16 (`bf16`) adds another 1.64x speedup with a small DockQ/Cα-lDDT dip on `9scd` and `9wgh`. [live] [[claim:C-47d44ed879e3]]

On the 10-target single-sample panel, both `fp32` and `bf16-trunk` passed geometry QC on 10 of 10 structures (`qc_passed=True`), whereas full `bf16` triggered one QC warning on 857-residue `9sin` (Cα-lDDT `0.9079`, virtually identical to Boltz-2's `0.9075`), which `--qc-policy advisory` exported cleanly with full diagnostics rather than discarding [[claim:C-1016883ec203]]. Similarly, on `33zj` with potentials, Boltr achieved the highest DockQ of any configuration (`0.744` vs `0.737` for Boltz-2 `--use_potentials`) alongside a minor QC warning that the legacy strict gate would have aborted on [[claim:C-47d44ed879e3]].

### Peak VRAM and Physical Potentials

Chunked `Transition`, `PairWeightedAveraging`, and `OuterProductMeanMsa` paired with BF16+SDPA cut peak GPU VRAM substantially: across the 10-target warm batch, peak memory dropped from `28.58 GiB` in Boltr Phase 1 and `22.65 GiB` in Boltz-2.2.1 to `13.41 GiB` in Boltr `bf16` + SDPA (41% lower than Boltz-2, 53% lower than Phase 1) and `14.62 GiB` in Boltr FP32 [[claim:C-b24851d5030a]]. On `9xjq` (`315 tokens`), Boltr cold VRAM was `6.49–7.78 GiB` vs `14.49 GiB` in Boltz-2.2.1 [[claim:C-47d44ed879e3]].

[[figure:C-62b2c0cbc027]]

Figure: Peak A100 GPU memory across single targets (127–857 tokens) and 10-target warm batches (Panel A), and symmetry-aware ligand heavy-atom RMSD on `9xrk` (3 seeds × `n=5`) and `9xjq` (`seed=42, n=1`) with and without physical steering potentials (Panel B).

On the four ligand and heterodimer targets evaluated with `--use-potentials`, native analytical potentials ran **1.63x to 2.18x faster** than Boltz-2.2.1 `--use_potentials` (`33zj` 25.9 s vs 84.0 s; `9scd` 41.9 s vs 94.2 s; `9xjq` 49.9 s vs 88.8 s; `9xrk` cold 50.4 s vs 99.4 s; `9xrk` 3-seed `n=5` warm 86.5 s vs 140.8 s) [[claim:C-b86aea54eb47]]. Ligand pose accuracy matched Boltz-2 on 3-seed `n=5` `9xrk` (`0.509 ± 0.036 Å` vs `0.512 ± 0.011 Å`, 100% valid poses) and reached `1.91 Å` (below the 2.0 Å threshold) vs `7.04 Å` on the single-seed `n=1` `9xjq` draw (note that `9xjq` was tested at one seed and one sample, so it should be treated as a single-draw observation rather than a general statistical gap) [[claim:C-b86aea54eb47]].

## Recommendations and Remaining Gaps

1. **Recommended production defaults**:
   - **High-accuracy general inference**: `--precision bf16-trunk --fast-kernels --qc-policy advisory` (10/10 completion, 10/10 QC pass, FP32-grade interface/monomer accuracy matching Boltz-2's mixed-precision design, 2.67x faster cold-start and 1.53x faster `n=5` warm throughput than Boltz-2.2.1) [[claim:C-1016883ec203]].
   - **High-throughput screening / tight VRAM**: `--precision bf16 --fast-kernels --qc-policy advisory` (2.82x faster cold-start, 2.51x faster `n=5` warm throughput, 41% lower batch VRAM, with a small DockQ tradeoff on sensitive interfaces) [[claim:C-b24851d5030a]] [[claim:C-1016883ec203]].
   - **Exact upstream audit / replay**: `--precision fp32` without `--fast-kernels` (100/100 bit-exact CUDA replay parity) [[claim:C-938aecaa5cff]].
2. **Highest-leverage next engineering target**: Bind or implement a fused CUDA `TriangleAttention` / `TriangleMultiplication` kernel (e.g., via a thin LibTorch C++ custom op to NVIDIA `cuEquivariance` or CUTLASS/Triton) to eliminate the remaining `88.4 s` Pairformer trunk bottleneck at `N >= 800` tokens [[claim:C-5db944ad70e2]].
3. **Remaining scope items**: Two-head binding affinity ensemble (explicitly excluded from this phase), pure-Rust SMILES/CCD ligand conformer preprocessing to eliminate the Python/RDKit preprocessing fallback for ligands, and upgrading `tch-rs` beyond PyTorch 2.3.0 to unlock newer cuBLAS/FlashAttention-2 kernels on Hopper/Blackwell GPUs.
