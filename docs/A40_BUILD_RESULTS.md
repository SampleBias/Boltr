# BoltR A40 build and evaluation

The tests used one 48 GB Runpod A40, native LibTorch 2.3.0 with CUDA 12.1 and upstream Boltz 2.2.1 with PyTorch 2.4.1 and CUDA 12.4. Both engines used the same released structure weights. The upstream checkpoint SHA-256 is `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`. The strict native export has 5,102 tensors and SHA-256 `c31b7f2ccb6e3cb4311d276778515aeadd40ea19d1f7527eee4333f416f251a9`. The workstation submitted jobs, retrieved artifacts, ran software tests and scored saved structures. [Artifact directory](evidence/a40/) · [Panel sequences and reference coordinates](../boltr-cli/fixtures/accuracy_panel.json)

## Final clean worker against experiment

| Target | Boltz-2 production | BoltR production raw and delivered | BoltR smoke raw | BoltR smoke delivered |
| --- | ---: | ---: | ---: | --- |
| 9SMT (127 Cα) | 0.8073 | 0.8160 | 0.5307 | QC rejected |
| 9WGH (128 Cα) | 0.4418 | 0.4840 | 0.3972 | QC rejected |

These are Cα-lDDT scores against experimental coordinates. All three production repeats per target used the same seed to measure runtime and repeatability. They produced the same scores. The upstream 12-step controls scored 0.5558 and 0.4193. Shortening sampling changed both scientific accuracy and the chance of delivering a structure. The complete results preserve every failure and distinguish raw samples from delivered results. [Paired run table](evidence/a40/paired-results.csv) · [Production run](evidence/a40/v5-production-2/report.json) · [Upstream control](evidence/a40/v5-upstream/report.json)

### End-to-end performance on the final worker

| Target | BoltR median seconds (range, three runs) | Boltz-2 seconds (one run) | BoltR sampled peak process VRAM | BoltR peak host RSS |
| --- | ---: | ---: | ---: | ---: |
| 9SMT | 11.98 (11.62–12.44) | 48.18 | 2,728–2,760 MiB | 4,468–4,470 MiB |
| 9WGH | 11.57 (11.48–12.17) | 46.59 | 2,762 MiB | 4,467–4,470 MiB |

The native PDB digest for each target was identical across its three repeats. Median native denoising took about 3.93 seconds per case. Checkpoint verification took 2.27–2.33 seconds and model construction and weight loading took 2.42–2.53 seconds. The trunk took about 1.50 seconds and host feature preparation took 3–4 milliseconds. The largest remaining opportunities on these short jobs are reusing a verified, loaded model across jobs and profiling the denoiser. A persistent process would need isolated request state, seed handling and checkpoint identity. [Per-run stage timings](evidence/a40/paired-results.json) · [Runtime and fixture fingerprints](evidence/a40/v5-provenance.json)

## Development run before the determinism repair

The original worker stopped at the checkpoint’s `use_trifast` field for both inputs. The early repaired worker below loaded the complete export. Each row uses seed 42, one diffusion sample, an empty MSA, canonical reference chemistry, one protein and one experimental NMR model. “Production” here specifies three recycles and 200 denoising steps. The smoke profile uses one recycle and 12 steps. Native preprocessing uses a fixed CCD conformer, and its stochastic draws differ from upstream in these scientific runs. Both predictors used the CUDA device. The native production executable for this cohort has SHA-256 `b90482ffb6a8dca559419990d9d2431190475910df79925887f260e5bf433b3b`.

| Profile | Protein | Boltz-2 Cα-lDDT | BoltR native raw | BoltR delivered | Experimental Cα matched |
| --- | --- | ---: | ---: | ---: | ---: |
| Smoke | 9SMT | 0.5558 | 0.6210 | QC rejected | 127/127 |
| Smoke | 9WGH | 0.4193 | 0.4615 | QC rejected | 128/128 |
| Production | 9SMT | 0.8073 | 0.8160 | 0.8160 | 127/127 |
| Production | 9WGH | 0.4418 | 0.4840 | 0.4840 | 128/128 |

Neither delivered native production structure required relaxation. On the 20 deposited NMR models of 9WGH, the native-minus-upstream difference ranged from +0.0299 to +0.0444 for this run. They describe alternative conformations of one target. Two monomers at one seed support a smoke comparison. They cannot determine complex accuracy, interface quality, affinity, confidence calibration, or statistical equivalence. [Native results](evidence/a40/native-production-v2/report.json) · [Upstream results](evidence/a40/reference-production/report.json) · [NMR sensitivity](evidence/a40/9wgh-nmr.json)

## What geometry QC contributed

The same BoltR validator rejected both engines’ 12-step structures, including after attempted relaxation. It found broken backbone geometry and hard overlaps. At 200 steps, the native 9SMT and 9WGH outputs and upstream 9SMT passed. The gate rejected upstream 9WGH on a single torsion, Glu11–Pro12. Its predicted omega was −0.45° and the deposited model has +5.62°. Both are cis. The native structure passed with a trans prediction of −173.02° at that bond. This is an experimentally checked example of both a false rejection and an error that a passing model can retain. [Saved QC](evidence/a40/reference-production/9wgh/geometry.json) · [Residue-level comparison](evidence/a40/9wgh-cis.json) · [Experimental 9WGH](https://www.rcsb.org/structure/9WGH)

Keep the raw coordinates, confidence rank, geometry diagnostics, relaxation displacement and final disposition. Re-evaluate hard rejection of cis-proline on a separately chosen set before using this rule to rank scientific reliability. Only one sample was requested per target, so the effect of selecting among samples is still unmeasured. Boltz-2 already supplies learned confidence and optional physical steering. PoseBusters also measures physical plausibility. The BoltR-specific feature is the recorded selection and relaxation policy. [Boltz prediction settings](https://github.com/jwohlwend/boltz/blob/v2.2.1/docs/prediction.md) · [PoseBusters](https://github.com/maabuu/posebusters)

## Feature preparation

Measurements ran on the A40 worker’s host CPU. A synthetic one-row MSA used one ensemble and no active template. Each cell reports the median of five timed warm calls in its own process following one cold run and one warm-up. The full path builds diagnostic tensors and uses the general collator. The prediction path omits unused tensors and consumes a single owned batch. The general-purpose builder remains available. Rust comparison tests check retained values, masks and mappings.

| Tokens | Full path ms | Prediction ms | Full peak RSS MiB | Prediction peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 2.13 | 0.80 | 8.8 | 5.3 |
| 256 | 35.84 | 6.35 | 82.9 | 18.9 |
| 512 | 163.71 | 28.49 | 323.2 | 59.7 |

At 512 tokens this reduced median preparation time by 83% and process high-water memory by 82%. The full builder with just the owned collator took 63.05 ms and 123.9 MiB. The figures measure host feature preparation. GPU sampling and checkpoint loading have separate costs. [Full path](evidence/a40/perf-512-diagnostic.txt) · [Owned collator](evidence/a40/perf-512-diagnostic-owned.txt) · [Prediction path](evidence/a40/perf-512-prediction.txt)

## Reproduction

On the configured worker, run the native and upstream profiles into separate new directories. The upstream command takes the original Lightning checkpoint. Profiling enables synchronized stage timings and periodic GPU memory sampling. Sampling produces a lower bound on peak usage. The whole-device figure includes every process on that GPU.

```sh
BOLTR_PROFILE_STAGES=1 boltr eval results/native --profile production \
  --checkpoint "$CACHE/boltz2_conf.safetensors" --extra-mols-dir "$CCD" --cache-dir "$CACHE"
BOLTR_PROFILE_STAGES=1 boltr eval results/reference --profile production --engine boltz \
  --bolt-command "$BOLTZ_BIN" --checkpoint "$CACHE/boltz2_conf.ckpt" --cache-dir "$CACHE"
```

On the workstation, `boltr eval results/native --score-existing` checks hashes and recomputes the scores from the downloaded output tree. An all-rejected run retains its raw evidence and failure exit status. [Numerical replay procedure](NUMERICAL_TOLERANCES.md) · [Held-out study and proposed acceptance margins](BOLTR_BUILD_PLAN.md)

## GPU choice and confirmation workload

The qualification runs used a Runpod A40 with 48 GB of VRAM. The pod and its workspace were terminated after the runs. The observed final median host-to-result times were 12.0 and 11.6 seconds for BoltR. The corresponding upstream controls took 48.2 and 46.6 seconds. Each timing includes one process startup and its preprocessing and weight loading. The first upstream smoke run also extracted the reference chemistry archive, so its elapsed time measures a different startup condition.

For scale, 30 targets × three seeds × both engines at these two short-monomer times would take roughly 1.48 GPU-hours, or about $0.87 of active compute at the pod’s $0.59/hour rate. Larger complexes, MSAs, setup, retries, idle time and storage change the bill. Benchmark a representative interface and ligand job before budgeting the held-out panel or choosing a faster GPU. Hugging Face Jobs offers managed batch execution and lists its 48 GB L40S at $1.80/hour. This build has measured only the Runpod A40. [Runpod rates](https://www.runpod.io/pricing) · [Hugging Face Jobs rates](https://huggingface.co/docs/hub/en/jobs-pricing)

## Deterministic terminal delivery

The first terminal build fetched 13 of 13 files byte-for-byte. A separate on-pod repeat at the same seed missed the predeclared coordinate bound for 8 of 3,093 PDB coordinate components. Per-residue conformer centering used a parallel CUDA accumulation. Moving this input-preparation step to the worker CPU preserved CUDA model execution and removed that source of variation. The repaired terminal job and an independent direct repeat then agreed for all 1,031 atoms, all seven confidence values and all 760 floating QC values. The 13 retrieved files matched the originals byte-for-byte. Both the first failure and the repaired pass are retained. [First comparison](evidence/a40/terminal-equivalence-v2.json) · [Repaired A40 comparison](evidence/a40/terminal-equivalence-v4.json)

A final public terminal submission against the clean, three-crate executable used the default checkpoint and chemistry cache. It retrieved all 11 files byte-for-byte and reproduced the prediction, confidence and QC artifacts of the verified direct build. [Clean worker terminal receipt](evidence/a40/terminal-final.json)

A repeat of the upstream FP32 capture with the same seed reproduced all 232 tensors exactly. The CUDA golden suite exercises the input embedder, trunk initialization, MSA, Pairformer, masked templates, reverse rigid alignment and the fixed-noise denoiser. Strict loading, component tests and endpoint benchmarking address different risks. [Upstream repeat](evidence/a40/reference-repeat.json) · [Matched-input trunk result](evidence/a40/replay-native.txt)

The isolated installation test started with the two verified source assets and an empty export directory. The first structure-only run exported the released weights. The second verified and reused them. Its weight SHA-256 matched the original export byte-for-byte. The canonical chemistry preparation likewise exported 20 residues once and verified the cache on its second invocation. [First export](evidence/a40/fresh-export-1.txt) · [Reuse](evidence/a40/fresh-export-2.txt) · [Chemistry](evidence/a40/v5-chemistry.txt)

## Using this candidate from the workstation

Build the workstation client and configure a fresh worker when GPU testing resumes. The quick start covers the SSH profile, worker bootstrap, remote health check and terminal submission. [Quick start](../QUICKSTART.md)

To verify the archived production scores on the workstation, run these commands from the repository root after building the client.

```sh
target/release/boltr eval docs/evidence/a40/v5-production-2 --score-existing
target/release/boltr eval docs/evidence/a40/v5-upstream --score-existing
```

The same command on `docs/evidence/a40/v5-smoke-1` scores both raw samples and exits with failure because QC rejected both deliveries. The published receipts omit job and device identifiers. The saved inputs and PDBs retain their original bytes for digest verification.

## Agreement on identical model inputs

A clean post-retirement build on the A40 passed all **100** predeclared checks across diffusion conditioning, 12 denoising steps, the continuously propagated sample and confidence evaluated on fixed coordinates. The final shared-draw coordinate error was 0.000000000 Å at the reported precision. PAE, PDE and pTM had zero reported maximum error. The maximum difference in the per-token pLDDT tensor was 0.000000060. The Rust path matches the pinned reference’s float32 gamma and scalar-reciprocal operations and uses the same time-projection operation. Both engines used FP32 and non-fused reference kernels for this diagnostic. Scientific runs used their normal inference paths. [100 numerical comparisons](evidence/a40/v5-replay.txt) · [Clean-build source manifest](evidence/a40/v5-source.json) · [Exact test commands](NUMERICAL_TOLERANCES.md)

The 9SMT feature audit found that the deterministic fields tested matched after normalizing the singleton frame dimension. Fixed native conformer selection still changes intra-residue reference distances by up to 2.921 Å against upstream’s sampled conformers. Cross-engine equivalence on arbitrary user inputs requires testing this difference on more than one record. The clean worker executable SHA-256 is `35ecc8a1c5106bb958926301dc14b75b94b2d179f1b3fe04133cbf33bf7345a9`. [Feature audit](evidence/a40/v5-features.txt) · [Worker checksum](evidence/a40/v5-elf.sha256)

## Independent verification status

The pre-publication VERS review of the tested source recorded 309 passing Rust tests, one ignored performance fixture, 25 passing Python tests and two passing terminal contracts. The reviewer recomputed the archived scores and confirmed the raw and delivered structure hashes. Strict Clippy reported 25 inherited findings, eight formal review gates were blocked, and the lockfile audit found 21 matches across 15 RustSec advisories. The same advisories were present at the base commit. Formal release acceptance remains open.
