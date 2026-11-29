# Boltr prediction quality and performance review

This document describes the pre-migration baseline and its proposed changes. The current submission and worker setup are in the [terminal quickstart](../QUICKSTART.md).

Review date: 2026-09-16. Reviewed checkout: `9a0e336e256c4f5ecde346b437207237cfcaa74c` on `main`.

Status: proposed implementation plan for approval. Application source is unchanged. This review covers the active CLI, preprocessing, featurization, native model, sampling, confidence/affinity, output/QC, web job execution, RunPod transport, build configuration, and validation paths. It distinguishes verified code behavior from improvements that still require GPU measurements.

## Recommendation

Boltr has substantial opportunities to improve both prediction reliability and cost per useful prediction. The first release should restore the information and model semantics that the trained Boltz checkpoints expect. Next, implement the memory controls that the CLI currently advertises but the backend does not honor. Then tune kernels, precision, and sampling against a measured quality baseline.

Increasing GPU size or sampling steps alone will not correct missing MSA homologues, placeholder reference chemistry, ignored templates, different trunk equations, or incomplete weights. Those issues can undermine the value of every subsequent GPU operation.

Use an explicit, version-pinned upstream Boltz engine as the comparison baseline and, if desired, an interim production engine behind the Rust CLI/UI. Establish native parity before treating native output as interchangeable. Make the engine visible in every result. Keep the native implementation as the optimization target; this proposal does not require abandoning it.

For initial RunPod profiling, a single 48 GB A40/A6000 or L40S is a reasonable starting tier. Compare a 24 GB 3090/4090 after memory controls work. Rent an 80 GB A100/H100 only where measured capacity or cost per successful job justifies it. These are proposed benchmark candidates, not verified capacity promises.

## Evidence and limits

Executed successfully:

```text
cargo test -p boltr-io -p boltr-cli -p boltr-web --no-default-features -j 2
```

The existing CPU suites passed. The live RunPod integration test was ignored as declared; opt-in parity tests that return early were not full prediction comparisons. Passing these tests does not establish native checkpoint or GPU inference correctness. Missing Rust dependencies were downloaded; the build generated ignored `Cargo.lock` and `target/` artifacts, with `target/` about 2.7 GB after testing.

Three isolated diagnostics exercised the unchanged CLI/library:

| Diagnostic | Observation | Meaning |
| --- | --- | --- |
| Local mock MMseqs2 server supplied a query plus two normal `UniRef100_*` homologue headers | CLI exited 0; output A3M contained only the query; parsed sequence count was 1 instead of 3 | The server-response parser loses homologues |
| Called `StandardAminoAcidRefData` for LYS | CG, CD, CE and NZ all had reference coordinates `[0,0,0]` | Production featurization uses incomplete reference chemistry |
| Asked `preprocess_bundle_ready` about `other.yaml` beside a bundle built for `input.yaml` | Returned `true`; manifest's first record remained `input` | Bundle existence does not validate input identity |

Reproduction assets remain at `/tmp/boltr-review-QTBUAD/`: `mock_msa.py`, `input.yaml`, `other.yaml`, and `review_probe.rs`. The mock used localhost only and sent no sequences to an external service. These are temporary review diagnostics, not implementation changes or committed regression tests.

Local hardware observed: AMD Ryzen 5 1600, six cores/twelve threads, 7.7 GiB RAM, and a PCI device identified as GeForce GTX 1050 Ti. `nvidia-smi` could not communicate with the driver. GPU VRAM and working CUDA execution could not be verified. System Python had neither Torch nor NumPy; no model weights or LibTorch installation were present in the checkout/default inspected caches. Full native predictions, backend numerical tests, GPU latency, peak VRAM, and prediction accuracy were therefore not measured.

No RunPod instance was provisioned or accessed, and no GPU expenditure was incurred by this review.

## Traced execution paths

```mermaid
flowchart TD
    A[CLI or web prediction request] --> B[Resolve device, YAML and settings]
    B --> C{Preprocess bundle ready?}
    C -->|No: native eligible| D[Native protein bundle plus MSA]
    C -->|No: Boltz mode| E[Full upstream boltz predict]
    E --> F[Copy selected preprocess files and upstream structures]
    C -->|Yes| G[Load first manifest record]
    D --> G
    F --> G
    G --> H[Build Rust features and collate]
    H --> I[Input embedder]
    I --> J[Recycling: templates, MSA, Pairformer]
    J --> K[Diffusion conditioning computed once]
    K --> L[Diffusion steps and optional steering]
    L --> M[Optional confidence and affinity]
    M --> N[Rank candidates and run geometry QC]
    N -->|Pass| O[Write selected structure]
    N -->|Fail and upstream output exists| P[Promote upstream structure]
    N -->|Failure| Q[Reference export or completion without a structure]
```

The graph abbreviates checkpoint construction/loading, which occurs before native feature inference. It also omits the explicit trunk-only smoke path. The production CLI does use `no_grad`, computes diffusion conditioning once, and selects the extended sampler with augmentation/alignment even without `--use-potentials`; these are already implemented and are not missing optimizations.

| Stage | Main code entry points | Review focus |
| --- | --- | --- |
| Request and options | `boltr-cli/src/main.rs:698`; `boltr-web/src/main.rs:514` | Effective options, cache identity, local/remote differences |
| Preprocess | `boltr-cli/src/preprocess_cmd.rs:482`; `boltr-io/src/preprocess/native.rs:160` | Duplicate inference and complete artifacts |
| Bundle and features | `boltr-cli/src/predict_tch.rs:501`; `boltr-io/src/inference_dataset.rs:325,588` | Chemistry, MSA, templates, constraints |
| Model bridge | `boltr-cli/src/collate_predict_bridge.rs:691` | Tensor contract, steering, no-grad |
| Trunk | `boltr-backend-tch/src/boltz2/model.rs:809`; `boltr-backend-tch/src/boltz2/trunk.rs:360` | Reference equations and memory growth |
| Sampler | `boltr-backend-tch/src/boltz2/diffusion.rs:608` | Sample cap, per-step work, guidance |
| Confidence/affinity | `boltr-backend-tch/src/boltz2/model.rs:1057` | Ranking, sample ownership, checkpoint separation |
| Output and QC | `boltr-cli/src/predict_tch.rs:674,1168,1950` | Provenance, relaxation and success criteria |
| RunPod | `boltr-web/src/runpod.rs:530` | Environment validation, uploads, timeouts and results |

## Findings that affect prediction quality

Priority P0 means required before claiming trustworthy native parity for the affected workload. P1 means the next implementation tier. Severity is about the observed code path; the size of the accuracy impact remains to be measured.

### Q1 — P0: MSA server parsing drops normal homologue records

Evidence: `boltr-io/src/msa.rs:208` changes the current query ID on every FASTA header. Non-numeric homologue identifiers become `-1`, while `fetch_msas` returns only query IDs starting at 101. The isolated reproduction returned one sequence from an input of three.

The upstream reader keeps homologue headers inside their query block and uses NUL delimiters to mark subsequent query blocks. See the [upstream MMseqs2 client](https://raw.githubusercontent.com/jwohlwend/boltz/main/src/boltz/data/msa/mmseqs2.py).

Fix: preserve query blocks and all homologue rows, including descriptions, insertions, deletions, multiple queries, environmental databases, and repeated input sequences. Record actual MSA depth and warn/fail when a supposedly populated server result collapses to the query alone. Add a local mock-server regression using realistic response formatting.

Related wiring: `msa_pairing_strategy` is logged in `main.rs:753`, but the native server client only submits to `/ticket/msa`; it has no paired-search request. The upstream subprocess receives `--use_msa_server` without automatically receiving the configured URL/pairing strategy. Specify paired and unpaired MSA semantics explicitly before validating complexes.

### Q2 — P0: Native trunk MSA integration differs from the bundled reference

Evidence: `trunk.rs:385` passes recycled `s` into the MSA module and replaces `z` with its output. The bundled `boltz2.py:473` calls `z = z + msa_module(z, s_inputs, feats)`. Both MSA implementations return the updated pair tensor, not simply a fresh zero-based delta (`msa_module.rs:234`; reference `trunkv2.py:640`).

This is two concrete differences: the single representation supplied to MSA and the outer residual addition. Matching individual MSA and Pairformer layers does not validate their composition.

Fix: preserve `s_inputs` through the trunk API and match the pinned reference's residual semantics. Compare intermediate tensors after every recycle, with nonzero inputs, nontrivial weights, masks, real MSAs, and templates. Also map architecture-affecting `msa_args` and Pairformer options instead of relying on constructor defaults (`trunk.rs:145`).

### Q3 — P0: Reference chemistry is incomplete on the production path

Evidence: `process_atom_features.rs:198` maps atoms beyond the ALA-like backbone/CB template to the origin. Only ALA has exact stored RDKit conformer/chirality data; other standard residues get unknown chirality and zero formal charges (`:261`). `InferenceAtomRefProvider` prefers the standard provider before optional CCD data (`:356`). Missing nonstandard reference data also falls back to zero positions (`:889`).

This affects Rust featurization even when upstream Boltz generated the structure bundle: Rust rebuilds the reference features. Merely selecting high-fidelity preprocessing does not replace this provider. Placeholder input coordinates and reference conformer coordinates are distinct concepts; the defect here is missing chemistry in conditioning, not simply the fact that an input protein starts unfolded.

Fix: export/version canonical and ligand reference chemistry from the same assets used by the selected checkpoint, preferably into a validated Rust-readable format. Match atoms by names and bonds, preserve charge/stereochemistry/conformer conventions, and reject unsupported or incomplete chemistry explicitly. Cover all canonical amino acids, nucleotides and representative ligands in feature goldens.

### Q4 — P0: Templates, constraints and molecule assets are not carried through completely

Evidence: the active `load_input` call at `predict_tch.rs:581` passes `None` as `template_dir`. The loader only reads templates when that directory is supplied (`inference_dataset.rs:363`). Feature construction then supplies dummy templates (`:539`) and also suppresses template-featurization errors (`:559`). A log about applying template pair bias therefore does not prove real template features were used.

`copy_flat_preprocess_bundle` (`boltr-io/src/preprocess/bundle.rs:33`) copies structure, MSA and template files, but not the complete constraints, extra-molecule and affinity bundle described by the prediction workflow. Constraints load failures are silently converted to absence (`inference_dataset.rs:377`). Automatic extra-molecule resolution requires JSON; upstream pickle assets need an explicit conversion step.

Fix: one versioned bundle manifest listing required artifacts and hashes. Wire the template directory, copy/convert molecule and constraint assets, and fail with a specific missing-feature error when the user requested them. Validate actual nonzero template masks and active constraints, not just YAML parsing or feature-key presence.

### Q5 — P0: Incomplete checkpoints and mismatched hyperparameters can continue into prediction

Evidence: `predict_tch.rs:1839` loads weights partially, warns about remaining default-initialized parameters, and on a load error tries only `s_init` before continuing. Missing hparams use defaults (`:978`), including a fallback to four trunk blocks at `:1771`. A custom checkpoint still resolves architecture from the shared cache or environment rather than an obligatorily associated manifest.

Fix: bind checkpoint, architecture, chemistry and reference revision with hashes. Require every parameter used by an enabled inference component to load with the expected shape and dtype. Classify unused checkpoint keys by an explicit allowlist so legitimate training-only state is distinguishable from unsupported inference components. The existing `load_from_safetensors_require_all_vars`/strict helpers (`model.rs:721`) provide a starting point. Production prediction must stop before sampling on a mismatch.

### Q6 — P0: Cache reuse can select a different input's record

Evidence: `preprocess_bundle_ready` (`preprocess/paths.rs:30`) checks the first record in a directory-wide manifest and file existence, without matching the current YAML content or record identity. The prediction bridge also selects `.records.first()` (`predict_tch.rs:529`). An isolated call marked unrelated `other.yaml` ready for the `input` record.

Fix: use an input-scoped directory and a cache key over canonical input, referenced MSA/template/ligand contents, preprocessing version and chemistry assets. Validate record identity. Reuse features independently of sampling settings where correct, and track complete prediction-cache keys separately. Detect changes to a YAML under the same filename. Test multiple YAMLs in one directory, interrupted writes, `--override`, and affinity bundles.

Additional defect: symlink materialization with default staging cleanup can leave dangling links (`preprocess_cmd.rs:577,588`). Retain stable backing storage or disallow that combination.

### Q7 — P1: Sample ranking is not Boltz ranking, especially for monomers

Evidence: `predict_tch.rs:261` prefers ipTM whenever the tensor has enough elements. Single-chain ipTM is zero because there are no inter-chain pairs, so monomer samples tie and selection falls back to sample index. The reference combines 80% complex pLDDT and 20% ipTM, substituting pTM when ipTM is zero (`boltz-reference/src/boltz/model/models/boltz2.py:1085`).

Fix: reproduce the reference score first, with explicit finite-value checks, monomer/complex cases and stable tie handling. Keep raw confidence, geometric validity, and final selection as separate fields. Save requested candidates and their scores, or expose an explicit top-k export option. The current CLI samples multiple structures but writes only the selected model.

### Q8 — P0 for affinity: Scoring and structure provenance can disagree

Evidence: native affinity is off unless an environment variable is set, even when `--affinity` is requested (`predict_tch.rs:1747`). When enabled, a second checkpoint is loaded into the same VarStore (`:1881`), so all matching names can overwrite the structure model; there is no prefix-only affinity load. The Rust graph has one `affinity_module`, whereas the reference supports separate ensemble heads (`boltz2.py:628`). Actual checkpoint compatibility needs a real weight audit.

Affinity chooses a sample inside `model.rs:1084`, before the CLI's QC-based selection. The CLI can then select a different sample and attach its ID to the already-computed affinity value (`predict_tch.rs:776`). This can misidentify the coordinates that were scored. The multi-sample `argmax(...).int64_value(&[0])` also needs a shape regression for scalar output.

Fix: separate structure and affinity model state and architecture. Implement the checkpoint's actual ensemble/cropping semantics. Track an independent `affinity_source_sample_id` and coordinate hash, especially when affinity's own sampling stage differs from structure sampling. Run/re-run scoring on the intended coordinates, or report distinct structure/affinity sources explicitly. A requested but unavailable affinity result must not count as successful affinity prediction.

The current ligand frame calculation is explicitly a stub (`confidence_utils.rs:47`) that uses padding masks rather than predicted ligand frame geometry; complete it before relying on ligand confidence/ranking.

### Q9 — P1: Most potential gradients are no-ops

Evidence: `boltz2/potentials/compute.rs` returns zero gradients for symmetric-chain COM (`:266`), VDW (`:286`), PoseBusters (`:418`), chirality (`:476`), stereo (`:509`), planar (`:535`), contact (`:579`) and template reference (`:600`). VDW/template-reference energies are also incomplete. Some other energy and connection-gradient paths are implemented, so it would be inaccurate to call all steering absent.

The sampler can still expand to three particles and run twenty guidance iterations per step (`steering.rs:17`; `diffusion.rs:627,760`). The default extended path includes contact/template potential entries, including on unconstrained inputs.

Fix: compute and test the selected reference energies/gradients, including finite-difference checks away from singularities and degenerate geometry tests. Build an active-potential list from the actual features so empty/no-op guidance does not consume per-step work. Until a requested constraint is implemented, report unsupported behavior explicitly.

### Q10 — P0: Successful output and metadata do not always mean successful native inference

Evidence: when native samples fail QC, the CLI can promote an upstream structure yet return `predict_step_complete` with native sample ranking, and even write native PAE beside the upstream coordinates (`predict_tch.rs:745,1950`). Reference export and no-structure paths return `Ok(())` (`:1987,2015`). Web/local and remote job success is primarily based on process exit status (`predict_job.rs:1246`; `runpod.rs:709`).

Single-sample confidence is disabled by default; the successful path does not export a complete per-sample confidence schema or full PDE despite exposing the option. Structure pLDDT needs explicit propagation from confidence output to writer atoms rather than retaining input metadata.

Fix: typed results distinguishing native prediction, upstream prediction, diagnostic reference, unsupported capability and failure. Every structure, confidence matrix and affinity result must identify its actual engine/sample/coordinate source. Do not pair confidence from one structure with another. Validate required artifacts before marking a CLI/UI/remote job successful. Preserve diagnostic exports in a separate status/category.

### Q11 — P1: Effective options and reproducibility are incomplete

Evidence: CLI `step_scale` defaults to 1.638 (`main.rs:166`) and unconditionally overwrites the Boltz2 config (`predict_tch.rs:1776`), whose default is 1.5 (`diffusion.rs:248`). The web quality preset also sets 1.638. RunPod defaults to the quality preset and sets affinity sample defaults differently from local requests (`boltr-web/src/main.rs:514,537`). No production CLI seed is wired; MSA feature RNG is hardcoded separately to 42.

`max_msa_seqs` is discarded by the native predict function (`predict_tch.rs:1661`); feature generation uses `MAX_MSA_SEQS=16384` (`inference_dataset.rs:483`; `boltz_const.rs:198`). The flag can affect native bundle creation but not subsequent feature processing consistently. Affinity overrides are applied after writing the resolved-args file, so recorded settings can differ from executed settings.

Fix: one resolved configuration shared by CLI/UI/local/RunPod, with model-specific defaults, source of each override, complete effective settings, seed and RNG policy. Validate nonnegative recycles, sample counts >=1, steps >=2 and supported modes. Avoid implicit changes to scientific settings based only on execution location.

## Findings that affect efficiency and hardware suitability

### E1 — P1: Upstream preprocessing performs a complete extra prediction

`preprocess_cmd.rs:547` invokes `boltz predict` and waits for normal completion, copies upstream predicted structures, and then native inference runs. If MSA server mode is enabled, the Rust request can also be followed by a separate upstream MSA request (`main.rs:851`; `preprocess_cmd.rs:552`). In auto mode on one GPU, the upstream prediction may be forced to CPU unless a free-memory threshold is met (`preprocess_cmd.rs:213`).

Proposed change: distinguish `preprocess`, `predict --engine native`, and `predict --engine upstream`. Use a pinned preprocessing-only adapter to produce complete bundles. If upstream is the chosen prediction engine, consume its full results directly. Cache completed bundles and MSAs by identity. Removing one full duplicate inference is a concrete saved unit of work, but the wall-time gain must be measured; it is not automatically a universal 2x improvement.

The model is constructed after preprocessing finishes, so the current default order does not inherently keep two loaded models running simultaneously. Routing preprocessing to CPU solely to avoid simultaneous-model VRAM use is not supported by that order.

### E2 — P1: Triangle attention allocates cubic score tensors and ignores chunking

`layers/triangular_attention.rs:125` discards `chunk_size`. Its `q.matmul(k.transpose(...))` at `:202` materializes `[B,N,H,N,N]` FP32 scores. Pairformer computes a chunk hint, but the layer ignores it; kernel flags are also placeholders. Several attention paths explicitly cast to FP32.

For B=1, H=4, pair width=128, these are analytical sizes for individual tensors, not measured peak memory:

| Tokens N | One pair-state tensor, FP32 | One full triangle score tensor, FP32 |
| ---: | ---: | ---: |
| 512 | 128 MiB | 2 GiB |
| 1024 | 512 MiB | 16 GiB |
| 2048 | 2 GiB | 128 GiB |

Other activations, weights, attention probabilities, MSA, conditioning and confidence add memory. Thus an 80 GB GPU does not solve this implementation's long-input scaling by itself.

Proposed change: real triangle attention chunking along the outer token axis with full key context and correct bias/mask broadcasting. Extend bounded working sets to transitions and MSA operations. Evaluate fused SDPA/compatible specialized kernels only after exact unfused parity. Arbitrary pair bias and shape/dtype constraints may prevent a FlashAttention backend; record the selected kernel and fallback. [PyTorch SDPA documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html).

### E3 — P1: The sample-memory cap and OOM retry do not enforce lower concurrency

`diffusion.rs:631` calculates `_max_parallel` and never uses it. Both ordinary and guided paths denoise all effective samples together. Confidence independently repeats full pair features for every sample (`confidence.rs:202`). Therefore `--quality-preset`'s advertised serial sampling and the OOM retry with `max_parallel_samples=1` do not currently establish that bound.

Proposed change: microbatch the score network, then confidence, while sharing immutable trunk/conditioning results. For FK steering, chunk model evaluations without splitting the particle population's global resampling semantics. Preserve sample IDs/RNG streams across retries. Test sample counts 1/2/5 and caps 1/2/3, including non-divisible counts and FK particles. Catch supported allocation failures at a boundary that actually returns recoverable errors.

`maybe_post_boltz_empty_cache` launches a new Python process (`preprocess_cmd.rs:402`), which cannot release live tensors or the Rust process's allocator cache. Remove this recovery claim. Release tensors in their owning process or restart an isolated worker with smaller chunks; do not silently reduce scientific settings. PyTorch documents that [empty_cache only releases unused allocator cache](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.empty_cache.html).

### E4 — P1: MSA outer-product normalization creates an avoidable large intermediate

`layers/outer_product_mean_msa.rs:64` constructs a `[B,S,N,N,1]` pair mask before summing over S. At S=4096 and N=1024, the FP32 mask alone is 16 GiB. Its outer-product feature intermediate `[B,N,N,32,32]` is another 4 GiB at N=1024.

Proposed change: compute pair counts as `mask.transpose(1,2) @ mask`, retaining the exact existing clamp semantics, and chunk the outer product/output projection over token blocks. Cap actual MSA depth through resolved options. Reducing MSA depth is a separate quality experiment; an algebraically equivalent normalization should be optimized without discarding homologues.

### E5 — P2: Diffusion has repeated transfers, synchronization and invariant work

The schedule is a device tensor read back as scalar values every step (`diffusion.rs:663`). Weighted alignment unconditionally moves each 3x3 covariance to CPU for SVD, then back to the model device (`diffusion_geometry.rs:94`). The score network repeats invariant features/masks and recalculates the time-independent part of single conditioning each step (`diffusion.rs:149`; `encoders.rs:112`). Atom-window remapping uses a dense indexing matrix and einsum (`atom_window_keys.rs:9,28`).

Proposed change: profile before replacing. Precompute the scalar schedule on CPU or keep its use entirely on-device; cache only mathematically invariant projections/masks; evaluate GPU batched alignment after runtime compatibility is proven; compare indexed gathers with the current window mapping, including window boundaries and W != H. Preserve the already-cached pair/atom conditioning. Release unused large intermediates promptly.

### E6 — P2: CPU QC can dominate the tail of GPU jobs

QC checks all heavy-atom pairs (`qc/validate.rs:398`). Relaxation repeats all-pairs checks for 300 iterations (`qc/relax.rs:123`). Dry-run selection relaxes a clone and discards its coordinates (`predict_tch.rs:428`), then output writing can relax the selected original again (`:1203`). Every sample is checked even after a passing candidate is found.

Proposed change: preserve the accepted relaxed candidate/report, use a spatial neighbor list with tested exclusions, add convergence stopping with measured displacement, and make evaluation of unselected samples an explicit reporting choice. Batch coordinate extraction rather than per-coordinate scalar reads. Keep raw and relaxed structures distinguishable. Extend geometry validation for ligand/nucleic-acid workloads; current QC is protein-centric and geometric validity alone does not measure correct folding or binding.

### D1 — P1: Runtime version and capability checks need to precede GPU selection

The native crates use `tch 0.16` and the bootstrap links Torch/LibTorch 2.3. A separate newer upstream environment does not upgrade the native binary. The repo already acknowledges this split in `bootstrap_boltz_gpu_venv.sh`.

Blackwell requires a tested newer native stack; PyTorch announced Blackwell/CUDA 12.8 support in [PyTorch 2.7](https://pytorch.org/blog/pytorch-2-7/). Do not assume RTX 5090/B200 compatibility from `nvidia-smi` or from an upstream Python environment.

`doctor` exits unsuccessfully for CPU LibTorch failure, but can exit 0 for a build without the backend or unsuccessful CUDA runtime (`doctor.rs:67`). Remote preflight discards the JSON and trusts the exit code (`runpod.rs:574`). Explicit `cuda:N` parsing is followed by a device-0 smoke check (`device.rs:43`), not a check on the chosen GPU.

Proposed change: pin compatible Rust/tch/LibTorch/CUDA/container/checkpoint versions; add required-capability checks on the selected device, including a small matmul and alignment operation, memory availability and engine identity. Keep legacy CPU testing and a modern GPU image distinct until the upgrade passes parity. Never use version-check bypasses as compatibility evidence.

### D2 — P1/P2: Remote jobs need stronger lifecycle and data handling

RunPod currently uses SSH to run a CLI command per job, uploading the input's parent tree through tar (`runpod.rs:624`). A local-path submission can therefore transfer unrelated large files beside the YAML. Common exclusions do not provide a precise input manifest. Killing the local SSH child on timeout (`:686`) is not proof the remote GPU process stopped. Failed remote jobs do not download their diagnostics (`:717`). Pipelines run under `sh -c` without explicit pipefail behavior (`:445`).

Proposed change: upload only the YAML and its declared assets with hashes and resumable transfers. Add durable remote job IDs, a remote supervisor/timeout, cancellation acknowledgment, reconnect/resume and bounded retries. Always retrieve structured failure diagnostics when possible. Check every transfer stage and required output hash. Separate preprocessing/network waits from GPU compute scheduling; use one admitted model worker per GPU initially.

A later persistent worker can amortize model loading over many targets. Its cache must be keyed by full model/precision/device configuration, and it must release failed-request tensors and enforce VRAM admission. Start by dispatching independent jobs across multiple GPUs; the current native model is not distributed, and GPU memory is not automatically pooled.

## Validation weaknesses to fix before accepting speed claims

Existing layer goldens and tensor contracts are useful foundations. The integration coverage is too permissive to validate the issues above:

- `boltr-cli/tests/predict_parity.rs` always-on tests check fixture presence/documentation; opt-in paths include CLI summaries and short smoke settings. A summary is not a structure-quality comparison.
- `scripts/run_predict_parity.sh` runs fixtures but does not itself numerically compare upstream/native outputs or forbid fallback results.
- `scripts/regression_compare_predict.sh:119` uses upstream `--output` although the documented option is `--out_dir`, and does not fully bind shared preprocessing/noise/device settings.
- `regression_compare_outputs.py:25,54,112` searches filenames inconsistent with standard outputs, can choose an arbitrary NPZ, skips missing artifacts, and only prints confidence differences. At `:179`, an empty error list succeeds even when nothing was compared.
- There is no complete shared production seed/noise contract, so raw coordinate equality between independently sampled runs is not a valid standalone parity test.

Make required outputs, compared item counts, actual engine identity and failure paths mandatory. Use explicit record/sample manifests instead of finding the first matching file. Expand beyond the current small/ALA-heavy fixtures.

## Proposed implementation sequence

Implementation began after approval on 2026-09-16. See [the milestone status](IMPLEMENTATION_STATUS.md)
for changes actually implemented, test evidence, compatibility changes and remaining gates.
The findings above describe the pre-change review baseline.

These phases are dependencies, not permission to deploy or rent GPUs now. Each should be reviewable as bounded changes with test evidence. Effort is relative: small is a focused wiring/harness change; medium spans components; large includes numerical parity or kernel work. Reliable calendar estimates follow the initial baseline and full checkpoint audit.

| Phase | Scope and concrete deliverables | Acceptance gate | Effort |
| --- | --- | --- | --- |
| 0. Establish an honest baseline | Pin reference/checkpoints/assets; repair result comparator; structured run manifest and per-stage timing; seed/noise fixtures; required-output and engine checks | Missing outputs, absent heads, fallback structures and zero comparisons cannot pass a native parity run; complete configuration recorded | Medium |
| 1. Restore input and model correctness | Q1–Q6: MSA blocks/pairing, chemistry provider, template/constraint/molecule bundle, cache identity, strict checkpoint/hparams validation, trunk equations | Exact integer/mask parity; chemistry and deterministic layer/recycle tensors meet registered tolerances; realistic mixed-residue inputs work; supported requests never silently lose features | Large |
| 2. Complete trustworthy result selection | Q7–Q11: reference confidence ranking, ligand frames, separate affinity state/ensemble, potentials, effective options, output source IDs, PAE/PDE/pLDDT | Monomer and complex rankings match the pinned rule; confidence/affinity identify the coordinates they scored; constrained inputs exercise nonzero correct gradients; requested artifacts are present | Large |
| 3. Remove duplicate work and bound memory | Preprocessing-only adapter or direct upstream engine; complete content-addressed caches; true diffusion/confidence microbatching; triangle/transition/OPM chunking and mask-count matmul | One intended prediction engine per ordinary job; configured model-call batch cap enforced; lower measured peak VRAM; parity maintained across chunks and uneven sample counts | Large |
| 4. Optimize GPU and CPU execution | Compatible modern runtime where needed; selective BF16/TF32 experiments; fused attention with verified fallback; sampler invariant caching, schedule/alignment profiling; QC neighbor lists and reuse | Per-change stage benchmarks and quality checks; precision-sensitive reductions/alignment preserved; no unsupported kernel assumption | Medium–large |
| 5. Tune quality per unit cost | Measured sample/recycle/step/MSA grids, confidence-guided extra sampling, explicit throughput/balanced/quality profiles | Held-out quality meets agreed non-inferiority bounds; lower cost per valid result or demonstrable quality improvement at a fixed budget | Medium |
| 6. Harden local/RunPod operations | Shared resolved config; selected-GPU doctor; pinned image; persistent assets; manifest transfer; remote cancellation/recovery; optional warm workers | Same inputs/settings verified across hosts; interrupted jobs recover cleanly; no unacknowledged remote compute after cancellation; results and diagnostics survive transport failures | Medium |

Phase 6 environment pinning/preflight and Phase 3 explicit upstream execution can be developed early alongside baseline work. Native correctness gates must still precede claims that native optimizations preserve quality. Pure algebraic memory fixes can be tested independently while parity defects are being resolved.

Suggested first approval unit: Phases 0–1 plus the minimum explicit-engine and GPU-preflight work needed to run clean comparisons. Produce a measured baseline and checkpoint compatibility report before committing to a particular cloud GPU or precision mode.

## Benchmark and quality-validation protocol

Start with a small diagnostic panel before a broad GPU sweep:

1. Deterministic unit cases for all canonical residues; masked tokens; two MSA query blocks with real homologues; charged/chiral ligand; real/dummy template; each supported constraint; missing/corrupt weights and bundles.
2. Layer comparisons for input embedding, relative position, MSA, every trunk recycle, diffusion conditioning, one denoiser step, confidence and affinity. Use identical tensors and externally supplied noise/augmentations. Equal seed values alone do not guarantee equal random draws across runtimes/devices.
3. A proposed 30-target structural panel: ten monomers, ten protein complexes, ten protein–ligand complexes, stratified by token count and MSA depth. Include both shallow/deep MSAs, templates, constraints and difficult geometry. Keep regression fixtures separate from held-out selection data; check sequence/structure similarity and available checkpoint training-cutoff information to reduce leakage.
4. A separate affinity panel with measured labels, split by target/chemical scaffold and comparable assay endpoints. A few structural fixtures cannot validate binding-affinity accuracy.
5. For performance, use a staged matrix: roughly 128/256/512/1024 tokens first; actual MSA depths 1/128/512/1024; samples 1/2/5; caps 1/2; CPU and candidate GPUs. Add 2048-token stress cases only after chunking is effective. Record atom count and FK particles, not token count alone.

For each cell, distinguish cold-start and warm execution. Record download/export, MSA wait, preprocess, model load, CPU features, host-to-device transfer, each trunk recycle, conditioning, sampling, confidence, affinity, QC, export and remote transfer. Use synchronized boundaries/CUDA events for GPU timing, warmup and repeated measurements; do not benchmark asynchronous launch time. Capture allocated/reserved peak VRAM, peak host RAM, GPU utilization, queue delay, failures, input dimensions and software versions.

Prediction-quality measures:

| Workload | Measures to report |
| --- | --- |
| Protein monomer | lDDT, aligned backbone RMSD/TM-score, geometry validity, confidence-versus-error calibration |
| Protein complex | DockQ/interface RMSD, interface contacts, chain-assignment-aware comparison, ipTM calibration |
| Protein–ligand | Receptor-aligned, symmetry-aware ligand RMSD; pose/chemistry validity, stereochemistry, clashes, pocket contacts |
| Affinity | MAE/RMSE and rank correlation on compatible experimental labels; binder classification separately using AUPRC/AUROC and calibration |
| Operational result | Valid native results, upstream results, unsupported cases and failures counted separately; wall time and cost per accepted result |

Preserve the documented interpretation of affinity value versus binder probability rather than conflating the two outputs. See the [official Boltz repository](https://github.com/jwohlwend/boltz).

Use the repository's `docs/NUMERICAL_TOLERANCES.md` for deterministic feature/layer checks (typically rtol 1e-4, atol 1e-5 for backend goldens), with explicit masks and finite checks. Document justified dtype-specific tolerances before evaluating optimized kernels. Do not loosen tolerances merely to make a test pass.

For stochastic full predictions, use multiple matched seeds/noise schedules, atom matching, rigid alignment and per-target distributions. Provisional quality-preservation margins for review could be no more than 0.01 mean lDDT loss or 0.02 mean DockQ loss, and no more than a two-percentage-point loss in valid ligand-pose success, with confidence intervals and no material regression in a workload stratum. These are proposed product criteria, not established scientific equivalence thresholds. A 30-target pilot may be insufficient to demonstrate tight bounds; enlarge the panel rather than interpreting an inconclusive test as a pass.

Optimization acceptance: all applicable correctness gates pass, the targeted stage improves beyond measurement noise, and end-to-end performance/quality does not materially regress. For chunking, report the largest completed problem and peak memory as well as latency; a modest time tradeoff may be worthwhile if it enables a cheaper GPU. Report actual measured speedups only after this work.

## Sampling and precision policy

Keep the reference baseline at three recycling steps and 200 diffusion steps initially; the trunk loop performs four passes when recycling_steps=3. Correct the Boltz2 step-scale default to the pinned model's value before tuning. Explore a staged grid of steps 100/200, recycles 1/3/6, and samples 1/2/5 after parity, rather than changing all settings together.

Use additional samples when confidence is low or candidate structures disagree, subject to a user-visible compute budget. Reuse trunk and conditioning only when input features, model weights and relevant configuration are unchanged. Extra samples do not guarantee improved prediction and should earn their cost on held-out targets. Never average unaligned Cartesian coordinates to create an ensemble prediction; retain and rank conformations.

For a modern compatible GPU, start precision experiments with BF16 in linear/trunk operations while keeping geometry, alignment, sensitive reductions and the baseline diffusion computation in FP32. Audit hardcoded FP32 casts and mixed-dtype linear interfaces first. Test TF32 separately. Fused SDPA support depends on the exact installed LibTorch, mask, dtype and hardware; the cited modern documentation is not proof that every optimization is available in the current 2.3 stack.

Do not prioritize training activation checkpointing for no-grad inference. Do not apply low-bit quantization, a new denoising architecture, new frame constraints, or model fine-tuning before fixing parity and collecting a quality baseline. Such work would be a separate model-development proposal requiring training data and additional validation.

## RunPod and local deployment proposal

GPU names/capacities below are from [RunPod's GPU reference](https://docs.runpod.io/references/gpu-types), checked during this review. Selection is based on capacity and compatibility hypotheses; no hourly rates, availability or performance claims are assumed.

| Tier | Candidate | Proposed role |
| --- | --- | --- |
| Current local machine | Ryzen 5 1600, 7.7 GiB RAM, detected GTX 1050 Ti with unavailable driver | Editing, parsing, unit tests, small feature diagnostics and controlling remote jobs |
| Local workstation / cost comparison | NVIDIA 3090/4090, 24 GB; proposed 32–64 GB host RAM and ample SSD space | Smaller/medium validated workloads after real chunking; capacity determined by measured token/atom/MSA profiles |
| Initial cloud reference | A40/A6000 or L40S, 48 GB; proposed >=64 GB host RAM where available | Native correctness panel, profiling, constrained multi-sample experiments |
| Larger cloud workloads | A100/H100, 80 GB; proposed >=128 GB host RAM where needed | Larger validated complexes or higher throughput when measured cost justifies the tier |
| Later compatibility track | RTX 5090/B200 and other Blackwell devices | Only after native runtime upgrade and device-specific kernel/parity tests |

A GPU upgrade alone will not address the current machine's RAM/storage constraints. Keep heavy compilation, checkpoint export and full inference on the Pod initially. Investigate the local driver separately before assuming any local CUDA capability; the review did not change drivers or system configuration.

Use a pinned RunPod image with prebuilt release binaries and independently pinned native/upstream runtimes. Persist weights, exported chemistry, MSA caches and results outside the container's ephemeral layer. A proposed initial 100 GB persistent allocation should be checked against actual assets and result-retention needs. RunPod network volumes persist independently of compute and normally mount at `/workspace` for Pods; select volume location with GPU availability in mind. [RunPod network-volume documentation](https://docs.runpod.io/storage/network-volumes).

Stage MSA retrieval and CPU preprocessing before reserving GPU time where practical. Keep caches immutable/versioned and use atomic per-job output directories. Stage frequently read weights onto local scratch only if profiling shows network-storage startup is material. Start with one active inference job per GPU, then introduce measured admission by tokens, atoms, MSA depth, precision, confidence and particle count.

Record cost as:

```text
cost per accepted prediction =
  (total billed GPU seconds * selected hourly rate / 3600
   + allocated storage/transfer cost)
  / number of accepted predictions
```

Count startup, idle time, retries and failed jobs in the numerator, and report scientific quality beside the denominator. Compare GPUs on this quantity, not headline FLOPS or hourly price alone. Set job time/sample limits, expose stage progress and VRAM telemetry, and checkpoint completed sample/result artifacts for recovery where feasible.

No root account is needed for ordinary prediction or Git operations; GPU device/container access is the relevant runtime capability. Cloud provisioning, spending, deployment, source changes and publishing remain future execution steps after plan approval.

## Approval scope and completion criteria

The proposed outcome is a reproducible Boltr prediction pipeline with verified native behavior, explicit upstream execution, effective memory limits, and profiles that run the same scientific configuration locally and on RunPod.

Completion means: requested features are actually consumed; native inference uses fully validated weights; no diagnostic/fallback artifact can masquerade as native success; selected structures and scores have correct provenance; parity/quality gates pass; hardware capacity and cost are measured; and the remote workflow survives failure and cancellation tests.

The next implementation step after approval is the baseline/result contract and regression coverage for the reproduced MSA, chemistry and stale-bundle defects, followed by the trunk/template/checkpoint fixes. GPU selection and paid benchmark limits can be finalized from that concrete baseline.
