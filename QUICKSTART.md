# Quick start

For a **full** project overview, checklist, and documentation index, read **[`README.md`](README.md)**. For **implementation status**, use **[`TODO.md`](TODO.md)** (master backlog).

## Submit from the workstation

Build the Rust terminal client and load your Runpod SSH connection profile in the same shell. The workstation needs OpenSSH. The worker needs GNU tar and coreutils, a CUDA-enabled BoltR binary, and its model and chemistry cache.

```sh
cargo build --release --locked -p boltr-cli
export BOLTR_RUNPOD_HOST=your-pod-host
export BOLTR_RUNPOD_PORT=22
export BOLTR_RUNPOD_USER=root
export BOLTR_RUNPOD_KEY="$HOME/.ssh/your_runpod_key"
export BOLTR_RUNPOD_WORKDIR=/workspace/boltr
export BOLTR_RUNPOD_BOLTR=/workspace/boltr/bin/boltr
export BOLTR_RUNPOD_CACHE=/workspace/boltr/cache
./target/release/boltr doctor --remote --json
./target/release/boltr predict input.yaml --output ./result --device cuda
```

Use the host and mapped SSH port shown by Runpod. An existing profile can provide these variables. `BOLTR_RUNPOD_BOLTR` may point to an executable wrapper that loads the worker's CUDA and chemistry environment. On the pod, follow [worker setup](scripts/bootstrap_worker.sh).

The client accepts a YAML, Boltz FASTA, or directory of inputs. A directory produces one subdirectory per input stem. The client stages the MSAs, templates, explicit chemistry sidecars, and verified preprocess bundle that belong to each input. Supply checkpoint and cache overrides as worker paths. Worker scripts can run `boltr predict input.yaml --device cuda` directly with `RUNPOD_POD_ID` set. Use `BOLTR_RUNPOD_WORKER=1` on the pod for SSH sessions that omit the platform environment.

To submit extra CCD chemistry, pass `--extra-mols-dir DIR` with one JSON file per CCD code. Use `--preprocess-auto-extras` to stage sidecars from directories beside the YAML, such as `mols/` or `extra_mols/`. Atom featurization uses conformer 0 by default. The experimental `--ensemble-ref multi` selects up to five available reference conformers. Full native prediction rejects explicit residue constraints and `--use-potentials`. Run `boltr predict --help` for the full option list.

Each submission prints its job ID, streams the worker log and downloads the results into a new or empty directory. After an interrupted connection, wait for the worker to finish and use the printed job ID to retrieve its output.

```sh
./target/release/boltr fetch JOB_ID --output ./recovered-result
```

A failed prediction returns the worker's exit status and downloads its diagnostics, including `worker.log` and any QC files. Set `BOLTR_RUNPOD_PREFLIGHT_TIMEOUT_SECS`, `BOLTR_RUNPOD_UPLOAD_TIMEOUT_SECS`, `BOLTR_RUNPOD_PREDICT_TIMEOUT_SECS`, or `BOLTR_RUNPOD_DOWNLOAD_TIMEOUT_SECS` to adjust the default limits of 45, 300, 21600 and 300 seconds. `BOLTR_RUNPOD_TRANSFER_RETRIES` defaults to one retry per upload or download.

For QC studies, set `BOLTR_EVAL_RAW_SAMPLES=1` when submitting. Each ranked sample gets its original PDB and QC report in the record's `diagnostics/raw/` directory. The record's `*_native_predict_debug.json` links those files to the sample index, confidence rank, pre- and post-relaxation QC, and maximum atom displacement in ångströms. The raw coordinates are evidence for scoring and are retained even when QC rejects every sample.

## Build the worker on Runpod

```sh
bash scripts/bootstrap_worker.sh
```

The browser demo and its HTTP API were retired. Worker and CUDA status are available through `boltr doctor --remote --json`. The terminal validates input during submission, prints the job ID, streams progress and retrieves the completed output. Use `boltr fetch` for a later download. [Archived browser demo](https://github.com/SampleBias/Boltr/blob/ec8e5361c08da51908965df79b1b1aeb6c55a31c/boltr-web/README.md)

Successful protein predictions include both mmCIF and PDB coordinates, confidence and QC reports. On rejection, the worker returns a failure status and retains diagnostics.

## Smoke tests

```bash
cargo test --locked -p boltr-io -p boltr-cli
# On the CUDA worker
BOLTR_TEST_DEVICE=cuda bash scripts/cargo-tch test --locked -p boltr-backend-tch --features tch-backend --lib
```

## Repository layout (accurate)

```
Boltr/
├── boltr-cli/           # boltr binary: download, predict, doctor, msa-to-npz, tokens-to-npz
├── boltr-io/            # YAML, featurizer, collate, writers (no LibTorch)
├── boltr-backend-tch/   # Boltz2Model, tch (optional feature)
├── boltz-reference/     # Vendored Boltz *model* Python (trimmed; see README there)
├── scripts/             # Export + golden helpers (see scripts/README.md)
├── docs/                # TENSOR_CONTRACT, NUMERICAL_TOLERANCES, PYTHON_REMOVAL, …
├── README.md            # Overview + high-level checklist
├── TODO.md              # Detailed checklist
└── DEVELOPMENT.md       # LibTorch matrix
```

## Reference code

- **Boltz upstream:** https://github.com/jwohlwend/boltz  
- **Vendored in Boltr:** `boltz-reference/src/boltz/model/` — **Boltz2** model sources for parity; **not** a full `boltz` install (no `boltz.data` package in this tree). See [`docs/PYTHON_REMOVAL.md`](docs/PYTHON_REMOVAL.md).

## Resources

- Rust: https://doc.rust-lang.org/book/  
- tch-rs: https://github.com/LaurentMazare/tch-rs  
- Boltz upstream: https://github.com/jwohlwend/boltz  
