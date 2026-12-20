//! `boltr` CLI — Rust-native Boltz2 inference.
//!
//! Commands: `predict`, `download`, `doctor`, `eval`, `msa-to-npz`, `tokens-to-npz`,
//! `preprocess` (Boltz Tier 1 or native Tier 2 bundle next to YAML).
//!
//! The `predict` command mirrors the upstream `boltz predict` interface and output layout
//! ([boltz-reference/docs/prediction.md](../../boltz-reference/docs/prediction.md)).

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser};
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

#[cfg(any(feature = "tch", test))]
mod checkpoint_bundle;
mod doctor;
mod remote;

#[cfg(feature = "tch")]
mod collate_predict_bridge;
#[cfg(feature = "tch")]
mod predict_tch;

mod device_resolve;
mod gpu_mem;
#[cfg(any(feature = "tch", test))]
mod prediction_output;
mod preprocess_cmd;

// ---------------------------------------------------------------------------
// CLI definition
// ---------------------------------------------------------------------------

/// Boltz model / asset cache directory resolution.
///
/// Priority: `--cache-dir` flag > `BOLTZ_CACHE` env var > XDG default (`~/.cache/boltr`).
fn resolve_cache_dir(cli_cache: Option<&Path>) -> PathBuf {
    if let Some(p) = cli_cache {
        return p.to_path_buf();
    }
    if let Ok(p) = std::env::var("BOLTZ_CACHE") {
        return PathBuf::from(p);
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("boltr")
}

/// Output format for predicted structures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
pub enum OutputFormat {
    /// mmCIF format (default, matches Boltz upstream).
    Mmcif,
    /// PDB format.
    Pdb,
    /// Write both `.pdb` and `.cif` for the same model.
    Both,
}

impl std::fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OutputFormat::Mmcif => write!(f, "mmcif"),
            OutputFormat::Pdb => write!(f, "pdb"),
            OutputFormat::Both => write!(f, "both"),
        }
    }
}

impl Default for OutputFormat {
    fn default() -> Self {
        OutputFormat::Mmcif
    }
}

/// Optional preprocess before `predict` when the bundle beside the YAML is missing or incomplete.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
enum PreprocessCli {
    /// Do not generate a preprocess bundle.
    Off,
    /// Prefer Rust native bundle for protein-only YAML; else try upstream Boltz if on `PATH`.
    #[default]
    Auto,
    /// Prepare native inference inputs with upstream Boltz in a staging directory.
    Boltz,
    /// Quality-focused mode: force upstream Boltz preprocess and never use native placeholder geometry.
    HighFidelity,
    /// Rust-only protein-only bundle (placeholder coordinates); see `docs/PREPROCESS_NATIVE.md`.
    Native,
}

#[derive(Parser, Debug)]
#[command(name = "boltr")]
#[command(before_help = include_str!("cli_banner.txt"))]
#[command(before_long_help = include_str!("cli_banner.txt"))]
#[command(about = "Boltr — Rust-native Boltz2 structure prediction", long_about = None)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Verbosity level (-v, -vv, -qqq, etc.).
    #[command(flatten)]
    verbose: clap_verbosity_flag::Verbosity,
}

#[derive(Parser, Debug)]
enum Commands {
    /// Submit YAML, FASTA, or an input directory to the configured Runpod worker.
    Predict(PredictOptions),

    /// Download model weights and static assets.
    Download {
        /// Model version: `boltz2` or `boltz1`.
        #[arg(long, default_value = "boltz2")]
        version: String,

        /// Cache directory (default: `BOLTZ_CACHE` env or `~/.cache/boltr`).
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// The structure profile stages the Boltz2 confidence checkpoint and chemistry archive.
        #[arg(long, default_value = "full", value_parser = ["structure", "full"])]
        profile: String,

        /// Require a verified Safetensors export for each selected Boltz2 checkpoint.
        #[arg(long)]
        require_export: bool,
    },

    /// Retrieve a finished remote job into a new or empty output directory.
    Fetch {
        job: String,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Inspect the current binary or the configured Runpod worker.
    Doctor {
        /// Verify GPU inference readiness over SSH.
        #[arg(long)]
        remote: bool,
        /// Print machine-readable runtime status.
        #[arg(long)]
        json: bool,
        /// Fail unless this device can run native inference (cpu, cuda, or cuda:N).
        #[arg(long)]
        require_device: Option<String>,
    },

    /// Benchmark the experimental panel on the CUDA worker, or rescore saved predictions.
    Eval {
        /// New directory for the report, predictions, and process logs.
        output: PathBuf,
        /// Structure checkpoint bound to this run (.safetensors for native, .ckpt for Boltz).
        #[arg(
            long,
            required_unless_present = "score_existing",
            conflicts_with = "score_existing"
        )]
        checkpoint: Option<PathBuf>,
        /// Recompute scores from a saved panel run without running a predictor.
        #[arg(long)]
        score_existing: bool,
        /// One sample with 1 recycle / 12 steps (smoke) or 3 recycles / 200 steps.
        #[arg(long, value_parser = ["smoke", "production"], default_value = "smoke")]
        profile: String,
        /// Native predictor or the upstream Boltz comparison.
        #[arg(long, value_parser = ["native", "boltz"], default_value = "native")]
        engine: String,
        /// Upstream Boltz executable for --engine boltz.
        #[arg(long, default_value = "boltz")]
        bolt_command: PathBuf,
        /// Validated CCD JSON for the native predictor.
        #[arg(long)]
        extra_mols_dir: Option<PathBuf>,
        /// Model asset cache used by the selected predictor.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },

    /// Convert an MSA file (`.a3m`, `.a3m.gz`, or Boltz `.csv`) to a Boltz `MSA` `.npz`.
    MsaToNpz {
        /// Input path (format from extension: a3m / a3m.gz / csv).
        input: PathBuf,

        /// Output `.npz` path (default: same directory, base name + `.npz`).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Maximum number of sequences (after dedup), like Boltz preprocess.
        #[arg(long)]
        max_seqs: Option<usize>,
    },

    /// Tokenize `StructureV2` and write columnar token `.npz`.
    TokensToNpz {
        /// Boltz preprocess `StructureV2` `.npz`; mutually exclusive with DEMO.
        #[arg(short = 'i', long = "structure-npz")]
        structure_npz: Option<PathBuf>,

        /// Output token `.npz` path.
        #[arg(short, long)]
        output: PathBuf,

        /// Demo structure when `--structure-npz` is omitted (`ala` = single ALA).
        demo: Option<String>,

        /// Set `affinity_mask` for tokens on chains with this `asym_id`.
        #[arg(long)]
        affinity_asym_id: Option<i32>,
    },

    /// Generate Boltz-style preprocess bundle (`manifest.json` + `.npz`) next to a YAML file.
    Preprocess {
        /// Input `.yaml` / `.yml` (same directory receives the bundle).
        input: PathBuf,

        /// `boltz`: Tier 1 subprocess to upstream Boltz. `native`: Tier 2 Rust-only (proteins only).
        #[arg(long, value_enum, default_value_t = PreprocessBundleMode::Boltz)]
        mode: PreprocessBundleMode,

        /// Boltz executable when `mode=boltz`.
        #[arg(long, default_value = "boltz")]
        bolt_command: String,

        /// Staging directory for Boltz output (default: ephemeral temp dir).
        #[arg(long)]
        staging: Option<PathBuf>,

        /// Keep staging directory after success.
        #[arg(long, default_value_t = false)]
        keep_staging: bool,

        /// Symlink preprocess files instead of copying.
        #[arg(long, default_value_t = false)]
        symlink: bool,

        /// Forward `--use_msa_server` to Boltz when `mode=boltz`.
        #[arg(long, default_value_t = false)]
        use_msa_server: bool,

        /// Extra args for `boltz predict`.
        #[arg(long = "bolt-arg")]
        bolt_arg: Vec<String>,

        /// `CUDA_VISIBLE_DEVICES` for the Boltz subprocess only (e.g. `1`). Env: `BOLTR_BOLTZ_CUDA_VISIBLE_DEVICES`.
        #[arg(long)]
        cuda_visible_devices: Option<String>,

        /// Record id for `mode=native` (`manifest.records[0].id`).
        #[arg(long)]
        record_id: Option<String>,

        /// Max MSA sequences when parsing `.a3m` for `mode=native`.
        #[arg(long)]
        max_msa_seqs: Option<usize>,
    },
}

#[derive(clap::Args, Clone, Debug)]
struct PredictOptions {
    /// Input path: a `.yaml`/`.fasta` file, or a directory (processes all `.yaml`/`.fasta` inside).
    input: String,

    /// Output directory (default: `./output`).
    #[arg(short, long, default_value = "./output")]
    output: String,

    /// Device: auto, gpu, cuda, cuda:N (or cpu with --local). Remote jobs require Runpod CUDA.
    #[arg(long, default_value = "auto")]
    device: String,

    /// Run prediction locally on this machine (--device auto/cuda/cuda:N/gpu/cpu) instead of dispatching to a Runpod worker (env: BOLTR_LOCAL=1).
    #[arg(long, default_value_t = false)]
    local: bool,

    /// Model / asset cache directory.
    /// Falls back to `BOLTZ_CACHE` env var, then `~/.cache/boltr`.
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    // ---- Boltz-compatible flags ----
    /// Use MSA server for sequence alignment (ColabFold-compatible API).
    #[arg(long)]
    use_msa_server: bool,

    /// MSA server base URL.
    #[arg(long, default_value = "https://api.colabfold.com")]
    msa_server_url: String,

    /// MSA pairing strategy (greedy | complete).
    #[arg(long, default_value = "greedy")]
    msa_pairing_strategy: String,

    /// Affinity prediction (expects `pre_affinity_*.npz` layout when preprocessing exists).
    #[arg(long)]
    affinity: bool,

    /// Apply inference-time physical potentials / steering.
    #[arg(long)]
    use_potentials: bool,

    /// Override trunk recycling iterations (Boltz CLI default: 3).
    /// Omit to use YAML `predict_args` / checkpoint hparams / defaults.
    #[arg(long)]
    recycling_steps: Option<i64>,

    /// LibTorch random seed for reproducible native model sampling.
    #[arg(long)]
    seed: Option<i64>,

    /// Diffusion sampler steps (Boltz CLI default: 200).
    #[arg(long)]
    sampling_steps: Option<i64>,

    /// Number of structure samples per prediction (multiplicity).
    #[arg(long)]
    diffusion_samples: Option<i64>,

    /// Max parallel diffusion samples (steering / potentials path).
    #[arg(long)]
    max_parallel_samples: Option<i64>,

    /// Quality extras: `diffusion_samples=2`, `max_parallel_samples=1`, and high-fidelity Boltz
    /// preprocess when `--preprocess auto`. Recycling 3 / sampling 200 are already the defaults.
    #[arg(long)]
    quality_preset: bool,

    /// Boltz2 diffusion step scale (temperature). Default 1.5.
    #[arg(long, default_value_t = 1.5)]
    step_scale: f64,

    /// Output structure format (`both` writes PDB and mmCIF).
    #[arg(long, value_enum, default_value_t = OutputFormat::Mmcif)]
    output_format: OutputFormat,

    /// Override Boltz experimental-method conditioning (for example, "electron microscopy").
    #[arg(long)]
    method: Option<String>,

    /// Max MSA sequences per chain (Boltz `--max_msa_seqs`).
    #[arg(long, default_value_t = 8192)]
    max_msa_seqs: usize,

    /// Record-level default for number of samples when `--diffusion-samples` is omitted.
    #[arg(long)]
    num_samples: Option<usize>,

    /// Custom structure confidence checkpoint path (`.ckpt` or `.safetensors`).
    #[arg(long)]
    checkpoint: Option<PathBuf>,

    /// Compute precision policy: `fp32` (default, bit-exact replay), `bf16-trunk` (BF16 trunk + FP32 diffusion/confidence), or `bf16` (BF16 trunk + denoiser + confidence stack, FP32 sampler/heads).
    #[arg(long, default_value = "fp32")]
    precision: String,

    /// Enable fused SDPA attention and batched-GEMM triangle fast paths.
    #[arg(long, alias = "use-sdpa", default_value_t = false)]
    fast_kernels: bool,

    /// Force full SHA-256 re-hashing of the checkpoint file instead of reusing a matching file-identity receipt.
    #[arg(long, default_value_t = false)]
    verify_checkpoint: bool,

    /// Geometry QC export policy: `advisory` (default; export unmodified confidence-matched coordinates with full QC diagnostics, rejecting only non-finite/catastrophic coords), `relax` (relax failed samples while preserving output), or `strict` (hard-gate rejection on any QC warning).
    #[arg(long, default_value = "advisory")]
    qc_policy: String,

    /// Custom affinity checkpoint path.
    #[arg(long)]
    affinity_checkpoint: Option<PathBuf>,

    /// Apply molecular weight correction to affinity prediction.
    #[arg(long)]
    affinity_mw_correction: bool,

    /// Sampling steps for affinity diffusion.
    #[arg(long)]
    sampling_steps_affinity: Option<i64>,

    /// Diffusion samples for affinity prediction.
    #[arg(long)]
    diffusion_samples_affinity: Option<i64>,

    /// Number of preprocessing threads (default: num_cpus).
    #[arg(long)]
    preprocessing_threads: Option<usize>,

    /// Re-run prediction even if output already exists (Boltz `--override`).
    #[arg(long)]
    r#override: bool,

    /// Save full PAE matrix as `.npz`.
    #[arg(long)]
    write_full_pae: bool,

    /// Save full PDE matrix as `.npz`.
    #[arg(long)]
    write_full_pde: bool,

    /// Only run trunk/weight smoke test (`predict_step_trunk`); skip diffusion + writers.
    #[arg(long)]
    spike_only: bool,

    /// When the preprocess bundle beside the YAML is missing or incomplete, generate it first (recommended for structure output).
    #[arg(long, value_enum, default_value_t = PreprocessCli::Auto)]
    preprocess: PreprocessCli,

    /// Upstream Boltz executable for `--preprocess boltz` / `--preprocess auto` fallback.
    #[arg(long, default_value = "boltz")]
    bolt_command: String,

    /// Staging directory for `--preprocess boltz` (default: temp dir under `std::env::temp_dir()`).
    #[arg(long)]
    preprocess_staging: Option<PathBuf>,

    /// Keep Boltz staging directory after `--preprocess boltz`.
    #[arg(long, default_value_t = false)]
    preprocess_keep_staging: bool,

    /// Symlink instead of copy when materializing preprocess files next to the YAML.
    #[arg(long, default_value_t = false)]
    preprocess_symlink: bool,

    /// Upstream Boltz options for input preparation (repeat for multiple arguments).
    #[arg(long = "preprocess-bolt-arg")]
    preprocess_bolt_arg: Vec<String>,

    /// Record id for `--preprocess native` (`manifest.records[0].id`); default: YAML stem.
    #[arg(long)]
    preprocess_record_id: Option<String>,

    /// Directory of CCD `*.json` files for ligand/extra residue chemistry (passed to `load_input` as `extra_mols_dir`).
    #[arg(long)]
    extra_mols_dir: Option<PathBuf>,

    /// Directory containing `{record_id}.npz` residue constraint files (Boltz preprocess layout).
    #[arg(long)]
    constraints_dir: Option<PathBuf>,

    /// When set, look beside the YAML for `mols`/`extra_mols` and `constraints` if the corresponding `--*-dir` flag is omitted.
    #[arg(long, default_value_t = false)]
    preprocess_auto_extras: bool,

    /// Ensemble reference indices for atom featurization: `single` (index 0) or `multi` (up to 5 conformers).
    #[arg(long, value_enum, default_value_t = EnsembleRefCli::Single)]
    ensemble_ref: EnsembleRefCli,

    /// `CUDA_VISIBLE_DEVICES` for the Boltz preprocess subprocess only (e.g. `1` so Boltz uses another GPU than LibTorch `cuda:0`). Overrides `BOLTR_BOLTZ_CUDA_VISIBLE_DEVICES`.
    #[arg(long)]
    preprocess_cuda_visible_devices: Option<String>,

    /// Force upstream Boltz `--accelerator cpu` when LibTorch uses CUDA (OOM fallback). Env: `BOLTR_PREPROCESS_BOLTZ_CPU=1`. With `--device auto` on a single visible GPU, Boltz defaults to CPU unless `BOLTR_AUTO_PREPROCESS_BOLTZ_CPU=0`.
    #[arg(long, default_value_t = false)]
    preprocess_boltz_cpu: bool,

    /// With `--device auto` on a single visible GPU, allow Boltz preprocess to use GPU (faster; higher peak VRAM vs LibTorch). Env: `BOLTR_AUTO_BOLTZ_GPU=1`.
    #[arg(long, default_value_t = false)]
    preprocess_auto_boltz_gpu: bool,

    /// Deprecated compatibility option: ignored with a warning. A new process cannot clear another process's CUDA allocator.
    #[arg(long, default_value_t = false)]
    preprocess_post_boltz_empty_cache: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
enum PreprocessBundleMode {
    #[default]
    Boltz,
    Native,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
enum EnsembleRefCli {
    /// Single ensemble index `0` (default; checkpoint-safe).
    #[default]
    Single,
    /// Multiple conformers (bounded by structure; experimental).
    Multi,
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> std::process::ExitCode {
    match run_cli().await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error:#}");
            std::process::ExitCode::from(
                error
                    .downcast_ref::<remote::WorkerExit>()
                    .map_or(1, |e| e.0),
            )
        }
    }
}

async fn run_cli() -> Result<()> {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches)?;

    // --- tracing setup ---
    let level = match cli.verbose.log_level_filter() {
        clap_verbosity_flag::log::LevelFilter::Off => tracing::Level::ERROR,
        clap_verbosity_flag::log::LevelFilter::Error => tracing::Level::ERROR,
        clap_verbosity_flag::log::LevelFilter::Warn => tracing::Level::WARN,
        clap_verbosity_flag::log::LevelFilter::Info => tracing::Level::INFO,
        clap_verbosity_flag::log::LevelFilter::Debug => tracing::Level::DEBUG,
        clap_verbosity_flag::log::LevelFilter::Trace => tracing::Level::TRACE,
    };
    let filter = EnvFilter::builder()
        .with_default_directive(level.into())
        .from_env_lossy();
    tracing_subscriber::registry()
        .with(fmt::layer().with_filter(filter))
        .init();

    tracing::info!("boltr starting");

    match cli.command {
        // =======================================================================
        // predict
        // =======================================================================
        Commands::Predict(options) => {
            options.validate()?;
            let requested =
                std::env::var("BOLTR_DEVICE").unwrap_or_else(|_| options.device.clone());
            let auto_requested = requested.trim().eq_ignore_ascii_case("auto");
            let run_local = options.local || std::env::var("BOLTR_LOCAL").as_deref() == Ok("1");
            if run_local {
                let (device, _) = device_resolve::resolve_predict_device(&requested)?;
                #[cfg(feature = "tch")]
                return predict_entry(options, device, auto_requested).await;
                #[cfg(not(feature = "tch"))]
                {
                    let _ = (device, auto_requested);
                    bail!("local prediction (--local) requires a binary built with --features tch");
                }
            }
            let device = remote::cuda_device(&requested)?;
            if remote::running_on_worker() {
                #[cfg(feature = "tch")]
                return predict_entry(
                    options,
                    device,
                    auto_requested
                        || std::env::var("BOLTR_RUNPOD_AUTO_DEVICE").as_deref() == Ok("1"),
                )
                .await;
                #[cfg(not(feature = "tch"))]
                bail!("this Runpod worker binary was built without --features tch");
            }
            let predict = matches
                .subcommand_matches("predict")
                .context("missing predict arguments")?;
            return remote::submit(predict, &options, &device, auto_requested).await;
        }

        // =======================================================================
        // download
        // =======================================================================
        Commands::Download {
            version,
            cache_dir,
            profile,
            require_export,
        } => {
            use boltr_io::download::{download_model_assets_for_profile, ModelAssetProfile};
            let cache = resolve_cache_dir(cache_dir.as_deref());
            let selected = if profile == "structure" {
                ModelAssetProfile::Structure
            } else {
                ModelAssetProfile::Full
            };
            let boltz2 = version.eq_ignore_ascii_case("boltz2") || version == "2";
            if require_export && !boltz2 {
                bail!("--require-export requires Boltz2");
            }
            let assets = download_model_assets_for_profile(&version, &cache, selected).await?;
            for asset in assets {
                tracing::info!(path = %asset.path.display(), sha256 = asset.sha256, "verified asset");
                if boltz2 && asset.path.extension().is_some_and(|ext| ext == "ckpt") {
                    if let Err(error) = export_downloaded_checkpoint(&asset.path, asset.sha256) {
                        if require_export {
                            return Err(error);
                        }
                        tracing::warn!(%error, "checkpoint downloaded; safetensors export incomplete");
                    }
                }
            }
        }

        Commands::Fetch { job, output } => remote::fetch(&job, &output).await?,

        Commands::Doctor {
            remote,
            json,
            require_device,
        } => {
            if remote {
                remote::doctor(json, require_device.as_deref()).await?;
            } else {
                doctor::run(json, require_device.as_deref())?;
            }
        }

        // =======================================================================
        // eval
        // =======================================================================
        Commands::Eval {
            output,
            checkpoint,
            score_existing,
            profile,
            engine,
            bolt_command,
            extra_mols_dir,
            cache_dir,
        } => {
            let predictor = if score_existing || engine == "native" {
                std::env::current_exe()?
            } else {
                which::which(bolt_command).context("locate upstream boltz executable")?
            };
            let config = serde_json::json!({
                "engine": engine, "output": output, "checkpoint": checkpoint, "score_existing": score_existing,
                "predictor": predictor, "extra_mols_dir": extra_mols_dir, "cache_dir": cache_dir,
                "profile": profile,
            });
            let status = std::process::Command::new("python3")
                .args([
                    "-c",
                    include_str!("accuracy_panel.py"),
                    &config.to_string(),
                    include_str!("../fixtures/accuracy_panel.json"),
                ])
                .status()
                .context("start accuracy evaluation with Python 3")?;
            anyhow::ensure!(
                status.success(),
                "accuracy panel failed; see the report and case logs"
            );
        }

        // =======================================================================
        // msa-to-npz
        // =======================================================================
        Commands::MsaToNpz {
            input,
            output,
            max_seqs,
        } => {
            run_msa_to_npz(&input, output.as_deref(), max_seqs)?;
        }

        // =======================================================================
        // tokens-to-npz
        // =======================================================================
        Commands::TokensToNpz {
            structure_npz,
            output,
            demo,
            affinity_asym_id,
        } => {
            run_tokens_to_npz(
                structure_npz.as_deref(),
                demo.as_deref(),
                &output,
                affinity_asym_id,
            )?;
        }

        Commands::Preprocess {
            input,
            mode,
            bolt_command,
            staging,
            keep_staging,
            symlink,
            use_msa_server,
            bolt_arg,
            cuda_visible_devices,
            record_id,
            max_msa_seqs,
        } => match mode {
            PreprocessBundleMode::Boltz => {
                let vis = preprocess_cmd::resolve_preprocess_cuda_visible_devices(
                    cuda_visible_devices.as_deref(),
                );
                let child = preprocess_cmd::BoltzChildEnv {
                    cuda_visible_devices: vis,
                    pytorch_cuda_alloc_conf: preprocess_cmd::resolve_boltz_pytorch_alloc_conf(true),
                    preprocess_threads: preprocess_cmd::resolve_preprocess_threads(),
                    matmul_precision: preprocess_cmd::resolve_boltz_matmul_precision(),
                };
                preprocess_cmd::run_boltz_preprocess(
                    &input,
                    &bolt_command,
                    staging,
                    use_msa_server,
                    &bolt_arg,
                    symlink,
                    keep_staging,
                    &child,
                    if remote::running_on_worker() {
                        preprocess_cmd::BoltzPreprocessMode::ReferencePrediction
                    } else {
                        preprocess_cmd::BoltzPreprocessMode::FeaturesOnly
                    },
                )?;
            }
            PreprocessBundleMode::Native => preprocess_cmd::run_native_preprocess(
                &input,
                record_id.as_deref(),
                max_msa_seqs,
                None,
            )?,
        },
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// predict flow
// ---------------------------------------------------------------------------

/// True if `cmd` is an existing file path, or resolves via [`which::which`].
#[cfg(feature = "tch")]
fn command_is_runnable(cmd: &str) -> bool {
    let p = Path::new(cmd);
    if p.is_absolute() || cmd.contains('/') {
        return p.is_file();
    }
    which::which(cmd).is_ok()
}

/// Forward a Boltr input setting unless the user supplied the corresponding upstream option.
#[cfg(feature = "tch")]
fn upstream_default_arg(args: &mut Vec<String>, name: &str, value: String) {
    if !args.iter().any(|arg| arg.split('=').next() == Some(name)) {
        args.push(name.to_string());
        args.push(value);
    }
}

impl PredictOptions {
    fn validate(&self) -> Result<()> {
        if let Some(method) = &self.method {
            if boltr_io::boltz_const::known_method_type_id(method).is_none() {
                bail!("unrecognized Boltz method {method:?}");
            }
        }
        if !matches!(
            self.precision.trim().to_ascii_lowercase().as_str(),
            "fp32"
                | "f32"
                | "float32"
                | "bf16-trunk"
                | "bf16_trunk"
                | "mixed"
                | "bf16"
                | "bfloat16"
        ) {
            bail!(
                "unsupported precision {:?}; expected one of: fp32, bf16-trunk, bf16",
                self.precision
            );
        }
        if !matches!(
            self.qc_policy.trim().to_ascii_lowercase().as_str(),
            "advisory" | "warn" | "relax" | "strict"
        ) {
            bail!(
                "unsupported qc-policy {:?}; expected one of: advisory, relax, strict",
                self.qc_policy
            );
        }
        if self.num_samples == Some(0)
            || self.max_msa_seqs == 0
            || self.diffusion_samples.is_some_and(|n| n < 1)
            || self.max_parallel_samples.is_some_and(|n| n < 1)
            || self.recycling_steps.is_some_and(|n| n < 0)
            || self.sampling_steps.is_some_and(|n| n < 2)
            || !self.step_scale.is_finite()
            || self.step_scale <= 0.0
        {
            bail!("invalid prediction settings: sample/MSA caps must be positive, steps >= 2, recycles >= 0, and step scale finite and positive");
        }
        Ok(())
    }

    fn validate_capabilities(&self, input: &boltr_io::BoltzInput) -> Result<()> {
        if self.affinity || input.affinity_binder().is_some() {
            bail!("native affinity prediction is not supported by this worker");
        }
        Ok(())
    }
}

/// Run every record of a local batch, then fail with all record errors so one rejected
/// input does not prevent the remaining inputs from being predicted.
#[cfg(feature = "tch")]
async fn run_batch_records<T, F, Fut>(records: Vec<(String, T)>, mut run: F) -> Result<()>
where
    F: FnMut(String, T) -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    let total = records.len();
    let mut failed = Vec::new();
    for (stem, record) in records {
        if let Err(err) = run(stem.clone(), record).await {
            tracing::error!(record = %stem, error = %format!("{err:#}"), "record failed; continuing with the remaining records");
            failed.push(format!("{stem}: {err:#}"));
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        bail!(
            "{} of {total} records failed:\n{}",
            failed.len(),
            failed.join("\n")
        )
    }
}

#[cfg(feature = "tch")]
async fn predict_entry(
    mut options: PredictOptions,
    device_in: String,
    auto_requested: bool,
) -> Result<()> {
    let input_path = Path::new(&options.input);
    if input_path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(input_path)?
            .collect::<std::io::Result<Vec<_>>>()?
            .into_iter()
            .map(|e| e.path())
            .filter(|p| p.is_file() && remote::input_type(p).is_some())
            .collect();
        files.sort();
        anyhow::ensure!(
            !files.is_empty(),
            "input directory has no YAML or FASTA records: {}",
            input_path.display()
        );
        let stage_dir = tempfile::tempdir().context("create local FASTA staging dir")?;
        let mut names = std::collections::BTreeSet::new();
        let mut records = Vec::with_capacity(files.len());
        for (idx, file) in files.into_iter().enumerate() {
            let is_fasta = remote::input_type(&file).unwrap_or(false);
            let stem = file
                .file_stem()
                .and_then(|s| s.to_str())
                .context("missing input record stem")?
                .to_owned();
            anyhow::ensure!(
                stem != "worker.log" && names.insert(stem.clone()),
                "reserved or duplicate output record name {stem}"
            );
            let yaml_path = if is_fasta {
                remote::stage_local_fasta(&file, &stage_dir.path().join(format!("record-{idx}")))?
            } else {
                file
            };
            let parsed = boltr_io::parse_input_path(&yaml_path)?;
            options.validate_capabilities(&parsed)?;
            records.push((stem, (yaml_path, parsed)));
        }

        let (resolved_device, _) = device_resolve::resolve_predict_device(&device_in)?;
        let preloaded = if records.len() > 1 && !options.spike_only {
            let cache = resolve_cache_dir(options.cache_dir.as_deref());
            let precision =
                boltr_backend_tch::InferencePrecision::from_cli_str(&options.precision)?;
            Some(predict_tch::LoadedPredictModel::load_with_options(
                &cache,
                options.checkpoint.as_deref(),
                &resolved_device,
                options.step_scale,
                precision,
                options.fast_kernels,
                options.verify_checkpoint,
            )?)
        } else {
            None
        };

        let out_root = PathBuf::from(&options.output);
        return run_batch_records(records, |stem, (yaml_path, parsed)| {
            let mut rec_opts = options.clone();
            rec_opts.input = yaml_path.display().to_string();
            rec_opts.output = out_root.join(stem).display().to_string();
            predict_flow_single(
                rec_opts,
                parsed,
                resolved_device.clone(),
                auto_requested,
                preloaded.as_ref(),
            )
        })
        .await;
    }

    let _fasta_stage_guard;
    if remote::input_type(input_path) == Some(true) {
        let stage_dir = tempfile::tempdir().context("create local FASTA staging dir")?;
        let staged = remote::stage_local_fasta(input_path, stage_dir.path())?;
        options.input = staged.display().to_string();
        _fasta_stage_guard = Some(stage_dir);
    } else {
        _fasta_stage_guard = None;
    }

    let parsed = boltr_io::parse_input_path(&options.input)?;
    options.validate_capabilities(&parsed)?;
    predict_flow_single(options, parsed, device_in, auto_requested, None).await
}

#[cfg(feature = "tch")]
async fn predict_flow_single(
    options: PredictOptions,
    parsed: boltr_io::BoltzInput,
    device_in: String,
    auto_requested: bool,
    preloaded_model: Option<&predict_tch::LoadedPredictModel>,
) -> Result<()> {
    let PredictOptions {
        input,
        cache_dir,
        output,
        device: _,
        local: _,
        use_msa_server,
        ref msa_server_url,
        msa_pairing_strategy,
        affinity,
        use_potentials,
        recycling_steps,
        sampling_steps,
        diffusion_samples,
        max_parallel_samples,
        quality_preset,
        seed,
        step_scale,
        output_format,
        method,
        max_msa_seqs,
        num_samples,
        ref checkpoint,
        ref precision,
        fast_kernels,
        verify_checkpoint,
        ref qc_policy,
        ref affinity_checkpoint,
        affinity_mw_correction,
        sampling_steps_affinity,
        diffusion_samples_affinity,
        preprocessing_threads,
        r#override: override_flag,
        write_full_pae,
        write_full_pde,
        spike_only,
        preprocess,
        bolt_command,
        preprocess_staging,
        preprocess_keep_staging,
        preprocess_symlink,
        mut preprocess_bolt_arg,
        preprocess_record_id,
        extra_mols_dir,
        constraints_dir,
        preprocess_auto_extras,
        ensemble_ref,
        preprocess_cuda_visible_devices,
        preprocess_boltz_cpu,
        preprocess_auto_boltz_gpu,
        preprocess_post_boltz_empty_cache,
    } = options;
    let out_dir = PathBuf::from(output);
    let cache = resolve_cache_dir(cache_dir.as_deref());
    if let Some(dir) = &cache_dir {
        upstream_default_arg(
            &mut preprocess_bolt_arg,
            "--cache",
            dir.display().to_string(),
        );
    }
    let (device, _) = device_resolve::resolve_predict_device(&device_in)?;
    let device_requested = auto_requested.then(|| String::from("auto"));
    if let Some(ref req) = device_requested {
        tracing::info!(requested = %req, resolved = %device, "device resolution");
    } else if device_in.trim() != device {
        tracing::info!(requested = %device_in, resolved = %device, "device resolution");
    } else {
        tracing::info!(device = %device, "device");
    }
    tracing::debug!(strategy = %msa_pairing_strategy, "MSA pairing strategy");
    let effective_num_samples = diffusion_samples
        .map(usize::try_from)
        .transpose()
        .context("diffusion_samples exceeds the supported range")?
        .or(num_samples)
        .unwrap_or(if quality_preset { 2 } else { 1 });

    let input_path = Path::new(&input);
    tracing::info!(
        chains = ?parsed.summary_chain_ids(),
        "parsed input YAML"
    );

    let effective_preprocess = if quality_preset && matches!(preprocess, PreprocessCli::Auto) {
        tracing::info!("--quality-preset: using high-fidelity upstream Boltz preprocess");
        PreprocessCli::HighFidelity
    } else {
        preprocess
    };

    tokio::fs::create_dir_all(&out_dir).await?;
    prediction_output::retire_completion_markers(&out_dir)?;

    // Canonical YAML parent matches preprocess writers (`canonicalize`); relative CLI paths
    // still resolve to the same `manifest.json` + `.npz` directory as the predict bridge.
    let yaml_parent = boltr_io::canonical_yaml_parent(input_path)?;
    let required_source = match effective_preprocess {
        PreprocessCli::Boltz | PreprocessCli::HighFidelity => {
            Some(boltr_io::BundleSource::Upstream)
        }
        PreprocessCli::Native => Some(boltr_io::BundleSource::Native),
        PreprocessCli::Auto | PreprocessCli::Off => None,
    };
    let manifest_missing = override_flag
        || !boltr_io::preprocess_bundle_ready_for_source(
            input_path,
            affinity,
            Some(max_msa_seqs),
            required_source,
        )?;
    let msa_under_yaml_for_native = manifest_missing
        && matches!(
            effective_preprocess,
            PreprocessCli::Native | PreprocessCli::Auto
        )
        && use_msa_server
        && boltr_io::validate_native_eligible(&parsed).is_ok();

    let predict_cuda = preprocess_cmd::predict_device_is_cuda(&device);
    let force_boltz_cpu = preprocess_cmd::resolve_force_boltz_cpu(preprocess_boltz_cpu);
    let auto_boltz_gpu_opt_out =
        preprocess_cmd::resolve_auto_boltz_gpu_opt_out(preprocess_auto_boltz_gpu);
    let auto_default_boltz_cpu = preprocess_cmd::auto_default_boltz_cpu_for_memory(
        device_requested.as_deref(),
        predict_cuda,
        auto_boltz_gpu_opt_out,
    );
    if auto_default_boltz_cpu {
        tracing::info!(
            "preprocess: Boltz subprocess --accelerator cpu (--device auto, single visible GPU; use --preprocess-auto-boltz-gpu or BOLTR_AUTO_BOLTZ_GPU=1 for GPU Boltz)"
        );
    }
    let mut bolt_preprocess_args = preprocess_cmd::bolt_preprocess_args_for_predict(
        &device,
        &preprocess_bolt_arg,
        force_boltz_cpu,
        auto_default_boltz_cpu,
    );
    upstream_default_arg(
        &mut bolt_preprocess_args,
        "--max_msa_seqs",
        max_msa_seqs.to_string(),
    );
    if use_msa_server {
        upstream_default_arg(
            &mut bolt_preprocess_args,
            "--msa_server_url",
            msa_server_url.clone(),
        );
        upstream_default_arg(
            &mut bolt_preprocess_args,
            "--msa_pairing_strategy",
            msa_pairing_strategy.clone(),
        );
    }
    if let Some(threads) = preprocessing_threads {
        upstream_default_arg(
            &mut bolt_preprocess_args,
            "--preprocessing_threads",
            threads.to_string(),
        );
    }
    let bolt_child_env = preprocess_cmd::BoltzChildEnv {
        cuda_visible_devices: preprocess_cmd::resolve_preprocess_cuda_visible_devices(
            preprocess_cuda_visible_devices.as_deref(),
        ),
        pytorch_cuda_alloc_conf: preprocess_cmd::resolve_boltz_pytorch_alloc_conf(predict_cuda),
        preprocess_threads: preprocessing_threads
            .or_else(preprocess_cmd::resolve_preprocess_threads),
        matmul_precision: preprocess_cmd::resolve_boltz_matmul_precision(),
    };

    // 3. Optional MSA server fetch
    if msa_under_yaml_for_native {
        let need = parsed.protein_sequences_for_msa();
        if !need.is_empty() {
            let proc = boltr_io::MsaProcessor::new(msa_server_url.clone());
            let seqs: Vec<String> = need.iter().map(|(_, s)| s.clone()).collect();
            tracing::info!(n = seqs.len(), "fetching MSAs from server");
            let msas = proc.fetch_msas(&seqs, true, true).await?;
            let msa_dir = if msa_under_yaml_for_native {
                yaml_parent.join("msa")
            } else {
                out_dir.join("msa")
            };
            tokio::fs::create_dir_all(&msa_dir).await?;
            for ((chain_id, _), a3m) in need.iter().zip(msas.iter()) {
                let path = msa_dir.join(format!("{chain_id}.a3m"));
                boltr_io::write_a3m(&path, a3m)?;
                tracing::info!(path = %path.display(), "wrote MSA");
            }
        }
    }

    // 3b. Optional preprocess bundle next to YAML (for `boltr predict` + `load_input` bridge)
    let mut preprocess_ran_boltz = false;
    if manifest_missing && effective_preprocess != PreprocessCli::Off {
        match effective_preprocess {
            PreprocessCli::Off => {}
            PreprocessCli::Native => {
                tracing::info!("--preprocess native: writing manifest + npz next to YAML");
                let fetched = if use_msa_server {
                    Some(yaml_parent.join("msa"))
                } else {
                    None
                };
                preprocess_cmd::run_native_preprocess(
                    input_path,
                    preprocess_record_id.as_deref(),
                    Some(max_msa_seqs),
                    fetched.as_deref(),
                )?;
            }
            PreprocessCli::Boltz | PreprocessCli::HighFidelity => {
                if preprocess == PreprocessCli::HighFidelity {
                    tracing::info!(
                        "--preprocess high-fidelity: running upstream Boltz; native placeholder preprocess is disabled"
                    );
                } else {
                    tracing::info!("--preprocess boltz: running upstream Boltz");
                }
                preprocess_ran_boltz = true;
                preprocess_cmd::run_boltz_preprocess(
                    input_path,
                    &bolt_command,
                    preprocess_staging.clone(),
                    use_msa_server,
                    &bolt_preprocess_args,
                    preprocess_symlink,
                    preprocess_keep_staging,
                    &bolt_child_env,
                    preprocess_cmd::BoltzPreprocessMode::FeaturesOnly,
                )?;
            }
            PreprocessCli::Auto => {
                let fetched = if use_msa_server {
                    Some(yaml_parent.join("msa"))
                } else {
                    None
                };
                let native_ok = boltr_io::validate_native_eligible(&parsed).is_ok()
                    && boltr_io::native_msa_is_resolved(&parsed, fetched.as_deref());
                if native_ok {
                    tracing::info!("--preprocess auto: using native protein-only bundle");
                    preprocess_cmd::run_native_preprocess(
                        input_path,
                        preprocess_record_id.as_deref(),
                        Some(max_msa_seqs),
                        fetched.as_deref(),
                    )?;
                } else if command_is_runnable(&bolt_command) {
                    if boltr_io::validate_native_eligible(&parsed).is_ok()
                        && !boltr_io::native_msa_is_resolved(&parsed, fetched.as_deref())
                    {
                        tracing::info!(
                            "--preprocess auto: skipping native preprocess (no MSA / `msa: empty`); using upstream Boltz"
                        );
                    }
                    preprocess_ran_boltz = true;
                    preprocess_cmd::run_boltz_preprocess(
                        input_path,
                        &bolt_command,
                        preprocess_staging.clone(),
                        use_msa_server,
                        &bolt_preprocess_args,
                        preprocess_symlink,
                        preprocess_keep_staging,
                        &bolt_child_env,
                        preprocess_cmd::BoltzPreprocessMode::FeaturesOnly,
                    )?;
                } else if boltr_io::validate_native_eligible(&parsed).is_ok()
                    && !boltr_io::native_msa_is_resolved(&parsed, fetched.as_deref())
                {
                    tracing::warn!(
                        "--preprocess auto: skipping native preprocess because protein chains have no MSA \
                         (set `msa: empty`, provide an .a3m path, or pass --use-msa-server); \
                         `{bolt_command}` not found for Boltz fallback"
                    );
                } else {
                    bail!(
                        "--preprocess auto: input is not eligible for native preprocess (e.g. non-empty templates/constraints, ligands, …) \
                         and `{bolt_command}` not found on PATH. Install upstream Boltz or pass --bolt-command to its executable, or use --preprocess off with an existing manifest.json beside the YAML."
                    );
                }
            }
        }
    }

    if preprocess_ran_boltz
        && predict_cuda
        && preprocess_cmd::resolve_post_boltz_empty_cache(
            preprocess_post_boltz_empty_cache,
            predict_cuda,
        )
    {
        preprocess_cmd::maybe_post_boltz_empty_cache(Some(bolt_command.as_str()))?;
    }

    let summary = boltr_io::PredictionRunSummary::from_input(
        input.as_str(),
        &parsed,
        use_msa_server,
        device.as_str(),
        device_requested.clone(),
        effective_num_samples,
        "tch backend linked; full predict pipeline available",
        affinity,
        use_potentials,
        spike_only,
        Some("boltr_predict_args.json".into()),
    );
    let summary_path = out_dir.join("boltr_run_summary.json");
    summary.write_json(&summary_path)?;
    tracing::info!(path = %summary_path.display(), "wrote run summary");

    use boltr_backend_tch::PredictArgsCliOverrides;

    let ensemble_mode = match ensemble_ref {
        EnsembleRefCli::Single => boltr_io::InferenceEnsembleMode::Single,
        EnsembleRefCli::Multi => boltr_io::InferenceEnsembleMode::Multi,
    };

    let mut effective_recycling_steps = recycling_steps;
    let mut effective_sampling_steps = sampling_steps;
    let mut effective_diffusion_samples = diffusion_samples.or(num_samples
        .map(i64::try_from)
        .transpose()
        .context("sample count exceeds the supported range")?);
    let mut effective_max_parallel_samples = max_parallel_samples;
    if quality_preset {
        let q = boltr_backend_tch::Boltz2PredictArgs::quality_preset();
        effective_recycling_steps.get_or_insert(q.recycling_steps);
        if effective_sampling_steps.is_none() {
            effective_sampling_steps = q.sampling_steps;
        }
        effective_diffusion_samples.get_or_insert(q.diffusion_samples);
        effective_max_parallel_samples.get_or_insert(q.max_parallel_samples.unwrap_or(1));
    }

    let overrides = PredictArgsCliOverrides {
        recycling_steps: effective_recycling_steps,
        sampling_steps: effective_sampling_steps,
        diffusion_samples: effective_diffusion_samples,
        max_parallel_samples: effective_max_parallel_samples,
    };

    let cached_chemistry = cache.join("canonical-chemistry");
    let extra_mols_dir =
        boltr_io::resolve_preprocess_load_dirs(&yaml_parent, extra_mols_dir.as_deref(), None, true)
            .0
            .or_else(|| cached_chemistry.is_dir().then_some(cached_chemistry));
    predict_tch::run_predict_tch_with_model(
        predict_tch::PredictTchArgs {
            input_path: input_path.to_path_buf(),
            cache,
            out_dir,
            device,
            affinity,
            use_potentials,
            quality_preset,
            seed,
            overrides,
            step_scale,
            output_format,
            method,
            max_msa_seqs,
            num_samples: effective_num_samples,
            checkpoint: checkpoint.clone(),
            precision: boltr_backend_tch::InferencePrecision::from_cli_str(precision)?,
            fast_kernels,
            verify_checkpoint,
            qc_policy: predict_tch::QcPolicy::from_cli_str(qc_policy)?,
            affinity_checkpoint: affinity_checkpoint.clone(),
            affinity_mw_correction,
            sampling_steps_affinity,
            diffusion_samples_affinity,
            preprocessing_threads,
            override_flag,
            write_full_pae,
            write_full_pde,
            spike_only,
            extra_mols_dir,
            constraints_dir,
            preprocess_auto_extras,
            ensemble_mode,
            device_requested,
            parsed: &parsed,
        },
        preloaded_model,
    )
    .await?;
    Ok(())
}

fn export_downloaded_checkpoint(source: &Path, sha256: &str) -> Result<()> {
    let python = std::env::var_os("BOLTR_EXPORT_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if Path::new(".venv/bin/python").is_file() {
                PathBuf::from(".venv/bin/python")
            } else {
                PathBuf::from("python3")
            }
        });
    let status = std::process::Command::new(&python)
        .args([
            "-c",
            include_str!("../../scripts/export_checkpoint_to_safetensors.py"),
        ])
        .arg(source)
        .arg(source.with_extension("safetensors"))
        .args(["--expected-source-sha256", sha256])
        .status()
        .with_context(|| format!("run checkpoint exporter using {}", python.display()))?;
    if !status.success() {
        bail!(
            "checkpoint export failed for {} ({status})",
            source.display()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// msa-to-npz
// ---------------------------------------------------------------------------

fn run_msa_to_npz(input: &Path, output: Option<&Path>, max_seqs: Option<usize>) -> Result<()> {
    let msa = boltr_io::a3m::parse_msa_path(input, max_seqs)
        .with_context(|| format!("read MSA from {}", input.display()))?;
    let out = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_msa_npz_path(input));
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create directory {}", parent.display()))?;
    }
    boltr_io::write_msa_npz_compressed(&out, &msa)
        .with_context(|| format!("write {}", out.display()))?;
    tracing::info!(
        in_path = %input.display(),
        out_path = %out.display(),
        n_seq = msa.sequences.len(),
        "wrote Boltz MSA npz"
    );
    Ok(())
}

fn default_msa_npz_path(input: &Path) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default();
    let base = Path::new(stem).file_stem().unwrap_or(stem);
    let parent = input.parent().unwrap_or(Path::new("."));
    parent.join(format!("{}.npz", base.to_string_lossy()))
}

// ---------------------------------------------------------------------------
// tokens-to-npz
// ---------------------------------------------------------------------------

fn run_tokens_to_npz(
    structure_npz: Option<&Path>,
    demo: Option<&str>,
    output: &Path,
    affinity_asym_id: Option<i32>,
) -> Result<()> {
    let structure = match (structure_npz, demo) {
        (Some(path), None) => boltr_io::read_structure_v2_npz_path(path)
            .with_context(|| format!("read StructureV2 npz {}", path.display()))?,
        (None, Some(d)) => match d.to_ascii_lowercase().as_str() {
            "ala" => boltr_io::structure_v2_single_ala(),
            other => anyhow::bail!("unknown demo {other:?} (supported: ala)"),
        },
        (Some(_), Some(_)) => anyhow::bail!("pass either --structure-npz or DEMO, not both"),
        (None, None) => anyhow::bail!("pass --structure-npz PATH or a DEMO (e.g. ala)"),
    };
    let (tokens, bonds) = boltr_io::tokenize_structure(&structure, affinity_asym_id);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create directory {}", parent.display()))?;
    }
    boltr_io::write_token_batch_npz_compressed(output, &tokens, &bonds)
        .with_context(|| format!("write {}", output.display()))?;
    tracing::info!(
        demo,
        out_path = %output.display(),
        n_tokens = tokens.len(),
        n_bonds = bonds.len(),
        "wrote token batch npz"
    );
    Ok(())
}

#[cfg(all(test, feature = "tch"))]
mod batch_tests {
    use super::run_batch_records;

    fn records() -> Vec<(String, u8)> {
        vec![("alpha".into(), 1), ("beta".into(), 2), ("gamma".into(), 3)]
    }

    #[tokio::test]
    async fn failed_record_does_not_skip_later_records() {
        let mut attempted = Vec::new();
        let err = run_batch_records(records(), |stem, n| {
            attempted.push(stem);
            async move {
                if n == 2 {
                    anyhow::bail!("all native samples failed geometry QC");
                }
                Ok(())
            }
        })
        .await
        .unwrap_err();

        assert_eq!(attempted, ["alpha", "beta", "gamma"]);
        let message = format!("{err:#}");
        assert!(message.contains("1 of 3 records failed"), "{message}");
        assert!(
            message.contains("beta: all native samples failed geometry QC"),
            "{message}"
        );
    }

    #[tokio::test]
    async fn all_records_succeeding_returns_ok() {
        run_batch_records(records(), |_, _| async { Ok(()) })
            .await
            .unwrap();
    }
}
