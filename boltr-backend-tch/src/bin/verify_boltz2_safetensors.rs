//! Non-mutating CPU checkpoint audit: names, shapes, dtypes and verified aliases.
//!
//! Prefer `--hparams` for a strict checkpoint-configured graph. Manual dimensions
//! are legacy smoke diagnostics, not a production architecture certificate.
//! Exit code 1 for missing/incompatible tensors, or unexpected tensors in strict mode.
//! This diagnostic does not verify the export manifest; production prediction does.

use std::path::PathBuf;

use boltr_backend_tch::partition_safetensors_keys_for_inference;
use boltr_backend_tch::Boltz2Model;
use tch::Device;

fn usage() -> ! {
    eprintln!(
        "\
Usage: verify_boltz2_safetensors [OPTIONS] <PATH.safetensors>

Options:
  --hparams PATH       construct the validated graph from this hparams JSON (strict audit)
  --json               print machine-readable audit to stdout
  --token-s N           sequence width (default 384)
  --token-z N           pair width (default 128)
  --blocks N            pairformer depth (default 4)
  --bond-type-feature   match checkpoints with bond_type_feature=true
  --partition           print inference vs other key counts (see BOLTZ2_INFERENCE_TOP_LEVEL_KEYS)
  --reject-unused-file-keys   exit 1 if the file has tensors not mapped into this VarStore (strict load)
"
    );
    std::process::exit(2);
}

fn main() {
    tch::maybe_init_cuda();
    let mut token_s = 384_i64;
    let mut token_z = 128_i64;
    let mut blocks: Option<i64> = None;
    let mut bond_type = false;
    let mut partition = false;
    let mut reject_unused = false;
    let mut hparams: Option<PathBuf> = None;
    let mut json = false;
    let mut manual_graph = false;
    let mut path: Option<PathBuf> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        if matches!(
            args[i].as_str(),
            "--token-s" | "--token-z" | "--blocks" | "--bond-type-feature"
        ) {
            manual_graph = true;
        }
        match args[i].as_str() {
            "--hparams" => {
                i += 1;
                hparams = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
                i += 1;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--token-s" => {
                i += 1;
                token_s = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
                i += 1;
            }
            "--token-z" => {
                i += 1;
                token_z = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
                i += 1;
            }
            "--blocks" => {
                i += 1;
                let b: i64 = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
                blocks = Some(b);
                i += 1;
            }
            "--bond-type-feature" => {
                bond_type = true;
                i += 1;
            }
            "--partition" => {
                partition = true;
                i += 1;
            }
            "--reject-unused-file-keys" => {
                reject_unused = true;
                i += 1;
            }
            s if s.starts_with('-') => {
                eprintln!("unknown flag: {s}");
                usage();
            }
            _ => {
                if path.is_some() {
                    usage();
                }
                path = Some(PathBuf::from(&args[i]));
                i += 1;
            }
        }
    }

    let path = path.unwrap_or_else(|| usage());
    if !path.is_file() {
        eprintln!("not a file: {}", path.display());
        std::process::exit(2);
    }

    let model = if let Some(hp) = hparams {
        if manual_graph {
            eprintln!("--hparams cannot be combined with manual graph overrides");
            std::process::exit(2);
        }
        reject_unused = true;
        eprintln!("Explicit hparams audit: this diagnostic does not verify export manifest hashes. Production boltr predict does.");
        let result = std::fs::read(&hp)
            .map_err(anyhow::Error::from)
            .and_then(|b| Boltz2Model::from_hparams_json(Device::Cpu, &b));
        match result {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{e:#}");
                std::process::exit(1);
            }
        }
    } else if bond_type {
        Boltz2Model::with_options_bonds(Device::Cpu, token_s, token_z, blocks, true)
    } else {
        Boltz2Model::with_options(Device::Cpu, token_s, token_z, blocks)
    };

    let report = match boltr_backend_tch::checkpoint::audit_safetensors(&path, model.var_store()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e:#}");
            std::process::exit(1);
        }
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    }
    let missing = &report.missing;
    let extra = &report.unexpected;

    if partition {
        let names = match boltr_backend_tch::list_safetensor_names(path.as_path()) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("{e:#}");
                std::process::exit(1);
            }
        };
        let (infer, other) = partition_safetensors_keys_for_inference(&names);
        eprintln!(
            "Partition: {} inference-related keys, {} other keys (confidence/affinity/…)",
            infer.len(),
            other.len()
        );
        eprintln!(
            "Inference top-level prefixes: {:?}",
            boltr_backend_tch::BOLTZ2_INFERENCE_TOP_LEVEL_KEYS
        );
    }

    let n_vs = model.var_store().variables().len();
    eprintln!("VarStore parameters: {n_vs}");
    eprintln!("Missing in file ({}):", missing.len());
    for k in missing.iter().take(50) {
        eprintln!("  {k}");
    }
    if missing.len() > 50 {
        eprintln!("  ... and {} more", missing.len() - 50);
    }
    eprintln!("Unused file keys ({}):", extra.len());
    for k in extra.iter().take(20) {
        eprintln!("  {k}");
    }
    if extra.len() > 20 {
        eprintln!("  ... and {} more", extra.len() - 20);
    }

    if let Err(e) = report.ensure_compatible(reject_unused) {
        eprintln!("FAIL: {e:#}");
        std::process::exit(1);
    }
    eprintln!("OK: checkpoint names, shapes and dtypes match; {} aliases verified. This is not numerical or scientific parity.", report.verified_aliases.len());
}
