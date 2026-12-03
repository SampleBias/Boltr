use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::PredictOptions;
use anyhow::{bail, ensure, Context, Result};
use serde_yaml::Value;

fn safe_relative(path: &Path) -> bool {
    path.components().any(|c| matches!(c, Component::Normal(_)))
        && path
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

fn copy_file(source: &Path, destination: &Path) -> Result<()> {
    ensure!(source.is_file(), "missing input asset {}", source.display());
    fs::create_dir_all(destination.parent().context("asset has no parent")?)?;
    if destination.exists() {
        ensure!(
            boltr_io::sha256_file(source)? == boltr_io::sha256_file(destination)?,
            "conflicting staged asset {}",
            destination.display()
        );
    } else {
        fs::copy(source, destination).with_context(|| format!("stage {}", source.display()))?;
    }
    Ok(())
}

fn fasta_yaml(text: &str) -> Result<Value> {
    let mut records = Vec::<(String, String)>::new();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        if let Some(header) = line.strip_prefix('>') {
            let id = header
                .split_whitespace()
                .next()
                .context("empty FASTA header")?;
            records.push((id.to_owned(), String::new()));
        } else {
            let (_, sequence) = records.last_mut().context("missing FASTA header")?;
            sequence.extend(line.chars().filter(|c| !c.is_whitespace()));
        }
    }
    ensure!(!records.is_empty(), "empty FASTA");
    let mut entries = Vec::new();
    let mut chains = BTreeSet::new();
    for (header, sequence) in records {
        let parts: Vec<_> = header.split('|').collect();
        ensure!(
            (2..=3).contains(&parts.len()) && !parts[0].is_empty() && !sequence.is_empty(),
            "expected >CHAIN|TYPE[|MSA] and a sequence in FASTA"
        );
        ensure!(
            chains.insert(parts[0].to_owned()),
            "duplicate FASTA chain {}",
            parts[0]
        );
        let kind = parts[1].to_ascii_lowercase();
        let mut entity = serde_json::json!({"id":parts[0]});
        let field = match kind.as_str() {
            "protein" | "dna" | "rna" => "sequence",
            "ccd" | "smiles" => kind.as_str(),
            _ => bail!("unsupported FASTA entity type {kind}"),
        };
        if let Some(msa) = parts.get(2).filter(|s| !s.is_empty()) {
            ensure!(
                kind == "protein",
                "only protein FASTA records accept MSA references"
            );
            entity["msa"] = (*msa).into();
        }
        entity[field] = sequence.into();
        let name = if field == "sequence" {
            kind.as_str()
        } else {
            "ligand"
        };
        entries.push(serde_json::json!({(name):entity}));
    }
    Ok(serde_yaml::to_value(
        serde_json::json!({"version":1,"sequences":entries}),
    )?)
}

fn stage_dependency(
    value: &mut Value,
    parent: &Path,
    dest: &Path,
    mapping: &mut BTreeMap<PathBuf, PathBuf>,
) -> Result<bool> {
    let Some(name) = value.as_str() else {
        return Ok(false);
    };
    let path = Path::new(name);
    let source = parent.join(path);
    let target = if let Some(existing) = mapping.get(&source) {
        existing.clone()
    } else if safe_relative(path) {
        path.to_owned()
    } else {
        PathBuf::from(".boltr-assets")
            .join(mapping.len().to_string())
            .join(path.file_name().context("asset must name a file")?)
    };
    copy_file(&source, &dest.join(&target))?;
    let changed = target != path;
    if changed {
        *value = Value::String(target.to_str().context("non-UTF8 asset name")?.into())
    }
    mapping.insert(source, target);
    Ok(changed)
}

const RECEIPT: &str = ".boltr_bundle_identity.json";

fn stage_prepared(
    yaml: &Path,
    prepared: &Path,
    remote_yaml: &Path,
    paths: &BTreeMap<PathBuf, PathBuf>,
    is_off: bool,
    original_bytes: &[u8],
) -> Result<()> {
    let parent = yaml.parent().context("input parent")?;
    if !parent.join(RECEIPT).is_file() {
        return Ok(());
    }
    if let Err(err) = boltr_io::verified_bundle_record_id(yaml, parent) {
        if is_off {
            return Err(err.context("cannot transfer unverified preprocess bundle"));
        }
        return Ok(());
    }
    ensure!(
        fs::read(yaml)? == original_bytes,
        "input changed during staging"
    );
    let mut receipt: serde_json::Value =
        serde_json::from_reader(fs::File::open(parent.join(RECEIPT))?)?;
    let dest = prepared.parent().unwrap();
    for (filename, digest) in receipt["artifacts"]
        .as_object()
        .context("invalid bundle artifacts")?
    {
        let path = Path::new(filename);
        ensure!(safe_relative(path), "invalid bundle artifact path");
        let target = dest.join(path);
        copy_file(&parent.join(path), &target)?;
        ensure!(
            Some(boltr_io::sha256_file(&target)?.as_str()) == digest.as_str(),
            "bundle artifact changed during staging"
        );
    }
    let mut dependencies = serde_json::Map::new();
    for (original, digest) in receipt["dependencies"]
        .as_object()
        .context("invalid bundle dependencies")?
    {
        let rel = paths
            .get(Path::new(original))
            .context("unbound bundle dependency")?;
        ensure!(
            Some(boltr_io::sha256_file(&dest.join(rel))?.as_str()) == digest.as_str(),
            "bundle dependency changed during staging"
        );
        dependencies.insert(
            remote_yaml
                .parent()
                .unwrap()
                .join(rel)
                .display()
                .to_string(),
            digest.clone(),
        );
    }
    receipt["dependencies"] = dependencies.into();
    receipt["input_path"] = remote_yaml.display().to_string().into();
    receipt["input_sha256"] = boltr_io::sha256_file(prepared)?.into();
    fs::write(dest.join(RECEIPT), serde_json::to_vec(&receipt)?)?;
    Ok(())
}

pub(crate) fn input_type(path: &Path) -> Option<bool> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "fa" | "fasta" | "faa" | "fna" => Some(true),
        "yml" | "yaml" => Some(false),
        _ => None,
    }
}

#[cfg(feature = "tch")]
pub(crate) fn stage_local_fasta(fasta_path: &Path, stage_dir: &Path) -> Result<PathBuf> {
    let canonical = fasta_path
        .canonicalize()
        .with_context(|| format!("read FASTA input {}", fasta_path.display()))?;
    let parent = canonical.parent().context("FASTA input has no parent")?;
    let text =
        fs::read_to_string(&canonical).with_context(|| format!("read {}", canonical.display()))?;
    let mut doc = fasta_yaml(&text)?;
    if let Some(sequences) = doc["sequences"].as_sequence_mut() {
        for seq in sequences {
            if let Some(msa) = seq.get_mut("protein").and_then(|p| p.get_mut("msa")) {
                if let Some(raw) = msa.as_str() {
                    if !raw.eq_ignore_ascii_case("empty") && Path::new(raw).is_relative() {
                        let resolved = parent
                            .join(raw)
                            .canonicalize()
                            .with_context(|| format!("resolve FASTA MSA {raw}"))?;
                        *msa = Value::String(
                            resolved
                                .to_str()
                                .context("non-UTF8 FASTA MSA path")?
                                .to_owned(),
                        );
                    }
                }
            }
        }
    }
    let filename = Path::new(canonical.file_name().context("missing FASTA filename")?);
    ensure!(
        filename.file_stem().is_some_and(|s| matches!(
            Path::new(s).components().next(),
            Some(Component::Normal(_))
        )),
        "FASTA input must have a valid record stem"
    );
    fs::create_dir_all(stage_dir)?;
    let staged = stage_dir.join(filename.with_extension("yaml"));
    fs::write(&staged, serde_yaml::to_string(&doc)?)?;
    Ok(staged)
}

fn stage_yaml(
    options: &PredictOptions,
    input: &Path,
    dest: &Path,
    remote: &Path,
) -> Result<PathBuf> {
    let input = input
        .canonicalize()
        .with_context(|| format!("read input {}", input.display()))?;
    let fasta = input_type(&input).context("expected YAML or Boltz FASTA")?;
    let parent = input.parent().context("input has no parent")?;
    let bytes = fs::read(&input)?;
    let mut doc = if fasta {
        fasta_yaml(std::str::from_utf8(&bytes)?)?
    } else {
        serde_yaml::from_slice(&bytes)?
    };
    let parsed: boltr_io::BoltzInput = serde_yaml::from_value(doc.clone())?;
    ensure!(!parsed.sequences.is_empty(), "input has no sequences");
    options.validate_capabilities(&parsed)?;
    let mut changed = fasta;
    let mut mapping = BTreeMap::new();
    if let Some(sequences) = doc["sequences"].as_sequence_mut() {
        for seq in sequences {
            if let Some(msa) = seq.get_mut("protein").and_then(|p| p.get_mut("msa")) {
                if !msa
                    .as_str()
                    .is_some_and(|v| v.eq_ignore_ascii_case("empty"))
                {
                    changed |= stage_dependency(msa, parent, dest, &mut mapping)?;
                }
            }
        }
    }
    if let Some(templates) = doc.get_mut("templates").and_then(Value::as_sequence_mut) {
        for entry in templates {
            for k in ["cif", "pdb"] {
                if let Some(path) = entry.get_mut(k) {
                    changed |= stage_dependency(path, parent, dest, &mut mapping)?;
                }
            }
        }
    }
    let filename = Path::new(input.file_name().context("missing input name")?);
    ensure!(
        filename.file_stem().is_some_and(|s| matches!(
            Path::new(s).components().next(),
            Some(Component::Normal(_))
        )),
        "input must have a record name"
    );
    let filename = if fasta {
        filename.with_extension("yaml")
    } else {
        filename.to_owned()
    };
    fs::create_dir_all(dest)?;
    let prepared = dest.join(&filename);
    ensure!(!prepared.exists(), "input name collides with a sidecar");
    if changed {
        fs::write(&prepared, serde_yaml::to_string(&doc)?)?;
    } else {
        fs::write(&prepared, &bytes)?;
    }
    if !fasta {
        let off = options.preprocess == crate::PreprocessCli::Off;
        stage_prepared(
            &input,
            &prepared,
            &remote.join(&filename),
            &mapping,
            off,
            &bytes,
        )?;
    }
    if options.preprocess_auto_extras {
        for dir in ["mols", "extra_mols", "constraints", "residue_constraints"] {
            if parent.join(dir).is_dir() {
                stage_sidecars(
                    &parent.join(dir),
                    &dest.join(dir),
                    dir.contains("constraints"),
                )?;
            }
        }
    }
    Ok(filename)
}

fn stage_sidecars(source: &Path, dest: &Path, constraints: bool) -> Result<()> {
    fs::create_dir_all(dest)?;
    for item in fs::read_dir(source)? {
        let path = item?.path();
        let ext = path.extension().and_then(|s| s.to_str());
        let name = path.file_name().context("missing sidecar name")?;
        if (constraints && ext == Some("npz"))
            || (!constraints && (ext == Some("json") || name == "chemistry.manifest"))
        {
            copy_file(&path, &dest.join(name))?;
        }
    }
    Ok(())
}

pub(super) fn stage(
    options: &PredictOptions,
    staging: &Path,
    job: &str,
    flags: &mut Vec<String>,
) -> Result<Vec<(PathBuf, PathBuf)>> {
    let remote = Path::new(job).join("input");
    let input = Path::new(&options.input);
    for (directory, flag) in [
        (&options.extra_mols_dir, "extra-mols-dir"),
        (&options.constraints_dir, "constraints-dir"),
    ] {
        if let Some(p) = directory {
            let path = if p.is_dir() {
                stage_sidecars(p, &staging.join(flag), flag == "constraints-dir")?;
                remote.join(flag)
            } else {
                ensure!(p.is_absolute(), "missing {flag} directory {}", p.display());
                p.clone()
            };
            flags.push(format!("--{flag}={}", path.display()));
        }
    }
    let directory = input.is_dir();
    let mut files = if directory {
        fs::read_dir(input)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?
    } else {
        vec![input.to_owned()]
    };
    if directory {
        files.retain(|p| p.is_file() && input_type(p).is_some());
        files.sort();
    }
    ensure!(
        !files.is_empty(),
        "input directory has no YAML or FASTA records"
    );
    let mut items = Vec::new();
    let mut names = BTreeSet::new();
    for (idx, p) in files.iter().enumerate() {
        let folder = PathBuf::from(format!("record-{idx}"));
        let filename = stage_yaml(options, p, &staging.join(&folder), &remote.join(&folder))?;
        let subdir = if directory {
            PathBuf::from(filename.file_stem().context("missing record stem")?)
        } else {
            PathBuf::new()
        };
        ensure!(
            subdir != Path::new("worker.log") && names.insert(subdir.clone()),
            "reserved or duplicate output record name {}",
            subdir.display()
        );
        items.push((folder.join(filename), subdir));
    }
    Ok(items)
}
