//! Fail-closed binding of a flat preprocess bundle to its input and file contents.
//!
//! Legacy bundles without this receipt must be regenerated. This is deliberately
//! conservative: even an input edit that only changes whitespace invalidates reuse.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::inference_dataset::{msa_id_for_path, msa_id_is_active, parse_manifest_path};

const RECEIPT: &str = ".boltr_bundle_identity.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleSource {
    Native,
    Upstream,
}

impl BundleSource {
    fn receipt_version(self) -> u32 {
        match self {
            // Native v3 still used padded MSA rows and parsed CSV alignments as A3M.
            Self::Native => 4,
            Self::Upstream => 2,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct BundleIdentity {
    version: u32,
    source: BundleSource,
    input_path: PathBuf,
    input_sha256: String,
    record_id: String,
    max_msa_seqs: Option<usize>,
    dependencies: BTreeMap<PathBuf, String>,
    artifacts: BTreeMap<PathBuf, String>,
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 2 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn dependencies(yaml: &Path) -> Result<BTreeMap<PathBuf, String>> {
    let input = crate::parse_input_path(yaml)?;
    let parent = yaml.parent().context("input parent")?;
    let mut paths = Vec::new();
    for (_, msa) in input.protein_msa_paths() {
        if !msa.eq_ignore_ascii_case("empty") {
            paths.push(parent.join(msa));
        }
    }
    for template in input.templates.iter().flatten() {
        if let Some(path) = template.path() {
            paths.push(parent.join(path));
        }
    }
    paths
        .into_iter()
        .map(|p| Ok((p.clone(), sha256_file(&p)?)))
        .collect()
}

fn snapshot(
    yaml: &Path,
    dir: &Path,
    record_id: &str,
    max_msa_seqs: Option<usize>,
    source: BundleSource,
) -> Result<BundleIdentity> {
    let yaml = yaml.canonicalize()?;
    let manifest = parse_manifest_path(&dir.join("manifest.json"))?;
    let mut records = manifest.records.iter().filter(|r| r.id == record_id);
    let record = records
        .next()
        .context("bundle does not contain requested record")?;
    if records.next().is_some() {
        bail!("duplicate record id in preprocess manifest: {record_id}");
    }
    let mut paths = vec![
        PathBuf::from("manifest.json"),
        PathBuf::from(format!("{record_id}.npz")),
    ];
    for chain in &record.chains {
        if msa_id_is_active(&chain.msa_id) {
            paths.push(PathBuf::from(format!(
                "{}.npz",
                msa_id_for_path(&chain.msa_id)?
            )));
        }
    }
    for template in record.templates.iter().flatten() {
        paths.push(PathBuf::from(format!("{record_id}_{}.npz", template.name)));
    }
    // Include optional assets and generated MSAs, including additions/removals on reuse.
    for subdir in [
        "msa",
        "mols",
        "extra_mols",
        "constraints",
        "residue_constraints",
    ] {
        let base = dir.join(subdir);
        if base.is_dir() {
            for entry in std::fs::read_dir(base)? {
                let entry = entry?;
                if entry.path().is_file() {
                    paths.push(PathBuf::from(subdir).join(entry.file_name()));
                }
            }
        }
    }
    let affinity_path = PathBuf::from(record_id).join(format!("pre_affinity_{record_id}.npz"));
    if dir.join(&affinity_path).is_file() {
        paths.push(affinity_path);
    }
    let artifacts = paths
        .into_iter()
        .map(|p| Ok((p.clone(), sha256_file(&dir.join(&p))?)))
        .collect::<Result<_>>()?;
    Ok(BundleIdentity {
        version: source.receipt_version(),
        source,
        input_sha256: sha256_file(&yaml)?,
        dependencies: dependencies(&yaml)?,
        input_path: yaml,
        record_id: record_id.to_string(),
        max_msa_seqs,
        artifacts,
    })
}

/// Write the receipt last, after all bundle artifacts have been successfully materialized.
pub fn write_bundle_identity(
    yaml: &Path,
    dir: &Path,
    record_id: &str,
    max_msa_seqs: Option<usize>,
) -> Result<()> {
    publish_identity(yaml, dir, record_id, max_msa_seqs, BundleSource::Native)
}

/// Record preprocessing performed by the upstream Boltz implementation.
pub fn write_upstream_bundle_identity(
    yaml: &Path,
    dir: &Path,
    record_id: &str,
    max_msa_seqs: Option<usize>,
) -> Result<()> {
    publish_identity(yaml, dir, record_id, max_msa_seqs, BundleSource::Upstream)
}

fn publish_identity(
    yaml: &Path,
    dir: &Path,
    record_id: &str,
    max_msa_seqs: Option<usize>,
    source: BundleSource,
) -> Result<()> {
    let identity = snapshot(yaml, dir, record_id, max_msa_seqs, source)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(&serde_json::to_vec_pretty(&identity)?)?;
    file.as_file().sync_all()?;
    file.persist(dir.join(RECEIPT))
        .context("publish preprocess identity")?;
    Ok(())
}

/// Verify input, dependencies, manifest and every artifact before returning the bound record ID.
pub fn verified_bundle_record_id(yaml: &Path, dir: &Path) -> Result<String> {
    verified_bundle_record_id_with_msa_limit(yaml, dir, None)
}

/// A bundle truncated at preprocessing cannot satisfy a larger runtime MSA request.
/// `None` in the receipt means the writer imposed no explicit truncation cap.
pub fn verified_bundle_record_id_with_msa_limit(
    yaml: &Path,
    dir: &Path,
    requested_max_msa_seqs: Option<usize>,
) -> Result<String> {
    verify_bundle(yaml, dir, requested_max_msa_seqs, None)
}

pub(super) fn verify_bundle(
    yaml: &Path,
    dir: &Path,
    requested_max_msa_seqs: Option<usize>,
    required_source: Option<BundleSource>,
) -> Result<String> {
    let stored: BundleIdentity =
        serde_json::from_slice(&std::fs::read(dir.join(RECEIPT)).context(
            "preprocess bundle has no identity receipt; regenerate with boltr preprocess",
        )?)?;
    if stored.version != stored.source.receipt_version()
        || stored.input_path != yaml.canonicalize()?
    {
        bail!("preprocess bundle belongs to another input or an unsupported version");
    }
    if required_source.is_some_and(|required| required != stored.source) {
        bail!("preprocess bundle was produced by a different preprocessing mode");
    }
    if let (Some(stored_cap), Some(requested_cap)) = (stored.max_msa_seqs, requested_max_msa_seqs) {
        if requested_cap > stored_cap {
            bail!("preprocess MSA cap {stored_cap} is below requested {requested_cap}; regenerate preprocessing");
        }
    }
    let actual = snapshot(
        yaml,
        dir,
        &stored.record_id,
        stored.max_msa_seqs,
        stored.source,
    )?;
    if actual.input_sha256 != stored.input_sha256
        || actual.dependencies != stored.dependencies
        || actual.artifacts != stored.artifacts
    {
        bail!("stale preprocess bundle: input, dependencies or artifacts changed; regenerate preprocessing");
    }
    Ok(stored.record_id)
}
