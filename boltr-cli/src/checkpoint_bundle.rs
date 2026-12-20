//! Bind architecture to the exact exported weights before constructing a model.
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::ErrorKind,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

#[derive(Deserialize)]
struct Manifest {
    schema_version: u32,
    checkpoint_sha256: String,
    hparams_sha256: String,
    hparams_file: String,
    source_checkpoint_sha256: Option<String>,
}

/// File-identity receipt avoiding redundant multi-GB SHA-256 re-reads across single-case invocations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct VerifiedFileReceipt {
    schema_version: u32,
    checkpoint_sha256: String,
    hparams_sha256: String,
    file_len: u64,
    modified_secs: u64,
    modified_nanos: u32,
    unix_dev: Option<u64>,
    unix_ino: Option<u64>,
}

const RECEIPT_MIN_BYTES: u64 = 16 * 1024 * 1024;

struct FileIdentity {
    len: u64,
    modified_secs: u64,
    modified_nanos: u32,
    unix_dev: Option<u64>,
    unix_ino: Option<u64>,
}

fn file_identity(path: &Path) -> Result<FileIdentity> {
    let meta = std::fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default();
    #[cfg(unix)]
    let (unix_dev, unix_ino) = {
        use std::os::unix::fs::MetadataExt;
        (Some(meta.dev()), Some(meta.ino()))
    };
    #[cfg(not(unix))]
    let (unix_dev, unix_ino) = (None, None);
    Ok(FileIdentity {
        len: meta.len(),
        modified_secs: mtime.as_secs(),
        modified_nanos: mtime.subsec_nanos(),
        unix_dev,
        unix_ino,
    })
}

fn receipt_path(checkpoint: &Path) -> Option<PathBuf> {
    let mut name = std::ffi::OsString::from(".");
    name.push(checkpoint.file_name()?);
    name.push(".verified.json");
    Some(checkpoint.with_file_name(name))
}

fn receipt_matches(checkpoint: &Path, weights: &Path, manifest: &Manifest, min_bytes: u64) -> bool {
    let Ok(id) = file_identity(weights) else {
        return false;
    };
    if id.len < min_bytes {
        return false;
    }
    let Some(rpath) = receipt_path(checkpoint) else {
        return false;
    };
    let Ok(bytes) = std::fs::read(rpath) else {
        return false;
    };
    let Ok(r) = serde_json::from_slice::<VerifiedFileReceipt>(&bytes) else {
        return false;
    };
    r.schema_version == 1
        && r.checkpoint_sha256 == manifest.checkpoint_sha256
        && r.hparams_sha256 == manifest.hparams_sha256
        && r.file_len == id.len
        && r.modified_secs == id.modified_secs
        && r.modified_nanos == id.modified_nanos
        && r.unix_dev == id.unix_dev
        && r.unix_ino == id.unix_ino
}

fn write_receipt_best_effort(checkpoint: &Path, weights: &Path, manifest: &Manifest) {
    let Ok(id) = file_identity(weights) else {
        return;
    };
    let Some(rpath) = receipt_path(checkpoint) else {
        return;
    };
    let receipt = VerifiedFileReceipt {
        schema_version: 1,
        checkpoint_sha256: manifest.checkpoint_sha256.clone(),
        hparams_sha256: manifest.hparams_sha256.clone(),
        file_len: id.len,
        modified_secs: id.modified_secs,
        modified_nanos: id.modified_nanos,
        unix_dev: id.unix_dev,
        unix_ino: id.unix_ino,
    };
    let Ok(payload) = serde_json::to_vec(&receipt) else {
        return;
    };
    let tmp = rpath.with_extension(format!("tmp.{}", std::process::id()));
    if std::fs::write(&tmp, payload).is_ok() {
        let _ = std::fs::rename(&tmp, &rpath);
    }
}

enum BundleAccess {
    Locked { _lock: File },
    Snapshot { _dir: tempfile::TempDir },
}

pub struct VerifiedBundle {
    access: Option<BundleAccess>,
    weights: PathBuf,
    pub hparams: Vec<u8>,
    pub checkpoint_sha256: String,
    pub hparams_sha256: String,
    pub source_checkpoint_sha256: Option<String>,
}

impl VerifiedBundle {
    #[cfg(feature = "tch")]
    pub fn load_weights(&mut self, model: &mut boltr_backend_tch::Boltz2Model) -> Result<()> {
        let _access = self
            .access
            .take()
            .context("verified weights already consumed")?;
        model.load_from_safetensors_strict(&self.weights, true)
    }
}

fn reader_access(checkpoint: &Path) -> Result<(BundleAccess, PathBuf)> {
    let mut lock_name = std::ffi::OsString::from(".");
    lock_name.push(
        checkpoint
            .file_name()
            .context("missing checkpoint filename")?,
    );
    lock_name.push(".lock");
    let lock_path = checkpoint.with_file_name(lock_name);
    let lock = match File::open(&lock_path) {
        Err(err) if err.kind() == ErrorKind::NotFound => OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path),
        other => other,
    };
    match lock {
        Ok(lock) => {
            lock.lock_shared()
                .context("lock checkpoint export for reading")?;
            Ok((
                BundleAccess::Locked { _lock: lock },
                checkpoint.to_path_buf(),
            ))
        }
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem
            ) =>
        {
            // A legacy read-only cache may lack a lockfile. Pin the published inode
            // against atomic replacement, or copy if the temp directory is on another volume.
            let dir = tempfile::tempdir()?;
            let weights = dir.path().join("model.safetensors");
            if std::fs::hard_link(checkpoint, &weights).is_err() {
                std::fs::copy(checkpoint, &weights).context("snapshot read-only checkpoint")?;
            }
            Ok((BundleAccess::Snapshot { _dir: dir }, weights))
        }
        Err(err) => Err(err).context("open checkpoint export lock"),
    }
}

pub fn verify(checkpoint: &Path) -> Result<VerifiedBundle> {
    let force_rehash = matches!(
        std::env::var("BOLTR_VERIFY_CHECKPOINT").as_deref(),
        Ok("1" | "true" | "TRUE")
    );
    verify_with_policy(checkpoint, force_rehash)
}

pub fn verify_with_policy(checkpoint: &Path, force_rehash: bool) -> Result<VerifiedBundle> {
    verify_with_min_receipt_bytes(checkpoint, force_rehash, RECEIPT_MIN_BYTES)
}

fn verify_with_min_receipt_bytes(
    checkpoint: &Path,
    force_rehash: bool,
    min_receipt_bytes: u64,
) -> Result<VerifiedBundle> {
    let (access, weights) = reader_access(checkpoint)?;
    let manifest_path = checkpoint.with_extension("manifest.json");
    let manifest: Manifest = serde_json::from_slice(&std::fs::read(&manifest_path)
        .with_context(|| format!("missing checkpoint manifest {}; re-export using scripts/export_checkpoint_to_safetensors.py", manifest_path.display()))?)?;
    if manifest.schema_version != 1 {
        bail!(
            "unsupported checkpoint manifest version {}",
            manifest.schema_version
        );
    }
    let hp = Path::new(&manifest.hparams_file);
    if hp.components().count() != 1
        || !matches!(
            hp.components().next(),
            Some(std::path::Component::Normal(_))
        )
    {
        bail!("hparams_file must be a sibling filename");
    }
    let hp = checkpoint.parent().context("checkpoint parent")?.join(hp);
    let hparams = std::fs::read(&hp).context("read checkpoint-bound hparams")?;
    if format!("{:x}", Sha256::digest(&hparams)) != manifest.hparams_sha256 {
        bail!("checkpoint/hparams content does not match its export manifest");
    }
    if force_rehash || !receipt_matches(checkpoint, &weights, &manifest, min_receipt_bytes) {
        if boltr_io::sha256_file(&weights)? != manifest.checkpoint_sha256 {
            bail!("checkpoint/hparams content does not match its export manifest");
        }
        write_receipt_best_effort(checkpoint, &weights, &manifest);
    } else {
        tracing::info!(
            path = %checkpoint.display(),
            "reusing verified checkpoint file-identity receipt (pass --verify-checkpoint to re-hash)"
        );
    }
    Ok(VerifiedBundle {
        access: Some(access),
        weights,
        hparams,
        checkpoint_sha256: manifest.checkpoint_sha256,
        hparams_sha256: manifest.hparams_sha256,
        source_checkpoint_sha256: manifest.source_checkpoint_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unbound_and_changed_weights_or_hparams() {
        let tmp = tempfile::tempdir().unwrap();
        let checkpoint = tmp.path().join("model.safetensors");
        let hparams = tmp.path().join("model.hparams.json");
        std::fs::write(&checkpoint, "test weights").unwrap();
        std::fs::write(&hparams, "{}").unwrap();
        assert!(verify(&checkpoint).is_err());
        let manifest = serde_json::json!({"schema_version":1,"checkpoint_sha256":boltr_io::sha256_file(&checkpoint).unwrap(),"hparams_sha256":boltr_io::sha256_file(&hparams).unwrap(),"hparams_file":"model.hparams.json"});
        std::fs::write(
            checkpoint.with_extension("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let verified = verify(&checkpoint).unwrap();
        assert_eq!(verified.hparams, b"{}");
        assert_eq!(
            verified.checkpoint_sha256,
            boltr_io::sha256_file(&checkpoint).unwrap()
        );
        assert_eq!(
            verified.hparams_sha256,
            boltr_io::sha256_file(&hparams).unwrap()
        );
        assert!(verified.source_checkpoint_sha256.is_none());
        let writer = File::options()
            .read(true)
            .write(true)
            .open(tmp.path().join(".model.safetensors.lock"))
            .unwrap();
        assert!(matches!(
            writer.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ));
        assert_eq!(verified.weights, checkpoint);
        assert!(verified.access.is_some());
        drop(verified);
        writer.try_lock().unwrap();
        writer.unlock().unwrap();
        std::fs::write(&hparams, "{\"token_s\":32}").unwrap();
        assert!(verify(&checkpoint).is_err());
        std::fs::write(&hparams, "{}").unwrap();
        std::fs::write(&checkpoint, "changed").unwrap();
        assert!(verify(&checkpoint).is_err());
    }

    #[test]
    fn file_identity_receipt_reuses_unchanged_weights_and_rejects_tampering() {
        let tmp = tempfile::tempdir().unwrap();
        let checkpoint = tmp.path().join("model.safetensors");
        let hparams = tmp.path().join("model.hparams.json");
        std::fs::write(&checkpoint, "verified weights payload").unwrap();
        std::fs::write(&hparams, "{}").unwrap();
        let manifest = serde_json::json!({
            "schema_version": 1,
            "checkpoint_sha256": boltr_io::sha256_file(&checkpoint).unwrap(),
            "hparams_sha256": boltr_io::sha256_file(&hparams).unwrap(),
            "hparams_file": "model.hparams.json"
        });
        std::fs::write(
            checkpoint.with_extension("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();

        let first = verify_with_min_receipt_bytes(&checkpoint, false, 1).unwrap();
        assert!(receipt_path(&checkpoint).unwrap().is_file());
        drop(first);

        // Second verify with unchanged metadata hits receipt cleanly.
        let second = verify_with_min_receipt_bytes(&checkpoint, false, 1).unwrap();
        assert_eq!(second.checkpoint_sha256, manifest["checkpoint_sha256"]);
        drop(second);

        // Tampering with weight length invalidates receipt and fails closed.
        std::fs::write(&checkpoint, "tampered").unwrap();
        assert!(verify_with_min_receipt_bytes(&checkpoint, false, 1).is_err());
        assert!(verify_with_min_receipt_bytes(&checkpoint, true, 1).is_err());
    }
}
