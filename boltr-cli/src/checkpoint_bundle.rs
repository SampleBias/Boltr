//! Bind architecture to the exact exported weights before constructing a model.
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::ErrorKind,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct Manifest {
    schema_version: u32,
    checkpoint_sha256: String,
    hparams_sha256: String,
    hparams_file: String,
    source_checkpoint_sha256: Option<String>,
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
    if boltr_io::sha256_file(&weights)? != manifest.checkpoint_sha256
        || format!("{:x}", Sha256::digest(&hparams)) != manifest.hparams_sha256
    {
        bail!("checkpoint/hparams content does not match its export manifest");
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
}
