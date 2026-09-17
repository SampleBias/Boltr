//! Bind architecture to the exact exported weights before constructing a model.
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Manifest {
    schema_version: u32,
    checkpoint_sha256: String,
    hparams_sha256: String,
    hparams_file: String,
}

pub fn verified_hparams_bytes(checkpoint: &Path) -> Result<Vec<u8>> {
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
    if boltr_io::sha256_file(checkpoint)? != manifest.checkpoint_sha256
        || boltr_io::sha256_file(&hp)? != manifest.hparams_sha256
    {
        bail!("checkpoint/hparams content does not match its export manifest");
    }
    std::fs::read(&hp).context("read checkpoint-bound hparams")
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
        assert!(verified_hparams_bytes(&checkpoint).is_err());
        let manifest = serde_json::json!({"schema_version":1,"checkpoint_sha256":boltr_io::sha256_file(&checkpoint).unwrap(),"hparams_sha256":boltr_io::sha256_file(&hparams).unwrap(),"hparams_file":"model.hparams.json"});
        std::fs::write(
            checkpoint.with_extension("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert_eq!(verified_hparams_bytes(&checkpoint).unwrap(), b"{}");
        std::fs::write(&hparams, "{\"token_s\":32}").unwrap();
        assert!(verified_hparams_bytes(&checkpoint).is_err());
        std::fs::write(&hparams, "{}").unwrap();
        std::fs::write(&checkpoint, "changed").unwrap();
        assert!(verified_hparams_bytes(&checkpoint).is_err());
    }
}
