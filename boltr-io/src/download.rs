//! Verify and install published Boltz assets in a shared worker cache.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use reqwest::Client;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

macro_rules! boltz2_url {
    ($file:literal) => {
        concat!("https://huggingface.co/boltz-community/boltz-2/resolve/6fdef46d763fee7fbb83ca5501ccceff43b85607/", $file)
    };
}
macro_rules! boltz1_url {
    ($file:literal) => {
        concat!("https://huggingface.co/boltz-community/boltz-1/resolve/7c1d83b779e4c65ecc37dfdf0c6b2788076f31e1/", $file)
    };
}

pub const BOLTZ2_CONF_URLS: &[&str] = &[
    boltz2_url!("boltz2_conf.ckpt"),
    "https://model-gateway.boltz.bio/boltz2_conf.ckpt",
];
pub const BOLTZ2_AFF_URLS: &[&str] = &[
    boltz2_url!("boltz2_aff.ckpt"),
    "https://model-gateway.boltz.bio/boltz2_aff.ckpt",
];
pub const BOLTZ1_CONF_URLS: &[&str] = &[
    boltz1_url!("boltz1_conf.ckpt"),
    "https://model-gateway.boltz.bio/boltz1_conf.ckpt",
];
pub const CCD_PKL_URL: &str = boltz1_url!("ccd.pkl");
pub const MOLS_TAR_URL: &str = boltz2_url!("mols.tar");

struct Asset {
    name: &'static str,
    urls: &'static [&'static str],
    sha256: &'static str,
}

const STRUCTURE: Asset = Asset {
    name: "boltz2_conf.ckpt",
    urls: BOLTZ2_CONF_URLS,
    sha256: "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
};
const AFFINITY: Asset = Asset {
    name: "boltz2_aff.ckpt",
    urls: BOLTZ2_AFF_URLS,
    sha256: "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e",
};
const BOLTZ1: Asset = Asset {
    name: "boltz1_conf.ckpt",
    urls: BOLTZ1_CONF_URLS,
    sha256: "fea245d912c570ec117b2277c2719f312a6fc109c07b6f6ef741690ee775c2f5",
};
const CCD: Asset = Asset {
    name: "ccd.pkl",
    urls: &[CCD_PKL_URL],
    sha256: "2d3b2f03a3c5665944adba51e33263511e51b21c9cd05d902f9c4b7c1e58d2f4",
};
const MOLS: Asset = Asset {
    name: "mols.tar",
    urls: &[MOLS_TAR_URL],
    sha256: "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7",
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ModelAssetProfile {
    Structure,
    Full,
}

fn assets(version: &str, profile: ModelAssetProfile) -> Result<&'static [Asset]> {
    match (version.to_ascii_lowercase().as_str(), profile) {
        ("boltz2" | "2", ModelAssetProfile::Structure) => Ok(&[STRUCTURE, MOLS]),
        ("boltz2" | "2", ModelAssetProfile::Full) => Ok(&[STRUCTURE, AFFINITY, CCD, MOLS]),
        ("boltz1" | "1", ModelAssetProfile::Full) => Ok(&[BOLTZ1, CCD]),
        ("boltz1" | "1", _) => bail!("the structure-only profile requires Boltz2"),
        (other, _) => bail!("unknown model version {other:?}; use boltz2 or boltz1"),
    }
}

async fn install_from_mirror(
    client: &Client,
    url: &str,
    dest: &Path,
    part: &Path,
    expected: Option<&str>,
) -> Result<()> {
    let mut response = client.get(url).send().await?.error_for_status()?;
    match tokio::fs::remove_file(part).await {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => return Err(err.into()),
        _ => {}
    }
    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(part)
        .await?;
    let mut hash = Sha256::new();
    while let Some(chunk) = response.chunk().await? {
        file.write_all(&chunk).await?;
        hash.update(&chunk);
    }
    if let Some(expected) = expected {
        ensure!(
            format!("{:x}", hash.finalize()) == expected,
            "SHA-256 mismatch for {}",
            dest.display()
        );
    }
    file.flush().await?;
    file.sync_all().await?;
    drop(file);
    tokio::fs::rename(part, dest).await?;
    Ok(())
}

async fn install_asset(
    client: &Client,
    urls: &[&str],
    dest: &Path,
    expected: Option<&str>,
) -> Result<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    tokio::fs::create_dir_all(parent).await?;
    let name = dest
        .file_name()
        .context("asset path must name a file")?
        .to_string_lossy();
    let lock_path = parent.join(format!(".{name}.boltr.lock"));
    // The lock spans verification and atomic publication. OS locks release automatically on interruption.
    let _lock = tokio::task::spawn_blocking(move || -> Result<File> {
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        lock.lock()?;
        Ok(lock)
    })
    .await??;
    if let Some(expected) = expected {
        if dest.is_file() {
            let path = dest.to_path_buf();
            let actual = tokio::task::spawn_blocking(move || crate::sha256_file(&path)).await??;
            if actual == expected {
                tracing::info!(path = %dest.display(), "verified cached asset");
                return Ok(());
            }
        }
    }
    let part = parent.join(format!(".{name}.boltr.partial"));
    let mut error = anyhow::anyhow!("no mirrors available for {}", dest.display());
    for url in urls {
        match install_from_mirror(client, url, dest, &part, expected).await {
            Ok(()) => return Ok(()),
            Err(err) => {
                tracing::warn!(url, error = %err, "asset mirror failed");
                error = err;
            }
        }
    }
    // A killed writer may leave this staging file; the next fetch truncates it under the same lock.
    if part.exists() {
        tokio::fs::remove_file(part).await?;
    }
    Err(error)
}

fn client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent("boltr/0.1 (https://github.com/SampleBias/Boltr)")
        .build()?)
}

/// Try each URL, publishing the file after a successful download.
pub async fn download_first_ok(urls: &[&str], dest: &Path) -> Result<()> {
    install_asset(&client()?, urls, dest, None).await
}

/// Download the historical full bundle, reusing files that match the published hashes.
pub async fn download_model_assets(version: &str, cache_dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(
        download_model_assets_for_profile(version, cache_dir, ModelAssetProfile::Full)
            .await?
            .into_iter()
            .map(|asset| asset.path)
            .collect(),
    )
}

pub struct VerifiedAsset {
    pub path: PathBuf,
    pub sha256: &'static str,
}

/// Download only the assets needed for the requested worker profile.
pub async fn download_model_assets_for_profile(
    version: &str,
    cache_dir: &Path,
    profile: ModelAssetProfile,
) -> Result<Vec<VerifiedAsset>> {
    let client = client()?;
    let mut paths = Vec::new();
    for asset in assets(version, profile)? {
        let path = cache_dir.join(asset.name);
        install_asset(&client, asset.urls, &path, Some(asset.sha256)).await?;
        paths.push(VerifiedAsset {
            path,
            sha256: asset.sha256,
        });
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn structure_profile_excludes_affinity_and_legacy_ccd() {
        let names = |profile| {
            assets("2", profile)
                .unwrap()
                .iter()
                .map(|a| a.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(ModelAssetProfile::Structure),
            ["boltz2_conf.ckpt", "mols.tar"]
        );
        assert_eq!(
            names(ModelAssetProfile::Full),
            ["boltz2_conf.ckpt", "boltz2_aff.ckpt", "ccd.pkl", "mols.tar"]
        );
    }

    #[tokio::test]
    async fn verified_cache_is_usable_offline_and_failed_retry_preserves_previous_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("asset");
        std::fs::write(&path, b"complete").unwrap();
        let hash = crate::sha256_file(&path).unwrap();
        install_asset(&client().unwrap(), &[], &path, Some(&hash))
            .await
            .unwrap();
        std::fs::write(dir.path().join(".asset.boltr.partial"), b"interrupted").unwrap();
        assert!(install_asset(&client().unwrap(), &[], &path, Some("wrong"))
            .await
            .is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"complete");
        assert!(!dir.path().join(".asset.boltr.partial").exists());
    }
}
