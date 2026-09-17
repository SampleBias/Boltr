//! Keep previous successful runs from masquerading as the result of a failed rerun.

use anyhow::{Context, Result};
use std::path::Path;

const MARKER: &str = "boltr_predict_complete.txt";

/// Retain old markers as timestamped diagnostics before any new preprocessing/model work.
/// Only the output root and its immediate (non-symlink) record directories are inspected.
/// This is not a concurrency lock: callers must use one output directory per active job.
pub fn retire_completion_markers(out_dir: &Path) -> Result<()> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let mut directories = vec![out_dir.to_path_buf()];
    for entry in std::fs::read_dir(out_dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            directories.push(entry.path());
        }
    }
    for dir in directories {
        let marker = dir.join(MARKER);
        match std::fs::symlink_metadata(&marker) {
            Ok(_) => {
                let previous = dir.join(format!(
                    "boltr_predict_previous_{stamp}_{}.txt",
                    std::process::id()
                ));
                anyhow::ensure!(
                    !previous.exists(),
                    "previous marker destination already exists"
                );
                std::fs::rename(&marker, &previous).with_context(|| {
                    format!("archive previous completion marker {}", marker.display())
                })?;
                tracing::info!(path = %previous.display(), "retained previous run marker; new run has not completed");
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rerun_preserves_old_marker_but_cannot_report_old_success() {
        let tmp = tempfile::tempdir().unwrap();
        let record = tmp.path().join("case");
        std::fs::create_dir(&record).unwrap();
        std::fs::write(record.join(MARKER), "previous success").unwrap();
        std::fs::write(record.join("case_model_0.pdb"), "old coordinates").unwrap();
        retire_completion_markers(tmp.path()).unwrap();
        assert!(!record.join(MARKER).exists());
        let previous = std::fs::read_dir(&record)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("boltr_predict_previous_")
            })
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(previous).unwrap(),
            "previous success"
        );
        assert!(record.join("case_model_0.pdb").exists());
        retire_completion_markers(tmp.path()).unwrap();
    }
}
