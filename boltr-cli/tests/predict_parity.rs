//! Checked-in fixture contracts and an opt-in CUDA worker integration test.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn parity_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../boltr-io/tests/fixtures/parity")
}

fn baseline_doc() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../docs/PREDICTION_PARITY_BASELINE.md")
}

fn load_manifest() -> serde_json::Value {
    let path = parity_dir().join("manifest.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).expect("parity manifest.json")
}

fn parity_opt_in() -> bool {
    std::env::var("BOLTR_RUN_PREDICT_PARITY").ok().as_deref() == Some("1")
}

#[test]
fn prediction_parity_baseline_documented() {
    let text = fs::read_to_string(baseline_doc()).expect("read parity baseline doc");
    for fixture in [
        "protein_minimal",
        "protein_ligand_affinity",
        "template_complex",
        "constrained_complex",
    ] {
        assert!(text.contains(fixture), "missing fixture {fixture}");
    }
    assert!(text.contains("BOLTR_RUN_PREDICT_PARITY"));
    assert!(text.contains("boltr-io/tests/fixtures/parity"));
}

#[test]
fn predict_parity_fixtures_are_checked_in() {
    let dir = parity_dir();
    let manifest = load_manifest();
    let fixtures = manifest["fixtures"].as_array().expect("fixtures");
    assert_eq!(fixtures.len(), 4);
    for fixture in fixtures {
        let yaml = dir.join(fixture["yaml"].as_str().unwrap());
        assert!(yaml.is_file(), "missing {}", yaml.display());
        for sidecar in fixture["sidecars"].as_array().into_iter().flatten() {
            let p = dir.join(sidecar.as_str().unwrap());
            assert!(p.is_file(), "missing sidecar {}", p.display());
        }
    }
}

#[test]
fn predict_parity_worker_smoke() {
    if !parity_opt_in() {
        return;
    }
    let output = tempfile::tempdir().unwrap();
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scripts/run_predict_parity.sh");
    let status = Command::new("bash")
        .arg(script)
        .arg(output.path())
        .env("BOLTR", env!("CARGO_BIN_EXE_boltr"))
        .env("BOLTR_PARITY_SMOKE", "1")
        .status()
        .unwrap();
    assert!(status.success(), "CUDA worker fixture smoke failed");
}
