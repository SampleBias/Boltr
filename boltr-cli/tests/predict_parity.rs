//! Opt-in prediction parity fixture matrix (`BOLTR_RUN_PREDICT_PARITY=1`).
//!
//! Always-on tests check that the four fixtures and the baseline doc stay in sync.
//! The opt-in path requires upstream `boltz` on PATH and runs `boltr predict` per fixture
//! with `--preprocess off` (summary JSON + CLI flags). Full Boltz preprocess + sampling is
//! `scripts/run_predict_parity.sh`.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn boltr_bin() -> PathBuf {
    if let Ok(p) = std::env::var("CARGO_BIN_EXE_boltr") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let mut p = std::env::current_exe().expect("current_exe");
    p.pop();
    p.pop();
    p.push("boltr");
    assert!(
        p.is_file(),
        "boltr binary missing at {} (rebuild with cargo test -p boltr-cli)",
        p.display()
    );
    p
}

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
fn predict_parity_fixture_matrix_is_documented() {
    if !parity_opt_in() {
        return;
    }
    let boltz = Command::new("boltz").arg("--help").status();
    assert!(
        boltz.map(|s| s.success()).unwrap_or(false),
        "BOLTR_RUN_PREDICT_PARITY=1 requires upstream `boltz` on PATH"
    );
    let text = fs::read_to_string(baseline_doc()).expect("read parity baseline doc");
    assert!(text.contains("protein_ligand_affinity"));
    assert!(text.contains("scripts/run_predict_parity.sh"));

    let manifest = load_manifest();
    for fixture in manifest["fixtures"].as_array().unwrap() {
        run_preprocess_off_summary(fixture);
    }
}

fn run_preprocess_off_summary(fixture: &serde_json::Value) {
    let id = fixture["id"].as_str().unwrap();
    let staging = tempfile::tempdir_in(common::test_temp_root()).unwrap();
    let src_dir = parity_dir();
    let yaml_name = fixture["yaml"].as_str().unwrap();
    fs::copy(src_dir.join(yaml_name), staging.path().join(yaml_name)).unwrap();
    for sidecar in fixture["sidecars"].as_array().unwrap_or(&vec![]) {
        let name = sidecar.as_str().unwrap();
        fs::copy(src_dir.join(name), staging.path().join(name)).unwrap();
    }
    let yaml = staging.path().join(yaml_name);
    let out = staging.path().join("output");
    let mut cmd = Command::new(boltr_bin());
    cmd.args([
        "predict",
        yaml.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
        "--preprocess",
        "off",
        "--device",
        "cpu",
    ]);
    for flag in fixture["cli_flags"].as_array().into_iter().flatten() {
        cmd.arg(flag.as_str().unwrap());
    }
    let output = cmd.output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let summary_path = out.join("boltr_run_summary.json");
    assert!(
        summary_path.is_file(),
        "{id}: missing summary after predict (status={:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );
    let v: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&summary_path).unwrap()).unwrap();
    assert_eq!(
        v["affinity"].as_bool().unwrap(),
        fixture["has_affinity"].as_bool().unwrap(),
        "{id} affinity flag"
    );
    assert_eq!(
        v["use_potentials"].as_bool().unwrap(),
        fixture["use_potentials"].as_bool().unwrap(),
        "{id} use_potentials flag"
    );
    if !output.status.success() {
        let combined = format!("{stdout}\n{stderr}");
        assert!(
            combined.contains("no checkpoint found"),
            "{id}: predict failed for a reason other than missing checkpoint\n{combined}"
        );
    }
}

#[test]
fn predict_parity_protein_minimal_native_smoke() {
    if !parity_opt_in() {
        return;
    }
    if checkpoint_safetensors().is_none() {
        return;
    }
    let staging = tempfile::tempdir_in(common::test_temp_root()).unwrap();
    let yaml_name = "protein_minimal.yaml";
    fs::copy(parity_dir().join(yaml_name), staging.path().join(yaml_name)).unwrap();
    let yaml = staging.path().join(yaml_name);
    let out = staging.path().join("output");
    let status = Command::new(boltr_bin())
        .args([
            "predict",
            yaml.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
            "--preprocess",
            "native",
            "--device",
            "cpu",
            "--recycling-steps",
            "0",
            "--sampling-steps",
            "5",
            "--diffusion-samples",
            "1",
        ])
        .status()
        .unwrap();
    assert!(
        status.success(),
        "protein_minimal native smoke failed (checkpoint present)"
    );
    assert!(out.join("boltr_run_summary.json").is_file());
    let args_path = out.join("boltr_predict_args.json");
    if args_path.is_file() {
        let v: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(args_path).unwrap()).unwrap();
        assert_eq!(v["recycling_steps"], 0);
        assert_eq!(v["sampling_steps"], 5);
        assert_eq!(v["diffusion_samples"], 1);
    }
}

fn checkpoint_safetensors() -> Option<PathBuf> {
    let candidates = [
        std::env::var("BOLTZ_CACHE").ok().map(PathBuf::from),
        dirs_next_home_cache(),
    ];
    for base in candidates.into_iter().flatten() {
        let p = base.join("boltz2_conf.safetensors");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn dirs_next_home_cache() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| Path::new(&h).join(".cache/boltr"))
}
