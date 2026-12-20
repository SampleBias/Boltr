mod common;

use std::fs;
use std::path::PathBuf;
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

fn minimal_yaml_path() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("../boltr-io/tests/fixtures/minimal_protein.yaml");
    p
}

#[test]
fn quality_preset_requires_upstream_features_and_reuses_them_without_a_reference_cif() {
    let root = tempfile::tempdir_in(common::test_temp_root()).unwrap();
    let dir = root.path();
    let input = dir.join("case.yaml");
    fs::write(
        &input,
        "sequences:\n  - protein:\n      id: A\n      sequence: AG\n      msa: empty\n",
    )
    .unwrap();
    boltr_io::write_native_preprocess_bundle(&input, dir, None, None, None).unwrap();

    let ready = || {
        boltr_io::preprocess_bundle_ready_for_source(
            &input,
            false,
            None,
            Some(boltr_io::BundleSource::Upstream),
        )
        .unwrap()
    };
    assert!(!ready());
    boltr_io::write_upstream_bundle_identity(&input, dir, "case", None).unwrap();
    assert!(ready());
}

#[test]
fn workstation_requires_configured_worker_before_creating_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let result = Command::new(boltr_bin())
        .env_remove("BOLTR_RUNPOD_HOST")
        .env_remove("BOLTR_RUNPOD_WORKER")
        .env_remove("RUNPOD_POD_ID")
        .env_remove("BOLTR_DEVICE")
        .arg("predict")
        .arg(minimal_yaml_path())
        .arg("--output")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("BOLTR_RUNPOD_HOST"));
    assert!(!out.exists());
}

#[test]
fn yaml_and_cli_affinity_requests_share_the_capability_error() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("case.yaml");
    for cli in [true, false] {
        let mut text = fs::read_to_string(minimal_yaml_path()).unwrap();
        if !cli {
            text.push_str("\nproperties:\n  - affinity: {binder: L}\n");
        }
        fs::write(&input, text).unwrap();
        let mut command = Command::new(boltr_bin());
        command
            .env("BOLTR_RUNPOD_HOST", "unused.invalid")
            .env_remove("BOLTR_RUNPOD_WORKER")
            .env_remove("RUNPOD_POD_ID")
            .env_remove("BOLTR_DEVICE")
            .arg("predict")
            .arg(&input)
            .arg("--output")
            .arg(d.path().join("out"));
        if cli {
            command.arg("--affinity");
        }
        let result = command.output().unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr)
            .contains("affinity prediction is not supported"));
    }
}

#[test]
fn predict_help_shows_all_flags() {
    let output = Command::new(boltr_bin())
        .args(["predict", "--help"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Check Boltz-compatible flags appear
    assert!(stdout.contains("--recycling-steps"));
    assert!(stdout.contains("--sampling-steps"));
    assert!(stdout.contains("--diffusion-samples"));
    assert!(stdout.contains("--max-parallel-samples"));
    assert!(stdout.contains("--quality-preset"));
    assert!(stdout.contains("--step-scale"));
    assert!(stdout.contains("--output-format"));
    assert!(stdout.contains("--max-msa-seqs"));
    assert!(stdout.contains("--checkpoint"));
    assert!(stdout.contains("--affinity-checkpoint"));
    assert!(stdout.contains("--affinity-mw-correction"));
    assert!(stdout.contains("--use-msa-server"));
    assert!(stdout.contains("--msa-server-url"));
    assert!(stdout.contains("--use-potentials"));
    assert!(stdout.contains("--spike-only"));
    assert!(stdout.contains("--write-full-pae"));
    assert!(stdout.contains("--write-full-pde"));
    assert!(stdout.contains("--override"));
    assert!(stdout.contains("--num-samples"));
    assert!(stdout.contains("--extra-mols-dir"));
    assert!(stdout.contains("--constraints-dir"));
    assert!(stdout.contains("--preprocess-auto-extras"));
    assert!(stdout.contains("--ensemble-ref"));
    assert!(stdout.contains("--preprocess-cuda-visible-devices"));
    assert!(stdout.contains("--preprocess-boltz-cpu"));
    assert!(stdout.contains("--preprocess-auto-boltz-gpu"));
    assert!(stdout.contains("--preprocess-post-boltz-empty-cache"));
    assert!(stdout.contains("--device"));
    assert!(stdout.contains("--local"));
    assert!(stdout.contains("auto"));
    assert!(stdout.contains("Runpod") || stdout.contains("remote CUDA"));
    assert!(stdout.contains("BOLTR_AUTO_PREPROCESS_BOLTZ_CPU"));
}

#[test]
fn download_help() {
    let output = Command::new(boltr_bin())
        .args(["download", "--help"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("cache-dir") || stdout.contains("cache"));
    assert!(stdout.contains("boltz2"));
}

#[test]
fn doctor_json_reports_tch_feature() {
    let output = Command::new(boltr_bin())
        .args(["doctor", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    #[cfg(feature = "tch")]
    assert_eq!(v["tch_feature"], true);
    #[cfg(not(feature = "tch"))]
    assert_eq!(v["tch_feature"], false);
    #[cfg(feature = "cuda-kernels")]
    assert_eq!(v["cuda_triangle_kernels"], true);
    #[cfg(not(feature = "cuda-kernels"))]
    assert_eq!(v["cuda_triangle_kernels"], false);
    #[cfg(not(feature = "tch"))]
    assert!(v["libtorch_runtime_ok"].is_null());
}

#[test]
fn doctor_required_device_fails_closed() {
    let output = Command::new(boltr_bin())
        .args(["doctor", "--json", "--require-device", "cuda:999999"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let _: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    #[cfg(not(feature = "tch"))]
    assert!(!Command::new(boltr_bin())
        .args(["doctor", "--require-device", "cpu"])
        .status()
        .unwrap()
        .success());
}

#[test]
fn invalid_prediction_settings_fail_before_preprocessing() {
    for (flag, value) in [
        ("--sampling-steps", "1"),
        ("--diffusion-samples", "0"),
        ("--max-parallel-samples", "0"),
        ("--max-msa-seqs", "0"),
        ("--step-scale", "NaN"),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let output = Command::new(boltr_bin())
            .args([
                "predict",
                minimal_yaml_path().to_str().unwrap(),
                "--output",
                tmp.path().join("output").to_str().unwrap(),
                flag,
                value,
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{flag} {value}");
        assert!(!tmp.path().join("output").exists());
    }
}

#[test]
fn local_flag_and_env_validate_explicit_gpu_and_run_cpu_spike_without_runpod_host() {
    let dir = tempfile::tempdir().unwrap();
    let gpu_out = dir.path().join("gpu_out");
    let gpu_res = Command::new(boltr_bin())
        .env_remove("BOLTR_RUNPOD_HOST")
        .env_remove("BOLTR_RUNPOD_WORKER")
        .env_remove("RUNPOD_POD_ID")
        .env_remove("BOLTR_DEVICE")
        .args([
            "predict",
            minimal_yaml_path().to_str().unwrap(),
            "--local",
            "--device",
            "cuda:999999",
            "--output",
            gpu_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!gpu_res.status.success());
    assert!(!gpu_out.exists());

    #[cfg(feature = "tch")]
    {
        let cache_dir = dir.path().join("cache");
        fs::create_dir_all(&cache_dir).unwrap();
        fs::write(
            cache_dir.join("boltz2_hparams.json"),
            r#"{"token_s": 16, "token_z": 8}"#,
        )
        .unwrap();
        let header = br#"{"probe":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut st_bytes = Vec::with_capacity(8 + header.len() + 4);
        st_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(header);
        st_bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        fs::write(cache_dir.join("boltz2_conf.safetensors"), st_bytes).unwrap();

        let inputs_dir = dir.path().join("batch_inputs");
        fs::create_dir_all(&inputs_dir).unwrap();
        fs::write(inputs_dir.join("alpha.fa"), ">A|protein|empty\nAG\n").unwrap();
        fs::write(
            inputs_dir.join("beta.yaml"),
            "sequences:\n  - protein:\n      id: A\n      sequence: AG\n      msa: empty\n",
        )
        .unwrap();

        let batch_out = dir.path().join("batch_out");
        let run = Command::new(boltr_bin())
            .env_remove("BOLTR_RUNPOD_HOST")
            .env_remove("BOLTR_RUNPOD_WORKER")
            .env_remove("RUNPOD_POD_ID")
            .env_remove("BOLTR_DEVICE")
            .args([
                "predict",
                inputs_dir.to_str().unwrap(),
                "--local",
                "--device",
                "cpu",
                "--cache-dir",
                cache_dir.to_str().unwrap(),
                "--spike-only",
                "--preprocess",
                "off",
                "--recycling-steps",
                "1",
                "--output",
                batch_out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "local batch spike failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        for rec in ["alpha", "beta"] {
            assert!(batch_out
                .join(rec)
                .join("boltr_backend_spike_ok.txt")
                .is_file());
            let summary: serde_json::Value = serde_json::from_slice(
                &fs::read(batch_out.join(rec).join("boltr_run_summary.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(summary["device"], "cpu");
        }

        let env_out = dir.path().join("env_out");
        let env_run = Command::new(boltr_bin())
            .env_remove("BOLTR_RUNPOD_HOST")
            .env_remove("BOLTR_RUNPOD_WORKER")
            .env_remove("RUNPOD_POD_ID")
            .env_remove("BOLTR_DEVICE")
            .env("BOLTR_LOCAL", "1")
            .args([
                "predict",
                inputs_dir.join("alpha.fa").to_str().unwrap(),
                "--device",
                "auto",
                "--cache-dir",
                cache_dir.to_str().unwrap(),
                "--spike-only",
                "--preprocess",
                "off",
                "--recycling-steps",
                "0",
                "--diffusion-samples",
                "5",
                "--output",
                env_out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            env_run.status.success(),
            "BOLTR_LOCAL=1 spike failed: {}",
            String::from_utf8_lossy(&env_run.stderr)
        );
        assert!(env_out.join("boltr_backend_spike_ok.txt").is_file());
        let env_summary: serde_json::Value =
            serde_json::from_slice(&fs::read(env_out.join("boltr_run_summary.json")).unwrap())
                .unwrap();
        assert_eq!(env_summary["num_samples"], 5);
    }
}
