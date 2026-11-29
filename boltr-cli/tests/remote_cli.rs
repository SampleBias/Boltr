#![cfg(unix)]
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

struct MockWorker {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    bin: PathBuf,
}

fn executable(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

impl MockWorker {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("worker's space");
        fs::create_dir(&root).unwrap();
        let bin = tmp.path().join("bin");
        fs::create_dir(&bin).unwrap();
        executable(
            &bin.join("ssh"),
            r#"#!/bin/sh
for script do :; done
case "$script" in
  *'tar -cf - .'*) if [ -n "$DROP_DOWNLOAD" ]; then printf truncated; exit 71; fi ;;
esac
exec sh -c "$script"
"#,
        );
        executable(
            &bin.join("worker"),
            r#"#!/bin/sh
set -eu
if [ "$1" = doctor ]; then
    test "$3" = --require-device && test "$4" = cuda
    exit "${PREFLIGHT_RC:-0}"
fi
test "$1" = predict && test "$BOLTR_RUNPOD_WORKER" = 1 && test "$BOLTR_DEVICE" = cuda
input=$2; shift 2
test "$1" = --output; out=$2; shift 2
mkdir -p "$out"
echo called >> "$BOLTR_RUNPOD_WORKDIR/invocations"
cp "$input" "$out/input.yaml"
printf '%s\n' "$@" > "$out/argv"
echo "worker diagnostic"
exit "${EXAMPLE_RC:-0}"
"#,
        );
        Self {
            _tmp: tmp,
            root,
            bin,
        }
    }

    fn command(&self) -> Command {
        let mut paths = vec![self.bin.clone()];
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_boltr"));
        cmd.env("PATH", std::env::join_paths(paths).unwrap())
            .env_remove("RUNPOD_POD_ID")
            .env_remove("BOLTR_RUNPOD_WORKER")
            .env_remove("BOLTR_DEVICE")
            .env("BOLTR_RUNPOD_HOST", "mock")
            .env("BOLTR_RUNPOD_WORKDIR", &self.root)
            .env("BOLTR_RUNPOD_BOLTR", self.bin.join("worker"))
            .env("BOLTR_RUNPOD_TRANSFER_RETRIES", "0")
            .env("BOLTR_RUNPOD_PREDICT_TIMEOUT_SECS", "8");
        cmd
    }
    fn job_id(&self) -> String {
        let items = fs::read_dir(self.root.join("jobs"))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(items.len(), 1);
        items[0].file_name().to_str().unwrap().into()
    }
}

#[test]
fn fetch_recovers_interrupted_transfer_without_resubmitting() {
    let mock = MockWorker::new();
    let yaml = mock.root.join("case.yaml");
    fs::write(
        &yaml,
        "sequences:\n  - protein: {id: A, sequence: AG, msa: side.a3m}\npredict_args: {diffusion_samples: 2}\n",
    )
    .unwrap();
    fs::write(mock.root.join("side.a3m"), ">q\nAG\n").unwrap();
    fs::write(mock.root.join("private.txt"), "unrelated").unwrap();
    boltr_io::write_native_preprocess_bundle(&yaml, &mock.root, None, None, None).unwrap();
    let out = mock.root.join("out");
    let first = mock
        .command()
        .env("DROP_DOWNLOAD", "1")
        .arg("predict")
        .arg(&yaml)
        .arg("-o")
        .arg(&out)
        .args([
            "--seed",
            "123",
            "--write-full-pae",
            "--preprocess",
            "off",
            "--preprocess-bolt-arg=--foo=hello world",
        ])
        .output()
        .unwrap();
    assert!(!first.status.success());
    assert!(!out.exists());
    let id = mock.job_id();
    let stage = mock.root.join("jobs").join(&id).join("input/record-0");
    assert_eq!(
        boltr_io::verified_bundle_record_id(&stage.join("case.yaml"), &stage).unwrap(),
        "case"
    );
    assert_eq!(
        fs::read(stage.join("case.yaml")).unwrap(),
        fs::read(&yaml).unwrap()
    );
    assert!(!stage.join("private.txt").exists());
    let second = mock
        .command()
        .args(["fetch", &id, "--output"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(
        fs::read_to_string(mock.root.join("invocations")).unwrap(),
        "called\n"
    );
    let argv = fs::read_to_string(out.join("argv")).unwrap();
    assert!(!argv.contains("--diffusion-samples"));
    for arg in [
        "--seed=123",
        "--write-full-pae",
        "--device=cuda",
        "--preprocess-bolt-arg=--foo=hello world",
    ] {
        assert!(argv.lines().any(|a| a == arg), "missing {arg} in {argv}");
    }
    let third = mock
        .command()
        .args(["fetch", &id, "--output"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(!third.status.success());
    assert!(out.join("worker.log").is_file());
}

#[test]
fn failed_prediction_returns_worker_status_and_diagnostics() {
    let mock = MockWorker::new();
    let input = mock.root.join("case.fa");
    fs::write(&input, ">A|protein|empty\nAG\n").unwrap();
    let out = mock.root.join("out");
    let failed = mock
        .command()
        .env("EXAMPLE_RC", "23")
        .arg("predict")
        .arg(&input)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(
        failed.status.code(),
        Some(23),
        "{}",
        String::from_utf8_lossy(&failed.stderr)
    );
    assert!(String::from_utf8_lossy(&failed.stdout).contains("worker diagnostic"));
    assert!(fs::read_to_string(out.join("worker.log"))
        .unwrap()
        .contains("worker diagnostic"));
    assert_eq!(
        boltr_io::parse_input_path(out.join("input.yaml"))
            .unwrap()
            .summary_chain_ids(),
        vec!["A"]
    );
}

#[test]
fn failed_preflight_does_not_submit() {
    let mock = MockWorker::new();
    let input = mock.root.join("case.fa");
    fs::write(&input, ">A|protein|empty\nAG\n").unwrap();
    let failed = mock
        .command()
        .env("PREFLIGHT_RC", "1")
        .arg("predict")
        .arg(&input)
        .arg("-o")
        .arg(mock.root.join("out"))
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(!mock.root.join("jobs").exists());
}

#[test]
fn directory_submission_relocates_declared_assets_and_preserves_record_outputs() {
    let mock = MockWorker::new();
    let inputs = mock.root.join("inputs");
    let extras = mock.root.join("chemistry");
    fs::create_dir(&inputs).unwrap();
    fs::create_dir(&extras).unwrap();
    fs::write(extras.join("ALA.json"), "{}").unwrap();
    fs::write(extras.join("unrelated.txt"), "private").unwrap();
    fs::write(mock.root.join("alignment.a3m"), ">A\nAG\n").unwrap();
    fs::write(inputs.join("template.cif"), "data_test").unwrap();
    fs::write(inputs.join("unused.pdb"), "unrelated").unwrap();
    fs::write(inputs.join("one.fa"), ">A|protein|empty\nAG\n").unwrap();
    fs::write(inputs.join("two.yaml"),
        "sequences:\n  - protein: {id: A, sequence: AG, msa: ../alignment.a3m}\ntemplates:\n  - cif: template.cif\n").unwrap();
    let out = mock.root.join("results");
    let result = mock
        .command()
        .arg("predict")
        .arg(&inputs)
        .arg("--output")
        .arg(&out)
        .arg("--extra-mols-dir")
        .arg(&extras)
        .args(["--method", "electron microscopy"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let staged = mock.root.join("jobs").join(mock.job_id()).join("input");
    let record = staged.join("record-1");
    let yaml = boltr_io::parse_input_path(record.join("two.yaml")).unwrap();
    let msa = PathBuf::from(&yaml.protein_msa_paths()[0].1);
    assert_eq!(fs::read(record.join(&msa)).unwrap(), b">A\nAG\n");
    assert!(msa.starts_with(".boltr-assets"));
    assert!(record.join("template.cif").is_file());
    assert!(!record.join("unused.pdb").exists());
    assert!(staged.join("extra-mols-dir/ALA.json").is_file());
    assert!(!staged.join("extra-mols-dir/unrelated.txt").exists());
    for name in ["one", "two"] {
        let argv = fs::read_to_string(out.join(name).join("argv")).unwrap();
        assert!(argv.lines().any(|s| s == "--method=electron microscopy"));
        assert!(argv.contains(&format!(
            "--extra-mols-dir={}",
            staged.join("extra-mols-dir").display()
        )));
    }
}
