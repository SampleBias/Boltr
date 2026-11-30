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
    // Same `target/*/debug/` as this integration test (`deps/…` → `boltr`).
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

#[test]
fn msa_to_npz_writes_file() {
    let dir = tempfile::tempdir_in(common::test_temp_root()).unwrap();
    let a3m = dir.path().join("tiny.a3m");
    fs::write(&a3m, ">q\nACDEF\n").unwrap();
    let npz = dir.path().join("tiny.npz");

    let status = Command::new(boltr_bin())
        .args(["msa-to-npz"])
        .arg("-o")
        .arg(&npz)
        .arg(&a3m)
        .status()
        .unwrap();
    assert!(status.success());
    assert!(npz.is_file());
    let back = boltr_io::read_msa_npz_path(&npz).unwrap();
    assert_eq!(back.sequences.len(), 1);
}

#[test]
fn native_csv_bundle_matches_boltz_2_2_1_pairing_for_tied_taxa() {
    let temp = tempfile::tempdir_in(common::test_temp_root()).unwrap();
    let dir = temp.path();
    let yaml = dir.join("0.yaml");
    fs::write(&yaml, "version: 1\nsequences:\n  - protein: {id: A, sequence: AG, msa: a.csv}\n  - protein: {id: B, sequence: GS, msa: b.csv}\n").unwrap();
    fs::write(
        dir.join("a.csv"),
        "key,sequence\n-1,AaG\n91,CaS\n11,ED\n71,KH\n",
    )
    .unwrap();
    fs::write(
        dir.join("b.csv"),
        "key,sequence\n-1,GS\n11,VA\n71,WA\n91,YaaT\n",
    )
    .unwrap();

    let preprocess = || {
        Command::new(boltr_bin())
            .args(["preprocess", "--mode", "native"])
            .arg(&yaml)
            .output()
            .unwrap()
    };
    let output = preprocess();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest = boltr_io::parse_manifest_path(&dir.join("manifest.json")).unwrap();
    let input =
        boltr_io::load_input(&manifest.records[0], dir, dir, None, None, None, false).unwrap();
    assert_eq!(input.msas[&0].sequences.len(), 4);
    assert_eq!(input.msas[&1].sequences.len(), 4);
    assert_eq!(input.msas[&0].deletions, [(1, 1), (1, 1)]);
    assert_eq!(input.msas[&1].deletions, [(1, 2)]);

    // Captured from v2.2.1 construct_paired_msa with the two CSV inputs above.
    let rows = [
        [2, 9, 9, 17],
        [6, 17, 20, 18],
        [8, 5, 21, 2],
        [13, 10, 19, 2],
        [6, 17, 21, 2],
        [8, 5, 19, 2],
        [13, 10, 20, 18],
    ];
    for cap in [1, 2, 8, 2, 8] {
        let features = boltr_io::prediction_features(
            &input,
            4,
            boltr_io::InferenceEnsembleMode::Single,
            cap,
            None,
        )
        .unwrap();
        let msa = features.batch.get_i64("msa").unwrap();
        let paired = features.batch.get_i64("msa_paired").unwrap();
        let deletions = features.batch.get_f32("deletion_value").unwrap();
        let n = cap.min(rows.len());
        assert_eq!(msa.shape(), [n, 4]);
        for (i, row) in rows[..n].iter().enumerate() {
            for (j, token) in row.iter().enumerate() {
                assert_eq!(msa[[i, j]], *token);
                assert_eq!(paired[[i, j]], i64::from(i < 4));
                let value = if (i, j) == (0, 1) { 0.505_404_6 } else { 0.0 };
                assert!((deletions[[i, j]] - value).abs() < 1e-6);
            }
        }
    }

    let artifacts = [
        "0.npz",
        "1.npz",
        "2.npz",
        "manifest.json",
        ".boltr_bundle_identity.json",
    ];
    let original = artifacts.map(|name| fs::read(dir.join(name)).unwrap());
    fs::write(dir.join("a.csv"), "key,sequence\n-1,AG\n1,KH\n").unwrap();
    fs::write(dir.join("b.csv"), "key,sequence\n").unwrap();
    let failed = preprocess();
    assert!(!failed.status.success());
    let error = String::from_utf8_lossy(&failed.stderr);
    assert!(
        error.contains("b.csv") && error.contains("no query row"),
        "{error}"
    );
    for (name, bytes) in artifacts.iter().zip(original) {
        assert_eq!(fs::read(dir.join(name)).unwrap(), bytes);
    }
}
