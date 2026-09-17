//! Tests for preprocess bundle discovery and native writer.

use boltr_io::{
    canonical_yaml_parent, copy_flat_preprocess_bundle, copy_msa_a3m_to_output,
    find_boltz_manifest_path, native_msa_is_resolved, parse_input_path, parse_manifest_path,
    preprocess_bundle_ready, validate_native_eligible, write_native_preprocess_bundle,
};
use std::fs;

#[test]
fn cache_rejects_a_larger_msa_request_than_its_preprocessing_cap() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("case.yaml");
    fs::write(
        &yaml,
        "version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: AA\n      msa: empty\n",
    )
    .unwrap();
    write_native_preprocess_bundle(&yaml, tmp.path(), None, Some(2), None).unwrap();
    for cap in [1, 2] {
        assert!(boltr_io::preprocess_bundle_ready_with_msa_limit(&yaml, false, Some(cap)).unwrap());
    }
    assert!(!boltr_io::preprocess_bundle_ready_with_msa_limit(&yaml, false, Some(3)).unwrap());
}

#[test]
fn find_manifest_prefers_boltz_results_stem() {
    let tmp = tempfile::tempdir().unwrap();
    let stem = "case1";
    let processed = tmp
        .path()
        .join(format!("boltz_results_{stem}"))
        .join("processed");
    fs::create_dir_all(processed.join("structures")).unwrap();
    let manifest_path = processed.join("manifest.json");
    let npz = processed.join("structures").join("rec1.npz");
    fs::write(
        &manifest_path,
        r#"{"records":[{"id":"rec1","structure":{},"chains":[{"chain_id":0,"chain_name":"A","mol_type":0,"cluster_id":0,"msa_id":0,"num_residues":1,"valid":true}],"interfaces":[]}]}"#,
    )
    .unwrap();
    fs::write(&npz, b"x").unwrap();
    let found = find_boltz_manifest_path(tmp.path(), stem).unwrap();
    assert_eq!(found, manifest_path);
}

#[test]
fn find_manifest_prefers_processed_stem() {
    let tmp = tempfile::tempdir().unwrap();
    let stem = "case1";
    let processed = tmp.path().join("processed").join(stem);
    fs::create_dir_all(&processed).unwrap();
    let manifest_path = processed.join("manifest.json");
    let npz = processed.join("rec1.npz");
    fs::write(
        &manifest_path,
        r#"{"records":[{"id":"rec1","structure":{},"chains":[{"chain_id":0,"chain_name":"A","mol_type":0,"cluster_id":0,"msa_id":0,"num_residues":1,"valid":true}],"interfaces":[]}]}"#,
    )
    .unwrap();
    fs::write(&npz, b"x").unwrap();
    let found = find_boltz_manifest_path(tmp.path(), stem).unwrap();
    assert_eq!(found, manifest_path);
}

#[test]
fn copy_flat_bundle_copies_npz() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        src.join("manifest.json"),
        r#"{"records":[{"id":"r1","structure":{},"chains":[{"chain_id":0,"chain_name":"A","mol_type":0,"cluster_id":0,"msa_id":0,"num_residues":1,"valid":true}],"interfaces":[]}]}"#,
    )
    .unwrap();
    fs::write(src.join("r1.npz"), b"npz").unwrap();
    fs::write(src.join("0.npz"), b"msa").unwrap();
    let dst = tmp.path().join("dst");
    copy_flat_preprocess_bundle(&src.join("manifest.json"), &dst, false).unwrap();
    assert!(dst.join("manifest.json").is_file());
    assert_eq!(fs::read(dst.join("r1.npz")).unwrap(), b"npz");
    assert_eq!(fs::read(dst.join("0.npz")).unwrap(), b"msa");
}

#[test]
fn copy_flat_bundle_copies_from_structures_and_msa_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("src");
    fs::create_dir_all(src.join("structures")).unwrap();
    fs::create_dir_all(src.join("msa")).unwrap();
    fs::write(
        src.join("manifest.json"),
        r#"{"records":[{"id":"r1","structure":{},"chains":[{"chain_id":0,"chain_name":"A","mol_type":0,"cluster_id":0,"msa_id":0,"num_residues":1,"valid":true}],"interfaces":[]}]}"#,
    )
    .unwrap();
    fs::write(src.join("structures").join("r1.npz"), b"npz").unwrap();
    fs::write(src.join("msa").join("0.npz"), b"msa").unwrap();
    let dst = tmp.path().join("dst");
    copy_flat_preprocess_bundle(&src.join("manifest.json"), &dst, false).unwrap();
    assert_eq!(fs::read(dst.join("r1.npz")).unwrap(), b"npz");
    assert_eq!(fs::read(dst.join("0.npz")).unwrap(), b"msa");
}

#[test]
fn validate_native_eligible_accepts_empty_templates_and_constraints() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("x.yaml");
    fs::write(
        &yaml,
        r#"sequences:
  - protein:
      id: A
      sequence: "A"
templates: []
constraints: []
"#,
    )
    .unwrap();
    let parsed = parse_input_path(&yaml).unwrap();
    assert!(validate_native_eligible(&parsed).is_ok());
}

#[test]
fn copy_flat_bundle_copies_a3m_sidecars() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("src");
    fs::create_dir_all(src.join("msa")).unwrap();
    fs::write(
        src.join("manifest.json"),
        r#"{"records":[{"id":"r1","structure":{},"chains":[{"chain_id":0,"chain_name":"A","mol_type":0,"cluster_id":0,"msa_id":0,"num_residues":1,"valid":true}],"interfaces":[]}]}"#,
    )
    .unwrap();
    fs::write(src.join("r1.npz"), b"npz").unwrap();
    fs::write(src.join("0.npz"), b"msa").unwrap();
    fs::write(src.join("msa").join("A.a3m"), b">A\nA\n").unwrap();
    let dst = tmp.path().join("dst");
    copy_flat_preprocess_bundle(&src.join("manifest.json"), &dst, false).unwrap();
    assert_eq!(fs::read(dst.join("msa").join("A.a3m")).unwrap(), b">A\nA\n");
}

#[test]
fn preprocess_bundle_ready_detects_missing_npz() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("in.yaml");
    fs::write(
        &yaml,
        r#"sequences:
  - protein:
      id: A
      sequence: "A"
"#,
    )
    .unwrap();
    fs::write(
        tmp.path().join("manifest.json"),
        r#"{"records":[{"id":"rec1","structure":{},"chains":[{"chain_id":0,"chain_name":"A","mol_type":0,"cluster_id":0,"msa_id":0,"num_residues":1,"valid":true}],"interfaces":[]}]}"#,
    )
    .unwrap();
    assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
}

#[test]
fn canonical_yaml_parent_matches_native_writer() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("t.yaml");
    fs::write(
        &yaml,
        r#"sequences:
  - protein:
      id: A
      sequence: "A"
      msa: empty
"#,
    )
    .unwrap();
    write_native_preprocess_bundle(&yaml, tmp.path(), Some("rec_x"), Some(16), None).unwrap();
    let parent = canonical_yaml_parent(&yaml).unwrap();
    assert_eq!(parent, tmp.path().canonicalize().unwrap());
    assert!(preprocess_bundle_ready(&yaml, false).unwrap());
}

fn native_test_bundle() -> (tempfile::TempDir, std::path::PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("input.yaml");
    fs::write(
        &yaml,
        "sequences:\n  - protein:\n      id: A\n      sequence: AK\n      msa: empty\n",
    )
    .unwrap();
    write_native_preprocess_bundle(&yaml, tmp.path(), None, Some(16), None).unwrap();
    (tmp, yaml)
}

#[test]
fn bundle_identity_rejects_different_yaml_and_in_place_edits() {
    let (tmp, yaml) = native_test_bundle();
    assert!(preprocess_bundle_ready(&yaml, false).unwrap());
    let other = tmp.path().join("other.yaml");
    fs::copy(&yaml, &other).unwrap();
    assert!(!preprocess_bundle_ready(&other, false).unwrap());
    fs::write(
        &yaml,
        "sequences:\n  - protein:\n      id: A\n      sequence: WW\n      msa: empty\n",
    )
    .unwrap();
    assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
}

#[test]
fn bundle_identity_rejects_corrupt_artifacts_and_missing_receipt() {
    let (tmp, yaml) = native_test_bundle();
    fs::write(tmp.path().join("0.npz"), "corrupted").unwrap();
    assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
    write_native_preprocess_bundle(&yaml, tmp.path(), None, Some(16), None).unwrap();
    assert!(preprocess_bundle_ready(&yaml, false).unwrap());
    fs::remove_file(tmp.path().join(".boltr_bundle_identity.json")).unwrap();
    assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
}

#[test]
fn bundle_identity_hashes_referenced_msa_contents() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("input.yaml");
    let msa = tmp.path().join("custom.a3m");
    fs::write(
        &yaml,
        "sequences:\n  - protein:\n      id: A\n      sequence: AK\n      msa: custom.a3m\n",
    )
    .unwrap();
    fs::write(&msa, ">query\nAK\n>hit\nAR\n").unwrap();
    write_native_preprocess_bundle(&yaml, tmp.path(), None, Some(16), None).unwrap();
    assert!(preprocess_bundle_ready(&yaml, false).unwrap());
    fs::write(&msa, ">query\nAK\n>hit\nAW\n").unwrap();
    assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
}

#[test]
fn bundle_identity_rejects_new_or_changed_molecule_assets() {
    let (tmp, yaml) = native_test_bundle();
    fs::create_dir(tmp.path().join("mols")).unwrap();
    fs::write(tmp.path().join("mols/LYS.json"), "{}").unwrap();
    assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
}

#[test]
fn copy_msa_a3m_to_output_roundtrip() {
    let tmp = tempfile::tempdir().unwrap();
    fs::create_dir_all(tmp.path().join("msa")).unwrap();
    fs::write(tmp.path().join("msa").join("A.a3m"), b"m").unwrap();
    let out = tmp.path().join("out");
    copy_msa_a3m_to_output(tmp.path(), &out).unwrap();
    assert_eq!(fs::read(out.join("msa").join("A.a3m")).unwrap(), b"m");
}

#[test]
fn native_bundle_writes_manifest_and_structure() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("t.yaml");
    fs::write(
        &yaml,
        r#"sequences:
  - protein:
      id: A
      sequence: "A"
      msa: empty
"#,
    )
    .unwrap();
    write_native_preprocess_bundle(&yaml, tmp.path(), Some("rec_x"), Some(16), None).unwrap();
    let m = parse_manifest_path(&tmp.path().join("manifest.json")).unwrap();
    assert_eq!(m.records[0].id, "rec_x");
    assert!(tmp.path().join("rec_x.npz").is_file());
    assert!(tmp.path().join("0.npz").is_file());
}

#[test]
fn native_bundle_refuses_implicit_empty_msa() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("t.yaml");
    fs::write(
        &yaml,
        r#"sequences:
  - protein:
      id: A
      sequence: "A"
"#,
    )
    .unwrap();
    let parsed = parse_input_path(&yaml).unwrap();
    assert!(validate_native_eligible(&parsed).is_ok());
    assert!(!native_msa_is_resolved(&parsed, None));
    let err = write_native_preprocess_bundle(&yaml, tmp.path(), Some("rec_x"), Some(16), None)
        .expect_err("silent empty MSA must fail");
    assert!(
        err.to_string().contains("refuses silent empty MSAs"),
        "unexpected error: {err}"
    );
}

#[test]
fn native_bundle_uses_fetched_a3m_when_msa_omitted() {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("t.yaml");
    fs::write(
        &yaml,
        r#"sequences:
  - protein:
      id: A
      sequence: "A"
"#,
    )
    .unwrap();
    let msa_dir = tmp.path().join("msa");
    fs::create_dir_all(&msa_dir).unwrap();
    fs::write(msa_dir.join("A.a3m"), b">A\nA\n").unwrap();
    let parsed = parse_input_path(&yaml).unwrap();
    assert!(native_msa_is_resolved(&parsed, Some(&msa_dir)));
    write_native_preprocess_bundle(&yaml, tmp.path(), Some("rec_x"), Some(16), Some(&msa_dir))
        .unwrap();
    assert!(tmp.path().join("0.npz").is_file());
}
