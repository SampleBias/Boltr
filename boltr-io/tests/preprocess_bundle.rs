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

#[test]
fn native_bundle_preserves_atom_mappings_and_chain_local_msa_positions() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let yaml = dir.join("complex.yaml");
    fs::write(
        &yaml,
        "sequences:
  - protein:
      id: A
      sequence: AG
      msa: empty
  - protein:
      id: B
      sequence: S
      msa: empty
",
    )
    .unwrap();
    write_native_preprocess_bundle(&yaml, dir, None, None, None).unwrap();
    let manifest = parse_manifest_path(&dir.join("manifest.json")).unwrap();
    let input =
        boltr_io::load_input(&manifest.records[0], dir, dir, None, None, None, false).unwrap();

    // Every token must select an atom in its own residue. Gly uses CA for both mappings.
    let features = boltr_io::atom_features_from_inference_input(&input);
    for (row, (center, disto)) in [(1, 4), (6, 6), (10, 13)].into_iter().enumerate() {
        assert_eq!(features.token_to_center_atom[[row, center]], 1.0);
        assert_eq!(features.token_to_rep_atom[[row, disto]], 1.0);
    }

    let msa = boltr_io::msa_features_from_inference_input(&input);
    let expected = ['A', 'G', 'S']
        .map(|c| i64::from(boltr_io::boltz_const::prot_letter_to_token_id(c).unwrap()));
    assert_eq!(msa.msa.row(0).to_vec(), expected.to_vec());
}

#[test]
fn pre_index_fix_receipts_require_regeneration() {
    let (dir, yaml) = native_test_bundle();
    let path = dir.path().join(".boltr_bundle_identity.json");
    let mut legacy: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    legacy["version"] = 1.into();
    legacy.as_object_mut().unwrap().remove("source");
    fs::write(path, serde_json::to_vec(&legacy).unwrap()).unwrap();
    assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
}

#[test]
fn repeated_entities_keep_copy_indices_and_cyclic_periods_through_tokenization() {
    let dir = tempfile::tempdir().unwrap();
    let yaml = dir.path().join("copies.yaml");
    fs::write(
        &yaml,
        "sequences:
  - protein: {id: [A, B], sequence: AGS, cyclic: true, msa: empty}
  - protein: {id: X, sequence: W, msa: empty}
  - protein: {id: C, sequence: AGS, cyclic: false, msa: empty}
",
    )
    .unwrap();
    write_native_preprocess_bundle(&yaml, dir.path(), None, None, None).unwrap();
    let manifest = parse_manifest_path(&dir.path().join("manifest.json")).unwrap();
    let record = &manifest.records[0];
    let input =
        boltr_io::load_input(record, dir.path(), dir.path(), None, None, None, false).unwrap();
    let expected = [
        ("A", 0, 0, 0, 3),
        ("B", 1, 0, 1, 3),
        ("C", 2, 0, 2, 3),
        ("X", 3, 1, 0, 0),
    ];
    assert_eq!(record.chains.len(), expected.len());
    assert_eq!(input.structure.chains.len(), expected.len());
    let (tokens, _) = boltr_io::tokenize::boltz2::tokenize_structure(&input.structure, None);
    for (i, (name, asym, entity, sym, period)) in expected.into_iter().enumerate() {
        let chain = &input.structure.chains[i];
        assert_eq!(
            (
                chain.name.as_str(),
                chain.asym_id,
                chain.entity_id,
                chain.sym_id,
                chain.cyclic_period
            ),
            (name, asym, entity, sym, period)
        );
        let info = &record.chains[i];
        assert_eq!((info.chain_name.as_str(), info.chain_id), (name, asym));
        assert_eq!(info.entity_id, Some(entity.into()));
        assert_eq!(info.msa_id, entity);
        let chain_tokens: Vec<_> = tokens.iter().filter(|t| t.asym_id == asym).collect();
        assert_eq!(chain_tokens.len(), chain.res_num as usize);
        assert!(chain_tokens
            .iter()
            .all(|t| (t.entity_id, t.sym_id, t.cyclic_period) == (entity, sym, period)));
    }
}

#[test]
fn conflicting_msas_for_copies_fail_before_publishing_a_bundle() {
    let dir = tempfile::tempdir().unwrap();
    let yaml = dir.path().join("copies.yaml");
    fs::write(
        &yaml,
        "sequences:
  - protein: {id: A, sequence: AGS, msa: empty}
  - protein: {id: B, sequence: AGS, msa: other.a3m}
",
    )
    .unwrap();
    let err = write_native_preprocess_bundle(&yaml, dir.path(), None, None, None).unwrap_err();
    assert!(err.to_string().contains("must share the same MSA"), "{err}");
    assert!(!dir.path().join("copies.npz").exists());
    assert!(!dir.path().join(".boltr_bundle_identity.json").exists());
}

#[test]
fn version_two_receipts_are_reusable_only_for_upstream_bundles() {
    let (dir, yaml) = native_test_bundle();
    let path = dir.path().join(".boltr_bundle_identity.json");
    let mut receipt: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let record = receipt["record_id"].as_str().unwrap().to_owned();
    assert_eq!(receipt["version"], 4);
    for version in [2, 3] {
        receipt["version"] = version.into();
        fs::write(&path, serde_json::to_vec(&receipt).unwrap()).unwrap();
        assert!(!preprocess_bundle_ready(&yaml, false).unwrap());
    }

    boltr_io::write_upstream_bundle_identity(&yaml, dir.path(), &record, None).unwrap();
    let upstream: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(upstream["version"], 2);
    assert!(preprocess_bundle_ready(&yaml, false).unwrap());
}
