//! Always-on checks for the prediction parity fixture matrix.
//!
//! Full GPU/Boltz comparison is opt-in (`BOLTR_RUN_PREDICT_PARITY=1`); this file only
//! asserts the checked-in YAML/CIF/manifest stay consistent.

use std::fs;
use std::path::PathBuf;

use boltr_io::{
    native_msa_is_resolved, parse_input_path, validate_native_eligible, NativePreprocessError,
};

fn parity_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity")
}

fn load_manifest() -> serde_json::Value {
    let path = parity_dir().join("manifest.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).expect("parity manifest.json")
}

#[test]
fn parity_manifest_lists_the_four_fixtures() {
    let manifest = load_manifest();
    let fixtures = manifest["fixtures"].as_array().expect("fixtures array");
    let ids: Vec<&str> = fixtures
        .iter()
        .map(|f| f["id"].as_str().expect("id"))
        .collect();
    assert_eq!(
        ids,
        [
            "protein_minimal",
            "protein_ligand_affinity",
            "template_complex",
            "constrained_complex"
        ]
    );
}

#[test]
fn parity_fixtures_parse_and_match_manifest() {
    let dir = parity_dir();
    let manifest = load_manifest();
    for fixture in manifest["fixtures"].as_array().unwrap() {
        let id = fixture["id"].as_str().unwrap();
        let yaml_name = fixture["yaml"].as_str().unwrap();
        let yaml_path = dir.join(yaml_name);
        assert!(
            yaml_path.is_file(),
            "missing {id} yaml {}",
            yaml_path.display()
        );
        for sidecar in fixture["sidecars"].as_array().into_iter().flatten() {
            let name = sidecar.as_str().unwrap();
            let p = dir.join(name);
            assert!(p.is_file(), "missing {id} sidecar {}", p.display());
        }

        let input = parse_input_path(&yaml_path).unwrap_or_else(|e| panic!("parse {id}: {e}"));
        let native_ok =
            validate_native_eligible(&input).is_ok() && native_msa_is_resolved(&input, None);
        assert_eq!(
            native_ok,
            fixture["native_eligible"].as_bool().unwrap(),
            "{id} native_eligible"
        );
        assert_eq!(
            !input.template_entries().is_empty(),
            fixture["has_templates"].as_bool().unwrap(),
            "{id} has_templates"
        );
        assert_eq!(
            input.constraints.as_ref().is_some_and(|c| !c.is_empty()),
            fixture["has_constraints"].as_bool().unwrap(),
            "{id} has_constraints"
        );
        assert_eq!(
            input.affinity_binder().is_some(),
            fixture["has_affinity"].as_bool().unwrap(),
            "{id} has_affinity"
        );
    }
}

#[test]
fn protein_minimal_is_native_eligible_with_explicit_empty_msa() {
    let input = parse_input_path(parity_dir().join("protein_minimal.yaml")).unwrap();
    validate_native_eligible(&input).unwrap();
    assert!(native_msa_is_resolved(&input, None));
}

#[test]
fn ligand_template_and_constraint_fixtures_are_not_native() {
    for name in [
        "protein_ligand_affinity.yaml",
        "template_complex.yaml",
        "constrained_complex.yaml",
    ] {
        let input = parse_input_path(parity_dir().join(name)).unwrap();
        let err = validate_native_eligible(&input).expect_err(name);
        assert!(
            matches!(
                err,
                NativePreprocessError::LigandOrNucleicAcid
                    | NativePreprocessError::TemplatesOrConstraintsInYaml
            ),
            "{name}: {err}"
        );
    }
}
