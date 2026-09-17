use boltr_io::*;

#[test]
fn unnamed_legacy_smoke_atoms_are_not_production_chemistry() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/load_input_smoke");
    let manifest = parse_manifest_path(&dir.join("manifest.json")).unwrap();
    let input = load_input(&manifest.records[0], &dir, &dir, None, None, None, false).unwrap();
    assert!(input
        .structure
        .atoms
        .iter()
        .all(|atom| atom.name.is_empty()));
    assert!(validate_inference_chemistry(&input).is_err());
}

fn input_for(sequence: &str) -> (tempfile::TempDir, Boltz2InferenceInput) {
    let tmp = tempfile::tempdir().unwrap();
    let yaml = tmp.path().join("input.yaml");
    std::fs::write(
        &yaml,
        format!(
            "sequences:\n  - protein:\n      id: A\n      sequence: {sequence}\n      msa: empty\n"
        ),
    )
    .unwrap();
    write_native_preprocess_bundle(&yaml, tmp.path(), None, Some(32), None).unwrap();
    let manifest = parse_manifest_path(&tmp.path().join("manifest.json")).unwrap();
    let input = load_input(
        &manifest.records[0],
        tmp.path(),
        tmp.path(),
        None,
        None,
        None,
        false,
    )
    .unwrap();
    (tmp, input)
}

#[test]
fn production_refuses_placeholder_lysine_chemistry() {
    let (_tmp, input) = input_for("AK");
    let err = validate_inference_chemistry(&input)
        .unwrap_err()
        .to_string();
    assert!(err.contains("LYS"));
    assert!(err.contains("placeholder"));
}

#[test]
fn exact_ala_reference_respects_atom_names_and_order() {
    let (_tmp, input) = input_for("AA");
    validate_inference_chemistry(&input).unwrap();
    let provider = StandardAminoAcidRefData::new();
    let original = provider
        .get_ref_data("ALA", &["N", "CA", "C", "O", "CB"])
        .unwrap();
    let reordered = provider.get_ref_data("ALA", &["O", "N"]).unwrap();
    assert_eq!(reordered.atomic_nums, vec![8, 7]);
    assert_eq!(
        reordered.conformer_pos,
        vec![original.conformer_pos[3], original.conformer_pos[0]]
    );
    assert!(provider.get_ref_data("ALA", &["MISSING"]).is_none());
}

#[test]
fn explicit_chemistry_overrides_canonical_placeholders_and_is_validated() {
    let (_tmp, mut input) = input_for("K");
    let atoms = input
        .structure
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| CcdAtom {
            name: atom.name.clone(),
            atomic_num: if atom.name.starts_with('N') { 7 } else { 6 },
            formal_charge: if atom.name == "NZ" { 1 } else { 0 },
            leaving_atom: false,
            conformer_coords: [i as f32, 1.0, 2.0],
            chirality_tag: "CHI_UNSPECIFIED".into(),
        })
        .collect();
    let mut mol = CcdMolData::new("LYS".into(), atoms, vec![]);
    let mut mols = CcdMolProvider::new();
    mols.insert(mol.clone());
    input.extra_mols = Some(mols);
    validate_inference_chemistry(&input).unwrap();
    let standard = StandardAminoAcidRefData::new();
    let provider = InferenceAtomRefProvider {
        standard: &standard,
        extra_mols: input.extra_mols.as_ref(),
    };
    let data = provider.get_ref_data("LYS", &["NZ", "CG"]).unwrap();
    assert_eq!(data.charges[0], 1.0);
    assert_ne!(data.conformer_pos[1], [0.0; 3]);
    mol.atoms[0].conformer_coords[0] = f32::NAN;
    input.extra_mols.as_mut().unwrap().insert(mol);
    assert!(validate_inference_chemistry(&input).is_err());
}

#[test]
fn explicit_missing_or_corrupt_constraints_fail() {
    let (tmp, input) = input_for("A");
    let cons = tmp.path().join("constraints");
    std::fs::create_dir(&cons).unwrap();
    for content in [None, Some("corrupt")] {
        if let Some(content) = content {
            std::fs::write(cons.join("input.npz"), content).unwrap();
        }
        assert!(load_input(
            &input.record,
            tmp.path(),
            tmp.path(),
            Some(&cons),
            None,
            None,
            false
        )
        .is_err());
    }
}

#[test]
fn runtime_msa_limit_is_honored() {
    let (_tmp, mut input) = input_for("AA");
    input.msas.insert(
        0,
        parse_a3m_str(">q\nAA\n>one\nAC\n>two\nAD\n>three\nAE\n", None).unwrap(),
    );
    let features = msa_features_from_inference_input_with_limit(&input, 2);
    assert_eq!(features.msa.shape()[0], 2);
}
