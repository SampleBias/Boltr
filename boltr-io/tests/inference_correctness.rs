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

fn assert_tensor_eq(key: &str, actual: &FeatureTensor, expected: &FeatureTensor) {
    match (actual, expected) {
        (FeatureTensor::F32(a), FeatureTensor::F32(b)) => assert_eq!(a, b, "{key}"),
        (FeatureTensor::I64(a), FeatureTensor::I64(b)) => assert_eq!(a, b, "{key}"),
        (FeatureTensor::I32(a), FeatureTensor::I32(b)) => assert_eq!(a, b, "{key}"),
        _ => panic!("{key} changed dtype"),
    }
}

#[test]
fn prediction_features_match_all_retained_tensors_and_excluded_arrays() {
    let (_tmp, mut input) = input_for("AAAAAAAA");
    input.msas.insert(
        0,
        parse_a3m_str(">q\nAAAAAAAA\n>one\nACACACAC\n>two\nADADADAD\n", None).unwrap(),
    );
    for real_template in [false, true] {
        if real_template {
            input.record.templates = Some(serde_json::from_str(
                r#"[{"name":"identity","query_chain":"A","query_st":1,"query_en":3,"template_chain":"A","template_st":1,"template_en":3}]"#
            ).unwrap());
            input.templates = Some([("identity".to_owned(), input.structure.clone())].into());
        }
        for ensemble in [InferenceEnsembleMode::Single, InferenceEnsembleMode::Multi] {
            let prepared = prediction_features(&input, 4, ensemble, 2, None).unwrap();
            let (tokens, _) = tokenize_structure(&input.structure, None);
            assert_eq!(prepared.tokens, tokens);
            assert!(!prepared.batch.tensors.contains_key("disto_target"));
            let mut diagnostic = inference_feature_batch_with_msa_limit(&input, 4, ensemble, 2);
            let dense = diagnostic.get_f32("disto_target").unwrap();
            let ensemble_count = ensemble_features_for_inference_mode(ensemble, &input.structure)
                .ensemble_ref_idxs
                .len();
            assert_eq!(
                dense.shape(),
                [tokens.len(), tokens.len(), ensemble_count, 64]
            );
            diagnostic.tensors.remove("disto_target");
            let actual = collate_single_inference_batch(prepared.batch);
            let expected = collate_inference_batches(&[diagnostic], 0., 0, 0).unwrap();
            assert_eq!(actual.batch.tensors.len(), expected.batch.tensors.len());
            for (key, tensor) in &expected.batch.tensors {
                assert_tensor_eq(key, &actual.batch.tensors[key], tensor);
            }
            assert_eq!(actual.excluded.len(), expected.excluded.len());
            for (key, tensors) in &expected.excluded {
                assert_eq!(actual.excluded[key].len(), 1);
                assert_tensor_eq(key, &actual.excluded[key][0], &tensors[0]);
            }
            let mask = actual.batch.get_f32("template_mask").unwrap();
            assert_eq!(mask.shape(), [1, 4, 8]);
            assert_eq!(mask.iter().any(|&m| m > 0.), real_template);
            assert_eq!(actual.batch.get_i64("msa").unwrap().shape()[1], 2);
        }
    }
    input.record.templates.as_mut().unwrap()[0]
        .query_chain
        .clear();
    let invalid = prediction_features(&input, 4, InferenceEnsembleMode::Single, 2, None);
    assert!(invalid
        .err()
        .unwrap()
        .to_string()
        .contains("query-chain alignment"));
}

#[test]
fn prediction_method_override_and_metadata_follow_boltz_defaults() {
    let (_tmp, mut input) = input_for("AA");
    for (metadata, override_, expected) in [
        (None, None, 1),
        (Some("unrecognized metadata"), None, 1),
        (Some("OTHER"), None, 4),
        (Some("Solution Nmr"), None, 3),
        (Some("SOLUTION NMR"), Some("Electron Microscopy"), 2),
    ] {
        input.record.structure.method = metadata.map(str::to_owned);
        let prepared =
            prediction_features(&input, 1, InferenceEnsembleMode::Single, 1, override_).unwrap();
        assert!(prepared
            .batch
            .get_i64("method_feature")
            .unwrap()
            .iter()
            .all(|&id| id == expected));
    }
    let invalid = prediction_features(
        &input,
        1,
        InferenceEnsembleMode::Single,
        1,
        Some("unrecognized"),
    );
    assert!(invalid
        .err()
        .unwrap()
        .to_string()
        .contains("unrecognized Boltz method"));
    let (tokens, bonds) = tokenize_structure(&input.structure, None);
    assert_eq!(
        process_token_features(&tokens, &bonds, Some(4))
            .method_feature
            .to_vec(),
        vec![1, 1, 0, 0]
    );
}

#[test]
#[ignore = "opt-in host feature preparation measurement on the prediction worker"]
fn measure_feature_preparation() {
    let n: usize = std::env::var("BOLTR_FEATURE_TOKENS")
        .unwrap_or_else(|_| "256".into())
        .parse()
        .unwrap();
    let mode = std::env::var("BOLTR_FEATURE_PATH").unwrap_or_else(|_| "prediction".into());
    let (_tmp, input) = input_for(&"A".repeat(n));
    let ensemble = InferenceEnsembleMode::Single;
    let mut milliseconds = Vec::with_capacity(7);
    for _ in 0..7 {
        let start = std::time::Instant::now();
        let result = match mode.as_str() {
            "diagnostic" => {
                let full = inference_feature_batch_with_msa_limit(&input, 4, ensemble, 32);
                collate_inference_batches(std::slice::from_ref(&full), 0., 0, 0).unwrap()
            }
            "diagnostic-owned" => {
                let full = inference_feature_batch_with_msa_limit(&input, 4, ensemble, 32);
                collate_single_inference_batch(full)
            }
            "prediction" => collate_single_inference_batch(
                prediction_features(&input, 4, ensemble, 32, None)
                    .unwrap()
                    .batch,
            ),
            other => panic!("unknown BOLTR_FEATURE_PATH {other}"),
        };
        std::hint::black_box(&result);
        milliseconds.push(start.elapsed().as_secs_f64() * 1000.);
    }
    let rss = std::fs::read_to_string("/proc/self/status").unwrap();
    let rss_kib: usize = rss
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    println!(
        "{}",
        serde_json::json!({
            "path":mode, "tokens":n, "atoms":input.structure.atoms.len(), "msa_depth":1,
            "ensembles":1, "active_templates":0, "cold_ms":milliseconds[0],
            "warmup_ms":milliseconds[1],"warm_ms":&milliseconds[2..], "process_peak_rss_kib":rss_kib
        })
    );
}
