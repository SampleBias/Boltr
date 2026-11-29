//! Checkpoint configuration contracts and synthetic graph roundtrips.
use boltr_backend_tch::{architecture::NativeArchitecture, Boltz2Hparams};
use serde_json::{json, Value};

const CONFIG: &[u8] = include_bytes!("fixtures/hparams/nondefault_native.json");

#[test]
fn resolves_nondefault_settings_without_losing_nested_options() {
    let h = Boltz2Hparams::from_json_slice(CONFIG).unwrap();
    let a = NativeArchitecture::from_hparams(&h).unwrap();
    assert_eq!(a.pairformer.num_heads, 4);
    assert!(a.pairformer.post_layer_norm);
    assert_eq!(a.embedder.atom_encoder_depth, 2);
    assert_eq!(a.embedder.atom_encoder_heads, 2);
    assert_eq!(a.msa.msa_s, 16);
    assert!(!a.msa.use_paired_feature);
    assert_eq!(a.template.unwrap().num_bins, 8);
    assert!(a.fix_sym_check && a.cyclic_pos_enc);
    assert_eq!(a.conditioning_cutoff_min, 5.0);
}

#[test]
fn refuses_malformed_conflicting_and_unimplemented_architectures() {
    for (pointer, replacement) in [
        ("/pairformer_args/num_heads", json!(3)),
        ("/pairformer_args/pairwise_head_width", json!(0)),
        ("/embedder_args/atom_encoder_depth", json!("2")),
        ("/msa_args/msa_s", json!(-1)),
        ("/msa_args/msa_dropout", json!(1.0)),
        ("/use_templates_v2", json!(false)),
        ("/fix_sym_check", json!("true")),
        ("/atoms_per_window_queries", json!(3)),
        ("/atom_feature_dim", json!(128)),
        ("/template_args/min_dist", json!(100.0)),
        ("/score_model_args/token_transformer_heads", json!(7)),
    ] {
        let mut v: Value = serde_json::from_slice(CONFIG).unwrap();
        *v.pointer_mut(pointer).unwrap() = replacement;
        let h = Boltz2Hparams::from_json_slice(&serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(
            NativeArchitecture::from_hparams(&h).is_err(),
            "accepted {pointer}"
        );
    }
    for (section, key, val) in [
        ("pairformer_args", "unknown_option", json!(true)),
        ("pairformer_args", "token_s", json!(128)),
        ("pairformer_args", "v2", json!(false)),
        ("embedder_args", "add_modified_flag", json!("true")),
        ("msa_args", "subsample_msa", json!(true)),
        ("score_model_args", "transformer_post_ln", json!(true)),
        ("diffusion_process_args", "sigma_data", json!(8)),
    ] {
        let mut v: Value = serde_json::from_slice(CONFIG).unwrap();
        v[section][key] = val;
        let h = Boltz2Hparams::from_json_slice(&serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(
            NativeArchitecture::from_hparams(&h).is_err(),
            "accepted {section}.{key}"
        );
    }
}

#[test]
fn refuses_missing_required_embedder_settings_instead_of_borrowing_score_settings() {
    let mut v: Value = serde_json::from_slice(CONFIG).unwrap();
    v["embedder_args"]
        .as_object_mut()
        .unwrap()
        .remove("atom_encoder_heads");
    let h = Boltz2Hparams::from_json_slice(&serde_json::to_vec(&v).unwrap()).unwrap();
    assert!(NativeArchitecture::from_hparams(&h)
        .unwrap_err()
        .to_string()
        .contains("cannot infer"));
}

#[test]
fn released_structure_uses_predictor_overrides_and_keeps_conditioning() {
    use boltr_backend_tch::architecture::{
        resolve_structure_inference, BOLTZ2_STRUCTURE_SOURCE_SHA256,
    };
    let bytes = include_bytes!("fixtures/hparams/boltz2_structure_release.json");
    let raw = Boltz2Hparams::from_json_slice(bytes).unwrap();
    let mut custom = raw.clone();
    resolve_structure_inference(&mut custom, None).unwrap();
    assert_eq!(
        custom.diffusion_process_args.as_ref().unwrap()["sigma_min"],
        0.0004
    );
    let mut h = raw;
    resolve_structure_inference(&mut h, Some(BOLTZ2_STRUCTURE_SOURCE_SHA256)).unwrap();
    let config = NativeArchitecture::from_hparams(&h).unwrap();
    assert_eq!(config.pairformer.num_blocks, 64);
    assert_eq!(config.pairformer.dropout, 0.0);
    assert!(!config.pairformer.activation_checkpointing && !config.msa.subsample_msa);
    assert_eq!(config.msa.msa_dropout, 0.0);
    assert!(
        config.embedder.add_method_conditioning
            && config.embedder.add_cyclic_flag
            && config.embedder.add_mol_type_feat
            && config.embedder.add_modified_flag
    );
    assert_eq!(h.resolved_predict_args().max_parallel_samples, Some(5));
    let sampler = h.diffusion_process_args.unwrap();
    assert_eq!(sampler["sigma_min"], 0.0001);
    assert_eq!(sampler["noise_scale"], 1.003);
    assert_eq!(sampler["step_scale"], 1.5);
}

#[cfg(feature = "tch-backend")]
mod native {
    use super::*;
    use boltr_backend_tch::{AtomDiffusionConfig, Boltz2Model, ConfidenceModuleConfig};
    use tch::Device;

    #[test]
    fn nondefault_graph_shapes_and_strict_checkpoint_roundtrip() {
        let model = Boltz2Model::from_hparams_json(Device::Cpu, CONFIG).unwrap();
        let vars = model.var_store().variables();
        for (name, shape) in [
            ("input_embedder.atom_enc_proj_z.1.weight", vec![4, 8]),
            ("msa_module.s_proj.weight", vec![16, 64]),
            ("msa_module.msa_proj.weight", vec![16, 35]),
            ("pairformer_module.layers.0.s_post_norm.weight", vec![64]),
            ("template_module.a_proj.weight", vec![16, 79]),
            ("confidence_module.boundaries", vec![7]),
            (
                "confidence_module.pairformer_stack.layers.0.s_post_norm.weight",
                vec![64],
            ),
            (
                "confidence_module.confidence_heads.to_plddt_logits.weight",
                vec![10, 64],
            ),
        ] {
            assert_eq!(
                vars.get(name)
                    .unwrap_or_else(|| panic!("missing {name}"))
                    .size(),
                shape,
                "{name}"
            );
        }
        assert!(vars.keys().any(|k| k.starts_with("msa_module.layers.1.")));
        assert!(!vars.keys().any(|k| k.starts_with("msa_module.layers.2.")));
        assert!(!vars["confidence_module.boundaries"].requires_grad());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("synthetic.safetensors");
        model.var_store().save(&path).unwrap();
        let hparams_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/hparams/nondefault_native.json");
        let executable = env!("CARGO_BIN_EXE_verify_boltz2_safetensors");
        let audit = std::process::Command::new(executable)
            .arg("--hparams")
            .arg(&hparams_path)
            .arg("--json")
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            audit.status.success(),
            "{}",
            String::from_utf8_lossy(&audit.stderr)
        );
        let report: Value = serde_json::from_slice(&audit.stdout).unwrap();
        assert_eq!(report["model_tensors"], vars.len());
        assert_eq!(report["unexpected"], json!([]));
        let conflict = std::process::Command::new(executable)
            .arg("--hparams")
            .arg(&hparams_path)
            .args(["--token-s", "384"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(conflict.status.code(), Some(2));
        let mut restored = Boltz2Model::from_hparams_json(Device::Cpu, CONFIG).unwrap();
        restored.load_from_safetensors_strict(&path, true).unwrap();
        for (name, expected) in &vars {
            assert!(
                expected.equal(&restored.var_store().variables()[name]),
                "{name}"
            );
        }
        // Model loading must fail at preflight, not after partially replacing weights.
        let mut bad: Vec<_> = vars
            .iter()
            .map(|(k, v)| (k.as_str(), v.shallow_clone()))
            .collect();
        bad.push((
            "pairformer_module.layers.99.unsupported.weight",
            tch::Tensor::zeros([1], (tch::Kind::Float, Device::Cpu)),
        ));
        tch::Tensor::write_safetensors(&bad, &path).unwrap();
        let mut untouched = Boltz2Model::from_hparams_json(Device::Cpu, CONFIG).unwrap();
        let before: std::collections::HashMap<_, _> = untouched
            .var_store()
            .variables()
            .into_iter()
            .map(|(k, v)| (k, v.copy()))
            .collect();
        assert!(untouched.load_from_safetensors_strict(&path, true).is_err());
        for (name, tensor) in untouched.var_store().variables() {
            assert!(tensor.equal(&before[&name]), "preflight mutated {name}");
        }
        let h = Boltz2Hparams::from_json_slice(CONFIG).unwrap();
        let sampler = AtomDiffusionConfig::from_boltz2_hparams(&h);
        assert_eq!(sampler.num_sampling_steps, 3);
        assert!(!sampler.alignment_reverse_diff);
    }

    #[test]
    fn confidence_rejects_unsupported_and_mistyped_settings() {
        let base: Value = serde_json::from_slice(CONFIG).unwrap();
        for (key, val) in [
            ("add_z_input_to_z", json!("true")),
            ("num_dist_bins", json!("8")),
            ("unknown", json!(true)),
        ] {
            let mut v = base["confidence_model_args"].clone();
            v[key] = val;
            assert!(ConfidenceModuleConfig::try_from_hparams(Some(&v), true, 64).is_err());
        }
        // Invalid settings fail before trying to create any tensor on this nonexistent GPU.
        let mut v = base;
        v["confidence_model_args"]["add_s_to_z_prod"] = json!("true");
        assert!(Boltz2Model::from_hparams_json(
            Device::Cuda(999),
            &serde_json::to_vec(&v).unwrap()
        )
        .is_err());
    }
}
