//! Replays a single upstream float32 capture on the released native GPU graph.

use super::*;
use boltr_backend_tch::{
    architecture::resolve_structure_inference, Boltz2Hparams, TokenConditioningFeats,
};
use std::{collections::HashMap, path::PathBuf};

#[test]
#[ignore = "requires the released checkpoint and a CUDA reference capture"]
fn replay_structure_activations() -> Result<()> {
    let fixture = std::env::var("BOLTR_REPLAY_FIXTURE")?;
    let checkpoint = PathBuf::from(std::env::var("BOLTR_REPLAY_CHECKPOINT")?);
    let device = Device::Cuda(0);
    anyhow::ensure!(tch::Cuda::is_available(), "replay requires CUDA");
    let _guard = tch::no_grad_guard();
    let mut bundle = crate::checkpoint_bundle::verify(&checkpoint)?;
    let mut hp = Boltz2Hparams::from_json_slice(&bundle.hparams)?;
    resolve_structure_inference(&mut hp, bundle.source_checkpoint_sha256.as_deref())?;
    let mut model = Boltz2Model::from_hparams(device, &hp, Some(1.5))?;
    bundle.load_weights(&mut model)?;

    let tensors: HashMap<_, _> = Tensor::read_safetensors(fixture)?
        .into_iter()
        .map(|(name, value)| {
            let kind = match name.strip_prefix("input.") {
                Some(
                    "asym_id" | "residue_index" | "entity_id" | "token_index" | "sym_id"
                    | "cyclic_period" | "ref_space_uid" | "mol_type" | "method_feature"
                    | "modified" | "msa" | "type_bonds",
                ) => Kind::Int64,
                _ => Kind::Float,
            };
            (name, value.to_kind(kind).to_device(device))
        })
        .collect();
    let f = |key: &str| &tensors[&format!("input.{key}")];
    let atoms = AtomEncoderBatchFeats {
        ref_atom_name_chars: Some(f("ref_atom_name_chars")),
        atom_backbone_feat: Some(f("atom_backbone_feat")),
        res_type: Some(f("res_type")),
        modified: Some(f("modified")),
        mol_type: Some(f("mol_type")),
    };
    let embed = InputEmbedderFeats {
        ref_pos: f("ref_pos"),
        ref_charge: f("ref_charge"),
        ref_element: f("ref_element"),
        atom_pad_mask: f("atom_pad_mask"),
        ref_space_uid: f("ref_space_uid"),
        atom_to_token: f("atom_to_token"),
        res_type: f("res_type"),
        profile: f("profile"),
        deletion_mean: f("deletion_mean"),
        profile_affinity: None,
        deletion_mean_affinity: None,
        atom_encoder_batch: Some(&atoms),
        token_conditioning: Some(TokenConditioningFeats {
            method: f("method_feature"),
            modified: f("modified"),
            cyclic_period: f("cyclic_period"),
            mol_type: f("mol_type"),
        }),
    };
    let rel = RelPosFeatures {
        asym_id: f("asym_id"),
        residue_index: f("residue_index"),
        entity_id: f("entity_id"),
        token_index: f("token_index"),
        sym_id: f("sym_id"),
        cyclic_period: f("cyclic_period"),
    };
    let msa = MsaFeatures {
        msa: f("msa"),
        msa_mask: f("msa_mask"),
        has_deletion: f("has_deletion"),
        deletion_value: f("deletion_value"),
        msa_paired: f("msa_paired"),
        token_pad_mask: f("token_pad_mask"),
    };
    let contact = ContactFeatures {
        contact_conditioning: f("contact_conditioning"),
        contact_threshold: f("contact_threshold"),
    };
    anyhow::ensure!(
        f("template_mask").sum(Kind::Float).double_value(&[]) == 0.,
        "replay requires an untemplated case"
    );
    let mut failures = Vec::new();
    let mut compare = |name: &str, value: &Tensor| {
        let expected = &tensors[name];
        assert_eq!(value.device(), device);
        assert_eq!(expected.size(), value.size());
        let diff = (value - expected).abs();
        let fraction = diff
            .gt_tensor(&(expected.abs() * 1e-4 + 1e-5))
            .to_kind(Kind::Float)
            .mean(Kind::Float)
            .double_value(&[]);
        eprintln!(
            "{name}: max_abs={:.8} mean_abs={:.8} out_of_tolerance_fraction={fraction:.8}",
            diff.max().double_value(&[]),
            diff.mean(Kind::Float).double_value(&[])
        );
        if !value.allclose(expected, 1e-4, 1e-5, false) {
            failures.push(name.to_owned());
        }
    };
    let inputs = model.forward_s_inputs_from_embedder(&embed, false);
    compare("input_embedder", &inputs);
    compare("s_init", &model.trunk().apply_s_init(&inputs));
    compare("rel_pos", &model.forward_rel_pos(&rel));
    for recycle in 0..=1 {
        let (s, z) = model.forward_trunk_with_z_init_terms(
            &inputs,
            &rel,
            Some(f("token_bonds")),
            Some(f("type_bonds")),
            Some(&contact),
            f("token_pad_mask"),
            Some(recycle),
            Some(&msa),
            None,
        )?;
        compare(&format!("recycle_{recycle}.s"), &s);
        compare(&format!("recycle_{recycle}.z"), &z);
    }
    anyhow::ensure!(failures.is_empty(), "divergent activations: {failures:?}");
    Ok(())
}
