//! Compare the native chemistry/MSA bundle with the inputs actually consumed by upstream.
use super::*;
use anyhow::ensure;
use boltr_io::{
    collate_single_inference_batch, load_input, parse_manifest_path, prediction_features,
    resolve_preprocess_load_dirs, validate_inference_chemistry, InferenceEnsembleMode,
};
use serde_json::json;
use std::{collections::HashMap, path::PathBuf};

#[test]
#[ignore = "requires a prepared monomer and captured upstream CUDA inputs"]
fn compare_native_structure_inputs() -> Result<()> {
    ensure!(tch::Cuda::is_available(), "comparison requires CUDA");
    let device = Device::Cuda(0);
    let dir = PathBuf::from(std::env::var("BOLTR_NATIVE_INPUT_DIR")?);
    let chemistry = std::env::var_os("BOLTR_INPUT_CHEMISTRY").map(PathBuf::from);
    let fixture = std::env::var("BOLTR_REPLAY_FIXTURE")?;
    let manifest = parse_manifest_path(&dir.join("manifest.json"))?;
    ensure!(manifest.records.len() == 1, "expected one native record");
    let (chemistry, constraints) =
        resolve_preprocess_load_dirs(&dir, chemistry.as_deref(), None, true);
    let input = load_input(
        &manifest.records[0],
        &dir,
        &dir,
        constraints.as_deref(),
        Some(&dir),
        chemistry.as_deref(),
        false,
    )?;
    validate_inference_chemistry(&input)?;
    let prepared = prediction_features(&input, 4, InferenceEnsembleMode::Single, 8192, None)?;
    let coll = collate_single_inference_batch(prepared.batch);
    let owned = OwnedPredictTensors::from_collate(&coll, device)?;
    let tensors: HashMap<_, _> = Tensor::read_safetensors(fixture)?
        .into_iter()
        .filter(|(name, _)| name.starts_with("input."))
        .collect();
    let mut rows = Vec::new();
    let mut mismatches = 0;
    for (key, native) in [
        ("res_type", &owned.res_type),
        ("method_feature", &owned.method_feature),
        ("mol_type", &owned.mol_type),
        ("modified", &owned.modified),
        ("cyclic_period", &owned.cyclic_period),
        ("ref_space_uid", &owned.ref_space_uid),
        ("ref_charge", &owned.ref_charge),
        ("ref_element", &owned.ref_element),
        ("ref_atom_name_chars", &owned.ref_atom_name_chars),
        ("atom_pad_mask", &owned.atom_pad_mask),
        ("atom_to_token", &owned.atom_to_token),
        ("token_pad_mask", &owned.token_pad_mask),
        ("token_index", &owned.token_index),
        ("residue_index", &owned.residue_index),
        ("asym_id", &owned.asym_id),
        ("entity_id", &owned.entity_id),
        ("sym_id", &owned.sym_id),
        ("msa", &owned.msa),
        ("msa_mask", &owned.msa_mask),
        ("msa_paired", &owned.msa_paired),
        ("profile", &owned.profile),
        ("has_deletion", &owned.has_deletion),
        ("deletion_mean", &owned.deletion_mean),
        ("deletion_value", &owned.deletion_value),
        ("token_bonds", &owned.token_bonds),
        (
            "type_bonds",
            owned
                .type_bonds
                .as_ref()
                .context("missing native type_bonds")?,
        ),
        ("contact_conditioning", &owned.contact_conditioning),
        ("contact_threshold", &owned.contact_threshold),
        ("frames_idx", &owned.frames_idx),
        ("token_to_rep_atom", &owned.token_to_rep_atom),
    ] {
        let expected = tensors
            .get(&format!("input.{key}"))
            .with_context(|| format!("missing upstream {key}"))?;
        let expected = if key == "frames_idx" {
            normalize_frames_idx(expected.shallow_clone(), owned.token_pad_mask.size()[1])?
        } else {
            expected.shallow_clone()
        };
        if native.size() != expected.size() {
            mismatches += 1;
            rows.push(json!({"feature":key,"native_shape":native.size(),"upstream_shape":expected.size()}));
            continue;
        }
        let delta =
            (native.to_kind(Kind::Float) - expected.to_device(device).to_kind(Kind::Float)).abs();
        let differing = delta.gt(1e-6).sum(Kind::Int64).int64_value(&[]);
        mismatches += usize::from(differing != 0);
        rows.push(json!({"feature":key,"above_1e_6":differing,"elements":delta.numel(),
            "max_abs":delta.max().double_value(&[]),"rms":delta.square().mean(Kind::Float).sqrt().double_value(&[])}));
    }
    // Reference frames are independently augmented. Intra-space distances isolate chemistry.
    let reference = tensors
        .get("input.ref_pos")
        .context("missing upstream ref_pos")?
        .to_device(device)
        .to_kind(Kind::Float);
    if reference.size() == owned.ref_pos.size() {
        let last = owned.ref_space_uid.max().int64_value(&[]);
        let mut max_dist_error = 0_f64;
        let mut rms_sum = 0_f64;
        let mut pairs = 0;
        let mut spaces_above_01 = 0;
        let mut spaces_above_1 = 0;
        for uid in 0..=last {
            let idx = owned
                .ref_space_uid
                .get(0)
                .eq(uid)
                .logical_and(&owned.atom_pad_mask.get(0).ne(0.))
                .nonzero()
                .select(1, 0);
            if idx.size()[0] == 0 {
                continue;
            }
            let distances = |coords: &Tensor| {
                let space = coords.get(0).index_select(0, &idx);
                Tensor::cdist(&space, &space, 2.0, Some(2))
            };
            let delta = distances(&reference) - distances(&owned.ref_pos);
            let max = delta.abs().max().double_value(&[]);
            spaces_above_01 += usize::from(max > 0.1);
            spaces_above_1 += usize::from(max > 1.0);
            max_dist_error = max_dist_error.max(max);
            rms_sum += delta.square().sum(Kind::Double).double_value(&[]);
            pairs += delta.numel();
        }
        rows.push(
            json!({"feature":"ref_pos_intraspace_distances","max_abs_angstrom":max_dist_error,
                 "rms_angstrom": (rms_sum / pairs as f64).sqrt(),
                 "spaces": last+1, "spaces_above_0_1_angstrom":spaces_above_01,
                 "spaces_above_1_angstrom":spaces_above_1}),
        );
    } else {
        rows.push(json!({"feature":"ref_pos","native_shape":owned.ref_pos.size(),"upstream_shape":reference.size()}));
        mismatches += 1;
    }
    println!("input_comparison {}", serde_json::to_string(&rows)?);
    ensure!(
        mismatches == 0,
        "{mismatches} deterministic native feature keys differ"
    );
    Ok(())
}
