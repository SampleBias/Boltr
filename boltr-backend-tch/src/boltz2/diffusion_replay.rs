//! Activation replay with the pinned upstream CUDA state and the released native weights.

use super::*;
use crate::architecture::{resolve_structure_inference, BOLTZ2_STRUCTURE_SOURCE_SHA256};
use crate::{AtomEncoderBatchFeats, Boltz2Hparams, Boltz2Model, ContactFeatures, RelPosFeatures};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn verify_digest(path: &Path, expected: &str) -> Result<()> {
    let digest = std::process::Command::new("sha256sum")
        .arg("--")
        .arg(path)
        .output()?;
    ensure!(
        digest.status.success()
            && std::str::from_utf8(&digest.stdout)?
                .split_whitespace()
                .next()
                == Some(expected),
        "digest mismatch for {}",
        path.display()
    );
    Ok(())
}

fn release_model(checkpoint: &Path, device: Device) -> Result<Boltz2Model> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(checkpoint.with_extension("manifest.json"))?)?;
    let source = manifest["source_checkpoint_sha256"].as_str();
    ensure!(
        source == Some(BOLTZ2_STRUCTURE_SOURCE_SHA256),
        "expected the released Boltz2 structure checkpoint"
    );
    let hp_name = Path::new(
        manifest["hparams_file"]
            .as_str()
            .context("missing hparams filename")?,
    );
    ensure!(
        hp_name.file_name().map(Path::new) == Some(hp_name),
        "invalid hparams filename"
    );
    let hp_path = checkpoint.with_file_name(hp_name);
    verify_digest(
        checkpoint,
        manifest["checkpoint_sha256"]
            .as_str()
            .context("missing checkpoint hash")?,
    )?;
    verify_digest(
        &hp_path,
        manifest["hparams_sha256"]
            .as_str()
            .context("missing hparams hash")?,
    )?;
    let mut hp = Boltz2Hparams::from_json_slice(&std::fs::read(hp_path)?)?;
    resolve_structure_inference(&mut hp, source)?;
    let mut model = Boltz2Model::from_hparams(device, &hp, Some(1.5))?;
    model.load_from_safetensors_strict(checkpoint, true)?;
    ensure!(
        model
            .var_store()
            .variables()
            .values()
            .all(|v| v.device() == device),
        "model weights left the selected CUDA device"
    );
    Ok(model)
}

struct Comparisons {
    count: usize,
    failures: Vec<String>,
}

impl Comparisons {
    fn check(&mut self, key: &str, actual: &Tensor, expected: &Tensor, rtol: f64, atol: f64) {
        self.count += 1;
        assert_eq!(actual.device(), Device::Cuda(0), "{key} actual device");
        assert_eq!(expected.device(), actual.device(), "{key} reference device");
        assert_eq!(actual.size(), expected.size(), "{key} shape");
        let diff = (actual - expected).abs();
        let outside = diff
            .gt_tensor(&(expected.abs() * rtol + atol))
            .to_kind(Kind::Float)
            .mean(Kind::Float)
            .double_value(&[]);
        let pass = actual.isfinite().all().int64_value(&[]) != 0
            && expected.isfinite().all().int64_value(&[]) != 0
            && actual.allclose(expected, rtol, atol, false);
        eprintln!(
            "{key} pass={pass} max_abs={:.9} mean_abs={:.9} outside={outside:.8}",
            diff.max().double_value(&[]),
            diff.mean(Kind::Float).double_value(&[])
        );
        if !pass {
            self.failures.push(key.to_owned());
        }
    }

    fn layer(&mut self, key: &str, actual: &Tensor, expected: &Tensor) {
        self.check(key, actual, expected, 1e-4, 1e-5);
    }
}

#[test]
#[ignore = "requires the released structure checkpoint and a pinned upstream CUDA capture"]
fn replay_release_diffusion_and_confidence() -> Result<()> {
    const STEPS: i64 = 12;
    let device = Device::Cuda(0);
    ensure!(tch::Cuda::is_available(), "replay requires CUDA");
    let _guard = tch::no_grad_guard();
    let model = release_model(
        &PathBuf::from(std::env::var("BOLTR_REPLAY_CHECKPOINT")?),
        device,
    )?;
    let tensors: HashMap<_, _> = Tensor::read_safetensors(std::env::var("BOLTR_REPLAY_FIXTURE")?)?
        .into_iter()
        .map(|(key, value)| {
            let kind = match key.strip_prefix("input.") {
                Some(
                    "asym_id" | "residue_index" | "entity_id" | "token_index" | "sym_id"
                    | "cyclic_period" | "mol_type" | "ref_space_uid" | "type_bonds" | "frames_idx",
                ) => Kind::Int64,
                _ => Kind::Float,
            };
            (key, value.to_device(device).to_kind(kind))
        })
        .collect();
    let f = |k: &str| &tensors[&format!("input.{k}")];
    let g = |k: &str| &tensors[k];
    let mut comparisons = Comparisons {
        count: 0,
        failures: Vec::new(),
    };
    let inputs = g("input_embedder");
    let s = g("recycle_1.s");
    let z = g("recycle_1.z");
    let atoms = AtomEncoderBatchFeats {
        ref_atom_name_chars: tensors.get("input.ref_atom_name_chars"),
        atom_backbone_feat: tensors.get("input.atom_backbone_feat"),
        res_type: Some(f("res_type")),
        modified: tensors.get("input.modified"),
        mol_type: Some(f("mol_type")),
    };
    let cond = model.forward_diffusion_conditioning(
        s,
        z,
        g("rel_pos"),
        f("ref_pos"),
        f("ref_charge"),
        f("ref_element"),
        f("atom_pad_mask"),
        f("ref_space_uid"),
        f("atom_to_token"),
        Some(&atoms),
    );
    for (name, actual) in [
        ("q", &cond.q),
        ("c", &cond.c),
        ("atom_enc_bias", &cond.atom_enc_bias),
        ("atom_dec_bias", &cond.atom_dec_bias),
        ("token_trans_bias", &cond.token_trans_bias),
    ] {
        let key = format!("condition.{name}");
        comparisons.layer(&key, actual, g(&key));
    }
    comparisons.check(
        "condition.indexing_matrix",
        &cond.indexing_matrix,
        g("condition.indexing_matrix"),
        0.,
        0.,
    );
    let fixed_cond = DiffusionConditioningOutput {
        q: g("condition.q").shallow_clone(),
        c: g("condition.c").shallow_clone(),
        p: Tensor::new(),
        indexing_matrix: g("condition.indexing_matrix").shallow_clone(),
        atom_enc_bias: g("condition.atom_enc_bias").shallow_clone(),
        atom_dec_bias: g("condition.atom_dec_bias").shallow_clone(),
        token_trans_bias: g("condition.token_trans_bias").shallow_clone(),
    };
    let ad = model.structure_module();
    let sigmas = ad.sample_schedule(STEPS, device);
    comparisons.layer(
        "initial_coords",
        &(g("initial_noise") * sigmas.double_value(&[0])),
        g("step_0.start"),
    );
    for i in 0..STEPS {
        let key = |name| format!("step_{i}.{name}");
        let step = |name| g(&key(name));
        let sigma = sigmas.double_value(&[i]);
        let next_sigma = sigmas.double_value(&[i + 1]);
        let gamma = ad.sampling_gamma(next_sigma);
        let t_hat = sigma * (1. + gamma);
        let noise =
            step("noise") * (ad.noise_scale.powi(2) * (t_hat.powi(2) - sigma.powi(2))).sqrt();
        let start = step("start");
        let centered = start - start.mean_dim(&[-2i64][..], true, Kind::Float);
        let noisy = Tensor::einsum(
            "bmd,bds->bms",
            &[&centered, step("random_R")],
            None::<Vec<i64>>,
        ) + step("random_tr")
            + &noise;
        let t = Tensor::full([1], t_hat, (Kind::Float, device));
        comparisons.layer(&key("t_hat"), &t, step("t_hat"));
        comparisons.layer(&key("eps"), &noise, step("eps"));
        comparisons.layer(&key("atom_coords_noisy"), &noisy, step("atom_coords_noisy"));
        let denoised = ad.preconditioned_network_forward(
            step("atom_coords_noisy"),
            step("t_hat"),
            inputs,
            s,
            &fixed_cond,
            f("token_pad_mask"),
            f("atom_pad_mask"),
            f("atom_to_token"),
            1,
            Some(1),
        );
        comparisons.layer(&key("denoised"), &denoised, step("denoised"));
        let aligned = if ad.alignment_reverse_diff {
            weighted_rigid_align(
                step("atom_coords_noisy"),
                step("denoised"),
                f("atom_pad_mask"),
                &f("atom_pad_mask").to_kind(Kind::Bool),
            )
        } else {
            step("atom_coords_noisy").shallow_clone()
        };
        comparisons.layer(&key("aligned_noisy"), &aligned, step("aligned_noisy"));
        let next = ad.advance_coords(step("aligned_noisy"), step("denoised"), t_hat, next_sigma);
        comparisons.layer(&key("next"), &next, step("next"));
    }
    // Run the production sampler without resetting its state to upstream between steps.
    let mut noise_i = -1;
    let mut rigid_i = 0;
    let propagated = ad.sample_extended(
        inputs,
        s,
        &cond,
        f("token_pad_mask"),
        f("atom_pad_mask"),
        f("atom_to_token"),
        Some(STEPS),
        1,
        &SteeringParams::from_use_potentials(false),
        None,
        Some(1),
        |shape, device| {
            let key = if noise_i < 0 {
                String::from("initial_noise")
            } else {
                format!("step_{noise_i}.noise")
            };
            noise_i += 1;
            let draw = g(&key);
            assert_eq!(draw.size(), shape);
            assert_eq!(draw.device(), device);
            draw.shallow_clone()
        },
        |batch, device, kind| {
            let rotation = g(&format!("step_{rigid_i}.random_R"));
            let translation = g(&format!("step_{rigid_i}.random_tr"));
            rigid_i += 1;
            assert_eq!(rotation.size(), [batch, 3, 3]);
            assert_eq!(rotation.device(), device);
            assert_eq!(rotation.kind(), kind);
            (rotation.shallow_clone(), translation.shallow_clone())
        },
    );
    ensure!(
        noise_i == STEPS && rigid_i == STEPS,
        "sampler consumed the wrong number of draws"
    );
    comparisons.layer(
        "diffusion.propagated",
        &propagated.sample_atom_coords,
        g("step_11.next"),
    );
    let rel = RelPosFeatures {
        asym_id: f("asym_id"),
        residue_index: f("residue_index"),
        entity_id: f("entity_id"),
        token_index: f("token_index"),
        sym_id: f("sym_id"),
        cyclic_period: f("cyclic_period"),
    };
    let contacts = ContactFeatures {
        contact_conditioning: f("contact_conditioning"),
        contact_threshold: f("contact_threshold"),
    };
    let cm = model
        .confidence_module()
        .context("missing released confidence head")?;
    let pair = cm.prepare_pair(
        z,
        &rel,
        Some(f("token_bonds")),
        Some(f("type_bonds")),
        Some(&contacts),
    )?;
    let distogram = model.forward_distogram(z).select(3, 0);
    comparisons.layer(
        "confidence.distogram",
        &distogram,
        g("confidence.distogram"),
    );
    let coords = g("confidence.coords");
    comparisons.check("confidence.coords", coords, g("step_11.next"), 0., 0.);
    let (stack_s, stack_z, _, _) =
        cm.sample_stack_inputs(inputs, s, &pair, coords, f("token_to_rep_atom"), 1);
    comparisons.layer("confidence.stack_s", &stack_s, g("confidence.stack_s"));
    comparisons.layer("confidence.stack_z", &stack_z, g("confidence.stack_z"));
    let mut frames = f("frames_idx").shallow_clone();
    if frames.dim() == 4 {
        frames = frames.squeeze_dim(1);
    }
    let conf = cm.forward_bounded_prepared(
        inputs,
        s,
        &pair,
        coords,
        f("token_pad_mask"),
        f("asym_id"),
        f("mol_type"),
        f("token_to_rep_atom"),
        &frames,
        f("atom_pad_mask"),
        f("atom_to_token"),
        g("confidence.distogram"),
        1,
        Some(1),
    );
    for (name, x) in [
        ("pae_logits", &conf.pae_logits),
        ("pde_logits", &conf.pde_logits),
        ("plddt_logits", &conf.plddt_logits),
        ("resolved_logits", &conf.resolved_logits),
        ("pae", &conf.pae),
        ("pde", &conf.pde),
        ("plddt", &conf.plddt),
        ("complex_plddt", &conf.complex_plddt),
        ("complex_iplddt", &conf.complex_iplddt),
        ("complex_pde", &conf.complex_pde),
        ("complex_ipde", &conf.complex_ipde),
    ] {
        let key = format!("confidence.{name}");
        comparisons.layer(&key, x, g(&key));
    }
    for (name, x) in [
        ("ptm", &conf.ptm),
        ("iptm", &conf.iptm),
        ("ligand_iptm", &conf.ligand_iptm),
        ("protein_iptm", &conf.protein_iptm),
    ] {
        let key = format!("confidence.{name}");
        comparisons.check(&key, x, g(&key), 1e-5, 1e-7);
    }
    let expected_pairs = tensors
        .keys()
        .filter(|k| k.starts_with("confidence.chain_iptm."))
        .count();
    let mut pairs = 0;
    for (chain, row) in &conf.pair_chains_iptm {
        for (partner, value) in row {
            let key = format!("confidence.chain_iptm.{chain}.{partner}");
            comparisons.check(&key, value, g(&key), 1e-5, 1e-7);
            pairs += 1;
        }
    }
    ensure!(
        pairs == expected_pairs && pairs > 0,
        "missing pairwise confidence scores"
    );
    eprintln!("completed {} comparisons on {device:?}", comparisons.count);
    ensure!(
        comparisons.failures.is_empty(),
        "divergent activations: {:?}",
        comparisons.failures
    );
    Ok(())
}
