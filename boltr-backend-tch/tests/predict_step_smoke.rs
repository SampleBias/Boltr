//! Full [`Boltz2Model::predict_step`] smoke (random tensors, no checkpoint).

use boltr_backend_tch::boltz2::{AtomDiffusionConfig, Boltz2DiffusionArgs};
use boltr_backend_tch::{
    Boltz2Model, InputEmbedderFeats, PredictStepFeats, RelPosFeatures, SteeringParams,
};
use tch::{Device, Kind, Tensor};

#[test]
fn predict_step_random_smoke() {
    tch::maybe_init_cuda();
    tch::manual_seed(20260916);
    let device = Device::Cpu;
    let token_s = 64_i64;
    let token_z = 32_i64;
    let b = 1_i64;
    let n_tok = 4_i64;
    let n_atoms = 32_i64;

    let mut diff_args = Boltz2DiffusionArgs::default();
    diff_args.atoms_per_window_keys = diff_args.atoms_per_window_queries;
    let m = Boltz2Model::with_all_options(
        device,
        token_s,
        token_z,
        Some(1),
        false,
        diff_args,
        AtomDiffusionConfig::default(),
        None,
        None,
        false,
    )
    .expect("with_all_options");

    let ref_pos = Tensor::randn(&[b, n_atoms, 3], (Kind::Float, device));
    let ref_charge = Tensor::randn(&[b, n_atoms], (Kind::Float, device));
    let ref_element = Tensor::randn(&[b, n_atoms, 128], (Kind::Float, device));
    let atom_pad_mask = Tensor::ones(&[b, n_atoms], (Kind::Float, device));
    let ref_space_uid = Tensor::zeros(&[b, n_atoms], (Kind::Int64, device));
    let atom_tok_idx = Tensor::zeros(&[b, n_atoms], (Kind::Int64, device));
    let atom_to_token = atom_tok_idx.one_hot(n_tok).to_kind(Kind::Float);
    let res_type = Tensor::randn(
        &[b, n_tok, boltr_backend_tch::BOLTZ_NUM_TOKENS],
        (Kind::Float, device),
    );
    let profile = Tensor::randn(
        &[b, n_tok, boltr_backend_tch::BOLTZ_NUM_TOKENS],
        (Kind::Float, device),
    );
    let deletion_mean = Tensor::randn(&[b, n_tok], (Kind::Float, device));

    let asym_id = Tensor::zeros(&[b, n_tok], (Kind::Int64, device));
    let residue_index = Tensor::arange(n_tok, (Kind::Int64, device))
        .view_(&[1, n_tok])
        .expand(&[b, n_tok], false);
    let entity_id = Tensor::zeros(&[b, n_tok], (Kind::Int64, device));
    let token_index = residue_index.shallow_clone();
    let sym_id = Tensor::zeros(&[b, n_tok], (Kind::Int64, device));
    let cyclic_period = Tensor::zeros(&[b, n_tok], (Kind::Int64, device));
    let rel = RelPosFeatures {
        asym_id: &asym_id,
        residue_index: &residue_index,
        entity_id: &entity_id,
        token_index: &token_index,
        sym_id: &sym_id,
        cyclic_period: &cyclic_period,
    };

    let emb = InputEmbedderFeats {
        token_conditioning: None,
        ref_pos: &ref_pos,
        ref_charge: &ref_charge,
        ref_element: &ref_element,
        atom_pad_mask: &atom_pad_mask,
        ref_space_uid: &ref_space_uid,
        atom_to_token: &atom_to_token,
        res_type: &res_type,
        profile: &profile,
        deletion_mean: &deletion_mean,
        profile_affinity: None,
        deletion_mean_affinity: None,
        atom_encoder_batch: None,
    };

    let s_inputs = m.forward_s_inputs_from_embedder(&emb, false);

    let token_pad_mask = Tensor::ones(&[b, n_tok], (Kind::Float, device));
    let mol_type = Tensor::zeros(&[b, n_tok], (Kind::Int64, device));
    let frames_idx = Tensor::zeros(&[b, n_tok, 3], (Kind::Int64, device));
    let feats = PredictStepFeats {
        token_pad_mask: &token_pad_mask,
        asym_id: &asym_id,
        mol_type: &mol_type,
        token_to_rep_atom: &atom_tok_idx,
        frames_idx: &frames_idx,
        ref_pos: &ref_pos,
        ref_charge: &ref_charge,
        ref_element: &ref_element,
        atom_pad_mask: &atom_pad_mask,
        ref_space_uid: &ref_space_uid,
        atom_to_token: &atom_to_token,
        atom_encoder_batch: None,
        affinity_token_mask: None,
        affinity_mw: None,
    };

    let out = m
        .predict_step(
            &s_inputs,
            &rel,
            None,
            None,
            None,
            Some(0),
            None,
            None,
            &feats,
            Some(3),
            1,
            None,
            None,
            None,
            None,
            false,
        )
        .expect("predict_step");

    let sz = out.diffusion.sample_atom_coords.size();
    assert_eq!(sz.len(), 3, "coords rank");
    assert_eq!(sz[2], 3, "xyz");

    // Only one test in this binary: reseeding cannot race another test's RNG.
    let _guard = tch::no_grad_guard();
    let sample = |steering, cap| {
        tch::manual_seed(1234);
        m.predict_step(
            &s_inputs,
            &rel,
            None,
            None,
            None,
            Some(0),
            None,
            None,
            &feats,
            Some(3),
            5,
            Some(steering),
            None,
            cap,
            None,
            false,
        )
        .expect("bounded predict_step")
        .diffusion
        .sample_atom_coords
    };
    for steering in [SteeringParams::fast_path(), SteeringParams::default()] {
        let mut expected: Option<Tensor> = None;
        for cap in [None, Some(1), Some(2), Some(3)] {
            let coords = sample(steering, cap);
            assert_eq!(coords.size(), vec![5, n_atoms, 3]);
            if let Some(ref full) = expected {
                // `sample_extended` rigidly aligns coordinates from `init_sigma = 2560`, so
                // CPU GEMM batch-tiling ULPs (`cap` vs full batch) scale with cloud radius
                // even on coordinates centered near zero.
                let atol = if steering.uses_extended_sampler() {
                    1e-5 * full.abs().max().double_value(&[]).max(1.0)
                } else {
                    1e-5
                };
                assert!(
                    coords.allclose(full, 1e-4, atol, false),
                    "sample cap {cap:?}, steering {steering:?}, max error {}, max scale {}",
                    (&coords - full).abs().max().double_value(&[]),
                    full.abs().max().double_value(&[])
                );
            } else {
                if steering.contact_guidance_update {
                    let next_noise = Tensor::randn([8], (Kind::Float, device));
                    // With no restraint inputs the physical guidance loop also adds
                    // zero, giving an independent full-loop reference on the same seed.
                    let full_loop = sample(
                        SteeringParams {
                            physical_guidance_update: true,
                            ..steering
                        },
                        cap,
                    );
                    assert!(coords.equal(&full_loop));
                    assert!(next_noise.equal(&Tensor::randn([8], (Kind::Float, device))));
                }
                expected = Some(coords);
            }
        }
    }
}
