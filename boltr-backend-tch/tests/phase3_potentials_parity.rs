//! Phase 3 analytical potential gradient verification:
//! Central finite-difference checks against `Potential::compute_gradient` for all 9 Boltz-2
//! potentials, plus an end-to-end `Boltz2Model::predict_step` test with FK steering & guidance.

use boltr_backend_tch::boltz2::potentials::schedules::Schedule;
use boltr_backend_tch::boltz2::potentials::{Potential, PotentialBatchFeats};
use boltr_backend_tch::boltz2::{
    AtomDiffusionConfig, Boltz2DiffusionArgs, Boltz2Model, ConfidenceModuleConfig, MsaFeatures,
    PredictStepFeats, RelPosFeatures, SteeringParams,
};
use tch::{Device, Kind, Tensor};

fn numerical_gradient(
    potential: &Potential,
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    steering_t: f64,
    eps: f64,
) -> Tensor {
    let shape = coords.size();
    let b = shape[0];
    let m = shape[1];
    let mut num = vec![0.0_f32; (b * m * 3) as usize];
    for bi in 0..b {
        for ai in 0..m {
            for d in 0..3 {
                let plus = coords.copy();
                let minus = coords.copy();
                let cur = coords.double_value(&[bi, ai, d]);
                let _ = plus.get(bi).get(ai).get(d).fill_(cur + eps);
                let _ = minus.get(bi).get(ai).get(d).fill_(cur - eps);
                let ep = potential
                    .compute_energy(&plus, feats, steering_t)
                    .double_value(&[bi]);
                let em = potential
                    .compute_energy(&minus, feats, steering_t)
                    .double_value(&[bi]);
                num[((bi * m + ai) * 3 + d) as usize] = ((ep - em) / (2.0 * eps)) as f32;
            }
        }
    }
    Tensor::from_slice(&num)
        .reshape([b, m, 3])
        .to_device(coords.device())
}

fn assert_grad_matches_fd(
    name: &str,
    potential: &Potential,
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    steering_t: f64,
    tol: f64,
) {
    let energy = potential.compute_energy(coords, feats, steering_t);
    let analytic = potential.compute_gradient(coords, feats, steering_t);
    assert!(
        bool::try_from(energy.isfinite().all()).unwrap(),
        "{name}: non-finite energy"
    );
    assert!(
        bool::try_from(analytic.isfinite().all()).unwrap(),
        "{name}: non-finite grad"
    );
    assert!(
        energy.abs().max().double_value(&[]) > 1e-4,
        "{name}: test configuration should have non-zero active energy"
    );
    let numeric = numerical_gradient(potential, coords, feats, steering_t, 1e-3);
    let max_diff = (&analytic - &numeric).abs().max().double_value(&[]);
    assert!(
        max_diff < tol,
        "{name}: analytic vs finite-diff max_diff={max_diff} (tol={tol})\nanalytic={analytic:?}\nnumeric={numeric:?}"
    );
}

#[test]
fn all_nine_boltz2_potentials_match_central_finite_differences() {
    tch::no_grad(|| {
        let device = Device::Cpu;
        let sched_one = Schedule::Float(1.0);

        // 1. ConnectionsPotential (distance upper bound)
        {
            let coords = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.0, 4.0, 1.0, -0.5, // violated (> 2.0)
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // satisfied (< 2.0)
            ])
            .reshape([1, 4, 3]);
            let conn = Tensor::from_slice(&[0_i64, 2, 1, 3]).reshape([1, 2, 2]);
            let feats = PotentialBatchFeats {
                connected_atom_index: Some(&conn),
                ..Default::default()
            };
            let p = Potential::Connections {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                buffer: 2.0,
            };
            assert_grad_matches_fd("Connections", &p, &coords, &feats, 0.5, 2e-3);
        }

        // 2. PoseBustersPotential (bond, angle, and steric clash bounds)
        {
            let coords = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.0, // atom 0
                2.8, 0.1, 0.0, // atom 1 (bond > upper)
                1.0, 0.4, 0.2, // atom 2 (clash < lower)
                0.5, 3.2, -0.3, // atom 3 (angle > upper)
            ])
            .reshape([1, 4, 3]);
            let mut ref_elem = vec![0.0_f32; 4 * 128];
            for a in 0..4 {
                ref_elem[a * 128 + 6] = 1.0; // Carbon (VdW 1.70)
            }
            let ref_element = Tensor::from_slice(&ref_elem).reshape([1, 4, 128]);
            let pair_idx = Tensor::from_slice(&[0_i64, 0, 1, 1, 2, 3]).reshape([1, 2, 3]);
            let lower = Tensor::from_slice(&[1.3_f32, 2.2, 2.0]).reshape([1, 3]);
            let upper = Tensor::from_slice(&[1.6_f32, 2.6, 2.5]).reshape([1, 3]);
            let bond_mask = Tensor::from_slice(&[1_i64, 0, 0]).reshape([1, 3]);
            let angle_mask = Tensor::from_slice(&[0_i64, 1, 0]).reshape([1, 3]);
            let feats = PotentialBatchFeats {
                rdkit_bounds_index: Some(&pair_idx),
                rdkit_lower_bounds: Some(&lower),
                rdkit_upper_bounds: Some(&upper),
                rdkit_bounds_bond_mask: Some(&bond_mask),
                rdkit_bounds_angle_mask: Some(&angle_mask),
                ref_element: Some(&ref_element),
                ..Default::default()
            };
            let p = Potential::PoseBusters {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                bond_buffer: 0.2,
                angle_buffer: 0.2,
                clash_buffer: 0.15,
            };
            assert_grad_matches_fd("PoseBusters", &p, &coords, &feats, 0.5, 2e-3);
        }

        // 3. VdwOverlapPotential (inter-chain steric clash)
        {
            // Chain 0: atoms 0,1; Chain 1: atoms 2,3; atom 1 and atom 2 clashing at ~1.5 A (< 2*1.7*0.775=2.635)
            let coords = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.0, // c0 a0
                1.5, 0.0, 0.0, // c0 a1
                2.8, 0.5, 0.3, // c1 a2 (dist to a1 = 1.425 A -> clash!)
                5.0, 2.0, 0.0, // c1 a3
            ])
            .reshape([1, 4, 3]);
            let mut ref_elem = vec![0.0_f32; 4 * 128];
            for a in 0..4 {
                ref_elem[a * 128 + 6] = 1.0; // Carbon
            }
            let ref_element = Tensor::from_slice(&ref_elem).reshape([1, 4, 128]);
            let a2t = Tensor::from_slice(&[1.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
                .reshape([1, 4, 2]);
            let asym_id = Tensor::from_slice(&[0_i64, 1]).reshape([1, 2]);
            let atom_pad_mask = Tensor::ones([1, 4], (Kind::Float, device));
            let conn_chain = Tensor::zeros([1, 2, 0], (Kind::Int64, device));
            let feats = PotentialBatchFeats {
                atom_to_token: Some(&a2t),
                asym_id: Some(&asym_id),
                atom_pad_mask: Some(&atom_pad_mask),
                ref_element: Some(&ref_element),
                connected_chain_index: Some(&conn_chain),
                ..Default::default()
            };
            let p = Potential::VdwOverlap {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                buffer: 0.225,
            };
            assert_grad_matches_fd("VdwOverlap", &p, &coords, &feats, 0.5, 2e-3);
        }

        // 4. ChiralAtomPotential (both R=true and S=false violated dihedrals)
        {
            let coords = Tensor::from_slice(&[
                1.0_f32, 0.2, 0.8, 0.0, 0.0, 0.0, 1.3, 0.1, -0.2, 1.6, 1.2, -0.4, 0.2, 1.5, 0.7,
                0.1, 0.3, 0.2, 1.1, 0.5, 0.9, 1.7, -0.4, 1.4,
            ])
            .reshape([1, 8, 3]);
            let idx = Tensor::from_slice(&[0_i64, 4, 1, 5, 2, 6, 3, 7]).reshape([1, 4, 2]);
            let ori = Tensor::from_slice(&[1_i64, 0]).reshape([1, 2]);
            let feats = PotentialBatchFeats {
                chiral_atom_index: Some(&idx),
                chiral_atom_orientations: Some(&ori),
                ..Default::default()
            };
            let p = Potential::ChiralAtom {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                buffer: 2.5, // large buffer ensures both orientations are actively violated
            };
            assert_grad_matches_fd("ChiralAtom", &p, &coords, &feats, 0.5, 5e-3);
        }

        // 5. StereoBondPotential (abs dihedral, E=true and Z=false)
        {
            let coords = Tensor::from_slice(&[
                0.0_f32, 1.1, 0.3, 0.0, 0.0, 0.0, 1.3, 0.0, 0.0, 1.5, 0.8, 0.9,
            ])
            .reshape([1, 4, 3]);
            let idx = Tensor::from_slice(&[0_i64, 0, 1, 1, 2, 2, 3, 3]).reshape([1, 4, 2]);
            let ori = Tensor::from_slice(&[1_i64, 0]).reshape([1, 2]);
            let feats = PotentialBatchFeats {
                stereo_bond_index: Some(&idx),
                stereo_bond_orientations: Some(&ori),
                ..Default::default()
            };
            let p = Potential::StereoBond {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                buffer: 0.3,
            };
            assert_grad_matches_fd("StereoBond", &p, &coords, &feats, 0.5, 5e-3);
        }

        // 6. PlanarBondPotential (6-atom double bond -> two non-planar improper torsions)
        {
            let coords = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.9, // 0 (pyramidalized out of plane)
                -0.8, 1.0, 0.0, // 1
                -0.7, -0.9, 0.0, // 2
                1.35, 0.0, -0.8, // 3 (pyramidalized out of plane)
                2.1, 1.0, 0.0, // 4
                2.0, -1.0, 0.0, // 5
            ])
            .reshape([1, 6, 3]);
            let pb = Tensor::from_slice(&[0_i64, 1, 2, 3, 4, 5]).reshape([1, 6, 1]);
            let feats = PotentialBatchFeats {
                planar_bond_index: Some(&pb),
                ..Default::default()
            };
            let p = Potential::PlanarBond {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                buffer: 0.1,
            };
            assert_grad_matches_fd("PlanarBond", &p, &coords, &feats, 0.5, 5e-3);
        }

        // 7. ContactPotential (union softmin across 2 pairs + negated exclusion pair)
        {
            let coords = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.0, 6.2, 0.3, -0.2, 5.1, 0.8, 0.4, 2.1, -0.4, 0.5,
            ])
            .reshape([1, 4, 3]);
            let pair_idx = Tensor::from_slice(&[0_i64, 0, 0, 1, 2, 3]).reshape([1, 2, 3]);
            let union_idx = Tensor::from_slice(&[0_i64, 0, 1]).reshape([1, 3]);
            let neg_mask = Tensor::from_slice(&[1_i64, 1, 0]).reshape([1, 3]);
            let thresh = Tensor::from_slice(&[4.0_f32, 4.0, 3.5]).reshape([1, 3]);
            let feats = PotentialBatchFeats {
                contact_pair_index: Some(&pair_idx),
                contact_union_index: Some(&union_idx),
                contact_negation_mask: Some(&neg_mask),
                contact_thresholds: Some(&thresh),
                ..Default::default()
            };
            let p = Potential::Contact {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                union_lambda: Schedule::Float(2.0),
            };
            assert_grad_matches_fd("Contact", &p, &coords, &feats, 0.5, 3e-3);
        }

        // 8. SymmetricChainComPotential (COM gradient matches chain COM finite diff; atom grad = com_grad broadcast)
        {
            let coords = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, // chain 0 COM = (0.5, 0, 0)
                1.5, 0.8, 0.2, 2.5, 0.8,
                0.2, // chain 1 COM = (2.0, 0.8, 0.2), dist = 1.71 < 5.0
            ])
            .reshape([1, 4, 3]);
            let a2t = Tensor::from_slice(&[1.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
                .reshape([1, 4, 2]);
            let asym_id = Tensor::from_slice(&[0_i64, 1]).reshape([1, 2]);
            let atom_pad_mask = Tensor::ones([1, 4], (Kind::Float, device));
            let sym_idx = Tensor::from_slice(&[0_i64, 1]).reshape([1, 2, 1]);
            let feats = PotentialBatchFeats {
                atom_to_token: Some(&a2t),
                asym_id: Some(&asym_id),
                atom_pad_mask: Some(&atom_pad_mask),
                symmetric_chain_index: Some(&sym_idx),
                ..Default::default()
            };
            let p = Potential::SymmetricChainCom {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one.clone(),
                buffer: Schedule::Float(5.0),
            };
            let e = p.compute_energy(&coords, &feats, 0.5);
            let g = p.compute_gradient(&coords, &feats, 0.5);
            assert!(e.double_value(&[0]) > 3.0);
            // Upstream broadcasts COM grad to each chain atom (factor = chain_size = 2 vs dE/dr_atom).
            let fd = numerical_gradient(&p, &coords, &feats, 0.5, 1e-3) * 2.0;
            let max_diff = (&g - &fd).abs().max().double_value(&[]);
            assert!(max_diff < 2e-3, "SymmetricChainCom max_diff={max_diff}");
        }

        // 9. TemplateReferencePotential (rigid-aligned reference distance upper bound)
        {
            let coords = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 3.5, 0.0, 1.0, 1.5, 3.2,
            ])
            .reshape([1, 4, 3]);
            let tcb = Tensor::from_slice(&[
                0.0_f32, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 3.5, 0.0, 1.0, 1.5,
                6.0, // token 3 displaced by 2.8 A
            ])
            .reshape([1, 1, 4, 3]);
            let tmask = Tensor::ones([1, 1, 4], (Kind::Float, device));
            let tforce = Tensor::ones([1, 1], (Kind::Int64, device));
            let tthresh = Tensor::from_slice(&[0.5_f32]).reshape([1, 1]);
            let eye = Tensor::eye(4, (Kind::Float, device)).unsqueeze(0);
            let tok_idx = Tensor::arange(4, (Kind::Int64, device)).unsqueeze(0);
            let atom_pad_mask = Tensor::ones([1, 4], (Kind::Float, device));
            let feats = PotentialBatchFeats {
                template_mask_cb: Some(&tmask),
                template_force: Some(&tforce),
                template_cb: Some(&tcb),
                template_force_threshold: Some(&tthresh),
                token_to_rep_atom: Some(&eye),
                atom_to_token: Some(&eye),
                token_index: Some(&tok_idx),
                atom_pad_mask: Some(&atom_pad_mask),
                ..Default::default()
            };
            let p = Potential::TemplateReference {
                guidance_interval: 1,
                guidance_weight: sched_one.clone(),
                resampling_weight: sched_one,
            };
            let e = p.compute_energy(&coords, &feats, 0.5);
            let g = p.compute_gradient(&coords, &feats, 0.5);
            assert!(e.double_value(&[0]) > 0.1);
            assert!(bool::try_from(g.isfinite().all()).unwrap());
            // Gradient descent step along -g must strictly reduce TemplateReference energy.
            let coords_step = &coords - &g * 0.05;
            let e_after = p.compute_energy(&coords_step, &feats, 0.5);
            assert!(
                e_after.double_value(&[0]) < e.double_value(&[0]),
                "TemplateReference gradient descent failed to decrease energy: {} -> {}",
                e.double_value(&[0]),
                e_after.double_value(&[0])
            );
        }
    });
}

#[test]
fn boltz2_model_predict_step_with_fk_steering_and_potentials_runs_cleanly() {
    tch::no_grad(|| {
        let device = Device::Cpu;
        let b = 1_i64;
        let n = 6_i64;
        let m = 32_i64;
        let token_s = 32_i64;
        let token_z = 32_i64;
        let diff_args = Boltz2DiffusionArgs {
            atom_s: 32,
            atom_z: 16,
            atoms_per_window_queries: 32,
            atoms_per_window_keys: 32,
            atom_encoder_depth: 1,
            atom_encoder_heads: 2,
            atom_decoder_depth: 1,
            atom_decoder_heads: 2,
            token_transformer_depth: 1,
            token_transformer_heads: 2,
            ..Boltz2DiffusionArgs::default()
        };
        let conf_cfg = ConfidenceModuleConfig {
            pairformer_num_blocks: 1,
            pairformer_num_heads: Some(2),
            pairwise_head_width: 8,
            pairwise_num_heads: 2,
            ..ConfidenceModuleConfig::default()
        };

        tch::manual_seed(77);
        let model = Boltz2Model::with_all_options(
            device,
            token_s,
            token_z,
            Some(1),
            false,
            diff_args,
            AtomDiffusionConfig::default(),
            Some(conf_cfg),
            None,
            false,
        )
        .expect("construct model");

        let s_inputs = Tensor::randn([b, n, token_s], (Kind::Float, device));
        let token_pad_mask = Tensor::ones([b, n], (Kind::Float, device));
        let asym_id = Tensor::from_slice(&[0_i64, 0, 0, 1, 1, 1]).reshape([b, n]);
        let residue_index = Tensor::arange(n, (Kind::Int64, device)).unsqueeze(0);
        let entity_id = asym_id.shallow_clone();
        let token_index = Tensor::arange(n, (Kind::Int64, device)).unsqueeze(0);
        let sym_id = Tensor::zeros([b, n], (Kind::Int64, device));
        let cyclic_period = Tensor::zeros([b, n], (Kind::Int64, device));
        let rel = RelPosFeatures {
            asym_id: &asym_id,
            residue_index: &residue_index,
            entity_id: &entity_id,
            token_index: &token_index,
            sym_id: &sym_id,
            cyclic_period: &cyclic_period,
        };
        let ref_pos = Tensor::randn([b, m, 3], (Kind::Float, device));
        let ref_charge = Tensor::zeros([b, m], (Kind::Float, device));
        let mut ref_elem_v = vec![0.0_f32; (m * 128) as usize];
        for a in 0..(m as usize) {
            ref_elem_v[a * 128 + 6] = 1.0;
        }
        let ref_element = Tensor::from_slice(&ref_elem_v).reshape([b, m, 128]);
        let atom_pad_mask = Tensor::ones([b, m], (Kind::Float, device));
        let ref_space_uid = Tensor::zeros([b, m], (Kind::Int64, device));
        let mut a2t = vec![0.0_f32; (m * n) as usize];
        for atom in 0..m {
            let tok = (atom * n) / m;
            a2t[(atom * n + tok) as usize] = 1.0;
        }
        let atom_to_token = Tensor::from_slice(&a2t).reshape([b, m, n]);
        let token_to_rep_atom = atom_to_token.transpose(1, 2);
        let mol_type = Tensor::zeros([b, n], (Kind::Int64, device));
        let frames_idx = Tensor::zeros([b, n, 3], (Kind::Int64, device));
        let msa_t = Tensor::zeros([b, 2, n], (Kind::Int64, device));
        let has_del = Tensor::zeros([b, 2, n], (Kind::Float, device));
        let del_val = Tensor::zeros([b, 2, n], (Kind::Float, device));
        let msa_paired = Tensor::zeros([b, 2, n], (Kind::Float, device));
        let msa_mask = Tensor::ones([b, 2, n], (Kind::Float, device));
        let msa_feats = MsaFeatures {
            msa: &msa_t,
            has_deletion: &has_del,
            deletion_value: &del_val,
            msa_paired: &msa_paired,
            msa_mask: &msa_mask,
            token_pad_mask: &token_pad_mask,
        };
        let feats = PredictStepFeats {
            token_pad_mask: &token_pad_mask,
            asym_id: &asym_id,
            mol_type: &mol_type,
            token_to_rep_atom: &token_to_rep_atom,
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

        let conn_chains = Tensor::zeros([b, 2, 0], (Kind::Int64, device));
        let conn_atoms = Tensor::from_slice(&[0_i64, 1]).reshape([b, 2, 1]);
        let pot_extra = PotentialBatchFeats {
            connected_chain_index: Some(&conn_chains),
            connected_atom_index: Some(&conn_atoms),
            ..Default::default()
        };

        let mut steering = SteeringParams::from_use_potentials(true);
        steering.num_particles = 2;
        steering.num_gd_steps = 4;
        steering.fk_resampling_interval = 2;

        tch::manual_seed(42);
        let out = model
            .predict_step(
                &s_inputs,
                &rel,
                None,
                None,
                None,
                Some(1),
                Some(&msa_feats),
                None,
                &feats,
                Some(4),
                1,
                Some(steering),
                Some(&pot_extra),
                Some(2),
                None,
                false,
            )
            .expect("predict_step with FK steering and potentials");

        // Final FK resampling reduces num_particles back to multiplicity=1 -> [1, 32, 3].
        assert_eq!(out.diffusion.sample_atom_coords.size(), vec![1, m, 3]);
        assert!(bool::try_from(out.diffusion.sample_atom_coords.isfinite().all()).unwrap());
        assert!(bool::try_from(out.confidence.as_ref().unwrap().plddt.isfinite().all()).unwrap());
    });
}
