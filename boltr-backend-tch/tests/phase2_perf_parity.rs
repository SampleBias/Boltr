//! Phase 2 efficiency parity tests:
//! - Chunked `Transition` & `PairWeightedAveraging` vs dense reference
//! - Fused SDPA in `AttentionPairBiasV2` & `TriangleAttention` (including all-masked rows)
//! - Batched GEMM `TriangleMultiplicationOutgoing` & `TriangleMultiplicationIncoming`
//! - End-to-end `Boltz2Model::predict_step` across `Fp32`, `Bf16Trunk`, and `Bf16` + `fast_kernels`

use boltr_backend_tch::attention::AttentionPairBiasV2;
use boltr_backend_tch::boltz2::{
    AtomDiffusionConfig, Boltz2DiffusionArgs, Boltz2Model, ConfidenceModuleConfig,
    InferencePrecision, MsaFeatures, PredictStepFeats, RelPosFeatures,
};
use boltr_backend_tch::layers::{
    PairWeightedAveraging, Transition, TriangleAttention, TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
};
use tch::nn::VarStore;
use tch::{Device, Kind, Tensor};

#[test]
fn transition_chunking_matches_unchunked_with_partial_final_tile() {
    tch::no_grad(|| {
        tch::manual_seed(11);
        let device = Device::Cpu;
        let vs = VarStore::new(device);
        let layer = Transition::new(vs.root(), 32, Some(128), None, device);

        let x = Tensor::randn([2, 17, 13, 32], (Kind::Float, device));
        let full = layer.forward(&x, None);
        for chunk in [1, 5, 16, 17, 32] {
            let chunked = layer.forward(&x, Some(chunk));
            assert!(
                chunked.allclose(&full, 1e-5, 1e-6, false),
                "Transition chunk={chunk} max_diff={}",
                (&chunked - &full).abs().max().double_value(&[])
            );
        }
    });
}

#[test]
fn pair_weighted_averaging_chunked_matches_dense_einsum() {
    tch::no_grad(|| {
        tch::manual_seed(13);
        let device = Device::Cpu;
        let vs = VarStore::new(device);
        let layer = PairWeightedAveraging::new(vs.root(), 16, 12, 8, 4, None, device);

        let m = Tensor::randn([1, 19, 9, 16], (Kind::Float, device));
        let z = Tensor::randn([1, 9, 9, 12], (Kind::Float, device));
        let mut mask_vals = vec![1.0_f32; 81];
        for i in 0..9 {
            mask_vals[i * 9 + 8] = 0.0;
            mask_vals[8 * 9 + i] = 0.0;
        }
        let pair_mask = Tensor::from_slice(&mask_vals).reshape([1, 9, 9]);

        let full = layer.forward_chunked(&m, &z, &pair_mask, None);
        for chunk in [1, 4, 7, 19] {
            let chunked = layer.forward_chunked(&m, &z, &pair_mask, Some(chunk));
            assert!(
                chunked.allclose(&full, 1e-5, 1e-6, false),
                "PWA chunk={chunk} max_diff={}",
                (&chunked - &full).abs().max().double_value(&[])
            );
        }
    });
}

#[test]
fn attention_pair_bias_sdpa_matches_einsum_including_all_masked_row() {
    tch::no_grad(|| {
        tch::manual_seed(17);
        let device = Device::Cpu;
        let vs = VarStore::new(device);
        let mut layer = AttentionPairBiasV2::new(vs.root(), 32, Some(16), Some(4), None, device);

        let s = Tensor::randn([2, 10, 32], (Kind::Float, device));
        let z = Tensor::randn([2, 10, 10, 16], (Kind::Float, device));
        // Include an all-zero masked query row and masked tail keys.
        let mut mask_vec = vec![1.0_f32; 2 * 10 * 10];
        for j in 0..10 {
            mask_vec[9 * 10 + j] = 0.0;
            mask_vec[100 + j * 10 + 9] = 0.0;
        }
        let mask = Tensor::from_slice(&mask_vec).reshape([2, 10, 10]);

        layer.set_use_sdpa(false);
        let ref_out = layer.forward(&s, &z, &mask, &s, None);
        layer.set_use_sdpa(true);
        let sdpa_out = layer.forward(&s, &z, &mask, &s, None);

        assert!(bool::try_from(sdpa_out.isfinite().all()).unwrap());
        // Valid query rows (including batch 1 where key 9 is masked) must match einsum closely;
        // the all-masked padding query row (batch 0 row 9) only requires finiteness because
        // (-1e6 + bias) has 0.0625 FP32 ULP quantization under different add orders.
        let valid_b0_ref = ref_out.select(0, 0).narrow(0, 0, 9);
        let valid_b0_sdpa = sdpa_out.select(0, 0).narrow(0, 0, 9);
        let diff_b0 = (&valid_b0_sdpa - &valid_b0_ref)
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            valid_b0_sdpa.allclose(&valid_b0_ref, 1e-4, 1e-5, false),
            "AttentionPairBiasV2 SDPA valid rows batch 0 max_diff={diff_b0}"
        );
        let valid_b1_ref = ref_out.select(0, 1);
        let valid_b1_sdpa = sdpa_out.select(0, 1);
        let diff_b1 = (&valid_b1_sdpa - &valid_b1_ref)
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            valid_b1_sdpa.allclose(&valid_b1_ref, 1e-4, 1e-5, false),
            "AttentionPairBiasV2 SDPA masked-key batch 1 max_diff={diff_b1}"
        );

        // Also test precomputed-bias fast path used inside DiffusionTransformer.
        let combined_bias = Tensor::randn([2, 4, 10, 10], (Kind::Float, device));
        layer.set_use_sdpa(false);
        let ref_pre = layer.forward_precomputed_bias(&s, &combined_bias, &s);
        layer.set_use_sdpa(true);
        let sdpa_pre = layer.forward_precomputed_bias(&s, &combined_bias, &s);
        assert!(bool::try_from(sdpa_pre.isfinite().all()).unwrap());
        let diff_pre = (&sdpa_pre - &ref_pre).abs().max().double_value(&[]);
        assert!(
            sdpa_pre.allclose(&ref_pre, 1e-4, 1e-5, false),
            "AttentionPairBiasV2 precomputed SDPA max_diff={diff_pre}"
        );
    });
}

#[test]
fn triangle_attention_and_mult_fast_paths_match_reference() {
    tch::no_grad(|| {
        tch::manual_seed(23);
        let device = Device::Cpu;
        let vs = VarStore::new(device);
        let x = Tensor::randn([1, 11, 11, 24], (Kind::Float, device));
        let mask = Tensor::ones([1, 11, 11], (Kind::Float, device));

        let att_start = TriangleAttention::new(
            vs.root().sub("att_s"),
            24,
            Some(6),
            Some(4),
            Some(true),
            None,
            device,
        );
        let att_end = TriangleAttention::new_ending_node(
            vs.root().sub("att_e"),
            24,
            Some(6),
            Some(4),
            None,
            device,
        );
        for (name, layer) in [("start", &att_start), ("end", &att_end)] {
            let ref_out = layer.forward(&x, Some(&mask), Some(4), false);
            let fast_out = layer.forward(&x, Some(&mask), Some(4), true);
            assert!(bool::try_from(fast_out.isfinite().all()).unwrap());
            let diff = (&fast_out - &ref_out).abs().max().double_value(&[]);
            assert!(
                fast_out.allclose(&ref_out, 1e-4, 1e-5, false),
                "TriangleAttention {name} SDPA max_diff={diff}"
            );
        }

        let mul_out = TriangleMultiplicationOutgoing::new(vs.root().sub("mul_o"), Some(24), device);
        let mul_in = TriangleMultiplicationIncoming::new(vs.root().sub("mul_i"), Some(24), device);
        let ref_o = mul_out.forward(&x, &mask, false);
        let fast_o = mul_out.forward(&x, &mask, true);
        assert!(
            fast_o.allclose(&ref_o, 1e-4, 1e-5, false),
            "TriMulOut fast max_diff={}",
            (&fast_o - &ref_o).abs().max().double_value(&[])
        );
        let ref_i = mul_in.forward(&x, &mask, false);
        let fast_i = mul_in.forward(&x, &mask, true);
        assert!(
            fast_i.allclose(&ref_i, 1e-4, 1e-5, false),
            "TriMulIn fast max_diff={}",
            (&fast_i - &ref_i).abs().max().double_value(&[])
        );
    });
}

#[test]
fn boltz2_model_predict_step_runs_fp32_bf16_trunk_and_full_bf16_with_sdpa() {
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

        tch::manual_seed(101);
        let mut model = Boltz2Model::with_all_options(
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
        .expect("construct small Boltz2Model");

        let s_inputs = Tensor::randn([b, n, token_s], (Kind::Float, device));
        let token_pad_mask = Tensor::ones([b, n], (Kind::Float, device));
        let asym_id = Tensor::zeros([b, n], (Kind::Int64, device));
        let residue_index = Tensor::arange(n, (Kind::Int64, device)).unsqueeze(0);
        let entity_id = Tensor::zeros([b, n], (Kind::Int64, device));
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
        let ref_element = Tensor::zeros([b, m, 128], (Kind::Float, device));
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

        let run_mode = |m_ref: &Boltz2Model| {
            tch::manual_seed(42);
            m_ref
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
                    Some(3),
                    1,
                    None,
                    None,
                    Some(1),
                    None,
                    false,
                )
                .expect("predict_step")
        };

        // 1. Exact FP32 baseline
        let out_fp32 = run_mode(&model);
        assert!(bool::try_from(out_fp32.diffusion.sample_atom_coords.isfinite().all()).unwrap());

        // 2. FP32 + fast_kernels (SDPA + batched GEMM)
        model.set_use_fast_kernels(true);
        let out_fp32_fast = run_mode(&model);
        assert!(
            bool::try_from(out_fp32_fast.diffusion.sample_atom_coords.isfinite().all()).unwrap()
        );
        let trunk_diff = (&out_fp32_fast.s_trunk - &out_fp32.s_trunk)
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            trunk_diff < 1e-4,
            "FP32 fast_kernels trunk diff too large: {trunk_diff}"
        );

        // 3. Bf16Trunk + fast_kernels
        model.set_precision(InferencePrecision::Bf16Trunk).unwrap();
        let out_bf16_trunk = run_mode(&model);
        assert!(bool::try_from(out_bf16_trunk.s_trunk.isfinite().all()).unwrap());
        assert_eq!(out_bf16_trunk.s_trunk.kind(), Kind::Float);
        assert!(
            bool::try_from(out_bf16_trunk.diffusion.sample_atom_coords.isfinite().all()).unwrap()
        );
        assert!(bool::try_from(
            out_bf16_trunk
                .confidence
                .as_ref()
                .unwrap()
                .plddt
                .isfinite()
                .all()
        )
        .unwrap());

        // 4. Full Bf16 (trunk + denoiser + confidence stack) + fast_kernels
        model.set_precision(InferencePrecision::Bf16).unwrap();
        let out_bf16_full = run_mode(&model);
        assert!(
            bool::try_from(out_bf16_full.diffusion.sample_atom_coords.isfinite().all()).unwrap()
        );
        assert_eq!(
            out_bf16_full.diffusion.sample_atom_coords.kind(),
            Kind::Float
        );
        assert!(bool::try_from(
            out_bf16_full
                .confidence
                .as_ref()
                .unwrap()
                .plddt
                .isfinite()
                .all()
        )
        .unwrap());
    });
}

#[test]
fn triangle_attention_bf16_sdpa_matches_fp32_without_mask_cancellation() {
    tch::no_grad(|| {
        tch::manual_seed(29);
        let device = if tch::Cuda::is_available() {
            Device::Cuda(0)
        } else {
            Device::Cpu
        };
        let mut vs_f32 = VarStore::new(device);
        let att_f32 = TriangleAttention::new(
            vs_f32.root().sub("att"),
            24,
            Some(6),
            Some(4),
            Some(true),
            None,
            device,
        );
        let x_f32 = Tensor::randn([1, 12, 12, 24], (Kind::Float, device));
        let mask_f32 = Tensor::ones([1, 12, 12], (Kind::Float, device));
        let ref_out = att_f32.forward(&x_f32, Some(&mask_f32), None, false);

        vs_f32.bfloat16();
        let x_bf16 = x_f32.to_kind(Kind::BFloat16);
        let mask_bf16 = mask_f32.to_kind(Kind::BFloat16);
        for use_kernels in [false, true] {
            let out_bf16 = att_f32
                .forward(&x_bf16, Some(&mask_bf16), None, use_kernels)
                .to_kind(Kind::Float);
            assert!(bool::try_from(out_bf16.isfinite().all()).unwrap());
            let max_diff = (&out_bf16 - &ref_out).abs().max().double_value(&[]);
            assert!(
                max_diff < 0.05,
                "TriangleAttention BF16 (use_kernels={use_kernels}) diverged from FP32: max_diff={max_diff}"
            );
        }
    });
}
