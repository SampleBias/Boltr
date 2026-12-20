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

#[test]
fn pairformer_triangle_kernels_match_fp32_reference_across_production_and_edge_shapes() {
    tch::no_grad(|| {
        let device = if tch::Cuda::is_available() {
            Device::Cuda(0)
        } else {
            Device::Cpu
        };

        // Cover production D=32 (Tensor-Core path on sm>=80) and general D=16, across
        // tail/non-power-of-two lengths including N=1, 17, 33, 65 and partial + all-zero rows.
        for &(c_in, c_hidden, no_heads, seq_len) in &[
            (128_i64, 32_i64, 4_i64, 1_i64),
            (128, 32, 4, 17),
            (128, 32, 4, 33),
            (128, 32, 4, 65),
            (64, 16, 4, 19),
        ] {
            tch::manual_seed(300 + seq_len + c_hidden);
            let mut vs = VarStore::new(device);
            let att_s = TriangleAttention::new(
                vs.root().sub("att_s"),
                c_in,
                Some(c_hidden),
                Some(no_heads),
                Some(true),
                None,
                device,
            );
            let att_e = TriangleAttention::new_ending_node(
                vs.root().sub("att_e"),
                c_in,
                Some(c_hidden),
                Some(no_heads),
                None,
                device,
            );
            let mul_o =
                TriangleMultiplicationOutgoing::new(vs.root().sub("mul_o"), Some(c_in), device);
            let mul_i =
                TriangleMultiplicationIncoming::new(vs.root().sub("mul_i"), Some(c_in), device);

            let x_f32 = Tensor::randn([1, seq_len, seq_len, c_in], (Kind::Float, device)) * 0.5;
            let mut mask_vals = vec![1.0_f32; (seq_len * seq_len) as usize];
            if seq_len >= 5 {
                // Partially mask tail columns and leave the final row completely masked.
                for r in 0..seq_len {
                    mask_vals[(r * seq_len + seq_len - 1) as usize] = 0.0;
                }
                for c in 0..seq_len {
                    mask_vals[((seq_len - 1) * seq_len + c) as usize] = 0.0;
                }
            }
            let mask_f32 = Tensor::from_slice(&mask_vals)
                .reshape([1, seq_len, seq_len])
                .to_device(device);

            // FP32 fast kernels vs FP32 reference
            let ref_s = att_s.forward(&x_f32, Some(&mask_f32), None, false);
            let fast_s = att_s.forward(&x_f32, Some(&mask_f32), Some(16), true);
            assert!(bool::try_from(fast_s.isfinite().all()).unwrap());
            let diff_s = (&fast_s - &ref_s).abs().max().double_value(&[]);
            assert!(
                diff_s < 1e-4,
                "TriAttn start FP32 N={seq_len} D={c_hidden} max_diff={diff_s}"
            );

            let ref_e = att_e.forward(&x_f32, Some(&mask_f32), None, false);
            let fast_e = att_e.forward(&x_f32, Some(&mask_f32), Some(16), true);
            assert!(bool::try_from(fast_e.isfinite().all()).unwrap());
            let diff_e = (&fast_e - &ref_e).abs().max().double_value(&[]);
            assert!(
                diff_e < 1e-4,
                "TriAttn end FP32 N={seq_len} D={c_hidden} max_diff={diff_e}"
            );

            let ref_mo = mul_o.forward(&x_f32, &mask_f32, false);
            let fast_mo = mul_o.forward(&x_f32, &mask_f32, true);
            assert!(bool::try_from(fast_mo.isfinite().all()).unwrap());
            let diff_mo = (&fast_mo - &ref_mo).abs().max().double_value(&[]);
            assert!(
                diff_mo < 1e-4,
                "TriMulOut FP32 N={seq_len} D={c_in} max_diff={diff_mo}"
            );

            let ref_mi = mul_i.forward(&x_f32, &mask_f32, false);
            let fast_mi = mul_i.forward(&x_f32, &mask_f32, true);
            assert!(bool::try_from(fast_mi.isfinite().all()).unwrap());
            let diff_mi = (&fast_mi - &ref_mi).abs().max().double_value(&[]);
            assert!(
                diff_mi < 1e-4,
                "TriMulIn FP32 N={seq_len} D={c_in} max_diff={diff_mi}"
            );

            // BF16 fast kernels vs BF16 reference (isolates kernel error) and FP32 reference.
            // Check finiteness across all rows (including the all-masked padding row) and check
            // tight tolerances on the unmasked valid block where `-1e9` padding bias does not dominate.
            vs.bfloat16();
            let x_bf16 = x_f32.to_kind(Kind::BFloat16);
            let mask_bf16 = mask_f32.to_kind(Kind::BFloat16);
            let valid_n = if seq_len >= 5 { seq_len - 1 } else { seq_len };
            let slice_valid = |t: &Tensor| t.narrow(1, 0, valid_n).narrow(2, 0, valid_n);

            let bf_ref_s = att_s
                .forward(&x_bf16, Some(&mask_bf16), None, false)
                .to_kind(Kind::Float);
            let bf_s = att_s
                .forward(&x_bf16, Some(&mask_bf16), Some(16), true)
                .to_kind(Kind::Float);
            assert!(bool::try_from(bf_s.isfinite().all()).unwrap());
            let bf_kern_s = (&slice_valid(&bf_s) - &slice_valid(&bf_ref_s))
                .abs()
                .max()
                .double_value(&[]);
            let bf_mean_s = (&slice_valid(&bf_s) - &slice_valid(&ref_s))
                .abs()
                .mean(Kind::Float)
                .double_value(&[]);
            let bf_max_s = (&slice_valid(&bf_s) - &slice_valid(&ref_s))
                .abs()
                .max()
                .double_value(&[]);
            assert!(
                bf_kern_s < 0.05 && bf_mean_s < 0.01 && bf_max_s < 0.10,
                "TriAttn start BF16 N={seq_len} D={c_hidden} kern={bf_kern_s} fp32_mean={bf_mean_s} fp32_max={bf_max_s}"
            );

            let bf_ref_e = att_e
                .forward(&x_bf16, Some(&mask_bf16), None, false)
                .to_kind(Kind::Float);
            let bf_e = att_e
                .forward(&x_bf16, Some(&mask_bf16), Some(16), true)
                .to_kind(Kind::Float);
            assert!(bool::try_from(bf_e.isfinite().all()).unwrap());
            let bf_kern_e = (&slice_valid(&bf_e) - &slice_valid(&bf_ref_e))
                .abs()
                .max()
                .double_value(&[]);
            let bf_mean_e = (&slice_valid(&bf_e) - &slice_valid(&ref_e))
                .abs()
                .mean(Kind::Float)
                .double_value(&[]);
            let bf_max_e = (&slice_valid(&bf_e) - &slice_valid(&ref_e))
                .abs()
                .max()
                .double_value(&[]);
            assert!(
                bf_kern_e < 0.05 && bf_mean_e < 0.01 && bf_max_e < 0.10,
                "TriAttn end BF16 N={seq_len} D={c_hidden} kern={bf_kern_e} fp32_mean={bf_mean_e} fp32_max={bf_max_e}"
            );

            let bf_ref_mo = mul_o
                .forward(&x_bf16, &mask_bf16, false)
                .to_kind(Kind::Float);
            let bf_mo = mul_o
                .forward(&x_bf16, &mask_bf16, true)
                .to_kind(Kind::Float);
            assert!(bool::try_from(bf_mo.isfinite().all()).unwrap());
            let bf_kern_mo = (&slice_valid(&bf_mo) - &slice_valid(&bf_ref_mo))
                .abs()
                .max()
                .double_value(&[]);
            let bf_mean_mo = (&slice_valid(&bf_mo) - &slice_valid(&ref_mo))
                .abs()
                .mean(Kind::Float)
                .double_value(&[]);
            let bf_max_mo = (&slice_valid(&bf_mo) - &slice_valid(&ref_mo))
                .abs()
                .max()
                .double_value(&[]);
            assert!(
                bf_kern_mo < 0.08 && bf_mean_mo < 0.01 && bf_max_mo < 0.12,
                "TriMulOut BF16 N={seq_len} D={c_in} kern={bf_kern_mo} fp32_mean={bf_mean_mo} fp32_max={bf_max_mo}"
            );

            let bf_ref_mi = mul_i
                .forward(&x_bf16, &mask_bf16, false)
                .to_kind(Kind::Float);
            let bf_mi = mul_i
                .forward(&x_bf16, &mask_bf16, true)
                .to_kind(Kind::Float);
            assert!(bool::try_from(bf_mi.isfinite().all()).unwrap());
            let bf_kern_mi = (&slice_valid(&bf_mi) - &slice_valid(&bf_ref_mi))
                .abs()
                .max()
                .double_value(&[]);
            let bf_mean_mi = (&slice_valid(&bf_mi) - &slice_valid(&ref_mi))
                .abs()
                .mean(Kind::Float)
                .double_value(&[]);
            let bf_max_mi = (&slice_valid(&bf_mi) - &slice_valid(&ref_mi))
                .abs()
                .max()
                .double_value(&[]);
            assert!(
                bf_kern_mi < 0.08 && bf_mean_mi < 0.01 && bf_max_mi < 0.12,
                "TriMulIn BF16 N={seq_len} D={c_in} kern={bf_kern_mi} fp32_mean={bf_mean_mi} fp32_max={bf_max_mi}"
            );
        }
    });
}

#[cfg(feature = "cuda-kernels")]
#[test]
fn cuda_kernels_direct_abi_matches_torch_reference() {
    use boltr_backend_tch::cuda_kernels::{
        is_compiled, try_mul_sigmoid, try_triangle_attention_fwd, try_triangle_mult_gate_pack,
        try_triangle_mult_transpose_layernorm,
    };

    assert!(is_compiled());
    assert!(
        tch::Cuda::is_available(),
        "cuda-kernels direct ABI test requires a visible CUDA GPU"
    );

    tch::no_grad(|| {
        let device = Device::Cuda(0);
        for &(b, i, j, h, d) in &[
            (1_i64, 65_i64, 65_i64, 4_i64, 32_i64),
            (2, 33, 33, 4, 32),
            (1, 13, 37, 4, 32),
            (1, 19, 19, 3, 64),
        ] {
            tch::manual_seed(700 + i + j + d);
            let q = Tensor::randn([b, i, j, h * d], (Kind::Float, device)) * 0.5;
            let k = Tensor::randn([b, i, j, h * d], (Kind::Float, device)) * 0.5;
            let v = Tensor::randn([b, i, j, h * d], (Kind::Float, device)) * 0.5;
            let tb = Tensor::randn([b, h, j, j], (Kind::Float, device)) * 0.5;
            let g = Tensor::randn([b, i, j, h * d], (Kind::Float, device));
            let mask = Tensor::rand([b, i, j], (Kind::Float, device))
                .gt(0.2)
                .to_kind(Kind::Float);
            let scale = 1.0 / (d as f64).sqrt();

            // Reference FP32 attention
            let q4 = q.reshape([b, i, j, h, d]).transpose(2, 3) * scale;
            let k4 = k.reshape([b, i, j, h, d]).transpose(2, 3);
            let v4 = v.reshape([b, i, j, h, d]).transpose(2, 3);
            let mask_bias = (&mask.unsqueeze(-2).unsqueeze(-3) - 1.0) * 1e9;
            let attn = (q4.matmul(&k4.transpose(-1, -2)) + tb.unsqueeze(1) + mask_bias)
                .softmax(-1, Kind::Float);
            let ref_ungated = attn.matmul(&v4).transpose(2, 3).reshape([b, i, j, h * d]);
            let ref_gated = &ref_ungated * g.sigmoid();

            // Direct FP32 kernel (ungated + gated)
            let out_f32_u =
                try_triangle_attention_fwd(&q, &k, &v, &tb, &mask, None, h, d, scale, 1e9)
                    .expect("f32 ungated cuda tri_attn");
            let diff_f32_u = (&out_f32_u - &ref_ungated).abs().max().double_value(&[]);
            assert!(
                diff_f32_u < 1e-4,
                "direct f32 ungated I={i} J={j} D={d} max_diff={diff_f32_u}"
            );

            let out_f32_g =
                try_triangle_attention_fwd(&q, &k, &v, &tb, &mask, Some(&g), h, d, scale, 1e9)
                    .expect("f32 gated cuda tri_attn");
            let diff_f32_g = (&out_f32_g - &ref_gated).abs().max().double_value(&[]);
            assert!(
                diff_f32_g < 1e-4,
                "direct f32 gated I={i} J={j} D={d} max_diff={diff_f32_g}"
            );

            // Direct BF16 kernel (exercises D=32 mma.sync Tensor Core path and D=64 general path)
            let out_bf16_g = try_triangle_attention_fwd(
                &q.to_kind(Kind::BFloat16),
                &k.to_kind(Kind::BFloat16),
                &v.to_kind(Kind::BFloat16),
                &tb.to_kind(Kind::BFloat16),
                &mask.to_kind(Kind::BFloat16),
                Some(&g.to_kind(Kind::BFloat16)),
                h,
                d,
                scale,
                1e9,
            )
            .expect("bf16 gated cuda tri_attn")
            .to_kind(Kind::Float);
            let diff_bf16_g = (&out_bf16_g - &ref_gated).abs().max().double_value(&[]);
            assert!(
                diff_bf16_g < 2.5e-2,
                "direct bf16 gated I={i} J={j} D={d} max_diff={diff_bf16_g}"
            );
        }

        // Direct TriangleMultiplication gate_pack + transpose_layernorm + mul_sigmoid checks (B=1 and B=2)
        for &(b, n, d) in &[(1_i64, 65_i64, 128_i64), (2, 33, 128)] {
            let p = Tensor::randn([b, n, n, 2 * d], (Kind::Float, device));
            let g = Tensor::randn([b, n, n, 2 * d], (Kind::Float, device));
            let m = Tensor::rand([b, n, n], (Kind::Float, device))
                .gt(0.25)
                .to_kind(Kind::Float);
            let ref_pg = &p * g.sigmoid() * m.unsqueeze(-1);
            let ref_chunks = ref_pg.chunk(2, -1);
            let ref_a = ref_chunks[0].permute([0, 3, 1, 2]).contiguous();
            let ref_b = ref_chunks[1].permute([0, 3, 1, 2]).contiguous();

            let (a_f32, b_f32) = try_triangle_mult_gate_pack(&p, &g, &m).expect("f32 gate_pack");
            assert!((&a_f32 - &ref_a).abs().max().double_value(&[]) < 1e-5);
            assert!((&b_f32 - &ref_b).abs().max().double_value(&[]) < 1e-5);

            let (a_bf, b_bf) = try_triangle_mult_gate_pack(
                &p.to_kind(Kind::BFloat16),
                &g.to_kind(Kind::BFloat16),
                &m.to_kind(Kind::BFloat16),
            )
            .expect("bf16 gate_pack");
            assert!(
                (&a_bf.to_kind(Kind::Float) - &ref_a)
                    .abs()
                    .max()
                    .double_value(&[])
                    < 3e-2
            );
            assert!(
                (&b_bf.to_kind(Kind::Float) - &ref_b)
                    .abs()
                    .max()
                    .double_value(&[])
                    < 3e-2
            );

            let w = Tensor::randn([d], (Kind::Float, device));
            let bias = Tensor::randn([d], (Kind::Float, device));
            let ref_ln = Tensor::layer_norm(
                &ref_a.permute([0, 2, 3, 1]),
                &[d],
                Some(&w),
                Some(&bias),
                1e-5,
                true,
            );
            let ln_f32 = try_triangle_mult_transpose_layernorm(&ref_a, &w, &bias, 1e-5)
                .expect("f32 transpose_layernorm");
            assert!((&ln_f32 - &ref_ln).abs().max().double_value(&[]) < 1e-4);

            let ref_a_bf = ref_a.to_kind(Kind::BFloat16);
            let w_bf = w.to_kind(Kind::BFloat16);
            let bias_bf = bias.to_kind(Kind::BFloat16);
            let ref_ln_bf = Tensor::layer_norm(
                &ref_a_bf.permute([0, 2, 3, 1]),
                &[d],
                Some(&w_bf),
                Some(&bias_bf),
                1e-5,
                true,
            )
            .to_kind(Kind::Float);
            let ln_bf = try_triangle_mult_transpose_layernorm(&ref_a_bf, &w_bf, &bias_bf, 1e-5)
                .expect("bf16 transpose_layernorm")
                .to_kind(Kind::Float);
            // Tight kernel parity against PyTorch's BF16 LayerNorm on identical BF16 inputs, plus
            // FP32 accuracy bound (1 BF16 ULP at |y|~12 is 0.0625).
            assert!((&ln_bf - &ref_ln_bf).abs().max().double_value(&[]) < 1e-2);
            assert!((&ln_bf - &ref_ln).abs().mean(Kind::Float).double_value(&[]) < 5e-3);
            assert!((&ln_bf - &ref_ln).abs().max().double_value(&[]) < 0.10);

            let ms_f32 = try_mul_sigmoid(&p, &g).expect("f32 mul_sigmoid");
            assert!((&ms_f32 - (&p * g.sigmoid())).abs().max().double_value(&[]) < 1e-5);

            let p_bf = p.to_kind(Kind::BFloat16);
            let g_bf = g.to_kind(Kind::BFloat16);
            let ref_ms_bf = (&p_bf * g_bf.sigmoid()).to_kind(Kind::Float);
            let ms_bf = try_mul_sigmoid(&p_bf, &g_bf)
                .expect("bf16 mul_sigmoid")
                .to_kind(Kind::Float);
            assert!((&ms_bf - &ref_ms_bf).abs().max().double_value(&[]) < 3e-2);
        }
    });
}
