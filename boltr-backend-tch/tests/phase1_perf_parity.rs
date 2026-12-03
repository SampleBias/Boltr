#![cfg(feature = "tch-backend")]
//! Phase 1 parity and release-profile CPU microbenchmarks.

use std::time::Instant;

use boltr_backend_tch::boltz2::atom_window_keys::{
    get_indexing_matrix, single_to_keys, WindowKeyGather,
};
use boltr_backend_tch::boltz2::{
    DiffusionConditioningOutput, DiffusionModule, TemplateFeatures, TemplateV2Module,
    BOLTZ_NUM_TOKENS,
};
use tch::nn::VarStore;
use tch::{Device, Kind, Tensor};

#[test]
fn phase1_optimizations_preserve_parity() {
    tch::no_grad(|| {
        let device = Device::Cpu;
        let (k, w, h) = (16_i64, 32_i64, 128_i64);
        let single = Tensor::randn([2, k * w, 32], (Kind::Float, device));
        let im = get_indexing_matrix(k, w, h, device);
        let gather = WindowKeyGather::new(k, w, h, device);
        let diff = (&gather.gather(&single) - single_to_keys(&single, &im, w, h))
            .abs()
            .max()
            .double_value(&[]);
        assert_eq!(diff, 0.0);

        let vs = VarStore::new(device);
        let dm = DiffusionModule::new(
            vs.root(),
            32,
            16,
            w,
            h,
            16.0,
            256,
            2,
            4,
            2,
            4,
            2,
            4,
            2,
            device,
        );
        for (_, mut weight) in vs.variables() {
            weight.copy_(&(Tensor::randn_like(&weight) * 0.05));
        }
        let n_tok = 16_i64;
        let n_atoms = 4 * w;
        let cond = DiffusionConditioningOutput {
            q: Tensor::randn([1, n_atoms, 16], (Kind::Float, device)),
            c: Tensor::randn([1, n_atoms, 16], (Kind::Float, device)),
            p: Tensor::randn([1, 4, w, h, 8], (Kind::Float, device)),
            indexing_matrix: get_indexing_matrix(4, w, h, device),
            atom_enc_bias: Tensor::randn([1, 4, w, h, 8], (Kind::Float, device)),
            atom_dec_bias: Tensor::randn([1, 4, w, h, 8], (Kind::Float, device)),
            token_trans_bias: Tensor::randn([1, n_tok, n_tok, 8], (Kind::Float, device)),
        };
        let s_inputs = Tensor::randn([1, n_tok, 32], (Kind::Float, device));
        let s_trunk = Tensor::randn([1, n_tok, 32], (Kind::Float, device));
        let token_mask = Tensor::ones([1, n_tok], (Kind::Float, device));
        let atom_mask = Tensor::ones([1, n_atoms], (Kind::Float, device));
        let a2t = (Tensor::arange(n_atoms, (Kind::Int64, device)) / 8)
            .to_kind(Kind::Int64)
            .view([1, n_atoms])
            .one_hot(n_tok)
            .to_kind(Kind::Float);
        let r_noisy = Tensor::randn([2, n_atoms, 3], (Kind::Float, device));
        let times = Tensor::randn([2], (Kind::Float, device));

        let uncached = dm.forward(
            &s_inputs,
            &s_trunk,
            &r_noisy,
            &times,
            &cond,
            &token_mask,
            &atom_mask,
            &a2t,
            2,
        );
        let chunk = dm.prepare_chunk(
            0,
            &s_inputs,
            &s_trunk,
            &cond,
            &token_mask,
            &atom_mask,
            &a2t,
            2,
        );
        let cached = dm.forward_prepared(&r_noisy, &times, &chunk);
        assert!(cached.allclose(&uncached, 1e-5, 1e-6, false));
    });
}

#[test]
#[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
fn bench_phase1_cpu_kernels() {
    tch::no_grad(|| {
        tch::manual_seed(42);
        let device = Device::Cpu;

        // 1. Window key remapping: M=2048 atoms (K=64 windows), W=32, H=128, D=128
        let (k, w, h, d) = (64_i64, 32_i64, 128_i64, 128_i64);
        let single = Tensor::randn([1, k * w, d], (Kind::Float, device));
        let im = get_indexing_matrix(k, w, h, device);
        let gather = WindowKeyGather::new(k, w, h, device);
        let _ = single_to_keys(&single, &im, w, h);
        let _ = gather.gather(&single);
        let iters_win = 100_u32;
        let t0 = Instant::now();
        for _ in 0..iters_win {
            let _ = single_to_keys(&single, &im, w, h);
        }
        let einsum_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters_win);
        let t1 = Instant::now();
        for _ in 0..iters_win {
            let _ = gather.gather(&single);
        }
        let gather_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters_win);
        let win_diff = (&gather.gather(&single) - single_to_keys(&single, &im, w, h))
            .abs()
            .max()
            .double_value(&[]);

        // 2. TemplateV2Module: B=1, T=4, N=64, token_z=64, template_dim=32, blocks=2
        let vs_t = VarStore::new(device);
        let tmpl = TemplateV2Module::new(
            vs_t.root().sub("tmpl"),
            64,
            32,
            2,
            Some(0.0),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            device,
        );
        for (_, mut weight) in vs_t.variables() {
            weight.copy_(&(Tensor::randn_like(&weight) * 0.05));
        }
        let n_t = 64_i64;
        let z = Tensor::randn([1, n_t, n_t, 64], (Kind::Float, device));
        let pair_mask = Tensor::ones([1, n_t, n_t], (Kind::Float, device));
        let restype = Tensor::rand([1, 4, n_t, BOLTZ_NUM_TOKENS], (Kind::Float, device));
        let rot = Tensor::eye(3, (Kind::Float, device))
            .view([1, 1, 1, 3, 3])
            .expand([1, 4, n_t, 3, 3], false);
        let ft = Tensor::randn([1, 4, n_t, 3], (Kind::Float, device));
        let mf = Tensor::ones([1, 4, n_t], (Kind::Float, device));
        let cb = Tensor::randn([1, 4, n_t, 3], (Kind::Float, device));
        let ca = Tensor::randn([1, 4, n_t, 3], (Kind::Float, device));
        let mcb = Tensor::ones([1, 4, n_t], (Kind::Float, device));
        let vis = Tensor::zeros([1, 4, n_t], (Kind::Int64, device));

        let mask_all4 = Tensor::ones([1, 4, n_t], (Kind::Float, device));
        let mask_one = Tensor::zeros([1, 4, n_t], (Kind::Float, device));
        let _ = mask_one.select(1, 0).fill_(1.0);
        let mask_zero = Tensor::zeros([1, 4, n_t], (Kind::Float, device));

        let feats_4 = TemplateFeatures {
            template_restype: &restype,
            template_frame_rot: &rot,
            template_frame_t: &ft,
            template_mask_frame: &mf,
            template_cb: &cb,
            template_ca: &ca,
            template_mask_cb: &mcb,
            visibility_ids: &vis,
            template_mask: &mask_all4,
        };
        let feats_1 = TemplateFeatures {
            template_mask: &mask_one,
            ..feats_4
        };
        let feats_0 = TemplateFeatures {
            template_mask: &mask_zero,
            ..feats_4
        };
        let _ = tmpl.forward(&z, &feats_4, &pair_mask, false);
        let _ = tmpl.forward(&z, &feats_1, &pair_mask, false);
        let _ = tmpl.forward(&z, &feats_0, &pair_mask, false);
        let iters_t = 5_u32;
        let t0 = Instant::now();
        for _ in 0..iters_t {
            let _ = tmpl.forward(&z, &feats_4, &pair_mask, false);
        }
        let tmpl_4slot_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters_t);
        let t1 = Instant::now();
        for _ in 0..iters_t {
            let _ = tmpl.forward(&z, &feats_1, &pair_mask, false);
        }
        let tmpl_1slot_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters_t);
        let iters_zero = 200_u32;
        let t2 = Instant::now();
        for _ in 0..iters_zero {
            let _ = tmpl.forward(&z, &feats_0, &pair_mask, false);
        }
        let tmpl_0slot_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters_zero);

        // 3. DiffusionModule 20-step denoiser loop: uncached vs PreparedScoreChunk
        let vs_d = VarStore::new(device);
        let dm = DiffusionModule::new(
            vs_d.root(),
            64,
            32,
            32,
            128,
            16.0,
            256,
            3,
            4,
            4,
            4,
            3,
            4,
            2,
            device,
        );
        for (_, mut weight) in vs_d.variables() {
            weight.copy_(&(Tensor::randn_like(&weight) * 0.05));
        }
        let n_tok = 64_i64;
        let n_atoms = 512_i64; // K = 16 windows
        let cond = DiffusionConditioningOutput {
            q: Tensor::randn([1, n_atoms, 32], (Kind::Float, device)),
            c: Tensor::randn([1, n_atoms, 32], (Kind::Float, device)),
            p: Tensor::randn([1, 16, 32, 128, 12], (Kind::Float, device)),
            indexing_matrix: get_indexing_matrix(16, 32, 128, device),
            atom_enc_bias: Tensor::randn([1, 16, 32, 128, 12], (Kind::Float, device)),
            atom_dec_bias: Tensor::randn([1, 16, 32, 128, 12], (Kind::Float, device)),
            token_trans_bias: Tensor::randn([1, n_tok, n_tok, 16], (Kind::Float, device)),
        };
        let s_inputs = Tensor::randn([1, n_tok, 64], (Kind::Float, device));
        let s_trunk = Tensor::randn([1, n_tok, 64], (Kind::Float, device));
        let token_mask = Tensor::ones([1, n_tok], (Kind::Float, device));
        let atom_mask = Tensor::ones([1, n_atoms], (Kind::Float, device));
        let a2t = (Tensor::arange(n_atoms, (Kind::Int64, device)) / 8)
            .to_kind(Kind::Int64)
            .view([1, n_atoms])
            .one_hot(n_tok)
            .to_kind(Kind::Float);
        let r_noisy = Tensor::randn([2, n_atoms, 3], (Kind::Float, device));
        let times = Tensor::randn([2], (Kind::Float, device));

        let out_uncached = dm.forward(
            &s_inputs,
            &s_trunk,
            &r_noisy,
            &times,
            &cond,
            &token_mask,
            &atom_mask,
            &a2t,
            2,
        );
        let chunk = dm.prepare_chunk(
            0,
            &s_inputs,
            &s_trunk,
            &cond,
            &token_mask,
            &atom_mask,
            &a2t,
            2,
        );
        let out_cached = dm.forward_prepared(&r_noisy, &times, &chunk);
        let dm_diff = (&out_cached - &out_uncached).abs().max().double_value(&[]);

        for _ in 0..3 {
            let _ = dm.forward_prepared(&r_noisy, &times, &chunk);
            let _ = dm.forward(
                &s_inputs,
                &s_trunk,
                &r_noisy,
                &times,
                &cond,
                &token_mask,
                &atom_mask,
                &a2t,
                2,
            );
        }

        let steps = 50_u32;
        let t0 = Instant::now();
        for _ in 0..steps {
            let _ = dm.forward(
                &s_inputs,
                &s_trunk,
                &r_noisy,
                &times,
                &cond,
                &token_mask,
                &atom_mask,
                &a2t,
                2,
            );
        }
        let dm_uncached_20steps_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let chunk_b = dm.prepare_chunk(
            0,
            &s_inputs,
            &s_trunk,
            &cond,
            &token_mask,
            &atom_mask,
            &a2t,
            2,
        );
        for _ in 0..steps {
            let _ = dm.forward_prepared(&r_noisy, &times, &chunk_b);
        }
        let dm_prepared_20steps_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let report = serde_json::json!({
            "window_keys_k64_w32_h128_d128": {
                "before_einsum_ms": einsum_ms,
                "after_gather_ms": gather_ms,
                "speedup_x": einsum_ms / gather_ms,
                "max_abs_diff": win_diff,
            },
            "template_v2_t4_n64_blocks2": {
                "dense_4slot_ms": tmpl_4slot_ms,
                "sliced_1slot_ms": tmpl_1slot_ms,
                "zero_skip_ms": tmpl_0slot_ms,
                "speedup_1slot_vs_4slot_x": tmpl_4slot_ms / tmpl_1slot_ms,
                "speedup_0slot_vs_4slot_x": tmpl_4slot_ms / tmpl_0slot_ms,
            },
            "denoiser_50steps_mult2_n64_m512": {
                "uncached_forward_ms": dm_uncached_20steps_ms,
                "prepared_chunk_ms": dm_prepared_20steps_ms,
                "speedup_x": dm_uncached_20steps_ms / dm_prepared_20steps_ms,
                "max_abs_diff": dm_diff,
            }
        });
        println!(
            "PHASE1_BENCH_JSON={}",
            serde_json::to_string(&report).unwrap()
        );
    });
}
