//! Structure module: `DiffusionModule` (score network) and `AtomDiffusion` (sampler).
//!
//! Reference: `boltz-reference/src/boltz/model/modules/diffusionv2.py`
//!
//! The score model (`DiffusionModule`) receives noisy coordinates and conditioning
//! from `DiffusionConditioning`, processes through an atom attention encoder,
//! a full-sequence diffusion transformer, and an atom attention decoder to produce
//! position updates.
//!
//! `AtomDiffusion` wraps the score model with EDM-style preconditioning and
//! Karras et al. ODE sampling.

use tch::nn::{Module, Path};
use tch::{Device, Kind, Tensor};

use crate::tch_compat::{layer_norm_1d, linear_no_bias};

use super::atom_window_keys::WindowKeyGather;
use super::diffusion_conditioning::DiffusionConditioningOutput;
use super::diffusion_geometry::{compute_random_augmentation, weighted_rigid_align};
use super::encoders::{AtomAttentionDecoder, AtomAttentionEncoder, SingleConditioning};
use super::potentials::{get_potentials_boltz2, PotentialBatchFeats};
use super::steering::SteeringParams;
use super::transformers::DiffusionTransformer;

/// Step-invariant conditioning and window gather state for one denoiser microbatch.
pub struct PreparedScoreChunk {
    offset: i64,
    count: i64,
    s_embedded: Tensor,
    q_rep: Tensor,
    c_rep: Tensor,
    atom_enc_biases: Vec<Tensor>,
    atom_dec_biases: Vec<Tensor>,
    a2t_f32: Tensor,
    a2t_mean_t: Tensor,
    token_trans_biases: Vec<Tensor>,
    gather: WindowKeyGather,
}

pub(crate) struct PreparedScorePlan {
    total: i64,
    chunks: Vec<PreparedScoreChunk>,
}

// ---------------------------------------------------------------------------
// DiffusionModule  (score network)
// ---------------------------------------------------------------------------

/// The score model: atom encoder → token transformer → atom decoder.
pub struct DiffusionModule {
    sigma_data: f64,
    single_conditioner: SingleConditioning,
    atom_attention_encoder: AtomAttentionEncoder,
    s_to_a_linear_norm: tch::nn::LayerNorm,
    s_to_a_linear_linear: tch::nn::Linear,
    token_transformer: DiffusionTransformer,
    a_norm: tch::nn::LayerNorm,
    atom_attention_decoder: AtomAttentionDecoder,
    token_s: i64,
}

impl DiffusionModule {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path: Path<'_>,
        token_s: i64,
        atom_s: i64,
        atoms_per_window_queries: i64,
        atoms_per_window_keys: i64,
        sigma_data: f64,
        dim_fourier: i64,
        atom_encoder_depth: i64,
        atom_encoder_heads: i64,
        token_transformer_depth: i64,
        token_transformer_heads: i64,
        atom_decoder_depth: i64,
        atom_decoder_heads: i64,
        conditioning_transition_layers: i64,
        device: Device,
    ) -> Self {
        let two_ts = 2 * token_s;

        let single_conditioner = SingleConditioning::new(
            path.sub("single_conditioner"),
            sigma_data,
            token_s,
            dim_fourier,
            conditioning_transition_layers,
            2,
            device,
        );

        let atom_attention_encoder = AtomAttentionEncoder::new(
            path.sub("atom_attention_encoder"),
            atom_s,
            token_s,
            atoms_per_window_queries,
            atoms_per_window_keys,
            atom_encoder_depth,
            atom_encoder_heads,
            true,
            device,
        );

        let s_to_a_linear_norm = layer_norm_1d(path.sub("s_to_a_linear").sub("0"), two_ts);
        let s_to_a_linear_linear =
            linear_no_bias(path.sub("s_to_a_linear").sub("1"), two_ts, two_ts);

        let token_transformer = DiffusionTransformer::new(
            path.sub("token_transformer"),
            token_transformer_depth,
            token_transformer_heads,
            two_ts,
            Some(two_ts),
            true,
            device,
        );

        let a_norm = layer_norm_1d(path.sub("a_norm"), two_ts);

        let atom_attention_decoder = AtomAttentionDecoder::new(
            path.sub("atom_attention_decoder"),
            atom_s,
            token_s,
            atoms_per_window_queries,
            atoms_per_window_keys,
            atom_decoder_depth,
            atom_decoder_heads,
            device,
        );

        Self {
            sigma_data,
            single_conditioner,
            atom_attention_encoder,
            s_to_a_linear_norm,
            s_to_a_linear_linear,
            token_transformer,
            a_norm,
            atom_attention_decoder,
            token_s,
        }
    }

    /// Enable or disable fused SDPA across atom encoder, token transformer, and atom decoder.
    pub fn set_use_sdpa(&mut self, enabled: bool) {
        self.atom_attention_encoder.set_use_sdpa(enabled);
        self.token_transformer.set_use_sdpa(enabled);
        self.atom_attention_decoder.set_use_sdpa(enabled);
    }

    #[must_use]
    pub fn compute_kind(&self) -> Kind {
        self.a_norm.ws.as_ref().map_or(Kind::Float, Tensor::kind)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_chunk(
        &self,
        offset: i64,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        multiplicity: i64,
    ) -> PreparedScoreChunk {
        let score_kind = self.compute_kind();
        let to_score = |t: Tensor| {
            if t.kind() == score_kind {
                t
            } else {
                t.to_kind(score_kind)
            }
        };
        let b_in = s_inputs.size()[0];
        let m_atoms = atom_pad_mask.size()[1];
        let eff_b = b_in * multiplicity;
        let (w, h) = self.atom_attention_encoder.window_dims();
        let nw = m_atoms / w;
        let gather = WindowKeyGather::new(nw, w, h, s_trunk.device());

        let rep = |t: &Tensor| {
            if multiplicity == 1 {
                t.shallow_clone()
            } else {
                t.repeat_interleave_self_int(multiplicity, Some(0), None)
            }
        };

        let s_embedded = self
            .single_conditioner
            .embed_inputs(&to_score(rep(s_trunk)), &to_score(rep(s_inputs)));
        let q_rep = to_score(rep(&cond.q));
        let c_rep = to_score(rep(&cond.c));
        let atom_mask_rep = rep(atom_pad_mask);
        let mask_w = atom_mask_rep.reshape([eff_b * nw, w, 1]);
        let atom_mask_keys_2d = gather
            .windowed_to_keys(&mask_w, eff_b, m_atoms)
            .squeeze_dim(2);

        let enc_b = rep(&cond.atom_enc_bias);
        let atom_enc_bias_w = enc_b.reshape([eff_b * nw, w, h, enc_b.size()[4]]);
        let atom_enc_biases: Vec<Tensor> = self
            .atom_attention_encoder
            .prepare_combined_biases(&atom_enc_bias_w, &atom_mask_keys_2d)
            .into_iter()
            .map(to_score)
            .collect();

        let dec_b = rep(&cond.atom_dec_bias);
        let atom_dec_bias_w = dec_b.reshape([eff_b * nw, w, h, dec_b.size()[4]]);
        let atom_dec_biases: Vec<Tensor> = self
            .atom_attention_decoder
            .prepare_combined_biases(&atom_dec_bias_w, &atom_mask_keys_2d)
            .into_iter()
            .map(to_score)
            .collect();

        let a2t_f32 = rep(&atom_to_token.to_kind(Kind::Float)).contiguous();
        // Keep the transpose as a view, as the uncached encoder and upstream Boltz do. A contiguous
        // copy holds the same values, but on CUDA `bmm` then rounds differently and the
        // released-checkpoint replay no longer matches upstream bit for bit.
        let a2t_mean_t = (&a2t_f32
            / (a2t_f32.sum_dim_intlist(&[1i64][..], true, Kind::Float) + 1e-6))
            .transpose(1, 2);

        let token_mask_rep = rep(&token_pad_mask.to_kind(Kind::Float));
        let token_trans_bias_rep = rep(&cond.token_trans_bias.to_kind(Kind::Float));
        let token_trans_biases: Vec<Tensor> = self
            .token_transformer
            .prepare_combined_biases(&token_trans_bias_rep, &token_mask_rep)
            .into_iter()
            .map(to_score)
            .collect();

        PreparedScoreChunk {
            offset,
            count: eff_b,
            s_embedded,
            q_rep,
            c_rep,
            atom_enc_biases,
            atom_dec_biases,
            a2t_f32,
            a2t_mean_t,
            token_trans_biases,
            gather,
        }
    }

    pub fn forward_prepared(
        &self,
        r_noisy: &Tensor,
        times: &Tensor,
        chunk: &PreparedScoreChunk,
    ) -> Tensor {
        let out_kind = r_noisy.kind();
        let score_kind = self.compute_kind();
        let r_in = if out_kind == score_kind {
            r_noisy.shallow_clone()
        } else {
            r_noisy.to_kind(score_kind)
        };

        let (s, _normed_fourier) = self
            .single_conditioner
            .forward_from_embedded(times, &chunk.s_embedded);

        let (a, q_skip) = self.atom_attention_encoder.forward_cached(
            &chunk.q_rep,
            &chunk.c_rep,
            &chunk.atom_enc_biases,
            &chunk.a2t_mean_t,
            &r_in,
            &chunk.gather,
        );

        let s_to_a = self
            .s_to_a_linear_linear
            .forward(&self.s_to_a_linear_norm.forward(&s));
        let mut a = a + s_to_a;

        a = self.token_transformer.forward_precomputed_biases(
            &a,
            &s,
            &chunk.token_trans_biases,
            None,
        );
        a = self.a_norm.forward(&a);

        let out = self.atom_attention_decoder.forward_cached(
            &a,
            &q_skip,
            &chunk.c_rep,
            &chunk.atom_dec_biases,
            &chunk.a2t_f32,
            &chunk.gather,
        );
        if out.kind() == out_kind {
            out
        } else {
            out.to_kind(out_kind)
        }
    }

    /// Score model forward pass.
    ///
    /// * `s_inputs`: `[B, N, token_s]` trunk input embedding
    /// * `s_trunk`: `[B, N, token_s]` trunk output
    /// * `r_noisy`: `[B*mult, M, 3]` scaled noisy coordinates
    /// * `times`: `[B*mult]` scaled noise level
    /// * `cond`: pre-computed `DiffusionConditioningOutput`
    /// * `token_pad_mask`: `[B, N]`
    /// * `atom_pad_mask`: `[B, M]`
    /// * `atom_to_token`: `[B, M, N]`
    /// * `multiplicity`: sampling multiplicity
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        r_noisy: &Tensor,
        times: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        multiplicity: i64,
    ) -> Tensor {
        let s_trunk_rep = s_trunk.repeat_interleave_self_int(multiplicity, Some(0), None);
        let s_inputs_rep = s_inputs.repeat_interleave_self_int(multiplicity, Some(0), None);

        let (s, _normed_fourier) =
            self.single_conditioner
                .forward(times, &s_trunk_rep, &s_inputs_rep);

        // Atom attention encoder
        let (a, q_skip, c_skip) = self.atom_attention_encoder.forward(
            &cond.q,
            &cond.c,
            &cond.atom_enc_bias,
            atom_pad_mask,
            atom_to_token,
            r_noisy,
            multiplicity,
            &cond.indexing_matrix,
        );

        // Token-level processing
        let s_to_a = self
            .s_to_a_linear_linear
            .forward(&self.s_to_a_linear_norm.forward(&s));
        let mut a = a + s_to_a;

        let mask = token_pad_mask
            .repeat_interleave_self_int(multiplicity, Some(0), None)
            .to_kind(Kind::Float);

        a = self.token_transformer.forward(
            &a,
            &s,
            Some(&cond.token_trans_bias.to_kind(Kind::Float)),
            &mask,
            multiplicity,
            None,
        );
        a = self.a_norm.forward(&a);

        // Atom attention decoder → position update
        self.atom_attention_decoder.forward(
            &a,
            &q_skip,
            &c_skip,
            &cond.atom_dec_bias,
            atom_pad_mask,
            atom_to_token,
            multiplicity,
            &cond.indexing_matrix,
        )
    }
}

// ---------------------------------------------------------------------------
// AtomDiffusion  (EDM sampler + preconditioning)
// ---------------------------------------------------------------------------

/// EDM-style diffusion sampler wrapping the score model.
pub struct AtomDiffusion {
    pub score_model: DiffusionModule,
    #[cfg(test)]
    pub(crate) largest_denoiser_batch: std::sync::atomic::AtomicI64,
    sigma_min: f64,
    sigma_max: f64,
    sigma_data: f64,
    rho: f64,
    num_sampling_steps: i64,
    gamma_0: f64,
    gamma_min: f64,
    noise_scale: f64,
    step_scale: f64,
    token_s: i64,
    /// Match Boltz `AtomDiffusion(alignment_reverse_diff=…)` (default `True` in Boltz CLI).
    alignment_reverse_diff: bool,
}

/// Configuration for constructing [`AtomDiffusion`].
pub struct AtomDiffusionConfig {
    pub num_sampling_steps: i64,
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub sigma_data: f64,
    pub rho: f64,
    pub gamma_0: f64,
    pub gamma_min: f64,
    pub noise_scale: f64,
    pub step_scale: f64,
    pub alignment_reverse_diff: bool,
}

impl Default for AtomDiffusionConfig {
    fn default() -> Self {
        Self {
            num_sampling_steps: 5,
            sigma_min: 0.0004,
            sigma_max: 160.0,
            sigma_data: 16.0,
            rho: 7.0,
            gamma_0: 0.8,
            gamma_min: 1.0,
            noise_scale: 1.003,
            step_scale: 1.5,
            alignment_reverse_diff: true,
        }
    }
}

impl AtomDiffusionConfig {
    /// Overlay `diffusion_process_args` from [`crate::boltz_hparams::Boltz2Hparams`] when present.
    pub fn from_boltz2_hparams(h: &crate::boltz_hparams::Boltz2Hparams) -> Self {
        let mut c = Self::default();
        // The reference constructor defaults to false; CLI-specific defaults must
        // not override a checkpoint that omits this option.
        c.alignment_reverse_diff = false;
        let Some(v) = &h.diffusion_process_args else {
            return c;
        };
        let Some(obj) = v.as_object() else {
            return c;
        };
        if let Some(x) = obj.get("num_sampling_steps").and_then(|x| x.as_i64()) {
            c.num_sampling_steps = x;
        }
        if let Some(x) = obj.get("sigma_min").and_then(|x| x.as_f64()) {
            c.sigma_min = x;
        }
        if let Some(x) = obj.get("sigma_max").and_then(|x| x.as_f64()) {
            c.sigma_max = x;
        }
        if let Some(x) = obj.get("sigma_data").and_then(|x| x.as_f64()) {
            c.sigma_data = x;
        }
        if let Some(x) = obj.get("rho").and_then(|x| x.as_f64()) {
            c.rho = x;
        }
        if let Some(x) = obj.get("gamma_0").and_then(|x| x.as_f64()) {
            c.gamma_0 = x;
        }
        if let Some(x) = obj.get("gamma_min").and_then(|x| x.as_f64()) {
            c.gamma_min = x;
        }
        if let Some(x) = obj.get("noise_scale").and_then(|x| x.as_f64()) {
            c.noise_scale = x;
        }
        if let Some(x) = obj.get("step_scale").and_then(|x| x.as_f64()) {
            c.step_scale = x;
        }
        if let Some(x) = obj.get("alignment_reverse_diff").and_then(|x| x.as_bool()) {
            c.alignment_reverse_diff = x;
        }
        c
    }
}

/// Output of the diffusion sampling process.
pub struct DiffusionSampleOutput {
    /// Denoised atom coordinates `[multiplicity, M, 3]`.
    pub sample_atom_coords: Tensor,
}

impl AtomDiffusion {
    /// Build the score model and sampler.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path: Path<'_>,
        token_s: i64,
        atom_s: i64,
        atoms_per_window_queries: i64,
        atoms_per_window_keys: i64,
        dim_fourier: i64,
        atom_encoder_depth: i64,
        atom_encoder_heads: i64,
        token_transformer_depth: i64,
        token_transformer_heads: i64,
        atom_decoder_depth: i64,
        atom_decoder_heads: i64,
        conditioning_transition_layers: i64,
        config: AtomDiffusionConfig,
        device: Device,
    ) -> Self {
        let score_model = DiffusionModule::new(
            path.sub("score_model"),
            token_s,
            atom_s,
            atoms_per_window_queries,
            atoms_per_window_keys,
            config.sigma_data,
            dim_fourier,
            atom_encoder_depth,
            atom_encoder_heads,
            token_transformer_depth,
            token_transformer_heads,
            atom_decoder_depth,
            atom_decoder_heads,
            conditioning_transition_layers,
            device,
        );

        Self {
            score_model,
            #[cfg(test)]
            largest_denoiser_batch: std::sync::atomic::AtomicI64::new(0),
            sigma_min: config.sigma_min,
            sigma_max: config.sigma_max,
            sigma_data: config.sigma_data,
            rho: config.rho,
            num_sampling_steps: config.num_sampling_steps,
            gamma_0: config.gamma_0,
            gamma_min: config.gamma_min,
            noise_scale: config.noise_scale,
            step_scale: config.step_scale,
            token_s,
            alignment_reverse_diff: config.alignment_reverse_diff,
        }
    }

    // ---- EDM preconditioning scalings ----

    fn c_skip(&self, sigma: &Tensor) -> Tensor {
        let sd2 = self.sigma_data * self.sigma_data;
        (sigma.pow_tensor_scalar(2) + sd2).reciprocal() * sd2
    }

    fn c_out(&self, sigma: &Tensor) -> Tensor {
        sigma * self.sigma_data
            / (sigma.pow_tensor_scalar(2) + self.sigma_data * self.sigma_data).sqrt()
    }

    fn c_in(&self, sigma: &Tensor) -> Tensor {
        (sigma.pow_tensor_scalar(2) + self.sigma_data * self.sigma_data)
            .sqrt()
            .reciprocal()
    }

    fn c_noise(&self, sigma: &Tensor) -> Tensor {
        (sigma / self.sigma_data).clamp_min(1e-20).log() * 0.25
    }

    fn sampling_gamma(&self, next_sigma: f64) -> f64 {
        // torch.where builds a float32 gamma vector before Python extracts .item().
        if next_sigma > self.gamma_min {
            f64::from(self.gamma_0 as f32)
        } else {
            0.0
        }
    }

    fn advance_coords(
        &self,
        noisy: &Tensor,
        denoised: &Tensor,
        t_hat: f64,
        sigma_t: f64,
    ) -> Tensor {
        let derivative = (noisy - denoised) / t_hat;
        noisy + self.step_scale * (sigma_t - t_hat) * derivative
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_score_plan(
        &self,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        multiplicity: i64,
        max_parallel_samples: Option<i64>,
    ) -> PreparedScorePlan {
        let total = s_inputs.size()[0] * multiplicity;
        let cap = max_parallel_samples.unwrap_or(total);
        assert!(
            cap > 0 && multiplicity > 0,
            "sample counts must be positive"
        );
        if total <= cap {
            let chunk = self.score_model.prepare_chunk(
                0,
                s_inputs,
                s_trunk,
                cond,
                token_pad_mask,
                atom_pad_mask,
                atom_to_token,
                multiplicity,
            );
            return PreparedScorePlan {
                total,
                chunks: vec![chunk],
            };
        }
        // Chunk only denoiser evaluations: noise generation and FK resampling
        // remain global, preserving the particle population and RNG ordering.
        let mut chunks = Vec::new();
        for batch in 0..s_inputs.size()[0] {
            let conditioning = cond.select_batch(batch);
            let s_in_b = s_inputs.narrow(0, batch, 1);
            let s_tr_b = s_trunk.narrow(0, batch, 1);
            let tok_b = token_pad_mask.narrow(0, batch, 1);
            let atom_b = atom_pad_mask.narrow(0, batch, 1);
            let a2t_b = atom_to_token.narrow(0, batch, 1);
            let mut sample = 0;
            while sample < multiplicity {
                let count = cap.min(multiplicity - sample);
                let offset = batch * multiplicity + sample;
                chunks.push(self.score_model.prepare_chunk(
                    offset,
                    &s_in_b,
                    &s_tr_b,
                    &conditioning,
                    &tok_b,
                    &atom_b,
                    &a2t_b,
                    count,
                ));
                sample += count;
            }
        }
        PreparedScorePlan { total, chunks }
    }

    fn preconditioned_network_forward_prepared(
        &self,
        noised_atom_coords: &Tensor,
        sigma: &Tensor,
        plan: &PreparedScorePlan,
    ) -> Tensor {
        assert_eq!(
            noised_atom_coords.size()[0],
            plan.total,
            "sample batch/multiplicity mismatch"
        );
        if plan.chunks.len() == 1 {
            let chunk = &plan.chunks[0];
            #[cfg(test)]
            self.largest_denoiser_batch
                .fetch_max(chunk.count, std::sync::atomic::Ordering::Relaxed);
            let padded_sigma = sigma.unsqueeze(-1).unsqueeze(-1);
            let r_noisy = &self.c_in(&padded_sigma) * noised_atom_coords;
            let r_update = self
                .score_model
                .forward_prepared(&r_noisy, &self.c_noise(sigma), chunk);
            return &self.c_skip(&padded_sigma) * noised_atom_coords
                + &self.c_out(&padded_sigma) * r_update;
        }
        let mut outputs = Vec::with_capacity(plan.chunks.len());
        for chunk in &plan.chunks {
            #[cfg(test)]
            self.largest_denoiser_batch
                .fetch_max(chunk.count, std::sync::atomic::Ordering::Relaxed);
            let coords_c = noised_atom_coords.narrow(0, chunk.offset, chunk.count);
            let sigma_c = sigma.narrow(0, chunk.offset, chunk.count);
            let padded_sigma = sigma_c.unsqueeze(-1).unsqueeze(-1);
            let r_noisy = &self.c_in(&padded_sigma) * &coords_c;
            let r_update =
                self.score_model
                    .forward_prepared(&r_noisy, &self.c_noise(&sigma_c), chunk);
            outputs.push(
                &self.c_skip(&padded_sigma) * coords_c + &self.c_out(&padded_sigma) * r_update,
            );
        }
        Tensor::cat(&outputs, 0)
    }

    /// Preconditioned network forward: scale input → run score model → scale output.
    #[allow(clippy::too_many_arguments)]
    fn preconditioned_network_forward(
        &self,
        noised_atom_coords: &Tensor,
        sigma: &Tensor,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        multiplicity: i64,
        max_parallel_samples: Option<i64>,
    ) -> Tensor {
        let plan = self.prepare_score_plan(
            s_inputs,
            s_trunk,
            cond,
            token_pad_mask,
            atom_pad_mask,
            atom_to_token,
            multiplicity,
            max_parallel_samples,
        );
        self.preconditioned_network_forward_prepared(noised_atom_coords, sigma, &plan)
    }

    /// Karras et al. noise schedule: `sigma_i` from `sigma_max` to `sigma_min`.
    fn sample_schedule(&self, num_steps: i64, device: Device) -> Tensor {
        let inv_rho = 1.0 / self.rho;
        let steps = Tensor::arange(num_steps, (Kind::Float, device));
        let sigmas = (self.sigma_max.powf(inv_rho)
            + &steps / ((num_steps - 1) as f64)
                * (self.sigma_min.powf(inv_rho) - self.sigma_max.powf(inv_rho)))
        .pow_tensor_scalar(self.rho);
        let sigmas = sigmas * self.sigma_data;
        Tensor::cat(&[sigmas, Tensor::zeros(&[1], (Kind::Float, device))], 0)
    }

    /// Copy the float32 device schedule to host once so the denoising loop performs
    /// zero per-step GPU-to-CPU scalar synchronizations while preserving exact f32 values.
    fn sample_schedule_host(&self, num_steps: i64, device: Device) -> Vec<f64> {
        let sigmas = self
            .sample_schedule(num_steps, device)
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous();
        let len = sigmas.numel();
        let mut buf = vec![0.0_f32; len];
        sigmas
            .f_copy_data(&mut buf, len)
            .expect("copy sigma schedule to host");
        buf.into_iter().map(f64::from).collect()
    }

    /// Run the full reverse-diffusion sampling loop (no steering / potentials).
    ///
    /// Returns denoised atom coordinates `[multiplicity, M, 3]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &self,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        num_sampling_steps: Option<i64>,
        multiplicity: i64,
    ) -> DiffusionSampleOutput {
        self.sample_inner(
            s_inputs,
            s_trunk,
            cond,
            token_pad_mask,
            atom_pad_mask,
            atom_to_token,
            num_sampling_steps,
            multiplicity,
            None,
            None,
            None,
        )
    }

    /// Same as [`Self::sample`] with Boltz-style steering / inference potentials.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_steering(
        &self,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        num_sampling_steps: Option<i64>,
        multiplicity: i64,
        steering: &SteeringParams,
        potential_feats: Option<&PotentialBatchFeats<'_>>,
        max_parallel_samples: Option<i64>,
    ) -> DiffusionSampleOutput {
        self.sample_inner(
            s_inputs,
            s_trunk,
            cond,
            token_pad_mask,
            atom_pad_mask,
            atom_to_token,
            num_sampling_steps,
            multiplicity,
            Some(steering),
            potential_feats,
            max_parallel_samples,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_inner(
        &self,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        num_sampling_steps: Option<i64>,
        multiplicity: i64,
        steering: Option<&SteeringParams>,
        potential_feats: Option<&PotentialBatchFeats<'_>>,
        max_parallel_samples: Option<i64>,
    ) -> DiffusionSampleOutput {
        match steering {
            None => self.sample_fast(
                s_inputs,
                s_trunk,
                cond,
                token_pad_mask,
                atom_pad_mask,
                atom_to_token,
                num_sampling_steps,
                multiplicity,
                max_parallel_samples,
            ),
            Some(s) if !s.uses_extended_sampler() => self.sample_fast(
                s_inputs,
                s_trunk,
                cond,
                token_pad_mask,
                atom_pad_mask,
                atom_to_token,
                num_sampling_steps,
                multiplicity,
                max_parallel_samples,
            ),
            Some(s) => self.sample_extended(
                s_inputs,
                s_trunk,
                cond,
                token_pad_mask,
                atom_pad_mask,
                atom_to_token,
                num_sampling_steps,
                multiplicity,
                s,
                potential_feats,
                max_parallel_samples,
                |shape, device| Tensor::randn(shape, (Kind::Float, device)),
                compute_random_augmentation,
            ),
        }
    }

    /// Fast path (no random augmentation, FK, or potentials).
    #[allow(clippy::too_many_arguments)]
    fn sample_fast(
        &self,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        num_sampling_steps: Option<i64>,
        multiplicity: i64,
        max_parallel_samples: Option<i64>,
    ) -> DiffusionSampleOutput {
        let device = s_trunk.device();
        let num_steps = num_sampling_steps.unwrap_or(self.num_sampling_steps);

        let atom_mask = atom_pad_mask.repeat_interleave_self_int(multiplicity, Some(0), None);
        let shape = [atom_mask.size()[0], atom_mask.size()[1], 3];

        let sigmas = self.sample_schedule_host(num_steps, device);
        let plan = tch::no_grad(|| {
            self.prepare_score_plan(
                s_inputs,
                s_trunk,
                cond,
                token_pad_mask,
                atom_pad_mask,
                atom_to_token,
                multiplicity,
                max_parallel_samples,
            )
        });

        let init_sigma = sigmas
            .first()
            .copied()
            .unwrap_or(self.sigma_max * self.sigma_data);
        let mut atom_coords = Tensor::randn(&shape, (Kind::Float, device)) * init_sigma;
        for step_idx in 0..(num_steps as usize) {
            let sigma_tm = sigmas[step_idx];
            let sigma_t = sigmas[step_idx + 1];
            let gamma = self.sampling_gamma(sigma_t);

            // Center coordinates
            atom_coords = &atom_coords - atom_coords.mean_dim(&[-2i64][..], true, Kind::Float);

            let t_hat = sigma_tm * (1.0 + gamma);
            let noise_var =
                self.noise_scale * self.noise_scale * (t_hat * t_hat - sigma_tm * sigma_tm);
            let eps = Tensor::randn(&shape, (Kind::Float, device)) * noise_var.sqrt();
            let atom_coords_noisy = &atom_coords + &eps;

            let t_hat_tensor =
                Tensor::full(&[atom_coords_noisy.size()[0]], t_hat, (Kind::Float, device));

            let _no_grad = tch::no_grad_guard();
            let denoised = self.preconditioned_network_forward_prepared(
                &atom_coords_noisy,
                &t_hat_tensor,
                &plan,
            );
            atom_coords = self.advance_coords(&atom_coords_noisy, &denoised, t_hat, sigma_t);
        }

        DiffusionSampleOutput {
            sample_atom_coords: atom_coords,
        }
    }

    /// Boltz `diffusionv2.py` sampling with random augmentation, optional potentials guidance, and
    /// weighted rigid alignment. When `fk_steering` is set, particles are resampled from softmax
    /// weights of potential energy + guidance likelihood (Python FK filter).
    #[allow(clippy::too_many_arguments)]
    fn sample_extended(
        &self,
        s_inputs: &Tensor,
        s_trunk: &Tensor,
        cond: &DiffusionConditioningOutput,
        token_pad_mask: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        num_sampling_steps: Option<i64>,
        multiplicity: i64,
        steering: &SteeringParams,
        potential_feats: Option<&PotentialBatchFeats<'_>>,
        max_parallel_samples: Option<i64>,
        mut normal_draw: impl FnMut(&[i64], Device) -> Tensor,
        mut rigid_draw: impl FnMut(i64, Device, Kind) -> (Tensor, Tensor),
    ) -> DiffusionSampleOutput {
        let device = s_trunk.device();
        let num_steps = num_sampling_steps.unwrap_or(self.num_sampling_steps);
        let default_potential_feats = PotentialBatchFeats::default();
        let feats = potential_feats.unwrap_or(&default_potential_feats);

        let mut mult_eff = multiplicity;
        if steering.fk_steering {
            mult_eff *= steering.num_particles;
        }

        let potentials = get_potentials_boltz2(steering);
        // The CLI enables contact guidance even without restraints. Keep augmentation
        // and alignment in this sampler, but skip gradient steps that can only add zero.
        let run_guidance = steering.physical_guidance_update
            || (steering.contact_guidance_update
                && (steering.fk_steering || feats.has_contact_or_template_restraints()));

        let mut atom_mask = atom_pad_mask.repeat_interleave_self_int(mult_eff, Some(0), None);
        let shape = [atom_mask.size()[0], atom_mask.size()[1], 3i64];

        let sigmas = self.sample_schedule_host(num_steps, device);
        let plan = tch::no_grad(|| {
            self.prepare_score_plan(
                s_inputs,
                s_trunk,
                cond,
                token_pad_mask,
                atom_pad_mask,
                atom_to_token,
                mult_eff,
                max_parallel_samples,
            )
        });

        let init_sigma = sigmas
            .first()
            .copied()
            .unwrap_or(self.sigma_max * self.sigma_data);
        let mut atom_coords = normal_draw(&shape, device) * init_sigma;
        let mut atom_coords_denoised: Option<Tensor> = None;
        let mut scaled_guidance_update: Option<Tensor> = None;
        let mut energy_traj: Option<Tensor> = None;
        let mut resample_weights: Option<Tensor> = None;
        if steering.fk_steering {
            energy_traj = Some(Tensor::zeros(&[shape[0], 0], (Kind::Float, device)));
            resample_weights = Some(
                Tensor::ones(&[shape[0]], (Kind::Float, device))
                    .reshape(&[-1, steering.num_particles]),
            );
        }

        if run_guidance {
            scaled_guidance_update = Some(Tensor::zeros(
                &[atom_coords.size()[0], atom_coords.size()[1], 3],
                (Kind::Float, device),
            ));
        }

        for step_idx in 0..(num_steps as usize) {
            let sigma_tm = sigmas[step_idx];
            let sigma_t = sigmas[step_idx + 1];
            let gamma = self.sampling_gamma(sigma_t);

            let (random_r, random_tr) = rigid_draw(mult_eff, device, Kind::Float);
            let mut ac = atom_coords.shallow_clone();
            let ac_mean = ac.mean_dim(&[-2i64][..], true, Kind::Float);
            ac = ac - ac_mean;
            ac = Tensor::einsum("bmd,bds->bms", &[&ac, &random_r], None::<Vec<i64>>)
                .to_kind(Kind::Float)
                + &random_tr;

            if let Some(ref ad) = atom_coords_denoised {
                let ad_mean = ad.mean_dim(&[-2i64][..], true, Kind::Float);
                let mut adn = ad.shallow_clone() - ad_mean;
                adn = Tensor::einsum("bmd,bds->bms", &[&adn, &random_r], None::<Vec<i64>>)
                    .to_kind(Kind::Float)
                    + &random_tr;
                atom_coords_denoised = Some(adn);
            }

            if let Some(ref mut sgu) = scaled_guidance_update {
                *sgu = Tensor::einsum("bmd,bds->bms", &[&*sgu, &random_r], None::<Vec<i64>>)
                    .to_kind(Kind::Float);
            }

            atom_coords = ac;

            let t_hat = sigma_tm * (1.0 + gamma);
            let steering_t = 1.0 - (step_idx as f64 / num_steps as f64);
            let noise_var =
                self.noise_scale * self.noise_scale * (t_hat * t_hat - sigma_tm * sigma_tm);
            let step_shape = [atom_coords.size()[0], atom_coords.size()[1], 3i64];
            let eps = normal_draw(&step_shape, device) * noise_var.sqrt();
            let mut atom_coords_noisy = &atom_coords + &eps;

            let t_hat_tensor =
                Tensor::full(&[atom_coords_noisy.size()[0]], t_hat, (Kind::Float, device));

            let _no_grad = tch::no_grad_guard();
            let mut acd = self.preconditioned_network_forward_prepared(
                &atom_coords_noisy,
                &t_hat_tensor,
                &plan,
            );

            let fk_resample_now = steering.fk_steering
                && ((step_idx as i64 % steering.fk_resampling_interval == 0 && noise_var > 0.0)
                    || step_idx + 1 == num_steps as usize);

            if fk_resample_now {
                let mut energy = Tensor::zeros(&[acd.size()[0]], (Kind::Float, device));
                for p in &potentials {
                    let rw = p.resampling_weight(steering_t);
                    if rw > 0.0 {
                        energy = energy + rw * p.compute_energy(&acd, feats, steering_t);
                    }
                }
                if let Some(ref mut traj) = energy_traj {
                    let next = Tensor::cat(&[&*traj, &energy.unsqueeze(1)], 1);
                    *traj = next;
                    let log_g = if traj.size()[1] <= 1 {
                        energy.shallow_clone() * -1.0
                    } else {
                        traj.select(1, traj.size()[1] - 2) - traj.select(1, traj.size()[1] - 1)
                    };
                    let ll_difference = if (steering.physical_guidance_update
                        || steering.contact_guidance_update)
                        && noise_var > 0.0
                    {
                        if let Some(ref sgu) = scaled_guidance_update {
                            let guided = &eps + sgu;
                            (eps.pow_tensor_scalar(2.0) - guided.pow_tensor_scalar(2.0))
                                .sum_dim_intlist(&[-1i64, -2i64][..], false, Kind::Float)
                                / (2.0 * noise_var)
                        } else {
                            Tensor::zeros_like(&energy)
                        }
                    } else {
                        Tensor::zeros_like(&energy)
                    };
                    let logits = (ll_difference + steering.fk_lambda * log_g)
                        .reshape(&[-1, steering.num_particles]);
                    resample_weights = Some(logits.softmax(-1, Kind::Float));
                }
            }

            if run_guidance {
                if step_idx + 1 < num_steps as usize {
                    let mut guidance_update = Tensor::zeros_like(&acd);
                    for gd in 0..steering.num_gd_steps {
                        let mut energy_gradient = Tensor::zeros_like(&acd);
                        for p in &potentials {
                            let gw = p.guidance_weight(steering_t);
                            let gi = p.guidance_interval();
                            if gw > 0.0 && gd % gi == 0 {
                                let pos = acd.shallow_clone() + guidance_update.shallow_clone();
                                energy_gradient = energy_gradient
                                    + gw * p.compute_gradient(&pos, feats, steering_t);
                            }
                        }
                        guidance_update = guidance_update - energy_gradient;
                    }
                    if let Some(ref mut sgu) = scaled_guidance_update {
                        *sgu = guidance_update.shallow_clone()
                            * -1.0
                            * self.step_scale
                            * (sigma_t - t_hat)
                            / t_hat;
                    }
                    acd = acd + guidance_update;
                }
            }

            atom_coords_denoised = Some(acd);

            if fk_resample_now {
                if let Some(ref weights) = resample_weights {
                    let n_draw = if step_idx + 1 < num_steps as usize {
                        weights.size()[1]
                    } else {
                        1
                    };
                    let idx = fk_resample_indices(weights, n_draw, device);
                    atom_coords = atom_coords.index_select(0, &idx);
                    atom_coords_noisy = atom_coords_noisy.index_select(0, &idx);
                    atom_mask = atom_mask.index_select(0, &idx);
                    if let Some(ref ad) = atom_coords_denoised {
                        atom_coords_denoised = Some(ad.index_select(0, &idx));
                    }
                    if let Some(ref mut traj) = energy_traj {
                        *traj = traj.index_select(0, &idx);
                    }
                    if let Some(ref sgu) = scaled_guidance_update {
                        scaled_guidance_update = Some(sgu.index_select(0, &idx));
                    }
                }
            }

            let mut coords_noisy = atom_coords_noisy.shallow_clone();
            if self.alignment_reverse_diff {
                coords_noisy = weighted_rigid_align(
                    &coords_noisy,
                    atom_coords_denoised.as_ref().unwrap(),
                    &atom_mask.to_kind(Kind::Float),
                    &atom_mask.to_kind(Kind::Bool),
                );
            }

            let acd = atom_coords_denoised.as_ref().unwrap();
            atom_coords = self.advance_coords(&coords_noisy, acd, t_hat, sigma_t);
        }

        DiffusionSampleOutput {
            sample_atom_coords: atom_coords,
        }
    }
}

/// Python FK: `multinomial(weights, K) + P * arange(B).unsqueeze(-1)`, then flatten.
fn fk_resample_indices(resample_weights: &Tensor, num_draw: i64, device: Device) -> Tensor {
    let b = resample_weights.size()[0];
    let p = resample_weights.size()[1];
    let clean = resample_weights.nan_to_num(0.0, 0.0, 0.0).clamp_min(0.0);
    let row_sum = clean.sum_dim_intlist(&[-1i64][..], true, Kind::Float);
    let uniform = Tensor::full([b, p], 1.0 / (p.max(1) as f64), (Kind::Float, device));
    let safe_weights = clean.where_self(&row_sum.gt(0.0), &uniform);
    let drawn = safe_weights.multinomial(num_draw, true);
    let offset = Tensor::arange(b, (Kind::Int64, device)).unsqueeze(-1) * p;
    (drawn.to_kind(Kind::Int64) + offset).flatten(0, -1)
}

#[cfg(test)]
mod tests {
    use super::*;
    mod test_device {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    #[test]
    fn denoiser_matches_fixed_noise_python_reference() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/diffusion_golden/diffusion_step_golden.safetensors");
        let device = test_device::golden_device();
        let mut vs = tch::nn::VarStore::new(device);
        let model = AtomDiffusion::new(
            vs.root(),
            16,
            16,
            4,
            8,
            8,
            1,
            2,
            1,
            2,
            1,
            2,
            1,
            AtomDiffusionConfig::default(),
            device,
        );
        vs.load(&path).unwrap();
        let tensors: std::collections::HashMap<_, _> = Tensor::read_safetensors(path)
            .unwrap()
            .into_iter()
            .map(|(key, value)| (key, value.to_device(device)))
            .collect();
        let get = |name: &str| &tensors[&format!("golden.{name}")];
        let conditioning = DiffusionConditioningOutput {
            q: get("q").shallow_clone(),
            c: get("c").shallow_clone(),
            p: Tensor::new(),
            indexing_matrix: get("indexing_matrix").shallow_clone(),
            atom_enc_bias: get("atom_enc_bias").shallow_clone(),
            atom_dec_bias: get("atom_dec_bias").shallow_clone(),
            token_trans_bias: get("token_trans_bias").shallow_clone(),
        };
        let expected = get("denoised");
        assert!(!expected.allclose(
            &(get("coords") * model.c_skip(get("sigma"))),
            1e-4,
            1e-5,
            false
        ));
        let actual = model.preconditioned_network_forward(
            get("coords"),
            get("sigma"),
            get("inputs"),
            get("trunk"),
            &conditioning,
            get("token_pad_mask"),
            get("atom_pad_mask"),
            get("atom_to_token"),
            1,
            None,
        );
        assert!(vs.variables().values().all(|p| p.device() == device));
        assert_eq!(get("coords").device(), device);
        assert_eq!(actual.device(), device);
        assert!(
            actual.allclose(expected, 1e-4, 1e-5, false),
            "denoiser max error {}",
            (&actual - expected).abs().max().double_value(&[])
        );
        let next = model.advance_coords(
            get("coords"),
            &actual,
            get("sigma").double_value(&[0]),
            get("next_sigma").double_value(&[]),
        );
        assert!(next.allclose(get("next_coords"), 1e-4, 1e-5, false));
    }

    #[test]
    fn bounded_denoiser_matches_full_for_multiple_inputs() {
        tch::no_grad(|| {
            let device = test_device::golden_device();
            let vs = tch::nn::VarStore::new(device);
            let ad = AtomDiffusion::new(
                vs.root(),
                16,
                16,
                4,
                8,
                8,
                1,
                2,
                1,
                2,
                1,
                2,
                1,
                AtomDiffusionConfig::default(),
                device,
            );
            // Exercise nonzero learned updates, not just zero-initialized output heads.
            for (_, mut weight) in vs.variables() {
                weight.copy_(&(Tensor::randn_like(&weight) * 0.1));
            }
            let random = |shape: &[i64]| Tensor::randn(shape, (Kind::Float, device));
            let cond = DiffusionConditioningOutput {
                q: random(&[2, 8, 16]),
                c: random(&[2, 8, 16]),
                p: random(&[2, 2, 4, 8, 4]),
                indexing_matrix: super::super::atom_window_keys::get_indexing_matrix(
                    2, 4, 8, device,
                ),
                atom_enc_bias: random(&[2, 2, 4, 8, 2]),
                atom_dec_bias: random(&[2, 2, 4, 8, 2]),
                token_trans_bias: random(&[2, 3, 3, 2]),
            };
            let input = random(&[2, 3, 16]);
            let trunk = random(&[2, 3, 16]);
            let xyz = random(&[10, 8, 3]);
            let sigma = Tensor::full(&[10], 2.5, (Kind::Float, device));
            let token_mask = Tensor::ones(&[2, 3], (Kind::Float, device));
            let atom_mask = Tensor::ones(&[2, 8], (Kind::Float, device));
            let atom_token = Tensor::zeros(&[2, 8], (Kind::Int64, device))
                .one_hot(3)
                .to_kind(Kind::Float);
            let expected = ad.preconditioned_network_forward(
                &xyz,
                &sigma,
                &input,
                &trunk,
                &cond,
                &token_mask,
                &atom_mask,
                &atom_token,
                5,
                None,
            );
            let skip_only = ad.c_skip(&sigma.unsqueeze(-1).unsqueeze(-1)) * &xyz;
            assert!((&expected - skip_only).abs().max().double_value(&[]) > 1e-4);
            for cap in [1, 2, 3, 7] {
                let actual = ad.preconditioned_network_forward(
                    &xyz,
                    &sigma,
                    &input,
                    &trunk,
                    &cond,
                    &token_mask,
                    &atom_mask,
                    &atom_token,
                    5,
                    Some(cap),
                );
                assert!(
                    actual.allclose(&expected, 1e-4, 1e-5, false),
                    "cap={cap}, max error={}",
                    (&actual - &expected).abs().max().double_value(&[])
                );
            }
        });
    }
    use tch::nn::VarStore;

    #[test]
    fn sample_schedule_shape() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;
        let vs = VarStore::new(device);
        let cfg = AtomDiffusionConfig::default();
        let ad = AtomDiffusion::new(
            vs.root().sub("structure_module"),
            32,
            16,
            4,
            8,
            64,
            1,
            2,
            1,
            2,
            1,
            2,
            2,
            cfg,
            device,
        );
        let sigmas = ad.sample_schedule(5, device);
        assert_eq!(sigmas.size(), vec![6]); // num_steps + 1
        let first = f64::try_from(sigmas.select(0, 0)).unwrap();
        let last = f64::try_from(sigmas.select(0, 5)).unwrap();
        assert!(first > 0.0, "first sigma should be positive");
        assert!((last).abs() < 1e-10, "last sigma should be ~0");
    }

    #[test]
    fn fk_resample_indices_last_step_keeps_one_particle_per_sample() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;
        // Two samples × three particles; last-step draw is 1 index per sample.
        let w = Tensor::from_slice(&[0.1f32, 0.8, 0.1, 0.5, 0.3, 0.2])
            .view([2, 3])
            .to_device(device);
        let idx = fk_resample_indices(&w, 1, device);
        assert_eq!(idx.size(), vec![2]);
        let v0 = idx.int64_value(&[0]);
        let v1 = idx.int64_value(&[1]);
        assert!((0..3).contains(&v0), "sample 0 index in 0..3, got {v0}");
        assert!((3..6).contains(&v1), "sample 1 index in 3..6, got {v1}");
    }

    #[test]
    fn prepared_score_chunk_matches_uncached_forward_and_schedule_host() {
        tch::no_grad(|| {
            let device = Device::Cpu;
            let vs = VarStore::new(device);
            let ad = AtomDiffusion::new(
                vs.root(),
                16,
                16,
                4,
                8,
                8,
                1,
                2,
                1,
                2,
                1,
                2,
                1,
                AtomDiffusionConfig::default(),
                device,
            );
            for (_, mut w) in vs.variables() {
                w.copy_(&(Tensor::randn_like(&w) * 0.1));
            }
            let sig_tensor = ad.sample_schedule(12, device);
            let sig_host = ad.sample_schedule_host(12, device);
            assert_eq!(sig_host.len(), 13);
            for (idx, &val) in sig_host.iter().enumerate() {
                assert_eq!(
                    val,
                    f64::try_from(sig_tensor.select(0, idx as i64)).unwrap()
                );
            }

            let random = |shape: &[i64]| Tensor::randn(shape, (Kind::Float, device));
            let cond = DiffusionConditioningOutput {
                q: random(&[1, 8, 16]),
                c: random(&[1, 8, 16]),
                p: random(&[1, 2, 4, 8, 4]),
                indexing_matrix: super::super::atom_window_keys::get_indexing_matrix(
                    2, 4, 8, device,
                ),
                atom_enc_bias: random(&[1, 2, 4, 8, 2]),
                atom_dec_bias: random(&[1, 2, 4, 8, 2]),
                token_trans_bias: random(&[1, 3, 3, 2]),
            };
            let s_inputs = random(&[1, 3, 16]);
            let s_trunk = random(&[1, 3, 16]);
            let token_mask = Tensor::ones(&[1, 3], (Kind::Float, device));
            let atom_mask = Tensor::ones(&[1, 8], (Kind::Float, device));
            let a2t = Tensor::from_slice(&[0_i64, 0, 0, 1, 1, 2, 2, 2])
                .to_device(device)
                .view([1, 8])
                .one_hot(3)
                .to_kind(Kind::Float);
            for mult in [1_i64, 3] {
                let r_noisy = random(&[mult, 8, 3]);
                let times = random(&[mult]);
                let uncached = ad.score_model.forward(
                    &s_inputs,
                    &s_trunk,
                    &r_noisy,
                    &times,
                    &cond,
                    &token_mask,
                    &atom_mask,
                    &a2t,
                    mult,
                );
                let chunk = ad.score_model.prepare_chunk(
                    0,
                    &s_inputs,
                    &s_trunk,
                    &cond,
                    &token_mask,
                    &atom_mask,
                    &a2t,
                    mult,
                );
                let cached = ad.score_model.forward_prepared(&r_noisy, &times, &chunk);
                assert!(
                    cached.allclose(&uncached, 1e-5, 1e-6, false),
                    "mult={mult}, max diff={}",
                    (&cached - &uncached).abs().max().double_value(&[])
                );
            }
        });
    }

    /// Released-checkpoint replay needs the prepared path to match the uncached path bit for bit.
    /// Uneven atom counts per token make `bmm` on CUDA sensitive to the operand's memory layout.
    #[test]
    fn prepared_score_chunk_is_bit_identical_with_uneven_atoms_per_token() {
        tch::no_grad(|| {
            let device = test_device::golden_device();
            let (w, h) = (32_i64, 128_i64);
            let (n_tok, n_atoms) = (16_i64, 4 * w);
            let vs = tch::nn::VarStore::new(device);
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
            let random = |shape: &[i64]| Tensor::randn(shape, (Kind::Float, device));
            let cond = DiffusionConditioningOutput {
                q: random(&[1, n_atoms, 16]),
                c: random(&[1, n_atoms, 16]),
                p: random(&[1, 4, w, h, 8]),
                indexing_matrix: super::super::atom_window_keys::get_indexing_matrix(
                    4, w, h, device,
                ),
                atom_enc_bias: random(&[1, 4, w, h, 8]),
                atom_dec_bias: random(&[1, 4, w, h, 8]),
                token_trans_bias: random(&[1, n_tok, n_tok, 8]),
            };
            let s_inputs = random(&[1, n_tok, 32]);
            let s_trunk = random(&[1, n_tok, 32]);
            let token_mask = Tensor::ones([1, n_tok], (Kind::Float, device));
            let atom_mask = Tensor::ones([1, n_atoms], (Kind::Float, device));
            let token_of_atom: Vec<i64> = (0..n_tok)
                .flat_map(|token| vec![token; if token % 2 == 0 { 5 } else { 11 }])
                .collect();
            assert_eq!(token_of_atom.len() as i64, n_atoms);
            let a2t = Tensor::from_slice(&token_of_atom)
                .to_device(device)
                .view([1, n_atoms])
                .one_hot(n_tok)
                .to_kind(Kind::Float);
            let r_noisy = random(&[1, n_atoms, 3]);
            let times = random(&[1]);

            let uncached = dm.forward(
                &s_inputs,
                &s_trunk,
                &r_noisy,
                &times,
                &cond,
                &token_mask,
                &atom_mask,
                &a2t,
                1,
            );
            let chunk = dm.prepare_chunk(
                0,
                &s_inputs,
                &s_trunk,
                &cond,
                &token_mask,
                &atom_mask,
                &a2t,
                1,
            );
            let cached = dm.forward_prepared(&r_noisy, &times, &chunk);
            let max_diff = (&cached - &uncached).abs().max().double_value(&[]);
            assert_eq!(
                max_diff, 0.0,
                "prepared and uncached denoiser differ on {device:?}"
            );
        });
    }
}

#[cfg(test)]
#[path = "diffusion_replay.rs"]
mod release_replay;
