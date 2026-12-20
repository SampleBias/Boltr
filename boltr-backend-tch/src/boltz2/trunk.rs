//! Trunk slice for Boltz2: init + recycling + `PairformerModule`.
//!
//! **Python alignment:** `s_init`, `z_init_*`, norms, recycling, and `pairformer_module` live on the
//! **Boltz2 model root** in `boltz2.py` (not inside a `TrunkV2` class). This struct groups that
//! subgraph for Rust ergonomics; [`VarStore`](tch::nn::VarStore) names match Lightning `state_dict`
//! when using the same root (see `pairformer_module.layers.0.…`).
//!
//! Reference: `boltz-reference/src/boltz/model/models/boltz2.py` (trunk loop) and
//! `modules/trunkv2.py` (embedder/MSA/template building blocks).

use crate::tch_compat::layer_norm_1d;
use tch::nn::{linear, LinearConfig, Module, VarStore};
use tch::{Device, Tensor};

use crate::layers::PairformerModule;

use super::msa_module::{MsaFeatures, MsaModule};
use super::template_module::{TemplateFeatures, TemplateV2Module};

/// TrunkV2 - Main trunk that owns PairformerModule
///
/// The trunk processes sequence (s) and pairwise (z) representations through:
/// - Initialization from input embeddings
/// - Recycling projections
/// - PairformerModule (owned internally)
///
/// Key design: Exposes `forward_pairformer(s, z, ...)` → (s, z) so other components
/// can connect (MSA, templates, embeddings) without rewriting structure.
pub struct TrunkV2 {
    token_s: i64,
    token_z: i64,
    training: bool,
    use_fast_kernels: bool,

    // Initialization layers (for first iteration)
    s_init: tch::nn::Linear,
    z_init_1: tch::nn::Linear,
    z_init_2: tch::nn::Linear,

    // Normalization layers
    s_norm: tch::nn::LayerNorm,
    z_norm: tch::nn::LayerNorm,

    // Recycling projections
    s_recycle: tch::nn::Linear,
    z_recycle: tch::nn::Linear,

    // Owned PairformerModule
    pairformer: PairformerModule,

    /// Pre-pairformer MSA path (`msa_module` in Lightning).
    msa: MsaModule,
    /// Template bias on `z`. `None` when `use_templates=false` (no template weights created).
    template: Option<TemplateV2Module>,

    device: Device,
}

impl TrunkV2 {
    /// Create a new TrunkV2 that owns a PairformerModule
    ///
    /// # Arguments
    ///
    /// * `vs` - Variable store for parameter storage
    /// * `token_s` - Sequence embedding dimension (default 384)
    /// * `token_z` - Pairwise embedding dimension (default 128)
    /// * `num_blocks` - Number of pairformer blocks (default 4)
    /// * `template_args` - `Some((template_dim, template_blocks))` to enable templates
    /// * `device` - Computation device
    pub fn new(
        vs: &VarStore,
        token_s: Option<i64>,
        token_z: Option<i64>,
        num_blocks: Option<i64>,
        template_args: Option<(i64, i64)>,
        device: Device,
    ) -> Self {
        let token_s = token_s.unwrap_or(384);
        let token_z = token_z.unwrap_or(128);
        let mut settings = crate::architecture::NativeArchitecture::default();
        settings.pairformer.num_blocks = num_blocks.unwrap_or(4);
        settings.template = template_args.map(|(template_dim, template_blocks)| {
            crate::architecture::TemplateSettings {
                template_dim,
                template_blocks,
                ..Default::default()
            }
        });
        Self::with_architecture(vs, token_s, token_z, &settings, device)
    }

    pub fn with_architecture(
        vs: &VarStore,
        token_s: i64,
        token_z: i64,
        settings: &crate::architecture::NativeArchitecture,
        device: Device,
    ) -> Self {
        let root = vs.root();

        // Initialization layers (for first iteration)
        let s_init = linear(
            root.sub("s_init"),
            token_s,
            token_s,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let z_init_1 = linear(
            root.sub("z_init_1"),
            token_s,
            token_z,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let z_init_2 = linear(
            root.sub("z_init_2"),
            token_s,
            token_z,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        // Normalization layers
        let s_norm = layer_norm_1d(root.sub("s_norm"), token_s);
        let z_norm = layer_norm_1d(root.sub("z_norm"), token_z);

        // Recycling projections (with gating initialization)
        let mut s_recycle = linear(
            root.sub("s_recycle"),
            token_s,
            token_s,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let mut z_recycle = linear(
            root.sub("z_recycle"),
            token_z,
            token_z,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        // Initialize recycling weights for gating (zeros)
        tch::no_grad(|| {
            let _ = s_recycle.ws.zero_();
            let _ = z_recycle.ws.zero_();
        });

        // Owned PairformerModule — keys align with Lightning `pairformer_module.*`
        let pairformer = PairformerModule::new(
            root.sub("pairformer_module"),
            token_s,
            token_z,
            settings.pairformer.num_blocks,
            Some(settings.pairformer.num_heads),
            Some(settings.pairformer.dropout),
            Some(settings.pairformer.pairwise_head_width),
            Some(settings.pairformer.pairwise_num_heads),
            Some(settings.pairformer.post_layer_norm),
            Some(settings.pairformer.activation_checkpointing),
            Some(true), // v2 (use Boltz2 variant)
            device,
        );

        let msa = MsaModule::new(
            root.sub("msa_module"),
            token_s,
            token_z,
            Some(settings.msa.msa_s),
            Some(settings.msa.msa_blocks),
            Some(settings.msa.msa_dropout),
            Some(settings.msa.z_dropout),
            Some(settings.msa.use_paired_feature),
            Some(settings.msa.pairwise_head_width),
            Some(settings.msa.pairwise_num_heads),
            device,
        );

        let template = settings.template.as_ref().map(|t| {
            TemplateV2Module::new(
                root.sub("template_module"),
                token_z,
                t.template_dim,
                t.template_blocks,
                Some(t.dropout),
                Some(t.pairwise_head_width),
                Some(t.pairwise_num_heads),
                Some(t.post_layer_norm),
                Some(t.activation_checkpointing),
                Some(t.min_dist),
                Some(t.max_dist),
                Some(t.num_bins),
                device,
            )
        });

        Self {
            token_s,
            token_z,
            training: false,
            use_fast_kernels: false,
            s_init,
            z_init_1,
            z_init_2,
            s_norm,
            z_norm,
            s_recycle,
            z_recycle,
            pairformer,
            msa,
            template,
            device,
        }
    }

    /// Initialize s and z from input embeddings
    ///
    /// This is typically called once at the start to create initial s, z from
    /// input embeddings (from InputEmbedder).
    ///
    /// # Arguments
    ///
    /// * `s_inputs` - Input sequence embeddings [B, N, token_s]
    ///
    /// # Returns
    ///
    /// Tuple of (s_init, z_init) where:
    /// - s_init: [B, N, token_s]
    /// - z_init: [B, N, N, token_z]
    pub fn initialize(&self, s_inputs: &Tensor) -> (Tensor, Tensor) {
        // Initialize sequence embeddings
        let s_init = self.s_init.forward(s_inputs);

        // Initialize pairwise embeddings from sequence
        let z_init_1 = self.z_init_1.forward(s_inputs).unsqueeze(2); // [B, N, 1, token_z]
        let z_init_2 = self.z_init_2.forward(s_inputs).unsqueeze(1); // [B, 1, N, token_z]
        let z_init = z_init_1 + z_init_2; // [B, N, N, token_z]

        (s_init, z_init)
    }

    /// Apply recycling to s and z
    ///
    /// # Arguments
    ///
    /// * `s_init` - Initial sequence embeddings [B, N, token_s]
    /// * `z_init` - Initial pairwise embeddings [B, N, N, token_z]
    /// * `s_prev` - Previous sequence embeddings [B, N, token_s]
    /// * `z_prev` - Previous pairwise embeddings [B, N, N, token_z]
    ///
    /// # Returns
    ///
    /// Tuple of (s_recycled, z_recycled)
    pub fn apply_recycling(
        &self,
        s_init: &Tensor,
        z_init: &Tensor,
        s_prev: &Tensor,
        z_prev: &Tensor,
    ) -> (Tensor, Tensor) {
        let s_recycled = s_init + self.s_recycle.forward(&self.s_norm.forward(s_prev));
        let z_recycled = z_init + self.z_recycle.forward(&self.z_norm.forward(z_prev));

        (s_recycled, z_recycled)
    }

    /// Set training mode (affects dropout in pairformer and MSA module)
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
        self.pairformer.set_training(training);
    }

    /// Enable or disable fused SDPA and batched-GEMM triangle fast paths across the trunk.
    pub fn set_use_fast_kernels(&mut self, enabled: bool) {
        self.use_fast_kernels = enabled;
        self.pairformer.set_use_sdpa(enabled);
    }

    #[must_use]
    pub fn use_fast_kernels(&self) -> bool {
        self.use_fast_kernels
    }

    /// Forward through pairformer stack (owned component)
    ///
    /// This is the **core method** that other components use to process (s, z).
    /// MSA and templates can add to z before/after calling this.
    ///
    /// # Arguments
    ///
    /// * `s` - Sequence embeddings [B, N, token_s]
    /// * `z` - Pairwise embeddings [B, N, N, token_z]
    /// * `mask` - Sequence mask [B, N, N]
    /// * `pair_mask` - Pairwise mask [B, N, N]
    ///
    /// # Returns
    ///
    /// Tuple of (s_out, z_out) where:
    /// - s_out: [B, N, token_s]
    /// - z_out: [B, N, N, token_z]
    pub fn forward_pairformer(
        &self,
        s: &Tensor,
        z: &Tensor,
        mask: &Tensor,
        pair_mask: &Tensor,
    ) -> (Tensor, Tensor) {
        self.pairformer
            .forward(s, z, mask, pair_mask, self.use_fast_kernels)
    }

    /// Full forward pass through trunk with recycling
    ///
    /// This handles initialization and recycling loop, calling forward_pairformer
    /// internally. Other components can call forward_pairformer directly.
    ///
    /// # Arguments
    ///
    /// * `s_inputs` - Input sequence embeddings [B, N, token_s]
    /// * `recycling_steps` - Number of recycling iterations (default 0)
    ///
    /// # Returns
    ///
    /// Tuple of (final_s, final_z)
    pub fn forward(
        &self,
        s_inputs: &Tensor,
        token_pad_mask: &Tensor,
        recycling_steps: Option<i64>,
        msa_feats: Option<&MsaFeatures<'_>>,
        template_feats: Option<&TemplateFeatures<'_>>,
    ) -> anyhow::Result<(Tensor, Tensor)> {
        let (s_init, z_init) = self.initialize(s_inputs);
        self.forward_from_init(
            s_inputs,
            &s_init,
            &z_init,
            token_pad_mask,
            recycling_steps,
            msa_feats,
            template_feats,
        )
    }

    /// Recycling + pairformer from precomputed `s_init` / `z_init` (e.g. `z_init` already includes
    /// relative position bias). Matches Python trunk loop after `z_init += rel_pos(...)`.
    pub fn forward_from_init(
        &self,
        s_inputs: &Tensor,
        s_init: &Tensor,
        z_init: &Tensor,
        token_pad_mask: &Tensor,
        recycling_steps: Option<i64>,
        msa_feats: Option<&MsaFeatures<'_>>,
        template_feats: Option<&TemplateFeatures<'_>>,
    ) -> anyhow::Result<(Tensor, Tensor)> {
        let recycling_steps = recycling_steps.unwrap_or(0);
        anyhow::ensure!(recycling_steps >= 0, "recycling_steps must be nonnegative");
        let batch_size = s_init.size()[0];
        let num_tokens = s_init.size()[1];
        let out_kind = s_init.kind();
        let trunk_kind = self.s_recycle.ws.kind();

        let s_init_k = if s_init.kind() == trunk_kind {
            s_init.shallow_clone()
        } else {
            s_init.to_kind(trunk_kind)
        };
        let z_init_k = if z_init.kind() == trunk_kind {
            z_init.shallow_clone()
        } else {
            z_init.to_kind(trunk_kind)
        };

        let mask = token_pad_mask.to_kind(trunk_kind);
        let pair_mask = mask.unsqueeze(1) * mask.unsqueeze(2);

        let mut s = Tensor::zeros(
            &[batch_size, num_tokens, self.token_s],
            (trunk_kind, self.device),
        );
        let mut z = Tensor::zeros(
            &[batch_size, num_tokens, num_tokens, self.token_z],
            (trunk_kind, self.device),
        );

        for _i in 0..=recycling_steps {
            let (s_recycled, z_recycled) = self.apply_recycling(&s_init_k, &z_init_k, &s, &z);
            s = s_recycled;
            z = z_recycled;

            if let (Some(tmpl), Some(feats)) = (&self.template, template_feats) {
                z = &z + tmpl.forward(&z, feats, &pair_mask, self.use_fast_kernels);
            }
            if msa_feats.is_some() {
                // Python adds the complete MSA result to recycled z and conditions
                // MSA on the original input embedding, not recycled/projected s.
                let chunk = if num_tokens > 256 {
                    Some(128)
                } else {
                    Some(512)
                };
                z = &z
                    + self.msa.forward_trunk_step(
                        &z,
                        s_inputs,
                        msa_feats,
                        false,
                        chunk,
                        self.use_fast_kernels,
                    );
            }

            let (s_new, z_new) = self.forward_pairformer(&s, &z, &mask, &pair_mask);
            s = s_new;
            z = z_new;
        }

        if trunk_kind == out_kind {
            Ok((s, z))
        } else {
            Ok((s.to_kind(out_kind), z.to_kind(out_kind)))
        }
    }

    /// Get token_s dimension
    pub fn token_s(&self) -> i64 {
        self.token_s
    }

    /// Get token_z dimension
    pub fn token_z(&self) -> i64 {
        self.token_z
    }

    /// Get mutable reference to owned PairformerModule
    ///
    /// This allows external code to access pairformer if needed
    pub fn pairformer_mut(&mut self) -> &mut PairformerModule {
        &mut self.pairformer
    }

    /// Get reference to owned PairformerModule
    pub fn pairformer(&self) -> &PairformerModule {
        &self.pairformer
    }

    /// Pre-pairformer MSA stack (`msa_module` weights in Lightning).
    pub fn msa(&self) -> &MsaModule {
        &self.msa
    }

    /// Whether this trunk has a `TemplateV2Module` wired in.
    pub fn has_template(&self) -> bool {
        self.template.is_some()
    }

    /// Python `Boltz2.s_init`: linear on per-token features `[B, N, token_s]`.
    pub fn apply_s_init(&self, s_inputs: &Tensor) -> Tensor {
        self.s_init.forward(s_inputs)
    }

    /// Copy exported `s_init.weight` into this trunk (`[token_s, token_s]`).
    pub fn load_s_init_weight(&mut self, w: &Tensor) {
        tch::no_grad(|| {
            let _ = self.s_init.ws.copy_(w);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recycling_matches_reference_msa_composition() {
        tch::no_grad(|| {
            let vs = VarStore::new(Device::Cpu);
            let trunk = TrunkV2::new(&vs, Some(16), Some(8), Some(0), None, Device::Cpu);
            for (_, mut weight) in vs.variables() {
                weight.copy_(&(Tensor::randn_like(&weight) * 0.1));
            }
            let s_inputs = Tensor::randn(&[1, 3, 16], (tch::Kind::Float, Device::Cpu));
            let (s_init, z_init) = trunk.initialize(&s_inputs);
            let mask = Tensor::ones(&[1, 3], (tch::Kind::Float, Device::Cpu));
            let msa = Tensor::zeros(&[1, 2, 3], (tch::Kind::Int64, Device::Cpu));
            let msa_mask = Tensor::ones(&[1, 2, 3], (tch::Kind::Float, Device::Cpu));
            let deletion = Tensor::zeros_like(&msa_mask);
            let feats = MsaFeatures {
                msa: &msa,
                msa_mask: &msa_mask,
                has_deletion: &msa,
                deletion_value: &deletion,
                msa_paired: &msa,
                token_pad_mask: &mask,
            };
            let mut s = Tensor::zeros_like(&s_init);
            let mut z = Tensor::zeros_like(&z_init);
            for recycle in 0..3 {
                (s, z) = trunk.apply_recycling(&s_init, &z_init, &s, &z);
                z = &z
                    + trunk
                        .msa
                        .forward_trunk_step(&z, &s_inputs, Some(&feats), false, None, false);
                let (actual_s, actual_z) = trunk
                    .forward_from_init(
                        &s_inputs,
                        &s_init,
                        &z_init,
                        &mask,
                        Some(recycle),
                        Some(&feats),
                        None,
                    )
                    .unwrap();
                assert!(actual_s.allclose(&s, 1e-5, 1e-6, false));
                assert!(actual_z.allclose(&z, 1e-5, 1e-6, false));
            }
            let wrong = trunk
                .forward_from_init(
                    &s_init,
                    &s_init,
                    &z_init,
                    &mask,
                    Some(2),
                    Some(&feats),
                    None,
                )
                .unwrap()
                .1;
            assert!(
                !wrong.allclose(&z, 1e-5, 1e-6, false),
                "fixture must distinguish s_inputs from s_init"
            );
        });
    }

    /// Test that TrunkV2 owns PairformerModule and exposes proper API
    #[test]
    #[cfg(feature = "tch-backend")]
    fn test_trunk_owns_pairformer() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let token_s = 384;
        let token_z = 128;
        let num_blocks = 2;
        let batch_size = 2;
        let num_tokens = 50;

        let vs = VarStore::new(device);

        // Create TrunkV2 that owns a PairformerModule
        let trunk = TrunkV2::new(
            &vs,
            Some(token_s),
            Some(token_z),
            Some(num_blocks),
            None,
            device,
        );

        assert_eq!(trunk.pairformer().num_blocks(), num_blocks);

        // Test initialize method
        let s_inputs = Tensor::randn(
            &[batch_size, num_tokens, token_s],
            (tch::Kind::Float, device),
        );

        let (s_init, z_init) = trunk.initialize(&s_inputs);

        assert_eq!(s_init.size(), vec![batch_size, num_tokens, token_s]);
        assert_eq!(
            z_init.size(),
            vec![batch_size, num_tokens, num_tokens, token_z]
        );

        // Test apply_recycling method
        let s_prev = Tensor::randn(
            &[batch_size, num_tokens, token_s],
            (tch::Kind::Float, device),
        );
        let z_prev = Tensor::randn(
            &[batch_size, num_tokens, num_tokens, token_z],
            (tch::Kind::Float, device),
        );

        let (s_recycled, z_recycled) = trunk.apply_recycling(&s_init, &z_init, &s_prev, &z_prev);

        assert_eq!(s_recycled.size(), vec![batch_size, num_tokens, token_s]);
        assert_eq!(
            z_recycled.size(),
            vec![batch_size, num_tokens, num_tokens, token_z]
        );

        // Test forward_pairformer method (the key API!)
        let mask = Tensor::ones(
            &[batch_size, num_tokens, num_tokens],
            (tch::Kind::Float, device),
        );
        let pair_mask = Tensor::ones(
            &[batch_size, num_tokens, num_tokens],
            (tch::Kind::Float, device),
        );

        let (s_out, z_out) = trunk.forward_pairformer(&s_init, &z_init, &mask, &pair_mask);

        assert_eq!(s_out.size(), vec![batch_size, num_tokens, token_s]);
        assert_eq!(
            z_out.size(),
            vec![batch_size, num_tokens, num_tokens, token_z]
        );
    }

    /// Test full forward with recycling
    #[test]
    #[cfg(feature = "tch-backend")]
    fn test_trunk_full_forward() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let token_s = 256;
        let token_z = 64;
        let num_blocks = 1;
        let batch_size = 2;
        let num_tokens = 30;

        let vs = VarStore::new(device);
        let trunk = TrunkV2::new(
            &vs,
            Some(token_s),
            Some(token_z),
            Some(num_blocks),
            None,
            device,
        );

        let s_inputs = Tensor::randn(
            &[batch_size, num_tokens, token_s],
            (tch::Kind::Float, device),
        );

        let mask = Tensor::ones(&[batch_size, num_tokens], (tch::Kind::Float, device));
        let (s_out, z_out) = trunk
            .forward(&s_inputs, &mask, Some(1), None, None)
            .unwrap();

        assert_eq!(s_out.size(), vec![batch_size, num_tokens, token_s]);
        assert_eq!(
            z_out.size(),
            vec![batch_size, num_tokens, num_tokens, token_z]
        );
    }

    /// Test API allows easy connection of other components
    #[test]
    #[cfg(feature = "tch-backend")]
    fn test_trunk_api_for_component_connection() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let token_s = 128;
        let token_z = 32;
        let num_blocks = 1;
        let batch_size = 1;
        let num_tokens = 20;

        let vs = VarStore::new(device);
        let trunk = TrunkV2::new(
            &vs,
            Some(token_s),
            Some(token_z),
            Some(num_blocks),
            None,
            device,
        );

        let s_inputs = Tensor::randn(
            &[batch_size, num_tokens, token_s],
            (tch::Kind::Float, device),
        );

        // Initialize
        let (s, z) = trunk.initialize(&s_inputs);

        let mask = Tensor::ones(
            &[batch_size, num_tokens, num_tokens],
            (tch::Kind::Float, device),
        );
        let pair_mask = Tensor::ones(
            &[batch_size, num_tokens, num_tokens],
            (tch::Kind::Float, device),
        );

        // Simulate MSA module adding to z
        let msa_contribution = Tensor::randn(
            &[batch_size, num_tokens, num_tokens, token_z],
            (tch::Kind::Float, device),
        );
        let z = z + msa_contribution * 0.1; // Simulate MSA with small weight

        // Call pairformer (easy API!)
        let (s, z) = trunk.forward_pairformer(&s, &z, &mask, &pair_mask);

        assert_eq!(s.size(), vec![batch_size, num_tokens, token_s]);
        assert_eq!(z.size(), vec![batch_size, num_tokens, num_tokens, token_z]);
    }
}
