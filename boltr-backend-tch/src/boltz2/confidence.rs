//! Confidence head — `boltz.model.modules.confidencev2` (`ConfidenceModule` + `ConfidenceHeads`).
//!
//! Python reference: `boltz-reference/src/boltz/model/modules/confidencev2.py`.

use tch::nn::{embedding, EmbeddingConfig, Module, Path};
use tch::{Device, Kind, Tensor};

use super::confidence_utils::{compute_aggregated_metric, compute_ptms, CHAIN_TYPE_NONPOLYMER};
use super::{
    ContactConditioning, ContactFeatures, RelPosFeatures, RelativePositionEncoder,
    BOND_TYPE_EMBEDDING_NUM,
};
use crate::layers::PairformerModule;
use crate::tch_compat::{layer_norm_1d, linear_no_bias};
use anyhow::{Context, Result};

/// Configuration for [`ConfidenceModule`] (subset of Python kwargs + pairformer sizing).
#[derive(Debug, Clone)]
pub struct ConfidenceModuleConfig {
    pub add_s_to_z_prod: bool,
    pub add_s_input_to_s: bool,
    pub add_z_input_to_z: bool,
    pub bond_type_feature: bool,
    pub fix_sym_check: bool,
    pub cyclic_pos_enc: bool,
    pub conditioning_cutoff_min: f64,
    pub conditioning_cutoff_max: f64,
    pub num_dist_bins: i64,
    pub max_dist: f64,
    pub pairformer_num_blocks: i64,
    pub pairformer_num_heads: Option<i64>,
    pub pairformer_dropout: f64,
    pub pairwise_head_width: i64,
    pub pairwise_num_heads: i64,
    pub post_layer_norm: bool,
    /// `pairformer_args["no_update_s"]` — skip `LayerNorm` on `s` before the stack.
    pub no_update_s: bool,
    pub token_level_confidence: bool,
    pub num_plddt_bins: i64,
    pub num_pde_bins: i64,
    pub num_pae_bins: i64,
    pub use_separate_heads: bool,
}

impl Default for ConfidenceModuleConfig {
    fn default() -> Self {
        Self {
            add_s_to_z_prod: false,
            add_s_input_to_s: false,
            add_z_input_to_z: false,
            bond_type_feature: false,
            fix_sym_check: false,
            cyclic_pos_enc: false,
            conditioning_cutoff_min: 4.0,
            conditioning_cutoff_max: 20.0,
            num_dist_bins: 64,
            max_dist: 22.0,
            pairformer_num_blocks: 4,
            pairformer_num_heads: Some(16),
            pairformer_dropout: 0.25,
            pairwise_head_width: 32,
            pairwise_num_heads: 4,
            post_layer_norm: false,
            no_update_s: false,
            token_level_confidence: true,
            num_plddt_bins: 50,
            num_pde_bins: 64,
            num_pae_bins: 64,
            use_separate_heads: false,
        }
    }
}

impl ConfidenceModuleConfig {
    /// Validated production path. Unsupported feature branches must not silently
    /// disappear merely because their tensors are absent from the Rust graph.
    pub fn try_from_hparams(
        v: Option<&serde_json::Value>,
        token_level: bool,
        token_s: i64,
    ) -> anyhow::Result<Self> {
        use anyhow::{bail, ensure, Context};
        let value = v.context("confidence-enabled checkpoint missing confidence_model_args")?;
        let mut o = value
            .as_object()
            .context("confidence_model_args must be an object")?
            .clone();
        let mut cfg = Self::from_confidence_model_args(v, token_level);
        for key in ["add_s_to_z_prod", "add_s_input_to_s", "add_z_input_to_z"] {
            if let Some(flag) = o.remove(key) {
                ensure!(flag.is_boolean(), "confidence {key} must be a boolean");
            }
        }
        for key in [
            "return_latent_feats",
            "use_gaussian",
            "use_miniformer",
            "no_trunk_feats",
            "use_s_diffusion",
        ] {
            if let Some(v) = o.remove(key) {
                ensure!(
                    v == serde_json::Value::Bool(false),
                    "confidence_model_args.{key}=true is not implemented (expected boolean false)"
                );
            }
        }
        if let Some(v) = o.remove("compile_pairformer") {
            ensure!(v.is_boolean(), "compile_pairformer must be boolean");
        }
        if let Some(v) = o.remove("maximum_bond_distance") {
            ensure!(
                v.as_i64() == Some(0),
                "confidence maximum_bond_distance must be zero"
            );
        }
        let p = o
            .remove("pairformer_args")
            .context("confidence_model_args missing pairformer_args")?;
        ensure!(
            p.get("num_blocks").is_some(),
            "confidence pairformer_args missing num_blocks"
        );
        let p: crate::architecture::PairformerSettings =
            crate::architecture::parse(Some(&p), "confidence pairformer_args")?;
        p.validate(token_s)?;
        cfg.pairformer_num_blocks = p.num_blocks;
        cfg.pairformer_num_heads = Some(p.num_heads);
        cfg.pairformer_dropout = p.dropout;
        cfg.pairwise_head_width = p.pairwise_head_width;
        cfg.pairwise_num_heads = p.pairwise_num_heads;
        cfg.post_layer_norm = p.post_layer_norm;
        if let Some(n) = o.remove("num_dist_bins") {
            ensure!(
                n.as_i64().is_some_and(|n| n > 1),
                "confidence num_dist_bins must be an integer > 1"
            );
        }
        if let Some(n) = o.remove("max_dist") {
            ensure!(
                n.as_f64().is_some_and(|n| n.is_finite() && n > 2.0),
                "confidence max_dist must exceed 2"
            );
        }
        if let Some(heads) = o.remove("confidence_args") {
            for (k, v) in heads
                .as_object()
                .context("confidence_args must be an object")?
            {
                match k.as_str() {
                    "num_plddt_bins" | "num_pde_bins" | "num_pae_bins" => ensure!(
                        v.as_i64().is_some_and(|v| v > 0),
                        "confidence_args.{k} must be a positive integer"
                    ),
                    "use_separate_heads" => {
                        ensure!(v.is_boolean(), "use_separate_heads must be boolean")
                    }
                    "relative_confidence" => ensure!(
                        v.as_str() == Some("none"),
                        "unsupported relative_confidence setting"
                    ),
                    _ => bail!("unsupported confidence_args key {k}"),
                }
            }
        }
        ensure!(
            o.is_empty(),
            "unsupported confidence_model_args keys: {:?}",
            o.keys()
        );
        Ok(cfg)
    }

    /// Build from Lightning `confidence_model_args` JSON (see [`crate::boltz_hparams::Boltz2Hparams::confidence_model_args`]).
    #[must_use]
    pub fn from_confidence_model_args(
        v: Option<&serde_json::Value>,
        token_level_confidence: bool,
    ) -> Self {
        let mut cfg = Self::default();
        cfg.token_level_confidence = token_level_confidence;
        let Some(v) = v else {
            return cfg;
        };
        cfg.add_s_to_z_prod = v
            .get("add_s_to_z_prod")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        cfg.add_s_input_to_s = v
            .get("add_s_input_to_s")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        cfg.add_z_input_to_z = v
            .get("add_z_input_to_z")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        if let Some(n) = v.get("num_dist_bins").and_then(serde_json::Value::as_i64) {
            cfg.num_dist_bins = n;
        }
        if let Some(x) = v.get("max_dist").and_then(|x| x.as_f64()) {
            cfg.max_dist = x;
        }
        if let Some(p) = v.get("pairformer_args").and_then(|x| x.as_object()) {
            if let Some(n) = p.get("num_blocks").and_then(serde_json::Value::as_i64) {
                cfg.pairformer_num_blocks = n;
            }
            if let Some(n) = p.get("num_heads").and_then(serde_json::Value::as_i64) {
                cfg.pairformer_num_heads = Some(n);
            }
            if let Some(b) = p.get("no_update_s").and_then(serde_json::Value::as_bool) {
                cfg.no_update_s = b;
            }
        }
        if let Some(c) = v.get("confidence_args").and_then(|x| x.as_object()) {
            if let Some(n) = c.get("num_plddt_bins").and_then(serde_json::Value::as_i64) {
                cfg.num_plddt_bins = n;
            }
            if let Some(n) = c.get("num_pde_bins").and_then(serde_json::Value::as_i64) {
                cfg.num_pde_bins = n;
            }
            if let Some(n) = c.get("num_pae_bins").and_then(serde_json::Value::as_i64) {
                cfg.num_pae_bins = n;
            }
            if let Some(b) = c
                .get("use_separate_heads")
                .and_then(serde_json::Value::as_bool)
            {
                cfg.use_separate_heads = b;
            }
        }
        cfg
    }
}

struct ConfidencePairInput {
    rel_pos: RelativePositionEncoder,
    bonds: tch::nn::Linear,
    bond_types: Option<tch::nn::Embedding>,
    contact: ContactConditioning,
}

struct SingleToPairProduct {
    left: tch::nn::Linear,
    right: tch::nn::Linear,
    out: tch::nn::Linear,
}

/// Full confidence stack + heads (`confidence_module` in Lightning).
pub struct ConfidenceModule {
    s_input_to_s: Option<tch::nn::Linear>,
    pair_input: Option<ConfidencePairInput>,
    s_product: Option<SingleToPairProduct>,
    device: Device,
    boundaries: Tensor,
    dist_bin_pairwise_embed: tch::nn::Embedding,
    s_to_z: tch::nn::Linear,
    s_to_z_transpose: tch::nn::Linear,
    s_inputs_norm: tch::nn::LayerNorm,
    s_norm: Option<tch::nn::LayerNorm>,
    z_norm: tch::nn::LayerNorm,
    pairformer_stack: PairformerModule,
    heads: ConfidenceHeads,
    no_update_s: bool,
    token_level_confidence: bool,
    use_fast_kernels: bool,
}

impl ConfidenceModule {
    /// Build under `path` (e.g. `vs.root().sub("confidence_module")`) so checkpoints load as in Python.
    pub fn new<'a>(
        path: Path<'a>,
        device: Device,
        token_s: i64,
        token_z: i64,
        cfg: &ConfidenceModuleConfig,
    ) -> Self {
        let s_input_to_s = cfg
            .add_s_input_to_s
            .then(|| linear_no_bias(path.sub("s_input_to_s"), token_s, token_s));
        let s_product = cfg.add_s_to_z_prod.then(|| SingleToPairProduct {
            left: linear_no_bias(path.sub("s_to_z_prod_in1"), token_s, token_z),
            right: linear_no_bias(path.sub("s_to_z_prod_in2"), token_s, token_z),
            out: linear_no_bias(path.sub("s_to_z_prod_out"), token_z, token_z),
        });
        let pair_input = cfg.add_z_input_to_z.then(|| ConfidencePairInput {
            rel_pos: RelativePositionEncoder::new(
                path.sub("rel_pos"),
                token_z,
                None,
                None,
                cfg.fix_sym_check,
                cfg.cyclic_pos_enc,
                device,
            ),
            bonds: linear_no_bias(path.sub("token_bonds"), 1, token_z),
            bond_types: cfg.bond_type_feature.then(|| {
                embedding(
                    path.sub("token_bonds_type"),
                    BOND_TYPE_EMBEDDING_NUM,
                    token_z,
                    Default::default(),
                )
            }),
            contact: ContactConditioning::new(
                path.sub("contact_conditioning"),
                token_z,
                cfg.conditioning_cutoff_min,
                cfg.conditioning_cutoff_max,
            ),
        });
        let num_dist = cfg.num_dist_bins;
        // Persistent reference buffer: register it so checkpoint values are loaded
        // and audited, rather than ignoring the exported tensor.
        let mut boundaries = path.zeros_no_train("boundaries", &[num_dist - 1]);
        tch::no_grad(|| {
            boundaries.copy_(&Tensor::linspace(
                2.0,
                cfg.max_dist,
                num_dist - 1,
                (Kind::Float, device),
            ))
        });

        let dist_bin_pairwise_embed = embedding(
            path.sub("dist_bin_pairwise_embed"),
            num_dist,
            token_z,
            EmbeddingConfig::default(),
        );

        let s_to_z = linear_no_bias(path.sub("s_to_z"), token_s, token_z);
        let s_to_z_transpose = linear_no_bias(path.sub("s_to_z_transpose"), token_s, token_z);

        let s_inputs_norm = layer_norm_1d(path.sub("s_inputs_norm"), token_s);
        let s_norm = if cfg.no_update_s {
            None
        } else {
            Some(layer_norm_1d(path.sub("s_norm"), token_s))
        };
        let z_norm = layer_norm_1d(path.sub("z_norm"), token_z);

        let pairformer_stack = PairformerModule::new(
            path.sub("pairformer_stack"),
            token_s,
            token_z,
            cfg.pairformer_num_blocks,
            cfg.pairformer_num_heads,
            Some(cfg.pairformer_dropout),
            Some(cfg.pairwise_head_width),
            Some(cfg.pairwise_num_heads),
            Some(cfg.post_layer_norm),
            Some(false),
            Some(true),
            device,
        );

        let heads = ConfidenceHeads::new(path.sub("confidence_heads"), token_s, token_z, cfg);

        Self {
            device,
            boundaries,
            pair_input,
            s_product,
            s_input_to_s,
            dist_bin_pairwise_embed,
            s_to_z,
            s_to_z_transpose,
            s_inputs_norm,
            s_norm,
            z_norm,
            pairformer_stack,
            heads,
            no_update_s: cfg.no_update_s,
            token_level_confidence: cfg.token_level_confidence,
            use_fast_kernels: false,
        }
    }

    /// Enable or disable fused SDPA and batched-GEMM triangle fast paths on the confidence stack.
    pub fn set_use_fast_kernels(&mut self, enabled: bool) {
        self.use_fast_kernels = enabled;
        self.pairformer_stack.set_use_sdpa(enabled);
    }

    pub(super) fn prepare_pair(
        &self,
        z: &Tensor,
        rel: &RelPosFeatures<'_>,
        bonds: Option<&Tensor>,
        types: Option<&Tensor>,
        contacts: Option<&ContactFeatures<'_>>,
    ) -> Result<Tensor> {
        let mut pair = self.z_norm.forward(z);
        if let Some(input) = &self.pair_input {
            pair += input.rel_pos.forward(rel);
            pair += input
                .bonds
                .forward(bonds.context("confidence requires token_bonds")?);
            if let Some(emb) = &input.bond_types {
                pair += emb.forward(types.context("confidence requires type_bonds")?);
            }
            pair += input
                .contact
                .forward(contacts.context("confidence requires contact conditioning")?);
        }
        Ok(pair)
    }

    /// Evaluate confidence in sample chunks while retaining the original atom/token mappings.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bounded(
        &self,
        s_inputs: &Tensor,
        s: &Tensor,
        z: &Tensor,
        x_pred: &Tensor,
        token_pad_mask: &Tensor,
        asym_id: &Tensor,
        mol_type: &Tensor,
        token_to_rep_atom: &Tensor,
        frames_idx: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        pred_distogram_logits: &Tensor,
        multiplicity: i64,
        max_parallel_samples: Option<i64>,
    ) -> ConfidenceOutput {
        assert!(
            self.pair_input.is_none(),
            "use predict_step for confidence with pair conditioning"
        );
        self.forward_bounded_prepared(
            s_inputs,
            s,
            &self.z_norm.forward(z),
            x_pred,
            token_pad_mask,
            asym_id,
            mol_type,
            token_to_rep_atom,
            frames_idx,
            atom_pad_mask,
            atom_to_token,
            pred_distogram_logits,
            multiplicity,
            max_parallel_samples,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_bounded_prepared(
        &self,
        s_inputs: &Tensor,
        s: &Tensor,
        z: &Tensor,
        x_pred: &Tensor,
        token_pad_mask: &Tensor,
        asym_id: &Tensor,
        mol_type: &Tensor,
        token_to_rep_atom: &Tensor,
        frames_idx: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        pred_distogram_logits: &Tensor,
        multiplicity: i64,
        max_parallel_samples: Option<i64>,
    ) -> ConfidenceOutput {
        let cap = max_parallel_samples.unwrap_or(multiplicity);
        assert!(cap > 0, "confidence sample cap must be positive");
        if multiplicity <= cap {
            return self.forward_sample_chunk(
                s_inputs,
                s,
                z,
                x_pred,
                token_pad_mask,
                asym_id,
                mol_type,
                token_to_rep_atom,
                frames_idx,
                atom_pad_mask,
                atom_to_token,
                pred_distogram_logits,
                multiplicity,
            );
        }
        // Production CLI processes one input per model call. Refuse unsupported
        // multi-input chunking rather than mixing sample/chain identities.
        assert_eq!(
            s_inputs.size()[0],
            1,
            "bounded confidence currently requires one input"
        );
        let coords = if x_pred.dim() == 4 {
            x_pred.flatten(0, 1)
        } else {
            x_pred.shallow_clone()
        };
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < multiplicity {
            let count = cap.min(multiplicity - start);
            outputs.push(self.forward_sample_chunk(
                s_inputs,
                s,
                z,
                &coords.narrow(0, start, count),
                token_pad_mask,
                asym_id,
                mol_type,
                token_to_rep_atom,
                frames_idx,
                atom_pad_mask,
                atom_to_token,
                pred_distogram_logits,
                count,
            ));
            start += count;
        }
        ConfidenceOutput::concatenate(&outputs)
    }

    /// Algorithm 31. Atom masks/mappings and frame indices describe the original `[B, ...]`
    /// inputs; sampled coordinates may be `[B * mult, N_atom, 3]` or `[B, mult, N_atom, 3]`.
    /// Coordinate-derived frame validity is applied when aggregating pTM / ipTM.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        s_inputs: &Tensor,
        s: &Tensor,
        z: &Tensor,
        x_pred: &Tensor,
        token_pad_mask: &Tensor,
        asym_id: &Tensor,
        mol_type: &Tensor,
        token_to_rep_atom: &Tensor,
        frames_idx: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        pred_distogram_logits: &Tensor,
        multiplicity: i64,
    ) -> ConfidenceOutput {
        self.forward_bounded(
            s_inputs,
            s,
            z,
            x_pred,
            token_pad_mask,
            asym_id,
            mol_type,
            token_to_rep_atom,
            frames_idx,
            atom_pad_mask,
            atom_to_token,
            pred_distogram_logits,
            multiplicity,
            None,
        )
    }

    pub(super) fn sample_stack_inputs(
        &self,
        s_inputs: &Tensor,
        s: &Tensor,
        z: &Tensor,
        x_pred: &Tensor,
        token_to_rep_atom: &Tensor,
        multiplicity: i64,
    ) -> (Tensor, Tensor, Tensor, Tensor) {
        let s_inputs = self.s_inputs_norm.forward(s_inputs);
        let mut s = s.shallow_clone();
        if let Some(sn) = &self.s_norm {
            s = sn.forward(&s);
        }
        if let Some(linear) = &self.s_input_to_s {
            s = &s + linear.forward(&s_inputs);
        }
        let mut z = z
            + self.s_to_z.forward(&s_inputs).unsqueeze(2)
            + self.s_to_z_transpose.forward(&s_inputs).unsqueeze(1);

        if let Some(product) = &self.s_product {
            z += product.out.forward(
                &(product.left.forward(&s_inputs).unsqueeze(2)
                    * product.right.forward(&s_inputs).unsqueeze(1)),
            );
        }
        let s = s.repeat_interleave_self_int(multiplicity, Some(0), None);
        let z = z.repeat_interleave_self_int(multiplicity, Some(0), None);

        let token_to_rep_atom =
            token_to_rep_atom.repeat_interleave_self_int(multiplicity, Some(0), None);

        let x_pred = if x_pred.dim() == 4 {
            let b = x_pred.size()[0];
            let m = x_pred.size()[1];
            let n = x_pred.size()[2];
            x_pred.view([b * m, n, -1])
        } else {
            x_pred.shallow_clone()
        };

        let x_pred_repr = token_to_rep_atom.bmm(&x_pred.to_kind(Kind::Float));
        let d = Tensor::cdist(&x_pred_repr, &x_pred_repr, 2.0, None::<i64>);
        let distogram = d
            .unsqueeze(-1)
            .gt_tensor(&self.boundaries)
            .to_kind(Kind::Float)
            .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
            .to_kind(Kind::Int64);
        let distogram = self.dist_bin_pairwise_embed.forward(&distogram);
        let z = z + distogram;

        (s, z, x_pred, d)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_sample_chunk(
        &self,
        s_inputs: &Tensor,
        s: &Tensor,
        z: &Tensor,
        x_pred: &Tensor,
        token_pad_mask: &Tensor,
        asym_id: &Tensor,
        mol_type: &Tensor,
        token_to_rep_atom: &Tensor,
        frames_idx: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
        pred_distogram_logits: &Tensor,
        multiplicity: i64,
    ) -> ConfidenceOutput {
        let (s, z, x_pred, d) =
            self.sample_stack_inputs(s_inputs, s, z, x_pred, token_to_rep_atom, multiplicity);
        let mask = token_pad_mask
            .repeat_interleave_self_int(multiplicity, Some(0), None)
            .to_kind(Kind::Float);
        let pair_mask = mask.unsqueeze(2) * mask.unsqueeze(1);

        let stack_kind = self.pairformer_stack.compute_kind();
        let (s_in, z_in, mask_in, pair_mask_in) = if stack_kind == Kind::Float {
            (s, z, mask, pair_mask)
        } else {
            (
                s.to_kind(stack_kind),
                z.to_kind(stack_kind),
                mask.to_kind(stack_kind),
                pair_mask.to_kind(stack_kind),
            )
        };

        let (s_t, z_t) = self.pairformer_stack.forward(
            &s_in,
            &z_in,
            &mask_in,
            &pair_mask_in,
            self.use_fast_kernels,
        );

        let s = if s_t.kind() == Kind::Float {
            s_t
        } else {
            s_t.to_kind(Kind::Float)
        };
        let z = if z_t.kind() == Kind::Float {
            z_t
        } else {
            z_t.to_kind(Kind::Float)
        };

        self.heads.forward(
            &s,
            &z,
            &x_pred,
            &d,
            token_pad_mask,
            asym_id,
            mol_type,
            pred_distogram_logits,
            multiplicity,
            &frames_idx,
            atom_pad_mask,
            atom_to_token,
        )
    }
}

/// Head outputs (logits + derived scalars). Mirrors Python dict keys used in `boltz2.py`.
pub struct ConfidenceOutput {
    pub pae_logits: Tensor,
    pub pde_logits: Tensor,
    pub plddt_logits: Tensor,
    pub resolved_logits: Tensor,
    pub pae: Tensor,
    pub pde: Tensor,
    pub plddt: Tensor,
    pub complex_plddt: Tensor,
    pub complex_iplddt: Tensor,
    pub complex_pde: Tensor,
    pub complex_ipde: Tensor,
    pub ptm: Tensor,
    pub iptm: Tensor,
    pub ligand_iptm: Tensor,
    pub protein_iptm: Tensor,
    pub pair_chains_iptm: std::collections::BTreeMap<i64, std::collections::BTreeMap<i64, Tensor>>,
}

impl ConfidenceOutput {
    fn concatenate(outputs: &[Self]) -> Self {
        macro_rules! cat {
            ($field:ident) => {
                Tensor::cat(&outputs.iter().map(|o| &o.$field).collect::<Vec<_>>(), 0)
            };
        }
        let mut pair_chains_iptm = std::collections::BTreeMap::new();
        for (&chain, pairs) in &outputs[0].pair_chains_iptm {
            let mut row = std::collections::BTreeMap::new();
            for &partner in pairs.keys() {
                row.insert(
                    partner,
                    Tensor::cat(
                        &outputs
                            .iter()
                            .map(|o| &o.pair_chains_iptm[&chain][&partner])
                            .collect::<Vec<_>>(),
                        0,
                    ),
                );
            }
            pair_chains_iptm.insert(chain, row);
        }
        Self {
            pae_logits: cat!(pae_logits),
            pde_logits: cat!(pde_logits),
            plddt_logits: cat!(plddt_logits),
            resolved_logits: cat!(resolved_logits),
            pae: cat!(pae),
            pde: cat!(pde),
            plddt: cat!(plddt),
            complex_plddt: cat!(complex_plddt),
            complex_iplddt: cat!(complex_iplddt),
            complex_pde: cat!(complex_pde),
            complex_ipde: cat!(complex_ipde),
            ptm: cat!(ptm),
            iptm: cat!(iptm),
            ligand_iptm: cat!(ligand_iptm),
            protein_iptm: cat!(protein_iptm),
            pair_chains_iptm,
        }
    }
}

struct ConfidenceHeads {
    to_pae_logits: Option<tch::nn::Linear>,
    to_pae_intra_logits: Option<tch::nn::Linear>,
    to_pae_inter_logits: Option<tch::nn::Linear>,
    to_pde_logits: Option<tch::nn::Linear>,
    to_pde_intra_logits: Option<tch::nn::Linear>,
    to_pde_inter_logits: Option<tch::nn::Linear>,
    to_plddt_logits: tch::nn::Linear,
    to_resolved_logits: tch::nn::Linear,
    use_separate_heads: bool,
    token_level_confidence: bool,
}

impl ConfidenceHeads {
    fn new<'a>(path: Path<'a>, token_s: i64, token_z: i64, cfg: &ConfidenceModuleConfig) -> Self {
        let (
            to_pae_logits,
            to_pae_intra_logits,
            to_pae_inter_logits,
            to_pde_logits,
            to_pde_intra_logits,
            to_pde_inter_logits,
        ) = if cfg.use_separate_heads {
            (
                None,
                Some(linear_no_bias(
                    path.sub("to_pae_intra_logits"),
                    token_z,
                    cfg.num_pae_bins,
                )),
                Some(linear_no_bias(
                    path.sub("to_pae_inter_logits"),
                    token_z,
                    cfg.num_pae_bins,
                )),
                None,
                Some(linear_no_bias(
                    path.sub("to_pde_intra_logits"),
                    token_z,
                    cfg.num_pde_bins,
                )),
                Some(linear_no_bias(
                    path.sub("to_pde_inter_logits"),
                    token_z,
                    cfg.num_pde_bins,
                )),
            )
        } else {
            (
                Some(linear_no_bias(
                    path.sub("to_pae_logits"),
                    token_z,
                    cfg.num_pae_bins,
                )),
                None,
                None,
                Some(linear_no_bias(
                    path.sub("to_pde_logits"),
                    token_z,
                    cfg.num_pde_bins,
                )),
                None,
                None,
            )
        };
        let to_plddt_logits =
            linear_no_bias(path.sub("to_plddt_logits"), token_s, cfg.num_plddt_bins);
        let to_resolved_logits = linear_no_bias(path.sub("to_resolved_logits"), token_s, 2);

        Self {
            to_pae_logits,
            to_pae_intra_logits,
            to_pae_inter_logits,
            to_pde_logits,
            to_pde_intra_logits,
            to_pde_inter_logits,
            to_plddt_logits,
            to_resolved_logits,
            use_separate_heads: cfg.use_separate_heads,
            token_level_confidence: cfg.token_level_confidence,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        s: &Tensor,
        z: &Tensor,
        x_pred: &Tensor,
        d: &Tensor,
        token_pad_mask: &Tensor,
        asym_id: &Tensor,
        mol_type: &Tensor,
        pred_distogram_logits: &Tensor,
        multiplicity: i64,
        frames_idx: &Tensor,
        atom_pad_mask: &Tensor,
        atom_to_token: &Tensor,
    ) -> ConfidenceOutput {
        assert!(
            self.token_level_confidence,
            "atom-level confidence path not ported"
        );

        let pae_logits = if self.use_separate_heads {
            let is_same_chain = asym_id
                .unsqueeze(-1)
                .eq_tensor(&asym_id.unsqueeze(-2))
                .to_kind(Kind::Float);
            let is_different_chain = asym_id
                .unsqueeze(-1)
                .ne_tensor(&asym_id.unsqueeze(-2))
                .to_kind(Kind::Float);
            let intra = self
                .to_pae_intra_logits
                .as_ref()
                .expect("separate PAE intra head")
                .forward(z)
                * is_same_chain.unsqueeze(-1);
            let inter = self
                .to_pae_inter_logits
                .as_ref()
                .expect("separate PAE inter head")
                .forward(z)
                * is_different_chain.unsqueeze(-1);
            intra + inter
        } else {
            self.to_pae_logits
                .as_ref()
                .expect("unified PAE head")
                .forward(z)
        };
        let pde_logits = if self.use_separate_heads {
            let z_sym = z + z.transpose(1, 2);
            let is_same_chain = asym_id
                .unsqueeze(-1)
                .eq_tensor(&asym_id.unsqueeze(-2))
                .to_kind(Kind::Float);
            let is_different_chain = asym_id
                .unsqueeze(-1)
                .ne_tensor(&asym_id.unsqueeze(-2))
                .to_kind(Kind::Float);
            let intra = self
                .to_pde_intra_logits
                .as_ref()
                .expect("separate PDE intra head")
                .forward(&z_sym)
                * is_same_chain.unsqueeze(-1);
            let inter = self
                .to_pde_inter_logits
                .as_ref()
                .expect("separate PDE inter head")
                .forward(&z_sym)
                * is_different_chain.unsqueeze(-1);
            intra + inter
        } else {
            self.to_pde_logits
                .as_ref()
                .expect("unified PDE head")
                .forward(&(z + z.transpose(1, 2)))
        };
        let resolved_logits = self.to_resolved_logits.forward(s);
        let plddt_logits = self.to_plddt_logits.forward(s);

        let pde = compute_aggregated_metric(&pde_logits, 32.0);
        let pred_log = if pred_distogram_logits.dim() == 5 {
            pred_distogram_logits.select(3, 0)
        } else {
            pred_distogram_logits.shallow_clone()
        };
        let pred_distogram_prob = pred_log
            .softmax(-1, Kind::Float)
            .repeat_interleave_self_int(multiplicity, Some(0), None);

        let nb = *pred_distogram_prob.size().last().unwrap();
        let mut contacts =
            Tensor::zeros(&[1, 1, 1, nb], (Kind::Float, pred_distogram_prob.device()));
        let n_contact_bins = 20_i64.min(nb);
        let _ = contacts.narrow(3, 0, n_contact_bins).fill_(1.0);
        let prob_contact =
            (pred_distogram_prob * &contacts).sum_dim_intlist(&[-1i64][..], false, Kind::Float);

        let token_pad_mask_m = token_pad_mask
            .repeat_interleave_self_int(multiplicity, Some(0), None)
            .to_kind(Kind::Float);
        let n = token_pad_mask_m.size()[1];
        let device = token_pad_mask_m.device();
        let eye = Tensor::eye(n, (Kind::Float, device));
        let token_pad_pair_mask = token_pad_mask_m.unsqueeze(2)
            * token_pad_mask_m.unsqueeze(1)
            * (Tensor::ones([1, n, n], (Kind::Float, device)) - eye.unsqueeze(0));
        let token_pair_mask = &token_pad_pair_mask * &prob_contact;

        let plddt = compute_aggregated_metric(&plddt_logits, 1.0);
        let complex_plddt =
            plddt
                .multiply(&token_pad_mask_m)
                .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
                / token_pad_mask_m.sum_dim_intlist(&[-1i64][..], false, Kind::Float);

        let is_contact = d.less_tensor(&Tensor::from(8.0)).to_kind(Kind::Float);
        let is_different_chain = asym_id
            .unsqueeze(2)
            .ne_tensor(&asym_id.unsqueeze(1))
            .to_kind(Kind::Float)
            .repeat_interleave_self_int(multiplicity, Some(0), None);
        let is_ligand_token = mol_type
            .to_kind(Kind::Float)
            .eq_tensor(&Tensor::from(CHAIN_TYPE_NONPOLYMER as f64))
            .to_kind(Kind::Float)
            .repeat_interleave_self_int(multiplicity, Some(0), None);

        let token_interface_mask = (is_contact
            * &is_different_chain
            * (Tensor::ones_like(&is_ligand_token) - &is_ligand_token).unsqueeze(-1))
        .max_dim(2, false)
        .0;
        let token_non_interface_mask = (Tensor::ones_like(&token_interface_mask)
            - &token_interface_mask)
            * (Tensor::ones_like(&is_ligand_token) - &is_ligand_token);

        let ligand_weight = 20.0;
        let non_interface_weight = 1.0;
        let interface_weight = 10.0;
        let iplddt_weight = is_ligand_token * ligand_weight
            + &token_interface_mask * interface_weight
            + token_non_interface_mask * non_interface_weight;
        let complex_iplddt = plddt
            .multiply(&token_pad_mask_m)
            .multiply(&iplddt_weight)
            .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
            / (token_pad_mask_m * &iplddt_weight).sum_dim_intlist(&[-1i64][..], false, Kind::Float);

        let pae = compute_aggregated_metric(&pae_logits, 32.0);

        let asym_m = asym_id.repeat_interleave_self_int(multiplicity, Some(0), None);
        let token_interface_pair_mask = &token_pair_mask
            * asym_m
                .unsqueeze(2)
                .ne_tensor(&asym_m.unsqueeze(1))
                .to_kind(Kind::Float);
        let complex_pde =
            pde.multiply(&token_pair_mask)
                .sum_dim_intlist(&[1i64, 2][..], false, Kind::Float)
                / token_pair_mask.sum_dim_intlist(&[1i64, 2][..], false, Kind::Float);
        let complex_ipde =
            pde.multiply(&token_interface_pair_mask).sum_dim_intlist(
                &[1i64, 2][..],
                false,
                Kind::Float,
            ) / (token_interface_pair_mask.sum_dim_intlist(&[1i64, 2][..], false, Kind::Float)
                + 1e-5);

        let (ptm, iptm, ligand_iptm, protein_iptm, pair_chains_iptm) = compute_ptms(
            &pae_logits,
            x_pred,
            frames_idx,
            asym_id,
            mol_type,
            token_pad_mask,
            atom_pad_mask,
            atom_to_token,
            multiplicity,
        );

        ConfidenceOutput {
            pae_logits,
            pde_logits,
            plddt_logits,
            resolved_logits,
            pae,
            pde,
            plddt,
            complex_plddt,
            complex_iplddt,
            complex_pde,
            complex_ipde,
            ptm,
            iptm,
            ligand_iptm,
            protein_iptm,
            pair_chains_iptm,
        }
    }
}

/// Back-compat alias (older placeholder name).
pub type ConfidenceV2 = ConfidenceModule;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn from_confidence_model_args_reads_boltz2_defaults() {
        let j = serde_json::json!({
            "num_dist_bins": 64,
            "max_dist": 22.0,
            "pairformer_args": { "num_blocks": 8, "num_heads": 16 },
            "confidence_args": {
                "num_plddt_bins": 50,
                "num_pde_bins": 64,
                "num_pae_bins": 64,
                "use_separate_heads": true
            }
        });
        let cfg = ConfidenceModuleConfig::from_confidence_model_args(Some(&j), true);
        assert_eq!(cfg.pairformer_num_blocks, 8);
        assert_eq!(cfg.pairformer_num_heads, Some(16));
        assert!(cfg.use_separate_heads);
        assert_eq!(cfg.num_pae_bins, 64);
    }

    #[test]
    fn boltz2_confidence_weights_load_without_missing_module_keys() {
        tch::maybe_init_cuda();
        let cache = Path::new("/root/.cache/boltr");
        let hparams_path = cache.join("boltz2_hparams.json");
        let safetensors_path = cache.join("boltz2_conf.safetensors");
        if !hparams_path.is_file() || !safetensors_path.is_file() {
            eprintln!("skipping: cache artifacts not present");
            return;
        }
        let hparams_bytes = std::fs::read(&hparams_path).expect("read boltz2_hparams.json");
        let h = crate::boltz_hparams::Boltz2Hparams::from_json_slice(&hparams_bytes).unwrap();
        let token_level = h
            .other
            .get("token_level_confidence")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let confidence_cfg = ConfidenceModuleConfig::from_confidence_model_args(
            h.confidence_model_args.as_ref(),
            token_level,
        );
        assert_eq!(confidence_cfg.pairformer_num_blocks, 8);
        assert!(confidence_cfg.use_separate_heads);

        let mut model = crate::boltz2::model::Boltz2Model::with_all_options(
            Device::Cpu,
            h.resolved_token_s(),
            h.resolved_token_z(),
            h.resolved_num_pairformer_blocks(),
            h.resolved_bond_type_feature(),
            crate::boltz2::model::Boltz2DiffusionArgs::from_boltz2_hparams(&h),
            crate::boltz2::diffusion::AtomDiffusionConfig::from_boltz2_hparams(&h),
            Some(confidence_cfg),
            None,
            false,
        )
        .expect("with_all_options");
        let missing = model
            .load_partial_from_safetensors(&safetensors_path)
            .expect("load_partial_from_safetensors");
        let missing_confidence: Vec<_> = missing
            .iter()
            .filter(|k| k.starts_with("confidence_module."))
            .collect();
        assert!(
            missing_confidence.is_empty(),
            "confidence_module weights should load fully; missing: {:?}",
            missing_confidence.iter().take(10).collect::<Vec<_>>()
        );
        assert!(model.confidence_module().is_some());
    }

    #[test]
    fn confidence_chunking_preserves_mixed_protein_ligand_scores() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;
        let b = 1_i64;
        let n = 16_i64;
        let n_atom = 64_i64;
        let mult = 5_i64;
        let token_s = 64_i64;
        let token_z = 32_i64;

        let cfg = ConfidenceModuleConfig {
            pairformer_num_blocks: 1,
            pairformer_num_heads: Some(4),
            use_separate_heads: true,
            ..Default::default()
        };

        let vs = tch::nn::VarStore::new(device);
        let cm = ConfidenceModule::new(vs.root(), device, token_s, token_z, &cfg);

        let s_inputs = Tensor::randn(&[b, n, token_s], (Kind::Float, device));
        let s = Tensor::randn(&[b, n, token_s], (Kind::Float, device));
        let z = Tensor::randn(&[b, n, n, token_z], (Kind::Float, device));
        let x_pred = Tensor::randn(&[mult, n_atom, 3], (Kind::Float, device));
        let token_pad = Tensor::ones(&[b, n], (Kind::Float, device));
        let asym_id = Tensor::arange(n, (Kind::Int64, device))
            .ge(8)
            .to_kind(Kind::Int64)
            .unsqueeze(0);
        let mol_type = Tensor::zeros(&[b, n], (Kind::Int64, device));
        let _ = mol_type.narrow(1, 8, 8).fill_(CHAIN_TYPE_NONPOLYMER);
        let atom_pad_mask = Tensor::zeros([b, n_atom], (Kind::Float, device));
        let _ = atom_pad_mask.narrow(1, 0, 40).fill_(1.0);
        let atom_to_token = Tensor::zeros([b, n_atom, n], (Kind::Float, device));
        let token_to_rep = Tensor::zeros([b, n, n_atom], (Kind::Float, device));
        let frames_idx = Tensor::zeros(&[b, n, 3], (Kind::Int64, device));
        for token in 0..n {
            let (start, count) = if token < 8 {
                (4 * token, 4)
            } else {
                (24 + token, 1)
            };
            let _ = atom_to_token
                .narrow(1, start, count)
                .narrow(2, token, 1)
                .fill_(1.0);
            let _ = token_to_rep
                .narrow(1, token, 1)
                .narrow(2, start, 1)
                .fill_(1.0);
            frames_idx.get(0).get(token).copy_(&Tensor::from_slice(&[
                start,
                start + (count > 1) as i64,
                start + 2 * (count > 1) as i64,
            ]));
        }
        let pdistogram = Tensor::randn(&[b, n, n, 64], (Kind::Float, device));

        let expected = cm.forward(
            &s_inputs,
            &s,
            &z,
            &x_pred,
            &token_pad,
            &asym_id,
            &mol_type,
            &token_to_rep,
            &frames_idx,
            &atom_pad_mask,
            &atom_to_token,
            &pdistogram,
            mult,
        );
        assert!(expected.ptm.min().double_value(&[]) > 0.0);
        assert!(expected.iptm.min().double_value(&[]) > 0.0);
        for cap in [1, 2, 3] {
            let coords = if cap == 2 {
                x_pred.unsqueeze(0)
            } else {
                x_pred.shallow_clone()
            };
            let actual = cm.forward_bounded(
                &s_inputs,
                &s,
                &z,
                &coords,
                &token_pad,
                &asym_id,
                &mol_type,
                &token_to_rep,
                &frames_idx,
                &atom_pad_mask,
                &atom_to_token,
                &pdistogram,
                mult,
                Some(cap),
            );
            for (left, right) in [
                (&actual.plddt, &expected.plddt),
                (&actual.pae, &expected.pae),
                (&actual.pde, &expected.pde),
                (&actual.ptm, &expected.ptm),
                (&actual.iptm, &expected.iptm),
                (&actual.ligand_iptm, &expected.ligand_iptm),
                (&actual.protein_iptm, &expected.protein_iptm),
            ] {
                assert!(
                    left.allclose(right, 1e-4, 1e-5, false),
                    "confidence chunk {cap}"
                );
            }
            for (chain1, others) in &expected.pair_chains_iptm {
                for (chain2, score) in others {
                    assert!(
                        actual.pair_chains_iptm[chain1][chain2].allclose(score, 1e-4, 1e-5, false)
                    );
                }
            }
        }
    }
}
