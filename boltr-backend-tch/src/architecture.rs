//! Validated native graph settings. Defaults and supported options are checked against
//! the vendored Boltz-2 constructors, not inferred from checkpoint tensor names.
use anyhow::{bail, ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Boltz2Hparams;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct PairformerSettings {
    pub num_blocks: i64,
    pub num_heads: i64,
    pub dropout: f64,
    pub pairwise_head_width: i64,
    pub pairwise_num_heads: i64,
    pub post_layer_norm: bool,
    pub activation_checkpointing: bool,
    pub offload_to_cpu: bool,
    pub v2: bool,
    pub no_update_s: bool,
}

impl Default for PairformerSettings {
    fn default() -> Self {
        Self {
            num_blocks: 4,
            num_heads: 16,
            dropout: 0.25,
            pairwise_head_width: 32,
            pairwise_num_heads: 4,
            post_layer_norm: false,
            activation_checkpointing: false,
            offload_to_cpu: false,
            v2: true,
            no_update_s: false,
        }
    }
}

impl PairformerSettings {
    pub fn validate(&self, token_s: i64) -> Result<()> {
        positive(
            "pairformer",
            &[
                self.num_blocks,
                self.num_heads,
                self.pairwise_head_width,
                self.pairwise_num_heads,
            ],
        )?;
        ensure!(
            token_s % self.num_heads == 0,
            "token_s must be divisible by pairformer num_heads"
        );
        dropout("pairformer.dropout", self.dropout)?;
        ensure!(
            !self.offload_to_cpu,
            "Pairformer CPU offload is unsupported"
        );
        ensure!(self.v2, "native inference only supports Pairformer v2");
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MsaSettings {
    pub msa_s: i64,
    pub msa_blocks: i64,
    pub msa_dropout: f64,
    pub z_dropout: f64,
    pub use_paired_feature: bool,
    pub pairwise_head_width: i64,
    pub pairwise_num_heads: i64,
    pub activation_checkpointing: bool,
    pub offload_to_cpu: bool,
    pub subsample_msa: bool,
    pub num_subsampled_msa: i64,
}

impl Default for MsaSettings {
    fn default() -> Self {
        Self {
            msa_s: 64,
            msa_blocks: 4,
            msa_dropout: 0.0,
            z_dropout: 0.0,
            use_paired_feature: true,
            pairwise_head_width: 32,
            pairwise_num_heads: 4,
            activation_checkpointing: false,
            offload_to_cpu: false,
            subsample_msa: false,
            num_subsampled_msa: 1024,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TemplateSettings {
    pub template_dim: i64,
    pub template_blocks: i64,
    pub dropout: f64,
    pub pairwise_head_width: i64,
    pub pairwise_num_heads: i64,
    pub post_layer_norm: bool,
    pub activation_checkpointing: bool,
    pub min_dist: f64,
    pub max_dist: f64,
    pub num_bins: i64,
}

impl Default for TemplateSettings {
    fn default() -> Self {
        Self {
            template_dim: 64,
            template_blocks: 2,
            dropout: 0.25,
            pairwise_head_width: 32,
            pairwise_num_heads: 4,
            post_layer_norm: false,
            activation_checkpointing: false,
            min_dist: 3.25,
            max_dist: 50.75,
            num_bins: 38,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbedderSettings {
    pub atom_encoder_depth: i64,
    pub atom_encoder_heads: i64,
    pub activation_checkpointing: bool,
    pub add_method_conditioning: bool,
    pub add_modified_flag: bool,
    pub add_cyclic_flag: bool,
    pub add_mol_type_feat: bool,
}

impl Default for EmbedderSettings {
    fn default() -> Self {
        Self {
            atom_encoder_depth: 3,
            atom_encoder_heads: 4,
            activation_checkpointing: false,
            add_method_conditioning: false,
            add_modified_flag: false,
            add_cyclic_flag: false,
            add_mol_type_feat: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct NativeArchitecture {
    pub pairformer: PairformerSettings,
    pub msa: MsaSettings,
    pub template: Option<TemplateSettings>,
    pub embedder: EmbedderSettings,
    pub fix_sym_check: bool,
    pub cyclic_pos_enc: bool,
    pub conditioning_cutoff_min: f64,
    pub conditioning_cutoff_max: f64,
}

impl Default for NativeArchitecture {
    fn default() -> Self {
        Self {
            pairformer: Default::default(),
            msa: Default::default(),
            template: None,
            embedder: Default::default(),
            fix_sym_check: false,
            cyclic_pos_enc: false,
            conditioning_cutoff_min: 4.0,
            conditioning_cutoff_max: 20.0,
        }
    }
}

fn object(v: Option<&Value>, name: &str) -> Result<Map<String, Value>> {
    match v {
        None => Ok(Map::new()),
        Some(Value::Object(o)) => Ok(o.clone()),
        _ => bail!("{name} must be an object, not a string, array or null"),
    }
}

pub(crate) fn parse<T: DeserializeOwned>(v: Option<&Value>, name: &str) -> Result<T> {
    serde_json::from_value(Value::Object(object(v, name)?))
        .with_context(|| format!("invalid {name}"))
}

fn positive(name: &str, values: &[i64]) -> Result<()> {
    ensure!(
        values.iter().all(|v| *v > 0),
        "{name}: dimensions, heads and depths must be positive"
    );
    Ok(())
}

fn dropout(name: &str, v: f64) -> Result<()> {
    ensure!(
        v.is_finite() && (0.0..1.0).contains(&v),
        "{name} must be in [0, 1)"
    );
    Ok(())
}

fn bool_value(o: &Map<String, Value>, key: &str, default: bool) -> Result<bool> {
    match o.get(key) {
        None => Ok(default),
        Some(Value::Bool(v)) => Ok(*v),
        _ => bail!("{key} must be boolean"),
    }
}

fn number(o: &Map<String, Value>, key: &str, default: f64) -> Result<f64> {
    match o.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|v| v.is_finite())
            .with_context(|| format!("{key} must be finite numeric")),
    }
}

fn same_optional(o: &mut Map<String, Value>, key: &str, expected: Value) -> Result<()> {
    if let Some(v) = o.remove(key) {
        ensure!(
            v == expected,
            "conflicting {key}: nested {v} differs from top-level {expected}"
        );
    }
    Ok(())
}

/// Source digest recorded by the exporter for the Boltz 2.2.1 structure checkpoint.
pub const BOLTZ2_STRUCTURE_SOURCE_SHA256: &str =
    "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1";

/// Apply the structure predictor's evaluation settings from Boltz v2.2.1 main.py.
/// Custom checkpoints retain their declared settings and undergo normal validation.
pub fn resolve_structure_inference(
    h: &mut Boltz2Hparams,
    source_sha256: Option<&str>,
) -> Result<()> {
    if source_sha256 != Some(BOLTZ2_STRUCTURE_SOURCE_SHA256) {
        return Ok(());
    }
    let raw =
        NativeArchitecture::from_hparams(h).context("validate released checkpoint settings")?;
    ensure!(
        raw.pairformer.num_blocks == 64
            && raw.pairformer.num_heads == 16
            && raw.msa.msa_s == 64
            && raw.msa.msa_blocks == 4
            && raw.msa.use_paired_feature,
        "unexpected released trunk dimensions"
    );
    h.pairformer_args = Some(serde_json::from_value(serde_json::json!({
        "num_blocks":64, "num_heads":16, "dropout":0.0, "v2":true,
        "activation_checkpointing":false, "offload_to_cpu":false
    }))?);
    h.msa_args = Some(serde_json::to_value(MsaSettings::default())?);
    h.predict_args = Some(serde_json::json!({
        "recycling_steps":3, "sampling_steps":200, "diffusion_samples":1, "max_parallel_samples":5
    }));
    h.diffusion_process_args = Some(serde_json::json!({
        "gamma_0":0.8,"gamma_min":1.0,"noise_scale":1.003,"rho":7.0,
        "step_scale":1.5,"sigma_min":0.0001,"sigma_max":160.0,"sigma_data":16.0,
        "P_mean":-1.2,"P_std":1.5,"coordinate_augmentation":true,
        "alignment_reverse_diff":true,"synchronize_sigmas":true
    }));
    Ok(())
}

impl NativeArchitecture {
    /// Resolve before allocating any native model. Unknown nested architecture options
    /// fail closed. Training-only top-level settings remain in `Boltz2Hparams::other`.
    pub fn from_hparams(h: &Boltz2Hparams) -> Result<Self> {
        let ts = h.resolved_token_s();
        let tz = h.resolved_token_z();
        let atom_s = h.atom_s.context("checkpoint missing atom_s")?;
        let atom_z = h.atom_z.context("checkpoint missing atom_z")?;
        positive(
            "model",
            &[
                ts,
                tz,
                atom_s,
                atom_z,
                h.num_bins.context("checkpoint missing num_bins")?,
            ],
        )?;
        let p = h
            .pairformer_args
            .as_ref()
            .context("checkpoint missing pairformer_args")?;
        ensure!(
            p.token_s.is_none_or(|v| v == ts) && p.token_z.is_none_or(|v| v == tz),
            "conflicting pairformer token dimensions"
        );
        ensure!(
            h.num_blocks.is_none() || p.num_blocks.is_none() || h.num_blocks == p.num_blocks,
            "conflicting pairformer block counts"
        );
        let mut po = p.other.clone();
        // The vendored implementation ignores this historical kernel selector.
        bool_value(&po, "use_trifast", false)?;
        po.remove("use_trifast");
        po.insert(
            "num_blocks".into(),
            h.resolved_num_pairformer_blocks()
                .context("checkpoint missing pairformer num_blocks")?
                .into(),
        );
        let pairformer: PairformerSettings = parse(Some(&Value::Object(po)), "pairformer_args")?;
        pairformer.validate(ts)?;
        ensure!(
            !pairformer.no_update_s,
            "trunk pairformer no_update_s is not supported"
        );

        let mut eo = object(h.embedder_args.as_ref(), "embedder_args")?;
        for name in ["atom_encoder_depth", "atom_encoder_heads"] {
            ensure!(
                eo.contains_key(name),
                "checkpoint missing embedder_args.{name}; cannot infer it from score_model_args"
            );
        }
        let w = h.resolved_atoms_per_window_queries();
        let k = h.resolved_atoms_per_window_keys();
        positive("atom windows", &[w, k])?;
        ensure!(
            w % 2 == 0 && k % w == 0,
            "atom query window must be even and key window a multiple of query window"
        );
        for (key, val) in [
            ("atom_s", atom_s),
            ("atom_z", atom_z),
            ("token_s", ts),
            ("token_z", tz),
            ("atoms_per_window_queries", w),
            ("atoms_per_window_keys", k),
        ] {
            same_optional(&mut eo, key, val.into())?;
        }
        let no_char = bool_value(&h.other, "use_no_atom_char", false)?;
        let backbone = bool_value(&h.other, "use_atom_backbone_feat", false)?;
        let residue = bool_value(&h.other, "use_residue_feats_atoms", false)?;
        let expected_atom_features = 132
            + if no_char { 0 } else { 256 }
            + if backbone { 17 } else { 0 }
            + if residue { 38 } else { 0 };
        ensure!(h.other.get("atom_feature_dim").and_then(Value::as_i64) == Some(expected_atom_features),
            "checkpoint atom_feature_dim must explicitly match atom feature flags ({expected_atom_features})");
        for (key, val) in [
            ("use_no_atom_char", no_char),
            ("use_atom_backbone_feat", backbone),
            ("use_residue_feats_atoms", residue),
        ] {
            same_optional(&mut eo, key, val.into())?;
        }
        same_optional(&mut eo, "atom_feature_dim", expected_atom_features.into())?;
        let embedder: EmbedderSettings = parse(Some(&Value::Object(eo)), "embedder_args")?;
        positive(
            "embedder",
            &[embedder.atom_encoder_depth, embedder.atom_encoder_heads],
        )?;
        ensure!(
            atom_s % embedder.atom_encoder_heads == 0,
            "atom_s must be divisible by embedder heads"
        );
        let mut mo = object(h.msa_args.as_ref(), "msa_args")?;
        for name in ["msa_s", "msa_blocks", "msa_dropout", "z_dropout"] {
            ensure!(mo.contains_key(name), "checkpoint missing msa_args.{name}");
        }
        same_optional(&mut mo, "token_s", ts.into())?;
        same_optional(&mut mo, "token_z", tz.into())?;
        bool_value(&mo, "use_trifast", false)?;
        mo.remove("use_trifast");
        same_optional(&mut mo, "miniformer_blocks", false.into())?;
        let msa: MsaSettings = parse(Some(&Value::Object(mo)), "msa_args")?;
        positive(
            "MSA",
            &[
                msa.msa_s,
                msa.msa_blocks,
                msa.pairwise_head_width,
                msa.pairwise_num_heads,
            ],
        )?;
        dropout("msa_dropout", msa.msa_dropout)?;
        dropout("z_dropout", msa.z_dropout)?;
        ensure!(!msa.offload_to_cpu, "MSA CPU offload is unsupported");
        ensure!(!msa.subsample_msa, "checkpoint MSA subsampling is not implemented; runtime MSA capping is a different policy");

        let use_templates = bool_value(&h.other, "use_templates", false)?;
        let templates_v2 = bool_value(&h.other, "use_templates_v2", false)?;
        let template = if use_templates {
            ensure!(templates_v2, "native inference requires explicit use_templates_v2=true when templates are enabled");
            let mut args = object(h.template_args.as_ref(), "template_args")?;
            ensure!(
                args.contains_key("template_dim") && args.contains_key("template_blocks"),
                "template_args requires template_dim and template_blocks"
            );
            bool_value(&args, "use_trifast", false)?;
            args.remove("use_trifast");
            let t: TemplateSettings = parse(Some(&Value::Object(args)), "template_args")?;
            positive(
                "template",
                &[
                    t.template_dim,
                    t.template_blocks,
                    t.num_bins,
                    t.pairwise_head_width,
                    t.pairwise_num_heads,
                ],
            )?;
            dropout("template.dropout", t.dropout)?;
            ensure!(
                t.min_dist.is_finite() && t.max_dist.is_finite() && t.min_dist < t.max_dist,
                "invalid template distance bounds"
            );
            Some(t)
        } else {
            None
        };
        ensure!(
            bool_value(&h.other, "run_trunk_and_structure", true)?
                && !bool_value(&h.other, "skip_run_structure", false)?,
            "native prediction requires trunk and structure execution"
        );
        ensure!(
            h.affinity_prediction != Some(true),
            "native affinity checkpoint architecture is not production-supported"
        );
        for key in ["predict_bfactor", "token_level_confidence"] {
            bool_value(&h.other, key, true)?;
        }
        let min = number(&h.other, "conditioning_cutoff_min", 4.0)?;
        let max = number(&h.other, "conditioning_cutoff_max", 20.0)?;
        ensure!(
            min < max,
            "conditioning cutoff minimum must be below maximum"
        );
        ensure!(
            number(&h.other, "min_dist", 2.0)? == 2.0
                && number(&h.other, "max_dist", 22.0)? == 22.0
                && bool_value(&h.other, "aggregate_distogram", true)?,
            "non-default top-level distogram distance/aggregation settings are not validated"
        );
        validate_score_and_sampler(h, atom_s, ts, w, k)?;
        Ok(Self {
            pairformer,
            msa,
            template,
            embedder,
            fix_sym_check: bool_value(&h.other, "fix_sym_check", false)?,
            cyclic_pos_enc: bool_value(&h.other, "cyclic_pos_enc", false)?,
            conditioning_cutoff_min: min,
            conditioning_cutoff_max: max,
        })
    }
}

fn validate_score_and_sampler(
    h: &Boltz2Hparams,
    atom_s: i64,
    ts: i64,
    w: i64,
    k: i64,
) -> Result<()> {
    let mut score = object(h.score_model_args.as_ref(), "score_model_args")?;
    for key in [
        "atom_encoder_depth",
        "atom_encoder_heads",
        "atom_decoder_depth",
        "atom_decoder_heads",
        "token_transformer_depth",
        "token_transformer_heads",
        "conditioning_transition_layers",
    ] {
        ensure!(
            score.contains_key(key),
            "checkpoint missing score_model_args.{key} required by diffusion conditioning"
        );
    }
    for (key, val) in [
        ("atom_s", atom_s),
        ("token_s", ts),
        ("atoms_per_window_queries", w),
        ("atoms_per_window_keys", k),
    ] {
        same_optional(&mut score, key, val.into())?;
    }
    for (key, default, width) in [
        ("atom_encoder_depth", 3, None),
        ("atom_encoder_heads", 4, Some(atom_s)),
        ("atom_decoder_depth", 3, None),
        ("atom_decoder_heads", 4, Some(atom_s)),
        ("token_transformer_depth", 24, None),
        ("token_transformer_heads", 8, Some(2 * ts)),
        ("conditioning_transition_layers", 2, None),
        ("dim_fourier", 256, None),
    ] {
        let n = match score.remove(key) {
            None => default,
            Some(v) => v
                .as_i64()
                .with_context(|| format!("score_model_args.{key} must be integer"))?,
        };
        positive(key, &[n])?;
        ensure!(
            width.is_none_or(|v| v % n == 0),
            "score_model_args.{key} does not divide its attention width"
        );
    }
    ensure!(
        !bool_value(&score, "transformer_post_ln", false)?,
        "score transformer_post_ln=true is not implemented"
    );
    bool_value(&score, "activation_checkpointing", false)?;
    let score_sigma = number(&score, "sigma_data", 16.0)?;
    for key in [
        "sigma_data",
        "transformer_post_ln",
        "activation_checkpointing",
    ] {
        score.remove(key);
    }
    ensure!(
        score.is_empty(),
        "unsupported score_model_args keys: {:?}",
        score.keys()
    );

    let mut sampler = object(h.diffusion_process_args.as_ref(), "diffusion_process_args")?;
    let sigma_min = number(&sampler, "sigma_min", 0.0004)?;
    let sigma_max = number(&sampler, "sigma_max", 160.0)?;
    let sigma_data = number(&sampler, "sigma_data", 16.0)?;
    ensure!(
        sigma_min > 0.0 && sigma_max > sigma_min && sigma_data > 0.0 && sigma_data == score_sigma,
        "invalid diffusion sigmas, or score/sampler sigma_data differ"
    );
    for (key, default) in [("rho", 7.0), ("noise_scale", 1.003), ("step_scale", 1.5)] {
        ensure!(
            number(&sampler, key, default)? > 0.0,
            "{key} must be positive"
        );
    }
    for (key, default) in [("gamma_0", 0.8), ("gamma_min", 1.0)] {
        ensure!(
            number(&sampler, key, default)? >= 0.0,
            "{key} cannot be negative"
        );
    }
    if let Some(v) = sampler.get("num_sampling_steps") {
        ensure!(
            v.as_i64().is_some_and(|v| v > 0),
            "num_sampling_steps must be a positive integer"
        );
    }
    ensure!(
        bool_value(&sampler, "coordinate_augmentation", true)?,
        "coordinate_augmentation=false is not implemented"
    );
    if sampler
        .get("coordinate_augmentation_inference")
        .is_some_and(|v| !v.is_null())
    {
        ensure!(
            bool_value(&sampler, "coordinate_augmentation_inference", true)?,
            "coordinate_augmentation_inference=false is not implemented"
        );
    }
    for key in [
        "alignment_reverse_diff",
        "compile_score",
        "mse_rotational_alignment",
        "synchronize_sigmas",
    ] {
        bool_value(&sampler, key, false)?;
    }
    // Random step scales, training noise parameters and synchronized training sigmas
    // do not affect the vendored reference's evaluation path.
    for key in [
        "sigma_min",
        "sigma_max",
        "sigma_data",
        "rho",
        "gamma_0",
        "gamma_min",
        "noise_scale",
        "step_scale",
        "num_sampling_steps",
        "coordinate_augmentation",
        "coordinate_augmentation_inference",
        "alignment_reverse_diff",
        "compile_score",
        "mse_rotational_alignment",
        "synchronize_sigmas",
        "P_mean",
        "P_std",
        "step_scale_random",
    ] {
        sampler.remove(key);
    }
    ensure!(
        sampler.is_empty(),
        "unsupported diffusion_process_args keys: {:?}",
        sampler.keys()
    );
    Ok(())
}
