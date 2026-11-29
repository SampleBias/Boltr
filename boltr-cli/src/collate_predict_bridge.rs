//! Collated [`boltr_io::FeatureBatch`] → `tch` tensors for [`boltr_backend_tch::Boltz2Model::predict_step`].
//!
//! Bridges preprocess output (`manifest.json` + `.npz` next to the input YAML) to structure/mmCIF writers.

use anyhow::{bail, Context, Result};
use boltr_backend_tch::{
    AtomEncoderBatchFeats, Boltz2Model, ContactFeatures, InputEmbedderFeats, MsaFeatures,
    PotentialBatchFeats, PredictStepFeats, PredictStepOutput, RelPosFeatures, SteeringParams,
    TemplateFeatures,
};
use boltr_io::{FeatureBatch, FeatureTensor, InferenceCollateResult};
use ndarray::{stack, ArrayD, Axis};
use tch::{Device, Kind, Tensor};

fn f32_to_tensor(a: &ArrayD<f32>, device: Device) -> Tensor {
    let shape: Vec<i64> = a.shape().iter().map(|&d| d as i64).collect();
    let data: Vec<f32> = a.iter().cloned().collect();
    Tensor::from_slice(&data).view(&*shape).to_device(device)
}

fn i64_to_tensor(a: &ArrayD<i64>, device: Device) -> Tensor {
    let shape: Vec<i64> = a.shape().iter().map(|&d| d as i64).collect();
    let data: Vec<i64> = a.iter().cloned().collect();
    Tensor::from_slice(&data).view(&*shape).to_device(device)
}

fn take_f32(batch: &FeatureBatch, key: &str, device: Device) -> Result<Tensor> {
    let ft = batch
        .tensors
        .get(key)
        .with_context(|| format!("missing tensor key {key}"))?;
    match ft {
        FeatureTensor::F32(a) => Ok(f32_to_tensor(a, device)),
        _ => bail!("key {key}: expected f32"),
    }
}

fn take_i64(batch: &FeatureBatch, key: &str, device: Device) -> Result<Tensor> {
    let ft = batch
        .tensors
        .get(key)
        .with_context(|| format!("missing tensor key {key}"))?;
    match ft {
        FeatureTensor::I64(a) => Ok(i64_to_tensor(a, device)),
        _ => bail!("key {key}: expected i64"),
    }
}

fn try_take_f32(batch: &FeatureBatch, key: &str, device: Device) -> Result<Option<Tensor>> {
    match batch.tensors.get(key) {
        None => Ok(None),
        Some(FeatureTensor::F32(a)) => Ok(Some(f32_to_tensor(a, device))),
        Some(_) => bail!("key {key}: expected f32"),
    }
}

fn try_take_i64(batch: &FeatureBatch, key: &str, device: Device) -> Result<Option<Tensor>> {
    match batch.tensors.get(key) {
        None => Ok(None),
        Some(FeatureTensor::I64(a)) => Ok(Some(i64_to_tensor(a, device))),
        Some(FeatureTensor::F32(a)) => {
            let i: ArrayD<i64> = a.mapv(|v| v as i64);
            Ok(Some(i64_to_tensor(&i, device)))
        }
        Some(_) => bail!("key {key}: expected i64"),
    }
}

/// MSA mask may be stored as int in some collates; backend expects float mask.
fn take_msa_mask(batch: &FeatureBatch, device: Device) -> Result<Tensor> {
    if let Some(a) = batch.get_f32("msa_mask") {
        return Ok(f32_to_tensor(a, device));
    }
    if let Some(a) = batch.get_i64("msa_mask") {
        let f: ArrayD<f32> = a.mapv(|v| v as f32);
        return Ok(f32_to_tensor(&f, device));
    }
    bail!("missing msa_mask")
}

fn excluded_f32_to_tensor(
    coll: &InferenceCollateResult,
    key: &str,
    device: Device,
) -> Result<Option<Tensor>> {
    let Some(values) = coll.excluded.get(key) else {
        return Ok(None);
    };
    let mut arrays = Vec::with_capacity(values.len());
    for value in values {
        match value {
            FeatureTensor::F32(a) => arrays.push(a.view()),
            _ => bail!("excluded key {key}: expected f32"),
        }
    }
    let stacked = stack(Axis(0), &arrays)
        .with_context(|| format!("stack excluded key {key} along batch axis"))?;
    Ok(Some(f32_to_tensor(&stacked, device)))
}

/// Boltz `token_to_rep_atom`: float one-hot `[B, N_tokens, N_atoms]` for `torch.bmm` onto atom coords.
fn take_token_to_rep_atom(
    batch: &FeatureBatch,
    n_tok: i64,
    n_atom: i64,
    device: Device,
) -> Result<Tensor> {
    let raw = match batch.tensors.get("token_to_rep_atom") {
        Some(FeatureTensor::F32(a)) => f32_to_tensor(a, device),
        Some(FeatureTensor::I64(a)) => i64_to_tensor(a, device).to_kind(Kind::Float),
        Some(_) => bail!("token_to_rep_atom: expected f32 or i64"),
        None => bail!("missing tensor key token_to_rep_atom"),
    };
    align_token_atom_onehot(raw, n_tok, n_atom, "token_to_rep_atom")
}

fn align_token_atom_onehot(t: Tensor, n_tok: i64, n_atom: i64, key: &str) -> Result<Tensor> {
    let t = if t.dim() == 2 { t.unsqueeze(0) } else { t };
    let dims = t.size();
    if dims.len() != 3 {
        bail!("{key}: expected rank-3 [B, N_tokens, N_atoms], got {dims:?}");
    }
    let mut out = t;
    if dims[1] != n_tok {
        if dims[1] > n_tok {
            out = out.narrow(1, 0, n_tok);
        } else {
            bail!(
                "{key}: token dim {} < token_pad_mask length {n_tok}",
                dims[1]
            );
        }
    }
    let d2 = out.size()[2];
    if d2 != n_atom {
        if d2 > n_atom {
            out = out.narrow(2, 0, n_atom);
        } else {
            bail!("{key}: atom dim {d2} < ref_pos atom count {n_atom}");
        }
    }
    Ok(out.to_kind(Kind::Float))
}

/// Boltz frame indices use the single inference ensemble and the collated token axis.
fn take_frames_idx(batch: &FeatureBatch, n_tok: i64, device: Device) -> Result<Tensor> {
    let b = match batch.get_f32("token_pad_mask") {
        Some(a) => a.shape()[0] as i64,
        None => bail!("missing token_pad_mask while reading frames_idx"),
    };
    let Some(a) = batch.get_i64("frames_idx") else {
        tracing::warn!(
            "collate missing frames_idx; using zeros (enable compute_frames on atom features)"
        );
        return Ok(Tensor::zeros(&[b, n_tok, 3], (Kind::Int64, device)));
    };
    normalize_frames_idx(i64_to_tensor(a, device), n_tok)
}

fn normalize_frames_idx(mut t: Tensor, n_tok: i64) -> Result<Tensor> {
    let dims = t.size();
    match dims.len() {
        3 => {}
        4 if dims[1] == 1 => {
            t = t.squeeze_dim(1);
        }
        _ => bail!("frames_idx: expected [B, N_tokens, 3] or [B, 1, N_tokens, 3], got {dims:?}"),
    }
    let dims = t.size();
    if dims[1] != n_tok {
        if dims[1] > n_tok {
            t = t.narrow(1, 0, n_tok);
        } else {
            bail!(
                "frames_idx: token dim {} < token_pad_mask length {n_tok}",
                dims[1]
            );
        }
    }
    let dims = t.size();
    if dims[2] != 3 {
        bail!("frames_idx: last dim {} != 3", dims[2]);
    }
    Ok(t.to_kind(Kind::Int64))
}

/// Squeeze a size-1 ensemble dim so collated templates are `[B, T, N, ...]`.
fn squeeze_template_ensemble(t: Tensor, expected_rank: usize, key: &str) -> Result<Tensor> {
    let dims = t.size();
    if dims.len() == expected_rank {
        return Ok(t);
    }
    if dims.len() == expected_rank + 1 && dims.get(1) == Some(&1) {
        return Ok(t.squeeze_dim(1));
    }
    bail!("{key}: expected rank {expected_rank} [B, T, N, ...], got {dims:?}")
}

fn align_template_token_dim(t: Tensor, token_axis: i64, n_tok: i64, key: &str) -> Result<Tensor> {
    let dims = t.size();
    let axis = token_axis as usize;
    if axis >= dims.len() {
        bail!("{key}: token axis {token_axis} out of range for {dims:?}");
    }
    let n = dims[axis];
    if n == n_tok {
        Ok(t)
    } else if n > n_tok {
        Ok(t.narrow(token_axis, 0, n_tok))
    } else {
        bail!("{key}: token dim {n} < token_pad_mask length {n_tok}")
    }
}

fn take_visibility_ids(batch: &FeatureBatch, device: Device) -> Result<Tensor> {
    if let Some(a) = batch.get_f32("visibility_ids") {
        return Ok(f32_to_tensor(a, device));
    }
    if let Some(a) = batch.get_i64("visibility_ids") {
        return Ok(i64_to_tensor(a, device).to_kind(Kind::Float));
    }
    bail!("missing tensor key visibility_ids")
}

/// Collated template block for TemplateV2 (`[B, T, N, ...]`).
struct OwnedTemplateTensors {
    template_restype: Tensor,
    template_frame_rot: Tensor,
    template_frame_t: Tensor,
    template_mask_frame: Tensor,
    template_cb: Tensor,
    template_ca: Tensor,
    template_mask_cb: Tensor,
    visibility_ids: Tensor,
    template_mask: Tensor,
    /// Per-template distance-restraint flag (`template_force`); used by inference potentials.
    template_force: Option<Tensor>,
    template_force_threshold: Option<Tensor>,
}

impl OwnedTemplateTensors {
    fn from_collate(batch: &FeatureBatch, n_tok: i64, device: Device) -> Result<Option<Self>> {
        if batch.tensors.get("template_restype").is_none() {
            tracing::debug!("collate missing template_restype; template pair bias will be omitted");
            return Ok(None);
        }
        let mask = batch
            .get_f32("template_mask")
            .context("missing f32 template_mask")?;
        let tokens = match mask.shape() {
            [batch_size, templates, tokens] | [batch_size, 1, templates, tokens]
                if *batch_size > 0 && *templates > 0 =>
            {
                *tokens
            }
            shape => bail!("invalid template_mask shape {shape:?}"),
        };
        anyhow::ensure!(
            tokens >= n_tok as usize,
            "template_mask is shorter than the token axis"
        );
        let has_force = match batch.tensors.get("template_force") {
            None => false,
            Some(FeatureTensor::F32(force)) => force.iter().any(|&f| f != 0.0),
            Some(_) => bail!("template_force must be f32"),
        };
        // Masked aggregation followed by ReLU and a bias-free projection yields zero.
        if !has_force && mask.iter().all(|&v| v == 0.0) {
            return Ok(None);
        }
        let restype = align_template_token_dim(
            squeeze_template_ensemble(
                take_f32(batch, "template_restype", device)?,
                4,
                "template_restype",
            )?,
            2,
            n_tok,
            "template_restype",
        )?;
        let frame_rot = align_template_token_dim(
            squeeze_template_ensemble(
                take_f32(batch, "template_frame_rot", device)?,
                5,
                "template_frame_rot",
            )?,
            2,
            n_tok,
            "template_frame_rot",
        )?;
        let frame_t = align_template_token_dim(
            squeeze_template_ensemble(
                take_f32(batch, "template_frame_t", device)?,
                4,
                "template_frame_t",
            )?,
            2,
            n_tok,
            "template_frame_t",
        )?;
        let mask_frame = align_template_token_dim(
            squeeze_template_ensemble(
                take_f32(batch, "template_mask_frame", device)?,
                3,
                "template_mask_frame",
            )?,
            2,
            n_tok,
            "template_mask_frame",
        )?;
        let cb = align_template_token_dim(
            squeeze_template_ensemble(take_f32(batch, "template_cb", device)?, 4, "template_cb")?,
            2,
            n_tok,
            "template_cb",
        )?;
        let ca = align_template_token_dim(
            squeeze_template_ensemble(take_f32(batch, "template_ca", device)?, 4, "template_ca")?,
            2,
            n_tok,
            "template_ca",
        )?;
        let mask_cb = align_template_token_dim(
            squeeze_template_ensemble(
                take_f32(batch, "template_mask_cb", device)?,
                3,
                "template_mask_cb",
            )?,
            2,
            n_tok,
            "template_mask_cb",
        )?;
        let visibility_ids = align_template_token_dim(
            squeeze_template_ensemble(take_visibility_ids(batch, device)?, 3, "visibility_ids")?,
            2,
            n_tok,
            "visibility_ids",
        )?;
        let template_mask = align_template_token_dim(
            squeeze_template_ensemble(
                take_f32(batch, "template_mask", device)?,
                3,
                "template_mask",
            )?,
            2,
            n_tok,
            "template_mask",
        )?;
        Ok(Some(Self {
            template_restype: restype,
            template_frame_rot: frame_rot,
            template_frame_t: frame_t,
            template_mask_frame: mask_frame,
            template_cb: cb,
            template_ca: ca,
            template_mask_cb: mask_cb,
            visibility_ids,
            template_mask,
            template_force: try_take_f32(batch, "template_force", device)?,
            template_force_threshold: try_take_f32(batch, "template_force_threshold", device)?,
        }))
    }

    fn as_feats(&self) -> TemplateFeatures<'_> {
        TemplateFeatures {
            template_restype: &self.template_restype,
            template_frame_rot: &self.template_frame_rot,
            template_frame_t: &self.template_frame_t,
            template_mask_frame: &self.template_mask_frame,
            template_cb: &self.template_cb,
            template_ca: &self.template_ca,
            template_mask_cb: &self.template_mask_cb,
            visibility_ids: &self.visibility_ids,
            template_mask: &self.template_mask,
        }
    }
}

/// Residue-constraint / contact tensors for [`PotentialBatchFeats`].
struct OwnedPotentialTensors {
    rdkit_bounds_index: Option<Tensor>,
    rdkit_lower_bounds: Option<Tensor>,
    rdkit_upper_bounds: Option<Tensor>,
    rdkit_bounds_bond_mask: Option<Tensor>,
    rdkit_bounds_angle_mask: Option<Tensor>,
    stereo_bond_index: Option<Tensor>,
    stereo_bond_orientations: Option<Tensor>,
    chiral_atom_index: Option<Tensor>,
    chiral_atom_orientations: Option<Tensor>,
    planar_bond_index: Option<Tensor>,
    symmetric_chain_index: Option<Tensor>,
    connected_chain_index: Option<Tensor>,
    connected_atom_index: Option<Tensor>,
    contact_pair_index: Option<Tensor>,
    contact_union_index: Option<Tensor>,
    contact_negation_mask: Option<Tensor>,
    contact_thresholds: Option<Tensor>,
}

impl OwnedPotentialTensors {
    fn from_collate(batch: &FeatureBatch, device: Device) -> Result<Self> {
        Ok(Self {
            rdkit_bounds_index: try_take_i64(batch, "rdkit_bounds_index", device)?,
            rdkit_lower_bounds: try_take_f32(batch, "rdkit_lower_bounds", device)?,
            rdkit_upper_bounds: try_take_f32(batch, "rdkit_upper_bounds", device)?,
            rdkit_bounds_bond_mask: try_take_i64(batch, "rdkit_bounds_bond_mask", device)?,
            rdkit_bounds_angle_mask: try_take_i64(batch, "rdkit_bounds_angle_mask", device)?,
            stereo_bond_index: try_take_i64(batch, "stereo_bond_index", device)?,
            stereo_bond_orientations: try_take_i64(batch, "stereo_bond_orientations", device)?,
            chiral_atom_index: try_take_i64(batch, "chiral_atom_index", device)?,
            chiral_atom_orientations: try_take_i64(batch, "chiral_atom_orientations", device)?,
            planar_bond_index: try_take_i64(batch, "planar_bond_index", device)?,
            symmetric_chain_index: try_take_i64(batch, "symmetric_chain_index", device)?,
            connected_chain_index: try_take_i64(batch, "connected_chain_index", device)?,
            connected_atom_index: try_take_i64(batch, "connected_atom_index", device)?,
            contact_pair_index: try_take_i64(batch, "contact_pair_index", device)?,
            contact_union_index: try_take_i64(batch, "contact_union_index", device)?,
            contact_negation_mask: try_take_i64(batch, "contact_negation_mask", device)?,
            contact_thresholds: try_take_f32(batch, "contact_thresholds", device)?,
        })
    }
}

/// Owned tensors for [`InputEmbedderFeats`] / [`PredictStepFeats`] (single batch, `B>=1`).
pub struct OwnedPredictTensors {
    ref_pos: Tensor,
    ref_charge: Tensor,
    ref_element: Tensor,
    atom_pad_mask: Tensor,
    ref_space_uid: Tensor,
    atom_to_token: Tensor,
    res_type: Tensor,
    profile: Tensor,
    deletion_mean: Tensor,
    profile_affinity: Option<Tensor>,
    deletion_mean_affinity: Option<Tensor>,
    asym_id: Tensor,
    residue_index: Tensor,
    entity_id: Tensor,
    token_index: Tensor,
    sym_id: Tensor,
    cyclic_period: Tensor,
    token_pad_mask: Tensor,
    mol_type: Tensor,
    msa: Tensor,
    msa_mask: Tensor,
    has_deletion: Tensor,
    deletion_value: Tensor,
    msa_paired: Tensor,
    token_bonds: Tensor,
    type_bonds: Option<Tensor>,
    contact_conditioning: Tensor,
    contact_threshold: Tensor,
    /// One-hot `[B, N_tokens, N_atoms]` float map (Boltz `token_to_rep_atom`); used by confidence/affinity `bmm`.
    token_to_rep_atom: Tensor,
    /// Cropped atom indices `[B, N_tokens, 3]` for local frames (N/CA/C or nucleic C1'/C3'/C4').
    frames_idx: Tensor,
    /// Atom-name one-hot (Boltz `ref_atom_name_chars`); required when checkpoint has `use_no_atom_char: false`.
    ref_atom_name_chars: Tensor,
    /// Optional; required when checkpoint enables `use_atom_backbone_feat`.
    atom_backbone_feat: Option<Tensor>,
    /// Token-level `modified` (int); used when checkpoint enables `use_residue_feats_atoms`.
    modified: Tensor,
    method_feature: Tensor,
    affinity_token_mask: Option<Tensor>,
    affinity_mw: Option<Tensor>,
    /// Dummy or real template block from the featurizer (`template_restype`, frames, masks).
    templates: Option<OwnedTemplateTensors>,
    /// Residue constraints / optional contact indices for inference potentials.
    potentials: OwnedPotentialTensors,
}

/// Center and rotate the native CCD conformers on the worker CPU before GPU transfer.
pub(super) fn native_reference_positions(batch: &FeatureBatch) -> Result<Tensor> {
    use boltr_backend_tch::boltz2::diffusion_geometry::{
        augment_reference_conformers, compute_random_augmentation,
    };
    let raw = take_f32(batch, "ref_pos", Device::Cpu)?;
    let uid = batch
        .get_i64("ref_space_uid")
        .context("missing ref_space_uid")?;
    let uid_tensor = i64_to_tensor(uid, Device::Cpu);
    let atom_mask = take_f32(batch, "atom_pad_mask", Device::Cpu)?;
    let resolved = take_f32(batch, "atom_resolved_mask", Device::Cpu)?;
    anyhow::ensure!(
        uid.ndim() == 2
            && uid_tensor.size() == resolved.size()
            && resolved.size() == atom_mask.size()
            && raw.size() == [uid.shape()[0] as i64, uid.shape()[1] as i64, 3],
        "invalid reference atom feature shapes"
    );
    let mut positions = Vec::with_capacity(uid.shape()[0]);
    for (b, row) in uid.outer_iter().enumerate() {
        let last = row
            .iter()
            .copied()
            .max()
            .context("empty reference atom input")?;
        anyhow::ensure!(
            last >= 0 && last < row.len() as i64 && row.iter().all(|&id| id >= 0),
            "invalid reference space IDs"
        );
        let b = b as i64;
        if last == 0 {
            positions.push(raw.get(b));
        } else {
            let (rotations, translations) =
                compute_random_augmentation(last + 1, Device::Cpu, Kind::Float);
            positions.push(augment_reference_conformers(
                &raw.get(b),
                &uid_tensor.get(b),
                &resolved.get(b),
                &atom_mask.get(b),
                &rotations,
                &translations,
            ));
        }
    }
    Ok(Tensor::stack(&positions, 0))
}

impl OwnedPredictTensors {
    pub fn from_collate(coll: &InferenceCollateResult, device: Device) -> Result<Self> {
        Self::with_ref_pos(coll, device, take_f32(&coll.batch, "ref_pos", device)?)
    }

    fn with_ref_pos(
        coll: &InferenceCollateResult,
        device: Device,
        ref_pos: Tensor,
    ) -> Result<Self> {
        let batch = &coll.batch;
        let ref_charge = take_f32(batch, "ref_charge", device)?;
        let ref_element = take_f32(batch, "ref_element", device)?;
        let atom_pad_mask = take_f32(batch, "atom_pad_mask", device)?;
        let ref_space_uid = take_i64(batch, "ref_space_uid", device)?;
        let res_type = take_f32(batch, "res_type", device)?;
        let profile = take_f32(batch, "profile", device)?;
        let deletion_mean = take_f32(batch, "deletion_mean", device)?;
        let profile_affinity = batch
            .get_f32("profile_affinity")
            .map(|a| f32_to_tensor(a, device));
        let deletion_mean_affinity = batch
            .get_f32("deletion_mean_affinity")
            .map(|a| f32_to_tensor(a, device));
        let asym_id = take_i64(batch, "asym_id", device)?;
        let residue_index = take_i64(batch, "residue_index", device)?;
        let entity_id = take_i64(batch, "entity_id", device)?;
        let token_index = take_i64(batch, "token_index", device)?;
        let sym_id = take_i64(batch, "sym_id", device)?;
        let cyclic_f = take_f32(batch, "cyclic_period", device)?;
        let cyclic_period = cyclic_f.to_kind(Kind::Int64);
        let token_pad_mask = take_f32(batch, "token_pad_mask", device)?;
        let n_tok = token_pad_mask.size()[1];
        let mut atom_to_token = take_f32(batch, "atom_to_token", device)?;
        let n_att = atom_to_token.size()[2];
        if n_att != n_tok {
            if n_att > n_tok {
                atom_to_token = atom_to_token.narrow(2, 0, n_tok);
            } else {
                bail!(
                    "atom_to_token last dim {n_att} < token_pad_mask token count {n_tok} (inconsistent preprocess collate)"
                );
            }
        }
        let mol_type = take_i64(batch, "mol_type", device)?;
        let msa = take_i64(batch, "msa", device)?;
        let msa_mask = take_msa_mask(batch, device)?;
        let has_deletion = take_i64(batch, "has_deletion", device)?;
        let deletion_value = take_f32(batch, "deletion_value", device)?;
        let msa_paired = take_i64(batch, "msa_paired", device)?;
        let token_bonds = take_f32(batch, "token_bonds", device)?;
        let type_bonds = batch
            .get_i64("type_bonds")
            .map(|a| i64_to_tensor(a, device));
        let contact_conditioning = take_f32(batch, "contact_conditioning", device)?;
        let contact_threshold = take_f32(batch, "contact_threshold", device)?;

        let n_atom = ref_pos.size()[1];
        let token_to_rep_atom = take_token_to_rep_atom(batch, n_tok, n_atom, device)?;
        let frames_idx = take_frames_idx(batch, n_tok, device)?;

        let ref_atom_name_chars = take_f32(batch, "ref_atom_name_chars", device)?;
        let atom_backbone_feat = batch
            .get_f32("atom_backbone_feat")
            .map(|a| f32_to_tensor(a, device));
        let modified = take_i64(batch, "modified", device)?;
        let affinity_token_mask = batch
            .get_f32("affinity_token_mask")
            .map(|a| f32_to_tensor(a, device));
        let affinity_mw = excluded_f32_to_tensor(coll, "affinity_mw", device)?.or_else(|| {
            batch
                .get_f32("affinity_mw")
                .map(|a| f32_to_tensor(a, device))
        });
        let templates = OwnedTemplateTensors::from_collate(batch, n_tok, device)?;
        let potentials = OwnedPotentialTensors::from_collate(batch, device)?;

        Ok(Self {
            ref_pos,
            ref_charge,
            ref_element,
            atom_pad_mask,
            ref_space_uid,
            atom_to_token,
            res_type,
            profile,
            deletion_mean,
            profile_affinity,
            deletion_mean_affinity,
            asym_id,
            residue_index,
            entity_id,
            token_index,
            sym_id,
            cyclic_period,
            token_pad_mask,
            mol_type,
            msa,
            msa_mask,
            has_deletion,
            deletion_value,
            msa_paired,
            token_bonds,
            type_bonds,
            contact_conditioning,
            contact_threshold,
            token_to_rep_atom,
            frames_idx,
            ref_atom_name_chars,
            atom_backbone_feat,
            modified,
            method_feature: take_i64(batch, "method_feature", device)?,
            affinity_token_mask,
            affinity_mw,
            templates,
            potentials,
        })
    }

    pub fn input_embedder_feats<'a>(
        &'a self,
        atom_encoder_batch: Option<&'a AtomEncoderBatchFeats<'a>>,
    ) -> InputEmbedderFeats<'a> {
        InputEmbedderFeats {
            token_conditioning: Some(boltr_backend_tch::TokenConditioningFeats {
                method: &self.method_feature,
                modified: &self.modified,
                cyclic_period: &self.cyclic_period,
                mol_type: &self.mol_type,
            }),
            ref_pos: &self.ref_pos,
            ref_charge: &self.ref_charge,
            ref_element: &self.ref_element,
            atom_pad_mask: &self.atom_pad_mask,
            ref_space_uid: &self.ref_space_uid,
            atom_to_token: &self.atom_to_token,
            res_type: &self.res_type,
            profile: &self.profile,
            deletion_mean: &self.deletion_mean,
            profile_affinity: self.profile_affinity.as_ref(),
            deletion_mean_affinity: self.deletion_mean_affinity.as_ref(),
            atom_encoder_batch,
        }
    }

    pub fn rel_pos_feats(&self) -> RelPosFeatures<'_> {
        RelPosFeatures {
            asym_id: &self.asym_id,
            residue_index: &self.residue_index,
            entity_id: &self.entity_id,
            token_index: &self.token_index,
            sym_id: &self.sym_id,
            cyclic_period: &self.cyclic_period,
        }
    }

    pub fn msa_feats(&self) -> MsaFeatures<'_> {
        MsaFeatures {
            msa: &self.msa,
            msa_mask: &self.msa_mask,
            has_deletion: &self.has_deletion,
            deletion_value: &self.deletion_value,
            msa_paired: &self.msa_paired,
            token_pad_mask: &self.token_pad_mask,
        }
    }

    pub fn contact_feats(&self) -> ContactFeatures<'_> {
        ContactFeatures {
            contact_conditioning: &self.contact_conditioning,
            contact_threshold: &self.contact_threshold,
        }
    }

    pub fn predict_step_feats<'a>(
        &'a self,
        atom_encoder_batch: Option<&'a AtomEncoderBatchFeats<'a>>,
    ) -> PredictStepFeats<'a> {
        PredictStepFeats {
            token_pad_mask: &self.token_pad_mask,
            asym_id: &self.asym_id,
            mol_type: &self.mol_type,
            token_to_rep_atom: &self.token_to_rep_atom,
            frames_idx: &self.frames_idx,
            ref_pos: &self.ref_pos,
            ref_charge: &self.ref_charge,
            ref_element: &self.ref_element,
            atom_pad_mask: &self.atom_pad_mask,
            ref_space_uid: &self.ref_space_uid,
            atom_to_token: &self.atom_to_token,
            atom_encoder_batch,
            affinity_token_mask: self.affinity_token_mask.as_ref(),
            affinity_mw: self.affinity_mw.as_ref(),
        }
    }

    pub fn template_feats(&self) -> Option<TemplateFeatures<'_>> {
        self.templates.as_ref().map(OwnedTemplateTensors::as_feats)
    }

    pub fn potential_batch_feats(&self) -> PotentialBatchFeats<'_> {
        let p = &self.potentials;
        let t = self.templates.as_ref();
        PotentialBatchFeats {
            atom_to_token: Some(&self.atom_to_token),
            asym_id: Some(&self.asym_id),
            atom_pad_mask: Some(&self.atom_pad_mask),
            ref_element: Some(&self.ref_element),
            token_index: Some(&self.token_index),
            token_to_rep_atom: Some(&self.token_to_rep_atom),
            symmetric_chain_index: p.symmetric_chain_index.as_ref(),
            connected_chain_index: p.connected_chain_index.as_ref(),
            connected_atom_index: p.connected_atom_index.as_ref(),
            rdkit_bounds_index: p.rdkit_bounds_index.as_ref(),
            rdkit_lower_bounds: p.rdkit_lower_bounds.as_ref(),
            rdkit_upper_bounds: p.rdkit_upper_bounds.as_ref(),
            rdkit_bounds_bond_mask: p.rdkit_bounds_bond_mask.as_ref(),
            rdkit_bounds_angle_mask: p.rdkit_bounds_angle_mask.as_ref(),
            stereo_bond_index: p.stereo_bond_index.as_ref(),
            stereo_bond_orientations: p.stereo_bond_orientations.as_ref(),
            chiral_atom_index: p.chiral_atom_index.as_ref(),
            chiral_atom_orientations: p.chiral_atom_orientations.as_ref(),
            planar_bond_index: p.planar_bond_index.as_ref(),
            template_mask_cb: t.map(|x| &x.template_mask_cb),
            template_force: t.and_then(|x| x.template_force.as_ref()),
            template_cb: t.map(|x| &x.template_cb),
            template_force_threshold: t.and_then(|x| x.template_force_threshold.as_ref()),
            contact_pair_index: p.contact_pair_index.as_ref(),
            contact_union_index: p.contact_union_index.as_ref(),
            contact_negation_mask: p.contact_negation_mask.as_ref(),
            contact_thresholds: p.contact_thresholds.as_ref(),
        }
    }

    #[cfg(test)]
    pub(crate) fn token_to_rep_atom(&self) -> &Tensor {
        &self.token_to_rep_atom
    }

    #[cfg(test)]
    pub(crate) fn frames_idx(&self) -> &Tensor {
        &self.frames_idx
    }

    #[cfg(test)]
    pub(crate) fn template_restype(&self) -> Option<&Tensor> {
        self.templates.as_ref().map(|t| &t.template_restype)
    }

    #[cfg(test)]
    pub(crate) fn rdkit_bounds_index(&self) -> Option<&Tensor> {
        self.potentials.rdkit_bounds_index.as_ref()
    }
}

/// Run the native featurizer's collated, unaugmented chemistry through structure prediction.
pub fn predict_step_from_native_features(
    model: &Boltz2Model,
    coll: &InferenceCollateResult,
    ref_pos: &Tensor,
    recycling_steps: Option<i64>,
    sampling_steps: Option<i64>,
    diffusion_samples: i64,
    max_parallel_samples: Option<i64>,
    use_potentials: bool,
) -> Result<PredictStepOutput> {
    let device = model.device();
    let owned = OwnedPredictTensors::with_ref_pos(coll, device, ref_pos.to_device(device))?;
    tch::no_grad(|| {
        let atom_encoder_batch = AtomEncoderBatchFeats {
            ref_atom_name_chars: Some(&owned.ref_atom_name_chars),
            atom_backbone_feat: owned.atom_backbone_feat.as_ref(),
            res_type: Some(&owned.res_type),
            modified: Some(&owned.modified),
            mol_type: Some(&owned.mol_type),
        };
        let emb = owned.input_embedder_feats(Some(&atom_encoder_batch));
        let s_inputs = model.forward_s_inputs_from_embedder(&emb, false);
        let rel = owned.rel_pos_feats();
        let msa = owned.msa_feats();
        let contact = owned.contact_feats();
        let feats = owned.predict_step_feats(Some(&atom_encoder_batch));
        if model.affinity_mw_correction() && feats.affinity_mw.is_none() {
            bail!(
                "affinity_mw_correction is enabled, but affinity_mw is missing from collated features"
            );
        }

        let type_bonds = if model.bond_type_feature() {
            owned.type_bonds.as_ref()
        } else {
            None
        };
        if use_potentials {
            tracing::info!(
                "preprocess predict bridge: --use-potentials enables FK steering and physical guidance"
            );
        }
        // Upstream Boltz2 uses the full sampler loop even when user potentials are not requested:
        // random augmentation runs every step and `alignment_reverse_diff` is honored from hparams.
        // `--use-potentials` turns on FK particle resampling + physical guidance (PoseBusters / chiral / …).
        let steering = Some(SteeringParams::from_use_potentials(use_potentials));
        let potential_feats = owned.potential_batch_feats();
        let tmpl = owned.template_feats();
        if model.use_templates() && !coll.batch.tensors.contains_key("template_restype") {
            bail!(
                "checkpoint enables templates, but collated features are missing template_restype (and sibling template_* tensors)"
            );
        }
        if !model.use_templates() && tmpl.is_some() {
            tracing::debug!(
                "collate has template tensors but the model has no template_module (use_templates=false); ignoring"
            );
        }

        model.predict_step(
            &s_inputs,
            &rel,
            Some(&owned.token_bonds),
            type_bonds,
            Some(&contact),
            recycling_steps,
            Some(&msa),
            tmpl.as_ref(),
            &feats,
            sampling_steps,
            diffusion_samples,
            steering,
            Some(&potential_feats),
            max_parallel_samples,
            Some(&emb),
            false,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use boltr_io::{
        collate_inference_batches, load_input, parse_manifest_path,
        trunk_smoke_feature_batch_from_inference_input,
    };
    use std::path::Path;

    fn load_input_smoke_collate() -> InferenceCollateResult {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../boltr-io/tests/fixtures/load_input_smoke");
        let manifest = parse_manifest_path(&dir.join("manifest.json")).expect("manifest");
        let input = load_input(&manifest.records[0], &dir, &dir, None, None, None, false)
            .expect("load_input");
        let fb = trunk_smoke_feature_batch_from_inference_input(&input, 4);
        collate_inference_batches(std::slice::from_ref(&fb), 0.0, 0, 0).expect("collate")
    }

    #[test]
    fn seeded_reference_conformers_repeat_exactly_before_cuda_transfer() {
        let mut batch = FeatureBatch::new();
        batch.insert_f32(
            "ref_pos",
            ndarray::array![[[0_f32, 0., 0.], [1., 0., 0.], [3., 4., 5.], [0., 0., 0.]]].into_dyn(),
        );
        batch.insert_i64(
            "ref_space_uid",
            ndarray::array![[0_i64, 0, 1, 0]].into_dyn(),
        );
        for key in ["atom_resolved_mask", "atom_pad_mask"] {
            batch.insert_f32(key, ndarray::array![[1_f32, 1., 1., 0.]].into_dyn());
        }
        tch::manual_seed(42);
        let first = native_reference_positions(&batch).unwrap();
        tch::manual_seed(42);
        let second = native_reference_positions(&batch).unwrap();
        let raw = take_f32(&batch, "ref_pos", Device::Cpu).unwrap();
        assert!(first.equal(&second));
        assert!(first.narrow(1, 2, 2).equal(&raw.narrow(1, 2, 2)));
        assert!(!first.narrow(1, 0, 2).equal(&raw.narrow(1, 0, 2)));
    }

    #[test]
    fn from_collate_uses_featurizer_token_to_rep_atom_not_zeros() {
        tch::maybe_init_cuda();
        let coll = load_input_smoke_collate();
        let owned = OwnedPredictTensors::from_collate(&coll, Device::Cpu).expect("from_collate");
        let ttra = owned.token_to_rep_atom();
        assert_eq!(
            ttra.dim(),
            3,
            "expected [B, N_tok, N_atom], got {:?}",
            ttra.size()
        );
        let sum = ttra.sum(Kind::Float).double_value(&[]);
        assert!(
            sum > 0.5,
            "token_to_rep_atom was all zeros (sum={sum}); representative atoms were not wired"
        );
        assert_eq!(ttra.kind(), Kind::Float);
    }

    #[test]
    fn from_collate_frames_idx_is_n_ca_c_for_ala() {
        tch::maybe_init_cuda();
        let coll = load_input_smoke_collate();
        let owned = OwnedPredictTensors::from_collate(&coll, Device::Cpu).expect("from_collate");
        let frames = owned.frames_idx();
        assert_eq!(frames.size().as_slice()[2], 3);
        // Single-token ALA: N=0, CA=1, C=2 in cropped atom numbering.
        let n = frames.int64_value(&[0, 0, 0]);
        let ca = frames.int64_value(&[0, 0, 1]);
        let c = frames.int64_value(&[0, 0, 2]);
        assert_eq!((n, ca, c), (0, 1, 2), "expected protein N-CA-C frame");
    }

    #[test]
    fn from_collate_skips_empty_templates_and_preserves_active_templates() {
        tch::maybe_init_cuda();
        let mut coll = load_input_smoke_collate();
        let owned = OwnedPredictTensors::from_collate(&coll, Device::Cpu).expect("from_collate");
        assert!(owned.template_feats().is_none());
        let Some(FeatureTensor::F32(mask)) = coll.batch.tensors.get_mut("template_mask") else {
            panic!("fixture needs a template mask")
        };
        *mask.iter_mut().next().unwrap() = 1.0;
        let owned = OwnedPredictTensors::from_collate(&coll, Device::Cpu).expect("from_collate");
        let restype = owned
            .template_restype()
            .expect("an active template row must be transferred");
        let dims = restype.size();
        assert_eq!(
            dims.len(),
            4,
            "expected [B, T, N, num_tokens], got {dims:?}"
        );
        assert_eq!(dims[0], 1, "batch");
        assert!(dims[1] >= 1, "at least one template slot");
        assert_eq!(dims[3], 33, "BOLTZ_NUM_TOKENS");
        assert!(owned.template_feats().is_some());
    }

    #[test]
    fn from_collate_loads_residue_constraint_keys_for_potentials() {
        tch::maybe_init_cuda();
        let coll = load_input_smoke_collate();
        let owned = OwnedPredictTensors::from_collate(&coll, Device::Cpu).expect("from_collate");
        let idx = owned
            .rdkit_bounds_index()
            .expect("smoke collate includes rdkit_bounds_index (empty when no constraints)");
        assert!(
            idx.dim() >= 2,
            "expected batched [B, 2, N_bounds], got {:?}",
            idx.size()
        );
        let feats = owned.potential_batch_feats();
        assert!(feats.atom_to_token.is_some());
        assert!(feats.token_to_rep_atom.is_some());
        assert!(feats.rdkit_bounds_index.is_some());
        assert!(feats.chiral_atom_index.is_some());
    }
}

#[cfg(test)]
mod replay;

#[cfg(test)]
mod input_parity;
