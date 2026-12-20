//! Full `predict_step` wiring and `predict_args` resolution for `boltr predict` (`--features tch`).
//!
//! This module implements the prediction pipeline:
//! 1. Resolve checkpoint + hyperparameters
//! 2. Build `Boltz2Model` from hparams on the requested device
//! 3. Load weights (safetensors)
//! 4. When `manifest.json` + preprocess `.npz` sit next to the input YAML: `load_input` → collate → `predict_step` → PDB/mmCIF
//! 5. Fail closed if native inference or geometry validation fails; never substitute a different engine.
//! 6. Export confidence and optional PAE with the selected sample's provenance.
//!
//! Reference: [boltz-reference/docs/prediction.md](../../../boltz-reference/docs/prediction.md)

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use boltr_backend_tch::{
    resolve_predict_args, Boltz2DiffusionArgs, Boltz2Hparams, Boltz2Model, Boltz2PredictArgs,
    InferencePrecision, PredictArgsCliOverrides, PredictStepOutput, RelPosFeatures, SteeringParams,
};
use boltr_io::config::BoltzInput;
use boltr_io::{
    canonical_yaml_parent, collate_single_inference_batch, copy_msa_a3m_to_output, load_input,
    parse_manifest_path, resolve_preprocess_load_dirs, AffinitySummary, InferenceEnsembleMode,
};
use ndarray::Array2;
use tch::{self, Device, Kind, Tensor};

use crate::OutputFormat;

/// Turn `diffusion.sample_atom_coords` into one `[x,y,z]` per atom for [`StructureV2Tables::apply_predicted_atom_coords`].
///
/// Boltz uses `[batch_or_multiplicity, N_atoms, 3]`. Some layouts may appear as `[N, 3]` or wrongly
/// transposed `[3, N]` (xyz major). Mis-reading `[3, N]` as `[N, 3]` assigns nonsense coordinates
/// (often degenerate / line-like in the viewer).
fn diffusion_sample_coords_to_xyz_vec(
    coord_tensor: &Tensor,
    sample_idx: i64,
) -> Result<Vec<[f32; 3]>> {
    let mut t = coord_tensor.shallow_clone();
    if t.dim() == 3 {
        let sz = t.size();
        if sz[2] != 3 {
            bail!(
                "sample_atom_coords: expected last dim 3 (xyz), got shape {:?}",
                sz
            );
        }
        if sz[0] > 1 {
            if sample_idx < 0 || sample_idx >= sz[0] {
                bail!(
                    "sample_atom_coords: sample index {sample_idx} outside batch/multiplicity {}",
                    sz[0]
                );
            }
            t = t.narrow(0, sample_idx, 1);
        }
        t = t.squeeze_dim(0);
    }
    if t.dim() != 2 {
        bail!(
            "sample_atom_coords: expected 2D [N,3] after batch trim, got dim {} shape {:?}",
            t.dim(),
            t.size()
        );
    }

    // Ensure [N, 3] (atoms × xyz). Standard is size[1] == 3.
    let sz = t.size();
    let t = if sz[1] == 3 {
        t
    } else if sz[0] == 3 && sz[1] != 3 {
        // [3, N_atoms] — transpose to [N, 3]
        t.transpose(0, 1)
    } else {
        bail!(
            "sample_atom_coords: cannot interpret as [N,3] or [3,N], got shape {:?}",
            sz
        );
    };

    let t = t.to_kind(Kind::Float).to_device(Device::Cpu).contiguous();
    let mut coords = vec![[0.0_f32; 3]; t.size()[0] as usize];
    t.f_copy_data(coords.as_flattened_mut(), t.numel())?;
    Ok(coords)
}

fn diffusion_sample_count(coord_tensor: &Tensor) -> i64 {
    if coord_tensor.dim() == 3 {
        coord_tensor.size().first().copied().unwrap_or(1).max(1)
    } else {
        1
    }
}

#[derive(Debug, Clone)]
struct SampleRanking {
    selected_sample: i64,
    ranking_metric: String,
    ranking_score: Option<f64>,
    confidence_available: bool,
}

#[derive(Debug, Clone)]
struct PredictBridgeSuccess {
    record_id: String,
    method_id: i32,
    ranking: SampleRanking,
    exported_model_count: usize,
    exported_sample_ids: Vec<i64>,
    source_note: String,
}

fn tensor_scalar_at(t: &Tensor, idx: i64) -> Option<f64> {
    let t = t
        .to_kind(Kind::Float)
        .to_device(tch::Device::Cpu)
        .reshape(&[-1]);
    let n = t.size().first().copied().unwrap_or(0);
    if idx < 0 || idx >= n {
        return None;
    }
    Some(t.double_value(&[idx]))
}

fn confidence_matrix_2d_for_sample(
    tensor: &Tensor,
    sample_idx: i64,
    label: &str,
) -> Result<Array2<f32>> {
    let matrix = match tensor.dim() {
        2 => {
            if sample_idx != 0 {
                bail!(
                    "{label} tensor is 2D but sample_idx={sample_idx} (expected 0 for single-sample output)"
                );
            }
            tensor.shallow_clone()
        }
        3 => {
            let batch = tensor.size()[0];
            if sample_idx < 0 || sample_idx >= batch {
                bail!("{label} sample index {sample_idx} out of range for batch size {batch}");
            }
            tensor.narrow(0, sample_idx, 1).squeeze_dim(0)
        }
        d => bail!("unexpected {label} tensor rank {d} (expected 2 or 3)"),
    };
    let matrix = matrix
        .to_kind(Kind::Float)
        .to_device(Device::Cpu)
        .contiguous();
    let shape = matrix.size();
    if shape.len() != 2 {
        bail!(
            "{label} matrix must be rank 2 after sample selection, got {:?}",
            shape
        );
    }
    let n0 = shape[0] as usize;
    let n1 = shape[1] as usize;
    let mut data = vec![0f32; n0 * n1];
    matrix.copy_data(&mut data, n0 * n1);
    Array2::from_shape_vec((n0, n1), data).map_err(|e| anyhow!("{label} matrix shape: {e}"))
}

/// Expected-value PAE matrix `[N, N]` (Å) for one diffusion sample index.
fn confidence_pae_matrix_for_sample(pae: &Tensor, sample_idx: i64) -> Result<Array2<f32>> {
    confidence_matrix_2d_for_sample(pae, sample_idx, "PAE")
}

/// Expected-value PDE matrix `[N, N]` (Å) for one diffusion sample index.
fn confidence_pde_matrix_for_sample(pde: &Tensor, sample_idx: i64) -> Result<Array2<f32>> {
    confidence_matrix_2d_for_sample(pde, sample_idx, "PDE")
}

fn confidence_plddt_vec_for_sample(plddt: &Tensor, sample_idx: i64) -> Result<Vec<f32>> {
    let row = match plddt.dim() {
        1 => {
            if sample_idx != 0 {
                bail!(
                    "pLDDT tensor is 1D but sample_idx={sample_idx} (expected 0 for single-sample output)"
                );
            }
            plddt.shallow_clone()
        }
        2 => {
            let batch = plddt.size()[0];
            if sample_idx < 0 || sample_idx >= batch {
                bail!("pLDDT sample index {sample_idx} out of range for batch size {batch}");
            }
            plddt.select(0, sample_idx)
        }
        d => bail!("unexpected pLDDT tensor rank {d} (expected 1 or 2)"),
    };
    let row = row.to_kind(Kind::Float).to_device(Device::Cpu).contiguous();
    let len = row.numel();
    let mut out = vec![0.0_f32; len];
    row.f_copy_data(&mut out, len)?;
    Ok(out)
}

fn build_confidence_json(
    conf: &boltr_backend_tch::boltz2::ConfidenceOutput,
    ranking: &SampleRanking,
    model_rank: usize,
) -> serde_json::Value {
    let sample = ranking.selected_sample;
    let mut chains_ptm = serde_json::Map::new();
    let mut pair_chains_iptm = serde_json::Map::new();
    for (&chain1, partners) in &conf.pair_chains_iptm {
        let mut inner = serde_json::Map::new();
        for (&chain2, tensor) in partners {
            let val = tensor_scalar_at(tensor, sample);
            if chain1 == chain2 {
                chains_ptm.insert(chain1.to_string(), serde_json::json!(val));
            }
            inner.insert(chain2.to_string(), serde_json::json!(val));
        }
        pair_chains_iptm.insert(chain1.to_string(), serde_json::Value::Object(inner));
    }
    serde_json::json!({
        "engine": "native",
        "source_sample_id": sample,
        "model_rank": model_rank,
        "confidence_score": ranking.ranking_score,
        "ptm": tensor_scalar_at(&conf.ptm, sample),
        "iptm": tensor_scalar_at(&conf.iptm, sample),
        "ligand_iptm": tensor_scalar_at(&conf.ligand_iptm, sample),
        "protein_iptm": tensor_scalar_at(&conf.protein_iptm, sample),
        "complex_plddt": tensor_scalar_at(&conf.complex_plddt, sample),
        "complex_iplddt": tensor_scalar_at(&conf.complex_iplddt, sample),
        "complex_pde": tensor_scalar_at(&conf.complex_pde, sample),
        "complex_ipde": tensor_scalar_at(&conf.complex_ipde, sample),
        "chains_ptm": chains_ptm,
        "pair_chains_iptm": pair_chains_iptm,
    })
}

/// Write `pae_{record_id}_model_{rank}.npz` when `--write-full-pae` is set.
fn maybe_write_full_pae_npz(
    out_dir: &Path,
    record_id: &str,
    model_rank: usize,
    out: &PredictStepOutput,
    ranking: &SampleRanking,
    write_full_pae: bool,
) -> Result<()> {
    if !write_full_pae {
        return Ok(());
    }
    let conf = out
        .confidence
        .as_ref()
        .ok_or_else(|| anyhow!("--write-full-pae requested but confidence output is missing"))?;
    let pae = confidence_pae_matrix_for_sample(&conf.pae, ranking.selected_sample)
        .context("extract PAE matrix from confidence head")?;
    let path = boltr_io::write_pae_npz_path(out_dir, record_id, model_rank, pae.view())
        .context("write PAE npz")?;
    tracing::info!(
        path = %path.display(),
        tokens = pae.nrows(),
        model_rank,
        sample = ranking.selected_sample,
        "wrote full PAE matrix"
    );
    Ok(())
}

/// Write `pde_{record_id}_model_{rank}.npz` when `--write-full-pde` is set.
fn maybe_write_full_pde_npz(
    out_dir: &Path,
    record_id: &str,
    model_rank: usize,
    out: &PredictStepOutput,
    ranking: &SampleRanking,
    write_full_pde: bool,
) -> Result<()> {
    if !write_full_pde {
        return Ok(());
    }
    let conf = out
        .confidence
        .as_ref()
        .ok_or_else(|| anyhow!("--write-full-pde requested but confidence output is missing"))?;
    let pde = confidence_pde_matrix_for_sample(&conf.pde, ranking.selected_sample)
        .context("extract PDE matrix from confidence head")?;
    let path = boltr_io::write_pde_npz_path(out_dir, record_id, model_rank, pde.view())
        .context("write PDE npz")?;
    tracing::info!(
        path = %path.display(),
        tokens = pde.nrows(),
        model_rank,
        sample = ranking.selected_sample,
        "wrote full PDE matrix"
    );
    Ok(())
}

/// Pinned reference rule: use pTM when the entire ipTM vector is effectively zero.
fn reference_confidence_scores(
    plddt: &Tensor,
    iptm: &Tensor,
    ptm: &Tensor,
    count: i64,
) -> Option<Tensor> {
    if [plddt, iptm, ptm].iter().any(|t| t.numel() as i64 != count) {
        return None;
    }
    let flatten = |t: &Tensor| t.to_device(Device::Cpu).to_kind(Kind::Float).reshape(&[-1]);
    let iptm = flatten(iptm);
    let tm = if iptm.allclose(&Tensor::zeros_like(&iptm), 1e-5, 1e-8, false) {
        flatten(ptm)
    } else {
        iptm
    };
    Some((flatten(plddt) * 4.0 + tm) / 5.0)
}

fn sample_rankings(
    out: &boltr_backend_tch::PredictStepOutput,
    confidence_ranking_enabled: bool,
) -> Vec<SampleRanking> {
    let sample_count = diffusion_sample_count(&out.diffusion.sample_atom_coords);
    let Some(conf) = out
        .confidence
        .as_ref()
        .filter(|_| confidence_ranking_enabled)
    else {
        return (0..sample_count)
            .map(|i| SampleRanking {
                selected_sample: i,
                ranking_metric: if i == 0 {
                    "sample0_no_confidence".to_string()
                } else {
                    "sample_no_confidence".to_string()
                },
                ranking_score: None,
                confidence_available: false,
            })
            .collect();
    };
    let scores =
        reference_confidence_scores(&conf.complex_plddt, &conf.iptm, &conf.ptm, sample_count)
            .map(|scores| ("confidence_score", scores));
    let Some((metric, scores)) = scores else {
        return (0..sample_count)
            .map(|i| SampleRanking {
                selected_sample: i,
                ranking_metric: if i == 0 {
                    "sample0_confidence_unrankable".to_string()
                } else {
                    "confidence_unrankable".to_string()
                },
                ranking_score: None,
                confidence_available: true,
            })
            .collect();
    };
    rank_scores(metric, (0..sample_count).map(|i| scores.double_value(&[i])))
}

fn rank_scores(metric: &str, scores: impl Iterator<Item = f64>) -> Vec<SampleRanking> {
    let mut ranked: Vec<_> = scores
        .enumerate()
        .map(|(i, score)| SampleRanking {
            selected_sample: i as i64,
            ranking_metric: if score.is_finite() {
                metric
            } else {
                "confidence_unrankable"
            }
            .to_owned(),
            ranking_score: score.is_finite().then_some(score),
            confidence_available: true,
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.ranking_score
            .partial_cmp(&a.ranking_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.selected_sample.cmp(&b.selected_sample))
    });
    ranked
}

fn is_likely_cuda_oom(err_msg: &str) -> bool {
    let l = err_msg.to_lowercase();
    l.contains("out of memory")
        || l.contains("cuda out of memory")
        || (l.contains("cuda") && l.contains("alloc") && l.contains("fail"))
}

fn crop_map_from_feature_batch(fb: &boltr_io::FeatureBatch) -> Result<Vec<i64>> {
    let arr = fb
        .get_i64("crop_to_all_atom_map")
        .context("feature batch missing crop_to_all_atom_map")?;
    Ok(arr.iter().copied().collect())
}

fn crop_to_structure_atom_indices(
    structure: &boltr_io::StructureV2Tables,
    crop_to_all_atom_map: &[i64],
) -> Result<Vec<usize>> {
    let mut all_to_structure = Vec::new();
    for chain in &structure.chains {
        let start = usize::try_from(chain.atom_idx)
            .with_context(|| format!("negative chain atom_idx {}", chain.atom_idx))?;
        let count = usize::try_from(chain.atom_num)
            .with_context(|| format!("negative chain atom_num {}", chain.atom_num))?;
        for i in 0..count {
            let atom_idx = start + i;
            if atom_idx < structure.atoms.len() {
                all_to_structure.push(atom_idx);
            }
        }
    }
    if all_to_structure.is_empty() && !structure.atoms.is_empty() {
        all_to_structure.extend(0..structure.atoms.len());
    }

    let mut mapped = Vec::with_capacity(crop_to_all_atom_map.len());
    for &all_idx in crop_to_all_atom_map {
        let u = usize::try_from(all_idx)
            .with_context(|| format!("negative crop_to_all_atom_map entry {all_idx}"))?;
        let atom_idx = all_to_structure.get(u).copied().with_context(|| {
            format!(
                "crop_to_all_atom_map entry {u} outside all-atom map length {}",
                all_to_structure.len()
            )
        })?;
        mapped.push(atom_idx);
    }
    Ok(mapped)
}

fn apply_mapped_predicted_coords(
    structure: &mut boltr_io::StructureV2Tables,
    xyz: &[[f32; 3]],
    crop_atom_indices: &[usize],
) -> Result<usize> {
    if xyz.len() < crop_atom_indices.len() {
        bail!(
            "diffusion returned {} coordinates, but crop mapping needs {} real atom coordinates",
            xyz.len(),
            crop_atom_indices.len()
        );
    }
    structure.apply_predicted_atom_coords_by_atom_indices(
        &xyz[..crop_atom_indices.len()],
        crop_atom_indices,
    );
    Ok(crop_atom_indices.len())
}

fn coord_stats_json(xyz: &[[f32; 3]]) -> serde_json::Value {
    let mut finite = 0_usize;
    let mut non_finite = 0_usize;
    let mut near_zero_atoms = 0_usize;
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for c in xyz {
        if c.iter().all(|v| v.abs() <= 1e-12) {
            near_zero_atoms += 1;
        }
        for axis in 0..3 {
            let v = c[axis];
            if v.is_finite() {
                finite += 1;
                min[axis] = min[axis].min(v);
                max[axis] = max[axis].max(v);
            } else {
                non_finite += 1;
            }
        }
    }
    serde_json::json!({
        "atom_count": xyz.len(),
        "finite_scalar_count": finite,
        "non_finite_scalar_count": non_finite,
        "near_zero_atom_count": near_zero_atoms,
        "min_xyz": if finite == 0 { serde_json::Value::Null } else { serde_json::json!(min) },
        "max_xyz": if finite == 0 { serde_json::Value::Null } else { serde_json::json!(max) },
    })
}

/// Export policy for geometry QC validation (`--qc-policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QcPolicy {
    /// Non-destructive default: reject non-finite/catastrophic coordinates, export unmodified
    /// native diffusion coordinates (matching confidence provenance) with full QC diagnostics.
    #[default]
    Advisory,
    /// Attempt conservative relaxation on failing finite samples and export even if a minor
    /// warning remains (rejecting only non-finite/catastrophic coordinates).
    Relax,
    /// Hard-gate legacy mode: relax failing samples, discard any still failing QC, and abort if
    /// zero samples pass.
    Strict,
}

impl QcPolicy {
    pub fn from_cli_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "advisory" | "warn" => Ok(Self::Advisory),
            "relax" => Ok(Self::Relax),
            "strict" => Ok(Self::Strict),
            other => {
                bail!("unsupported qc-policy {other:?}; expected one of: advisory, relax, strict")
            }
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Advisory => "advisory",
            Self::Relax => "relax",
            Self::Strict => "strict",
        }
    }
}

struct QcCandidate {
    structure: boltr_io::StructureV2Tables,
    report: boltr_io::QcReport,
    relaxation_max_displacement: f32,
}

impl QcCandidate {
    #[cfg(test)]
    fn evaluate(structure: boltr_io::StructureV2Tables, model_filename: &str) -> Self {
        Self::evaluate_sample(structure, model_filename, None, QcPolicy::Strict).unwrap()
    }

    fn evaluate_sample(
        structure: boltr_io::StructureV2Tables,
        model_filename: &str,
        raw_pdb: Option<&Path>,
        qc_policy: QcPolicy,
    ) -> Result<Self> {
        let thresholds = boltr_io::QcThresholds::default();
        let mut report =
            boltr_io::validate_structure_qc(&structure, model_filename, thresholds, false, false);
        if let Some(path) = raw_pdb {
            let plddt = structure
                .atoms
                .iter()
                .map(|atom| atom.plddt)
                .collect::<Vec<_>>();
            std::fs::write(
                path,
                boltr_io::structure_v2_to_pdb(&structure, Some(&plddt)),
            )
            .with_context(|| format!("write raw sample {}", path.display()))?;
            report.model_filename = path
                .file_name()
                .context("raw PDB filename")?
                .to_string_lossy()
                .into_owned();
            std::fs::write(
                path.with_extension("qc.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            report.model_filename = model_filename.to_owned();
        }
        let mut candidate = Self {
            structure,
            report,
            relaxation_max_displacement: 0.0,
        };
        if qc_policy != QcPolicy::Advisory
            && !candidate.report.passed
            && candidate.report.coordinate_error.is_none()
        {
            let mut relaxed = candidate.structure.clone();
            let outcome = boltr_io::relax_structure(&mut relaxed, thresholds);
            if outcome.attempted {
                candidate.relaxation_max_displacement = outcome.max_displacement;
                candidate.report = boltr_io::validate_structure_qc(
                    &relaxed,
                    model_filename,
                    thresholds,
                    true,
                    false,
                );
                if candidate.report.passed {
                    candidate.report.relaxation_fixed = true;
                    candidate.structure = relaxed;
                }
            }
        }
        Ok(candidate)
    }

    /// Whether this candidate is accepted for export under `qc_policy`.
    /// Catastrophic coordinate errors (NaN / Inf / all-zero) are ALWAYS rejected.
    fn accepted_under(&self, qc_policy: QcPolicy) -> bool {
        if self.report.coordinate_error.is_some() {
            return false;
        }
        match qc_policy {
            QcPolicy::Advisory | QcPolicy::Relax => true,
            QcPolicy::Strict => self.report.passed,
        }
    }
}

fn apply_sample_plddt(
    structure: &mut boltr_io::StructureV2Tables,
    tokens: &[boltr_io::TokenData],
    plddt: &Tensor,
    sample: i64,
) -> Result<()> {
    let values = plddt
        .f_select(0, sample)?
        .to_device(Device::Cpu)
        .to_kind(Kind::Float)
        .contiguous();
    anyhow::ensure!(
        values.numel() == tokens.len(),
        "token confidence shape does not match exported structure"
    );
    let mut scores = vec![0.0_f32; tokens.len()];
    values.f_copy_data(&mut scores, tokens.len())?;
    for (token, score) in tokens.iter().zip(scores) {
        anyhow::ensure!(score.is_finite(), "nonfinite pLDDT for exported sample");
        let start = usize::try_from(token.atom_idx)?;
        let end = start
            .checked_add(usize::try_from(token.atom_num)?)
            .context("invalid token atom range")?;
        for atom in structure
            .atoms
            .get_mut(start..end)
            .context("token atoms outside exported structure")?
        {
            atom.plddt = score;
        }
    }
    Ok(())
}

fn first_failed_geometry_json(report: &boltr_io::QcReport) -> serde_json::Value {
    serde_json::json!({
        "backbone_bond_distances": report.backbone_bond_distances
            .iter()
            .filter(|m| !m.passed)
            .take(8)
            .collect::<Vec<_>>(),
        "peptide_bond_distances": report.peptide_bond_distances
            .iter()
            .filter(|m| !m.passed)
            .take(8)
            .collect::<Vec<_>>(),
        "ca_ca_distances": report.ca_ca_distances
            .iter()
            .filter(|m| !m.passed)
            .take(8)
            .collect::<Vec<_>>(),
        "omega_torsions": report.omega_torsions
            .iter()
            .filter(|m| !m.passed)
            .take(8)
            .collect::<Vec<_>>(),
    })
}

#[allow(clippy::too_many_arguments)]
fn export_ranked_samples(
    out_dir: &Path,
    record_id: &str,
    output_format: OutputFormat,
    base_structure: &boltr_io::StructureV2Tables,
    tokens: &[boltr_io::TokenData],
    crop_atom_indices: &[usize],
    crop_to_all_atom_map_len: usize,
    n_featurized: usize,
    n_atoms_struct: usize,
    out: &PredictStepOutput,
    confidence_ranking_enabled: bool,
    write_full_pae: bool,
    write_full_pde: bool,
    capture_raw: bool,
    qc_policy: QcPolicy,
) -> Result<(SampleRanking, usize, Vec<i64>)> {
    let rankings = sample_rankings(out, confidence_ranking_enabled);
    if rankings.is_empty()
        || rankings
            .iter()
            .any(|r| !r.confidence_available || r.ranking_score.is_none())
    {
        bail!("native prediction requires finite, shape-matched confidence scores for ranking");
    }
    let raw_shape = out.diffusion.sample_atom_coords.size();
    let debug_dir = out_dir.join(record_id);
    if capture_raw {
        std::fs::create_dir_all(debug_dir.join("diagnostics/raw"))?;
    }

    let default_model_filename = structure_primary_path(out_dir, record_id, 0, output_format)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("prediction_model_0.cif")
        .to_string();

    let mut accepted: Vec<(SampleRanking, QcCandidate)> = Vec::new();
    let mut sample_summaries = Vec::new();

    for ranking in rankings {
        let xyz = diffusion_sample_coords_to_xyz_vec(
            &out.diffusion.sample_atom_coords,
            ranking.selected_sample,
        )
        .map_err(|e| anyhow!("diffusion coords → xyz: {e}"))?;
        let n_from_model = xyz.len();
        if n_from_model < crop_atom_indices.len() {
            tracing::warn!(
                n_from_model,
                n_crop_map = crop_atom_indices.len(),
                raw_shape = ?raw_shape,
                sample = ranking.selected_sample,
                "diffusion returned fewer coords than crop map real atoms"
            );
        }
        if n_from_model > crop_atom_indices.len() {
            tracing::debug!(
                n_from_model,
                n_crop_map = crop_atom_indices.len(),
                sample = ranking.selected_sample,
                "diffusion atom dim exceeds crop map real atoms (expected padding)"
            );
        }

        let mut candidate = base_structure.clone();
        let applied = apply_mapped_predicted_coords(&mut candidate, &xyz, crop_atom_indices)?;
        let raw_path = capture_raw.then(|| {
            PathBuf::from(format!(
                "diagnostics/raw/sample_{}.pdb",
                ranking.selected_sample
            ))
        });
        let mut raw_plddt_error = None;
        if capture_raw {
            let conf = out
                .confidence
                .as_ref()
                .context("missing confidence for raw sample")?;
            if let Err(e) =
                apply_sample_plddt(&mut candidate, tokens, &conf.plddt, ranking.selected_sample)
            {
                raw_plddt_error = Some(e.to_string());
                for atom in &mut candidate.atoms {
                    atom.plddt = 0.0;
                }
            }
        }
        let candidate = QcCandidate::evaluate_sample(
            candidate,
            &default_model_filename,
            raw_path.as_ref().map(|p| debug_dir.join(p)).as_deref(),
            qc_policy,
        )?;
        let qc_report = &candidate.report;
        let passed_qc = qc_report.passed;
        let accepted_sample = candidate.accepted_under(qc_policy);
        let assigned_rank = accepted_sample.then_some(accepted.len());
        if accepted_sample && !passed_qc {
            tracing::warn!(
                sample = ranking.selected_sample,
                qc_policy = qc_policy.as_str(),
                reasons = ?qc_report.fail_reasons,
                "exporting finite structure with geometry QC warning under non-destructive policy"
            );
        }
        sample_summaries.push(serde_json::json!({
            "sample": ranking.selected_sample,
            "exported_model_rank": assigned_rank,
            "ranking_metric": &ranking.ranking_metric,
            "ranking_score": ranking.ranking_score,
            "confidence_available": ranking.confidence_available,
            "applied_atom_count": applied,
            "coord_stats": coord_stats_json(&xyz),
            "raw_pdb": &raw_path,
            "raw_plddt_error": raw_plddt_error,
            "raw_qc_json": raw_path.as_ref().map(|p| p.with_extension("qc.json")),
            "qc_policy": qc_policy.as_str(),
            "coordinate_provenance": if qc_report.relaxation_fixed {
                "qc_relaxed"
            } else {
                "native_unrelaxed"
            },
            "qc_passed_before_relax": passed_qc && !qc_report.relaxation_fixed,
            "relaxation_attempted": qc_report.relaxation_attempted,
            "relaxation_max_displacement_angstrom": candidate.relaxation_max_displacement,
            "qc_passed_after_relax": passed_qc,
            "exported_with_qc_warning": accepted_sample && !passed_qc,
            "fail_reasons": &qc_report.fail_reasons,
            "steric_clashes": qc_report.steric_clashes.len(),
            "first_failed_geometry": first_failed_geometry_json(qc_report),
        }));
        if accepted_sample {
            accepted.push((ranking, candidate));
        }
    }

    std::fs::create_dir_all(&debug_dir)
        .with_context(|| format!("mkdir {}", debug_dir.display()))?;
    let selected_sample = accepted.first().map(|(r, _)| r.selected_sample);
    let exported_sample_ids: Vec<i64> = accepted.iter().map(|(r, _)| r.selected_sample).collect();
    let debug_json = serde_json::json!({
        "record_id": record_id,
        "raw_sample_atom_coords_shape": raw_shape,
        "selected_sample_after_qc": selected_sample,
        "exported_model_count": accepted.len(),
        "exported_sample_ids": &exported_sample_ids,
        "n_featurized": n_featurized,
        "n_atoms_struct": n_atoms_struct,
        "crop_to_all_atom_map_len": crop_to_all_atom_map_len,
        "mapped_atom_count": crop_atom_indices.len(),
        "samples": sample_summaries,
    });
    let debug_path = debug_dir.join(format!("{record_id}_native_predict_debug.json"));
    std::fs::write(&debug_path, serde_json::to_vec_pretty(&debug_json)?)
        .with_context(|| format!("write {}", debug_path.display()))?;

    if accepted.is_empty() {
        bail!(
            "all native samples failed geometry QC; see native_predict_debug.json (no fallback prediction was substituted)"
        );
    }

    let exported_count = accepted.len();
    let mut top_ranking = None;
    for (model_rank, (ranking, mut candidate)) in accepted.into_iter().enumerate() {
        candidate.report.model_filename =
            structure_primary_path(out_dir, record_id, model_rank, output_format)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&default_model_filename)
                .to_string();
        if let Some(conf) = out.confidence.as_ref() {
            let sample = ranking.selected_sample;
            apply_sample_plddt(&mut candidate.structure, tokens, &conf.plddt, sample)?;
            let confidence = build_confidence_json(conf, &ranking, model_rank);
            std::fs::write(
                debug_dir.join(boltr_io::confidence_json_filename(record_id, model_rank)),
                serde_json::to_vec_pretty(&confidence)?,
            )?;
            let plddt_vec = confidence_plddt_vec_for_sample(&conf.plddt, sample)?;
            boltr_io::write_plddt_npz_path(out_dir, record_id, model_rank, &plddt_vec)
                .context("write pLDDT npz")?;
        }
        write_structure_file_with_policy(
            out_dir,
            record_id,
            model_rank,
            output_format,
            &candidate,
            qc_policy,
        )?;
        maybe_write_full_pae_npz(
            out_dir,
            record_id,
            model_rank,
            out,
            &ranking,
            write_full_pae,
        )?;
        maybe_write_full_pde_npz(
            out_dir,
            record_id,
            model_rank,
            out,
            &ranking,
            write_full_pde,
        )?;
        if top_ranking.is_none() {
            top_ranking = Some(ranking);
        }
    }

    Ok((
        top_ranking.expect("accepted non-empty"),
        exported_count,
        exported_sample_ids,
    ))
}

/// When `manifest.json` + preprocess `.npz` live next to the input YAML, run collate → `predict_step` → structure writer.
#[allow(clippy::too_many_arguments)]
fn try_predict_from_preprocess(
    input_path: &Path,
    out_dir: &Path,
    output_format: OutputFormat,
    model: &Boltz2Model,
    resolved: &Boltz2PredictArgs,
    affinity: bool,
    use_potentials: bool,
    extra_mols_dir: Option<&Path>,
    constraints_dir: Option<&Path>,
    preprocess_auto_extras: bool,
    ensemble_mode: InferenceEnsembleMode,
    device_requested: Option<&str>,
    confidence_ranking_enabled: bool,
    write_full_pae: bool,
    write_full_pde: bool,
    max_msa_seqs: usize,
    method: Option<&str>,
    seed: Option<i64>,
    qc_policy: QcPolicy,
) -> Result<Option<PredictBridgeSuccess>> {
    let preprocess_dir = match canonical_yaml_parent(input_path) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(error = %e, "preprocess bridge: could not resolve YAML directory");
            return Ok(None);
        }
    };
    let manifest_path = preprocess_dir.join("manifest.json");
    if !manifest_path.is_file() {
        return Ok(None);
    }

    let manifest = parse_manifest_path(&manifest_path)?;
    let bound_id = boltr_io::verified_bundle_record_id_with_msa_limit(
        input_path,
        &preprocess_dir,
        Some(max_msa_seqs),
    )?;
    let record = manifest
        .records
        .iter()
        .find(|record| record.id == bound_id)
        .context("manifest.json has no matching input record")?;
    let has_yaml_templates = record
        .templates
        .as_ref()
        .map(|templates| !templates.is_empty())
        .unwrap_or(false);
    if has_yaml_templates && !model.use_templates() {
        bail!("input requests templates but checkpoint use_templates=false");
    } else if has_yaml_templates {
        tracing::info!(
            record_id = %record.id,
            "applying template pair bias from preprocess features"
        );
    }

    // Structure diffusion always reads the flat `{record_id}.npz` bundle. Treat a
    // manifest without that file as an incomplete preprocess result instead of
    // falling through to zero-coordinate reference export.
    let flat_npz = preprocess_dir.join(format!("{}.npz", record.id));
    if !flat_npz.is_file() {
        bail!(
            "preprocess bundle incomplete: found {} for record {}, but missing flat structure npz {}. Re-run with preprocess auto/native/boltz and verify upstream Boltz copied both manifest.json and the .npz bundle.",
            manifest_path.display(),
            record.id,
            flat_npz.display()
        );
    }
    if affinity {
        tracing::info!(
            record_id = %record.id,
            path = %flat_npz.display(),
            "--affinity: using flat preprocess bundle for structure diffusion + predict_step"
        );
    }

    tracing::info!(
        path = %manifest_path.display(),
        "preprocess bridge: manifest found; loading bundle and running predict_step"
    );
    let (extra_mols_pb, constraints_pb) = resolve_preprocess_load_dirs(
        &preprocess_dir,
        extra_mols_dir,
        constraints_dir,
        preprocess_auto_extras,
    );
    // In mixed native+boltz directory batches, `--preprocess-auto-extras` can discover a
    // sibling `constraints/` directory created by another record; skip it for native records
    // that have no per-record constraint file unless `--constraints-dir` was explicitly passed.
    let constraints_pb = constraints_pb.filter(|dir| {
        constraints_dir.is_some() || dir.join(format!("{}.npz", record.id)).is_file()
    });
    let inference_input = load_input(
        record,
        &preprocess_dir,
        &preprocess_dir,
        constraints_pb.as_deref(),
        Some(&preprocess_dir),
        extra_mols_pb.as_deref(),
        false,
    )
    .with_context(|| {
        format!(
            "load_input from preprocess dir {}",
            preprocess_dir.display()
        )
    })?;

    boltr_io::validate_inference_chemistry(&inference_input)?;

    let mut timer = boltr_backend_tch::stage_timer::StageTimer::new(model.device());
    let prepared =
        boltr_io::prediction_features(&inference_input, 4, ensemble_mode, max_msa_seqs, method)?;
    let crop_to_all_atom_map = crop_map_from_feature_batch(&prepared.batch)?;
    let tokens = prepared.tokens;
    let coll = collate_single_inference_batch(prepared.batch);

    timer.finish("features_and_collation");
    let ref_pos = crate::collate_predict_bridge::native_reference_positions(&coll.batch)?;
    let mut max_parallel = resolved.max_parallel_samples;
    let mut retried_oom = false;
    let out = loop {
        match crate::collate_predict_bridge::predict_step_from_native_features(
            model,
            &coll,
            &ref_pos,
            Some(resolved.recycling_steps),
            resolved.sampling_steps,
            resolved.diffusion_samples,
            max_parallel,
            use_potentials && !affinity,
        ) {
            Ok(o) => break o,
            Err(e) => {
                let msg = e.to_string();
                if !retried_oom
                    && device_requested == Some("auto")
                    && is_likely_cuda_oom(&msg)
                    && max_parallel != Some(1)
                {
                    retried_oom = true;
                    max_parallel = Some(1);
                    if let Some(seed) = seed {
                        tch::manual_seed(seed);
                    }
                    tracing::warn!(
                        "predict_step OOM; retrying once with max_parallel_samples=1; failed-call tensors must have been released"
                    );
                    continue;
                }
                return Err(e).context("predict_step_from_collate");
            }
        }
    };

    timer.finish("model_including_transfer");
    let rankings = sample_rankings(&out, confidence_ranking_enabled);
    if rankings.is_empty()
        || rankings
            .iter()
            .any(|r| !r.confidence_available || r.ranking_score.is_none())
    {
        bail!("native prediction requires finite, shape-matched confidence scores for ranking");
    }
    let raw_shape = out.diffusion.sample_atom_coords.size();
    let crop_atom_indices =
        crop_to_structure_atom_indices(&inference_input.structure, &crop_to_all_atom_map)?;
    let n_featurized: usize = tokens.iter().map(|t| t.atom_num as usize).sum();
    let n_atoms_struct = inference_input.structure.atoms.len();
    if n_featurized != crop_atom_indices.len() {
        tracing::warn!(
            n_featurized,
            n_crop_map = crop_atom_indices.len(),
            "featurized atom count differs from crop_to_all_atom_map length"
        );
    }

    // `n_from_model` includes atom_pad_mask tail padding (window-rounded); it can exceed
    // `n_featurized` and `n_atoms_struct`. Only compare structure vs featurizer for order/count.
    if n_featurized != n_atoms_struct {
        tracing::warn!(
            n_featurized,
            n_structure_atoms = n_atoms_struct,
            raw_shape = ?raw_shape,
            "featurized atom count (token sum) differs from StructureV2 atoms length; tail atoms may keep reference coords or map incorrectly"
        );
    }

    let record_id = record.id.clone();
    let capture_raw = std::env::var("BOLTR_EVAL_RAW_SAMPLES").as_deref() == Ok("1");
    let (ranking, exported_model_count, exported_sample_ids) = export_ranked_samples(
        out_dir,
        &record_id,
        output_format,
        &inference_input.structure,
        &tokens,
        &crop_atom_indices,
        crop_to_all_atom_map.len(),
        n_featurized,
        n_atoms_struct,
        &out,
        confidence_ranking_enabled,
        write_full_pae,
        write_full_pde,
        capture_raw,
        qc_policy,
    )?;
    timer.finish("sample_ranking_and_qc");

    let source_note = format!(
        "Exported {exported_model_count} structure model(s) from native Rust diffusion (qc_policy={}).",
        qc_policy.as_str()
    );
    if let Some(ref aff) = out.affinity {
        let pred = tensor_scalar_at(&aff.affinity_pred_value, 0).unwrap_or(f64::NAN);
        let prob = tensor_scalar_at(&aff.affinity_logits_binary.sigmoid(), 0).unwrap_or(f64::NAN);
        let summary = AffinitySummary::single(pred, prob).with_sample_metadata(
            ranking.selected_sample,
            ranking.ranking_metric.clone(),
            ranking.ranking_score,
            ranking.confidence_available,
            model.affinity_mw_correction(),
        );
        boltr_io::write_affinity_json(out_dir, &record_id, &summary)
            .context("write affinity JSON")?;
    }
    copy_msa_a3m_to_output(&preprocess_dir, out_dir).context("copy MSA .a3m into output dir")?;

    tracing::info!(
        record_id = %record_id,
        selected_sample = ranking.selected_sample,
        exported_model_count,
        ranking_metric = %ranking.ranking_metric,
        "wrote predicted structure(s) (preprocess dir + predict_step)"
    );

    Ok(Some(PredictBridgeSuccess {
        record_id,
        method_id: prepared.method_id,
        ranking,
        exported_model_count,
        exported_sample_ids,
        source_note,
    }))
}

// ===========================================================================
// Public types
// ===========================================================================

/// All arguments for the tch-backed predict flow.
pub struct PredictTchArgs<'a> {
    pub input_path: PathBuf,
    pub cache: PathBuf,
    pub out_dir: PathBuf,
    pub device: String,
    pub affinity: bool,
    pub use_potentials: bool,
    pub quality_preset: bool,
    pub seed: Option<i64>,
    pub overrides: PredictArgsCliOverrides,
    pub step_scale: f64,
    pub output_format: OutputFormat,
    pub max_msa_seqs: usize,
    pub method: Option<String>,
    pub num_samples: usize,
    pub checkpoint: Option<PathBuf>,
    pub precision: InferencePrecision,
    pub fast_kernels: bool,
    pub verify_checkpoint: bool,
    pub qc_policy: QcPolicy,
    pub affinity_checkpoint: Option<PathBuf>,
    pub affinity_mw_correction: bool,
    pub sampling_steps_affinity: Option<i64>,
    pub diffusion_samples_affinity: Option<i64>,
    pub preprocessing_threads: Option<usize>,
    pub override_flag: bool,
    pub write_full_pae: bool,
    pub write_full_pde: bool,
    pub spike_only: bool,
    /// Optional directory of CCD `*.json` (same as [`boltr_io::load_input`] `extra_mols_dir`).
    pub extra_mols_dir: Option<PathBuf>,
    /// Optional directory containing `{record_id}.npz` residue constraints.
    pub constraints_dir: Option<PathBuf>,
    /// When true, discover `mols`/`extra_mols` and `constraints` under the preprocess dir if CLI paths omitted.
    pub preprocess_auto_extras: bool,
    /// Atom-feature ensemble policy for trunk featurization (default single index 0).
    pub ensemble_mode: InferenceEnsembleMode,
    /// Original `--device` request when `auto` or `gpu` (OOM retry policy).
    pub device_requested: Option<String>,
    pub parsed: &'a BoltzInput,
}

// ===========================================================================
// Hyperparameter loading
// ===========================================================================

/// Load hyperparameters: `BOLTR_HPARAMS_JSON` env → `{cache}/boltz2_hparams.json` → default.
pub fn load_hparams_for_predict(cache_dir: &Path) -> Result<Boltz2Hparams> {
    if let Ok(p) = std::env::var("BOLTR_HPARAMS_JSON") {
        let path = PathBuf::from(p);
        let bytes = std::fs::read(&path)
            .with_context(|| format!("read BOLTR_HPARAMS_JSON {}", path.display()))?;
        return Boltz2Hparams::from_json_slice(&bytes)
            .with_context(|| format!("parse hparams {}", path.display()));
    }
    let candidate = cache_dir.join("boltz2_hparams.json");
    if candidate.is_file() {
        let bytes =
            std::fs::read(&candidate).with_context(|| format!("read {}", candidate.display()))?;
        return Boltz2Hparams::from_json_slice(&bytes)
            .with_context(|| format!("parse {}", candidate.display()));
    }
    tracing::warn!("no hparams JSON found; using Boltz2Hparams::default()");
    Ok(Boltz2Hparams::default())
}

/// Parse optional `predict_args:` from the input YAML file (Boltz-style).
pub fn yaml_predict_args_from_input_path(input: &Path) -> Result<Option<serde_json::Value>> {
    let text =
        std::fs::read_to_string(input).with_context(|| format!("read {}", input.display()))?;
    let v: serde_yaml::Value =
        serde_yaml::from_str(&text).with_context(|| format!("YAML {}", input.display()))?;
    match v.get("predict_args") {
        Some(node) => Ok(Some(
            serde_json::to_value(node).unwrap_or(serde_json::Value::Null),
        )),
        None => Ok(None),
    }
}

/// Merge checkpoint hparams + YAML + CLI; write `boltr_predict_args.json` into `out_dir`.
pub fn write_resolved_predict_args(
    out_dir: &Path,
    h: &Boltz2Hparams,
    input: &Path,
    cli: PredictArgsCliOverrides,
) -> Result<Boltz2PredictArgs> {
    let yaml = yaml_predict_args_from_input_path(input)?;
    let resolved = resolve_predict_args(h, yaml.as_ref(), cli);
    resolved.validate()?;
    let path = out_dir.join("boltr_predict_args.json");
    let j = serde_json::to_string_pretty(&resolved).context("serialize Boltz2PredictArgs")?;
    std::fs::write(&path, j).with_context(|| format!("write {}", path.display()))?;
    Ok(resolved)
}

// ===========================================================================
// Checkpoint resolution
// ===========================================================================

/// Resolve the structure confidence checkpoint path.
///
/// Priority: `--checkpoint` flag → `{cache}/boltz2_conf.safetensors` →
/// `{cache}/boltz2_conf.ckpt` (requires prior export) → error.
fn resolve_conf_checkpoint(checkpoint: Option<&Path>, cache: &Path) -> Result<PathBuf> {
    if let Some(p) = checkpoint {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("--checkpoint path does not exist: {}", p.display());
    }
    // Prefer safetensors (Rust-native)
    let sf = cache.join("boltz2_conf.safetensors");
    if sf.is_file() {
        return Ok(sf);
    }
    // Fall back to .ckpt (needs prior export)
    let ckpt = cache.join("boltz2_conf.ckpt");
    if ckpt.is_file() {
        tracing::warn!(
            "found {} but not {}; run scripts/export_checkpoint_to_safetensors.py first",
            ckpt.display(),
            sf.display()
        );
        bail!(
            "checkpoint is in .ckpt format; export to safetensors first:\n  \
             python scripts/export_checkpoint_to_safetensors.py {}",
            ckpt.display()
        );
    }
    bail!(
        "no checkpoint found in cache ({}). Run: boltr download --version boltz2",
        cache.display()
    );
}

// ===========================================================================
// Output writers
// ===========================================================================

fn structure_primary_path(
    out_dir: &Path,
    record_id: &str,
    model_rank: usize,
    output_format: OutputFormat,
) -> PathBuf {
    let record_dir = out_dir.join(record_id);
    match output_format {
        OutputFormat::Pdb => record_dir.join(format!("{record_id}_model_{model_rank}.pdb")),
        OutputFormat::Mmcif | OutputFormat::Both => {
            record_dir.join(format!("{record_id}_model_{model_rank}.cif"))
        }
    }
}

fn write_structure_pair(
    record_dir: &Path,
    base: &str,
    suffix: Option<&str>,
    structure: &boltr_io::StructureV2Tables,
) -> Result<(PathBuf, PathBuf)> {
    let stem = match suffix {
        Some(s) => format!("{base}.{s}"),
        None => base.to_string(),
    };
    let pdb = record_dir.join(format!("{stem}.pdb"));
    let cif = record_dir.join(format!("{stem}.cif"));
    let atom_plddt: Vec<_> = structure.atoms.iter().map(|atom| atom.plddt).collect();
    let pdb_bytes = boltr_io::structure_v2_to_pdb(structure, Some(&atom_plddt));
    let cif_bytes = boltr_io::structure_v2_to_mmcif(structure);
    std::fs::write(&pdb, &pdb_bytes).with_context(|| format!("write {}", pdb.display()))?;
    std::fs::write(&cif, &cif_bytes).with_context(|| format!("write {}", cif.display()))?;
    Ok((pdb, cif))
}

fn write_qc_reports(record_dir: &Path, base: &str, report: &boltr_io::QcReport) -> Result<()> {
    let json = record_dir.join(format!("{base}.qc.json"));
    let txt = record_dir.join(format!("{base}.qc.txt"));
    let bytes = serde_json::to_vec_pretty(report).context("serialize QC report JSON")?;
    std::fs::write(&json, bytes).with_context(|| format!("write {}", json.display()))?;
    std::fs::write(&txt, boltr_io::render_qc_text(report))
        .with_context(|| format!("write {}", txt.display()))?;
    Ok(())
}

#[cfg(test)]
fn write_structure_file(
    out_dir: &Path,
    record_id: &str,
    model_rank: usize,
    output_format: OutputFormat,
    candidate: &QcCandidate,
) -> Result<PathBuf> {
    write_structure_file_with_policy(
        out_dir,
        record_id,
        model_rank,
        output_format,
        candidate,
        QcPolicy::Strict,
    )
}

fn write_structure_file_with_policy(
    out_dir: &Path,
    record_id: &str,
    model_rank: usize,
    output_format: OutputFormat,
    candidate: &QcCandidate,
    qc_policy: QcPolicy,
) -> Result<PathBuf> {
    let record_dir = out_dir.join(record_id);
    std::fs::create_dir_all(&record_dir)
        .with_context(|| format!("mkdir {}", record_dir.display()))?;
    let base = format!("{record_id}_model_{model_rank}");
    let report = &candidate.report;
    let structure = &candidate.structure;
    if let Some(error) = &report.coordinate_error {
        bail!("structure export aborted for {record_id} model {model_rank}: {error}");
    }
    if candidate.accepted_under(qc_policy) {
        if report.relaxation_fixed {
            write_structure_pair(&record_dir, &base, Some("relaxed"), structure)?;
        }
        write_structure_pair(&record_dir, &base, None, structure)?;
        write_qc_reports(&record_dir, &base, report)?;
        return Ok(structure_primary_path(
            out_dir,
            record_id,
            model_rank,
            output_format,
        ));
    }
    write_structure_pair(&record_dir, &base, Some("failed"), structure)?;
    write_qc_reports(&record_dir, &base, report)?;
    let severe_geometry = report.steric_clashes.len() >= 1000
        || report.fail_reasons.iter().any(|r| {
            let r = r.to_ascii_lowercase();
            r.contains("hard steric overlap") || r.contains("ca-ca distance")
        });
    if severe_geometry {
        tracing::warn!(
            record_id,
            model_rank,
            steric_clashes = report.steric_clashes.len(),
            reasons = %report.fail_reasons.join("; "),
            "structure QC detected severe geometry collapse; failed structure files are debug artifacts"
        );
    }
    let guidance = if severe_geometry {
        " Severe geometry collapse detected; `.failed.cif` / `.failed.pdb` are debug artifacts, not usable structures. If high-fidelity/Boltz preprocess already ran, inspect the native prediction debug JSON, coordinate mapping, inputs/templates/constraints, and upstream Boltz comparison."
    } else {
        " See the `.qc.txt` / `.qc.json` report and `.failed.*` files for diagnostics."
    };
    bail!(
        "structure QC failed for {record_id} model {model_rank}: {}. Steric clashes: {}.{guidance}",
        report.fail_reasons.join("; "),
        report.steric_clashes.len()
    )
}

#[cfg(test)]
mod qc_export_tests {
    use super::*;
    use boltr_io::boltz_const::{chain_type_id, token_id};
    use boltr_io::{AtomV2Row, ChainRow, EnsembleRow, ResidueRow, StructureV2Tables};

    #[test]
    fn bulk_export_preserves_transposed_coordinates_and_selected_pae() {
        let t = Tensor::arange(12, (Kind::Double, Device::Cpu)).reshape([3, 4]);
        assert_eq!(
            diffusion_sample_coords_to_xyz_vec(&t, 0).unwrap(),
            vec![[0., 4., 8.], [1., 5., 9.], [2., 6., 10.], [3., 7., 11.]]
        );
        let samples = Tensor::stack(&[t.transpose(0, 1), t.transpose(0, 1) + 20.], 0);
        assert_eq!(
            diffusion_sample_coords_to_xyz_vec(&samples, 1).unwrap()[3],
            [23., 27., 31.]
        );
        let matrices = Tensor::arange(18, (Kind::Double, Device::Cpu))
            .reshape([2, 3, 3])
            .transpose(1, 2);
        let selected = confidence_pae_matrix_for_sample(&matrices, 1).unwrap();
        assert_eq!(
            selected.as_slice().unwrap(),
            &[9., 12., 15., 10., 13., 16., 11., 14., 17.]
        );
        assert!(confidence_pae_matrix_for_sample(&matrices, 2).is_err());
    }

    #[test]
    fn rankings_preserve_each_nonfinite_sample_for_validation() {
        let ranked = rank_scores(
            "confidence_score",
            [0.5, f64::NAN, 0.9, f64::INFINITY].into_iter(),
        );
        assert_eq!(
            ranked.iter().map(|r| r.selected_sample).collect::<Vec<_>>(),
            [2, 0, 1, 3]
        );
        assert!(ranked[2..]
            .iter()
            .all(|r| r.ranking_score.is_none() && r.ranking_metric == "confidence_unrankable"));
    }

    #[test]
    fn monomer_and_complex_scores_match_reference() {
        let plddt = Tensor::from_slice(&[0.6_f32, 0.9]);
        let ptm = Tensor::from_slice(&[0.9_f32, 0.5]);
        let zero = Tensor::zeros(&[2], (Kind::Float, Device::Cpu));
        let monomer = reference_confidence_scores(&plddt, &zero, &ptm, 2).unwrap();
        assert!(monomer.allclose(&Tensor::from_slice(&[0.66_f32, 0.82]), 1e-5, 1e-6, false));
        let iptm = Tensor::from_slice(&[0.7_f32, 0.8]);
        let complex = reference_confidence_scores(&plddt, &iptm, &ptm, 2).unwrap();
        assert!(complex.allclose(&Tensor::from_slice(&[0.62_f32, 0.88]), 1e-5, 1e-6, false));
        assert!(reference_confidence_scores(&plddt, &iptm, &ptm, 3).is_none());
    }

    #[test]
    fn structure_writers_preserve_zero_and_fractional_confidence() {
        let tmp = tempfile::tempdir().unwrap();
        let mut structure = two_ala_structure();
        for atom in &mut structure.atoms {
            atom.plddt = 0.73;
        }
        structure.atoms[0].plddt = 0.0;
        let (pdb, cif) = write_structure_pair(tmp.path(), "confidence", None, &structure).unwrap();
        let pdb = std::fs::read_to_string(pdb).unwrap();
        let atoms: Vec<_> = pdb.lines().filter(|l| l.starts_with("ATOM")).collect();
        assert_eq!(atoms[0][60..66].trim(), "0.00");
        assert_eq!(atoms[1][60..66].trim(), "73.00");
        assert!(std::fs::read_to_string(cif).unwrap().contains("73.00"));
    }

    fn two_ala_structure() -> StructureV2Tables {
        let protein = chain_type_id("PROTEIN").expect("PROTEIN") as i8;
        let ala = token_id("ALA").expect("ALA") as i8;
        let names = ["N", "CA", "C", "O", "CB", "N", "CA", "C", "O", "CB"];
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.46, 0.0, 0.0],
            [2.36, 1.24, 0.0],
            [2.20, 2.46, 0.0],
            [1.46, -1.50, 0.0],
            [3.66, 1.52, 0.0],
            [3.85, 2.95, 0.20],
            [4.75, 4.19, 0.20],
            [4.59, 5.41, 0.20],
            [3.85, 2.95, 1.70],
        ];
        let atoms = names
            .iter()
            .zip(coords.iter())
            .map(|(&name, &coords)| AtomV2Row {
                name: name.to_string(),
                coords,
                is_present: true,
                bfactor: 0.0,
                plddt: 0.0,
            })
            .collect();
        StructureV2Tables {
            atoms,
            residues: vec![
                ResidueRow {
                    name: "ALA".to_string(),
                    res_type: ala,
                    res_idx: 0,
                    atom_idx: 0,
                    atom_num: 5,
                    atom_center: 1,
                    atom_disto: 4,
                    is_standard: true,
                    is_present: true,
                },
                ResidueRow {
                    name: "ALA".to_string(),
                    res_type: ala,
                    res_idx: 1,
                    atom_idx: 5,
                    atom_num: 5,
                    atom_center: 6,
                    atom_disto: 9,
                    is_standard: true,
                    is_present: true,
                },
            ],
            chains: vec![ChainRow {
                name: "A".to_string(),
                mol_type: protein,
                sym_id: 0,
                asym_id: 0,
                entity_id: 0,
                atom_idx: 0,
                atom_num: 10,
                res_idx: 0,
                res_num: 2,
                cyclic_period: 0,
            }],
            chain_mask: vec![true],
            coords: coords.clone(),
            ensemble: vec![EnsembleRow {
                atom_coord_idx: 0,
                atom_num: 10,
            }],
            ensemble_atom_coord_idx: 0,
            bonds: vec![],
        }
    }

    #[test]
    fn qc_export_writes_final_structures_and_reports() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let p = write_structure_file(
            tmp.path(),
            "prediction",
            0,
            OutputFormat::Mmcif,
            &QcCandidate::evaluate(two_ala_structure(), "prediction_model_0.cif"),
        )
        .expect("QC-passed export");
        let dir = tmp.path().join("prediction");
        assert_eq!(p, dir.join("prediction_model_0.cif"));
        assert!(dir.join("prediction_model_0.cif").is_file());
        assert!(dir.join("prediction_model_0.pdb").is_file());
        assert!(dir.join("prediction_model_0.qc.json").is_file());
        assert!(dir.join("prediction_model_0.qc.txt").is_file());
        assert!(!dir.join("prediction_model_0.failed.cif").exists());
    }

    #[test]
    fn export_reuses_the_relaxed_coordinates_and_report() {
        let mut structure = two_ala_structure();
        structure.atoms[5].coords = [4.05, 1.65, 0.0];
        let before = structure.atoms[5].coords;
        let mut candidate = QcCandidate::evaluate(structure, "prediction_model_0.cif");
        assert!(candidate.report.passed && candidate.report.relaxation_fixed);
        assert_ne!(candidate.structure.atoms[5].coords, before);
        // Confidence comes from the selected diffusion sample after geometry selection.
        candidate.structure.atoms[5].plddt = 0.625;
        let expected_cif = boltr_io::structure_v2_to_mmcif(&candidate.structure);
        let tmp = tempfile::tempdir().unwrap();
        let primary =
            write_structure_file(tmp.path(), "prediction", 0, OutputFormat::Both, &candidate)
                .unwrap();
        assert_eq!(std::fs::read_to_string(&primary).unwrap(), expected_cif);
        assert_eq!(
            std::fs::read_to_string(primary.with_extension("relaxed.cif")).unwrap(),
            expected_cif
        );
        assert_eq!(
            std::fs::read(primary.with_extension("pdb")).unwrap(),
            std::fs::read(primary.with_extension("relaxed.pdb")).unwrap()
        );
        assert_eq!(
            std::fs::read(primary.with_extension("qc.json")).unwrap(),
            serde_json::to_vec_pretty(&candidate.report).unwrap()
        );
    }

    #[test]
    fn raw_sample_retains_pre_relaxation_coordinates_and_qc() {
        let mut structure = two_ala_structure();
        structure.atoms[5].coords = [4.05, 1.65, 0.0];
        let scores: Vec<_> = structure.atoms.iter().map(|a| a.plddt).collect();
        let expected = boltr_io::structure_v2_to_pdb(&structure, Some(&scores));
        let tmp = tempfile::tempdir().unwrap();
        let raw_path = tmp.path().join("sample_7.pdb");
        let candidate =
            QcCandidate::evaluate_sample(structure, "final.cif", Some(&raw_path), QcPolicy::Strict)
                .unwrap();
        assert!(candidate.report.passed && candidate.report.relaxation_fixed);
        assert!(candidate.relaxation_max_displacement > 0.0);
        assert_eq!(std::fs::read_to_string(&raw_path).unwrap(), expected);
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(raw_path.with_extension("qc.json")).unwrap())
                .unwrap();
        assert_eq!(raw["model_filename"], "sample_7.pdb");
        assert_eq!(raw["passed"], false);
        assert_eq!(raw["relaxation_attempted"], false);
    }

    #[test]
    fn nonfinite_sample_is_rejected_before_structure_output() {
        let mut structure = two_ala_structure();
        structure.atoms[4].coords[1] = f32::NAN;
        let candidate = QcCandidate::evaluate(structure, "prediction_model_0.cif");
        assert!(!candidate.report.passed && !candidate.report.relaxation_attempted);
        let tmp = tempfile::tempdir().unwrap();
        let err = write_structure_file(tmp.path(), "prediction", 0, OutputFormat::Both, &candidate)
            .unwrap_err();
        assert!(err.to_string().contains("atom 4 (CB)"));
        assert_eq!(tmp.path().join("prediction").read_dir().unwrap().count(), 0);
    }

    #[test]
    fn qc_export_fails_closed_for_missing_backbone() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut s = two_ala_structure();
        s.atoms[1].is_present = false;
        let err = write_structure_file(
            tmp.path(),
            "prediction",
            0,
            OutputFormat::Both,
            &QcCandidate::evaluate(s, "prediction_model_0.cif"),
        )
        .expect_err("missing CA must fail");
        assert!(err.to_string().contains("structure QC failed"));
        let dir = tmp.path().join("prediction");
        assert!(!dir.join("prediction_model_0.cif").exists());
        assert!(!dir.join("prediction_model_0.pdb").exists());
        assert!(dir.join("prediction_model_0.failed.cif").is_file());
        assert!(dir.join("prediction_model_0.failed.pdb").is_file());
        assert!(dir.join("prediction_model_0.qc.json").is_file());
        assert!(dir.join("prediction_model_0.qc.txt").is_file());
    }

    #[test]
    fn qc_export_rejects_all_zero_placeholder_without_failed_artifacts() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut s = two_ala_structure();
        for atom in &mut s.atoms {
            atom.coords = [0.0, 0.0, 0.0];
        }
        let err = write_structure_file(
            tmp.path(),
            "prediction",
            0,
            OutputFormat::Both,
            &QcCandidate::evaluate(s, "prediction_model_0.cif"),
        )
        .expect_err("all-zero placeholder must fail before file export");
        assert!(err
            .to_string()
            .contains("all present atom coordinates are zero"));
        let dir = tmp.path().join("prediction");
        assert!(!dir.join("prediction_model_0.cif").exists());
        assert!(!dir.join("prediction_model_0.pdb").exists());
        assert!(!dir.join("prediction_model_0.failed.cif").exists());
        assert!(!dir.join("prediction_model_0.failed.pdb").exists());
        assert!(!dir.join("prediction_model_0.qc.json").exists());
    }

    #[test]
    fn diffusion_coords_extracts_supported_shapes() {
        let coords = Tensor::from_slice(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]).view([2, 3]);
        assert_eq!(diffusion_sample_count(&coords), 1);
        let xyz = diffusion_sample_coords_to_xyz_vec(&coords, 0).expect("2D coords");
        assert_eq!(xyz, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);

        let transposed = Tensor::from_slice(&[1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0]).view([3, 2]);
        let xyz = diffusion_sample_coords_to_xyz_vec(&transposed, 0).expect("transposed coords");
        assert_eq!(xyz, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);

        let batched = Tensor::from_slice(&[
            1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ])
        .view([2, 2, 3]);
        assert_eq!(diffusion_sample_count(&batched), 2);
        let xyz = diffusion_sample_coords_to_xyz_vec(&batched, 1).expect("batched coords");
        assert_eq!(xyz, vec![[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]);
    }

    #[test]
    fn crop_map_applies_coords_to_explicit_structure_atoms() {
        let mut s = two_ala_structure();
        s.chains[0].atom_idx = 5;
        s.chains[0].atom_num = 5;
        s.chains.push(ChainRow {
            name: "B".to_string(),
            mol_type: s.chains[0].mol_type,
            sym_id: 0,
            asym_id: 1,
            entity_id: 1,
            atom_idx: 0,
            atom_num: 5,
            res_idx: 0,
            res_num: 1,
            cyclic_period: 0,
        });
        let mapped = crop_to_structure_atom_indices(&s, &[0, 4, 5, 9]).expect("crop map");
        assert_eq!(mapped, vec![5, 9, 0, 4]);

        let xyz = vec![
            [50.0, 0.0, 0.0],
            [90.0, 0.0, 0.0],
            [0.0, 50.0, 0.0],
            [0.0, 90.0, 0.0],
        ];
        apply_mapped_predicted_coords(&mut s, &xyz, &mapped).expect("apply mapped coords");
        assert_eq!(s.atoms[5].coords, [50.0, 0.0, 0.0]);
        assert_eq!(s.atoms[9].coords, [90.0, 0.0, 0.0]);
        assert_eq!(s.atoms[0].coords, [0.0, 50.0, 0.0]);
        assert_eq!(s.atoms[4].coords, [0.0, 90.0, 0.0]);
        assert_eq!(s.coords[5], [50.0, 0.0, 0.0]);
    }

    #[test]
    fn qc_identifies_passing_sample_after_failed_sample() {
        let crop_atoms: Vec<_> = (0..two_ala_structure().atoms.len()).collect();
        let mut failed = two_ala_structure();
        let collapsed = vec![[0.0_f32, 0.0, 0.0]; crop_atoms.len()];
        apply_mapped_predicted_coords(&mut failed, &collapsed, &crop_atoms)
            .expect("apply collapsed sample");
        let failed_report = QcCandidate::evaluate(failed, "prediction_model_0.cif").report;
        assert!(!failed_report.passed);

        let mut passing = two_ala_structure();
        let coords: Vec<_> = two_ala_structure().atoms.iter().map(|a| a.coords).collect();
        apply_mapped_predicted_coords(&mut passing, &coords, &crop_atoms)
            .expect("apply passing sample");
        let passing_report = QcCandidate::evaluate(passing, "prediction_model_0.cif").report;
        assert!(passing_report.passed);
    }

    #[test]
    fn multi_sample_export_writes_all_passing_models_confidence_and_pde_npz() {
        use boltr_backend_tch::boltz2::{ConfidenceOutput, DiffusionSampleOutput};
        use std::collections::BTreeMap;

        let tmp = tempfile::tempdir().expect("tempdir");
        let base = two_ala_structure();
        let crop_atoms: Vec<usize> = (0..base.atoms.len()).collect();
        let tokens: Vec<boltr_io::TokenData> = [0_i32, 1]
            .into_iter()
            .map(|idx| boltr_io::TokenData {
                token_idx: idx,
                atom_idx: idx * 5,
                atom_num: 5,
                res_idx: idx,
                res_type: token_id("ALA").expect("ALA") as i32,
                res_name: "ALA".to_string(),
                sym_id: 0,
                asym_id: idx,
                entity_id: idx,
                mol_type: chain_type_id("PROTEIN").expect("PROTEIN") as i32,
                center_idx: idx * 5 + 1,
                disto_idx: idx * 5 + 4,
                center_coords: [0.0; 3],
                disto_coords: [0.0; 3],
                resolved_mask: true,
                disto_mask: true,
                modified: false,
                frame_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                frame_t: [0.0; 3],
                frame_mask: true,
                cyclic_period: 0,
                affinity_mask: false,
            })
            .collect();

        // Sample 0: collapsed (fails QC). Sample 1: best score (passes). Sample 2: third score (passes).
        let mut raw_flat = vec![0.0_f32; 3 * base.atoms.len() * 3];
        for (s_idx, offset_x) in [(1_usize, 0.0_f32), (2, 10.0)] {
            for (a_idx, atom) in base.atoms.iter().enumerate() {
                let dst = (s_idx * base.atoms.len() + a_idx) * 3;
                raw_flat[dst] = atom.coords[0] + offset_x;
                raw_flat[dst + 1] = atom.coords[1];
                raw_flat[dst + 2] = atom.coords[2];
            }
        }
        let sample_coords = Tensor::from_slice(&raw_flat).view([3, base.atoms.len() as i64, 3]);
        let mut pair_chains_iptm = BTreeMap::new();
        pair_chains_iptm.insert(
            0,
            BTreeMap::from([
                (0, Tensor::from_slice(&[0.70_f32, 0.91, 0.81])),
                (1, Tensor::from_slice(&[0.60_f32, 0.85, 0.75])),
            ]),
        );
        pair_chains_iptm.insert(
            1,
            BTreeMap::from([
                (0, Tensor::from_slice(&[0.62_f32, 0.84, 0.74])),
                (1, Tensor::from_slice(&[0.72_f32, 0.93, 0.83])),
            ]),
        );

        let out = PredictStepOutput {
            s_trunk: Tensor::zeros(&[1, 2, 4], (Kind::Float, Device::Cpu)),
            z_trunk: Tensor::zeros(&[1, 2, 2, 4], (Kind::Float, Device::Cpu)),
            diffusion: DiffusionSampleOutput {
                sample_atom_coords: sample_coords,
            },
            pdistogram: Tensor::zeros(&[1, 2, 2, 64], (Kind::Float, Device::Cpu)),
            confidence: Some(ConfidenceOutput {
                pae_logits: Tensor::zeros(&[3, 2, 2, 64], (Kind::Float, Device::Cpu)),
                pde_logits: Tensor::zeros(&[3, 2, 2, 64], (Kind::Float, Device::Cpu)),
                plddt_logits: Tensor::zeros(&[3, 2, 50], (Kind::Float, Device::Cpu)),
                resolved_logits: Tensor::zeros(&[3, 2, 2], (Kind::Float, Device::Cpu)),
                pae: Tensor::arange(12, (Kind::Float, Device::Cpu)).view([3, 2, 2]),
                pde: (Tensor::arange(12, (Kind::Float, Device::Cpu)) + 100.0).view([3, 2, 2]),
                plddt: Tensor::from_slice(&[0.50_f32, 0.55, 0.92, 0.88, 0.76, 0.74]).view([3, 2]),
                complex_plddt: Tensor::from_slice(&[0.80_f32, 0.90, 0.75]),
                complex_iplddt: Tensor::from_slice(&[0.78_f32, 0.89, 0.73]),
                complex_pde: Tensor::from_slice(&[1.20_f32, 0.65, 0.95]),
                complex_ipde: Tensor::from_slice(&[1.50_f32, 0.80, 1.10]),
                ptm: Tensor::from_slice(&[0.82_f32, 0.92, 0.78]),
                iptm: Tensor::from_slice(&[0.79_f32, 0.86, 0.72]),
                ligand_iptm: Tensor::from_slice(&[0.0_f32, 0.42, 0.31]),
                protein_iptm: Tensor::from_slice(&[0.79_f32, 0.86, 0.72]),
                pair_chains_iptm,
            }),
            affinity: None,
        };

        let (top, count, exported_ids) = export_ranked_samples(
            tmp.path(),
            "case1",
            OutputFormat::Both,
            &base,
            &tokens,
            &crop_atoms,
            crop_atoms.len(),
            crop_atoms.len(),
            base.atoms.len(),
            &out,
            true,
            true,
            true,
            false,
            QcPolicy::Strict,
        )
        .expect("multi-sample export");

        assert_eq!(top.selected_sample, 1);
        assert_eq!(count, 2);
        assert_eq!(exported_ids, vec![1, 2]);

        let rec_dir = tmp.path().join("case1");
        assert!(rec_dir.join("case1_model_0.cif").is_file());
        assert!(rec_dir.join("case1_model_0.pdb").is_file());
        assert!(rec_dir.join("case1_model_1.cif").is_file());

        // Under QcPolicy::Advisory, sample 0 (all-zero catastrophic placeholder) is still rejected.
        let adv_tmp = tempfile::tempdir().unwrap();
        let (_adv_top, adv_count, adv_ids) = export_ranked_samples(
            adv_tmp.path(),
            "case1",
            OutputFormat::Both,
            &base,
            &tokens,
            &crop_atoms,
            crop_atoms.len(),
            crop_atoms.len(),
            base.atoms.len(),
            &out,
            true,
            false,
            false,
            false,
            QcPolicy::Advisory,
        )
        .expect("advisory multi-sample export");
        assert_eq!(adv_count, 2);
        assert_eq!(adv_ids, vec![1, 2]);

        // Under QcPolicy::Advisory, a finite structure with a mild backbone warning (e.g. cis-Ala
        // or stretched peptide bond) is preserved unmodified without relaxation, matching
        // confidence provenance, while NaN coordinates remain hard-rejected.
        let mut mild_warn = two_ala_structure();
        for i in 5..mild_warn.atoms.len() {
            mild_warn.atoms[i].coords[0] += 0.75; // stretched C-N peptide bond (~2.08 A), finite coords
            mild_warn.coords[i][0] = mild_warn.atoms[i].coords[0];
        }
        let orig_x6 = mild_warn.atoms[6].coords[0];
        let warn_cand =
            QcCandidate::evaluate_sample(mild_warn, "warn.cif", None, QcPolicy::Advisory).unwrap();
        assert!(!warn_cand.report.passed);
        assert!(!warn_cand.report.relaxation_attempted);
        assert!(warn_cand.accepted_under(QcPolicy::Advisory));
        assert!(!warn_cand.accepted_under(QcPolicy::Strict));
        assert_eq!(warn_cand.structure.atoms[6].coords[0], orig_x6);

        let mut nan_struct = base.clone();
        nan_struct.atoms[0].coords[0] = f32::NAN;
        nan_struct.coords[0][0] = f32::NAN;
        let nan_cand =
            QcCandidate::evaluate_sample(nan_struct, "nan.cif", None, QcPolicy::Advisory).unwrap();
        assert!(!nan_cand.accepted_under(QcPolicy::Advisory));
        assert!(rec_dir.join("case1_model_1.pdb").is_file());
        assert!(!rec_dir.join("case1_model_2.cif").exists());

        assert!(rec_dir.join("plddt_case1_model_0.npz").is_file());
        assert!(rec_dir.join("plddt_case1_model_1.npz").is_file());
        assert!(rec_dir.join("pae_case1_model_0.npz").is_file());
        assert!(rec_dir.join("pae_case1_model_1.npz").is_file());
        assert!(rec_dir.join("pde_case1_model_0.npz").is_file());
        assert!(rec_dir.join("pde_case1_model_1.npz").is_file());

        let c0: serde_json::Value = serde_json::from_slice(
            &std::fs::read(rec_dir.join("confidence_case1_model_0.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(c0["source_sample_id"], 1);
        assert_eq!(c0["model_rank"], 0);
        assert!((c0["ligand_iptm"].as_f64().unwrap() - 0.42).abs() < 1e-5);
        assert!((c0["protein_iptm"].as_f64().unwrap() - 0.86).abs() < 1e-5);
        assert!((c0["chains_ptm"]["0"].as_f64().unwrap() - 0.91).abs() < 1e-5);
        assert!((c0["chains_ptm"]["1"].as_f64().unwrap() - 0.93).abs() < 1e-5);
        assert!((c0["pair_chains_iptm"]["0"]["1"].as_f64().unwrap() - 0.85).abs() < 1e-5);

        let c1: serde_json::Value = serde_json::from_slice(
            &std::fs::read(rec_dir.join("confidence_case1_model_1.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(c1["source_sample_id"], 2);
        assert_eq!(c1["model_rank"], 1);
    }
}

// ===========================================================================
// Spike-only path (trunk smoke without full diffusion)
// ===========================================================================

/// Run a trunk-only spike test: load model, forward random tensors, verify shapes.
async fn try_model_spike(
    device_str: &str,
    cache: &Path,
    out_dir: &Path,
    recycling_steps: i64,
    use_potentials_steering: bool,
) -> Result<()> {
    use boltr_backend_tch::{
        cuda_is_available, parse_device_spec, safetensor_names_not_in_var_store,
    };

    tch::maybe_init_cuda();
    tracing::info!(
        cuda_available = cuda_is_available(),
        requested_device = %device_str,
        use_potentials_steering,
        steering = ?SteeringParams::from_use_potentials(use_potentials_steering),
        "LibTorch device probe"
    );

    let device = parse_device_spec(device_str)?;
    let safetensors_path = cache.join("boltz2_conf.safetensors");
    if !safetensors_path.exists() {
        tracing::info!(
            path = %safetensors_path.display(),
            "skip weight spike: place exported safetensors here \
             (scripts/export_checkpoint_to_safetensors.py)"
        );
        return Ok(());
    }

    // Try loading from hparams if available
    let token_s = load_hparams_for_predict(cache)
        .ok()
        .map(|h| h.resolved_token_s())
        .unwrap_or(384);

    let mut model = Boltz2Model::new(device, token_s);

    let mut missing_after_partial: Vec<String> = Vec::new();
    let mut partial_load_ok = false;
    match model.load_partial_from_safetensors(&safetensors_path) {
        Ok(missing) => {
            partial_load_ok = true;
            missing_after_partial = missing;
            tracing::info!(
                model_params = model.var_store().len(),
                still_missing = missing_after_partial.len(),
                "safetensors VarStore::load_partial"
            );
            if !missing_after_partial.is_empty() {
                tracing::warn!(
                    n = missing_after_partial.len(),
                    sample = ?missing_after_partial.iter().take(12).collect::<Vec<_>>(),
                    "checkpoint missing these VarStore keys (left default-init)"
                );
            }
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "VarStore::load_partial failed; trying s_init only"
            );
            if let Err(e2) = model.load_s_init_from_safetensors(&safetensors_path) {
                tracing::warn!(error = %e2, "s_init load also failed");
            }
        }
    }

    if tracing::enabled!(tracing::Level::DEBUG) {
        match safetensor_names_not_in_var_store(&safetensors_path, model.var_store()) {
            Ok(extra) if !extra.is_empty() => {
                tracing::debug!(
                    n = extra.len(),
                    sample = ?extra.iter().take(8).collect::<Vec<_>>(),
                    "safetensors keys not mapped into this Boltz2Model VarStore"
                );
            }
            _ => {}
        }
    }

    let _token_z = model.token_z();

    // --- forward_s_init probe ---
    let probe = Tensor::randn(&[2, token_s], (Kind::Float, device));
    let _y = model.forward_s_init(&probe);

    // --- forward_trunk spike ---
    let b = 2_i64;
    let n = 16_i64;
    let s_in = Tensor::randn(&[b, n, token_s], (Kind::Float, device));
    let token_pad = Tensor::ones(&[b, n], (Kind::Float, device));
    let (s_out, z_out) = model
        .forward_trunk(&s_in, &token_pad, Some(recycling_steps), None, None)
        .map_err(|e| anyhow::anyhow!("forward_trunk spike: {e}"))?;
    let s_sz = s_out.size();
    let z_sz = z_out.size();
    tracing::info!(
        ?s_sz,
        ?z_sz,
        recycling_steps,
        "forward_trunk (pairformer stack) spike ok"
    );

    // --- predict_step_trunk spike ---
    let asym_id = Tensor::zeros(&[b, n], (Kind::Int64, device));
    let residue_index = Tensor::arange(n, (Kind::Int64, device))
        .view_(&[1, n])
        .expand(&[b, n], false);
    let entity_id = Tensor::zeros(&[b, n], (Kind::Int64, device));
    let token_index = residue_index.shallow_clone();
    let sym_id = Tensor::zeros(&[b, n], (Kind::Int64, device));
    let cyclic_period = Tensor::zeros(&[b, n], (Kind::Int64, device));
    let rel = RelPosFeatures {
        asym_id: &asym_id,
        residue_index: &residue_index,
        entity_id: &entity_id,
        token_index: &token_index,
        sym_id: &sym_id,
        cyclic_period: &cyclic_period,
    };
    let (s_ps, z_ps) = model
        .predict_step_trunk(
            &s_in,
            &rel,
            None,
            None,
            None,
            &token_pad,
            Some(recycling_steps),
            None,
            None,
        )
        .map_err(|e| anyhow::anyhow!("predict_step_trunk spike: {e}"))?;
    tracing::info!(
        s_predict = ?s_ps.size(),
        z_predict = ?z_ps.size(),
        recycling_steps,
        "predict_step_trunk spike ok"
    );

    // --- write spike marker ---
    let spike_path = out_dir.join("boltr_backend_spike_ok.txt");
    let load_note = if partial_load_ok {
        format!(
            "VarStore partial load ok; keys still missing: {}\n",
            missing_after_partial.len()
        )
    } else {
        "VarStore partial load failed; see logs.\n".to_string()
    };
    let msg = format!(
        "Boltz2Model: s_init + forward_trunk + predict_step_trunk executed.\n\
         recycling_steps={recycling_steps}\n\
         s_out shape: {s_sz:?}\n\
         z_out shape: {z_sz:?}\n\
         predict_step_trunk s_out: {:?}\n\
         predict_step_trunk z_out: {:?}\n\
         {load_note}",
        s_ps.size(),
        z_ps.size()
    );
    tokio::fs::write(&spike_path, msg).await?;
    tracing::info!(path = %spike_path.display(), "backend spike complete");

    Ok(())
}

// ===========================================================================
// Reusable loaded model session + main entry point
// ===========================================================================

/// Verified, weight-loaded [`Boltz2Model`] reusable across multiple records in one invocation.
pub struct LoadedPredictModel {
    model: Boltz2Model,
    hparams: Boltz2Hparams,
    architecture_receipt: serde_json::Value,
    effective_sampler: serde_json::Value,
    checkpoint_sha256: String,
    hparams_sha256: String,
    source_checkpoint_sha256: Option<String>,
}

impl LoadedPredictModel {
    #[allow(dead_code)]
    pub fn load(
        cache: &Path,
        checkpoint: Option<&Path>,
        device_str: &str,
        step_scale: f64,
    ) -> Result<Self> {
        Self::load_with_options(
            cache,
            checkpoint,
            device_str,
            step_scale,
            InferencePrecision::Fp32,
            false,
            false,
        )
    }

    pub fn load_with_options(
        cache: &Path,
        checkpoint: Option<&Path>,
        device_str: &str,
        step_scale: f64,
        precision: InferencePrecision,
        fast_kernels: bool,
        verify_checkpoint: bool,
    ) -> Result<Self> {
        if !step_scale.is_finite() || step_scale <= 0.0 {
            bail!("step_scale must be finite and positive");
        }
        let conf_path = resolve_conf_checkpoint(checkpoint, cache)?;
        let mut verification_timer = boltr_backend_tch::stage_timer::StageTimer::new(Device::Cpu);
        let force_rehash = verify_checkpoint
            || matches!(
                std::env::var("BOLTR_VERIFY_CHECKPOINT").as_deref(),
                Ok("1" | "true" | "TRUE")
            );
        let mut bundle = crate::checkpoint_bundle::verify_with_policy(&conf_path, force_rehash)?;
        verification_timer.finish("checkpoint_verification");

        let mut hparams = Boltz2Hparams::from_json_slice(&bundle.hparams)?;
        let checkpoint_settings = serde_json::json!({
            "predict_args": hparams.predict_args,
            "pairformer_args": hparams.pairformer_args,
            "msa_args": hparams.msa_args,
            "diffusion_process_args": hparams.diffusion_process_args,
        });
        boltr_backend_tch::architecture::resolve_structure_inference(
            &mut hparams,
            bundle.source_checkpoint_sha256.as_deref(),
        )?;
        if hparams.confidence_prediction != Some(true) {
            bail!("native production prediction requires a confidence-enabled checkpoint");
        }

        tracing::info!(path = %conf_path.display(), "using confidence checkpoint");
        let token_s = hparams.resolved_token_s();
        let token_z = hparams.resolved_token_z();
        let num_blocks = hparams
            .resolved_num_pairformer_blocks()
            .context("checkpoint hparams missing pairformer block count")?;

        let device = boltr_backend_tch::parse_device_spec(device_str)?;
        let diff_args = Boltz2DiffusionArgs::from_boltz2_hparams(&hparams);
        tracing::info!(
            token_s,
            token_z,
            num_blocks,
            token_transformer_heads = diff_args.token_transformer_heads,
            atoms_per_window_queries = diff_args.atoms_per_window_queries,
            atoms_per_window_keys = diff_args.atoms_per_window_keys,
            use_templates = diff_args.use_templates.is_some(),
            template_dim = diff_args.use_templates.map(|t| t.0),
            template_blocks = diff_args.use_templates.map(|t| t.1),
            ?device,
            "building Boltz2Model from hparams"
        );

        let architecture =
            boltr_backend_tch::architecture::NativeArchitecture::from_hparams(&hparams)
                .context("unsupported or inconsistent checkpoint architecture")?;
        let mut architecture_receipt = serde_json::to_value(&architecture)?;
        architecture_receipt["checkpoint_settings"] = checkpoint_settings;
        let mut effective_sampler = hparams
            .diffusion_process_args
            .clone()
            .unwrap_or_else(|| serde_json::json!({}));
        effective_sampler["step_scale"] = step_scale.into();
        architecture_receipt["effective_diffusion_process_args"] = effective_sampler.clone();
        architecture_receipt["confidence_model_args"] =
            serde_json::to_value(&hparams.confidence_model_args)?;

        let mut load_timer = boltr_backend_tch::stage_timer::StageTimer::new(device);
        let mut model = Boltz2Model::from_hparams(device, &hparams, Some(step_scale))
            .context("build validated checkpoint architecture")?;
        // Every enabled parameter must load. Never substitute random/partial weights.
        bundle
            .load_weights(&mut model)
            .context("checkpoint is incomplete or incompatible with the inference graph")?;
        if fast_kernels {
            model.set_use_fast_kernels(true);
        }
        if precision != InferencePrecision::Fp32 {
            model
                .set_precision(precision)
                .context("apply requested inference precision")?;
        }
        tracing::info!(
            precision = precision.as_str(),
            fast_kernels,
            "configured Boltz2Model runtime execution"
        );
        load_timer.finish("model_construction_and_weight_load");

        Ok(Self {
            model,
            hparams,
            architecture_receipt,
            effective_sampler,
            checkpoint_sha256: bundle.checkpoint_sha256,
            hparams_sha256: bundle.hparams_sha256,
            source_checkpoint_sha256: bundle.source_checkpoint_sha256,
        })
    }
}

/// Run the full tch-backed predict pipeline.
#[allow(dead_code)]
pub async fn run_predict_tch(args: PredictTchArgs<'_>) -> Result<()> {
    run_predict_tch_with_model(args, None).await
}

/// Run the tch-backed predict pipeline, optionally reusing a preloaded [`LoadedPredictModel`].
pub async fn run_predict_tch_with_model(
    args: PredictTchArgs<'_>,
    preloaded: Option<&LoadedPredictModel>,
) -> Result<()> {
    let PredictTchArgs {
        input_path,
        cache,
        out_dir,
        device,
        affinity,
        use_potentials,
        quality_preset,
        seed,
        overrides,
        step_scale,
        output_format,
        max_msa_seqs,
        method,
        num_samples: _,
        checkpoint,
        precision,
        fast_kernels,
        verify_checkpoint,
        qc_policy,
        affinity_checkpoint: _,
        affinity_mw_correction: _,
        sampling_steps_affinity: _,
        diffusion_samples_affinity: _,
        preprocessing_threads: _,
        override_flag: _,
        write_full_pae,
        write_full_pde,
        spike_only,
        extra_mols_dir,
        constraints_dir,
        preprocess_auto_extras,
        ensemble_mode,
        device_requested,
        parsed: _,
    } = args;

    if !step_scale.is_finite() || step_scale <= 0.0 {
        bail!("step_scale must be finite and positive");
    }
    if affinity && !spike_only {
        bail!("native affinity is not production-validated: separate checkpoint state and ensemble/sample provenance are required; use the pinned upstream Boltz engine for affinity");
    }

    // Spike-only path (trunk smoke, no diffusion/writers)
    if spike_only {
        let hparams = load_hparams_for_predict(&cache)?;
        let resolved = write_resolved_predict_args(&out_dir, &hparams, &input_path, overrides);
        match &resolved {
            Ok(args) => {
                tracing::info!(
                    ?args,
                    path = %out_dir.join("boltr_predict_args.json").display(),
                    "wrote resolved predict_args"
                );
                for w in args.boltz_cli_quality_warnings() {
                    tracing::warn!("{w}");
                }
            }
            Err(e) => tracing::warn!(error = %e, "could not write boltr_predict_args.json"),
        }
        let spike_recycling = match resolved {
            Ok(args) => args.recycling_steps,
            Err(_) => overrides
                .recycling_steps
                .unwrap_or_else(|| Boltz2PredictArgs::default().recycling_steps),
        };
        try_model_spike(
            &device,
            &cache,
            &out_dir,
            spike_recycling,
            use_potentials && !affinity,
        )
        .await?;
        return Ok(());
    }

    let owned_loaded;
    let loaded = match preloaded {
        Some(existing) => existing,
        None => {
            owned_loaded = LoadedPredictModel::load_with_options(
                &cache,
                checkpoint.as_deref(),
                &device,
                step_scale,
                precision,
                fast_kernels,
                verify_checkpoint,
            )?;
            &owned_loaded
        }
    };

    let pargs = write_resolved_predict_args(&out_dir, &loaded.hparams, &input_path, overrides)
        .map_err(|e| anyhow!("resolve prediction settings: {e:#}"))?;
    tracing::info!(
        ?pargs,
        path = %out_dir.join("boltr_predict_args.json").display(),
        "wrote resolved predict_args"
    );
    for w in pargs.boltz_cli_quality_warnings() {
        tracing::warn!("{w}");
    }

    std::fs::write(
        out_dir.join("boltr_architecture.json"),
        serde_json::to_vec_pretty(&loaded.architecture_receipt)?,
    )
    .context("write resolved architecture receipt")?;

    let confidence_ranking_enabled = loaded.model.confidence_module().is_some();

    if let Some(seed) = seed {
        tch::manual_seed(seed);
    }
    let predict_result = try_predict_from_preprocess(
        &input_path,
        &out_dir,
        output_format,
        &loaded.model,
        &pargs,
        affinity,
        use_potentials,
        extra_mols_dir.as_deref(),
        constraints_dir.as_deref(),
        preprocess_auto_extras,
        ensemble_mode,
        device_requested.as_deref(),
        confidence_ranking_enabled,
        write_full_pae,
        write_full_pde,
        max_msa_seqs,
        method.as_deref(),
        seed,
        qc_policy,
    );

    let success = predict_result?.context("native prediction produced no structure: a complete input-bound preprocess bundle is required")?;
    let record_dir = out_dir.join(&success.record_id);
    let marker = record_dir.join("boltr_predict_complete.txt");
    let info = serde_json::json!({
        "record_id": &success.record_id,
        "status": "predict_step_complete",
        "engine": "native",
        "structure_source": "native_diffusion",
        "confidence_coordinate_source": match qc_policy {
            QcPolicy::Advisory => "native_diffusion_unrelaxed_matched_to_exported_coords",
            QcPolicy::Relax | QcPolicy::Strict => "native_diffusion_before_optional_qc_relaxation",
        },
        "qc_policy": qc_policy.as_str(),
        "precision": precision.as_str(),
        "fast_kernels": fast_kernels,
        "affinity": affinity,
        "use_potentials": use_potentials,
        "quality_preset": quality_preset,
        "seed": seed,
        "predict_args": pargs,
        "step_scale": step_scale,
        "method_override": method,
        "method_feature_id": success.method_id,
        "checkpoint_sha256": &loaded.checkpoint_sha256,
        "checkpoint_hparams_sha256": &loaded.hparams_sha256,
        "source_checkpoint_sha256": &loaded.source_checkpoint_sha256,
        "effective_diffusion_process_args": &loaded.effective_sampler,
        "device": match loaded.model.var_store().device() {
            tch::Device::Cuda(index) => format!("cuda:{index}"),
            other => format!("{other:?}").to_lowercase(),
        },
        "output_format": output_format.to_string(),
        "selected_sample": success.ranking.selected_sample,
        "exported_model_count": success.exported_model_count,
        "exported_sample_ids": &success.exported_sample_ids,
        "ranking_metric": &success.ranking.ranking_metric,
        "ranking_score": success.ranking.ranking_score,
        "confidence_available": success.ranking.confidence_available,
        "note": &success.source_note
    });
    tokio::fs::write(&marker, serde_json::to_string_pretty(&info)?).await?;
    tracing::info!(path = %marker.display(), "native prediction complete");
    Ok(())
}
