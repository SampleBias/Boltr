//! Load weights from Safetensors into `tch` tensors (checkpoint export is Python-side).

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result};
use safetensors::tensor::{Dtype, Metadata, TensorInfo};
use safetensors::SafeTensors;
use tch::nn::VarStore;
use tch::{Device, Tensor};

fn tensor_from_view(view: safetensors::tensor::TensorView<'_>, device: Device) -> Result<Tensor> {
    let shape: Vec<i64> = view.shape().iter().map(|&d| d as i64).collect();
    let t = match view.dtype() {
        Dtype::F32 => {
            let raw = view.data();
            anyhow::ensure!(
                raw.len() % 4 == 0,
                "corrupt f32 tensor buffer length {}",
                raw.len()
            );
            let floats: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Tensor::from_slice(&floats).view(&*shape).to_device(device)
        }
        Dtype::F64 => {
            let raw = view.data();
            anyhow::ensure!(raw.len() % 8 == 0, "corrupt f64 tensor buffer");
            let vals: Vec<f64> = raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Tensor::from_slice(&vals).view(&*shape).to_device(device)
        }
        Dtype::I64 => {
            let raw = view.data();
            anyhow::ensure!(raw.len() % 8 == 0, "corrupt i64 tensor buffer");
            let vals: Vec<i64> = raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Tensor::from_slice(&vals).view(&*shape).to_device(device)
        }
        other => anyhow::bail!(
            "dtype {:?} not yet supported in safetensors loader; export as f32 from Python for now",
            other
        ),
    };
    Ok(t)
}

/// Load one tensor by name from a `.safetensors` file.
pub fn load_tensor_from_safetensors(path: &Path, name: &str, device: Device) -> Result<Tensor> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes).context("parse safetensors")?;
    let view = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name:?} in {}", path.display()))?;
    tensor_from_view(view, device)
}

/// List tensor names in a safetensors file (for debugging / key alignment).
pub fn list_safetensor_names(path: &Path) -> Result<Vec<String>> {
    let (_, metadata) = read_header(&mut std::fs::File::open(path)?)?;
    let mut names: Vec<_> = metadata.tensors().into_keys().collect();
    names.sort();
    Ok(names)
}

/// Only the bounded header is allocated. Tensor payloads are not copied to host
/// memory for a name/shape audit (important for multi-GB checkpoints).
fn read_header(file: &mut std::fs::File) -> Result<(u64, Metadata)> {
    let size = file.metadata()?.len();
    let mut len = [0u8; 8];
    file.read_exact(&mut len)
        .context("read safetensors header length")?;
    let len = u64::from_le_bytes(len);
    anyhow::ensure!(
        len <= 100_000_000 && len.checked_add(8).is_some_and(|n| n <= size),
        "invalid safetensors header length"
    );
    let mut header = vec![0u8; usize::try_from(len)?];
    file.read_exact(&mut header)?;
    let metadata: Metadata = serde_json::from_slice(&header).context("parse safetensors header")?;
    // Metadata's serde implementation does not validate offsets/shape byte counts.
    let tensors = metadata.tensors();
    let mut ordered: Vec<_> = tensors.iter().collect();
    ordered.sort_by_key(|(_, t)| t.data_offsets);
    let mut end = 0usize;
    for (name, t) in ordered {
        let (start, stop) = t.data_offsets;
        let bytes = t
            .shape
            .iter()
            .try_fold(t.dtype.size(), |n, &d| n.checked_mul(d))
            .context("safetensors tensor shape byte count overflow")?;
        anyhow::ensure!(
            start == end && stop.checked_sub(start) == Some(bytes),
            "invalid safetensors offsets/shape for {name}"
        );
        end = stop;
    }
    anyhow::ensure!(
        (end as u64).checked_add(len + 8) == Some(size),
        "safetensors payload is truncated or contains trailing bytes"
    );
    Ok((len + 8, metadata))
}

#[derive(Debug, Default, serde::Serialize)]
pub struct CheckpointAudit {
    pub model_tensors: usize,
    pub checkpoint_tensors: usize,
    pub missing: Vec<String>,
    pub incompatible: Vec<String>,
    pub unexpected: Vec<String>,
    /// Only duplicate registrations verified byte-for-byte against a used tensor.
    pub verified_aliases: Vec<String>,
}

impl CheckpointAudit {
    pub fn ensure_compatible(&self, reject_unused: bool) -> Result<()> {
        anyhow::ensure!(
            self.missing.is_empty()
                && self.incompatible.is_empty()
                && (!reject_unused || self.unexpected.is_empty()),
            "checkpoint preflight failed (no weights copied): {}",
            serde_json::to_string(self)?
        );
        Ok(())
    }
}

fn expected_dtype(kind: tch::Kind) -> Option<Dtype> {
    match kind {
        tch::Kind::Float => Some(Dtype::F32),
        tch::Kind::Double => Some(Dtype::F64),
        tch::Kind::Int64 => Some(Dtype::I64),
        tch::Kind::Int => Some(Dtype::I32),
        tch::Kind::Bool => Some(Dtype::BOOL),
        _ => None,
    }
}

fn alias_target(name: &str) -> Option<String> {
    if !(name.starts_with("input_embedder.atom_attention_encoder.")
        || name.starts_with("structure_module.score_model."))
    {
        return None;
    }
    for suffix in ["weight", "bias"] {
        if let Some(parent) = name.strip_suffix(&format!(".output_projection.0.{suffix}")) {
            return Some(format!("{parent}.output_projection_linear.{suffix}"));
        }
    }
    None
}

fn identical_payload(
    file: &mut std::fs::File,
    base: u64,
    a: &TensorInfo,
    b: &TensorInfo,
) -> Result<bool> {
    if a.dtype != b.dtype || a.shape != b.shape {
        return Ok(false);
    }
    let len = a.data_offsets.1 - a.data_offsets.0;
    let mut left = [0u8; 65536];
    let mut right = [0u8; 65536];
    for offset in (0..len).step_by(left.len()) {
        let n = (len - offset).min(left.len());
        file.seek(SeekFrom::Start(base + (a.data_offsets.0 + offset) as u64))?;
        file.read_exact(&mut left[..n])?;
        file.seek(SeekFrom::Start(base + (b.data_offsets.0 + offset) as u64))?;
        file.read_exact(&mut right[..n])?;
        if left[..n] != right[..n] {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Non-mutating name, shape and exact dtype audit. Unknown tensors are reported,
/// never assumed to be training-only. Aliases follow the vendored transformer.
pub fn audit_safetensors(path: &Path, vs: &VarStore) -> Result<CheckpointAudit> {
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let (base, metadata) = read_header(&mut file)?;
    let vars = vs.variables();
    let tensors = metadata.tensors();
    let mut report = CheckpointAudit {
        model_tensors: vars.len(),
        checkpoint_tensors: tensors.len(),
        ..Default::default()
    };
    for (name, tensor) in &vars {
        let Some(info) = tensors.get(name) else {
            report.missing.push(name.clone());
            continue;
        };
        let shape: Vec<i64> = info
            .shape
            .iter()
            .map(|&n| i64::try_from(n).unwrap_or(-1))
            .collect();
        if shape != tensor.size() || Some(info.dtype) != expected_dtype(tensor.kind()) {
            report.incompatible.push(format!(
                "{name}: checkpoint {:?} {:?}, model {:?} {:?}",
                info.dtype,
                info.shape,
                tensor.kind(),
                tensor.size()
            ));
        }
    }
    for (name, info) in &tensors {
        if vars.contains_key(name) {
            continue;
        }
        if let Some(target) = alias_target(name).filter(|k| vars.contains_key(k)) {
            if let Some(other) = tensors.get(&target) {
                if identical_payload(&mut file, base, info, other)? {
                    report.verified_aliases.push(format!("{name} = {target}"));
                    continue;
                }
                report
                    .incompatible
                    .push(format!("alias {name} differs from {target}"));
            }
        }
        report.unexpected.push(name.clone());
    }
    report.missing.sort();
    report.incompatible.sort();
    report.unexpected.sort();
    report.verified_aliases.sort();
    Ok(report)
}

/// Keys present in the file but not in `vs` (unused by this graph, or naming mismatch).
pub fn safetensor_names_not_in_var_store(path: &Path, vs: &VarStore) -> Result<Vec<String>> {
    let file_keys: HashSet<String> = list_safetensor_names(path)?.into_iter().collect();
    let var_keys: HashSet<String> = vs.variables().into_keys().collect();
    let mut extra: Vec<String> = file_keys.difference(&var_keys).cloned().collect();
    extra.sort();
    Ok(extra)
}

/// [`VarStore`] parameter names that have **no** tensor in the safetensors file (pre-load check).
pub fn var_store_keys_missing_in_safetensors(path: &Path, vs: &VarStore) -> Result<Vec<String>> {
    let file_keys: HashSet<String> = list_safetensor_names(path)?.into_iter().collect();
    let mut missing: Vec<String> = vs
        .variables()
        .into_keys()
        .filter(|k| !file_keys.contains(k))
        .collect();
    missing.sort();
    Ok(missing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{nn, Kind};

    #[test]
    fn shape_and_dtype_are_checked_independently() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mismatch.safetensors");
        let vs = VarStore::new(Device::Cpu);
        let _w = vs.root().var("weight", &[2, 3], nn::Init::Const(1.0));
        for (shape, dtype) in [(vec![2, 3], Kind::Double), (vec![2, 4], Kind::Float)] {
            Tensor::write_safetensors(
                &[("weight", Tensor::zeros(&shape, (dtype, Device::Cpu)))],
                &path,
            )
            .unwrap();
            let audit = audit_safetensors(&path, &vs).unwrap();
            assert!(audit.missing.is_empty() && audit.unexpected.is_empty());
            assert_eq!(audit.incompatible.len(), 1);
            assert!(audit.ensure_compatible(true).is_err());
        }
    }

    #[test]
    fn name_audit_reads_header_of_sparse_gigabyte_file() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sparse.safetensors");
        let payload = 1usize << 30;
        let header = serde_json::to_vec(&serde_json::json!({"unused":{"dtype":"F32","shape":[payload / 4],"data_offsets":[0,payload]}})).unwrap();
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        // Sparse test file, no gigabyte buffer allocation or payload writes.
        file.set_len((8 + header.len() + payload) as u64).unwrap();
        let report = audit_safetensors(&path, &VarStore::new(Device::Cpu)).unwrap();
        assert_eq!(report.unexpected, ["unused"]);
        assert_eq!(list_safetensor_names(&path).unwrap(), ["unused"]);
    }

    #[test]
    fn audit_reports_all_mismatches_without_mutating_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.safetensors");
        let vs = VarStore::new(Device::Cpu);
        let weight = vs.root().var("weight", &[2, 3], nn::Init::Const(7.0));
        let _missing = vs.root().var("missing", &[1], nn::Init::Const(1.0));
        Tensor::write_safetensors(
            &[
                ("weight", Tensor::zeros([2, 4], (Kind::Double, Device::Cpu))),
                (
                    "unknown_inference.weight",
                    Tensor::zeros([1], (Kind::Float, Device::Cpu)),
                ),
            ],
            &path,
        )
        .unwrap();
        let report = audit_safetensors(&path, &vs).unwrap();
        assert_eq!(report.missing, ["missing"]);
        assert_eq!(report.unexpected, ["unknown_inference.weight"]);
        assert_eq!(report.incompatible.len(), 1);
        assert!(report.incompatible[0].contains("F64"));
        assert!(report.ensure_compatible(false).is_err());
        assert_eq!(weight.sum(Kind::Float).double_value(&[]), 42.0);
    }

    #[test]
    fn accepts_only_identical_known_reference_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("aliases.safetensors");
        let vs = VarStore::new(Device::Cpu);
        let parent = "structure_module.score_model.token_transformer.layers.0";
        let path_root = parent.split('.').fold(vs.root(), |p, s| p.sub(s));
        let _weight =
            path_root
                .sub("output_projection_linear")
                .var("weight", &[2, 2], nn::Init::Const(1.0));
        let main = format!("{parent}.output_projection_linear.weight");
        let alias = format!("{parent}.output_projection.0.weight");
        for same in [true, false] {
            Tensor::write_safetensors(
                &[
                    (
                        main.as_str(),
                        Tensor::ones([2, 2], (Kind::Float, Device::Cpu)),
                    ),
                    (
                        alias.as_str(),
                        Tensor::full(
                            [2, 2],
                            if same { 1.0 } else { 2.0 },
                            (Kind::Float, Device::Cpu),
                        ),
                    ),
                ],
                &path,
            )
            .unwrap();
            let report = audit_safetensors(&path, &vs).unwrap();
            assert_eq!(report.ensure_compatible(true).is_ok(), same);
            assert_eq!(report.verified_aliases.len(), usize::from(same));
        }
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(12).unwrap();
        assert!(audit_safetensors(&path, &vs).is_err());
        use std::io::Write;
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&u64::MAX.to_le_bytes()).unwrap();
        assert!(audit_safetensors(&path, &vs).is_err());
    }

    #[test]
    fn malformed_payload_offsets_and_trailing_bytes_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corrupt.safetensors");
        let vs = VarStore::new(Device::Cpu);
        let _weight = vs.root().var("weight", &[1], nn::Init::Const(1.0));
        for (shape, offsets, len) in [
            (vec![1], vec![0, 4], 5),
            (vec![2], vec![0, 4], 4),
            (vec![1], vec![1, 5], 5),
        ] {
            let header = serde_json::to_vec(
                &serde_json::json!({"weight":{"dtype":"F32","shape":shape,"data_offsets":offsets}}),
            )
            .unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(vec![0u8; len]);
            std::fs::write(&path, bytes).unwrap();
            assert!(audit_safetensors(&path, &vs).is_err());
        }
    }
}
