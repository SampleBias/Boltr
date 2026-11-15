//! Helpers aligned with `boltz-reference/src/boltz/model/layers/confidence_utils.py`.
//!
//! Predicted frames are rebuilt for ligand chains and checked against the sampled coordinates
//! before they can act as alignment anchors in pTM / ipTM scoring.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Mul;

use tch::{Device, Kind, Tensor};

/// Boltz `chain_type_ids["PROTEIN"]` / `["NONPOLYMER"]` (`boltz/data/const.py` order).
pub const CHAIN_TYPE_PROTEIN: i64 = 0;
pub const CHAIN_TYPE_NONPOLYMER: i64 = 3;

/// `compute_aggregated_metric(logits, end)` — expected value over softmax bins.
pub fn compute_aggregated_metric(logits: &Tensor, end: f64) -> Tensor {
    let num_bins = *logits.size().last().expect("logits rank");
    let bin_width = end / num_bins as f64;
    let device = logits.device();
    let bounds = Tensor::arange(num_bins, (Kind::Float, device))
        .g_mul_scalar(bin_width)
        .g_add_scalar(0.5 * bin_width);
    let probs = logits.softmax(-1, Kind::Float);
    let n = probs.dim() as usize;
    let mut view_shape = vec![1i64; n];
    view_shape[n - 1] = num_bins;
    let bounds = bounds.view(view_shape.as_slice());
    probs
        .mul(&bounds)
        .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
}

fn tm_function(d: &Tensor, n_res: &Tensor) -> Tensor {
    let d0 = n_res
        .clamp_min(19.0)
        .g_sub_scalar(15.0)
        .pow_tensor_scalar(1.0 / 3.0)
        .g_mul_scalar(1.24)
        .g_sub_scalar(1.8);
    let ratio = d / d0;
    Tensor::ones_like(&ratio) / (Tensor::ones_like(&ratio) + ratio.pow_tensor_scalar(2.0))
}

/// Inference `compute_frame_pred`: frames `[B, mult, N_token, 3]` and validity `[B, mult, N_token]`.
///
/// Polymer frames use the featurizer's indices. Each ligand atom uses its two nearest atoms
/// in the same chain, in reference order `[nearest neighbor, self, next neighbor]`. Explicit
/// atom/token mappings preserve identities even when chains or padding are not contiguous.
#[allow(clippy::too_many_arguments)]
fn compute_frame_pred(
    x_preds: &Tensor,
    frames_idx_true: &Tensor,
    asym_id: &Tensor,
    mol_type: &Tensor,
    token_pad_mask: &Tensor,
    atom_pad_mask: &Tensor,
    atom_to_token: &Tensor,
    multiplicity: i64,
) -> (Tensor, Tensor) {
    assert!(multiplicity > 0, "frame multiplicity must be positive");
    let (b, n_tok) = token_pad_mask
        .size2()
        .expect("token_pad_mask must be [B, N_token]");
    let (_, n_atom) = atom_pad_mask
        .size2()
        .expect("atom_pad_mask must be [B, N_atom]");
    assert!(
        n_atom > 0,
        "predicted frames require at least one atom slot"
    );
    assert_eq!(atom_pad_mask.size(), [b, n_atom]);
    assert_eq!(x_preds.size(), [b * multiplicity, n_atom, 3]);
    assert_eq!(frames_idx_true.size(), [b, n_tok, 3]);
    assert_eq!(asym_id.size(), [b, n_tok]);
    assert_eq!(mol_type.size(), [b, n_tok]);
    assert_eq!(atom_to_token.size(), [b, n_atom, n_tok]);
    let device = x_preds.device();
    let coords = x_preds.to_kind(Kind::Float);
    let frames_idx_pred = frames_idx_true
        .repeat_interleave_self_int(multiplicity, Some(0), None)
        .view([b, multiplicity, n_tok, 3]);
    let frame_available = Tensor::ones([b, n_tok], (Kind::Bool, device));

    for batch in 0..b {
        let ligand_tokens = mol_type
            .get(batch)
            .eq(CHAIN_TYPE_NONPOLYMER)
            .logical_and(&token_pad_mask.get(batch).gt(0));
        let chain_ids = asym_id
            .get(batch)
            .masked_select(&ligand_tokens)
            .to_device(Device::Cpu);
        let chain_ids: BTreeSet<i64> = Vec::<i64>::try_from(&chain_ids)
            .expect("ligand chain ids must be int64")
            .into_iter()
            .collect();
        for chain in chain_ids {
            let token_indices = ligand_tokens
                .logical_and(&asym_id.get(batch).eq(chain))
                .nonzero()
                .squeeze_dim(1);
            let chain_mapping = atom_to_token.get(batch).index_select(1, &token_indices);
            let atom_indices = chain_mapping
                .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
                .gt(0)
                .logical_and(&atom_pad_mask.get(batch).gt(0))
                .nonzero()
                .squeeze_dim(1);
            let count = atom_indices.size()[0];
            let available = if count < 3 {
                // Ions and two-atom molecules cannot define a local frame, even if the input
                // happens to contain indices pointing at some other chain's atoms.
                Tensor::zeros([token_indices.size()[0]], (Kind::Bool, device))
            } else {
                let mapping = chain_mapping.index_select(0, &atom_indices);
                // Boltz ligand tokenization has one token per atom. Reject missing or ambiguous
                // mappings rather than silently borrowing a different token's frame.
                let available = mapping
                    .sum_dim_intlist(&[0i64][..], false, Kind::Float)
                    .eq(1);
                let centers = mapping.argmax(0, false);
                let chain_coords = coords
                    .narrow(0, batch * multiplicity, multiplicity)
                    .index_select(1, &atom_indices);
                // Match the reference distance calculation and full sort, including its tie
                // handling, instead of substituting cdist / topk with different rounding.
                let delta = chain_coords.unsqueeze(1) - chain_coords.unsqueeze(2);
                let distances = delta
                    .pow_tensor_scalar(2)
                    .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
                    .sqrt();
                let neighbors = distances.sort(-1, false).1;
                let local_frames = Tensor::cat(
                    &[
                        neighbors.narrow(2, 1, 1),
                        neighbors.narrow(2, 0, 1),
                        neighbors.narrow(2, 2, 1),
                    ],
                    2,
                )
                .index_select(1, &centers);
                let global_frames = atom_indices
                    .index_select(0, &local_frames.reshape([-1]))
                    .view([multiplicity, token_indices.size()[0], 3]);
                let _ = frames_idx_pred
                    .get(batch)
                    .index_copy_(1, &token_indices, &global_frames);
                available
            };
            let _ = frame_available
                .get(batch)
                .index_copy_(0, &token_indices, &available);
        }
    }

    let indices = frames_idx_pred.view([b * multiplicity, n_tok * 3]);
    let in_bounds = indices
        .ge(0)
        .logical_and(&indices.lt(n_atom))
        .view([b * multiplicity, n_tok, 3])
        .all_dim(-1, false);
    // Invalid/padded indices are masked out below; clamp only to make the gather safe.
    let safe_indices = indices.clamp(0, n_atom - 1);
    let frame_coords = coords
        .gather(
            1,
            &safe_indices.unsqueeze(-1).expand([-1, -1, 3], true),
            false,
        )
        .view([b * multiplicity, n_tok, 3, 3]);
    let atoms_present = atom_pad_mask
        .repeat_interleave_self_int(multiplicity, Some(0), None)
        .gather(1, &safe_indices, false)
        .gt(0)
        .view([b * multiplicity, n_tok, 3])
        .all_dim(-1, false);
    let v1 = frame_coords.select(2, 1) - frame_coords.select(2, 0);
    let v2 = frame_coords.select(2, 1) - frame_coords.select(2, 2);
    let norm1 = v1.norm_scalaropt_dim(2, &[-1i64][..], true);
    let norm2 = v2.norm_scalaropt_dim(2, &[-1i64][..], true);
    let cosine = ((&v1 / (&norm1 + 1e-6)) * (&v2 / (&norm2 + 1e-6))).sum_dim_intlist(
        &[-1i64][..],
        false,
        Kind::Float,
    );
    let valid = cosine
        .abs()
        .lt(0.9063)
        .logical_and(&norm1.squeeze_dim(-1).gt(1e-2))
        .logical_and(&norm2.squeeze_dim(-1).gt(1e-2))
        .logical_and(
            &frame_coords
                .isfinite()
                .all_dim(-1, false)
                .all_dim(-1, false),
        )
        .logical_and(&in_bounds)
        .logical_and(&atoms_present)
        .logical_and(&frame_available.repeat_interleave_self_int(multiplicity, Some(0), None))
        .logical_and(
            &token_pad_mask
                .repeat_interleave_self_int(multiplicity, Some(0), None)
                .gt(0),
        )
        .to_kind(Kind::Float);
    (frames_idx_pred, valid.view([b, multiplicity, n_tok]))
}

/// `compute_ptms` — `boltz.model.layers.confidence_utils`.
#[allow(clippy::too_many_arguments)]
pub fn compute_ptms(
    pae_logits: &Tensor,
    x_preds: &Tensor,
    frames_idx: &Tensor,
    asym_id: &Tensor,
    mol_type: &Tensor,
    token_pad_mask: &Tensor,
    atom_pad_mask: &Tensor,
    atom_to_token: &Tensor,
    multiplicity: i64,
) -> (
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    BTreeMap<i64, BTreeMap<i64, Tensor>>,
) {
    let (_, mask_collinear_pred) = compute_frame_pred(
        x_preds,
        frames_idx,
        asym_id,
        mol_type,
        token_pad_mask,
        atom_pad_mask,
        atom_to_token,
        multiplicity,
    );

    let mask_pad = token_pad_mask.repeat_interleave_self_int(multiplicity, Some(0), None);
    let n = mask_collinear_pred.size()[2];
    let maski = mask_collinear_pred.reshape(&[-1, n]);

    // Only the alignment anchor (row) needs a valid frame. Keep all real target tokens
    // (columns), including ions, as in the reference; a column mask would change TM scores.
    let pad_pair = mask_pad.unsqueeze(1) * mask_pad.unsqueeze(2);
    let pair_mask_ptm = maski.unsqueeze(2) * &pad_pair;

    let asym_r = asym_id.repeat_interleave_self_int(multiplicity, Some(0), None);
    let ne = asym_r.unsqueeze(2).ne_tensor(&asym_r.unsqueeze(1));
    let pair_mask_iptm = maski.unsqueeze(2) * ne.to_kind(Kind::Float) * &pad_pair;

    let num_bins = *pae_logits.size().last().expect("pae bins");
    let bin_width = 32.0 / num_bins as f64;
    let device = pae_logits.device();
    let pae_value = Tensor::arange(num_bins, (Kind::Float, device))
        .g_mul_scalar(bin_width)
        .g_add_scalar(0.5 * bin_width)
        .unsqueeze(0);
    let n_res = mask_pad.sum_dim_intlist(&[-1i64][..], true, Kind::Float);
    let tm_w = tm_function(&pae_value, &n_res);
    let tm_value = tm_w.unsqueeze(1).unsqueeze(2);
    let probs = pae_logits.softmax(-1, Kind::Float);
    let tm_expected_value = probs
        .mul(&tm_value)
        .sum_dim_intlist(&[-1i64][..], false, Kind::Float);

    let ptm = tm_expected_value.multiply(&pair_mask_ptm).sum_dim_intlist(
        &[-1i64][..],
        false,
        Kind::Float,
    ) / (pair_mask_ptm.sum_dim_intlist(&[-1i64][..], false, Kind::Float) + 1e-5);
    let ptm = ptm.max_dim(1, false).0;

    let iptm = tm_expected_value.multiply(&pair_mask_iptm).sum_dim_intlist(
        &[-1i64][..],
        false,
        Kind::Float,
    ) / (pair_mask_iptm.sum_dim_intlist(&[-1i64][..], false, Kind::Float) + 1e-5);
    let iptm = iptm.max_dim(1, false).0;

    let token_type = mol_type
        .repeat_interleave_self_int(multiplicity, Some(0), None)
        .to_kind(Kind::Float);
    let is_ligand = token_type
        .eq_tensor(&Tensor::from(CHAIN_TYPE_NONPOLYMER as f64).to_device(token_type.device()));
    let is_protein = token_type
        .eq_tensor(&Tensor::from(CHAIN_TYPE_PROTEIN as f64).to_device(token_type.device()));

    let ligand_iptm_mask = maski.unsqueeze(2)
        * ne.to_kind(Kind::Float)
        * &pad_pair
        * ((is_ligand.unsqueeze(2) * is_protein.unsqueeze(1))
            + (is_protein.unsqueeze(2) * is_ligand.unsqueeze(1)));
    let protein_iptm_mask = maski.unsqueeze(2)
        * ne.to_kind(Kind::Float)
        * &pad_pair
        * (is_protein.unsqueeze(2) * is_protein.unsqueeze(1));

    let ligand_iptm = (tm_expected_value
        .multiply(&ligand_iptm_mask)
        .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
        / (ligand_iptm_mask.sum_dim_intlist(&[-1i64][..], false, Kind::Float) + 1e-5))
        .max_dim(1, false)
        .0;
    let protein_iptm = ((tm_expected_value.multiply(&protein_iptm_mask)).sum_dim_intlist(
        &[-1i64][..],
        false,
        Kind::Float,
    ) / (protein_iptm_mask.sum_dim_intlist(&[-1i64][..], false, Kind::Float)
        + 1e-5))
        .max_dim(1, false)
        .0;

    let mut pair_chains: BTreeMap<i64, BTreeMap<i64, Tensor>> = BTreeMap::new();
    let asym_cpu = asym_r.to_device(Device::Cpu);
    let flat = asym_cpu.reshape(&[-1]);
    let nuniq = flat.numel();
    let mut uniq_ids = Vec::new();
    for u in 0..nuniq {
        uniq_ids.push(flat.get(u as i64).int64_value(&[]));
    }
    uniq_ids.sort_unstable();
    uniq_ids.dedup();

    for &idx1 in &uniq_ids {
        let mut inner = BTreeMap::new();
        for &idx2 in &uniq_ids {
            let i1 = Tensor::from(idx1).to_device(asym_r.device());
            let i2 = Tensor::from(idx2).to_device(asym_r.device());
            // Reference dict order is [target chain][anchor chain]. PAE is directional.
            let mask_pair_chain = maski.unsqueeze(2)
                * asym_r.unsqueeze(1).eq_tensor(&i1).to_kind(Kind::Float)
                * asym_r.unsqueeze(2).eq_tensor(&i2).to_kind(Kind::Float)
                * &pad_pair;
            let v = ((tm_expected_value.multiply(&mask_pair_chain)).sum_dim_intlist(
                &[-1i64][..],
                false,
                Kind::Float,
            ) / (mask_pair_chain.sum_dim_intlist(&[-1i64][..], false, Kind::Float)
                + 1e-5))
                .max_dim(1, false)
                .0;
            inner.insert(idx2, v);
        }
        pair_chains.insert(idx1, inner);
    }

    (ptm, iptm, ligand_iptm, protein_iptm, pair_chains)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn reference_fixture() -> BTreeMap<String, Tensor> {
        Tensor::read_safetensors(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/confidence_frames_golden/frames.safetensors"),
        )
        .expect("checked-in Boltz confidence frame fixture")
        .into_iter()
        .collect()
    }

    #[test]
    fn predicted_frames_and_all_tm_scores_match_boltz_reference() {
        for device in
            std::iter::once(Device::Cpu).chain(tch::Cuda::is_available().then_some(Device::Cuda(0)))
        {
            eprintln!("checking reference confidence frames on {device:?}");
            let f: BTreeMap<_, _> = reference_fixture()
                .into_iter()
                .map(|(name, tensor)| (name, tensor.to_device(device)))
                .collect();
            let (frames, mask) = compute_frame_pred(
                &f["input.coords"],
                &f["input.frames_idx"],
                &f["input.asym_id"],
                &f["input.mol_type"],
                &f["input.token_pad_mask"],
                &f["input.atom_pad_mask"],
                &f["input.atom_to_token"],
                2,
            );
            assert!(frames.equal(&f["expected.frames"]));
            assert!(mask.equal(&f["expected.mask"]));
            let (ptm, iptm, ligand, protein, pairs) = compute_ptms(
                &f["input.logits"],
                &f["input.coords"],
                &f["input.frames_idx"],
                &f["input.asym_id"],
                &f["input.mol_type"],
                &f["input.token_pad_mask"],
                &f["input.atom_pad_mask"],
                &f["input.atom_to_token"],
                2,
            );
            for (name, actual) in [
                ("ptm", ptm),
                ("iptm", iptm),
                ("ligand_iptm", ligand),
                ("protein_iptm", protein),
            ] {
                let expected = &f[&format!("expected.{name}")];
                assert!(
                    actual.allclose(expected, 1e-5, 1e-7, false),
                    "{device:?} {name}: {actual:?} vs {expected:?}"
                );
            }
            for (chain1, others) in pairs {
                for (chain2, actual) in others {
                    let name = format!("expected.pair_chains_iptm.{chain1}.{chain2}");
                    assert!(
                        actual.allclose(&f[&name], 1e-5, 1e-7, false),
                        "{device:?} {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn ligand_frames_follow_atom_token_identity_under_permutation_and_padding() {
        let f = reference_fixture();
        // Reverse/reorder chains, interleave ligand atoms and padding, and use nonconsecutive
        // chain IDs. The two batch members also have different chain compositions.
        let atoms = Tensor::from_slice(&[11i64, 4, 1, 8, 6, 0, 10, 5, 2, 9, 3, 7]);
        let inverse_atoms = atoms.argsort(0, false);
        let tokens = Tensor::from_slice(&[5i64, 3, 0, 4, 1, 2]);
        let frames_true = f["input.frames_idx"].index_select(1, &tokens);
        let frames_true = inverse_atoms
            .index_select(0, &frames_true.reshape([-1]))
            .view([2, 6, 3]);
        let coords = f["input.coords"].index_select(1, &atoms);
        let token_pad = f["input.token_pad_mask"].index_select(1, &tokens);
        let atom_pad = f["input.atom_pad_mask"].index_select(1, &atoms);
        let mapping = f["input.atom_to_token"]
            .index_select(1, &atoms)
            .index_select(2, &tokens);
        let asym = f["input.asym_id"].index_select(1, &tokens) * -7 + 20;
        let mol_type = f["input.mol_type"].index_select(1, &tokens);
        let (_, mask) = compute_frame_pred(
            &coords,
            &frames_true,
            &asym,
            &mol_type,
            &token_pad,
            &atom_pad,
            &mapping,
            2,
        );
        assert!(mask.equal(&f["expected.mask"].index_select(2, &tokens)));
        let (original_frames, _) = compute_frame_pred(
            &f["input.coords"],
            &f["input.frames_idx"],
            &f["input.asym_id"],
            &f["input.mol_type"],
            &f["input.token_pad_mask"],
            &f["input.atom_pad_mask"],
            &f["input.atom_to_token"],
            2,
        );
        let (permuted_frames, _) = compute_frame_pred(
            &coords,
            &frames_true,
            &asym,
            &mol_type,
            &token_pad,
            &atom_pad,
            &mapping,
            2,
        );
        // Atom ties in the deliberately collinear sample can choose a different frame;
        // compare the nondegenerate sample exactly after undoing the permutation.
        let expected = original_frames.select(1, 0).index_select(1, &tokens);
        let actual = atoms
            .index_select(0, &permuted_frames.select(1, 0).reshape([-1]))
            .view([2, 6, 3]);
        assert!(actual.equal(&expected));
    }

    #[test]
    fn invalid_frames_are_masked_without_unsafe_gathers() {
        let coords = Tensor::from_slice(&[
            0f32,
            0.,
            0.,
            1.,
            0.,
            0.,
            1.,
            1.,
            0.,
            2.,
            0.001,
            0.,
            1.,
            2.,
            0.,
            f32::NAN,
            0.,
            0.,
        ])
        .view([1, 6, 3]);
        let frames = Tensor::from_slice(&[
            0i64, 1, 2, 0, 0, 2, 0, 1, 3, 0, 1, 4, -1, 1, 2, 6, 1, 2, 0, 1, 5, 0, 1, 2,
        ])
        .view([1, 8, 3]);
        let token_pad = Tensor::from_slice(&[1f32, 1., 1., 1., 1., 1., 1., 0.]).view([1, 8]);
        let atom_pad = Tensor::from_slice(&[1f32, 1., 1., 1., 0., 1.]).view([1, 6]);
        let ids = Tensor::zeros([1, 8], (Kind::Int64, Device::Cpu));
        let mapping = Tensor::zeros([1, 6, 8], (Kind::Float, Device::Cpu));
        let (_, mask) = compute_frame_pred(
            &coords, &frames, &ids, &ids, &token_pad, &atom_pad, &mapping, 1,
        );
        assert!(
            mask.equal(&Tensor::from_slice(&[1f32, 0., 0., 0., 0., 0., 0., 0.]).view([1, 1, 8]))
        );
    }

    #[test]
    fn ligand_frames_require_three_real_atoms_and_unambiguous_token_mappings() {
        let f = reference_fixture();
        let atom_pad = f["input.atom_pad_mask"].copy();
        // Removing one ligand atom leaves a two-atom chain; padding must not supply a third.
        let _ = atom_pad.get(0).narrow(0, 5, 1).fill_(0.0);
        let (_, mask) = compute_frame_pred(
            &f["input.coords"],
            &f["input.frames_idx"],
            &f["input.asym_id"],
            &f["input.mol_type"],
            &f["input.token_pad_mask"],
            &atom_pad,
            &f["input.atom_to_token"],
            2,
        );
        assert_eq!(
            mask.get(0)
                .narrow(1, 1, 3)
                .sum(Kind::Float)
                .double_value(&[]),
            0.0
        );
        assert_eq!(
            mask.get(0).select(1, 0).sum(Kind::Float).double_value(&[]),
            2.0
        );

        let mapping = f["input.atom_to_token"].copy();
        // Token 1 now owns two atoms and token 2 owns none. Both must lose their frames.
        let _ = mapping.get(0).get(4).fill_(0.0);
        let _ = mapping.get(0).get(4).narrow(0, 1, 1).fill_(1.0);
        let (_, mask) = compute_frame_pred(
            &f["input.coords"],
            &f["input.frames_idx"],
            &f["input.asym_id"],
            &f["input.mol_type"],
            &f["input.token_pad_mask"],
            &f["input.atom_pad_mask"],
            &mapping,
            2,
        );
        assert_eq!(
            mask.get(0)
                .narrow(1, 1, 2)
                .sum(Kind::Float)
                .double_value(&[]),
            0.0
        );
        assert_eq!(mask.double_value(&[0, 0, 3]), 1.0);
    }

    #[test]
    fn invalid_ion_anchor_cannot_win_sample_ranking_and_all_invalid_scores_are_zero() {
        let coords = Tensor::from_slice(&[
            0f32, 0., 0., 1., 0., 0., 1., 1., 0., 3., 0., 0., 4., 0., 0., 4., 1., 0., 8., 0., 0.,
        ])
        .view([1, 7, 3])
        .repeat([2, 1, 1]);
        // Deliberately give the ion a valid-looking polymer frame: chain size still disqualifies it.
        let frames = Tensor::from_slice(&[0i64, 1, 2, 3, 4, 5, 0, 1, 2]).view([1, 3, 3]);
        let asym = Tensor::from_slice(&[0i64, 1, 2]).view([1, 3]);
        let mol = Tensor::from_slice(&[0i64, 0, 3]).view([1, 3]);
        let token_pad = Tensor::ones([1, 3], (Kind::Float, Device::Cpu));
        let atom_pad = Tensor::ones([1, 7], (Kind::Float, Device::Cpu));
        let mapping = Tensor::from_slice(&[0i64, 0, 0, 1, 1, 1, 2])
            .one_hot(3)
            .to_kind(Kind::Float)
            .unsqueeze(0);
        let logits = Tensor::full([2, 3, 3, 64], -20., (Kind::Float, Device::Cpu));
        let _ = logits.get(0).narrow(2, 63, 1).fill_(20.);
        let _ = logits.get(0).get(2).fill_(-20.);
        let _ = logits.get(0).get(2).narrow(1, 0, 1).fill_(20.);
        let _ = logits.get(1).narrow(2, 2, 1).fill_(20.);
        let (_, iptm, _, _, _) = compute_ptms(
            &logits, &coords, &frames, &asym, &mol, &token_pad, &atom_pad, &mapping, 2,
        );
        assert_eq!(iptm.argmax(0, false).int64_value(&[]), 1);
        // A token-only mask would permit the ion row's first-bin probability to win instead.
        let n_res = Tensor::from_slice(&[3f32, 3.]).view([2, 1]);
        let bins = (Tensor::arange(64, (Kind::Float, Device::Cpu)) + 0.5) * 0.5;
        let expected_tm = (logits.softmax(-1, Kind::Float)
            * tm_function(&bins.unsqueeze(0), &n_res)
                .unsqueeze(1)
                .unsqueeze(2))
        .sum_dim_intlist(&[-1i64][..], false, Kind::Float);
        let interface = Tensor::ones([3, 3], (Kind::Float, Device::Cpu))
            - Tensor::eye(3, (Kind::Float, Device::Cpu));
        let old_iptm = (expected_tm * interface)
            .sum_dim_intlist(&[-1i64][..], false, Kind::Float)
            .max_dim(1, false)
            .0
            / (2.0 + 1e-5);
        assert_eq!(old_iptm.argmax(0, false).int64_value(&[]), 0);

        let (ptm, iptm, ligand, protein, pairs) = compute_ptms(
            &logits,
            &Tensor::zeros_like(&coords),
            &frames,
            &asym,
            &mol,
            &token_pad,
            &atom_pad,
            &mapping,
            2,
        );
        for score in [ptm, iptm, ligand, protein]
            .into_iter()
            .chain(pairs.into_values().flat_map(BTreeMap::into_values))
        {
            assert!(score.equal(&Tensor::zeros_like(&score)));
        }
    }
}
