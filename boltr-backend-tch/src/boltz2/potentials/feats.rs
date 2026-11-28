//! Optional batch tensors for inference potentials (`feats` dict in Boltz collate).
//!
//! Keys mirror `boltz-reference/src/boltz/model/potentials/potentials.py` `compute_args`.

use tch::Tensor;

/// Subset of collate `feats` required by `get_potentials(..., boltz2=True)`.
///
/// Batch dimension is the leading dimension of each tensor (`[B, …]`). Callers may pass only
/// the tensors they have; missing entries skip the corresponding potential branches (empty index).
#[derive(Debug, Default, Clone)]
pub struct PotentialBatchFeats<'a> {
    pub atom_to_token: Option<&'a Tensor>,
    pub asym_id: Option<&'a Tensor>,
    pub atom_pad_mask: Option<&'a Tensor>,
    pub ref_element: Option<&'a Tensor>,
    pub token_index: Option<&'a Tensor>,
    pub token_to_rep_atom: Option<&'a Tensor>,
    pub symmetric_chain_index: Option<&'a Tensor>,
    pub connected_chain_index: Option<&'a Tensor>,
    pub connected_atom_index: Option<&'a Tensor>,
    pub rdkit_bounds_index: Option<&'a Tensor>,
    pub rdkit_lower_bounds: Option<&'a Tensor>,
    pub rdkit_upper_bounds: Option<&'a Tensor>,
    pub rdkit_bounds_bond_mask: Option<&'a Tensor>,
    pub rdkit_bounds_angle_mask: Option<&'a Tensor>,
    pub stereo_bond_index: Option<&'a Tensor>,
    pub stereo_bond_orientations: Option<&'a Tensor>,
    pub chiral_atom_index: Option<&'a Tensor>,
    pub chiral_atom_orientations: Option<&'a Tensor>,
    pub planar_bond_index: Option<&'a Tensor>,
    pub template_mask_cb: Option<&'a Tensor>,
    pub template_force: Option<&'a Tensor>,
    pub template_cb: Option<&'a Tensor>,
    pub template_force_threshold: Option<&'a Tensor>,
    pub contact_pair_index: Option<&'a Tensor>,
    pub contact_union_index: Option<&'a Tensor>,
    pub contact_negation_mask: Option<&'a Tensor>,
    pub contact_thresholds: Option<&'a Tensor>,
}

impl PotentialBatchFeats<'_> {
    pub(in crate::boltz2) fn has_contact_or_template_restraints(&self) -> bool {
        self.contact_pair_index
            .is_some_and(|pairs| pairs.numel() > 0)
            || (self.template_mask_cb.is_some()
                && self
                    .template_force
                    .is_some_and(|force| force.any().is_nonzero()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind};

    #[test]
    fn distinguishes_unconstrained_batches_from_contacts_and_forced_templates() {
        let mut feats = PotentialBatchFeats::default();
        assert!(!feats.has_contact_or_template_restraints());
        let empty_pairs = Tensor::zeros([1, 2, 0], (Kind::Int64, Device::Cpu));
        let unforced = Tensor::from_slice(&[0.0_f32, 0.0]);
        let forced = Tensor::from_slice(&[0.0_f32, 1.0]);
        let template_mask = Tensor::ones([1, 2, 3], (Kind::Float, Device::Cpu));
        let pairs = Tensor::from_slice(&[2_i64, 4]).view([1, 2, 1]);
        feats.contact_pair_index = Some(&empty_pairs);
        feats.template_force = Some(&forced);
        assert!(!feats.has_contact_or_template_restraints());
        feats.template_mask_cb = Some(&template_mask);
        feats.template_force = Some(&unforced);
        assert!(!feats.has_contact_or_template_restraints());
        feats.template_force = Some(&forced);
        assert!(feats.has_contact_or_template_restraints());
        feats.template_force = Some(&unforced);
        feats.contact_pair_index = Some(&pairs);
        assert!(feats.has_contact_or_template_restraints());
    }
}
