//! Protein-geometry QC and conservative coordinate relaxation for predicted structures.
//!
//! The validator works directly on [`crate::StructureV2Tables`] before serialization so every
//! writer sees the same pass/fail decision.

mod geometry;
mod protein;
mod relax;
mod report;
mod spatial;
mod validate;

pub use relax::{relax_structure, RelaxationOutcome};
pub use report::{
    render_qc_text, BackboneBondDistance, ChainBreak, CoordinateError, MissingBackboneAtom,
    PeptideBondDistance, QcReport, QcThresholds, StericClash, TorsionMeasure,
};
pub use validate::validate_structure_qc;

fn coordinate_error(
    structure: &crate::StructureV2Tables,
    exported: &[usize],
) -> Option<CoordinateError> {
    let mut all_zero = !exported.is_empty();
    for &index in exported {
        let atom = &structure.atoms[index];
        if !atom.coords.iter().all(|v| v.is_finite()) {
            return Some(CoordinateError::NonFinite {
                atom_index: index,
                atom_name: atom.name.clone(),
            });
        }
        all_zero &= atom.coords.iter().all(|v| v.abs() <= 1e-12);
    }
    all_zero.then_some(CoordinateError::AllZero)
}
