//! Preprocess bundle generation for Boltz-compatible inference ([`crate::inference_dataset::load_input`]).
//!
//! - [`bundle`]: copy artifacts from a Boltz staging directory into a flat layout.
//! - [`native`]: minimal protein-only bundle without Python Boltz (placeholder coordinates).

pub mod bundle;
pub mod identity;
pub mod native;
pub mod paths;

pub use bundle::{copy_flat_preprocess_bundle, find_boltz_manifest_path};
pub use identity::{
    sha256_file, verified_bundle_record_id, verified_bundle_record_id_with_msa_limit,
    write_bundle_identity, write_upstream_bundle_identity, BundleSource,
};
pub use native::{
    native_msa_is_resolved, unresolved_native_msa_chains, validate_native_eligible,
    write_native_preprocess_bundle, NativePreprocessError,
};
pub use paths::{
    canonical_yaml_parent, copy_msa_a3m_to_output, preprocess_bundle_ready,
    preprocess_bundle_ready_for_source, preprocess_bundle_ready_with_msa_limit,
    resolve_preprocess_load_dirs,
};
