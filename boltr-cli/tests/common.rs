//! Shared helpers for `boltr-cli` integration tests.

use std::path::Path;

/// Keep test scratch files in Cargo's target directory, including out-of-tree builds.
pub fn test_temp_root() -> &'static Path {
    Path::new(env!("CARGO_TARGET_TMPDIR"))
}
