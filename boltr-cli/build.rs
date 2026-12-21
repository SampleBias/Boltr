//! Embed LibTorch `RUNPATH` (and retain `libtorch_cuda.so` in `DT_NEEDED` on Linux) on `boltr`
//! binaries and tests so `libtorch_cpu.so`, `libc10.so`, and `libtorch_cuda.so` resolve at run time
//! without requiring `LD_LIBRARY_PATH` or `LD_PRELOAD`.
//!
//! `boltr-cli` depends directly on `torch-sys` (`links = "tch"`), so Cargo guarantees
//! `torch-sys/build.rs` completes before this script and injects `DEP_TCH_LIBTORCH_LIB`.

use std::env;
use std::path::{Path, PathBuf};

fn collect_runtime_lib_dirs(torch_lib: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![torch_lib.to_path_buf()];
    if let Some(site_packages) = torch_lib.parent().and_then(Path::parent) {
        for rel in [
            "nvidia/cu13/lib",
            "nvidia/cuda_runtime/lib",
            "cuda_toolkit/lib",
        ] {
            let cand = site_packages.join(rel);
            if cand.is_dir() && !dirs.contains(&cand) {
                dirs.push(cand);
            }
        }
    }
    dirs
}

fn resolve_libtorch_lib_dir() -> Option<PathBuf> {
    for var in ["DEP_TCH_LIBTORCH_LIB", "LIBTORCH_LIB"] {
        if let Some(dir) = env::var_os(var).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(dir);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    if let Some(root) = env::var_os("LIBTORCH").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(root).join("lib");
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

fn main() {
    if env::var_os("CARGO_FEATURE_TCH").is_none() {
        return;
    }
    for var in [
        "DEP_TCH_LIBTORCH_LIB",
        "LIBTORCH_LIB",
        "LIBTORCH",
        "LIBTORCH_USE_PYTORCH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let Some(lib) = resolve_libtorch_lib_dir() else {
        println!(
            "cargo:warning=boltr-cli: DEP_TCH_LIBTORCH_LIB not set — run `boltr` with `LD_LIBRARY_PATH` set to the PyTorch `lib/` dir, or use `scripts/with_dev_venv.sh`."
        );
        return;
    };

    for dir in collect_runtime_lib_dirs(&lib) {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }

    // torch-sys 0.27 removed its legacy dummy CUDA symbol; GNU ld's default `--as-needed`
    // otherwise drops `libtorch_cuda.so` from DT_NEEDED and disables CUDA at runtime.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && lib.join("libtorch_cuda.so").is_file()
    {
        let lib_str = lib.to_string_lossy();
        if !lib_str.contains(',') {
            println!(
                "cargo:rustc-link-arg=-Wl,-L,{lib_str},--no-as-needed,-ltorch_cuda,--as-needed"
            );
        } else {
            println!("cargo:rustc-link-arg=-Wl,-L,{}", lib.display());
            println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
            println!("cargo:rustc-link-arg=-Wl,-ltorch_cuda");
            println!("cargo:rustc-link-arg=-Wl,--as-needed");
        }
    }
}
