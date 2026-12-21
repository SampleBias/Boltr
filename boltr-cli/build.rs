//! Embed LibTorch `RUNPATH` (and retain `libtorch_cuda.so` in `DT_NEEDED` on Linux) on `boltr`
//! binaries and tests so `libtorch_cpu.so`, `libc10.so`, and `libtorch_cuda.so` resolve at run time
//! without requiring `LD_LIBRARY_PATH` or `LD_PRELOAD`.
//!
//! Cargo does not pass `DEP_TCH_LIBTORCH_LIB` from `torch-sys` into this crate's build script, so we
//! read `cargo:libtorch_lib=…` from `torch-sys`'s build output across both Cargo < 1.100
//! (`build/torch-sys-<hash>/output`) and Cargo 1.100+ (`build/torch-sys/<hash>/run/stdout`).

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

fn collect_torch_sys_output_files(build_root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let Ok(entries) = fs::read_dir(build_root) else {
        return files;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == "torch-sys" {
            // Cargo 1.100+ layout: build/torch-sys/<hash>/run/stdout (or output).
            if let Ok(sub_entries) = fs::read_dir(&path) {
                for sub in sub_entries.flatten() {
                    let sub_path = sub.path();
                    if !sub_path.is_dir() {
                        continue;
                    }
                    for rel in ["run/stdout", "output"] {
                        let cand = sub_path.join(rel);
                        if cand.is_file() {
                            files.push(cand);
                            break;
                        }
                    }
                }
            }
        } else if name.starts_with("torch-sys-") {
            // Cargo < 1.100 layout: build/torch-sys-<hash>/output.
            let cand = path.join("output");
            if cand.is_file() {
                files.push(cand);
            }
        }
    }
    files.sort_by(|a, b| {
        let ma = fs::metadata(a)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let mb = fs::metadata(b)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        mb.cmp(&ma).then_with(|| a.cmp(b))
    });
    files
}

fn lib_dirs_from_torch_sys_outputs(build_root: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut download_layout = Vec::new();
    let mut other = Vec::new();
    for out_file in collect_torch_sys_output_files(build_root) {
        let Ok(text) = fs::read_to_string(&out_file) else {
            continue;
        };
        println!("cargo:rerun-if-changed={}", out_file.display());
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("cargo:libtorch_lib=") else {
                continue;
            };
            let p = PathBuf::from(rest);
            if !p.is_dir() {
                continue;
            }
            if p.to_string_lossy().contains("out/libtorch") {
                download_layout.push(p);
            } else {
                other.push(p);
            }
        }
    }
    (download_layout, other)
}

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

fn resolve_libtorch_lib_dir(build_root: &Path) -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("LIBTORCH_LIB").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(root) = env::var_os("LIBTORCH").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(root).join("lib");
        if p.is_dir() {
            return Some(p);
        }
    }
    let (from_dl, other) = lib_dirs_from_torch_sys_outputs(build_root);
    let use_pytorch_wheel = env::var("LIBTORCH_USE_PYTORCH").ok().as_deref() == Some("1");
    // When both pip and download-libtorch outputs exist after incremental builds, RUNPATH must
    // match the link target or a worker LD_LIBRARY_PATH override causes symbol mismatches.
    if use_pytorch_wheel {
        other
            .into_iter()
            .next()
            .or_else(|| from_dl.into_iter().next())
    } else {
        from_dl
            .into_iter()
            .next()
            .or_else(|| other.into_iter().next())
    }
}

fn main() {
    if env::var_os("CARGO_FEATURE_TCH").is_none() {
        return;
    }
    for var in [
        "LIBTORCH",
        "LIBTORCH_LIB",
        "LIBTORCH_USE_PYTORCH",
        "CARGO_TARGET_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let build_root = out_dir
        .ancestors()
        .find(|p| p.file_name() == Some(OsStr::new("build")))
        .map(Path::to_path_buf)
        .unwrap_or_else(|| {
            let manifest_dir =
                PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
            let profile = env::var("PROFILE").unwrap_or_else(|_| "debug".into());
            let target_root = env::var_os("CARGO_TARGET_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| manifest_dir.join("..").join("target"));
            target_root.join(profile).join("build")
        });

    let Some(lib) = resolve_libtorch_lib_dir(&build_root) else {
        println!(
            "cargo:warning=boltr-cli: could not read LibTorch lib dir from torch-sys build output under {} — run `boltr` with `LD_LIBRARY_PATH` set to the PyTorch `lib/` dir, or use `scripts/with_dev_venv.sh`.",
            build_root.display()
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
