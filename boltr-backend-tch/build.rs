#[cfg(not(any(feature = "tch-backend", feature = "cuda-kernels")))]
fn main() {}

#[cfg(any(feature = "tch-backend", feature = "cuda-kernels"))]
fn main() {
    #[cfg(feature = "tch-backend")]
    configure_libtorch_runtime_links();

    #[cfg(feature = "cuda-kernels")]
    compile_cuda_kernels();
}

#[cfg(feature = "tch-backend")]
fn configure_libtorch_runtime_links() {
    use std::env;
    use std::ffi::OsStr;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::SystemTime;

    for var in [
        "LIBTORCH",
        "LIBTORCH_LIB",
        "LIBTORCH_USE_PYTORCH",
        "CARGO_TARGET_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let build_root = out_dir
        .ancestors()
        .find(|p| p.file_name() == Some(OsStr::new("build")))
        .map(Path::to_path_buf);

    let lib = resolve_libtorch_lib_dir(build_root.as_deref());
    let Some(lib) = lib else {
        return;
    };

    for dir in collect_runtime_lib_dirs(&lib) {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{}", dir.display());
        println!("cargo:rustc-link-arg-tests=-Wl,-rpath,{}", dir.display());
    }

    // torch-sys 0.27 removed its legacy dummy CUDA symbol; GNU ld's default `--as-needed`
    // otherwise drops `libtorch_cuda.so` from DT_NEEDED and disables CUDA at runtime.
    if lib.join("libtorch_cuda.so").is_file() {
        emit_force_needed_cuda("bins", &lib);
        emit_force_needed_cuda("tests", &lib);
    }

    fn emit_force_needed_cuda(scope: &str, lib: &Path) {
        let lib_str = lib.to_string_lossy();
        if !lib_str.contains(',') {
            println!(
                "cargo:rustc-link-arg-{scope}=-Wl,-L,{lib_str},--no-as-needed,-ltorch_cuda,--as-needed"
            );
        } else {
            println!("cargo:rustc-link-arg-{scope}=-Wl,-L,{}", lib.display());
            println!("cargo:rustc-link-arg-{scope}=-Wl,--no-as-needed");
            println!("cargo:rustc-link-arg-{scope}=-Wl,-ltorch_cuda");
            println!("cargo:rustc-link-arg-{scope}=-Wl,--as-needed");
        }
    }

    fn resolve_libtorch_lib_dir(build_root: Option<&Path>) -> Option<PathBuf> {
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
        let build_root = build_root?;
        let (from_dl, other) = lib_dirs_from_torch_sys_outputs(build_root);
        let use_pytorch_wheel = env::var("LIBTORCH_USE_PYTORCH").ok().as_deref() == Some("1");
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
}

#[cfg(feature = "cuda-kernels")]
fn compile_cuda_kernels() {
    use std::env;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const CUDA_SOURCES: &[&str] = &[
        "cuda/triangle_attention_fwd.cu",
        "cuda/triangle_mult_fused.cu",
    ];

    println!("cargo:rerun-if-changed=cuda/boltr_cuda_kernels.h");
    for src in CUDA_SOURCES {
        println!("cargo:rerun-if-changed={src}");
    }
    for var in ["NVCC", "CUDA_HOME", "CUDA_PATH", "BOLTR_CUDA_ARCHS"] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let nvcc = find_nvcc().unwrap_or_else(|| {
        panic!(
            "boltr-backend-tch feature `cuda-kernels` requires `nvcc` (set NVCC or CUDA_HOME, or build without `--features cuda-kernels`)"
        )
    });

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let archs = env::var("BOLTR_CUDA_ARCHS").unwrap_or_else(|_| "80,86,89,90".to_string());
    let gencode_flags = build_gencode_flags(&archs);

    let mut objects = Vec::with_capacity(CUDA_SOURCES.len());
    for src in CUDA_SOURCES {
        let stem = Path::new(src)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid CUDA source stem");
        let obj = out_dir.join(format!("{stem}.o"));

        let mut cmd = Command::new(&nvcc);
        cmd.args([
            "-c",
            "-O3",
            "-std=c++17",
            "-Icuda",
            "-DBOLTR_CUDA_HAS_SM80=1",
            "-Xcompiler",
            "-fPIC",
        ]);
        for flag in &gencode_flags {
            cmd.arg(flag);
        }
        cmd.arg(src).arg("-o").arg(&obj);

        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn `{}`: {e}", nvcc.display()));
        assert!(
            status.success(),
            "nvcc compilation failed for `{src}` (exit {status})"
        );
        objects.push(obj);
    }

    let archive = out_dir.join("libboltr_cuda_kernels.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&archive);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd
        .status()
        .expect("failed to spawn `ar` to archive libboltr_cuda_kernels.a");
    assert!(
        ar_status.success(),
        "ar failed creating `{}` (exit {ar_status})",
        archive.display()
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=boltr_cuda_kernels");

    if let Some(cuda_lib_dir) = find_cuda_lib_dir(&nvcc) {
        println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=cudart");

    fn find_nvcc() -> Option<PathBuf> {
        if let Some(explicit) = env::var_os("NVCC").filter(|v| !v.is_empty()) {
            let p = PathBuf::from(explicit);
            assert!(
                p.is_file(),
                "NVCC is set to `{}` but that file does not exist",
                p.display()
            );
            return Some(p);
        }
        for var in ["CUDA_HOME", "CUDA_PATH"] {
            if let Some(root) = env::var_os(var).filter(|v| !v.is_empty()) {
                let candidate = PathBuf::from(root).join("bin/nvcc");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        let default_cuda = PathBuf::from("/usr/local/cuda/bin/nvcc");
        if default_cuda.is_file() {
            return Some(default_cuda);
        }
        let path_var = env::var_os("PATH")?;
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join("nvcc");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    fn find_cuda_lib_dir(nvcc: &Path) -> Option<PathBuf> {
        for var in ["CUDA_HOME", "CUDA_PATH"] {
            if let Some(root) = env::var_os(var).filter(|v| !v.is_empty()) {
                let lib64 = PathBuf::from(&root).join("lib64");
                if lib64.is_dir() {
                    return Some(lib64);
                }
            }
        }
        let root = nvcc.parent()?.parent()?;
        for sub in ["lib64", "targets/x86_64-linux/lib", "lib"] {
            let candidate = root.join(sub);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
        None
    }

    fn build_gencode_flags(spec: &str) -> Vec<String> {
        let trimmed = spec.trim();
        assert!(
            !trimmed.is_empty(),
            "BOLTR_CUDA_ARCHS must be a non-empty comma-separated list of integer SM versions >= 80 (e.g. `80,86,89,90`)"
        );
        let mut parsed = Vec::new();
        for raw in trimmed.split(',') {
            let token = raw.trim();
            let sm = token.parse::<u32>().unwrap_or_else(|_| {
                panic!(
                    "invalid BOLTR_CUDA_ARCHS entry `{token}` in `{spec}`; expected comma-separated integers >= 80 (e.g. `80,86,89,90`)"
                )
            });
            assert!(
                sm >= 80,
                "BOLTR_CUDA_ARCHS requires Ampere or newer (sm >= 80) for Tensor-Core kernels, got `{sm}`"
            );
            parsed.push(sm);
        }
        let mut flags = Vec::new();
        for &sm in &parsed {
            flags.push("-gencode".to_string());
            flags.push(format!("arch=compute_{sm},code=sm_{sm}"));
        }
        // Emit PTX for the highest configured architecture for forward JIT compatibility.
        let max_sm = *parsed.iter().max().unwrap();
        flags.push("-gencode".to_string());
        flags.push(format!("arch=compute_{max_sm},code=compute_{max_sm}"));
        flags
    }
}
