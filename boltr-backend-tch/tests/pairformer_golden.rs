//! Numerical golden vs Python `PairformerLayer` (Boltz2 / v2 attention, §5.5 / §7).
//!
//! 1. Generate fixture: `PYTHONPATH=boltz-reference/src python scripts/export_pairformer_golden.py`
//! 2. Opt-in: `BOLTR_RUN_PAIRFORMER_GOLDEN=1 scripts/cargo-tch test -p boltr-backend-tch --features tch-backend pairformer_layer_allclose_python_golden`
//!
//! Default `cargo test` skips the assertion (LibTorch + fixture + numeric tolerance).

use std::path::Path;

use boltr_backend_tch::checkpoint::load_tensor_from_safetensors;
use boltr_backend_tch::PairformerLayer;
use tch::nn::VarStore;
use tch::Device;

fn fixture_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/pairformer_golden/pairformer_layer_golden.safetensors")
}

fn pairformer_golden_requested() -> bool {
    std::env::var("BOLTR_RUN_PAIRFORMER_GOLDEN")
        .map(|v| v == "1")
        .unwrap_or(false)
}

#[test]
fn pairformer_layer_allclose_python_golden() {
    if !pairformer_golden_requested() {
        return;
    }
    tch::maybe_init_cuda();
    let path = fixture_path();
    assert!(
        path.is_file(),
        "missing {}; run scripts/export_pairformer_golden.py",
        path.display()
    );

    let device = Device::Cpu;
    let token_s = 32_i64;
    let token_z = 24_i64;
    let num_heads = 4_i64;

    let mut vs = VarStore::new(device);
    let layer = PairformerLayer::new(
        vs.root().sub("layers").sub("0"),
        token_s,
        token_z,
        Some(num_heads),
        Some(0.0),
        Some(32),
        Some(4),
        Some(false),
        Some(true),
        device,
    );

    vs.load_partial(&path)
        .unwrap_or_else(|e| panic!("VarStore::load_partial {}: {e}", path.display()));

    let s = load_tensor_from_safetensors(&path, "golden.in_s", device).unwrap();
    let z = load_tensor_from_safetensors(&path, "golden.in_z", device).unwrap();
    let mask = load_tensor_from_safetensors(&path, "golden.mask", device).unwrap();
    let pair_mask = load_tensor_from_safetensors(&path, "golden.pair_mask", device).unwrap();
    let s_ref = load_tensor_from_safetensors(&path, "golden.s_out", device).unwrap();
    let z_ref = load_tensor_from_safetensors(&path, "golden.z_out", device).unwrap();

    let (s_rust, z_rust) = layer.forward(&s, &z, &mask, &pair_mask, None, false, false);

    let rtol = 1e-4_f64;
    let atol = 1e-5_f64;
    for (name, a, b) in [("s_out", &s_rust, &s_ref), ("z_out", &z_rust, &z_ref)] {
        let scale = b.abs().max().double_value(&[]).max(1.0);
        let diff = (a - b).abs().max();
        assert!(
            diff.double_value(&[]) < atol + rtol * scale,
            "PairformerLayer golden mismatch ({name}): max_abs_diff={} (rtol={rtol} atol={atol} scale={scale})",
            diff.double_value(&[]),
        );
    }

    // Exercise the same reference weights through hparams -> model -> trunk,
    // including a non-default sequence attention head count (4 instead of 16).
    let mut h: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/hparams/nondefault_native.json")).unwrap();
    h["token_s"] = token_s.into();
    h["token_z"] = token_z.into();
    h["pairformer_args"] = serde_json::json!({"num_blocks":1, "num_heads":num_heads,
        "dropout":0.0, "pairwise_head_width":32, "pairwise_num_heads":4});
    let model =
        boltr_backend_tch::Boltz2Model::from_hparams_json(device, &serde_json::to_vec(&h).unwrap())
            .unwrap();
    let reference: std::collections::HashMap<_, _> = tch::Tensor::read_safetensors(&path)
        .unwrap()
        .into_iter()
        .collect();
    tch::no_grad(|| {
        let mut count = 0;
        for (name, mut tensor) in model.var_store().variables() {
            if let Some(key) = name.strip_prefix("pairformer_module.") {
                tensor.copy_(
                    reference
                        .get(key)
                        .unwrap_or_else(|| panic!("missing {key}")),
                );
                count += 1;
            }
        }
        assert!(count > 10);
    });
    let (configured_s, configured_z) = model.trunk().forward_pairformer(&s, &z, &mask, &pair_mask);
    for (name, actual, expected) in [("s", configured_s, s_ref), ("z", configured_z, z_ref)] {
        let scale = expected.abs().max().double_value(&[]).max(1.0);
        let difference = (actual - expected).abs().max().double_value(&[]);
        assert!(
            difference < atol + rtol * scale,
            "hparams-constructed Pairformer {name} golden mismatch: {difference}"
        );
    }
}
