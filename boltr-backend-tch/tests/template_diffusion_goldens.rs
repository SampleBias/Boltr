#![cfg(feature = "tch-backend")]

use boltr_backend_tch::boltz2::{TemplateFeatures, TemplateV2Module};
use std::{collections::HashMap, path::Path};
use tch::{nn::VarStore, Device, Tensor};

#[test]
fn template_matches_masked_python_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/template_golden/template_module_golden.safetensors");
    let mut vs = VarStore::new(Device::Cpu);
    let model = TemplateV2Module::new(
        vs.root(),
        16,
        8,
        1,
        Some(0.),
        Some(4),
        Some(2),
        None,
        None,
        None,
        None,
        None,
        Device::Cpu,
    );
    vs.load(&path).unwrap();
    let tensors: HashMap<_, _> = Tensor::read_safetensors(path)
        .unwrap()
        .into_iter()
        .collect();
    let get = |name: &str| &tensors[&format!("golden.{name}")];
    let feats = TemplateFeatures {
        template_restype: get("template_restype"),
        template_frame_rot: get("template_frame_rot"),
        template_frame_t: get("template_frame_t"),
        template_mask_frame: get("template_mask_frame"),
        template_cb: get("template_cb"),
        template_ca: get("template_ca"),
        template_mask_cb: get("template_mask_cb"),
        visibility_ids: get("visibility_ids"),
        template_mask: get("template_mask"),
    };
    let actual = model.forward(get("z"), &feats, get("pair"), false);
    assert!(get("bias").abs().max().double_value(&[]) > 0.01);
    assert!(
        actual.allclose(get("bias"), 1e-4, 1e-5, false),
        "template max error {}",
        (actual - get("bias")).abs().max().double_value(&[])
    );
}
