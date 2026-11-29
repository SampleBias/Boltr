#![cfg(feature = "tch-backend")]

#[path = "support/device.rs"]
mod test_device;

use boltr_backend_tch::boltz2::{TemplateFeatures, TemplateV2Module};
use std::{collections::HashMap, path::Path};
use tch::{nn::VarStore, Tensor};

#[test]
fn template_matches_masked_python_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/template_golden/template_module_golden.safetensors");
    let device = test_device::golden_device();
    let mut vs = VarStore::new(device);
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
        device,
    );
    vs.load(&path).unwrap();
    let tensors: HashMap<_, _> = Tensor::read_safetensors(path)
        .unwrap()
        .into_iter()
        .map(|(key, tensor)| (key, tensor.to_device(device)))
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
    let zeros = Tensor::zeros_like(feats.template_mask);
    let empty = TemplateFeatures {
        template_mask: &zeros,
        ..feats
    };
    let dummy_bias = model.forward(get("z"), &empty, get("pair"), false);
    assert!(dummy_bias.equal(&Tensor::zeros_like(&dummy_bias)));
    assert!(vs.variables().values().all(|p| p.device() == device));
    assert_eq!((get("z")).device(), device);
    assert_eq!(actual.device(), device);
    assert!(get("bias").abs().max().double_value(&[]) > 0.01);
    assert!(
        actual.allclose(get("bias"), 1e-4, 1e-5, false),
        "template max error {}",
        (actual - get("bias")).abs().max().double_value(&[])
    );
}

#[test]
fn reverse_diffusion_alignment_recovers_masked_rigid_motion_on_device() {
    use boltr_backend_tch::boltz2::diffusion_geometry::weighted_rigid_align;
    let device = test_device::golden_device();
    let points = Tensor::from_slice(&[
        0_f32, 0., 0., 1., 0., 0., 0., 2., 0., 0., 0., 3., 4., 5., 6.,
    ])
    .view([1, 5, 3])
    .to_device(device);
    let rotation = Tensor::from_slice(&[0_f32, 1., 0., -1., 0., 0., 0., 0., 1.])
        .view([3, 3])
        .to_device(device);
    let target = points.matmul(&rotation) + 7.0;
    let _ = target.narrow(1, 4, 1).fill_(1000.0);
    let mask = Tensor::from_slice(&[1_f32, 1., 1., 1., 0.])
        .view([1, 5])
        .to_device(device);
    let aligned = weighted_rigid_align(&points, &target, &mask, &mask);
    assert_eq!(aligned.device(), device);
    assert!(aligned
        .narrow(1, 0, 4)
        .allclose(&target.narrow(1, 0, 4), 1e-5, 1e-5, false));
}

#[test]
fn reference_conformer_transform_matches_masked_per_space_reference() {
    use boltr_backend_tch::boltz2::diffusion_geometry::augment_reference_conformers;
    let device = test_device::golden_device();
    let floats = |values: &[f32]| Tensor::from_slice(values).to_device(device);
    let points = floats(&[
        1., 0., 1., 3., 0., 1., 9., 0., 1., 2., 4., 6., 7., 5., 0., 0., 0., 0.,
    ])
    .view([6, 3]);
    let uid = Tensor::from_slice(&[0_i64, 0, 0, 1, 2, 0]).to_device(device);
    let resolved = floats(&[1., 1., 0., 0., 1., 0.]);
    let pad = floats(&[1., 1., 1., 1., 1., 0.]);
    let rotations = floats(&[0., 1., 0., -1., 0., 0., 0., 0., 1.])
        .view([1, 3, 3])
        .repeat([3, 1, 1]);
    let translations = floats(&[10., 20., 30.]).view([1, 1, 3]).repeat([3, 1, 1]);
    let expected = floats(&[
        10., 19., 30., 10., 21., 30., 10., 27., 30., 2., 4., 6., 7., 5., 0., 0., 0., 0.,
    ])
    .view([6, 3]);
    let result =
        augment_reference_conformers(&points, &uid, &resolved, &pad, &rotations, &translations);
    assert_eq!(result.device(), device);
    assert!(result.equal(&expected));
}
