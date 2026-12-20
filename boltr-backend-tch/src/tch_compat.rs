//! Helpers aligned with **tch 0.27** (`LayerNorm` via `layer_norm` + `LayerNormConfig`, etc.).

use std::borrow::Borrow;
use tch::nn::{layer_norm, LayerNorm, LayerNormConfig, Module, Path};
use tch::Tensor;

pub(crate) const LAYER_NORM_EPS: f64 = 1e-5;

/// Affine LayerNorm over the last dimension, matching Boltz.
pub(crate) fn layer_norm_1d<'a, P: Borrow<Path<'a>>>(path: P, dim: i64) -> LayerNorm {
    layer_norm(
        path,
        vec![dim],
        LayerNormConfig {
            eps: LAYER_NORM_EPS,
            elementwise_affine: true,
            ..Default::default()
        },
    )
}

/// Matches PyTorch `LayerNorm(dim, bias=False)`: VarStore holds only `weight` (no `bias`).
/// `tch::nn::layer_norm` always registers weight+bias when affine; we cannot construct
/// `LayerNorm` with `bs: None` from outside the `tch` crate, so this thin `Module` is used
/// for AdaLN `s_norm` and any other weight-only LayerNorm.
#[derive(Debug)]
pub(crate) struct LayerNormWeightOnly {
    weight: Tensor,
    normalized_shape: Vec<i64>,
}

impl LayerNormWeightOnly {
    pub fn new<'a, P: Borrow<Path<'a>>>(path: P, dim: i64) -> Self {
        let vs = path.borrow();
        let weight = vs.var("weight", &[dim], tch::nn::Init::Const(1.));
        Self {
            weight,
            normalized_shape: vec![dim],
        }
    }
}

impl Module for LayerNormWeightOnly {
    fn forward(&self, xs: &Tensor) -> Tensor {
        Tensor::layer_norm(
            xs,
            self.normalized_shape.as_slice(),
            Some(&self.weight),
            None,
            LAYER_NORM_EPS,
            true,
        )
    }
}

/// Helper function to create a linear layer without bias
///
/// This is used for projections in various modules (e.g., template z_proj, a_proj)
pub(crate) fn linear_no_bias<'a, P: Borrow<tch::nn::Path<'a>>>(
    path: P,
    in_dim: i64,
    out_dim: i64,
) -> tch::nn::Linear {
    tch::nn::linear(
        path,
        in_dim,
        out_dim,
        tch::nn::LinearConfig {
            bias: false,
            ..Default::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{nn::VarStore, Device};

    #[test]
    fn layer_norm_epsilon_is_independent_of_width() {
        let vs = VarStore::new(Device::Cpu);
        for width in [4, 32] {
            let path = vs.root().sub(width.to_string());
            let input = Tensor::from_slice(&[-0.001_f32, 0.001]).repeat([width / 2]);
            let expected = &input / (1.0e-6_f64 + 1.0e-5).sqrt();
            let affine = layer_norm_1d(path.sub("affine"), width);
            let weight_only = LayerNormWeightOnly::new(path.sub("weight_only"), width);
            assert!(affine
                .forward(&input)
                .allclose(&expected, 1e-5, 1e-6, false));
            assert!(weight_only
                .forward(&input)
                .allclose(&expected, 1e-5, 1e-6, false));
        }
    }
}
