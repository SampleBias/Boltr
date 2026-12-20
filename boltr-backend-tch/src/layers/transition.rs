//! Transition layer (two-layer MLP with SwiGLU)
//!
//! Reference: boltz-reference/src/boltz/model/layers/transition.py

use crate::tch_compat::layer_norm_1d;
use tch::nn::{linear, LinearConfig, Module, Path};
use tch::{Device, Tensor};

/// Transition layer (two-layer MLP with SwiGLU activation)
///
/// This implements a transition block with LayerNorm followed by
/// a two-layer MLP with SwiGLU activation:
///   - norm(x)
///   - silu(fc1(x)) * fc2(x)
///   - fc3(result)
pub struct Transition {
    norm: tch::nn::LayerNorm,
    fc1: tch::nn::Linear,
    fc2: tch::nn::Linear,
    fc3: tch::nn::Linear,
    hidden: i64,
}

impl Transition {
    /// Create a new Transition layer
    ///
    /// # Arguments
    ///
    /// * `path` - VarStore sub-path for this transition block
    /// * `dim` - Input dimension
    /// * `hidden` - Hidden dimension (default: dim * 4)
    /// * `out_dim` - Output dimension (default: dim)
    /// * `device` - Computation device
    pub fn new<'a>(
        path: Path<'a>,
        dim: i64,
        hidden: Option<i64>,
        out_dim: Option<i64>,
        _device: Device,
    ) -> Self {
        let hidden = hidden.unwrap_or(dim * 4);
        let out_dim = out_dim.unwrap_or(dim);

        let norm = layer_norm_1d(path.sub("norm"), dim);

        let fc1 = linear(
            path.sub("fc1"),
            dim,
            hidden,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let fc2 = linear(
            path.sub("fc2"),
            dim,
            hidden,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let fc3 = linear(
            path.sub("fc3"),
            hidden,
            out_dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        Self {
            norm,
            fc1,
            fc2,
            fc3,
            hidden,
        }
    }

    /// Forward pass.
    ///
    /// When `chunk_size` is `Some(c)` and the input has rank >= 3 with `size[1] > c`,
    /// chunks along dimension 1 (e.g., pair outer token axis or MSA depth) to bound
    /// the `[..., 4*dim]` SwiGLU intermediate allocation without changing math.
    pub fn forward(&self, x: &Tensor, chunk_size: Option<i64>) -> Tensor {
        if let Some(chunk) = chunk_size {
            if chunk > 0 && x.dim() >= 3 && x.size()[1] > chunk {
                let outer = x.size()[1];
                let mut pieces = Vec::with_capacity(((outer + chunk - 1) / chunk) as usize);
                let mut start = 0;
                while start < outer {
                    let len = chunk.min(outer - start);
                    pieces.push(self.forward_unchunked(&x.narrow(1, start, len)));
                    start += len;
                }
                return Tensor::cat(&pieces, 1);
            }
        }
        self.forward_unchunked(x)
    }

    fn forward_unchunked(&self, x: &Tensor) -> Tensor {
        let x_normed = self.norm.forward(x);
        let fc1_out = self.fc1.forward(&x_normed);
        let silu_out = fc1_out.silu();
        let fc2_out = self.fc2.forward(&x_normed);
        let gated = silu_out * fc2_out;
        self.fc3.forward(&gated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::nn::VarStore;
    use tch::Kind;

    #[test]
    fn test_transition_forward() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let dim = 128;
        let hidden = 512;
        let batch_size = 2;
        let seq_len = 10;

        let vs = VarStore::new(device);
        let layer = Transition::new(vs.root(), dim, Some(hidden), None, device);

        let x = Tensor::randn(&[batch_size, seq_len, dim], (Kind::Float, device));

        let output = layer.forward(&x, None);

        assert_eq!(output.size(), vec![batch_size, seq_len, dim]);
    }

    #[test]
    fn test_transition_with_out_dim() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let dim = 128;
        let out_dim = 256;
        let batch_size = 2;
        let seq_len = 10;

        let vs = VarStore::new(device);
        let layer = Transition::new(vs.root(), dim, None, Some(out_dim), device);

        let x = Tensor::randn(&[batch_size, seq_len, dim], (Kind::Float, device));

        let output = layer.forward(&x, None);

        assert_eq!(output.size(), vec![batch_size, seq_len, out_dim]);
    }
}
