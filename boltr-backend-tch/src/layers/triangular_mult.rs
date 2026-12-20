//! Triangular multiplication layers (TriangleMultiplicationOutgoing/Incoming)
//!
//! Reference: boltz-reference/src/boltz/model/layers/triangular_mult.py.
//! `use_kernels=false` keeps exact FP32 einsum; `use_kernels=true` dispatches to fused CUDA
//! gate-pack/transpose-LayerNorm kernels when compiled with `--features cuda-kernels`, or
//! batched LibTorch GEMM otherwise.

use crate::cuda_kernels::{
    self, try_mul_sigmoid, try_triangle_mult_gate_pack, try_triangle_mult_transpose_layernorm,
    KernelFallback,
};
use crate::tch_compat::layer_norm_1d;
use tch::nn::{linear, LinearConfig, Module, Path};
use tch::{Device, Kind, Tensor};

#[allow(clippy::too_many_arguments)]
fn try_forward_tri_mul_cuda(
    x_normed: &Tensor,
    mask: &Tensor,
    p_in: &tch::nn::Linear,
    g_in: &tch::nn::Linear,
    norm_out: &tch::nn::LayerNorm,
    p_out: &tch::nn::Linear,
    g_out: &tch::nn::Linear,
    incoming: bool,
) -> Option<Tensor> {
    if !cuda_kernels::is_compiled() || !x_normed.device().is_cuda() {
        return None;
    }
    let (Some(norm_w), Some(norm_b)) = (norm_out.ws.as_ref(), norm_out.bs.as_ref()) else {
        return None;
    };
    let orig_kind = x_normed.kind();
    let x_proj = p_in.forward(x_normed);
    let x_gate = g_in.forward(x_normed);
    let mask_typed = if mask.kind() == orig_kind {
        mask.shallow_clone()
    } else {
        mask.to_kind(orig_kind)
    };
    let (a_bd, b_bd) = match try_triangle_mult_gate_pack(&x_proj, &x_gate, &mask_typed) {
        Ok(pair) => pair,
        Err(KernelFallback::CudaError(code)) => {
            panic!("boltr CUDA tri_mul_gate_pack kernel failed (cudaError_t={code})");
        }
        Err(_) => return None,
    };
    drop(x_proj);
    drop(x_gate);

    let ab_size = a_bd.size();
    let (b, d, n) = (ab_size[0], ab_size[1], ab_size[2]);
    let a3 = a_bd.reshape([b * d, n, n]);
    let b3 = b_bd.reshape([b * d, n, n]);
    // Contiguous [B*D, N, N] inputs let cuBLAS apply OP_T natively without extra copies.
    let c3 = if incoming {
        a3.transpose(1, 2).bmm(&b3)
    } else {
        a3.bmm(&b3.transpose(1, 2))
    };
    drop(a3);
    drop(b3);
    drop(a_bd);
    drop(b_bd);

    let c_bd = c3.reshape([b, d, n, n]);
    let x_normed_out = match try_triangle_mult_transpose_layernorm(
        &c_bd,
        norm_w,
        norm_b,
        crate::tch_compat::LAYER_NORM_EPS,
    ) {
        Ok(t) => t,
        Err(KernelFallback::CudaError(code)) => {
            panic!("boltr CUDA tri_mul_transpose_layernorm kernel failed (cudaError_t={code})");
        }
        Err(_) => norm_out.forward(&c_bd.permute([0, 2, 3, 1])),
    };
    drop(c_bd);

    let x_proj_out = p_out.forward(&x_normed_out);
    let x_gate_out = g_out.forward(x_normed);
    match try_mul_sigmoid(&x_proj_out, &x_gate_out) {
        Ok(out) => Some(out),
        Err(KernelFallback::CudaError(code)) => {
            panic!("boltr CUDA mul_sigmoid kernel failed (cudaError_t={code})");
        }
        Err(_) => Some(x_proj_out * x_gate_out.sigmoid()),
    }
}

/// Triangle Multiplication Outgoing layer
///
/// This implements the "outgoing" triangle multiplication operation.
/// The operation computes pairwise updates using the outgoing edges of a triangle.
///
/// For input x of shape [B, N, N, D]:
///   1. Apply LayerNorm and gate projection
///   2. Split into a and b (each shape [B, N, N, D/2])
///   3. Compute einsum("bikd,bjkd->bijd", a, b) to get [B, N, N, D]
///   4. Apply output gating and projection
pub struct TriangleMultiplicationOutgoing {
    norm_in: tch::nn::LayerNorm,
    p_in: tch::nn::Linear,
    g_in: tch::nn::Linear,
    norm_out: tch::nn::LayerNorm,
    p_out: tch::nn::Linear,
    g_out: tch::nn::Linear,
    dim: i64,
}

impl TriangleMultiplicationOutgoing {
    /// Create a new TriangleMultiplicationOutgoing layer
    ///
    /// # Arguments
    ///
    /// * `path` - VarStore sub-path for this layer
    /// * `dim` - Dimension of the input/output (default 128)
    /// * `device` - Computation device
    pub fn new<'a>(path: Path<'a>, dim: Option<i64>, _device: Device) -> Self {
        let dim = dim.unwrap_or(128);

        let norm_in = layer_norm_1d(path.sub("norm_in"), dim);

        let p_in = linear(
            path.sub("p_in"),
            dim,
            2 * dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let g_in = linear(
            path.sub("g_in"),
            dim,
            2 * dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let norm_out = layer_norm_1d(path.sub("norm_out"), dim);

        let p_out = linear(
            path.sub("p_out"),
            dim,
            dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let g_out = linear(
            path.sub("g_out"),
            dim,
            dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        Self {
            norm_in,
            p_in,
            g_in,
            norm_out,
            p_out,
            g_out,
            dim,
        }
    }

    /// Forward pass (`use_kernels=false` keeps exact FP32 einsum; `true` uses fused CUDA or batched GEMM).
    pub fn forward(&self, x: &Tensor, mask: &Tensor, use_kernels: bool) -> Tensor {
        let orig_kind = x.kind();
        let x_normed = self.norm_in.forward(x);
        if use_kernels {
            if let Some(out) = try_forward_tri_mul_cuda(
                &x_normed,
                mask,
                &self.p_in,
                &self.g_in,
                &self.norm_out,
                &self.p_out,
                &self.g_out,
                false,
            ) {
                return out;
            }
        }
        let x_in = x_normed.shallow_clone();

        let x_proj = self.p_in.forward(&x_normed);
        let x_gate = self.g_in.forward(&x_normed).sigmoid();
        let x = x_proj * x_gate;

        let mask_expanded = mask.unsqueeze(-1).to_kind(orig_kind);
        let x = x * mask_expanded;

        let chunks = x.chunk(2, -1);
        let a = &chunks[0];
        let b = &chunks[1];

        let x_triangular = if use_kernels {
            // Batched GEMM layout for "bikd,bjkd->bijd" in native dtype (FP32 accum on BF16 TC).
            a.permute([0, 3, 1, 2])
                .matmul(&b.permute([0, 3, 2, 1]))
                .permute([0, 2, 3, 1])
        } else {
            let a_float = a.to_kind(Kind::Float);
            let b_float = b.to_kind(Kind::Float);
            Tensor::einsum("bikd,bjkd->bijd", &[&a_float, &b_float], None::<i64>).to_kind(orig_kind)
        };

        let x_normed_out = self.norm_out.forward(&x_triangular);
        let x_proj_out = self.p_out.forward(&x_normed_out);
        let x_gate_out = self.g_out.forward(&x_in).sigmoid();
        x_proj_out * x_gate_out
    }
}

/// Triangle Multiplication Incoming layer
///
/// This implements the "incoming" triangle multiplication operation.
/// The operation computes pairwise updates using the incoming edges of a triangle.
///
/// For input x of shape [B, N, N, D]:
///   1. Apply LayerNorm and gate projection
///   2. Split into a and b (each shape [B, N, N, D/2])
///   3. Compute einsum("bkid,bkjd->bijd", a, b) to get [B, N, N, D]
///   4. Apply output gating and projection
pub struct TriangleMultiplicationIncoming {
    norm_in: tch::nn::LayerNorm,
    p_in: tch::nn::Linear,
    g_in: tch::nn::Linear,
    norm_out: tch::nn::LayerNorm,
    p_out: tch::nn::Linear,
    g_out: tch::nn::Linear,
    dim: i64,
}

impl TriangleMultiplicationIncoming {
    /// Create a new TriangleMultiplicationIncoming layer
    ///
    /// # Arguments
    ///
    /// * `path` - VarStore sub-path for this layer
    /// * `dim` - Dimension of the input/output (default 128)
    /// * `device` - Computation device
    pub fn new<'a>(path: Path<'a>, dim: Option<i64>, _device: Device) -> Self {
        let dim = dim.unwrap_or(128);

        let norm_in = layer_norm_1d(path.sub("norm_in"), dim);

        let p_in = linear(
            path.sub("p_in"),
            dim,
            2 * dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let g_in = linear(
            path.sub("g_in"),
            dim,
            2 * dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let norm_out = layer_norm_1d(path.sub("norm_out"), dim);

        let p_out = linear(
            path.sub("p_out"),
            dim,
            dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let g_out = linear(
            path.sub("g_out"),
            dim,
            dim,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        Self {
            norm_in,
            p_in,
            g_in,
            norm_out,
            p_out,
            g_out,
            dim,
        }
    }

    /// Forward pass (`use_kernels=false` keeps exact FP32 einsum; `true` uses fused CUDA or batched GEMM).
    pub fn forward(&self, x: &Tensor, mask: &Tensor, use_kernels: bool) -> Tensor {
        let orig_kind = x.kind();
        let x_normed = self.norm_in.forward(x);
        if use_kernels {
            if let Some(out) = try_forward_tri_mul_cuda(
                &x_normed,
                mask,
                &self.p_in,
                &self.g_in,
                &self.norm_out,
                &self.p_out,
                &self.g_out,
                true,
            ) {
                return out;
            }
        }
        let x_in = x_normed.shallow_clone();

        let x_proj = self.p_in.forward(&x_normed);
        let x_gate = self.g_in.forward(&x_normed).sigmoid();
        let x = x_proj * x_gate;

        let mask_expanded = mask.unsqueeze(-1).to_kind(orig_kind);
        let x = x * mask_expanded;

        let chunks = x.chunk(2, -1);
        let a = &chunks[0];
        let b = &chunks[1];

        let x_triangular = if use_kernels {
            // Batched GEMM layout for "bkid,bkjd->bijd" in native dtype (FP32 accum on BF16 TC).
            a.permute([0, 3, 2, 1])
                .matmul(&b.permute([0, 3, 1, 2]))
                .permute([0, 2, 3, 1])
        } else {
            let a_float = a.to_kind(Kind::Float);
            let b_float = b.to_kind(Kind::Float);
            Tensor::einsum("bkid,bkjd->bijd", &[&a_float, &b_float], None::<i64>).to_kind(orig_kind)
        };

        let x_normed_out = self.norm_out.forward(&x_triangular);
        let x_proj_out = self.p_out.forward(&x_normed_out);
        let x_gate_out = self.g_out.forward(&x_in).sigmoid();
        x_proj_out * x_gate_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::nn::VarStore;

    #[test]
    fn test_triangular_mult_outgoing_forward() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let dim = 128;
        let batch_size = 2;
        let seq_len = 10;

        let vs = VarStore::new(device);
        let layer = TriangleMultiplicationOutgoing::new(vs.root(), Some(dim), device);

        let x = Tensor::randn(&[batch_size, seq_len, seq_len, dim], (Kind::Float, device));
        let mask = Tensor::ones(&[batch_size, seq_len, seq_len], (Kind::Float, device));

        let output = layer.forward(&x, &mask, false);

        assert_eq!(output.size(), vec![batch_size, seq_len, seq_len, dim]);
    }

    #[test]
    fn test_triangular_mult_incoming_forward() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let dim = 128;
        let batch_size = 2;
        let seq_len = 10;

        let vs = VarStore::new(device);
        let layer = TriangleMultiplicationIncoming::new(vs.root(), Some(dim), device);

        let x = Tensor::randn(&[batch_size, seq_len, seq_len, dim], (Kind::Float, device));
        let mask = Tensor::ones(&[batch_size, seq_len, seq_len], (Kind::Float, device));

        let output = layer.forward(&x, &mask, false);

        assert_eq!(output.size(), vec![batch_size, seq_len, seq_len, dim]);
    }
}
