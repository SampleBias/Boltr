//! Attention pair bias layer (Boltz2)
//!
//! Reference: boltz-reference/src/boltz/model/layers/attentionv2.py

use crate::tch_compat::{layer_norm_1d, linear_no_bias};
use tch::nn::{linear, LinearConfig, Module, Path};
use tch::{Device, Kind, Tensor};

/// Attention pair bias layer (Boltz2 variant)
///
/// This implements attention with pairwise bias for sequence representations.
/// The bias comes from the pairwise representation tensor `z`.
///
/// # Arguments
///
/// * `vs` - Variable store for parameter storage
/// * `c_s` - Input/output sequence dimension
/// * `c_z` - Pairwise representation dimension
/// * `num_heads` - Number of attention heads
/// * `inf` - Large negative value for masking in attention scores
/// * `device` - Computation device
pub struct AttentionPairBiasV2 {
    c_s: i64,
    num_heads: i64,
    head_dim: i64,
    inf: f64,

    // Projections for query, key, value, and gate
    proj_q: tch::nn::Linear,
    proj_k: tch::nn::Linear,
    proj_v: tch::nn::Linear,
    proj_g: tch::nn::Linear,
    proj_o: tch::nn::Linear,

    // Pairwise bias projection (optional)
    proj_z_layer_norm: Option<tch::nn::LayerNorm>,
    proj_z: Option<tch::nn::Linear>,
    compute_pair_bias: bool,
    use_sdpa: bool,

    device: Device,
}

impl AttentionPairBiasV2 {
    /// Create a new AttentionPairBiasV2 layer
    ///
    /// # Arguments
    ///
    /// * `path` - VarStore sub-path for parameter names (e.g. `vs.root().sub("attention")`)
    /// * `c_s` - Input/output sequence dimension
    /// * `c_z` - Pairwise representation dimension
    /// * `num_heads` - Number of attention heads (must divide c_s evenly)
    /// * `inf` - Large negative value for masking in attention scores
    /// * `device` - Computation device
    ///
    /// # Panics
    ///
    /// Panics if `c_s` is not divisible by `num_heads`
    pub fn new<'a>(
        path: Path<'a>,
        c_s: i64,
        c_z: Option<i64>,
        num_heads: Option<i64>,
        inf: Option<f64>,
        device: Device,
    ) -> Self {
        let num_heads = num_heads.unwrap_or(16);
        assert_eq!(
            c_s % num_heads,
            0,
            "c_s ({}) must be divisible by num_heads ({})",
            c_s,
            num_heads
        );

        let head_dim = c_s / num_heads;
        let compute_pair_bias = c_z.is_some();

        // Linear projections for sequence representations
        let proj_q = linear(
            path.sub("proj_q"),
            c_s,
            c_s,
            LinearConfig {
                bias: true,
                ..Default::default()
            },
        );

        let proj_k = linear(
            path.sub("proj_k"),
            c_s,
            c_s,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        let proj_v = linear(
            path.sub("proj_v"),
            c_s,
            c_s,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        // Python `AttentionPairBias`: `proj_g = Linear(c_s, c_s, bias=False)`.
        let proj_g = linear_no_bias(path.sub("proj_g"), c_s, c_s);

        let proj_o = linear(
            path.sub("proj_o"),
            c_s,
            c_s,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );

        // Pairwise bias projection (LayerNorm -> Linear -> reshape)
        // Python: `proj_z = Sequential(LayerNorm(c_z), Linear(c_z, num_heads, bias=False), Rearrange(...))`
        // → state dict keys `proj_z.0.*`, `proj_z.1.weight`.
        let (proj_z_layer_norm, proj_z) = if compute_pair_bias {
            let c_z = c_z.unwrap();
            let ln = layer_norm_1d(path.sub("proj_z").sub("0"), c_z);
            let proj_z_linear = linear_no_bias(path.sub("proj_z").sub("1"), c_z, num_heads);
            (Some(ln), Some(proj_z_linear))
        } else {
            (None, None)
        };

        Self {
            c_s,
            num_heads,
            head_dim,
            inf: inf.unwrap_or(1e6),
            proj_q,
            proj_k,
            proj_v,
            proj_g,
            proj_o,
            proj_z_layer_norm,
            proj_z,
            compute_pair_bias,
            use_sdpa: false,
            device,
        }
    }

    /// Enable or disable fused LibTorch `scaled_dot_product_attention`.
    pub fn set_use_sdpa(&mut self, enabled: bool) {
        self.use_sdpa = enabled;
    }

    #[must_use]
    pub fn use_sdpa(&self) -> bool {
        self.use_sdpa
    }

    /// Forward pass
    ///
    /// # Arguments
    ///
    #[must_use]
    pub fn inf(&self) -> f64 {
        self.inf
    }

    /// Fast forward path for repeated denoising steps where `[B, H, Q, K]` bias + key-mask
    /// penalty has been pre-materialized contiguously once outside the step loop.
    pub fn forward_precomputed_bias(
        &self,
        s: &Tensor,
        combined_bias_f32: &Tensor,
        k_in: &Tensor,
    ) -> Tensor {
        let b = s.size()[0];
        let q = self
            .proj_q
            .forward(s)
            .view([b, -1, self.num_heads, self.head_dim]);
        let k = self
            .proj_k
            .forward(k_in)
            .view([b, -1, self.num_heads, self.head_dim]);
        let v = self
            .proj_v
            .forward(k_in)
            .view([b, -1, self.num_heads, self.head_dim]);

        let g = self.proj_g.forward(s).sigmoid();

        let o = if self.use_sdpa {
            let bias_sdpa = if combined_bias_f32.kind() == q.kind() {
                combined_bias_f32.shallow_clone()
            } else {
                combined_bias_f32.to_kind(q.kind())
            };
            Tensor::scaled_dot_product_attention(
                &q.transpose(1, 2),
                &k.transpose(1, 2),
                &v.transpose(1, 2),
                Some(&bias_sdpa),
                0.0,
                false,
                None,
            )
            .transpose(1, 2)
        } else {
            let q_float = if q.kind() == Kind::Float {
                q
            } else {
                q.to_kind(Kind::Float)
            };
            let k_float = if k.kind() == Kind::Float {
                k
            } else {
                k.to_kind(Kind::Float)
            };
            let v_float = if v.kind() == Kind::Float {
                v
            } else {
                v.to_kind(Kind::Float)
            };
            let bias_f32 = if combined_bias_f32.kind() == Kind::Float {
                combined_bias_f32.shallow_clone()
            } else {
                combined_bias_f32.to_kind(Kind::Float)
            };

            let attn = Tensor::einsum("bihd,bjhd->bhij", &[&q_float, &k_float], None::<i64>);
            let scale = (self.head_dim as f64).sqrt();
            let attn = (attn / scale + bias_f32).softmax(-1, Kind::Float);

            let o = Tensor::einsum("bhij,bjhd->bihd", &[&attn, &v_float], None::<i64>);
            if o.kind() == s.kind() {
                o
            } else {
                o.to_kind(s.kind())
            }
        };
        let o = o.reshape([b, -1, self.c_s]) * g;
        self.proj_o.forward(&o)
    }

    /// * `s` - Sequence tensor of shape [B, N, c_s]
    /// * `z` - Pairwise tensor of shape [B, N, N, c_z] or [B, N, N] (bias only)
    /// * `mask` - Pairwise mask tensor of shape [B, N, N]
    /// * `k_in` - Key input tensor (can be same as s)
    /// * `multiplicity` - Repeat multiplicity for bias (default: 1)
    ///
    /// # Returns
    ///
    /// Output sequence tensor of shape [B, N, c_s]
    pub fn forward(
        &self,
        s: &Tensor,
        z: &Tensor,
        mask: &Tensor,
        k_in: &Tensor,
        multiplicity: Option<i64>,
    ) -> Tensor {
        let multiplicity = multiplicity.unwrap_or(1);
        let b = s.size()[0];

        // Compute projections
        let q = self
            .proj_q
            .forward(s)
            .view([b, -1, self.num_heads, self.head_dim]);
        let k = self
            .proj_k
            .forward(k_in)
            .view([b, -1, self.num_heads, self.head_dim]);
        let v = self
            .proj_v
            .forward(k_in)
            .view([b, -1, self.num_heads, self.head_dim]);

        // Compute pairwise bias — match Boltz `Rearrange("b ... h -> b h ...")` on [B, N, N, H].
        let bias = if self.compute_pair_bias {
            let ln = self.proj_z_layer_norm.as_ref().unwrap();
            let lin = self.proj_z.as_ref().unwrap();

            let z_proj = ln.forward(z);
            let z_linear = lin.forward(&z_proj);
            z_linear.permute([0, 3, 1, 2])
        } else if z.dim() == 4 && z.size()[3] == self.num_heads {
            z.permute([0, 3, 1, 2])
        } else if z.dim() == 3 {
            // Shared scalar bias per pair, broadcast over heads (test / simple callers).
            z.unsqueeze(1)
                .expand(&[b, self.num_heads, z.size()[1], z.size()[2]], false)
        } else {
            z.shallow_clone()
        };

        // Repeat bias if multiplicity > 1
        let bias = if multiplicity > 1 {
            bias.repeat_interleave_self_int(multiplicity, Some(0), None)
        } else {
            bias
        };

        // Compute gate
        let g = self.proj_g.forward(s).sigmoid();

        let o = if self.use_sdpa {
            let mask_k = mask.to_kind(q.kind());
            let mask_expanded = if mask_k.dim() == 3 {
                mask_k.unsqueeze(1)
            } else if mask_k.dim() == 2 {
                mask_k.unsqueeze(1).unsqueeze(1)
            } else {
                mask_k.unsqueeze(1)
            };
            let bias_k = if bias.kind() == q.kind() {
                bias
            } else {
                bias.to_kind(q.kind())
            };
            let combined_bias = bias_k
                + mask_expanded
                    .ones_like()
                    .g_sub(&mask_expanded)
                    .g_mul_scalar(-self.inf);
            Tensor::scaled_dot_product_attention(
                &q.transpose(1, 2),
                &k.transpose(1, 2),
                &v.transpose(1, 2),
                Some(&combined_bias),
                0.0,
                false,
                None,
            )
            .transpose(1, 2)
        } else {
            let q_float = q.to_kind(Kind::Float);
            let k_float = k.to_kind(Kind::Float);
            let v_float = v.to_kind(Kind::Float);
            let bias_float = bias.to_kind(Kind::Float);
            let mask_float = mask.to_kind(Kind::Float);

            let attn = Tensor::einsum("bihd,bjhd->bhij", &[&q_float, &k_float], None::<i64>);
            let scale = (self.head_dim as f64).sqrt();
            let attn = attn / scale + bias_float;

            // Match Python `attentionv2.py`: 3D pairwise mask [B, N, N] → (B, 1, N, N);
            // 2D token mask [B, N] → `mask[:, None, None]` → (B, 1, 1, N) for broadcast over heads
            // and query positions.
            let mask_expanded = if mask_float.dim() == 3 {
                mask_float.unsqueeze(1)
            } else if mask_float.dim() == 2 {
                mask_float.unsqueeze(1).unsqueeze(1)
            } else {
                mask_float.unsqueeze(1)
            };
            let attn = attn
                + mask_expanded
                    .ones_like()
                    .g_sub(&mask_expanded)
                    .g_mul_scalar(-self.inf);

            let attn = attn.softmax(-1, Kind::Float);
            Tensor::einsum("bhij,bjhd->bihd", &[&attn, &v_float], None::<i64>).to_kind(s.kind())
        };

        let o = o.reshape(&[b, -1, self.c_s]);
        let o = o * g;
        self.proj_o.forward(&o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::nn::VarStore;

    #[test]
    fn test_attention_pair_bias_v2_forward() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let c_s = 64;
        let c_z = 32;
        let num_heads = 4;
        let batch_size = 2;
        let seq_len = 10;

        let vs = VarStore::new(device);
        let layer =
            AttentionPairBiasV2::new(vs.root(), c_s, Some(c_z), Some(num_heads), None, device);

        let s = Tensor::randn(&[batch_size, seq_len, c_s], (Kind::Float, device));
        let z = Tensor::randn(&[batch_size, seq_len, seq_len, c_z], (Kind::Float, device));
        let mask = Tensor::ones(&[batch_size, seq_len, seq_len], (Kind::Float, device));

        let output = layer.forward(&s, &z, &mask, &s, None);

        assert_eq!(output.size(), vec![batch_size, seq_len, c_s]);
    }

    #[test]
    fn test_attention_pair_bias_v2_token_mask_2d() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let c_s = 64;
        let c_z = 32;
        let num_heads = 4;
        let batch_size = 2;
        let seq_len = 16;

        let vs = VarStore::new(device);
        let layer =
            AttentionPairBiasV2::new(vs.root(), c_s, Some(c_z), Some(num_heads), None, device);

        let s = Tensor::randn(&[batch_size, seq_len, c_s], (Kind::Float, device));
        let z = Tensor::randn(&[batch_size, seq_len, seq_len, c_z], (Kind::Float, device));
        let mask = Tensor::ones(&[batch_size, seq_len], (Kind::Float, device));

        let output = layer.forward(&s, &z, &mask, &s, None);

        assert_eq!(output.size(), vec![batch_size, seq_len, c_s]);
    }

    #[test]
    fn test_attention_pair_bias_v2_no_bias() {
        tch::maybe_init_cuda();
        let device = Device::Cpu;

        let c_s = 64;
        let num_heads = 4;
        let batch_size = 2;
        let seq_len = 10;

        let vs = VarStore::new(device);
        let layer = AttentionPairBiasV2::new(vs.root(), c_s, None, Some(num_heads), None, device);

        let s = Tensor::randn(&[batch_size, seq_len, c_s], (Kind::Float, device));
        let z = Tensor::zeros(&[batch_size, seq_len, seq_len], (Kind::Float, device));
        let mask = Tensor::ones(&[batch_size, seq_len, seq_len], (Kind::Float, device));

        let output = layer.forward(&s, &z, &mask, &s, None);

        assert_eq!(output.size(), vec![batch_size, seq_len, c_s]);
    }
}
