//! Pair-weighted averaging (`PairWeightedAveraging` in Boltz).
//!
//! Reference: `boltz-reference/src/boltz/model/layers/pair_averaging.py`

use crate::tch_compat::layer_norm_1d;
use tch::nn::{linear, LinearConfig, Module, Path};
use tch::{Device, Kind, Tensor};

pub struct PairWeightedAveraging {
    c_m: i64,
    c_h: i64,
    num_heads: i64,
    inf: f64,
    norm_m: tch::nn::LayerNorm,
    norm_z: tch::nn::LayerNorm,
    proj_m: tch::nn::Linear,
    proj_g: tch::nn::Linear,
    proj_z: tch::nn::Linear,
    proj_o: tch::nn::Linear,
}

impl PairWeightedAveraging {
    pub fn new<'a>(
        path: Path<'a>,
        c_m: i64,
        c_z: i64,
        c_h: i64,
        num_heads: i64,
        inf: Option<f64>,
        device: Device,
    ) -> Self {
        let inf = inf.unwrap_or(1e6);
        let norm_m = layer_norm_1d(path.sub("norm_m"), c_m);
        let norm_z = layer_norm_1d(path.sub("norm_z"), c_z);
        let proj_m = linear(
            path.sub("proj_m"),
            c_m,
            c_h * num_heads,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );
        let proj_g = linear(
            path.sub("proj_g"),
            c_m,
            c_h * num_heads,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );
        let proj_z = linear(
            path.sub("proj_z"),
            c_z,
            num_heads,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );
        let proj_o = linear(
            path.sub("proj_o"),
            c_h * num_heads,
            c_m,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );
        let _ = device;
        Self {
            c_m,
            c_h,
            num_heads,
            inf,
            norm_m,
            norm_z,
            proj_m,
            proj_g,
            proj_z,
            proj_o,
        }
    }

    /// `m`: `[B, S, N, c_m]`, `z`: `[B, N, N, c_z]`, `pair_mask`: `[B, N, N]` (float 0/1).
    pub fn forward(&self, m: &Tensor, z: &Tensor, pair_mask: &Tensor) -> Tensor {
        let s_dim = m.size()[1];
        let n_dim = m.size()[2];
        // Chunk over MSA depth S when S*N is large to bound [B, H, S, N, c_h] activations.
        let s_chunk = if s_dim > 128 && s_dim * n_dim > 65_536 {
            Some((65_536 / n_dim.max(1)).clamp(32, 256))
        } else {
            None
        };
        self.forward_chunked(m, z, pair_mask, s_chunk)
    }

    pub fn forward_chunked(
        &self,
        m: &Tensor,
        z: &Tensor,
        pair_mask: &Tensor,
        s_chunk_size: Option<i64>,
    ) -> Tensor {
        let compute_kind = z.kind();
        let z = self.norm_z.forward(z);

        let mut b = self.proj_z.forward(&z);
        b = b.permute(&[0, 3, 1, 2]);
        let mask_exp = pair_mask.unsqueeze(1).to_kind(Kind::Float);
        let inv_mask = Tensor::ones_like(&mask_exp) - &mask_exp;
        let b_f32 = b.to_kind(Kind::Float) + inv_mask * (-self.inf);
        let w = b_f32.softmax(-1, Kind::Float).to_kind(compute_kind);

        let batch = m.size()[0];
        let s_total = m.size()[1];
        let n = m.size()[2];
        let chunk = s_chunk_size.unwrap_or(s_total).max(1);
        let w_5d = w.unsqueeze(2); // [B, H, 1, I, J]

        let run_chunk = |m_slice: &Tensor| -> Tensor {
            let s_len = m_slice.size()[1];
            let m_norm = self.norm_m.forward(m_slice);
            let v = self
                .proj_m
                .forward(&m_norm)
                .reshape(&[batch, s_len, n, self.num_heads, self.c_h])
                .permute(&[0, 3, 1, 2, 4]); // [B, H, S_chunk, J, D]
            let g = self.proj_g.forward(&m_norm).sigmoid();
            // [B, H, 1, I, J] @ [B, H, S_chunk, J, D] -> [B, H, S_chunk, I, D]
            let o = w_5d.matmul(&v).permute(&[0, 2, 3, 1, 4]).reshape(&[
                batch,
                s_len,
                n,
                self.num_heads * self.c_h,
            ]);
            self.proj_o.forward(&(g * o))
        };

        if chunk >= s_total {
            return run_chunk(m);
        }
        let mut pieces = Vec::with_capacity(((s_total + chunk - 1) / chunk) as usize);
        let mut start = 0;
        while start < s_total {
            let len = chunk.min(s_total - start);
            pieces.push(run_chunk(&m.narrow(1, start, len)));
            start += len;
        }
        Tensor::cat(&pieces, 1)
    }
}
