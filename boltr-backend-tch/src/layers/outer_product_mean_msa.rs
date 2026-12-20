//! Outer product mean used inside Boltz2 `MSALayer` (distinct from `outer_product_mean.rs`).
//!
//! Reference: `boltz-reference/src/boltz/model/layers/outer_product_mean.py`

use crate::tch_compat::layer_norm_1d;
use tch::nn::{linear, LinearConfig, Module, Path};
use tch::{Device, Kind, Tensor};

pub struct OuterProductMeanMsa {
    c_hidden: i64,
    norm: tch::nn::LayerNorm,
    proj_a: tch::nn::Linear,
    proj_b: tch::nn::Linear,
    proj_o: tch::nn::Linear,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_normalization_matches_broadcast_reference() {
        tch::no_grad(|| {
            let vs = tch::nn::VarStore::new(Device::Cpu);
            let layer = OuterProductMeanMsa::new(vs.root(), 8, 3, 6, Device::Cpu);
            let m = Tensor::randn(&[2, 5, 7, 8], (Kind::Float, Device::Cpu));
            for mask in [
                Tensor::zeros(&[2, 5, 7], (Kind::Float, Device::Cpu)),
                Tensor::rand(&[2, 5, 7], (Kind::Float, Device::Cpu)),
            ] {
                let mf = mask.unsqueeze(-1);
                let norm = layer.norm.forward(&m);
                let a = layer.proj_a.forward(&norm) * &mf;
                let b = layer.proj_b.forward(&norm) * &mf;
                let count = (mf.unsqueeze(2) * mf.unsqueeze(3))
                    .sum_dim_intlist(&[1i64][..], false, Kind::Float)
                    .clamp_min(1.0);
                let outer = Tensor::einsum("bsic,bsjd->bijcd", &[&a, &b], None::<i64>)
                    .reshape(&[2, 7, 7, 9]);
                let expected = layer.proj_o.forward(&(outer / count));
                for chunk in [1, 3, 7, 10] {
                    assert!(layer
                        .forward_chunked(&m, &mask, chunk)
                        .allclose(&expected, 1e-5, 1e-6, false));
                }
            }
        });
    }

    #[test]
    fn default_chunking_crosses_boundary() {
        tch::no_grad(|| {
            let vs = tch::nn::VarStore::new(Device::Cpu);
            let layer = OuterProductMeanMsa::new(vs.root(), 4, 2, 3, Device::Cpu);
            let m = Tensor::randn(&[1, 3, 129, 4], (Kind::Float, Device::Cpu));
            let mask = Tensor::rand(&[1, 3, 129], (Kind::Float, Device::Cpu));
            assert!(layer.forward(&m, &mask).allclose(
                &layer.forward_chunked(&m, &mask, 129),
                1e-5,
                1e-6,
                false,
            ));
        });
    }
}

impl OuterProductMeanMsa {
    pub fn new<'a>(path: Path<'a>, c_in: i64, c_hidden: i64, c_out: i64, device: Device) -> Self {
        let norm = layer_norm_1d(path.sub("norm"), c_in);
        let proj_a = linear(
            path.sub("proj_a"),
            c_in,
            c_hidden,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );
        let proj_b = linear(
            path.sub("proj_b"),
            c_in,
            c_hidden,
            LinearConfig {
                bias: false,
                ..Default::default()
            },
        );
        let proj_o = linear(
            path.sub("proj_o"),
            c_hidden * c_hidden,
            c_out,
            LinearConfig {
                bias: true,
                ..Default::default()
            },
        );
        let _ = device;
        Self {
            c_hidden,
            norm,
            proj_a,
            proj_b,
            proj_o,
        }
    }

    /// `m`: `[B, S, N, c_in]`, `msa_mask`: `[B, S, N]` (numeric mask, same dtype as m after norm).
    pub fn forward(&self, m: &Tensor, msa_mask: &Tensor) -> Tensor {
        let n = m.size()[2].max(1);
        // Keep the [B, chunk, N, c_hidden^2] FP32 outer-product tile bounded (~128 MiB at c_hidden=32).
        let chunk = (32_768 / n).clamp(16, 128);
        self.forward_chunked(m, msa_mask, chunk)
    }

    fn forward_chunked(&self, m: &Tensor, msa_mask: &Tensor, chunk_size: i64) -> Tensor {
        let mask_4 = msa_mask.unsqueeze(-1).to_kind(m.kind());
        let m = self.norm.forward(m);
        let a = self.proj_a.forward(&m) * &mask_4;
        let b = self.proj_b.forward(&m) * &mask_4;

        let mask_f = msa_mask.to_kind(Kind::Float);
        let a_f = a.to_kind(Kind::Float);
        let b_f = b.to_kind(Kind::Float);
        let n = m.size()[2];
        if n == 0 {
            let empty = Tensor::einsum("bsic,bsjd->bijcd", &[&a_f, &b_f], None::<i64>).reshape(&[
                m.size()[0],
                0,
                0,
                self.c_hidden * self.c_hidden,
            ]);
            return self.proj_o.forward(&empty.to_kind(m.kind()));
        }
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < n {
            let len = chunk_size.min(n - start);
            let count = mask_f
                .narrow(2, start, len)
                .transpose(1, 2)
                .matmul(&mask_f)
                .unsqueeze(-1)
                .clamp_min(1.0);
            let z = Tensor::einsum(
                "bsic,bsjd->bijcd",
                &[&a_f.narrow(2, start, len), &b_f],
                None::<i64>,
            )
            .reshape(&[m.size()[0], len, n, self.c_hidden * self.c_hidden]);
            chunks.push(self.proj_o.forward(&(z / count).to_kind(m.kind())));
            start += len;
        }
        Tensor::cat(&chunks, 1)
    }
}
