//! Windowed key indexing shared by [`super::encoders::AtomEncoder`] and [`super::transformers::AtomTransformer`].
//!
//! Reference: `boltz-reference/src/boltz/model/modules/encodersv2.py` (`single_to_keys`, `get_indexing_matrix`).

use tch::{Device, Kind, Tensor};

fn validate_window_dims(w: i64, h: i64) -> (i64, i64) {
    assert!(w > 0 && w % 2 == 0, "W must be positive and even");
    let half_w = w / 2;
    assert!(h > 0 && h % half_w == 0, "H must be divisible by W/2");
    let h_ratio = h / half_w;
    assert!(h_ratio % 2 == 0, "h ratio must be even");
    (half_w, h_ratio)
}

/// Precomputed `Int64` gather indices and boundary mask equivalent to [`single_to_keys`].
///
/// Each column of [`get_indexing_matrix`] selects at most one half-window `j` (or all zeros at
/// sequence overhangs), so gathering along half-windows reduces the $$O(K^2)$$ dense float
/// `einsum` to $$O(K)$$ memory reads.
pub struct WindowKeyGather {
    indices: Tensor,
    valid_mask: Tensor,
    k: i64,
    w: i64,
    h: i64,
}

impl WindowKeyGather {
    pub fn new(k: i64, w: i64, h: i64, device: Device) -> Self {
        let (_half_w, h_ratio) = validate_window_dims(w, h);
        assert!(k >= 0, "window count K must be nonnegative");
        if k == 0 {
            return Self {
                indices: Tensor::zeros([0], (Kind::Int64, device)),
                valid_mask: Tensor::zeros([1, 0, 1, 1], (Kind::Float, device)),
                k,
                w,
                h,
            };
        }
        let win_base = Tensor::arange(k, (Kind::Int64, device)).unsqueeze(1) * 2;
        let slot_offset =
            Tensor::arange(h_ratio, (Kind::Int64, device)).unsqueeze(0) + (1 - h_ratio / 2);
        let raw_j = (win_base + slot_offset).reshape([k * h_ratio]);
        let valid = raw_j.ge(0).logical_and(&raw_j.lt(2 * k));
        let indices = raw_j.clamp(0, 2 * k - 1);
        let valid_mask = valid.to_kind(Kind::Float).view([1, k * h_ratio, 1, 1]);
        Self {
            indices,
            valid_mask,
            k,
            w,
            h,
        }
    }

    #[must_use]
    pub fn k(&self) -> i64 {
        self.k
    }

    #[must_use]
    pub fn w(&self) -> i64 {
        self.w
    }

    #[must_use]
    pub fn h(&self) -> i64 {
        self.h
    }

    /// Map `[B, N, D]` -> `[B, K, H, D]` using precomputed integer gather indices.
    pub fn gather(&self, single: &Tensor) -> Tensor {
        let size = single.size();
        let (b, n, d) = (size[0], size[1], size[2]);
        assert_eq!(
            n,
            self.k * self.w,
            "WindowKeyGather::gather: expected N={} for K={}, W={}, got {n}",
            self.k * self.w,
            self.k,
            self.w
        );
        if self.k == 0 {
            return Tensor::zeros([b, 0, self.h, d], (single.kind(), single.device()));
        }
        let single_r = single.reshape([b, 2 * self.k, self.w / 2, d]);
        let mask = if self.valid_mask.kind() == single.kind() {
            self.valid_mask.shallow_clone()
        } else {
            self.valid_mask.to_kind(single.kind())
        };
        let gathered = single_r.index_select(1, &self.indices) * mask;
        gathered.reshape([b, self.k, self.h, d])
    }

    /// Map windowed `[B*K, W, D]` -> `[B*K, H, D]`.
    pub fn windowed_to_keys(&self, x: &Tensor, batch: i64, n_atoms: i64) -> Tensor {
        let size = x.size();
        let d = size[2];
        assert_eq!(
            size[0],
            batch * self.k,
            "windowed_to_keys: batch*NW mismatch"
        );
        assert_eq!(size[1], self.w, "windowed_to_keys: W mismatch");
        let x_flat = x.view([batch, n_atoms, d]);
        self.gather(&x_flat).reshape([batch * self.k, self.h, d])
    }
}

/// Build the static indexing matrix for windowed attention keys.
/// Equivalent to Python `get_indexing_matrix(K, W, H, device)`.
pub fn get_indexing_matrix(k: i64, w: i64, h: i64, device: Device) -> Tensor {
    let (_half_w, h_ratio) = validate_window_dims(w, h);

    let arange = Tensor::arange(2 * k, (Kind::Int64, device));
    let diff = arange.unsqueeze(0) - arange.unsqueeze(1); // [2K, 2K]
    let index = (diff + h_ratio / 2).clamp(0, h_ratio + 1);
    let index = index.reshape(&[k, 2, 2 * k]).select(1, 0); // [K, 2K]
    let onehot = index.one_hot(h_ratio + 2);
    let onehot = onehot.slice(2, 1, h_ratio + 1, 1);
    let onehot = onehot.transpose(0, 1);
    onehot.reshape(&[2 * k, h_ratio * k]).to_kind(Kind::Float)
}

/// Map single representation from query windows to key windows.
/// `single [B, N, D]` → `[B, K, H, D]`.
pub fn single_to_keys(single: &Tensor, indexing_matrix: &Tensor, w: i64, h: i64) -> Tensor {
    let size = single.size();
    let (b, n, d) = (size[0], size[1], size[2]);
    let k = n / w;
    let single_r = single.reshape(&[b, 2 * k, w / 2, d]);
    let out = Tensor::einsum("bjid,jk->bkid", &[&single_r, indexing_matrix], None::<i64>);
    out.reshape(&[b, k, h, d])
}

/// Boltz `AtomTransformer.to_keys_new`: map `[B*NW, W, D]` → `[B*NW, H, D]`.
pub fn windowed_to_keys(
    x: &Tensor,
    batch: i64,
    n_atoms: i64,
    w: i64,
    h: i64,
    indexing_matrix: &Tensor,
) -> Tensor {
    let size = x.size();
    let d = size[2];
    let nw = n_atoms / w;
    assert_eq!(size[0], batch * nw, "windowed_to_keys: batch*NW mismatch");
    assert_eq!(size[1], w, "windowed_to_keys: W mismatch");
    let x_flat = x.view([batch, n_atoms, d]);
    let sk = single_to_keys(&x_flat, indexing_matrix, w, h);
    sk.reshape([batch * nw, h, d])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_window_gather_matches_dense_indexing_matrix_across_shapes() {
        let device = Device::Cpu;
        for (k, w, h) in [(1, 32, 128), (2, 4, 8), (5, 4, 16), (8, 32, 128)] {
            let b = 3_i64;
            let d = 7_i64;
            let n = k * w;
            let single = Tensor::randn(&[b, n, d], (Kind::Float, device));
            let im = get_indexing_matrix(k, w, h, device);
            let gather = WindowKeyGather::new(k, w, h, device);

            let expected = single_to_keys(&single, &im, w, h);
            let actual = gather.gather(&single);
            assert_eq!(actual.size(), expected.size());
            let max_diff = (&actual - &expected).abs().max().double_value(&[]);
            assert_eq!(
                max_diff, 0.0,
                "gather differed for K={k}, W={w}, H={h}: {max_diff}"
            );

            let x_win = single.reshape(&[b * k, w, d]);
            let exp_win = windowed_to_keys(&x_win, b, n, w, h, &im);
            let act_win = gather.windowed_to_keys(&x_win, b, n);
            assert_eq!(
                (&act_win - &exp_win).abs().max().double_value(&[]),
                0.0,
                "windowed_to_keys differed for K={k}, W={w}, H={h}"
            );
        }
    }
}
