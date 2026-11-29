//! Random rigid augmentation and weighted rigid alignment for diffusion sampling.
//!
//! Reference: `boltz-reference/src/boltz/model/modules/utils.py` (quaternions / rotations),
//! `boltz-reference/src/boltz/model/loss/diffusionv2.py` (`weighted_rigid_align`).

use tch::{Device, Kind, Tensor};

/// Random rotation matrices `(multiplicity, 3, 3)` and translation `(multiplicity, 1, 3)`.
pub fn compute_random_augmentation(
    multiplicity: i64,
    device: Device,
    kind: Kind,
) -> (Tensor, Tensor) {
    let quat = random_quaternions(multiplicity, device, kind);
    let r = quaternion_to_matrix(&quat);
    let random_tr = Tensor::randn(&[multiplicity, 1, 3], (kind, device));
    (r, random_tr)
}

/// Apply one rigid transform per reference space before atom window padding.
pub fn augment_reference_conformers(
    positions: &Tensor,
    uid: &Tensor,
    resolved: &Tensor,
    atom_mask: &Tensor,
    rotations: &Tensor,
    translations: &Tensor,
) -> Tensor {
    let groups = rotations.size()[0];
    let options = (positions.kind(), positions.device());
    let weights = (resolved * atom_mask).unsqueeze(1);
    let counts = Tensor::zeros([groups, 1], options).index_add(0, uid, &weights);
    let sums = Tensor::zeros([groups, 3], options).index_add(0, uid, &(positions * &weights));
    let centers = (sums / counts.clamp_min(1.0)).index_select(0, uid);
    let centered = (positions - centers).unsqueeze(1);
    let augmented = centered.bmm(&rotations.index_select(0, uid)).squeeze_dim(1)
        + translations.squeeze_dim(1).index_select(0, uid);
    // The pinned featurizer uses range(max(uid)), then pads. Preserve both the
    // final space and padding even though padded UID values are also zero.
    let active = uid
        .lt(groups - 1)
        .logical_and(&atom_mask.ne(0.0))
        .unsqueeze(1)
        .logical_and(&counts.index_select(0, uid).gt(0.0));
    augmented.where_self(&active, positions)
}

fn random_quaternions(n: i64, device: Device, kind: Kind) -> Tensor {
    let o = Tensor::randn(&[n, 4], (kind, device));
    let s = o.multiply(&o).sum_dim_intlist(&[1i64][..], false, kind);
    let sgn = o.select(1, 0).sign();
    let sqrt_s = s.sqrt();
    o.multiply(&(sgn / sqrt_s).unsqueeze(-1))
}

fn quaternion_to_matrix(quaternions: &Tensor) -> Tensor {
    let r = quaternions.select(1, 0);
    let i = quaternions.select(1, 1);
    let j = quaternions.select(1, 2);
    let k = quaternions.select(1, 3);
    let two_s = 2.0
        / quaternions
            .multiply(quaternions)
            .sum_dim_intlist(&[1i64][..], false, quaternions.kind());
    let one = Tensor::ones_like(&two_s);

    let row0 = Tensor::stack(
        &[
            &(&one - &(&two_s * &(j.multiply(&j) + k.multiply(&k)))),
            &(&two_s * &(i.multiply(&j) - k.multiply(&r))),
            &(&two_s * &(i.multiply(&k) + j.multiply(&r))),
        ],
        -1,
    );
    let row1 = Tensor::stack(
        &[
            &(&two_s * &(i.multiply(&j) + k.multiply(&r))),
            &(&one - &(&two_s * &(i.multiply(&i) + k.multiply(&k)))),
            &(&two_s * &(j.multiply(&k) - i.multiply(&r))),
        ],
        -1,
    );
    let row2 = Tensor::stack(
        &[
            &(&two_s * &(i.multiply(&k) - j.multiply(&r))),
            &(&two_s * &(j.multiply(&k) + i.multiply(&r))),
            &(&one - &(&two_s * &(i.multiply(&i) + j.multiply(&j)))),
        ],
        -1,
    );
    Tensor::stack(&[row0, row1, row2], -2)
}

/// Algorithm 28 (`weighted_rigid_align`): align `true_coords` to `pred_coords` with weights.
pub fn weighted_rigid_align(
    true_coords: &Tensor,
    pred_coords: &Tensor,
    weights: &Tensor,
    mask: &Tensor,
) -> Tensor {
    let device = true_coords.device();
    let weights = mask * weights;
    let weights = weights.unsqueeze(-1);

    let wsum = weights.sum_dim_intlist(&[-2i64][..], true, Kind::Float);
    let true_centroid =
        (true_coords * &weights).sum_dim_intlist(&[-2i64][..], true, Kind::Float) / &wsum;
    let pred_centroid =
        (pred_coords * &weights).sum_dim_intlist(&[-2i64][..], true, Kind::Float) / &wsum;

    let true_centered = true_coords - &true_centroid;
    let pred_centered = pred_coords - &pred_centroid;

    let cov_matrix = Tensor::einsum(
        "bni,bnj->bij",
        &[&(weights * &pred_centered), &true_centered],
        None::<Vec<i64>>,
    );

    let original_dtype = cov_matrix.kind();
    let cov_32 = cov_matrix.to_kind(Kind::Float);
    let (u, vh) = if device.is_cuda() {
        let (u, _, vh) = Tensor::linalg_svd(&cov_32, true, "gesvd");
        (u, vh)
    } else {
        let (u, _, v) = cov_32.svd(true, true);
        (u, v.transpose(-2, -1))
    };

    let det = u.matmul(&vh).det();
    let ones = Tensor::ones_like(&det);
    let f = Tensor::stack(&[&ones, &ones, &det], -1).diag_embed(0, -2, -1);

    let rot_matrix = u.matmul(&f).matmul(&vh).to_kind(original_dtype);

    let aligned = true_centered.matmul(&rot_matrix.transpose(-2, -1)) + pred_centroid;
    aligned.detach()
}
