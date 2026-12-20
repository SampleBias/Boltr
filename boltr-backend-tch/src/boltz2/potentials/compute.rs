//! Energy and analytical gradient for each [`super::registry::Potential`] (ports `potentials.py`).

use tch::{Device, Kind, Tensor};

use super::consts::{self, NUM_ELEMENTS};
use super::feats::PotentialBatchFeats;
use super::registry::Potential;
use super::schedules::Schedule;
use crate::boltz2::diffusion_geometry::weighted_rigid_align;

const VDW_TILE_SIZE: i64 = 512;

fn last_dim_empty(t: &Tensor) -> bool {
    t.size().last().copied().unwrap_or(0) == 0
}

fn zeros_batch(coords: &Tensor) -> Tensor {
    let b = coords.size()[0];
    Tensor::zeros([b], (Kind::Float, coords.device()))
}

fn atom_chain_id(feats: &PotentialBatchFeats<'_>) -> Option<Tensor> {
    let atom_to_token = feats.atom_to_token?;
    let asym_id = feats.asym_id?;
    Some(
        atom_to_token
            .to_kind(Kind::Float)
            .matmul(&asym_id.unsqueeze(-1).to_kind(Kind::Float))
            .squeeze_dim(-1)
            .to_kind(Kind::Int64),
    )
}

fn vdw_radii_tensor(device: Device) -> Tensor {
    let t = Tensor::zeros([NUM_ELEMENTS], (Kind::Float, device));
    let vdw = Tensor::from_slice(&consts::VDW_RADII).to_device(device);
    t.slice_scatter(&vdw, 0, 1, 119, 1)
}

/// Elementwise flat-bottom hinge energy and derivative w.r.t. `value` (`FlatBottomPotential`).
///
/// Supports optional lower/upper bounds and Boltz's `negation_mask` (where `false` negates a
/// one-sided bound from `<= u` to `>= u` or `>= l` to `<= l`).
fn flat_bottom_energy_and_deriv(
    value: &Tensor,
    k: &Tensor,
    lower: Option<&Tensor>,
    upper: Option<&Tensor>,
    negation_mask: Option<&Tensor>,
) -> (Tensor, Tensor) {
    let mut lb = match lower {
        Some(l) => l.to_kind(Kind::Float).expand_as(value).copy(),
        None => Tensor::full_like(value, f64::NEG_INFINITY),
    };
    let mut ub = match upper {
        Some(u) => u.to_kind(Kind::Float).expand_as(value).copy(),
        None => Tensor::full_like(value, f64::INFINITY),
    };
    let k_exp = k.to_kind(Kind::Float).expand_as(value);

    if let Some(neg_mask) = negation_mask {
        let keep = neg_mask.to_kind(Kind::Bool).expand_as(value);
        let flip = keep.logical_not();
        let bounded_above = ub.isposinf().logical_not();
        let bounded_below = lb.isneginf().logical_not();
        let flip_upper = bounded_above.logical_and(&flip);
        let flip_lower = bounded_below.logical_and(&flip);

        let old_lb = lb.shallow_clone();
        let old_ub = ub.shallow_clone();
        let pos_inf = Tensor::full_like(value, f64::INFINITY);
        let neg_inf = Tensor::full_like(value, f64::NEG_INFINITY);

        lb = old_ub.where_self(&flip_upper, &lb);
        ub = pos_inf.where_self(&flip_upper, &ub);
        ub = old_lb.where_self(&flip_lower, &ub);
        lb = neg_inf.where_self(&flip_lower, &lb);
    }

    let neg = value.lt_tensor(&lb);
    let pos = value.gt_tensor(&ub);
    let zeros = Tensor::zeros_like(value);

    let e_neg = (&k_exp * (&lb - value)).where_self(&neg, &zeros);
    let e_pos = (&k_exp * (value - &ub)).where_self(&pos, &zeros);
    let energy = e_neg + e_pos;

    let d_neg = (-&k_exp).where_self(&neg, &zeros);
    let d_pos = k_exp.where_self(&pos, &zeros);
    let d_energy = d_neg + d_pos;
    (energy, d_energy)
}

/// Pairwise Euclidean distance `[B, K]` and per-endpoint gradients `[B, 2, K, 3]`.
fn distance_var_and_grad(coords: &Tensor, pair_index: &Tensor) -> (Tensor, Tensor) {
    let i0 = pair_index.select(0, 0);
    let i1 = pair_index.select(0, 1);
    let r_ij = coords.index_select(-2, &i0) - coords.index_select(-2, &i1);
    let dist = r_ij.norm_scalaropt_dim(2, -1, false);
    let safe_denom = dist.unsqueeze(-1).clamp_min(1e-8);
    let nonzero = dist.gt(1e-8).unsqueeze(-1).to_kind(Kind::Float);
    let r_hat = (&r_ij / safe_denom) * nonzero;
    let grad = Tensor::stack(&[&r_hat, &(-&r_hat)], 1);
    (dist, grad)
}

/// Dihedral angle `phi` (or `|phi|`) `[B, K]` and analytical Blondel–Karplus gradients `[B, 4, K, 3]`.
fn dihedral_var_and_grad(coords: &Tensor, index: &Tensor, abs_phi: bool) -> (Tensor, Tensor) {
    let i = index.select(0, 0);
    let j = index.select(0, 1);
    let k = index.select(0, 2);
    let l = index.select(0, 3);

    let r_ij = coords.index_select(-2, &i) - coords.index_select(-2, &j);
    let r_kj = coords.index_select(-2, &k) - coords.index_select(-2, &j);
    let r_kl = coords.index_select(-2, &k) - coords.index_select(-2, &l);

    let n_ijk = r_ij.cross(&r_kj, -1);
    let n_jkl = r_kj.cross(&r_kl, -1);

    let r_kj_norm = r_kj.norm_scalaropt_dim(2, -1, false);
    let n_ijk_norm = n_ijk.norm_scalaropt_dim(2, -1, false);
    let n_jkl_norm = n_jkl.norm_scalaropt_dim(2, -1, false);

    let cross_n = n_ijk.cross(&n_jkl, -1);
    let triple = (&r_kj * &cross_n).sum_dim_intlist(&[-1i64][..], false, Kind::Float);
    let sign_phi = triple.sign();
    let sign_phi = Tensor::ones_like(&sign_phi).where_self(&sign_phi.eq(0.0), &sign_phi);

    let dot_n = (&n_ijk * &n_jkl).sum_dim_intlist(&[-1i64][..], false, Kind::Float);
    let cos_phi = (dot_n / (n_ijk_norm.shallow_clone() * n_jkl_norm.shallow_clone() + 1e-8))
        .clamp(-1.0 + 1e-7, 1.0 - 1e-7);
    let phi = &sign_phi * cos_phi.acos();

    let r_kj_sq = (&r_kj_norm * &r_kj_norm + 1e-8).unsqueeze(-1);
    let a = (&r_ij * &r_kj).sum_dim_intlist(&[-1i64][..], true, Kind::Float) / &r_kj_sq;
    let b = (&r_kl * &r_kj).sum_dim_intlist(&[-1i64][..], true, Kind::Float) / &r_kj_sq;

    let grad_i = &n_ijk * (&r_kj_norm / (&n_ijk_norm * &n_ijk_norm + 1e-8)).unsqueeze(-1);
    let grad_l = -&n_jkl * (&r_kj_norm / (&n_jkl_norm * &n_jkl_norm + 1e-8)).unsqueeze(-1);
    let grad_j = (&a - 1.0) * &grad_i - &b * &grad_l;
    let grad_k = (&b - 1.0) * &grad_l - &a * &grad_i;

    let mut grad = Tensor::stack(&[&grad_i, &grad_j, &grad_k, &grad_l], 1);
    let out_phi = if abs_phi {
        let neg_mask = phi.lt(0.0).unsqueeze(1).unsqueeze(-1).expand_as(&grad);
        grad = (-&grad).where_self(&neg_mask, &grad);
        phi.abs()
    } else {
        phi
    };

    // Guard degenerate collinear configurations against nonfinite gradients.
    let finite = grad.isfinite();
    grad = grad.where_self(&finite, &Tensor::zeros_like(&grad));
    (out_phi, grad)
}

/// Scatter-sum `d_energy * grad_var` from indexed tuple atoms `[A, K]` back to `[B, M, 3]`.
fn scatter_indexed_grad(
    coords: &Tensor,
    index: &Tensor,
    d_energy: &Tensor,
    grad_var: &Tensor,
) -> Tensor {
    let b = coords.size()[0];
    let n_atoms_tuple = index.size()[0];
    let k = index.size()[1];
    let prod = (d_energy.unsqueeze(1).unsqueeze(-1) * grad_var).reshape([b, n_atoms_tuple * k, 3]);
    let flat_idx = index
        .flatten(0, 1)
        .unsqueeze(0)
        .unsqueeze(-1)
        .expand([b, n_atoms_tuple * k, 3], true);
    Tensor::zeros_like(coords).scatter_add(-2, &flat_idx, &prod)
}

fn sum_energy_batch(energy: &Tensor) -> Tensor {
    if energy.dim() <= 1 {
        energy.shallow_clone()
    } else {
        let dims: Vec<i64> = (1..energy.dim()).map(|d| d as i64).collect();
        energy.sum_dim_intlist(&dims[..], false, Kind::Float)
    }
}

fn scatter_mean_chain(coords: &Tensor, chain_id_1d: &Tensor, atom_pad_mask_1d: &Tensor) -> Tensor {
    let device = coords.device();
    let b = coords.size()[0];
    let m = coords.size()[1];
    let pad = atom_pad_mask_1d.to_kind(Kind::Bool);
    let max_c = chain_id_1d.max().int64_value(&[]) + 1;
    let clamped = chain_id_1d.clamp(0, max_c - 1);
    let w = pad.unsqueeze(0).unsqueeze(-1).to_kind(Kind::Float);
    let idx = clamped.unsqueeze(0).unsqueeze(-1).expand([b, m, 3], true);
    let sum =
        Tensor::zeros([b, max_c, 3], (Kind::Float, device)).scatter_add(-2, &idx, &(coords * &w));
    let cnt = Tensor::zeros([max_c], (Kind::Float, device)).scatter_add(
        0,
        &clamped,
        &pad.to_kind(Kind::Float),
    );
    sum / cnt.clamp_min(1.0).unsqueeze(0).unsqueeze(-1)
}

impl Potential {
    pub fn compute_energy(
        &self,
        coords: &Tensor,
        feats: &PotentialBatchFeats<'_>,
        steering_t: f64,
    ) -> Tensor {
        let coords_f = coords.to_kind(Kind::Float);
        match self {
            Potential::SymmetricChainCom { buffer, .. } => {
                symmetric_chain_com(&coords_f, feats, buffer.compute(steering_t), false).0
            }
            Potential::VdwOverlap { buffer, .. } => vdw_overlap(&coords_f, feats, *buffer, false).0,
            Potential::Connections { buffer, .. } => {
                connections(&coords_f, feats, *buffer, false).0
            }
            Potential::PoseBusters {
                bond_buffer,
                angle_buffer,
                clash_buffer,
                ..
            } => {
                pose_busters(
                    &coords_f,
                    feats,
                    *bond_buffer,
                    *angle_buffer,
                    *clash_buffer,
                    false,
                )
                .0
            }
            Potential::ChiralAtom { buffer, .. } => chiral(&coords_f, feats, *buffer, false).0,
            Potential::StereoBond { buffer, .. } => stereo(&coords_f, feats, *buffer, false).0,
            Potential::PlanarBond { buffer, .. } => planar(&coords_f, feats, *buffer, false).0,
            Potential::Contact { union_lambda, .. } => {
                contact(&coords_f, feats, union_lambda.compute(steering_t), false).0
            }
            Potential::TemplateReference { .. } => template_reference(&coords_f, feats, false).0,
        }
    }

    pub fn compute_gradient(
        &self,
        coords: &Tensor,
        feats: &PotentialBatchFeats<'_>,
        steering_t: f64,
    ) -> Tensor {
        let coords_f = coords.to_kind(Kind::Float);
        let grad = match self {
            Potential::SymmetricChainCom { buffer, .. } => {
                symmetric_chain_com(&coords_f, feats, buffer.compute(steering_t), true).1
            }
            Potential::VdwOverlap { buffer, .. } => vdw_overlap(&coords_f, feats, *buffer, true).1,
            Potential::Connections { buffer, .. } => connections(&coords_f, feats, *buffer, true).1,
            Potential::PoseBusters {
                bond_buffer,
                angle_buffer,
                clash_buffer,
                ..
            } => {
                pose_busters(
                    &coords_f,
                    feats,
                    *bond_buffer,
                    *angle_buffer,
                    *clash_buffer,
                    true,
                )
                .1
            }
            Potential::ChiralAtom { buffer, .. } => chiral(&coords_f, feats, *buffer, true).1,
            Potential::StereoBond { buffer, .. } => stereo(&coords_f, feats, *buffer, true).1,
            Potential::PlanarBond { buffer, .. } => planar(&coords_f, feats, *buffer, true).1,
            Potential::Contact { union_lambda, .. } => {
                contact(&coords_f, feats, union_lambda.compute(steering_t), true).1
            }
            Potential::TemplateReference { .. } => template_reference(&coords_f, feats, true).1,
        };
        if grad.kind() == coords.kind() {
            grad
        } else {
            grad.to_kind(coords.kind())
        }
    }

    #[must_use]
    pub fn guidance_interval(&self) -> i64 {
        match self {
            Potential::SymmetricChainCom {
                guidance_interval, ..
            }
            | Potential::VdwOverlap {
                guidance_interval, ..
            }
            | Potential::Connections {
                guidance_interval, ..
            }
            | Potential::PoseBusters {
                guidance_interval, ..
            }
            | Potential::ChiralAtom {
                guidance_interval, ..
            }
            | Potential::StereoBond {
                guidance_interval, ..
            }
            | Potential::PlanarBond {
                guidance_interval, ..
            }
            | Potential::Contact {
                guidance_interval, ..
            }
            | Potential::TemplateReference {
                guidance_interval, ..
            } => *guidance_interval,
        }
    }

    #[must_use]
    pub fn resampling_weight(&self, steering_t: f64) -> f64 {
        let s = |sch: &Schedule| sch.compute(steering_t);
        match self {
            Potential::SymmetricChainCom {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::VdwOverlap {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::Connections {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::PoseBusters {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::ChiralAtom {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::StereoBond {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::PlanarBond {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::Contact {
                resampling_weight, ..
            } => s(resampling_weight),
            Potential::TemplateReference {
                resampling_weight, ..
            } => s(resampling_weight),
        }
    }

    #[must_use]
    pub fn guidance_weight(&self, steering_t: f64) -> f64 {
        let s = |sch: &Schedule| sch.compute(steering_t);
        match self {
            Potential::SymmetricChainCom {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::VdwOverlap {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::Connections {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::PoseBusters {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::ChiralAtom {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::StereoBond {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::PlanarBond {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::Contact {
                guidance_weight, ..
            } => s(guidance_weight),
            Potential::TemplateReference {
                guidance_weight, ..
            } => s(guidance_weight),
        }
    }
}

fn symmetric_chain_com(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    buffer: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let (Some(sym_idx), Some(atom_pad_mask), Some(chain_src)) = (
        feats.symmetric_chain_index,
        feats.atom_pad_mask,
        atom_chain_id(feats),
    ) else {
        return empty();
    };
    let pair_raw = sym_idx.select(0, 0);
    if last_dim_empty(&pair_raw) {
        return empty();
    }

    let chain_1d = chain_src.select(0, 0);
    let pad_1d = atom_pad_mask.select(0, 0).to_kind(Kind::Bool);
    let max_c = chain_1d.max().int64_value(&[]) + 1;
    let clamped_chain = chain_1d.clamp(0, max_c - 1);
    let chain_sizes = Tensor::zeros([max_c], (Kind::Int64, coords.device())).scatter_add(
        0,
        &clamped_chain,
        &pad_1d.to_kind(Kind::Int64),
    );
    let non_ion = chain_sizes.gt(1);
    let pair_keep = non_ion
        .index_select(0, &pair_raw.select(0, 0))
        .logical_and(&non_ion.index_select(0, &pair_raw.select(0, 1)));
    let keep_idx = pair_keep.nonzero().squeeze_dim(-1);
    if keep_idx.numel() == 0 {
        return empty();
    }
    let pair = pair_raw.index_select(1, &keep_idx);

    let com = scatter_mean_chain(coords, &clamped_chain, &pad_1d);
    let (d, grad_com_var) = distance_var_and_grad(&com, &pair);
    let lb = Tensor::full_like(&d, buffer);
    let k = Tensor::ones_like(&d);
    let (e_elem, de) = flat_bottom_energy_and_deriv(&d, &k, Some(&lb), None, None);
    let energy = sum_energy_batch(&e_elem);
    if !need_grad {
        return (energy, Tensor::zeros_like(coords));
    }

    // Broadcast COM gradient to each chain's atoms (matches upstream `grad_atom[..., com_index, :]`),
    // masked by `atom_pad_mask` so padded atoms receive zero force.
    let grad_com = scatter_indexed_grad(&com, &pair, &de, &grad_com_var);
    let grad_atom = grad_com.index_select(-2, &clamped_chain)
        * pad_1d.unsqueeze(0).unsqueeze(-1).to_kind(Kind::Float);
    (energy, grad_atom)
}

fn vdw_overlap(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    buffer: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let (Some(atom_pad_mask), Some(ref_element), Some(chain_src), Some(conn_chains)) = (
        feats.atom_pad_mask,
        feats.ref_element,
        atom_chain_id(feats),
        feats.connected_chain_index,
    ) else {
        return empty();
    };

    let device = coords.device();
    let b = coords.size()[0];
    let m = coords.size()[1];
    if m < 2 {
        return empty();
    }

    let chain_1d = chain_src.select(0, 0);
    let pad_1d = atom_pad_mask.select(0, 0).to_kind(Kind::Bool);
    let max_c = chain_1d.max().int64_value(&[]) + 1;
    let clamped_chain = chain_1d.clamp(0, max_c - 1);
    let chain_sizes = Tensor::zeros([max_c], (Kind::Int64, device)).scatter_add(
        0,
        &clamped_chain,
        &pad_1d.to_kind(Kind::Int64),
    );
    let valid_atom = pad_1d.logical_and(&chain_sizes.gt(1).index_select(0, &clamped_chain));

    // Symmetric matrix of chains excluded from intermolecular VdW overlap (self + covalent links).
    let mut connected_mat = Tensor::eye(max_c, (Kind::Bool, device));
    let cc = conn_chains.select(0, 0);
    if !last_dim_empty(&cc) {
        let c0 = cc.select(0, 0).clamp(0, max_c - 1);
        let c1 = cc.select(0, 1).clamp(0, max_c - 1);
        let trues = Tensor::ones([c0.size()[0]], (Kind::Bool, device));
        let lin01 = &c0 * max_c + &c1;
        let lin10 = &c1 * max_c + &c0;
        let flat = connected_mat
            .flatten(0, 1)
            .index_put(&[Some(lin01)], &trues, false)
            .index_put(&[Some(lin10)], &trues, false);
        connected_mat = flat.reshape([max_c, max_c]);
    }

    let vdw = vdw_radii_tensor(device);
    let atom_vdw = ref_element
        .select(0, 0)
        .to_kind(Kind::Float)
        .matmul(&vdw.unsqueeze(-1))
        .squeeze_dim(-1);
    let scale = 1.0 - buffer;

    let mut total_energy = Tensor::zeros([b], (Kind::Float, device));
    let mut total_grad = if need_grad {
        Tensor::zeros_like(coords)
    } else {
        Tensor::zeros([1], (Kind::Float, device))
    };

    // Tiled upper-triangle scan bounds peak VRAM to O(B * TILE^2) even for 6,000+ atom complexes.
    let mut i0 = 0_i64;
    while i0 < m {
        let ti = VDW_TILE_SIZE.min(m - i0);
        let ci = coords.narrow(1, i0, ti);
        let vi = valid_atom.narrow(0, i0, ti);
        let chi = clamped_chain.narrow(0, i0, ti);
        let ri = atom_vdw.narrow(0, i0, ti);

        let mut j0 = i0;
        while j0 < m {
            let tj = VDW_TILE_SIZE.min(m - j0);
            let cj = coords.narrow(1, j0, tj);
            let vj = valid_atom.narrow(0, j0, tj);
            let chj = clamped_chain.narrow(0, j0, tj);
            let rj = atom_vdw.narrow(0, j0, tj);

            // Eligible pair mask [ti, tj]: both valid, not same/connected chain, and strictly j > i.
            let conn_block = connected_mat.index_select(0, &chi).index_select(1, &chj);
            let mut eligible = vi
                .unsqueeze(1)
                .logical_and(&vj.unsqueeze(0))
                .logical_and(&conn_block.logical_not());
            if i0 == j0 {
                let triu = Tensor::ones([ti, tj], (Kind::Bool, device)).triu(1);
                eligible = eligible.logical_and(&triu);
            }

            if bool::try_from(eligible.any()).unwrap_or(false) {
                let diff = ci.unsqueeze(2) - cj.unsqueeze(1); // [B, ti, tj, 3]
                let dist = diff.norm_scalaropt_dim(2, -1, false); // [B, ti, tj]
                let lb = (ri.unsqueeze(1) + rj.unsqueeze(0)) * scale; // [ti, tj]
                let active = dist
                    .lt_tensor(&lb.unsqueeze(0))
                    .logical_and(&eligible.unsqueeze(0));

                if bool::try_from(active.any()).unwrap_or(false) {
                    let active_f = active.to_kind(Kind::Float);
                    let e_tile = (&lb.unsqueeze(0) - &dist) * &active_f;
                    total_energy = total_energy
                        + e_tile.sum_dim_intlist(&[1i64, 2i64][..], false, Kind::Float);

                    if need_grad {
                        let safe_d = dist.clamp_min(1e-8).unsqueeze(-1);
                        let nonzero = dist.gt(1e-8).unsqueeze(-1).to_kind(Kind::Float);
                        // dE/d(dist) = -1 on active clashes -> grad_i = -r_hat, grad_j = +r_hat.
                        let force = -(&diff / safe_d) * nonzero * active_f.unsqueeze(-1);
                        let gi = force.sum_dim_intlist(&[2i64][..], false, Kind::Float);
                        let gj = (-force).sum_dim_intlist(&[1i64][..], false, Kind::Float);
                        let _ = total_grad.narrow(1, i0, ti).g_add_(&gi);
                        let _ = total_grad.narrow(1, j0, tj).g_add_(&gj);
                    }
                }
            }
            j0 += tj;
        }
        i0 += ti;
    }

    if !need_grad {
        total_grad = Tensor::zeros_like(coords);
    }
    (total_energy, total_grad)
}

fn connections(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    buffer: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let Some(conn) = feats.connected_atom_index else {
        return empty();
    };
    if last_dim_empty(conn) {
        return empty();
    }
    let pair_index = conn.select(0, 0);
    let (d, grad_var) = distance_var_and_grad(coords, &pair_index);
    let ub = Tensor::full_like(&d, buffer);
    let k = Tensor::ones_like(&d);
    let (e_elem, de) = flat_bottom_energy_and_deriv(&d, &k, None, Some(&ub), None);
    let energy = sum_energy_batch(&e_elem);
    let grad = if need_grad {
        scatter_indexed_grad(coords, &pair_index, &de, &grad_var)
    } else {
        Tensor::zeros_like(coords)
    };
    (energy, grad)
}

fn pose_busters(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    bond_buffer: f64,
    angle_buffer: f64,
    clash_buffer: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let (
        Some(pair_index),
        Some(lower),
        Some(upper),
        Some(bond_mask),
        Some(angle_mask),
        Some(ref_element),
    ) = (
        feats.rdkit_bounds_index,
        feats.rdkit_lower_bounds,
        feats.rdkit_upper_bounds,
        feats.rdkit_bounds_bond_mask,
        feats.rdkit_bounds_angle_mask,
        feats.ref_element,
    )
    else {
        return empty();
    };
    if last_dim_empty(pair_index) {
        return empty();
    }

    let pi = pair_index.select(0, 0);
    let lb0 = lower.select(0, 0).to_kind(Kind::Float);
    let ub0 = upper.select(0, 0).to_kind(Kind::Float);
    let bm = bond_mask.select(0, 0).to_kind(Kind::Bool);
    let am = angle_mask.select(0, 0).to_kind(Kind::Bool);
    let not_bm = bm.logical_not();
    let not_am = am.logical_not();
    let min_ba = bond_buffer.min(angle_buffer);

    let only_bond = bm.logical_and(&not_am);
    let only_angle = not_bm.logical_and(&am);
    let both_ba = bm.logical_and(&am);
    let neither = not_bm.logical_and(&not_am);

    let mut lb = lb0.shallow_clone();
    let mut ub = ub0.shallow_clone();
    lb = (&lb0 * (1.0 - bond_buffer)).where_self(&only_bond, &lb);
    ub = (&ub0 * (1.0 + bond_buffer)).where_self(&only_bond, &ub);
    lb = (&lb0 * (1.0 - angle_buffer)).where_self(&only_angle, &lb);
    ub = (&ub0 * (1.0 + angle_buffer)).where_self(&only_angle, &ub);
    lb = (&lb0 * (1.0 - min_ba)).where_self(&both_ba, &lb);
    ub = (&ub0 * (1.0 + min_ba)).where_self(&both_ba, &ub);
    lb = (&lb0 * (1.0 - clash_buffer)).where_self(&neither, &lb);
    ub = Tensor::full_like(&ub, f64::INFINITY).where_self(&neither, &ub);

    let vdw = vdw_radii_tensor(coords.device());
    let atom_vdw = ref_element
        .select(0, 0)
        .to_kind(Kind::Float)
        .matmul(&vdw.unsqueeze(-1))
        .squeeze_dim(-1);
    let cut = 0.35
        + (atom_vdw.index_select(0, &pi.select(0, 0)) + atom_vdw.index_select(0, &pi.select(0, 1)))
            * 0.5;
    lb = lb.maximum(&cut).where_self(&not_bm, &lb);
    ub = ub.minimum(&cut).where_self(&bm, &ub);

    let (d, grad_var) = distance_var_and_grad(coords, &pi);
    let k = Tensor::ones_like(&d);
    let (e_elem, de) =
        flat_bottom_energy_and_deriv(&d, &k, Some(&lb.unsqueeze(0)), Some(&ub.unsqueeze(0)), None);
    let energy = sum_energy_batch(&e_elem);
    let grad = if need_grad {
        scatter_indexed_grad(coords, &pi, &de, &grad_var)
    } else {
        Tensor::zeros_like(coords)
    };
    (energy, grad)
}

fn chiral(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    buffer: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let (Some(idx), Some(ori)) = (feats.chiral_atom_index, feats.chiral_atom_orientations) else {
        return empty();
    };
    if last_dim_empty(idx) {
        return empty();
    }
    let index = idx.select(0, 0);
    let o = ori.select(0, 0).to_kind(Kind::Bool);
    let (phi, grad_var) = dihedral_var_and_grad(coords, &index, false);

    let shape = o.size();
    let dev = coords.device();
    let lb_1d = Tensor::full(&shape, buffer, (Kind::Float, dev)).where_self(
        &o,
        &Tensor::full(&shape, f64::NEG_INFINITY, (Kind::Float, dev)),
    );
    let ub_1d = Tensor::full(&shape, f64::INFINITY, (Kind::Float, dev))
        .where_self(&o, &Tensor::full(&shape, -buffer, (Kind::Float, dev)));
    let k = Tensor::ones_like(&phi);
    let (e_elem, de) = flat_bottom_energy_and_deriv(
        &phi,
        &k,
        Some(&lb_1d.unsqueeze(0)),
        Some(&ub_1d.unsqueeze(0)),
        None,
    );
    let energy = sum_energy_batch(&e_elem);
    let grad = if need_grad {
        scatter_indexed_grad(coords, &index, &de, &grad_var)
    } else {
        Tensor::zeros_like(coords)
    };
    (energy, grad)
}

fn stereo(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    buffer: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let (Some(idx), Some(ori)) = (feats.stereo_bond_index, feats.stereo_bond_orientations) else {
        return empty();
    };
    if last_dim_empty(idx) {
        return empty();
    }
    let index = idx.select(0, 0);
    let o = ori.select(0, 0).to_kind(Kind::Bool);
    let (phi, grad_var) = dihedral_var_and_grad(coords, &index, true);

    let shape = o.size();
    let dev = coords.device();
    let lb_1d = Tensor::full(&shape, std::f64::consts::PI - buffer, (Kind::Float, dev)).where_self(
        &o,
        &Tensor::full(&shape, f64::NEG_INFINITY, (Kind::Float, dev)),
    );
    let ub_1d = Tensor::full(&shape, f64::INFINITY, (Kind::Float, dev))
        .where_self(&o, &Tensor::full(&shape, buffer, (Kind::Float, dev)));
    let k = Tensor::ones_like(&phi);
    let (e_elem, de) = flat_bottom_energy_and_deriv(
        &phi,
        &k,
        Some(&lb_1d.unsqueeze(0)),
        Some(&ub_1d.unsqueeze(0)),
        None,
    );
    let energy = sum_energy_batch(&e_elem);
    let grad = if need_grad {
        scatter_indexed_grad(coords, &index, &de, &grad_var)
    } else {
        Tensor::zeros_like(coords)
    };
    (energy, grad)
}

fn planar(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    buffer: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let Some(pb) = feats.planar_bond_index else {
        return empty();
    };
    if last_dim_empty(pb) {
        return empty();
    }
    // `planar_bond_index[0]` has shape `[6, N_bonds]`; build both improper quadruples
    // `[1, 2, 3, 0]` and `[4, 5, 0, 3]` per double bond -> `[4, 2 * N_bonds]`.
    let db = pb.select(0, 0);
    let device = coords.device();
    let imp0 = Tensor::from_slice(&[1_i64, 2, 3, 0]).to_device(device);
    let imp1 = Tensor::from_slice(&[4_i64, 5, 0, 3]).to_device(device);
    let q0 = db.index_select(0, &imp0);
    let q1 = db.index_select(0, &imp1);
    let index = Tensor::cat(&[&q0, &q1], 1);

    let (phi, grad_var) = dihedral_var_and_grad(coords, &index, true);
    let ub = Tensor::full_like(&phi, buffer);
    let k = Tensor::ones_like(&phi);
    let (e_elem, de) = flat_bottom_energy_and_deriv(&phi, &k, None, Some(&ub), None);
    let energy = sum_energy_batch(&e_elem);
    let grad = if need_grad {
        scatter_indexed_grad(coords, &index, &de, &grad_var)
    } else {
        Tensor::zeros_like(coords)
    };
    (energy, grad)
}

fn contact(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    union_lambda: f64,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let (Some(pair_index), Some(union_index), Some(thresholds)) = (
        feats.contact_pair_index,
        feats.contact_union_index,
        feats.contact_thresholds,
    ) else {
        return empty();
    };
    if last_dim_empty(pair_index) {
        return empty();
    }

    let pi = pair_index.select(0, 0);
    let uidx = union_index.select(0, 0).to_kind(Kind::Int64);
    let ub = thresholds.select(0, 0).to_kind(Kind::Float).unsqueeze(0);
    let neg_mask = feats
        .contact_negation_mask
        .map(|m| m.select(0, 0).to_kind(Kind::Bool).unsqueeze(0));

    let (d, grad_var) = distance_var_and_grad(coords, &pi);
    let k = Tensor::ones_like(&d);
    let (e_elem, de) = flat_bottom_energy_and_deriv(&d, &k, None, Some(&ub), neg_mask.as_ref());

    let b = coords.size()[0];
    let num_unions = uidx.max().int64_value(&[]) + 1;
    let uidx_exp = uidx.unsqueeze(0).expand_as(&e_elem);

    // Log-sum-exp stabilization per union group prevents exp(-lambda * energy) underflow.
    let neg_exp = (-union_lambda * &e_elem).exp();
    let z_sum = Tensor::zeros([b, num_unions], (Kind::Float, coords.device()))
        .scatter_add(-1, &uidx_exp, &neg_exp);
    let z_u = z_sum.gather(-1, &uidx_exp, false);
    let sm =
        (&neg_exp / z_u.clamp_min(1e-12)).where_self(&z_u.gt(0.0), &Tensor::zeros_like(&e_elem));
    let energy = (&e_elem * &sm).sum_dim_intlist(&[-1i64][..], false, Kind::Float);
    if !need_grad {
        return (energy, Tensor::zeros_like(coords));
    }

    // Exact analytical derivative of L = sum_i e_i * sm_i where sm_i = exp(-lambda e_i) / Z:
    // dL/de_k = sm_k * (1 - lambda * (e_k - f_u)), where f_u = sum_{i in u} e_i * sm_i.
    let f_sum = Tensor::zeros([b, num_unions], (Kind::Float, coords.device())).scatter_add(
        -1,
        &uidx_exp,
        &(&e_elem * &sm),
    );
    let f_u = f_sum.gather(-1, &uidx_exp, false);
    let d_softmin = &de * &sm * (1.0 - union_lambda * (&e_elem - &f_u));
    let grad = scatter_indexed_grad(coords, &pi, &d_softmin, &grad_var);
    (energy, grad)
}

fn template_reference(
    coords: &Tensor,
    feats: &PotentialBatchFeats<'_>,
    need_grad: bool,
) -> (Tensor, Tensor) {
    let empty = || (zeros_batch(coords), Tensor::zeros_like(coords));
    let (
        Some(tmask_all),
        Some(tforce),
        Some(tcb_all),
        Some(tthresh_all),
        Some(token_to_rep_atom),
        Some(atom_to_token),
        Some(token_index),
        Some(atom_pad_mask),
    ) = (
        feats.template_mask_cb,
        feats.template_force,
        feats.template_cb,
        feats.template_force_threshold,
        feats.token_to_rep_atom,
        feats.atom_to_token,
        feats.token_index,
        feats.atom_pad_mask,
    )
    else {
        return empty();
    };

    let device = coords.device();
    let forced_1d = tforce.select(0, 0).to_kind(Kind::Bool);
    let forced_idx = forced_1d.nonzero().squeeze_dim(-1);
    if forced_idx.numel() == 0 {
        return empty();
    }

    let ref_coords_t = tcb_all
        .select(0, 0)
        .index_select(0, &forced_idx)
        .to_kind(Kind::Float); // [Tf, N, 3]
    let ref_mask_t = tmask_all
        .select(0, 0)
        .index_select(0, &forced_idx)
        .to_kind(Kind::Float); // [Tf, N]
    let thresh_t = tthresh_all
        .select(0, 0)
        .index_select(0, &forced_idx)
        .to_kind(Kind::Float); // [Tf]

    let m = atom_pad_mask.size()[1];
    let atom_arange = Tensor::arange(m, (Kind::Float, device)).unsqueeze(-1);
    let ref_atom_index = token_to_rep_atom
        .select(0, 0)
        .to_kind(Kind::Float)
        .matmul(&atom_arange)
        .squeeze_dim(-1)
        .to_kind(Kind::Int64); // [N]
    let ref_token_index = atom_to_token
        .select(0, 0)
        .to_kind(Kind::Float)
        .matmul(&token_index.select(0, 0).to_kind(Kind::Float).unsqueeze(-1))
        .squeeze_dim(-1)
        .to_kind(Kind::Int64); // [M]

    let b = coords.size()[0];
    let n = ref_atom_index.size()[0];
    let tf = forced_idx.numel() as i64;
    let rep_coords = coords.index_select(-2, &ref_atom_index); // [B, N, 3]

    let mut total_energy = Tensor::zeros([b], (Kind::Float, device));
    let mut grad_token = Tensor::zeros([b, n, 3], (Kind::Float, device));

    for t_i in 0..tf {
        let rc = ref_coords_t
            .select(0, t_i)
            .unsqueeze(0)
            .expand([b, n, 3], false);
        let rm = ref_mask_t.select(0, t_i).unsqueeze(0).expand([b, n], false);
        let rm_bool = rm.gt(0.5);
        if !bool::try_from(rm_bool.any()).unwrap_or(false) {
            continue;
        }
        let aligned_ref = weighted_rigid_align(&rc, &rep_coords, &rm, &rm_bool);
        let r = &rep_coords - &aligned_ref;
        let d = r.norm_scalaropt_dim(2, -1, false);
        let thr_val = thresh_t.double_value(&[t_i]);
        let ub = Tensor::full([b, n], thr_val, (Kind::Float, device)).where_self(
            &rm_bool,
            &Tensor::full([b, n], f64::INFINITY, (Kind::Float, device)),
        );
        let k = Tensor::ones_like(&d);
        let (e_elem, de) = flat_bottom_energy_and_deriv(&d, &k, None, Some(&ub), None);
        total_energy = total_energy + sum_energy_batch(&e_elem);

        if need_grad {
            let safe_d = d.unsqueeze(-1).clamp_min(1e-8);
            let nonzero = d.gt(1e-8).unsqueeze(-1).to_kind(Kind::Float);
            let r_hat = (&r / safe_d) * nonzero;
            grad_token = grad_token + de.unsqueeze(-1) * r_hat * rm.unsqueeze(-1);
        }
    }

    if !need_grad {
        return (total_energy, Tensor::zeros_like(coords));
    }
    let pad_1d = atom_pad_mask
        .select(0, 0)
        .unsqueeze(0)
        .unsqueeze(-1)
        .to_kind(Kind::Float);
    let grad_atom = grad_token.index_select(-2, &ref_token_index) * pad_1d;
    (total_energy, grad_atom)
}
