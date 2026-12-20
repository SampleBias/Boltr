//! Safe Rust wrappers for opt-in fused CUDA Pairformer kernels.
//!
//! Built only when `--features cuda-kernels` is enabled. When disabled or running on CPU,
//! all entrypoints return `Err(KernelFallback::NotCompiled | NonCudaDevice)` so callers
//! fall back to LibTorch SDPA / batched GEMM without altering default FP32 replay.

use std::fmt;
use tch::{Device, Kind, Tensor};

#[cfg(feature = "cuda-kernels")]
use std::ffi::{c_float, c_int, c_void};

const MAX_TRI_ATTN_HEAD_DIM: i64 = 128;
const MAX_TRI_MUL_LAYERNORM_DIM: i64 = 382;

/// True when custom CUDA Pairformer kernels were compiled into this binary.
#[must_use]
pub const fn is_compiled() -> bool {
    cfg!(feature = "cuda-kernels")
}

/// Outcome explaining why a fused CUDA kernel did not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelFallback {
    NotCompiled,
    NonCudaDevice,
    UnsupportedDtype(Kind),
    UnsupportedShape(&'static str),
    InvalidTensor(&'static str),
    CudaError(i32),
}

impl fmt::Display for KernelFallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiled => write!(f, "cuda-kernels feature is not enabled"),
            Self::NonCudaDevice => write!(f, "tensor is not on a CUDA device"),
            Self::UnsupportedDtype(k) => write!(f, "unsupported tensor dtype: {k:?}"),
            Self::UnsupportedShape(msg) => write!(f, "unsupported tensor shape: {msg}"),
            Self::InvalidTensor(msg) => write!(f, "invalid tensor contract: {msg}"),
            Self::CudaError(code) => write!(f, "CUDA runtime/launch error code {code}"),
        }
    }
}

impl std::error::Error for KernelFallback {}

#[cfg(feature = "cuda-kernels")]
mod ffi {
    use std::ffi::{c_float, c_int, c_void};

    pub const BOLTR_CUDA_OK: c_int = 0;
    pub const BOLTR_CUDA_ERR_INVALID_ARG: c_int = -1;
    pub const BOLTR_CUDA_ERR_UNSUPPORTED: c_int = -2;

    extern "C" {
        pub fn boltr_tri_attn_fwd_bf16(
            device_idx: c_int,
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            tri_bias: *const c_void,
            mask: *const c_void,
            gate: *const c_void,
            out: *mut c_void,
            b: c_int,
            i: c_int,
            j: c_int,
            h: c_int,
            d: c_int,
            scale: c_float,
            inf_val: c_float,
        ) -> c_int;

        pub fn boltr_tri_attn_fwd_f32(
            device_idx: c_int,
            q: *const c_float,
            k: *const c_float,
            v: *const c_float,
            tri_bias: *const c_float,
            mask: *const c_float,
            gate: *const c_float,
            out: *mut c_float,
            b: c_int,
            i: c_int,
            j: c_int,
            h: c_int,
            d: c_int,
            scale: c_float,
            inf_val: c_float,
        ) -> c_int;

        pub fn boltr_tri_mul_gate_pack_fwd_bf16(
            device_idx: c_int,
            p: *const c_void,
            g: *const c_void,
            mask: *const c_void,
            a_out: *mut c_void,
            b_out: *mut c_void,
            b: c_int,
            s: i64,
            d: c_int,
        ) -> c_int;

        pub fn boltr_tri_mul_gate_pack_fwd_f32(
            device_idx: c_int,
            p: *const c_float,
            g: *const c_float,
            mask: *const c_float,
            a_out: *mut c_float,
            b_out: *mut c_float,
            b: c_int,
            s: i64,
            d: c_int,
        ) -> c_int;

        pub fn boltr_tri_mul_transpose_layernorm_fwd_bf16(
            device_idx: c_int,
            c_bd: *const c_void,
            weight: *const c_void,
            bias: *const c_void,
            out: *mut c_void,
            b: c_int,
            s: i64,
            d: c_int,
            eps: c_float,
        ) -> c_int;

        pub fn boltr_tri_mul_transpose_layernorm_fwd_f32(
            device_idx: c_int,
            c_bd: *const c_float,
            weight: *const c_float,
            bias: *const c_float,
            out: *mut c_float,
            b: c_int,
            s: i64,
            d: c_int,
            eps: c_float,
        ) -> c_int;

        pub fn boltr_mul_sigmoid_fwd_bf16(
            device_idx: c_int,
            p: *const c_void,
            g: *const c_void,
            out: *mut c_void,
            numel: i64,
        ) -> c_int;

        pub fn boltr_mul_sigmoid_fwd_f32(
            device_idx: c_int,
            p: *const c_float,
            g: *const c_float,
            out: *mut c_float,
            numel: i64,
        ) -> c_int;
    }

    pub fn map_status(code: c_int) -> Result<(), super::KernelFallback> {
        match code {
            BOLTR_CUDA_OK => Ok(()),
            BOLTR_CUDA_ERR_INVALID_ARG => Err(super::KernelFallback::InvalidTensor(
                "CUDA kernel rejected invalid argument",
            )),
            BOLTR_CUDA_ERR_UNSUPPORTED => Err(super::KernelFallback::UnsupportedShape(
                "CUDA kernel grid/dimension limit exceeded",
            )),
            other => Err(super::KernelFallback::CudaError(other)),
        }
    }
}

fn cuda_device_index(device: Device) -> Result<i32, KernelFallback> {
    match device {
        Device::Cuda(idx) => i32::try_from(idx)
            .map_err(|_| KernelFallback::InvalidTensor("CUDA device index overflows i32")),
        _ => Err(KernelFallback::NonCudaDevice),
    }
}

fn check_supported_kind(kind: Kind) -> Result<Kind, KernelFallback> {
    match kind {
        Kind::BFloat16 | Kind::Float => Ok(kind),
        other => Err(KernelFallback::UnsupportedDtype(other)),
    }
}

fn to_positive_i32(v: i64, msg: &'static str) -> Result<i32, KernelFallback> {
    if v <= 0 {
        return Err(KernelFallback::InvalidTensor(msg));
    }
    i32::try_from(v).map_err(|_| KernelFallback::UnsupportedShape(msg))
}

fn require_same_device_kind(t: &Tensor, device: Device, kind: Kind) -> Result<(), KernelFallback> {
    if t.device() != device {
        return Err(KernelFallback::InvalidTensor("tensor device mismatch"));
    }
    if t.kind() != kind {
        return Err(KernelFallback::InvalidTensor("tensor dtype mismatch"));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TriAttnDims {
    b: i32,
    i: i32,
    j: i32,
    h: i32,
    d: i32,
    kind: Kind,
}

#[allow(clippy::too_many_arguments)]
fn validate_triangle_attention_inputs(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    tri_bias: &Tensor,
    mask: &Tensor,
    gate: Option<&Tensor>,
    no_heads: i64,
    head_dim: i64,
    scale: f64,
    inf_val: f64,
) -> Result<TriAttnDims, KernelFallback> {
    let device = q.device();
    let kind = check_supported_kind(q.kind())?;

    let scale_f32 = scale as f32;
    let inf_f32 = inf_val as f32;
    if !scale_f32.is_finite()
        || !(scale_f32 * std::f32::consts::LOG2_E).is_finite()
        || !inf_f32.is_finite()
        || inf_f32 < 0.0
        || !(inf_f32 * std::f32::consts::LOG2_E).is_finite()
    {
        return Err(KernelFallback::InvalidTensor(
            "scale or inf_val is non-finite/negative or overflows f32 LOG2E",
        ));
    }

    let q_size = q.size();
    if q_size.len() != 4 {
        return Err(KernelFallback::InvalidTensor("q must be 4D [B, I, J, H*D]"));
    }
    let (b, i, j, hd) = (q_size[0], q_size[1], q_size[2], q_size[3]);
    let expected_hd = no_heads
        .checked_mul(head_dim)
        .ok_or(KernelFallback::InvalidTensor("H*D overflow"))?;
    if hd != expected_hd {
        return Err(KernelFallback::InvalidTensor("q last dim != H*D"));
    }
    if head_dim > MAX_TRI_ATTN_HEAD_DIM {
        return Err(KernelFallback::UnsupportedShape("head_dim > 128"));
    }

    let b_i32 = to_positive_i32(b, "B must be positive i32")?;
    let i_i32 = to_positive_i32(i, "I must be positive i32")?;
    let j_i32 = to_positive_i32(j, "J must be positive i32")?;
    let h_i32 = to_positive_i32(no_heads, "H must be positive i32")?;
    let d_i32 = to_positive_i32(head_dim, "D must be positive i32")?;

    require_same_device_kind(k, device, kind)?;
    require_same_device_kind(v, device, kind)?;
    require_same_device_kind(tri_bias, device, kind)?;
    require_same_device_kind(mask, device, kind)?;
    if k.size() != q_size || v.size() != q_size {
        return Err(KernelFallback::InvalidTensor("k/v shape mismatch with q"));
    }
    if tri_bias.size() != [b, no_heads, j, j] {
        return Err(KernelFallback::InvalidTensor(
            "tri_bias must have shape [B, H, J, J]",
        ));
    }
    if mask.size() != [b, i, j] {
        return Err(KernelFallback::InvalidTensor(
            "mask must have shape [B, I, J]",
        ));
    }
    if let Some(g) = gate {
        require_same_device_kind(g, device, kind)?;
        if g.size() != q_size {
            return Err(KernelFallback::InvalidTensor("gate shape mismatch with q"));
        }
    }

    Ok(TriAttnDims {
        b: b_i32,
        i: i_i32,
        j: j_i32,
        h: h_i32,
        d: d_i32,
        kind,
    })
}

/// Fused Flash-style TriangleAttention forward pass.
///
/// Expected shapes (all on the same CUDA device and matching `BFloat16` or `Float` dtype):
/// - `q`, `k`, `v`: `[B, I, J, H * D]`
/// - `tri_bias`: `[B, H, J, J]`
/// - `mask`: `[B, I, J]`
/// - `gate`: optional `[B, I, J, H * D]` (when `Some`, applies `out *= sigmoid(gate)` in epilogue)
///
/// Enqueues asynchronously onto `device`'s legacy default CUDA stream (`cudaStream_t = 0`),
/// matching LibTorch's default stream; callers using non-default CUDA streams must synchronize
/// or keep the default stream active.
///
/// Returns `[B, I, J, H * D]` on the same device and dtype.
#[allow(clippy::too_many_arguments)]
pub fn try_triangle_attention_fwd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    tri_bias: &Tensor,
    mask: &Tensor,
    gate: Option<&Tensor>,
    no_heads: i64,
    head_dim: i64,
    scale: f64,
    inf_val: f64,
) -> Result<Tensor, KernelFallback> {
    if !is_compiled() {
        return Err(KernelFallback::NotCompiled);
    }

    let device = q.device();
    let device_idx = cuda_device_index(device)?;
    let dims = validate_triangle_attention_inputs(
        q, k, v, tri_bias, mask, gate, no_heads, head_dim, scale, inf_val,
    )?;

    #[cfg(feature = "cuda-kernels")]
    {
        let q_size = q.size();
        let q_c = q.contiguous();
        let k_c = k.contiguous();
        let v_c = v.contiguous();
        let tb_c = tri_bias.contiguous();
        let m_c = mask.contiguous();
        let g_c = gate.map(Tensor::contiguous);
        let out = Tensor::empty(&q_size, (dims.kind, device));

        let status = match dims.kind {
            Kind::BFloat16 => {
                let g_ptr = g_c
                    .as_ref()
                    .map_or(std::ptr::null(), |t| t.data_ptr() as *const c_void);
                // SAFETY: Every input and `out` is a live, contiguous CUDA tensor on `device_idx`
                // with verified `BFloat16` dtype and exact dimensions matching `(b, i, j, h, d)`.
                // `out` is freshly allocated and exclusively owned (no aliasing). The kernel
                // enqueues asynchronously onto the default CUDA stream (matching LibTorch's
                // default stream), so `CUDACachingAllocator` preserves FIFO lifetime ordering
                // on that stream even after temporary contiguous wrappers drop on the host.
                unsafe {
                    ffi::boltr_tri_attn_fwd_bf16(
                        device_idx as c_int,
                        q_c.data_ptr() as *const c_void,
                        k_c.data_ptr() as *const c_void,
                        v_c.data_ptr() as *const c_void,
                        tb_c.data_ptr() as *const c_void,
                        m_c.data_ptr() as *const c_void,
                        g_ptr,
                        out.data_ptr(),
                        dims.b as c_int,
                        dims.i as c_int,
                        dims.j as c_int,
                        dims.h as c_int,
                        dims.d as c_int,
                        scale as c_float,
                        inf_val as c_float,
                    )
                }
            }
            Kind::Float => {
                let g_ptr = g_c
                    .as_ref()
                    .map_or(std::ptr::null(), |t| t.data_ptr() as *const c_float);
                // SAFETY: Same contiguity, dtype (`Float`), device, bounds, non-aliasing, and
                // default-stream FIFO allocator lifetime guarantees as the `BFloat16` branch above.
                unsafe {
                    ffi::boltr_tri_attn_fwd_f32(
                        device_idx as c_int,
                        q_c.data_ptr() as *const c_float,
                        k_c.data_ptr() as *const c_float,
                        v_c.data_ptr() as *const c_float,
                        tb_c.data_ptr() as *const c_float,
                        m_c.data_ptr() as *const c_float,
                        g_ptr,
                        out.data_ptr() as *mut c_float,
                        dims.b as c_int,
                        dims.i as c_int,
                        dims.j as c_int,
                        dims.h as c_int,
                        dims.d as c_int,
                        scale as c_float,
                        inf_val as c_float,
                    )
                }
            }
            _ => unreachable!("checked above"),
        };
        ffi::map_status(status)?;
        Ok(out)
    }

    #[cfg(not(feature = "cuda-kernels"))]
    {
        let _ = (device_idx, dims);
        Err(KernelFallback::NotCompiled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GatePackDims {
    b: i32,
    n: i64,
    s: i64,
    d: i32,
    kind: Kind,
}

fn validate_gate_pack_inputs(
    p: &Tensor,
    g: &Tensor,
    mask: &Tensor,
) -> Result<GatePackDims, KernelFallback> {
    let device = p.device();
    let kind = check_supported_kind(p.kind())?;

    let p_size = p.size();
    if p_size.len() != 4 {
        return Err(KernelFallback::InvalidTensor("p must be 4D [B, N, N, 2*D]"));
    }
    let (b, n0, n1, two_d) = (p_size[0], p_size[1], p_size[2], p_size[3]);
    if n0 != n1 || n0 <= 0 || two_d <= 0 || two_d % 2 != 0 {
        return Err(KernelFallback::InvalidTensor(
            "p must be square with positive even channel dim",
        ));
    }
    let d = two_d / 2;
    let s = n0
        .checked_mul(n1)
        .ok_or(KernelFallback::UnsupportedShape("N*N overflow"))?;
    let b_i32 = to_positive_i32(b, "B must be positive i32")?;
    let d_i32 = to_positive_i32(d, "D must be positive i32")?;

    require_same_device_kind(g, device, kind)?;
    require_same_device_kind(mask, device, kind)?;
    if g.size() != p_size {
        return Err(KernelFallback::InvalidTensor("g shape mismatch with p"));
    }
    if mask.size() != [b, n0, n1] {
        return Err(KernelFallback::InvalidTensor(
            "mask must have shape [B, N, N]",
        ));
    }

    Ok(GatePackDims {
        b: b_i32,
        n: n0,
        s,
        d: d_i32,
        kind,
    })
}

/// Fused TriangleMultiplication gate + mask + transpose into `[B, D, N, N]` cuBLAS layout.
///
/// Expected shapes: `p`, `g` `[B, N, N, 2*D]`; `mask` `[B, N, N]`.
/// Enqueues asynchronously onto `device`'s legacy default CUDA stream (`cudaStream_t = 0`),
/// matching LibTorch's default stream.
/// Returns contiguous `(a, b)` each of shape `[B, D, N, N]`.
pub fn try_triangle_mult_gate_pack(
    p: &Tensor,
    g: &Tensor,
    mask: &Tensor,
) -> Result<(Tensor, Tensor), KernelFallback> {
    if !is_compiled() {
        return Err(KernelFallback::NotCompiled);
    }

    let device = p.device();
    let device_idx = cuda_device_index(device)?;
    let dims = validate_gate_pack_inputs(p, g, mask)?;

    #[cfg(feature = "cuda-kernels")]
    {
        let p_c = p.contiguous();
        let g_c = g.contiguous();
        let m_c = mask.contiguous();
        let a_out = Tensor::empty(
            [i64::from(dims.b), i64::from(dims.d), dims.n, dims.n],
            (dims.kind, device),
        );
        let b_out = Tensor::empty(
            [i64::from(dims.b), i64::from(dims.d), dims.n, dims.n],
            (dims.kind, device),
        );

        let status = match dims.kind {
            Kind::BFloat16 => {
                // SAFETY: `p_c`, `g_c`, `m_c`, `a_out`, and `b_out` are live, contiguous CUDA
                // tensors on `device_idx` with verified `BFloat16` dtype and exact `(b, s, d)`
                // sizes; `a_out` and `b_out` are disjoint freshly allocated buffers, and async
                // launch onto the default CUDA stream relies on `CUDACachingAllocator` FIFO ordering.
                unsafe {
                    ffi::boltr_tri_mul_gate_pack_fwd_bf16(
                        device_idx as c_int,
                        p_c.data_ptr() as *const c_void,
                        g_c.data_ptr() as *const c_void,
                        m_c.data_ptr() as *const c_void,
                        a_out.data_ptr(),
                        b_out.data_ptr(),
                        dims.b as c_int,
                        dims.s,
                        dims.d as c_int,
                    )
                }
            }
            Kind::Float => {
                // SAFETY: Same verified invariants as the `BFloat16` branch for `Float`.
                unsafe {
                    ffi::boltr_tri_mul_gate_pack_fwd_f32(
                        device_idx as c_int,
                        p_c.data_ptr() as *const c_float,
                        g_c.data_ptr() as *const c_float,
                        m_c.data_ptr() as *const c_float,
                        a_out.data_ptr() as *mut c_float,
                        b_out.data_ptr() as *mut c_float,
                        dims.b as c_int,
                        dims.s,
                        dims.d as c_int,
                    )
                }
            }
            _ => unreachable!("checked above"),
        };
        ffi::map_status(status)?;
        Ok((a_out, b_out))
    }

    #[cfg(not(feature = "cuda-kernels"))]
    {
        let _ = (device_idx, dims);
        Err(KernelFallback::NotCompiled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TransposeLnDims {
    b: i32,
    d: i32,
    n0: i64,
    n1: i64,
    s: i64,
    kind: Kind,
}

fn validate_transpose_layernorm_inputs(
    c_bd: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<TransposeLnDims, KernelFallback> {
    let device = c_bd.device();
    let kind = check_supported_kind(c_bd.kind())?;

    let eps_f32 = eps as f32;
    if !eps_f32.is_finite() || eps_f32 < 0.0 {
        return Err(KernelFallback::InvalidTensor(
            "eps must be finite non-negative in f32",
        ));
    }

    let size = c_bd.size();
    if size.len() != 4 {
        return Err(KernelFallback::InvalidTensor(
            "c_bd must be 4D [B, D, N, N]",
        ));
    }
    let (b, d, n0, n1) = (size[0], size[1], size[2], size[3]);
    if n0 <= 0 || n1 <= 0 {
        return Err(KernelFallback::InvalidTensor("N must be positive"));
    }
    if d > MAX_TRI_MUL_LAYERNORM_DIM {
        return Err(KernelFallback::UnsupportedShape("D > 382"));
    }
    let s = n0
        .checked_mul(n1)
        .ok_or(KernelFallback::UnsupportedShape("N*N overflow"))?;
    let b_i32 = to_positive_i32(b, "B must be positive i32")?;
    let d_i32 = to_positive_i32(d, "D must be positive i32")?;

    require_same_device_kind(weight, device, kind)?;
    require_same_device_kind(bias, device, kind)?;
    if weight.size() != [d] || bias.size() != [d] {
        return Err(KernelFallback::InvalidTensor(
            "weight/bias must have shape [D]",
        ));
    }

    Ok(TransposeLnDims {
        b: b_i32,
        d: d_i32,
        n0,
        n1,
        s,
        kind,
    })
}

/// Fused `[B, D, N, N] -> [B, N, N, D]` transpose and FP32 affine LayerNorm.
///
/// Enqueues asynchronously onto `device`'s legacy default CUDA stream (`cudaStream_t = 0`),
/// matching LibTorch's default stream.
pub fn try_triangle_mult_transpose_layernorm(
    c_bd: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<Tensor, KernelFallback> {
    if !is_compiled() {
        return Err(KernelFallback::NotCompiled);
    }

    let device = c_bd.device();
    let device_idx = cuda_device_index(device)?;
    let dims = validate_transpose_layernorm_inputs(c_bd, weight, bias, eps)?;

    #[cfg(feature = "cuda-kernels")]
    {
        let c_c = c_bd.contiguous();
        let w_c = weight.contiguous();
        let b_c = bias.contiguous();
        let out = Tensor::empty(
            [i64::from(dims.b), dims.n0, dims.n1, i64::from(dims.d)],
            (dims.kind, device),
        );

        let status = match dims.kind {
            Kind::BFloat16 => {
                // SAFETY: `c_c`, `w_c`, `b_c`, and freshly allocated `out` are contiguous CUDA
                // `BFloat16` tensors on `device_idx` matching `(b, s, d)` with zero aliasing;
                // async default-stream launch relies on `CUDACachingAllocator` FIFO ordering.
                unsafe {
                    ffi::boltr_tri_mul_transpose_layernorm_fwd_bf16(
                        device_idx as c_int,
                        c_c.data_ptr() as *const c_void,
                        w_c.data_ptr() as *const c_void,
                        b_c.data_ptr() as *const c_void,
                        out.data_ptr(),
                        dims.b as c_int,
                        dims.s,
                        dims.d as c_int,
                        eps as c_float,
                    )
                }
            }
            Kind::Float => {
                // SAFETY: Same verified invariants as the `BFloat16` branch for `Float`.
                unsafe {
                    ffi::boltr_tri_mul_transpose_layernorm_fwd_f32(
                        device_idx as c_int,
                        c_c.data_ptr() as *const c_float,
                        w_c.data_ptr() as *const c_float,
                        b_c.data_ptr() as *const c_float,
                        out.data_ptr() as *mut c_float,
                        dims.b as c_int,
                        dims.s,
                        dims.d as c_int,
                        eps as c_float,
                    )
                }
            }
            _ => unreachable!("checked above"),
        };
        ffi::map_status(status)?;
        Ok(out)
    }

    #[cfg(not(feature = "cuda-kernels"))]
    {
        let _ = (device_idx, dims);
        Err(KernelFallback::NotCompiled)
    }
}

fn validate_mul_sigmoid_inputs(p: &Tensor, g: &Tensor) -> Result<(Kind, i64), KernelFallback> {
    let device = p.device();
    let kind = check_supported_kind(p.kind())?;
    require_same_device_kind(g, device, kind)?;

    if g.size() != p.size() {
        return Err(KernelFallback::InvalidTensor("g shape mismatch with p"));
    }
    let numel = i64::try_from(p.numel())
        .map_err(|_| KernelFallback::UnsupportedShape("numel overflows i64"))?;
    if numel <= 0 {
        return Err(KernelFallback::InvalidTensor("empty tensor"));
    }
    Ok((kind, numel))
}

/// Fused elementwise `p * sigmoid(g)` on contiguous CUDA tensors.
///
/// Enqueues asynchronously onto `device`'s legacy default CUDA stream (`cudaStream_t = 0`),
/// matching LibTorch's default stream.
pub fn try_mul_sigmoid(p: &Tensor, g: &Tensor) -> Result<Tensor, KernelFallback> {
    if !is_compiled() {
        return Err(KernelFallback::NotCompiled);
    }

    let device = p.device();
    let device_idx = cuda_device_index(device)?;
    let (kind, numel) = validate_mul_sigmoid_inputs(p, g)?;

    #[cfg(feature = "cuda-kernels")]
    {
        let size = p.size();
        let p_c = p.contiguous();
        let g_c = g.contiguous();
        let out = Tensor::empty(&size, (kind, device));

        let status = match kind {
            Kind::BFloat16 => {
                // SAFETY: `p_c`, `g_c`, and freshly allocated `out` are contiguous CUDA `BFloat16`
                // tensors on `device_idx` with `numel` elements and no aliasing; async launch
                // onto the default CUDA stream relies on `CUDACachingAllocator` FIFO ordering.
                unsafe {
                    ffi::boltr_mul_sigmoid_fwd_bf16(
                        device_idx as c_int,
                        p_c.data_ptr() as *const c_void,
                        g_c.data_ptr() as *const c_void,
                        out.data_ptr(),
                        numel,
                    )
                }
            }
            Kind::Float => {
                // SAFETY: Same verified invariants as the `BFloat16` branch for `Float`.
                unsafe {
                    ffi::boltr_mul_sigmoid_fwd_f32(
                        device_idx as c_int,
                        p_c.data_ptr() as *const c_float,
                        g_c.data_ptr() as *const c_float,
                        out.data_ptr() as *mut c_float,
                        numel,
                    )
                }
            }
            _ => unreachable!("checked above"),
        };
        ffi::map_status(status)?;
        Ok(out)
    }

    #[cfg(not(feature = "cuda-kernels"))]
    {
        let _ = (device_idx, kind, numel);
        Err(KernelFallback::NotCompiled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_tensors_return_non_cuda_or_not_compiled() {
        let q = Tensor::zeros([1, 4, 4, 16], (Kind::Float, Device::Cpu));
        let tb = Tensor::zeros([1, 2, 4, 4], (Kind::Float, Device::Cpu));
        let mask = Tensor::ones([1, 4, 4], (Kind::Float, Device::Cpu));
        let res = try_triangle_attention_fwd(&q, &q, &q, &tb, &mask, None, 2, 8, 0.3535, 1e9);
        if is_compiled() {
            assert_eq!(res.unwrap_err(), KernelFallback::NonCudaDevice);
        } else {
            assert_eq!(res.unwrap_err(), KernelFallback::NotCompiled);
        }
    }

    #[test]
    fn gate_pack_cpu_returns_non_cuda_or_not_compiled() {
        let p = Tensor::zeros([1, 4, 4, 16], (Kind::Float, Device::Cpu));
        let mask = Tensor::ones([1, 4, 4], (Kind::Float, Device::Cpu));
        let res = try_triangle_mult_gate_pack(&p, &p, &mask);
        if is_compiled() {
            assert_eq!(res.unwrap_err(), KernelFallback::NonCudaDevice);
        } else {
            assert_eq!(res.unwrap_err(), KernelFallback::NotCompiled);
        }
    }

    #[test]
    fn triangle_attention_validation_rejects_bad_contracts() {
        let q = Tensor::zeros([1, 4, 4, 128], (Kind::BFloat16, Device::Cpu));
        let tb = Tensor::zeros([1, 4, 4, 4], (Kind::BFloat16, Device::Cpu));
        let mask = Tensor::ones([1, 4, 4], (Kind::BFloat16, Device::Cpu));
        assert!(validate_triangle_attention_inputs(
            &q,
            &q,
            &q,
            &tb,
            &mask,
            Some(&q),
            4,
            32,
            0.176776,
            1e9
        )
        .is_ok());

        // Unsupported dtype (Half / Int64)
        let q_f16 = q.to_kind(Kind::Half);
        assert!(matches!(
            validate_triangle_attention_inputs(
                &q_f16, &q_f16, &q_f16, &tb, &mask, None, 4, 32, 0.1, 1e9
            ),
            Err(KernelFallback::UnsupportedDtype(Kind::Half))
        ));

        // Non-finite scale / negative inf / f32 overflow on narrowing or LOG2E scaling
        assert!(matches!(
            validate_triangle_attention_inputs(&q, &q, &q, &tb, &mask, None, 4, 32, f64::NAN, 1e9),
            Err(KernelFallback::InvalidTensor(_))
        ));
        assert!(matches!(
            validate_triangle_attention_inputs(&q, &q, &q, &tb, &mask, None, 4, 32, 0.1, -1.0),
            Err(KernelFallback::InvalidTensor(_))
        ));
        assert!(matches!(
            validate_triangle_attention_inputs(&q, &q, &q, &tb, &mask, None, 4, 32, 1e308, 1e9),
            Err(KernelFallback::InvalidTensor(_))
        ));
        assert!(matches!(
            validate_triangle_attention_inputs(&q, &q, &q, &tb, &mask, None, 4, 32, 0.1, 3.0e38),
            Err(KernelFallback::InvalidTensor(_))
        ));

        // Head dim > 128 unsupported
        let q_big = Tensor::zeros([1, 4, 4, 258], (Kind::Float, Device::Cpu));
        let tb_f32 = Tensor::zeros([1, 2, 4, 4], (Kind::Float, Device::Cpu));
        let mask_f32 = Tensor::ones([1, 4, 4], (Kind::Float, Device::Cpu));
        assert!(matches!(
            validate_triangle_attention_inputs(
                &q_big, &q_big, &q_big, &tb_f32, &mask_f32, None, 2, 129, 0.1, 1e9
            ),
            Err(KernelFallback::UnsupportedShape(_))
        ));

        // Mismatched H*D, tri_bias, mask, gate
        assert!(matches!(
            validate_triangle_attention_inputs(&q, &q, &q, &tb, &mask, None, 4, 16, 0.1, 1e9),
            Err(KernelFallback::InvalidTensor(_))
        ));
        let bad_tb = Tensor::zeros([1, 2, 4, 4], (Kind::BFloat16, Device::Cpu));
        assert!(matches!(
            validate_triangle_attention_inputs(&q, &q, &q, &bad_tb, &mask, None, 4, 32, 0.1, 1e9),
            Err(KernelFallback::InvalidTensor(_))
        ));
        let bad_mask = Tensor::ones([1, 4, 3], (Kind::BFloat16, Device::Cpu));
        assert!(matches!(
            validate_triangle_attention_inputs(&q, &q, &q, &tb, &bad_mask, None, 4, 32, 0.1, 1e9),
            Err(KernelFallback::InvalidTensor(_))
        ));
        let bad_gate = Tensor::zeros([1, 4, 4, 64], (Kind::BFloat16, Device::Cpu));
        assert!(matches!(
            validate_triangle_attention_inputs(
                &q,
                &q,
                &q,
                &tb,
                &mask,
                Some(&bad_gate),
                4,
                32,
                0.1,
                1e9
            ),
            Err(KernelFallback::InvalidTensor(_))
        ));
    }

    #[test]
    fn triangle_mult_validation_rejects_bad_contracts() {
        let p = Tensor::zeros([1, 8, 8, 256], (Kind::BFloat16, Device::Cpu));
        let m = Tensor::ones([1, 8, 8], (Kind::BFloat16, Device::Cpu));
        assert!(validate_gate_pack_inputs(&p, &p, &m).is_ok());

        // Odd 2*D rejected
        let p_odd = Tensor::zeros([1, 8, 8, 15], (Kind::Float, Device::Cpu));
        let m_f32 = Tensor::ones([1, 8, 8], (Kind::Float, Device::Cpu));
        assert!(matches!(
            validate_gate_pack_inputs(&p_odd, &p_odd, &m_f32),
            Err(KernelFallback::InvalidTensor(_))
        ));

        // Non-square rejected
        let p_rect = Tensor::zeros([1, 8, 7, 16], (Kind::Float, Device::Cpu));
        assert!(matches!(
            validate_gate_pack_inputs(&p_rect, &p_rect, &m_f32),
            Err(KernelFallback::InvalidTensor(_))
        ));

        // Transpose+LayerNorm: valid D=128 vs unsupported D=384 vs negative eps
        let c_ok = Tensor::zeros([1, 128, 8, 8], (Kind::Float, Device::Cpu));
        let w_ok = Tensor::ones([128], (Kind::Float, Device::Cpu));
        let b_ok = Tensor::zeros([128], (Kind::Float, Device::Cpu));
        assert!(validate_transpose_layernorm_inputs(&c_ok, &w_ok, &b_ok, 1e-5).is_ok());
        assert!(matches!(
            validate_transpose_layernorm_inputs(&c_ok, &w_ok, &b_ok, -1e-5),
            Err(KernelFallback::InvalidTensor(_))
        ));
        assert!(matches!(
            validate_transpose_layernorm_inputs(&c_ok, &w_ok, &b_ok, f64::NAN),
            Err(KernelFallback::InvalidTensor(_))
        ));
        assert!(matches!(
            validate_transpose_layernorm_inputs(&c_ok, &w_ok, &b_ok, 1e308),
            Err(KernelFallback::InvalidTensor(_))
        ));

        let c_big = Tensor::zeros([1, 384, 8, 8], (Kind::Float, Device::Cpu));
        let w_big = Tensor::ones([384], (Kind::Float, Device::Cpu));
        let b_big = Tensor::zeros([384], (Kind::Float, Device::Cpu));
        assert!(matches!(
            validate_transpose_layernorm_inputs(&c_big, &w_big, &b_big, 1e-5),
            Err(KernelFallback::UnsupportedShape(_))
        ));
    }

    #[test]
    fn transpose_layernorm_and_mul_sigmoid_cpu_and_validation() {
        let c = Tensor::zeros([1, 16, 4, 4], (Kind::Float, Device::Cpu));
        let w = Tensor::ones([16], (Kind::Float, Device::Cpu));
        let b = Tensor::zeros([16], (Kind::Float, Device::Cpu));
        let ln_res = try_triangle_mult_transpose_layernorm(&c, &w, &b, 1e-5);
        let ms_res = try_mul_sigmoid(&c, &c);
        if is_compiled() {
            assert_eq!(ln_res.unwrap_err(), KernelFallback::NonCudaDevice);
            assert_eq!(ms_res.unwrap_err(), KernelFallback::NonCudaDevice);
        } else {
            assert_eq!(ln_res.unwrap_err(), KernelFallback::NotCompiled);
            assert_eq!(ms_res.unwrap_err(), KernelFallback::NotCompiled);
        }

        assert!(validate_mul_sigmoid_inputs(&c, &c).is_ok());
        let bad_shape = Tensor::zeros([1, 16, 4, 3], (Kind::Float, Device::Cpu));
        assert!(matches!(
            validate_mul_sigmoid_inputs(&c, &bad_shape),
            Err(KernelFallback::InvalidTensor(_))
        ));
        let bad_dtype = c.to_kind(Kind::BFloat16);
        assert!(matches!(
            validate_mul_sigmoid_inputs(&c, &bad_dtype),
            Err(KernelFallback::InvalidTensor(_))
        ));
        let empty = Tensor::zeros([0, 4], (Kind::Float, Device::Cpu));
        assert!(matches!(
            validate_mul_sigmoid_inputs(&empty, &empty),
            Err(KernelFallback::InvalidTensor(_))
        ));
    }
}
