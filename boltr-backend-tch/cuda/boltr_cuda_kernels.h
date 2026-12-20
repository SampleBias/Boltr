/*
 * Boltr fused CUDA kernels for Pairformer TriangleAttention and TriangleMultiplication.
 *
 * Pure C ABI with zero LibTorch C++ header or CXX11-ABI coupling. All pointers must
 * point to contiguous device memory on `device_idx`, and every call executes on the
 * device's default CUDA stream (matching LibTorch's default stream).
 */

#ifndef BOLTR_CUDA_KERNELS_H
#define BOLTR_CUDA_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum BoltrCudaStatus {
    BOLTR_CUDA_OK = 0,
    BOLTR_CUDA_ERR_INVALID_ARG = -1,
    BOLTR_CUDA_ERR_UNSUPPORTED = -2,
};

/*
 * Fused Flash-style TriangleAttention forward pass.
 *
 * Tensor layouts (all contiguous on `device_idx`):
 *   q, k, v  : [B, I, J, H, D]
 *   tri_bias : [B, H, J, J]      (broadcast across all I rows; stays resident in L2)
 *   mask     : [B, I, J]         (mask_bias = (mask - 1.0) * inf_val in FP32)
 *   gate     : [B, I, J, H, D]   (optional; pass NULL to skip output gating)
 *   out      : [B, I, J, H, D]
 *
 * Returns 0 on success, negative BoltrCudaStatus on validation/support rejection,
 * or positive cudaError_t on CUDA runtime/launch failure.
 */
int boltr_tri_attn_fwd_bf16(
    int device_idx,
    const void* q,
    const void* k,
    const void* v,
    const void* tri_bias,
    const void* mask,
    const void* gate,
    void* out,
    int B,
    int I,
    int J,
    int H,
    int D,
    float scale,
    float inf_val
);

int boltr_tri_attn_fwd_f32(
    int device_idx,
    const float* q,
    const float* k,
    const float* v,
    const float* tri_bias,
    const float* mask,
    const float* gate,
    float* out,
    int B,
    int I,
    int J,
    int H,
    int D,
    float scale,
    float inf_val
);

/*
 * Fused TriangleMultiplication input gate + mask + transpose into cuBLAS layout:
 *   p, g       : [B, S, 2*D] where S = N*N
 *   mask       : [B, S]
 *   a_out,b_out: [B, D, S] contiguous
 */
int boltr_tri_mul_gate_pack_fwd_bf16(
    int device_idx,
    const void* p,
    const void* g,
    const void* mask,
    void* a_out,
    void* b_out,
    int B,
    int64_t S,
    int D
);

int boltr_tri_mul_gate_pack_fwd_f32(
    int device_idx,
    const float* p,
    const float* g,
    const float* mask,
    float* a_out,
    float* b_out,
    int B,
    int64_t S,
    int D
);

/*
 * Fused TriangleMultiplication output transpose [B, D, S] -> [B, S, D] + FP32 LayerNorm.
 *   c_bd   : [B, D, S] contiguous
 *   weight : [D] contiguous
 *   bias   : [D] contiguous
 *   out    : [B, S, D] contiguous
 */
int boltr_tri_mul_transpose_layernorm_fwd_bf16(
    int device_idx,
    const void* c_bd,
    const void* weight,
    const void* bias,
    void* out,
    int B,
    int64_t S,
    int D,
    float eps
);

int boltr_tri_mul_transpose_layernorm_fwd_f32(
    int device_idx,
    const float* c_bd,
    const float* weight,
    const float* bias,
    float* out,
    int B,
    int64_t S,
    int D,
    float eps
);

/*
 * Fused elementwise out[i] = p[i] * sigmoid(g[i]) for [numel] contiguous buffers.
 */
int boltr_mul_sigmoid_fwd_bf16(
    int device_idx,
    const void* p,
    const void* g,
    void* out,
    int64_t numel
);

int boltr_mul_sigmoid_fwd_f32(
    int device_idx,
    const float* p,
    const float* g,
    float* out,
    int64_t numel
);

#ifdef __cplusplus
}
#endif

#endif /* BOLTR_CUDA_KERNELS_H */
