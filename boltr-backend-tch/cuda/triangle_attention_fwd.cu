#include "boltr_cuda_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float sigmoidf_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t pack_bf16_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    const uint16_t lo_bits = __bfloat16_as_ushort(lo);
    const uint16_t hi_bits = __bfloat16_as_ushort(hi);
    return static_cast<uint32_t>(lo_bits) | (static_cast<uint32_t>(hi_bits) << 16);
}

__device__ __forceinline__ uint32_t pack_f32_to_bf16_u32(float lo, float hi) {
    return pack_bf16_u32(__float2bfloat16_rn(lo), __float2bfloat16_rn(hi));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}
#endif

/*
 * Specialized Ampere+ Tensor-Core Flash TriangleAttention kernel for BF16, D = 32.
 *
 * Tile geometry:
 *   Br = 64 queries per block (4 warps x 16 queries/warp), Bc = 32 keys per tile, D = 32.
 *   Grid = (I, ceil(J / 64), B * H): blockIdx.x = i varies fastest so all SMs concurrently
 *   stream the exact same tri_bias[b, h, q_tile, k_tile] tile out of L2 cache.
 */
__global__ void tri_attn_fwd_bf16_d32_tc_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const __nv_bfloat16* __restrict__ tri_bias_ptr,
    const __nv_bfloat16* __restrict__ mask_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int I,
    int J,
    int H,
    float scale,
    float inf_val
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int D = 32;
    // Odd number of 4-byte shared memory banks (34 bf16 = 17 banks) avoids bank conflicts.
    constexpr int SMEM_STRIDE = 34;

    const int i = static_cast<int>(blockIdx.x);
    const int q_block = static_cast<int>(blockIdx.y) * BR;
    const int bh = static_cast<int>(blockIdx.z);
    const int b = bh / H;
    const int h = bh - b * H;

    const int tid_blk = static_cast<int>(threadIdx.x);
    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int gid = lane >> 2;  // 0..7
    const int tid = lane & 3;   // 0..3

    const int64_t j64 = static_cast<int64_t>(J);
    const int64_t i64 = static_cast<int64_t>(I);
    const int64_t h64 = static_cast<int64_t>(H);
    const int64_t hd64 = h64 * D;
    const int64_t row_base = ((static_cast<int64_t>(b) * i64 + static_cast<int64_t>(i)) * j64) * hd64
                             + static_cast<int64_t>(h) * D;
    const __nv_bfloat16* q_row = q_ptr + row_base;
    const __nv_bfloat16* k_row = k_ptr + row_base;
    const __nv_bfloat16* v_row = v_ptr + row_base;
    const __nv_bfloat16* g_row = (gate_ptr != nullptr) ? (gate_ptr + row_base) : nullptr;
    __nv_bfloat16* o_row = out_ptr + row_base;

    const __nv_bfloat16* tb_bh = tri_bias_ptr + static_cast<int64_t>(bh) * j64 * j64;
    const __nv_bfloat16* mask_bi = mask_ptr + (static_cast<int64_t>(b) * i64 + static_cast<int64_t>(i)) * j64;

    const __nv_bfloat16 bf16_zero = __float2bfloat16_rn(0.0f);

    // Load warp's 16x32 Q tile directly into MMA A-fragments (resident for all K/V tiles).
    const int q0 = q_block + warp_id * 16 + gid;
    const int q1 = q0 + 8;

    uint32_t qa0[4];
    uint32_t qa1[4];
    auto load_q_pair = [&](int q_idx, int d_off) -> uint32_t {
        if (q_idx < J) {
            const __nv_bfloat16* p = q_row + static_cast<int64_t>(q_idx) * hd64 + d_off;
            return pack_bf16_u32(p[0], p[1]);
        }
        return 0u;
    };
    qa0[0] = load_q_pair(q0, 2 * tid);
    qa0[1] = load_q_pair(q1, 2 * tid);
    qa0[2] = load_q_pair(q0, 2 * tid + 8);
    qa0[3] = load_q_pair(q1, 2 * tid + 8);
    qa1[0] = load_q_pair(q0, 2 * tid + 16);
    qa1[1] = load_q_pair(q1, 2 * tid + 16);
    qa1[2] = load_q_pair(q0, 2 * tid + 24);
    qa1[3] = load_q_pair(q1, 2 * tid + 24);

    __shared__ __nv_bfloat16 s_k[BC][SMEM_STRIDE];
    __shared__ __nv_bfloat16 s_v_t[D][SMEM_STRIDE];
    __shared__ float s_mask[BC];

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    for (int k_start = 0; k_start < J; k_start += BC) {
        // Coalesced load of K[k_start..+32, 0..32] and V^T[0..32, k_start..+32].
        #pragma unroll
        for (int idx = tid_blk; idx < BC * D; idx += 128) {
            const int kk = idx >> 5;
            const int dd = idx & 31;
            const int k_idx = k_start + kk;
            if (k_idx < J) {
                const int64_t off = static_cast<int64_t>(k_idx) * hd64 + dd;
                s_k[kk][dd] = k_row[off];
                s_v_t[dd][kk] = v_row[off];
            } else {
                s_k[kk][dd] = bf16_zero;
                s_v_t[dd][kk] = bf16_zero;
            }
        }
        if (tid_blk < BC) {
            const int k_idx = k_start + tid_blk;
            if (k_idx < J) {
                const float mv = __bfloat162float(__ldg(&mask_bi[k_idx]));
                s_mask[tid_blk] = (mv - 1.0f) * inf_val;
            } else {
                // True -INFINITY excludes out-of-bounds tail columns even on all-masked rows.
                s_mask[tid_blk] = -INFINITY;
            }
        }
        __syncthreads();

        // 1. S = scale * (Q @ K^T) + tri_bias + mask_bias, shape 16x32 split into four 16x8 tiles.
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kn = 8 * nt + gid;
            uint32_t kb_lo[2];
            uint32_t kb_hi[2];
            kb_lo[0] = pack_bf16_u32(s_k[kn][2 * tid], s_k[kn][2 * tid + 1]);
            kb_lo[1] = pack_bf16_u32(s_k[kn][2 * tid + 8], s_k[kn][2 * tid + 9]);
            kb_hi[0] = pack_bf16_u32(s_k[kn][2 * tid + 16], s_k[kn][2 * tid + 17]);
            kb_hi[1] = pack_bf16_u32(s_k[kn][2 * tid + 24], s_k[kn][2 * tid + 25]);

            const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_m16n8k16_bf16(s[nt], qa0, kb_lo, zc);
            mma_m16n8k16_bf16(s[nt], qa1, kb_hi, s[nt]);

            const int c0 = 8 * nt + 2 * tid;
            const int c1 = c0 + 1;
            const int k0 = k_start + c0;
            const int k1 = k_start + c1;
            const float mb0 = s_mask[c0];
            const float mb1 = s_mask[c1];

            const float tb00 = (q0 < J && k0 < J)
                                   ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q0) * j64 + k0]))
                                   : 0.0f;
            const float tb01 = (q0 < J && k1 < J)
                                   ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q0) * j64 + k1]))
                                   : 0.0f;
            const float tb10 = (q1 < J && k0 < J)
                                   ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q1) * j64 + k0]))
                                   : 0.0f;
            const float tb11 = (q1 < J && k1 < J)
                                   ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q1) * j64 + k1]))
                                   : 0.0f;

            s[nt][0] = s[nt][0] * scale + tb00 + mb0;
            s[nt][1] = s[nt][1] * scale + tb01 + mb1;
            s[nt][2] = s[nt][2] * scale + tb10 + mb0;
            s[nt][3] = s[nt][3] * scale + tb11 + mb1;
        }

        // 2. Online FP32 softmax across the 4 lanes owning each query row.
        float m0_tile = -INFINITY;
        float m1_tile = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            m0_tile = fmaxf(m0_tile, fmaxf(s[nt][0], s[nt][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s[nt][2], s[nt][3]));
        }
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 1));
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 2));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 1));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 2));

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0_new > -INFINITY && m0 > -INFINITY) ? expf(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1_new > -INFINITY && m1 > -INFINITY) ? expf(m1 - m1_new) : 0.0f;

        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        float p0_sum = 0.0f;
        float p1_sum = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = (s[nt][0] > -INFINITY && m0_new > -INFINITY) ? expf(s[nt][0] - m0_new) : 0.0f;
            s[nt][1] = (s[nt][1] > -INFINITY && m0_new > -INFINITY) ? expf(s[nt][1] - m0_new) : 0.0f;
            s[nt][2] = (s[nt][2] > -INFINITY && m1_new > -INFINITY) ? expf(s[nt][2] - m1_new) : 0.0f;
            s[nt][3] = (s[nt][3] > -INFINITY && m1_new > -INFINITY) ? expf(s[nt][3] - m1_new) : 0.0f;
            p0_sum += s[nt][0] + s[nt][1];
            p1_sum += s[nt][2] + s[nt][3];
        }
        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 2);
        l0 += p0_sum;
        l1 += p1_sum;
        m0 = m0_new;
        m1 = m1_new;

        // 3. Pack P (16x32) directly from MMA C-layout into MMA A-layout (zero shuffles/smem).
        uint32_t pa0[4];
        uint32_t pa1[4];
        pa0[0] = pack_f32_to_bf16_u32(s[0][0], s[0][1]);
        pa0[1] = pack_f32_to_bf16_u32(s[0][2], s[0][3]);
        pa0[2] = pack_f32_to_bf16_u32(s[1][0], s[1][1]);
        pa0[3] = pack_f32_to_bf16_u32(s[1][2], s[1][3]);
        pa1[0] = pack_f32_to_bf16_u32(s[2][0], s[2][1]);
        pa1[1] = pack_f32_to_bf16_u32(s[2][2], s[2][3]);
        pa1[2] = pack_f32_to_bf16_u32(s[3][0], s[3][1]);
        pa1[3] = pack_f32_to_bf16_u32(s[3][2], s[3][3]);

        // 4. O += P @ V via four 16x8 tiles across D = 32.
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int dn = 8 * dt + gid;
            uint32_t vb_lo[2];
            uint32_t vb_hi[2];
            vb_lo[0] = pack_bf16_u32(s_v_t[dn][2 * tid], s_v_t[dn][2 * tid + 1]);
            vb_lo[1] = pack_bf16_u32(s_v_t[dn][2 * tid + 8], s_v_t[dn][2 * tid + 9]);
            vb_hi[0] = pack_bf16_u32(s_v_t[dn][2 * tid + 16], s_v_t[dn][2 * tid + 17]);
            vb_hi[1] = pack_bf16_u32(s_v_t[dn][2 * tid + 24], s_v_t[dn][2 * tid + 25]);
            mma_m16n8k16_bf16(o_acc[dt], pa0, vb_lo, o_acc[dt]);
            mma_m16n8k16_bf16(o_acc[dt], pa1, vb_hi, o_acc[dt]);
        }
        __syncthreads();
    }

    // 5. Epilogue: normalize by 1/l, optional fused sigmoid(gate), write [B, I, J, H, D].
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d0 = 8 * dt + 2 * tid;
        const int d1 = d0 + 1;
        if (q0 < J) {
            const int64_t off0 = static_cast<int64_t>(q0) * hd64;
            float y0 = o_acc[dt][0] * inv_l0;
            float y1 = o_acc[dt][1] * inv_l0;
            if (g_row != nullptr) {
                y0 *= sigmoidf_exact(__bfloat162float(g_row[off0 + d0]));
                y1 *= sigmoidf_exact(__bfloat162float(g_row[off0 + d1]));
            }
            o_row[off0 + d0] = __float2bfloat16_rn(y0);
            o_row[off0 + d1] = __float2bfloat16_rn(y1);
        }
        if (q1 < J) {
            const int64_t off1 = static_cast<int64_t>(q1) * hd64;
            float y0 = o_acc[dt][2] * inv_l1;
            float y1 = o_acc[dt][3] * inv_l1;
            if (g_row != nullptr) {
                y0 *= sigmoidf_exact(__bfloat162float(g_row[off1 + d0]));
                y1 *= sigmoidf_exact(__bfloat162float(g_row[off1 + d1]));
            }
            o_row[off1 + d0] = __float2bfloat16_rn(y0);
            o_row[off1 + d1] = __float2bfloat16_rn(y1);
        }
    }
#endif
}

/*
 * General warp-per-query online-softmax Flash TriangleAttention kernel.
 * Supports arbitrary D in [1, 128] and both FP32 and BF16 with zero [I, H, J, J] HBM expansion.
 */
template <typename T>
__global__ void tri_attn_fwd_general_kernel(
    const T* __restrict__ q_ptr,
    const T* __restrict__ k_ptr,
    const T* __restrict__ v_ptr,
    const T* __restrict__ tri_bias_ptr,
    const T* __restrict__ mask_ptr,
    const T* __restrict__ gate_ptr,
    T* __restrict__ out_ptr,
    int I,
    int J,
    int H,
    int D,
    float scale,
    float inf_val
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int MAX_REGS = 4;  // 32 lanes * 4 = 128 max head dim

    const int i = static_cast<int>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q_idx = static_cast<int>(blockIdx.y) * WARPS_PER_BLOCK + warp_id;
    const int bh = static_cast<int>(blockIdx.z);
    if (q_idx >= J) {
        return;
    }

    const int b = bh / H;
    const int h = bh - b * H;
    const int64_t j64 = static_cast<int64_t>(J);
    const int64_t i64 = static_cast<int64_t>(I);
    const int64_t hd64 = static_cast<int64_t>(H) * static_cast<int64_t>(D);

    const int64_t row_base = ((static_cast<int64_t>(b) * i64 + static_cast<int64_t>(i)) * j64) * hd64
                             + static_cast<int64_t>(h) * static_cast<int64_t>(D);
    const T* q_vec = q_ptr + row_base + static_cast<int64_t>(q_idx) * hd64;
    const T* k_row = k_ptr + row_base;
    const T* v_row = v_ptr + row_base;
    const T* g_vec = (gate_ptr != nullptr) ? (gate_ptr + row_base + static_cast<int64_t>(q_idx) * hd64) : nullptr;
    T* o_vec = out_ptr + row_base + static_cast<int64_t>(q_idx) * hd64;

    const T* tb_row = tri_bias_ptr + (static_cast<int64_t>(bh) * j64 + static_cast<int64_t>(q_idx)) * j64;
    const T* mask_bi = mask_ptr + (static_cast<int64_t>(b) * i64 + static_cast<int64_t>(i)) * j64;

    float q_reg[MAX_REGS];
    float acc[MAX_REGS];
    #pragma unroll
    for (int r = 0; r < MAX_REGS; ++r) {
        const int d = lane + 32 * r;
        q_reg[r] = (d < D) ? to_f32(q_vec[d]) : 0.0f;
        acc[r] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int k_idx = 0; k_idx < J; ++k_idx) {
        const T* k_vec = k_row + static_cast<int64_t>(k_idx) * hd64;
        const T* v_vec = v_row + static_cast<int64_t>(k_idx) * hd64;

        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < MAX_REGS; ++r) {
            const int d = lane + 32 * r;
            if (d < D) {
                dot += q_reg[r] * to_f32(k_vec[d]);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        }

        float score = 0.0f;
        if (lane == 0) {
            const float tb = to_f32(__ldg(&tb_row[k_idx]));
            const float mv = to_f32(__ldg(&mask_bi[k_idx]));
            score = dot * scale + tb + (mv - 1.0f) * inf_val;
        }
        score = __shfl_sync(0xffffffffu, score, 0);

        const float m_new = fmaxf(m, score);
        const float alpha = (m_new > -INFINITY && m > -INFINITY) ? expf(m - m_new) : 0.0f;
        const float weight = (score > -INFINITY && m_new > -INFINITY) ? expf(score - m_new) : 0.0f;
        l = l * alpha + weight;
        m = m_new;

        #pragma unroll
        for (int r = 0; r < MAX_REGS; ++r) {
            const int d = lane + 32 * r;
            if (d < D) {
                acc[r] = acc[r] * alpha + weight * to_f32(v_vec[d]);
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int r = 0; r < MAX_REGS; ++r) {
        const int d = lane + 32 * r;
        if (d < D) {
            float y = acc[r] * inv_l;
            if (g_vec != nullptr) {
                y *= sigmoidf_exact(to_f32(g_vec[d]));
            }
            o_vec[d] = from_f32<T>(y);
        }
    }
}

int validate_tri_attn_args(
    int device_idx,
    const void* q,
    const void* k,
    const void* v,
    const void* tri_bias,
    const void* mask,
    void* out,
    int B,
    int I,
    int J,
    int H,
    int D
) {
    if (device_idx < 0 || !q || !k || !v || !tri_bias || !mask || !out) {
        return BOLTR_CUDA_ERR_INVALID_ARG;
    }
    if (B <= 0 || I <= 0 || J <= 0 || H <= 0 || D <= 0) {
        return BOLTR_CUDA_ERR_INVALID_ARG;
    }
    if (D > 128) {
        return BOLTR_CUDA_ERR_UNSUPPORTED;
    }
    const int64_t bh = static_cast<int64_t>(B) * static_cast<int64_t>(H);
    if (bh > 65535) {
        return BOLTR_CUDA_ERR_UNSUPPORTED;
    }
    return BOLTR_CUDA_OK;
}

}  // namespace

extern "C" int boltr_tri_attn_fwd_bf16(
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
) {
    const int valid = validate_tri_attn_args(device_idx, q, k, v, tri_bias, mask, out, B, I, J, H, D);
    if (valid != BOLTR_CUDA_OK) {
        return valid;
    }

    cudaError_t err = cudaSetDevice(device_idx);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }

    int cc_major = 0;
    err = cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device_idx);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }

    const auto* q_bf = static_cast<const __nv_bfloat16*>(q);
    const auto* k_bf = static_cast<const __nv_bfloat16*>(k);
    const auto* v_bf = static_cast<const __nv_bfloat16*>(v);
    const auto* tb_bf = static_cast<const __nv_bfloat16*>(tri_bias);
    const auto* m_bf = static_cast<const __nv_bfloat16*>(mask);
    const auto* g_bf = static_cast<const __nv_bfloat16*>(gate);
    auto* o_bf = static_cast<__nv_bfloat16*>(out);

    if (D == 32 && cc_major >= 8) {
        const unsigned int q_tiles = static_cast<unsigned int>((J + 63) / 64);
        if (q_tiles > 65535u) {
            return BOLTR_CUDA_ERR_UNSUPPORTED;
        }
        const dim3 grid(static_cast<unsigned int>(I), q_tiles, static_cast<unsigned int>(B * H));
        const dim3 block(128u);
        tri_attn_fwd_bf16_d32_tc_kernel<<<grid, block, 0, nullptr>>>(
            q_bf, k_bf, v_bf, tb_bf, m_bf, g_bf, o_bf, I, J, H, scale, inf_val
        );
    } else {
        const unsigned int q_blocks = static_cast<unsigned int>((J + 3) / 4);
        if (q_blocks > 65535u) {
            return BOLTR_CUDA_ERR_UNSUPPORTED;
        }
        const dim3 grid(static_cast<unsigned int>(I), q_blocks, static_cast<unsigned int>(B * H));
        const dim3 block(128u);
        tri_attn_fwd_general_kernel<__nv_bfloat16><<<grid, block, 0, nullptr>>>(
            q_bf, k_bf, v_bf, tb_bf, m_bf, g_bf, o_bf, I, J, H, D, scale, inf_val
        );
    }

    err = cudaGetLastError();
    return static_cast<int>(err);
}

extern "C" int boltr_tri_attn_fwd_f32(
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
) {
    const int valid = validate_tri_attn_args(device_idx, q, k, v, tri_bias, mask, out, B, I, J, H, D);
    if (valid != BOLTR_CUDA_OK) {
        return valid;
    }

    cudaError_t err = cudaSetDevice(device_idx);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }

    const unsigned int q_blocks = static_cast<unsigned int>((J + 3) / 4);
    if (q_blocks > 65535u) {
        return BOLTR_CUDA_ERR_UNSUPPORTED;
    }
    const dim3 grid(static_cast<unsigned int>(I), q_blocks, static_cast<unsigned int>(B * H));
    const dim3 block(128u);
    tri_attn_fwd_general_kernel<float><<<grid, block, 0, nullptr>>>(
        q, k, v, tri_bias, mask, gate, out, I, J, H, D, scale, inf_val
    );

    err = cudaGetLastError();
    return static_cast<int>(err);
}
