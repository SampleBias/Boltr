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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(lo, hi));
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    return pack_bf16_u32(__float2bfloat16_rn(lo), __float2bfloat16_rn(hi));
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float fast_exp2f(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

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

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.ca.shared.global [%0], [%1], 16;\n"
        "  @!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n"
        "}\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(pred ? 1 : 0)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr
) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}
#endif

/*
 * Specialized Ampere+ Tensor-Core Flash TriangleAttention kernel for BF16, D = 32.
 *
 * Tile geometry & L2 locality:
 *   Br = 64 queries/block (4 warps x 16 queries/warp), Bc = 32 keys/tile, D = 32.
 *   Grid = (ceil(J / 64), H, B * I): all q_tiles and heads for the same (b, i) run in the
 *   same SM wave so K/V stay L2-resident (avoiding q_tiles-fold HBM reloads) alongside the
 *   compact [B, H, J, J] tri_bias. Uses 64 regs/thread (0 spills, 8 blocks/SM) and 5,248 B
 *   (5.125 KiB) SMEM.
 *   Requires 16-byte aligned q/k/v/out/gate base pointers (checked by caller).
 */
__global__ __launch_bounds__(128, 8) void tri_attn_fwd_bf16_d32_tc_kernel(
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
    // 40 bf16 = 80 bytes = 20 4-byte banks: 16B-aligned rows and 0-conflict LDS.32 / ldmatrix.
    constexpr int STRIDE = 40;
    constexpr float LOG2E = 1.44269504088896340736f;

    const int q_block = static_cast<int>(blockIdx.x) * BR;
    const int h = static_cast<int>(blockIdx.y);
    const int bi = static_cast<int>(blockIdx.z);
    const int b = bi / I;
    const int bh = b * H + h;

    const int tid_blk = static_cast<int>(threadIdx.x);
    const int warp_id = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int gid = lane >> 2;  // 0..7
    const int tid = lane & 3;   // 0..3

    const int64_t j64 = static_cast<int64_t>(J);
    const int64_t hd64 = static_cast<int64_t>(H) * D;
    const int64_t row_base = static_cast<int64_t>(bi) * j64 * hd64 + static_cast<int64_t>(h) * D;
    const __nv_bfloat16* k_row = k_ptr + row_base;
    const __nv_bfloat16* v_row = v_ptr + row_base;
    const __nv_bfloat16* tb_bh = tri_bias_ptr + static_cast<int64_t>(bh) * j64 * j64;
    const __nv_bfloat16* mask_bi = mask_ptr + static_cast<int64_t>(bi) * j64;

    const float scale_log2 = scale * LOG2E;
    const float inf_log2 = inf_val * LOG2E;

    // Load warp's 16x32 Q tile directly into MMA A-fragments (resident for all K/V tiles).
    const int q0 = q_block + warp_id * 16 + gid;
    const int q1 = q0 + 8;

    uint32_t qa0[4];
    uint32_t qa1[4];
    {
        const __nv_bfloat16* q_row = q_ptr + row_base;
        auto load_q_pair = [&](int q_idx, int d_off) -> uint32_t {
            if (q_idx < J) {
                return *reinterpret_cast<const uint32_t*>(
                    q_row + static_cast<int64_t>(q_idx) * hd64 + d_off
                );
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
    }

    __shared__ __align__(16) __nv_bfloat16 s_k[BC][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_v[BC][STRIDE];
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

    const int kk_cp = tid_blk >> 2;        // 0..31
    const int dd_cp = (tid_blk & 3) << 3;  // 0, 8, 16, 24
    const int vk_lo = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int vd_off = ((lane >> 4) & 1) * 8;

    for (int k_start = 0; k_start < J; k_start += BC) {
        // 1. Hardware 128-bit async copy of K and V tiles into SMEM (1 cp.async each per thread).
        const int k_idx_cp = k_start + kk_cp;
        const bool k_valid = (k_idx_cp < J);
        const int64_t kv_off = k_valid ? (static_cast<int64_t>(k_idx_cp) * hd64 + dd_cp) : 0;
        cp_async_ca_16(&s_k[kk_cp][dd_cp], k_row + kv_off, k_valid);
        cp_async_ca_16(&s_v[kk_cp][dd_cp], v_row + kv_off, k_valid);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        if (tid_blk < BC) {
            const int k_idx = k_start + tid_blk;
            if (k_idx < J) {
                const float mv = __bfloat162float(__ldg(&mask_bi[k_idx]));
                s_mask[tid_blk] = (mv - 1.0f) * inf_log2;
            } else {
                // True -INFINITY excludes out-of-bounds tail columns even on all-masked rows.
                s_mask[tid_blk] = -INFINITY;
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // 2. S_log2 = (scale * (Q @ K^T) + tri_bias + mask_bias) * log2(e), shape 16x32.
        float s[4][4];
        const bool full_k = (k_start + BC <= J);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kn = 8 * nt + gid;
            uint32_t kb_lo[2] = {
                *reinterpret_cast<const uint32_t*>(&s_k[kn][2 * tid]),
                *reinterpret_cast<const uint32_t*>(&s_k[kn][2 * tid + 8])
            };
            uint32_t kb_hi[2] = {
                *reinterpret_cast<const uint32_t*>(&s_k[kn][2 * tid + 16]),
                *reinterpret_cast<const uint32_t*>(&s_k[kn][2 * tid + 24])
            };

            const float zc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_m16n8k16_bf16(s[nt], qa0, kb_lo, zc);
            mma_m16n8k16_bf16(s[nt], qa1, kb_hi, s[nt]);

            const int c0 = 8 * nt + 2 * tid;
            const int k0 = k_start + c0;
            const int k1 = k0 + 1;
            const float mb0 = s_mask[c0];
            const float mb1 = s_mask[c0 + 1];

            float tb00, tb01, tb10, tb11;
            if (full_k) {
                const __nv_bfloat16* p0 =
                    (q0 < J) ? (tb_bh + static_cast<int64_t>(q0) * j64 + k0) : nullptr;
                const __nv_bfloat16* p1 =
                    (q1 < J) ? (tb_bh + static_cast<int64_t>(q1) * j64 + k0) : nullptr;
                tb00 = p0 ? __bfloat162float(__ldg(&p0[0])) : 0.0f;
                tb01 = p0 ? __bfloat162float(__ldg(&p0[1])) : 0.0f;
                tb10 = p1 ? __bfloat162float(__ldg(&p1[0])) : 0.0f;
                tb11 = p1 ? __bfloat162float(__ldg(&p1[1])) : 0.0f;
            } else {
                tb00 = (q0 < J && k0 < J)
                           ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q0) * j64 + k0]))
                           : 0.0f;
                tb01 = (q0 < J && k1 < J)
                           ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q0) * j64 + k1]))
                           : 0.0f;
                tb10 = (q1 < J && k0 < J)
                           ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q1) * j64 + k0]))
                           : 0.0f;
                tb11 = (q1 < J && k1 < J)
                           ? __bfloat162float(__ldg(&tb_bh[static_cast<int64_t>(q1) * j64 + k1]))
                           : 0.0f;
            }

            s[nt][0] = __fmaf_rn(s[nt][0], scale_log2, __fmaf_rn(tb00, LOG2E, mb0));
            s[nt][1] = __fmaf_rn(s[nt][1], scale_log2, __fmaf_rn(tb01, LOG2E, mb1));
            s[nt][2] = __fmaf_rn(s[nt][2], scale_log2, __fmaf_rn(tb10, LOG2E, mb0));
            s[nt][3] = __fmaf_rn(s[nt][3], scale_log2, __fmaf_rn(tb11, LOG2E, mb1));
        }

        // 3. Branchless online FP32 base-2 softmax across the 4 lanes owning each query row.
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
        const float alpha0 = (m0 > -INFINITY) ? fast_exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY) ? fast_exp2f(m1 - m1_new) : 0.0f;

        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        const float m0_sub = (m0_new > -INFINITY) ? m0_new : 0.0f;
        const float m1_sub = (m1_new > -INFINITY) ? m1_new : 0.0f;
        float p0_sum = 0.0f;
        float p1_sum = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = fast_exp2f(s[nt][0] - m0_sub);
            s[nt][1] = fast_exp2f(s[nt][1] - m0_sub);
            s[nt][2] = fast_exp2f(s[nt][2] - m1_sub);
            s[nt][3] = fast_exp2f(s[nt][3] - m1_sub);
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

        // 4. O += P @ V using hardware ldmatrix.x4.trans directly from non-transposed s_v.
        uint32_t pa[4];
        uint32_t vb0[2];
        uint32_t vb1[2];

        pa[0] = pack_f32_to_bf16_u32(s[0][0], s[0][1]);
        pa[1] = pack_f32_to_bf16_u32(s[0][2], s[0][3]);
        pa[2] = pack_f32_to_bf16_u32(s[1][0], s[1][1]);
        pa[3] = pack_f32_to_bf16_u32(s[1][2], s[1][3]);
        ldmatrix_x4_trans(vb0[0], vb0[1], vb1[0], vb1[1], &s_v[vk_lo][vd_off]);
        mma_m16n8k16_bf16(o_acc[0], pa, vb0, o_acc[0]);
        mma_m16n8k16_bf16(o_acc[1], pa, vb1, o_acc[1]);
        ldmatrix_x4_trans(vb0[0], vb0[1], vb1[0], vb1[1], &s_v[vk_lo][16 + vd_off]);
        mma_m16n8k16_bf16(o_acc[2], pa, vb0, o_acc[2]);
        mma_m16n8k16_bf16(o_acc[3], pa, vb1, o_acc[3]);

        pa[0] = pack_f32_to_bf16_u32(s[2][0], s[2][1]);
        pa[1] = pack_f32_to_bf16_u32(s[2][2], s[2][3]);
        pa[2] = pack_f32_to_bf16_u32(s[3][0], s[3][1]);
        pa[3] = pack_f32_to_bf16_u32(s[3][2], s[3][3]);
        ldmatrix_x4_trans(vb0[0], vb0[1], vb1[0], vb1[1], &s_v[16 + vk_lo][vd_off]);
        mma_m16n8k16_bf16(o_acc[0], pa, vb0, o_acc[0]);
        mma_m16n8k16_bf16(o_acc[1], pa, vb1, o_acc[1]);
        ldmatrix_x4_trans(vb0[0], vb0[1], vb1[0], vb1[1], &s_v[16 + vk_lo][16 + vd_off]);
        mma_m16n8k16_bf16(o_acc[2], pa, vb0, o_acc[2]);
        mma_m16n8k16_bf16(o_acc[3], pa, vb1, o_acc[3]);
        __syncthreads();
    }

    // 5. Epilogue: compute g_row/o_row outside the main loop to keep register usage at 64 (0 spills).
    const __nv_bfloat16* g_row = (gate_ptr != nullptr) ? (gate_ptr + row_base) : nullptr;
    __nv_bfloat16* o_row = out_ptr + row_base;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d0 = 8 * dt + 2 * tid;
        if (q0 < J) {
            const int64_t off0 = static_cast<int64_t>(q0) * hd64 + d0;
            float y0 = o_acc[dt][0] * inv_l0;
            float y1 = o_acc[dt][1] * inv_l0;
            if (g_row != nullptr) {
                const float2 gv = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(g_row + off0)
                );
                y0 *= sigmoidf_exact(gv.x);
                y1 *= sigmoidf_exact(gv.y);
            }
            *reinterpret_cast<__nv_bfloat162*>(o_row + off0) =
                __float22bfloat162_rn(make_float2(y0, y1));
        }
        if (q1 < J) {
            const int64_t off1 = static_cast<int64_t>(q1) * hd64 + d0;
            float y0 = o_acc[dt][2] * inv_l1;
            float y1 = o_acc[dt][3] * inv_l1;
            if (g_row != nullptr) {
                const float2 gv = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(g_row + off1)
                );
                y0 *= sigmoidf_exact(gv.x);
                y1 *= sigmoidf_exact(gv.y);
            }
            *reinterpret_cast<__nv_bfloat162*>(o_row + off1) =
                __float22bfloat162_rn(make_float2(y0, y1));
        }
    }
#else
    (void)q_ptr;
    (void)k_ptr;
    (void)v_ptr;
    (void)tri_bias_ptr;
    (void)mask_ptr;
    (void)gate_ptr;
    (void)out_ptr;
    (void)I;
    (void)J;
    (void)H;
    (void)scale;
    (void)inf_val;
    __trap();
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

struct ScopedCudaDevice {
    int prev_device = -1;
    bool switched = false;

    cudaError_t init(int target) {
        cudaError_t err = cudaGetDevice(&prev_device);
        if (err != cudaSuccess) {
            return err;
        }
        if (prev_device != target) {
            err = cudaSetDevice(target);
            if (err != cudaSuccess) {
                return err;
            }
            switched = true;
        }
        return cudaSuccess;
    }

    ~ScopedCudaDevice() {
        if (switched && prev_device >= 0) {
            (void)cudaSetDevice(prev_device);
        }
    }
};

constexpr float HOST_LOG2E = 1.44269504088896340736f;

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
    int D,
    float scale,
    float inf_val
) {
    if (device_idx < 0 || !q || !k || !v || !tri_bias || !mask || !out) {
        return BOLTR_CUDA_ERR_INVALID_ARG;
    }
    if (B <= 0 || I <= 0 || J <= 0 || H <= 0 || D <= 0) {
        return BOLTR_CUDA_ERR_INVALID_ARG;
    }
    if (!isfinite(scale) || !isfinite(scale * HOST_LOG2E) ||
        !isfinite(inf_val) || inf_val < 0.0f || !isfinite(inf_val * HOST_LOG2E)) {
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
    const int valid = validate_tri_attn_args(
        device_idx, q, k, v, tri_bias, mask, out, B, I, J, H, D, scale, inf_val
    );
    if (valid != BOLTR_CUDA_OK) {
        return valid;
    }

    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(device_idx);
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

    const uintptr_t ptr_align_mask =
        reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
        reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(out) |
        reinterpret_cast<uintptr_t>(gate);
    const int64_t bi = static_cast<int64_t>(B) * static_cast<int64_t>(I);
#if defined(BOLTR_CUDA_HAS_SM80)
    constexpr bool compiled_with_sm80 = true;
#else
    constexpr bool compiled_with_sm80 = false;
#endif
    if (compiled_with_sm80 && D == 32 && cc_major >= 8 && (ptr_align_mask & 15u) == 0u &&
        H <= 65535 && bi <= 65535) {
        const unsigned int q_tiles =
            static_cast<unsigned int>((static_cast<int64_t>(J) - 1) / 64 + 1);
        const dim3 grid(q_tiles, static_cast<unsigned int>(H), static_cast<unsigned int>(bi));
        const dim3 block(128u);
        tri_attn_fwd_bf16_d32_tc_kernel<<<grid, block, 0, nullptr>>>(
            q_bf, k_bf, v_bf, tb_bf, m_bf, g_bf, o_bf, I, J, H, scale, inf_val
        );
    } else {
        const int64_t q_blocks = (static_cast<int64_t>(J) - 1) / 4 + 1;
        if (q_blocks > 65535) {
            return BOLTR_CUDA_ERR_UNSUPPORTED;
        }
        const dim3 grid(
            static_cast<unsigned int>(I),
            static_cast<unsigned int>(q_blocks),
            static_cast<unsigned int>(static_cast<int64_t>(B) * static_cast<int64_t>(H))
        );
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
    const int valid = validate_tri_attn_args(
        device_idx, q, k, v, tri_bias, mask, out, B, I, J, H, D, scale, inf_val
    );
    if (valid != BOLTR_CUDA_OK) {
        return valid;
    }

    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(device_idx);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }

    const int64_t q_blocks = (static_cast<int64_t>(J) - 1) / 4 + 1;
    if (q_blocks > 65535) {
        return BOLTR_CUDA_ERR_UNSUPPORTED;
    }
    const dim3 grid(
        static_cast<unsigned int>(I),
        static_cast<unsigned int>(q_blocks),
        static_cast<unsigned int>(static_cast<int64_t>(B) * static_cast<int64_t>(H))
    );
    const dim3 block(128u);
    tri_attn_fwd_general_kernel<float><<<grid, block, 0, nullptr>>>(
        q, k, v, tri_bias, mask, gate, out, I, J, H, D, scale, inf_val
    );

    err = cudaGetLastError();
    return static_cast<int>(err);
}
