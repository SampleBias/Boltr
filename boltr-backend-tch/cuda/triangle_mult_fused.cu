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

/*
 * Fused gate + mask + 32x32 coalesced transpose:
 *   p, g : [B, S, 2*D] -> a_out, b_out : [B, D, S]
 *   a_out[b, d, s] = p[b, s, d] * sigmoid(g[b, s, d]) * mask[b, s]
 *   b_out[b, d, s] = p[b, s, D + d] * sigmoid(g[b, s, D + d]) * mask[b, s]
 */
template <typename T>
__global__ void tri_mul_gate_pack_kernel(
    const T* __restrict__ p_ptr,
    const T* __restrict__ g_ptr,
    const T* __restrict__ mask_ptr,
    T* __restrict__ a_out,
    T* __restrict__ b_out,
    int64_t S,
    int D
) {
    constexpr int TILE = 32;
    constexpr int BLOCK_ROWS = 8;

    __shared__ T s_a[TILE][TILE + 1];
    __shared__ T s_b[TILE][TILE + 1];
    __shared__ float s_mask[TILE];

    const int64_t s_base = static_cast<int64_t>(blockIdx.x) * TILE;
    const int d_base = static_cast<int>(blockIdx.y) * TILE;
    const int b = static_cast<int>(blockIdx.z);
    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7

    const int64_t d64 = static_cast<int64_t>(D);
    const int64_t two_d64 = 2 * d64;
    const T* p_b = p_ptr + static_cast<int64_t>(b) * S * two_d64;
    const T* g_b = g_ptr + static_cast<int64_t>(b) * S * two_d64;
    const T* m_b = mask_ptr + static_cast<int64_t>(b) * S;
    T* a_b = a_out + static_cast<int64_t>(b) * d64 * S;
    T* b_b = b_out + static_cast<int64_t>(b) * d64 * S;

    if (ty == 0) {
        const int64_t s_idx = s_base + tx;
        s_mask[tx] = (s_idx < S) ? to_f32(m_b[s_idx]) : 0.0f;
    }
    __syncthreads();

    const int d_in = d_base + tx;
    #pragma unroll
    for (int r = ty; r < TILE; r += BLOCK_ROWS) {
        const int64_t s_in = s_base + r;
        if (s_in < S && d_in < D) {
            const float mv = s_mask[r];
            const int64_t off_a = s_in * two_d64 + d_in;
            const int64_t off_b = off_a + d64;
            const float va = to_f32(p_b[off_a]) * sigmoidf_exact(to_f32(g_b[off_a])) * mv;
            const float vb = to_f32(p_b[off_b]) * sigmoidf_exact(to_f32(g_b[off_b])) * mv;
            s_a[r][tx] = from_f32<T>(va);
            s_b[r][tx] = from_f32<T>(vb);
        }
    }
    __syncthreads();

    const int64_t s_out = s_base + tx;
    #pragma unroll
    for (int r = ty; r < TILE; r += BLOCK_ROWS) {
        const int d_out = d_base + r;
        if (d_out < D && s_out < S) {
            const int64_t out_off = static_cast<int64_t>(d_out) * S + s_out;
            a_b[out_off] = s_a[tx][r];
            b_b[out_off] = s_b[tx][r];
        }
    }
}

/*
 * Fused [B, D, S] -> [B, S, D] transpose + exact two-pass FP32 LayerNorm across D.
 * Dynamic shared memory size: 32 * (D | 1) * sizeof(float).
 */
template <typename T>
__global__ void tri_mul_transpose_layernorm_kernel(
    const T* __restrict__ c_bd,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int64_t S,
    int D,
    int smem_stride,
    float eps
) {
    constexpr int TILE_S = 32;
    constexpr int WARPS = 4;

    extern __shared__ float sh[];

    const int64_t s_base = static_cast<int64_t>(blockIdx.x) * TILE_S;
    const int b = static_cast<int>(blockIdx.y);
    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..3

    const int64_t d64 = static_cast<int64_t>(D);
    const T* c_b = c_bd + static_cast<int64_t>(b) * d64 * S;
    T* out_b = out + static_cast<int64_t>(b) * S * d64;

    // 1. Coalesced read along S into bank-conflict-free sh[tx][d].
    const int64_t s_read = s_base + tx;
    if (s_read < S) {
        for (int d = ty; d < D; d += WARPS) {
            sh[tx * smem_stride + d] = to_f32(c_b[static_cast<int64_t>(d) * S + s_read]);
        }
    }
    __syncthreads();

    // 2. Each warp computes exact two-pass FP32 LayerNorm for 8 rows and writes coalesced along D.
    const float inv_d = 1.0f / static_cast<float>(D);
    for (int r = ty; r < TILE_S; r += WARPS) {
        const int64_t s_idx = s_base + r;
        if (s_idx >= S) {
            continue;
        }
        const float* row = sh + r * smem_stride;
        float sum = 0.0f;
        for (int d = tx; d < D; d += 32) {
            sum += row[d];
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        const float mean = sum * inv_d;

        float var_sum = 0.0f;
        for (int d = tx; d < D; d += 32) {
            const float diff = row[d] - mean;
            var_sum += diff * diff;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            var_sum += __shfl_xor_sync(0xffffffffu, var_sum, offset);
        }
        const float inv_std = rsqrtf(var_sum * inv_d + eps);

        T* out_row = out_b + s_idx * d64;
        for (int d = tx; d < D; d += 32) {
            const float norm_val = (row[d] - mean) * inv_std;
            const float w = to_f32(__ldg(&weight[d]));
            const float bi = to_f32(__ldg(&bias[d]));
            out_row[d] = from_f32<T>(norm_val * w + bi);
        }
    }
}

template <typename T>
__global__ void mul_sigmoid_kernel(
    const T* __restrict__ p,
    const T* __restrict__ g,
    T* __restrict__ out,
    int64_t numel
) {
    const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = idx0; idx < numel; idx += stride) {
        const float v = to_f32(p[idx]) * sigmoidf_exact(to_f32(g[idx]));
        out[idx] = from_f32<T>(v);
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

template <typename T>
int launch_gate_pack(
    int device_idx,
    const T* p,
    const T* g,
    const T* mask,
    T* a_out,
    T* b_out,
    int B,
    int64_t S,
    int D
) {
    if (device_idx < 0 || !p || !g || !mask || !a_out || !b_out || B <= 0 || S <= 0 || D <= 0) {
        return BOLTR_CUDA_ERR_INVALID_ARG;
    }
    const int64_t s_tiles = (S - 1) / 32 + 1;
    const int64_t d_tiles = (static_cast<int64_t>(D) - 1) / 32 + 1;
    if (s_tiles > 2147483647LL || d_tiles > 65535 || B > 65535) {
        return BOLTR_CUDA_ERR_UNSUPPORTED;
    }
    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(device_idx);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    const dim3 grid(
        static_cast<unsigned int>(s_tiles),
        static_cast<unsigned int>(d_tiles),
        static_cast<unsigned int>(B)
    );
    const dim3 block(32u, 8u);
    tri_mul_gate_pack_kernel<T><<<grid, block, 0, nullptr>>>(p, g, mask, a_out, b_out, S, D);
    err = cudaGetLastError();
    return static_cast<int>(err);
}

template <typename T>
int launch_transpose_layernorm(
    int device_idx,
    const T* c_bd,
    const T* weight,
    const T* bias,
    T* out,
    int B,
    int64_t S,
    int D,
    float eps
) {
    if (device_idx < 0 || !c_bd || !weight || !bias || !out ||
        B <= 0 || S <= 0 || D <= 0 || !isfinite(eps) || eps < 0.0f) {
        return BOLTR_CUDA_ERR_INVALID_ARG;
    }
    // Keep dynamic shared memory within 48 KiB default limit: 32 * 383 * 4 = 49,024 bytes.
    if (D > 382) {
        return BOLTR_CUDA_ERR_UNSUPPORTED;
    }
    const int64_t s_tiles = (S - 1) / 32 + 1;
    if (s_tiles > 2147483647LL || B > 65535) {
        return BOLTR_CUDA_ERR_UNSUPPORTED;
    }
    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(device_idx);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    const int smem_stride = D | 1;
    const size_t smem_bytes = static_cast<size_t>(32) * static_cast<size_t>(smem_stride) * sizeof(float);
    const dim3 grid(static_cast<unsigned int>(s_tiles), static_cast<unsigned int>(B));
    const dim3 block(32u, 4u);
    tri_mul_transpose_layernorm_kernel<T><<<grid, block, smem_bytes, nullptr>>>(
        c_bd, weight, bias, out, S, D, smem_stride, eps
    );
    err = cudaGetLastError();
    return static_cast<int>(err);
}

template <typename T>
int launch_mul_sigmoid(
    int device_idx,
    const T* p,
    const T* g,
    T* out,
    int64_t numel
) {
    if (device_idx < 0 || !p || !g || !out || numel <= 0) {
        return BOLTR_CUDA_ERR_INVALID_ARG;
    }
    ScopedCudaDevice dev_guard;
    cudaError_t err = dev_guard.init(device_idx);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    const int64_t raw_blocks = (numel - 1) / 256 + 1;
    const unsigned int blocks = static_cast<unsigned int>(raw_blocks < 65535 ? raw_blocks : 65535);
    mul_sigmoid_kernel<T><<<blocks, 256u, 0, nullptr>>>(p, g, out, numel);
    err = cudaGetLastError();
    return static_cast<int>(err);
}

}  // namespace

extern "C" int boltr_tri_mul_gate_pack_fwd_bf16(
    int device_idx,
    const void* p,
    const void* g,
    const void* mask,
    void* a_out,
    void* b_out,
    int B,
    int64_t S,
    int D
) {
    return launch_gate_pack<__nv_bfloat16>(
        device_idx,
        static_cast<const __nv_bfloat16*>(p),
        static_cast<const __nv_bfloat16*>(g),
        static_cast<const __nv_bfloat16*>(mask),
        static_cast<__nv_bfloat16*>(a_out),
        static_cast<__nv_bfloat16*>(b_out),
        B,
        S,
        D
    );
}

extern "C" int boltr_tri_mul_gate_pack_fwd_f32(
    int device_idx,
    const float* p,
    const float* g,
    const float* mask,
    float* a_out,
    float* b_out,
    int B,
    int64_t S,
    int D
) {
    return launch_gate_pack<float>(device_idx, p, g, mask, a_out, b_out, B, S, D);
}

extern "C" int boltr_tri_mul_transpose_layernorm_fwd_bf16(
    int device_idx,
    const void* c_bd,
    const void* weight,
    const void* bias,
    void* out,
    int B,
    int64_t S,
    int D,
    float eps
) {
    return launch_transpose_layernorm<__nv_bfloat16>(
        device_idx,
        static_cast<const __nv_bfloat16*>(c_bd),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        B,
        S,
        D,
        eps
    );
}

extern "C" int boltr_tri_mul_transpose_layernorm_fwd_f32(
    int device_idx,
    const float* c_bd,
    const float* weight,
    const float* bias,
    float* out,
    int B,
    int64_t S,
    int D,
    float eps
) {
    return launch_transpose_layernorm<float>(device_idx, c_bd, weight, bias, out, B, S, D, eps);
}

extern "C" int boltr_mul_sigmoid_fwd_bf16(
    int device_idx,
    const void* p,
    const void* g,
    void* out,
    int64_t numel
) {
    return launch_mul_sigmoid<__nv_bfloat16>(
        device_idx,
        static_cast<const __nv_bfloat16*>(p),
        static_cast<const __nv_bfloat16*>(g),
        static_cast<__nv_bfloat16*>(out),
        numel
    );
}

extern "C" int boltr_mul_sigmoid_fwd_f32(
    int device_idx,
    const float* p,
    const float* g,
    float* out,
    int64_t numel
) {
    return launch_mul_sigmoid<float>(device_idx, p, g, out, numel);
}
