// src/kernels/cuda/dflash_kernels.cu - GPU kernels for DFlash 2 block diffusion drafting.
#include "strata/core/dflash.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kMaxSelectorTopK = 16;
constexpr int kSelectorThreads = 128;
constexpr int kSelectorTokensPerBlock = 2048;
constexpr int kSelectorTransitionLanes = 8;

inline void check_dflash(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash kernel (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ int dflash_get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}

__device__ __forceinline__ int dflash_get_int_b4(const void* x, const int& i32) {
    return ((const int*) x)[i32];
}

__device__ __forceinline__ int dflash_q4_0_centred(const int v) {
    const uint32_t b = (uint32_t) v ^ 0x08080808u;
    return (int) (b | ((b & 0x08080808u) * 0x1Eu));
}

__device__ __forceinline__ float dflash_vec_dot_q4_0_q8_1(const block_q4_0* __restrict__ bq4,
                                                          const block_q8_1* __restrict__ bq8) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = dflash_get_int_b2(bq4->qs, i);
        sumi = __dp4a(dflash_q4_0_centred((v >> 0) & 0x0F0F0F0F), dflash_get_int_b4(bq8->qs, i), sumi);
        sumi = __dp4a(dflash_q4_0_centred((v >> 4) & 0x0F0F0F0F), dflash_get_int_b4(bq8->qs, i + 4), sumi);
    }
    return __half2float(bq4->d) * __low2float(bq8->ds) * (float) sumi;
}

__device__ __forceinline__ float dflash_vec_dot_q8_0_q8_1(const block_q8_0* __restrict__ bq8_0,
                                                          const block_q8_1* __restrict__ bq8_1) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int32_t w32;
        w32 = dflash_get_int_b2(bq8_0->qs, j);
        sumi = __dp4a(w32, dflash_get_int_b4(bq8_1->qs, j), sumi);
    }
    return __half2float(bq8_0->d) * __low2float(bq8_1->ds) * (float) sumi;
}

__device__ __forceinline__ double dflash_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);   // (0, 1), never 0 or 1
    return -log(u);
}

__device__ __forceinline__ float dflash_codebook_elem(const void* weights, int type, int64_t row, int rank_dim,
                                                      int r) {
    if (type == 2) {  // GGUF Q4_0: 32 elements per block, low nibble = [0..15], high nibble = [16..31]
        const int blocks_per_row = rank_dim / 32;
        const block_q4_0* b = static_cast<const block_q4_0*>(weights) + row * blocks_per_row + (r >> 5);
        const int in_block = r & 31;
        const uint8_t byte = b->qs[in_block & 15];
        const int nibble = (in_block < 16) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        return (float) (nibble - 8) * __half2float(b->d);
    }
    if (type == 8) {  // GGUF Q8_0: 32 elements per block, int8_t qs[32], half d
        const int blocks_per_row = rank_dim / 32;
        const block_q8_0* b = static_cast<const block_q8_0*>(weights) + row * blocks_per_row + (r >> 5);
        const int in_block = r & 31;
        return (float) b->qs[in_block] * __half2float(b->d);
    }
    if (type == 1) {  // F16
        const half* h = static_cast<const half*>(weights) + row * rank_dim;
        return __half2float(h[r]);
    }
    if (type == 30) {  // BF16
        const uint16_t* bf = static_cast<const uint16_t*>(weights) + row * rank_dim;
        union {
            uint32_t u;
            float f;
        } cvt{static_cast<uint32_t>(bf[r]) << 16};
        return cvt.f;
    }
    // F32
    const float* fp = static_cast<const float*>(weights) + row * rank_dim;
    return fp[r];
}

__global__ void dflash_tap_hc_mean_kernel(const float* __restrict__ R_src, float* __restrict__ feat_dst,
                                          int row_offset, int n_rows, int slot_idx, int n_slots, int n_embd, int hc) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int total = n_rows * n_embd;
    if (idx >= total) return;
    const int r = idx / n_embd;
    const int c = idx % n_embd;
    const float* src = R_src + (size_t) r * (size_t) (hc * n_embd) + c;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) {
        sum += src[(size_t) s * (size_t) n_embd];
    }
    const size_t feat_dim = (size_t) n_slots * (size_t) n_embd;
    feat_dst[(size_t) (row_offset + r) * feat_dim + (size_t) slot_idx * (size_t) n_embd + (size_t) c] =
        sum * (1.0f / (float) hc);
}

__global__ void __launch_bounds__(256) dflash_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                             float* __restrict__ y, int dim, float eps) {
    __shared__ float sh_sq[256];
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float* xr = x + (size_t) row * (size_t) dim;
    float* yr = y + (size_t) row * (size_t) dim;
    float acc = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = xr[i];
        acc += v * v;
    }
    sh_sq[tid] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sh_sq[tid] += sh_sq[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(sh_sq[0] / (float) dim + eps);
    for (int i = tid; i < dim; i += 256) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

__global__ void __launch_bounds__(64) dflash_qknorm_rope_kernel(float* __restrict__ q, float* __restrict__ k,
                                                                const float* __restrict__ q_norm_w,
                                                                const float* __restrict__ k_norm_w, int n_rows,
                                                                int64_t pos0, int n_q_heads, int n_kv_heads,
                                                                int head_dim, int rotary_dim, float rope_theta,
                                                                float eps,
                                                                const DFlashDevParams* __restrict__ dev_params) {
    __shared__ float sh_sq[64];
    const int total_heads = n_q_heads + n_kv_heads;
    const int blk = (int) blockIdx.x;
    const int row = blk / total_heads;
    const int h_all = blk % total_heads;
    if (row >= n_rows) return;

    float* h_ptr = nullptr;
    const float* nw = nullptr;
    if (h_all < n_q_heads) {
        if (q == nullptr) return;
        h_ptr = q + ((size_t) row * (size_t) n_q_heads + (size_t) h_all) * (size_t) head_dim;
        nw = q_norm_w;
    } else {
        const int kh = h_all - n_q_heads;
        h_ptr = k + ((size_t) row * (size_t) n_kv_heads + (size_t) kh) * (size_t) head_dim;
        nw = k_norm_w;
    }

    const int tid = (int) threadIdx.x;  // 0..63
    const int half_dim = head_dim >> 1;
    float acc = 0.0f;
    for (int i = tid; i < head_dim; i += 64) {
        const float v = h_ptr[i];
        acc += v * v;
    }
    sh_sq[tid] = acc;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) sh_sq[tid] += sh_sq[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(sh_sq[0] / (float) head_dim + eps);

    const int64_t eff_pos0 = dev_params != nullptr ? dev_params->anchor_pos : pos0;
    for (int d = tid; d < half_dim; d += 64) {
        float v0 = h_ptr[d] * inv_rms;
        float v1 = h_ptr[d + half_dim] * inv_rms;
        if (nw != nullptr) {
            v0 *= nw[d];
            v1 *= nw[d + half_dim];
        }
        const int r_half = rotary_dim >> 1;
        if (d < r_half) {
            const float freq = powf(rope_theta, -2.0f * (float) d / (float) rotary_dim);
            const float angle = (float) (eff_pos0 + row) * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float r0 = v0 * c - v1 * s;
            const float r1 = v0 * s + v1 * c;
            v0 = r0;
            v1 = r1;
        }
        h_ptr[d] = v0;
        h_ptr[d + half_dim] = v1;
    }
}

__global__ void dflash_ring_kv_write_kernel(const float* __restrict__ k_src, const float* __restrict__ v_src,
                                            float* __restrict__ ring_k, float* __restrict__ ring_v, int n_rows,
                                            int64_t pos0, int ring_cap, int kv_dim) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int total = n_rows * kv_dim;
    if (idx >= total) return;
    const int r = idx / kv_dim;
    const int d = idx % kv_dim;
    const size_t slot = (size_t) ((pos0 + r) % (int64_t) ring_cap);
    const size_t dst = slot * (size_t) kv_dim + (size_t) d;
    ring_k[dst] = k_src[idx];
    ring_v[dst] = v_src[idx];
}

// Fast multi-row Q4_0 x Q8_1 projection for prompt feature injection (TILE_M = 32, TILE_K = 16 blocks).
__global__ void __launch_bounds__(256) dflash_q4_0_gemm_many_kernel(const block_q4_0* __restrict__ weights,
                                                                    const block_q8_1* __restrict__ x_q8_1,
                                                                    float* __restrict__ y, int n_in, int n_out,
                                                                    int n_rows) {
    constexpr int TILE_M = 32;
    constexpr int TILE_K = 16;  // 16 blocks of 32 = 512 elements
    __shared__ block_q8_1 sh_x[TILE_M * TILE_K];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;          // 0..31 -> k block within TILE_K (lanes 0..15 active) + row pair
    const int sub_k = lane & 15;        // 0..15 block in TILE_K
    const int sub_half = lane >> 4;     // 0..1 (two weight rows per 32-lane group)
    const int grp = tid >> 5;           // 0..7 -> 8 groups * 2 = 16 weight rows per threadblock

    const int out_base = (int) blockIdx.x * 16;
    const int m_base = (int) blockIdx.y * TILE_M;
    const int m_cnt = (m_base + TILE_M <= n_rows) ? TILE_M : (n_rows - m_base);
    if (m_cnt <= 0) return;

    const int nb = n_in / 32;
    const int out_r = out_base + grp * 2 + sub_half;
    const block_q4_0* w_row = (out_r < n_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += TILE_K) {
        const int k_cnt = (kb + TILE_K <= nb) ? TILE_K : (nb - kb);
        __syncthreads();
        const int total_blk = m_cnt * k_cnt;
        for (int idx = tid; idx < total_blk; idx += 256) {
            const int m = idx / k_cnt;
            const int k = idx % k_cnt;
            sh_x[m * TILE_K + k] = x_q8_1[(size_t) (m_base + m) * (size_t) nb + (size_t) (kb + k)];
        }
        __syncthreads();

        if (w_row != nullptr && sub_k < k_cnt) {
            const block_q4_0 bq4 = w_row[kb + sub_k];
            for (int m = 0; m < m_cnt; ++m) {
                acc[m] += dflash_vec_dot_q4_0_q8_1(&bq4, &sh_x[m * TILE_K + sub_k]);
            }
        }
    }

    // Reduce across the 16 sub_k lanes inside each 16-lane half-warp!
    for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            acc[m] += __shfl_xor(acc[m], offset, 32);
        }
    }

    if (w_row != nullptr && sub_k == 0) {
        for (int m = 0; m < m_cnt; ++m) {
            y[(size_t) (m_base + m) * (size_t) n_out + (size_t) out_r] = acc[m];
        }
    }
}

__global__ void __launch_bounds__(256) dflash_q8_0_gemm_many_kernel(const block_q8_0* __restrict__ weights,
                                                                    const block_q8_1* __restrict__ x_q8_1,
                                                                    float* __restrict__ y, int n_in, int n_out,
                                                                    int n_rows) {
    constexpr int TILE_M = 32;
    constexpr int TILE_K = 16;  // 16 blocks of 32 = 512 elements
    __shared__ block_q8_1 sh_x[TILE_M * TILE_K];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int sub_k = lane & 15;
    const int sub_half = lane >> 4;
    const int grp = tid >> 5;

    const int out_base = (int) blockIdx.x * 16;
    const int m_base = (int) blockIdx.y * TILE_M;
    const int m_cnt = (m_base + TILE_M <= n_rows) ? TILE_M : (n_rows - m_base);
    if (m_cnt <= 0) return;

    const int nb = n_in / 32;
    const int out_r = out_base + grp * 2 + sub_half;
    const block_q8_0* w_row = (out_r < n_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;

    float acc[TILE_M];
#pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += TILE_K) {
        const int k_cnt = (kb + TILE_K <= nb) ? TILE_K : (nb - kb);
        __syncthreads();
        const int total_blk = m_cnt * k_cnt;
        for (int idx = tid; idx < total_blk; idx += 256) {
            const int m = idx / k_cnt;
            const int k = idx % k_cnt;
            sh_x[m * TILE_K + k] = x_q8_1[(size_t) (m_base + m) * (size_t) nb + (size_t) (kb + k)];
        }
        __syncthreads();

        if (w_row != nullptr && sub_k < k_cnt) {
            const block_q8_0 bq8 = w_row[kb + sub_k];
            for (int m = 0; m < m_cnt; ++m) {
                acc[m] += dflash_vec_dot_q8_0_q8_1(&bq8, &sh_x[m * TILE_K + sub_k]);
            }
        }
    }

    for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            acc[m] += __shfl_xor(acc[m], offset, 32);
        }
    }

    if (w_row != nullptr && sub_k == 0) {
        for (int m = 0; m < m_cnt; ++m) {
            y[(size_t) (m_base + m) * (size_t) n_out + (size_t) out_r] = acc[m];
        }
    }
}

__global__ void dflash_grouped_dynamic_conv_kernel(const float* __restrict__ input,
                                                   const float* __restrict__ dynamic_coefficients,
                                                   const float* __restrict__ base_kernel,
                                                   float* __restrict__ output, int num_tokens, int hidden_size,
                                                   int kernel_size, int group_size, int side) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int total = num_tokens * hidden_size;
    if (idx >= total) return;

    const int token = idx / hidden_size;
    const int channel = idx % hidden_size;
    const int groups = hidden_size / group_size;
    const int group = channel / group_size;
    const int coeff_per_token = 2 * kernel_size * groups;

    float sum = 0.0f;
    for (int tap = 0; tap < kernel_size; ++tap) {
        if (token < tap) continue;
        const size_t dyn_idx = (size_t) token * (size_t) coeff_per_token +
                               (size_t) (side * kernel_size + tap) * (size_t) groups + (size_t) group;
        const size_t base_idx = (size_t) (side * kernel_size + tap) * (size_t) hidden_size + (size_t) channel;
        const size_t in_idx = (size_t) (token - tap) * (size_t) hidden_size + (size_t) channel;
        sum += (base_kernel[base_idx] + dynamic_coefficients[dyn_idx]) * input[in_idx];
    }
    output[idx] = sum;
}

__global__ void dflash_silu_mul_kernel(float* __restrict__ gate, const float* __restrict__ up, int total_elems) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_elems) return;
    const float g = gate[idx];
    gate[idx] = (g / (1.0f + expf(-g))) * up[idx];
}

__global__ void dflash_residual_add_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                           float* __restrict__ out, int total_elems) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_elems) return;
    out[idx] = a[idx] + b[idx];
}

__global__ void __launch_bounds__(256) dflash_noncausal_flash_attn_128_kernel(
    const float* __restrict__ q, const float* __restrict__ injected_k, const float* __restrict__ injected_v,
    const float* __restrict__ block_k, const float* __restrict__ block_v, float* __restrict__ out,
    int64_t current_pos, int64_t valid_begin, int64_t valid_end, int block_count, int sliding_window,
    int num_q_heads, int num_kv_heads, float scale, int history_capacity,
    const DFlashDevParams* __restrict__ dev_params) {
    const int tok = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    if (tok >= block_count || h >= num_q_heads) return;

    const int kv_h = h / (num_q_heads / num_kv_heads);
    const int q_dim = num_q_heads * 128;
    const int kv_dim = num_kv_heads * 128;

    const int64_t cur_pos = dev_params != nullptr ? dev_params->anchor_pos : current_pos;
    const int64_t v_begin = dev_params != nullptr ? dev_params->valid_begin : valid_begin;
    const int64_t v_end = dev_params != nullptr ? dev_params->valid_end : valid_end;

    const int64_t query_position = cur_pos + tok;
    const int64_t win_start = (cur_pos + 1 > (int64_t) sliding_window)
                                  ? (cur_pos + 1 - (int64_t) sliding_window)
                                  : 0;
    const int64_t history_start = v_begin > win_start ? v_begin : win_start;
    const int64_t history_end = v_end < cur_pos ? v_end : cur_pos;
    const int history_count = history_end > history_start ? (int) (history_end - history_start) : 0;

    const int lane = (int) (threadIdx.x & 31u);
    const int wave = (int) (threadIdx.x >> 5u);

    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float4 sh_acc[8][32];

    const float4 qv = reinterpret_cast<const float4*>(q + (size_t) tok * (size_t) q_dim + (size_t) h * 128u)[lane];

    float m_w = -1e20f;
    float l_w = 0.0f;
    float4 acc_w = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int local = wave; local < history_count; local += 8) {
        const int64_t position = history_start + local;
        if (query_position - position >= (int64_t) sliding_window) continue;

        const size_t slot = (size_t) (position % (int64_t) history_capacity);
        const float4 kv = reinterpret_cast<const float4*>(
            injected_k + slot * (size_t) kv_dim + (size_t) kv_h * 128u)[lane];
        float dot = (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor(dot, offset, 32);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        const float4 vv = reinterpret_cast<const float4*>(
            injected_v + slot * (size_t) kv_dim + (size_t) kv_h * 128u)[lane];
        acc_w.x = acc_w.x * alpha + vv.x * beta;
        acc_w.y = acc_w.y * alpha + vv.y * beta;
        acc_w.z = acc_w.z * alpha + vv.z * beta;
        acc_w.w = acc_w.w * alpha + vv.w * beta;
        l_w = l_w * alpha + beta;
        m_w = m_new;
    }

    for (int p = wave; p < block_count; p += 8) {
        const int64_t key_pos = cur_pos + p;
        const int64_t dist = query_position > key_pos ? (query_position - key_pos) : (key_pos - query_position);
        if (dist >= (int64_t) sliding_window) continue;

        const float4 kv = reinterpret_cast<const float4*>(
            block_k + (size_t) p * (size_t) kv_dim + (size_t) kv_h * 128u)[lane];
        float dot = (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor(dot, offset, 32);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        const float4 vv = reinterpret_cast<const float4*>(
            block_v + (size_t) p * (size_t) kv_dim + (size_t) kv_h * 128u)[lane];
        acc_w.x = acc_w.x * alpha + vv.x * beta;
        acc_w.y = acc_w.y * alpha + vv.y * beta;
        acc_w.z = acc_w.z * alpha + vv.z * beta;
        acc_w.w = acc_w.w * alpha + vv.w * beta;
        l_w = l_w * alpha + beta;
        m_w = m_new;
    }

    if (lane == 0) {
        sh_m[wave] = m_w;
        sh_l[wave] = l_w;
    }
    sh_acc[wave][lane] = acc_w;
    __syncthreads();

    if (wave == 0) {
        float m_all = -1e20f;
        for (int w = 0; w < 8; ++w) {
            if (sh_l[w] > 0.0f) m_all = fmaxf(m_all, sh_m[w]);
        }
        float l_all = 0.0f;
        float alpha_w[8];
        for (int w = 0; w < 8; ++w) {
            if (sh_l[w] > 0.0f) {
                alpha_w[w] = expf(sh_m[w] - m_all);
                l_all += sh_l[w] * alpha_w[w];
            } else {
                alpha_w[w] = 0.0f;
            }
        }
        const float inv_l = 1.0f / (l_all + 1e-9f);
        float4 out_val = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 8; ++w) {
            const float4 a = sh_acc[w][lane];
            const float aw = alpha_w[w];
            out_val.x += a.x * aw;
            out_val.y += a.y * aw;
            out_val.z += a.z * aw;
            out_val.w += a.w * aw;
        }
        out_val.x *= inv_l;
        out_val.y *= inv_l;
        out_val.z *= inv_l;
        out_val.w *= inv_l;

        reinterpret_cast<float4*>(out + (size_t) tok * (size_t) q_dim + (size_t) h * 128u)[lane] = out_val;
    }
}

template <int QueryHeads>
__global__ void __launch_bounds__(256) dflash_noncausal_attention_kernel(
    const float* __restrict__ q, const float* __restrict__ injected_k, const float* __restrict__ injected_v,
    const float* __restrict__ block_k, const float* __restrict__ block_v, float* __restrict__ out,
    int64_t current_pos, int64_t valid_begin, int64_t valid_end, int block_count, int sliding_window,
    int num_q_heads, int num_kv_heads, int head_dim, float scale, int history_capacity,
    const DFlashDevParams* __restrict__ dev_params) {
    const int tok = (int) blockIdx.x;
    const int h = (int) blockIdx.y * QueryHeads;
    if (tok >= block_count || h + QueryHeads > num_q_heads) return;

    const int kv_h = h / (num_q_heads / num_kv_heads);
    const int q_dim = num_q_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;

    const int64_t cur_pos = dev_params != nullptr ? dev_params->anchor_pos : current_pos;
    const int64_t v_begin = dev_params != nullptr ? dev_params->valid_begin : valid_begin;
    const int64_t v_end = dev_params != nullptr ? dev_params->valid_end : valid_end;

    const int64_t query_position = cur_pos + tok;
    const int64_t win_start = (cur_pos + 1 > (int64_t) sliding_window)
                                  ? (cur_pos + 1 - (int64_t) sliding_window)
                                  : 0;
    const int64_t history_start = v_begin > win_start ? v_begin : win_start;
    const int64_t history_end = v_end < cur_pos ? v_end : cur_pos;
    const int history_count = history_end > history_start ? (int) (history_end - history_start) : 0;
    const int total_k = history_count + block_count;

    const float4* q_vec = reinterpret_cast<const float4*>(q + (size_t) tok * (size_t) q_dim + (size_t) h * (size_t) head_dim);
    const int num_vec = head_dim / 4;
    const int lane = (int) (threadIdx.x & 31u);
    const int wave = (int) (threadIdx.x >> 5u);
    const int waves = (int) (blockDim.x >> 5u);

    extern __shared__ float scores[];
    __shared__ float reduce[QueryHeads][256];

    for (int local = wave; local < history_count; local += waves) {
        const int64_t position = history_start + local;
        const float4* key = reinterpret_cast<const float4*>(
            injected_k + (size_t) (position % (int64_t) history_capacity) * (size_t) kv_dim +
            (size_t) kv_h * (size_t) head_dim);
        float dot[QueryHeads] = {};
        for (int d = lane; d < num_vec; d += 32) {
            const float4 kv = key[d];
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) {
                const float4 qv = q_vec[g * num_vec + d];
                dot[g] += (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) dot[g] += __shfl_xor(dot[g], offset, 32);
        }
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) {
                scores[g * total_k + local] =
                    (query_position - position < (int64_t) sliding_window) ? (dot[g] * scale) : -1e20f;
            }
        }
    }

    for (int p = wave; p < block_count; p += waves) {
        const float4* key = reinterpret_cast<const float4*>(
            block_k + (size_t) p * (size_t) kv_dim + (size_t) kv_h * (size_t) head_dim);
        float dot[QueryHeads] = {};
        for (int d = lane; d < num_vec; d += 32) {
            const float4 kv = key[d];
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) {
                const float4 qv = q_vec[g * num_vec + d];
                dot[g] += (qv.x * kv.x) + (qv.y * kv.y) + (qv.z * kv.z) + (qv.w * kv.w);
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) dot[g] += __shfl_xor(dot[g], offset, 32);
        }
        if (lane == 0) {
            const int64_t key_pos = cur_pos + p;
            const int64_t dist = query_position > key_pos ? (query_position - key_pos) : (key_pos - query_position);
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) {
                scores[g * total_k + history_count + p] =
                    (dist < (int64_t) sliding_window) ? (dot[g] * scale) : -1e20f;
            }
        }
    }
    __syncthreads();

    float maxima[QueryHeads];
#pragma unroll
    for (int g = 0; g < QueryHeads; ++g) maxima[g] = -1e20f;
    for (int p = (int) threadIdx.x; p < total_k; p += (int) blockDim.x) {
#pragma unroll
        for (int g = 0; g < QueryHeads; ++g) maxima[g] = fmaxf(maxima[g], scores[g * total_k + p]);
    }
#pragma unroll
    for (int g = 0; g < QueryHeads; ++g) reduce[g][threadIdx.x] = maxima[g];
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g)
                reduce[g][threadIdx.x] = fmaxf(reduce[g][threadIdx.x], reduce[g][threadIdx.x + stride]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < QueryHeads; ++g) maxima[g] = reduce[g][0];
    __syncthreads();

    float sums[QueryHeads] = {};
    for (int p = (int) threadIdx.x; p < total_k; p += (int) blockDim.x) {
#pragma unroll
        for (int g = 0; g < QueryHeads; ++g) {
            const float e = expf(scores[g * total_k + p] - maxima[g]);
            scores[g * total_k + p] = e;
            sums[g] += e;
        }
    }
#pragma unroll
    for (int g = 0; g < QueryHeads; ++g) reduce[g][threadIdx.x] = sums[g];
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) reduce[g][threadIdx.x] += reduce[g][threadIdx.x + stride];
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < QueryHeads; ++g) sums[g] = 1.0f / (reduce[g][0] + 1e-9f);
    __syncthreads();

    for (int p = (int) threadIdx.x; p < total_k; p += (int) blockDim.x) {
#pragma unroll
        for (int g = 0; g < QueryHeads; ++g) scores[g * total_k + p] *= sums[g];
    }
    __syncthreads();

    for (int d = (int) threadIdx.x; d < head_dim; d += (int) blockDim.x) {
        float acc[QueryHeads] = {};
        int slot = history_count > 0 ? (int) (history_start % (int64_t) history_capacity) : 0;
        for (int local = 0; local < history_count; ++local) {
            const float val = injected_v[(size_t) slot * (size_t) kv_dim + (size_t) kv_h * (size_t) head_dim + (size_t) d];
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) acc[g] += scores[g * total_k + local] * val;
            if (++slot == history_capacity) slot = 0;
        }
        for (int p = 0; p < block_count; ++p) {
            const float val = block_v[(size_t) p * (size_t) kv_dim + (size_t) kv_h * (size_t) head_dim + (size_t) d];
#pragma unroll
            for (int g = 0; g < QueryHeads; ++g) acc[g] += scores[g * total_k + history_count + p] * val;
        }
#pragma unroll
        for (int g = 0; g < QueryHeads; ++g) {
            out[(size_t) tok * (size_t) q_dim + (size_t) (h + g) * (size_t) head_dim + (size_t) d] = acc[g];
        }
    }
}

__device__ __forceinline__ void dflash_insert_candidate(float score, int32_t id, float* scores, int32_t* ids,
                                                        int top_k) {
    if (!isfinite(score)) return;
    if (score < scores[top_k - 1] || (score == scores[top_k - 1] && id >= ids[top_k - 1])) return;
    int pos = top_k - 1;
    while (pos > 0 && (score > scores[pos - 1] || (score == scores[pos - 1] && id < ids[pos - 1]))) {
        scores[pos] = scores[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    scores[pos] = score;
    ids[pos] = id;
}

__device__ __forceinline__ void dflash_merge_lists(float* shared_scores, int32_t* shared_ids, int top_k) {
    __syncthreads();
    for (int stride = kSelectorThreads / 2; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            float merged_scores[kMaxSelectorTopK];
            int32_t merged_ids[kMaxSelectorTopK];
            const int left_base = (int) threadIdx.x * kMaxSelectorTopK;
            const int right_base = ((int) threadIdx.x + stride) * kMaxSelectorTopK;
            int l = 0, r = 0;
            for (int out = 0; out < top_k; ++out) {
                const float ls = shared_scores[left_base + l];
                const float rs = shared_scores[right_base + r];
                const int32_t lid = shared_ids[left_base + l];
                const int32_t rid = shared_ids[right_base + r];
                if (ls > rs || (ls == rs && lid <= rid)) {
                    merged_scores[out] = ls;
                    merged_ids[out] = lid;
                    ++l;
                } else {
                    merged_scores[out] = rs;
                    merged_ids[out] = rid;
                    ++r;
                }
            }
            for (int out = 0; out < top_k; ++out) {
                shared_scores[left_base + out] = merged_scores[out];
                shared_ids[left_base + out] = merged_ids[out];
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kSelectorThreads) dflash_selector_partial_topk_kernel(
    const float* __restrict__ logits, float* __restrict__ partial_scores, int32_t* __restrict__ partial_ids,
    int vocab_size, int partial_count, int top_k) {
    __shared__ float shared_scores[kSelectorThreads * kMaxSelectorTopK];
    __shared__ int32_t shared_ids[kSelectorThreads * kMaxSelectorTopK];

    const int tile = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const float* row_logits = logits + (size_t) row * (size_t) vocab_size;

    float local_scores[kMaxSelectorTopK];
    int32_t local_ids[kMaxSelectorTopK];
#pragma unroll
    for (int i = 0; i < kMaxSelectorTopK; ++i) {
        local_scores[i] = -INFINITY;
        local_ids[i] = 0;
    }

    const int begin = tile * kSelectorTokensPerBlock;
    const int end = (begin + kSelectorTokensPerBlock < vocab_size) ? (begin + kSelectorTokensPerBlock) : vocab_size;
    for (int tok = begin + (int) threadIdx.x; tok < end; tok += kSelectorThreads) {
        dflash_insert_candidate(row_logits[tok], (int32_t) tok, local_scores, local_ids, top_k);
    }

    const int sh_off = (int) threadIdx.x * kMaxSelectorTopK;
#pragma unroll
    for (int i = 0; i < kMaxSelectorTopK; ++i) {
        shared_scores[sh_off + i] = local_scores[i];
        shared_ids[sh_off + i] = local_ids[i];
    }
    dflash_merge_lists(shared_scores, shared_ids, top_k);

    const size_t out_off = ((size_t) row * (size_t) partial_count + (size_t) tile) * (size_t) top_k;
    for (int i = (int) threadIdx.x; i < top_k; i += kSelectorThreads) {
        partial_scores[out_off + (size_t) i] = shared_scores[i];
        partial_ids[out_off + (size_t) i] = shared_ids[i];
    }
}

__global__ void __launch_bounds__(kSelectorThreads) dflash_selector_finalize_seq_kernel(
    const float* __restrict__ partial_scores, const int32_t* __restrict__ partial_ids,
    const float* __restrict__ proj_hidden, const void* __restrict__ pred_weights, int pred_type,
    const void* __restrict__ succ_weights, int succ_type, int32_t anchor_token, int n_proposals, float temperature,
    const float* __restrict__ uniforms, int32_t* __restrict__ out_tokens, float* __restrict__ out_confidences,
    int partial_count, int selector_rank, int top_k,
    const DFlashDevParams* __restrict__ dev_params) {
    __shared__ float shared_scores[kSelectorThreads * kMaxSelectorTopK];
    __shared__ int32_t shared_ids[kSelectorThreads * kMaxSelectorTopK];
    __shared__ float shared_transition[kMaxSelectorTopK * kSelectorTransitionLanes];
    __shared__ int32_t sh_predecessor;

    const int32_t eff_anchor = dev_params != nullptr ? dev_params->anchor_token : anchor_token;
    const int eff_proposals = dev_params != nullptr ? dev_params->n_proposals : n_proposals;

    if (threadIdx.x == 0) sh_predecessor = eff_anchor;
    __syncthreads();

    for (int step = 0; step < eff_proposals; ++step) {
        const float* step_scores = partial_scores + (size_t) step * (size_t) partial_count * (size_t) top_k;
        const int32_t* step_ids = partial_ids + (size_t) step * (size_t) partial_count * (size_t) top_k;
        const float* step_hidden = proj_hidden + (size_t) step * (size_t) selector_rank;

        float local_scores[kMaxSelectorTopK];
        int32_t local_ids[kMaxSelectorTopK];
#pragma unroll
        for (int i = 0; i < kMaxSelectorTopK; ++i) {
            local_scores[i] = -INFINITY;
            local_ids[i] = 0;
        }
        const int cand_count = partial_count * top_k;
        for (int i = (int) threadIdx.x; i < cand_count; i += kSelectorThreads) {
            dflash_insert_candidate(step_scores[i], step_ids[i], local_scores, local_ids, top_k);
        }

        const int sh_off = (int) threadIdx.x * kMaxSelectorTopK;
#pragma unroll
        for (int i = 0; i < kMaxSelectorTopK; ++i) {
            shared_scores[sh_off + i] = local_scores[i];
            shared_ids[sh_off + i] = local_ids[i];
        }
        dflash_merge_lists(shared_scores, shared_ids, top_k);

        const int32_t pred = sh_predecessor;
        const int cand_idx = (int) threadIdx.x / kSelectorTransitionLanes;
        const int part = (int) threadIdx.x % kSelectorTransitionLanes;
        if (cand_idx < top_k) {
            const int32_t cand = shared_ids[cand_idx];
            float partial = 0.0f;
            for (int r = part; r < selector_rank; r += kSelectorTransitionLanes) {
                const float pv = dflash_codebook_elem(pred_weights, pred_type, pred, selector_rank, r);
                const float sv = dflash_codebook_elem(succ_weights, succ_type, cand, selector_rank, r);
                partial += pv * step_hidden[r] * sv;
            }
            shared_transition[cand_idx * kSelectorTransitionLanes + part] = partial;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float best_score = -INFINITY;
            int best_index = 0;
            float path_scores[kMaxSelectorTopK];
            for (int c = 0; c < top_k; ++c) {
                float trans = 0.0f;
                for (int p = 0; p < kSelectorTransitionLanes; ++p) {
                    trans += shared_transition[c * kSelectorTransitionLanes + p];
                }
                const float sc = shared_scores[c] + trans;
                path_scores[c] = sc;
                if (sc > best_score) {
                    best_score = sc;
                    best_index = c;
                }
            }

            if (dev_params != nullptr && dev_params->coupled_gumbel) {
                int order[kMaxSelectorTopK];
                for (int c = 0; c < top_k; ++c) order[c] = c;
                for (int i = 0; i < top_k - 1; ++i) {
                    for (int j = i + 1; j < top_k; ++j) {
                        const float sj = path_scores[order[j]], si = path_scores[order[i]];
                        if (sj > si || (sj == si && shared_ids[order[j]] < shared_ids[order[i]])) {
                            int tmp = order[i];
                            order[i] = order[j];
                            order[j] = tmp;
                        }
                    }
                }

                int n_keep = top_k;
                const float eff_top_p = dev_params->top_p;
                const float eff_min_p = dev_params->min_p;
                const float eff_temp = dev_params->temperature;
                const uint64_t eff_seed = dev_params->seed;
                const uint64_t eff_counter = (uint64_t) (dev_params->anchor_pos + step);

                float mx = path_scores[order[0]];
                for (int i = 1; i < top_k; ++i) mx = fmaxf(mx, path_scores[order[i]]);

                if (eff_top_p < 1.0f && eff_top_p > 0.0f) {
                    double ex[kMaxSelectorTopK];
                    double sum = 0.0;
                    for (int i = 0; i < top_k; ++i) {
                        ex[i] = exp((double) path_scores[order[i]] - (double) mx);
                        sum += ex[i];
                    }
                    double cum = 0.0;
                    int cut = top_k;
                    for (int i = 0; i < top_k; ++i) {
                        cum += ex[i] / sum;
                        if (cum >= (double) eff_top_p) {
                            cut = i + 1;
                            break;
                        }
                    }
                    if (cut < 1) cut = 1;
                    n_keep = cut;
                }

                if (eff_min_p > 0.0f && eff_min_p < 1.0f) {
                    const float thresh = path_scores[order[0]] + logf(eff_min_p);
                    for (int i = 0; i < n_keep; ++i) {
                        if (path_scores[order[i]] < thresh) {
                            n_keep = i;
                            break;
                        }
                    }
                    if (n_keep < 1) n_keep = 1;
                }

                const float inv_t = eff_temp > 0.0f ? 1.0f / eff_temp : 1.0f;
                float smx = path_scores[order[0]] * inv_t;
                for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, path_scores[order[i]] * inv_t);
                double ex[kMaxSelectorTopK];
                double sum = 0.0;
                for (int i = 0; i < n_keep; ++i) {
                    ex[i] = exp((double) (path_scores[order[i]] * inv_t) - (double) smx);
                    sum += ex[i];
                }
                for (int i = 0; i < n_keep; ++i) ex[i] /= sum;

                double best_r = -1.0;
                int picked_idx = order[0];
                int picked_i = 0;
                for (int i = 0; i < n_keep; ++i) {
                    const int cand_c = order[i];
                    const int32_t tok_id = shared_ids[cand_c];
                    const double r = ex[i] / dflash_gumbel_exp(eff_seed, eff_counter, (uint32_t) tok_id);
                    if (r > best_r) {
                        best_r = r;
                        picked_idx = cand_c;
                        picked_i = i;
                    }
                }

                const int32_t chosen = shared_ids[picked_idx];
                out_tokens[step] = chosen;
                if (out_confidences != nullptr) out_confidences[step] = (float) ex[picked_i];
                sh_predecessor = chosen;
            } else if (temperature > 0.0f) {
                const float div = fmaxf(temperature, FLT_MIN);
                float denom = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    const float w = expf((path_scores[c] - best_score) / div);
                    path_scores[c] = w;
                    denom += w;
                }
                const float inv_denom = 1.0f / fmaxf(denom, 1e-30f);
                const float u = uniforms != nullptr ? fminf(fmaxf(uniforms[step], 0.0f), 0.99999994f) : 0.0f;
                float thresh = u * denom;
                int sampled_idx = best_index;
                bool picked = false;
                for (int c = 0; c < top_k; ++c) {
                    const float prob = path_scores[c] * inv_denom;
                    if (!picked && prob > 0.0f) sampled_idx = c;
                    thresh -= path_scores[c];
                    if (thresh < 0.0f && !picked) {
                        sampled_idx = c;
                        picked = true;
                    }
                }
                const int32_t chosen = shared_ids[sampled_idx];
                out_tokens[step] = chosen;
                if (out_confidences != nullptr) out_confidences[step] = path_scores[sampled_idx] * inv_denom;
                sh_predecessor = chosen;
            } else {
                // Greedy pick + calibrated top-k path softmax confidence for --spec-min-p gating.
                float denom = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    denom += expf(path_scores[c] - best_score);
                }
                const int32_t chosen = shared_ids[best_index];
                out_tokens[step] = chosen;
                if (out_confidences != nullptr) out_confidences[step] = 1.0f / fmaxf(denom, 1.0f);
                sh_predecessor = chosen;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) dflash_quantize_q8_1_many_kernel(const float* __restrict__ x,
                                                                        block_q8_1* __restrict__ y,
                                                                        int total_blocks) {
    // 8 groups of 32 lanes per 256-thread block -> 8 block_q8_1 blocks per CTA
    const int lane = (int) (threadIdx.x & 31u);
    const int grp = (int) (threadIdx.x >> 5u);
    const int blk = (int) blockIdx.x * 8 + grp;
    if (blk >= total_blocks) return;

    const float v = x[(size_t) blk * 32u + (size_t) lane];
    float amax = fabsf(v);
    float sum = v;
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
        sum += __shfl_xor(sum, offset, 32);
    }
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : (int8_t) roundf(v / d);
    y[blk].qs[lane] = q;
    if (lane == 0) {
        y[blk].ds = make_half2(__float2half(d), __float2half(sum));
    }
}

__global__ void dflash_scale_inplace_kernel(float* __restrict__ x, float scale, int total_elems) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_elems) return;
    x[idx] *= scale;
}

__global__ void dflash_init_tokens_kernel(int32_t* tokens, const DFlashDevParams* params, int32_t mask_token_id) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (!params) return;
    const int count = params->block_count;
    if (i < count) {
        tokens[i] = (i == 0) ? params->anchor_token : mask_token_id;
    }
}

template <int MaxRows = 8>
__global__ void __launch_bounds__(256) dflash_q4_0_gemv_small_kernel(
    const block_q4_0* __restrict__ weights,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ y,
    int nb, int n_out, int n_rows) {
    __shared__ block_q8_1 sh_x[MaxRows][64];

    const int warp_id = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int out_r = (int) blockIdx.x * 8 + warp_id;

    const block_q4_0* w_row = (out_r < n_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;
    float acc[MaxRows];
#pragma unroll
    for (int m = 0; m < MaxRows; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 64) {
        const int tile_k = (kb + 64 <= nb) ? 64 : (nb - kb);
        const int total_sh = n_rows * tile_k;
        for (int idx = (int) threadIdx.x; idx < total_sh; idx += 256) {
            const int m = idx / tile_k;
            const int t = idx % tile_k;
            sh_x[m][t] = x_q8_1[(size_t) m * (size_t) nb + (size_t) (kb + t)];
        }
        __syncthreads();

        if (out_r < n_out) {
            for (int t = lane; t < tile_k; t += 32) {
                const block_q4_0* bq4 = &w_row[kb + t];
                const float wd = __half2float(bq4->d);
                int w_lo[4], w_hi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v = dflash_get_int_b2(bq4->qs, i);
                    w_lo[i] = dflash_q4_0_centred((v >> 0) & 0x0F0F0F0F);
                    w_hi[i] = dflash_q4_0_centred((v >> 4) & 0x0F0F0F0F);
                }
#pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m < n_rows) {
                        const block_q8_1* bq8 = &sh_x[m][t];
                        int sumi = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sumi = __dp4a(w_lo[i], dflash_get_int_b4(bq8->qs, i), sumi);
                            sumi = __dp4a(w_hi[i], dflash_get_int_b4(bq8->qs, i + 4), sumi);
                        }
                        acc[m] += wd * __low2float(bq8->ds) * (float) sumi;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_r < n_out) {
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int m = 0; m < MaxRows; ++m) {
                acc[m] += __shfl_xor(acc[m], offset, 32);
            }
        }

        if (lane == 0) {
            for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                y[(size_t) m * (size_t) n_out + (size_t) out_r] = acc[m];
            }
        }
    }
}

template <int MaxRows = 8>
__global__ void __launch_bounds__(256) dflash_q4_0_gemv_small_split2_kernel(
    const block_q4_0* __restrict__ weights,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ y0, int n_out0,
    float* __restrict__ y1, int n_out1,
    int nb, int n_rows) {
    __shared__ block_q8_1 sh_x[MaxRows][64];

    const int warp_id = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int total_out = n_out0 + n_out1;
    const int out_r = (int) blockIdx.x * 8 + warp_id;

    const block_q4_0* w_row = (out_r < total_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;
    float acc[MaxRows];
#pragma unroll
    for (int m = 0; m < MaxRows; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 64) {
        const int tile_k = (kb + 64 <= nb) ? 64 : (nb - kb);
        const int total_sh = n_rows * tile_k;
        for (int idx = (int) threadIdx.x; idx < total_sh; idx += 256) {
            const int m = idx / tile_k;
            const int t = idx % tile_k;
            sh_x[m][t] = x_q8_1[(size_t) m * (size_t) nb + (size_t) (kb + t)];
        }
        __syncthreads();

        if (out_r < total_out) {
            for (int t = lane; t < tile_k; t += 32) {
                const block_q4_0* bq4 = &w_row[kb + t];
                const float wd = __half2float(bq4->d);
                int w_lo[4], w_hi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v = dflash_get_int_b2(bq4->qs, i);
                    w_lo[i] = dflash_q4_0_centred((v >> 0) & 0x0F0F0F0F);
                    w_hi[i] = dflash_q4_0_centred((v >> 4) & 0x0F0F0F0F);
                }
#pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m < n_rows) {
                        const block_q8_1* bq8 = &sh_x[m][t];
                        int sumi = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sumi = __dp4a(w_lo[i], dflash_get_int_b4(bq8->qs, i), sumi);
                            sumi = __dp4a(w_hi[i], dflash_get_int_b4(bq8->qs, i + 4), sumi);
                        }
                        acc[m] += wd * __low2float(bq8->ds) * (float) sumi;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_r < total_out) {
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int m = 0; m < MaxRows; ++m) {
                acc[m] += __shfl_xor(acc[m], offset, 32);
            }
        }

        if (lane == 0) {
            if (out_r < n_out0) {
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y0[(size_t) m * (size_t) n_out0 + (size_t) out_r] = acc[m];
                }
            } else {
                const int o1 = out_r - n_out0;
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y1[(size_t) m * (size_t) n_out1 + (size_t) o1] = acc[m];
                }
            }
        }
    }
}

template <int MaxRows = 8>
__global__ void __launch_bounds__(256) dflash_q4_0_gemv_small_split3_kernel(
    const block_q4_0* __restrict__ weights,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ y0, int n_out0,
    float* __restrict__ y1, int n_out1,
    float* __restrict__ y2, int n_out2,
    int nb, int n_rows) {
    __shared__ block_q8_1 sh_x[MaxRows][64];

    const int warp_id = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int total_out = n_out0 + n_out1 + n_out2;
    const int out_r = (int) blockIdx.x * 8 + warp_id;

    const block_q4_0* w_row = (out_r < total_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;
    float acc[MaxRows];
#pragma unroll
    for (int m = 0; m < MaxRows; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 64) {
        const int tile_k = (kb + 64 <= nb) ? 64 : (nb - kb);
        const int total_sh = n_rows * tile_k;
        for (int idx = (int) threadIdx.x; idx < total_sh; idx += 256) {
            const int m = idx / tile_k;
            const int t = idx % tile_k;
            sh_x[m][t] = x_q8_1[(size_t) m * (size_t) nb + (size_t) (kb + t)];
        }
        __syncthreads();

        if (out_r < total_out) {
            for (int t = lane; t < tile_k; t += 32) {
                const block_q4_0* bq4 = &w_row[kb + t];
                const float wd = __half2float(bq4->d);
                int w_lo[4], w_hi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v = dflash_get_int_b2(bq4->qs, i);
                    w_lo[i] = dflash_q4_0_centred((v >> 0) & 0x0F0F0F0F);
                    w_hi[i] = dflash_q4_0_centred((v >> 4) & 0x0F0F0F0F);
                }
#pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m < n_rows) {
                        const block_q8_1* bq8 = &sh_x[m][t];
                        int sumi = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sumi = __dp4a(w_lo[i], dflash_get_int_b4(bq8->qs, i), sumi);
                            sumi = __dp4a(w_hi[i], dflash_get_int_b4(bq8->qs, i + 4), sumi);
                        }
                        acc[m] += wd * __low2float(bq8->ds) * (float) sumi;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_r < total_out) {
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int m = 0; m < MaxRows; ++m) {
                acc[m] += __shfl_xor(acc[m], offset, 32);
            }
        }

        if (lane == 0) {
            if (out_r < n_out0) {
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y0[(size_t) m * (size_t) n_out0 + (size_t) out_r] = acc[m];
                }
            } else if (out_r < n_out0 + n_out1) {
                const int o1 = out_r - n_out0;
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y1[(size_t) m * (size_t) n_out1 + (size_t) o1] = acc[m];
                }
            } else {
                const int o2 = out_r - (n_out0 + n_out1);
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y2[(size_t) m * (size_t) n_out2 + (size_t) o2] = acc[m];
                }
            }
        }
    }
}

template <int MaxRows = 8>
__global__ void __launch_bounds__(256) dflash_q8_0_gemv_small_kernel(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ y,
    int nb, int n_out, int n_rows) {
    __shared__ block_q8_1 sh_x[MaxRows][64];

    const int warp_id = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int out_r = (int) blockIdx.x * 8 + warp_id;

    const block_q8_0* w_row = (out_r < n_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;
    float acc[MaxRows];
#pragma unroll
    for (int m = 0; m < MaxRows; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 64) {
        const int tile_k = (kb + 64 <= nb) ? 64 : (nb - kb);
        const int total_sh = n_rows * tile_k;
        for (int idx = (int) threadIdx.x; idx < total_sh; idx += 256) {
            const int m = idx / tile_k;
            const int t = idx % tile_k;
            sh_x[m][t] = x_q8_1[(size_t) m * (size_t) nb + (size_t) (kb + t)];
        }
        __syncthreads();

        if (out_r < n_out) {
            for (int t = lane; t < tile_k; t += 32) {
                const block_q8_0* bq8_0 = &w_row[kb + t];
                const float wd = __half2float(bq8_0->d);
                int w_q[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w_q[j] = dflash_get_int_b2(bq8_0->qs, j);
                }
#pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m < n_rows) {
                        const block_q8_1* bq8 = &sh_x[m][t];
                        int sumi = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sumi = __dp4a(w_q[j], dflash_get_int_b4(bq8->qs, j), sumi);
                        }
                        acc[m] += wd * __low2float(bq8->ds) * (float) sumi;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_r < n_out) {
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int m = 0; m < MaxRows; ++m) {
                acc[m] += __shfl_xor(acc[m], offset, 32);
            }
        }

        if (lane == 0) {
            for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                y[(size_t) m * (size_t) n_out + (size_t) out_r] = acc[m];
            }
        }
    }
}

template <int MaxRows = 8>
__global__ void __launch_bounds__(256) dflash_q8_0_gemv_small_split2_kernel(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ y0, int n_out0,
    float* __restrict__ y1, int n_out1,
    int nb, int n_rows) {
    __shared__ block_q8_1 sh_x[MaxRows][64];

    const int warp_id = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int total_out = n_out0 + n_out1;
    const int out_r = (int) blockIdx.x * 8 + warp_id;

    const block_q8_0* w_row = (out_r < total_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;
    float acc[MaxRows];
#pragma unroll
    for (int m = 0; m < MaxRows; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 64) {
        const int tile_k = (kb + 64 <= nb) ? 64 : (nb - kb);
        const int total_sh = n_rows * tile_k;
        for (int idx = (int) threadIdx.x; idx < total_sh; idx += 256) {
            const int m = idx / tile_k;
            const int t = idx % tile_k;
            sh_x[m][t] = x_q8_1[(size_t) m * (size_t) nb + (size_t) (kb + t)];
        }
        __syncthreads();

        if (out_r < total_out) {
            for (int t = lane; t < tile_k; t += 32) {
                const block_q8_0* bq8_0 = &w_row[kb + t];
                const float wd = __half2float(bq8_0->d);
                int w_q[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w_q[j] = dflash_get_int_b2(bq8_0->qs, j);
                }
#pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m < n_rows) {
                        const block_q8_1* bq8 = &sh_x[m][t];
                        int sumi = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sumi = __dp4a(w_q[j], dflash_get_int_b4(bq8->qs, j), sumi);
                        }
                        acc[m] += wd * __low2float(bq8->ds) * (float) sumi;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_r < total_out) {
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int m = 0; m < MaxRows; ++m) {
                acc[m] += __shfl_xor(acc[m], offset, 32);
            }
        }

        if (lane == 0) {
            if (out_r < n_out0) {
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y0[(size_t) m * (size_t) n_out0 + (size_t) out_r] = acc[m];
                }
            } else {
                const int o1 = out_r - n_out0;
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y1[(size_t) m * (size_t) n_out1 + (size_t) o1] = acc[m];
                }
            }
        }
    }
}

template <int MaxRows = 8>
__global__ void __launch_bounds__(256) dflash_q8_0_gemv_small_split3_kernel(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ x_q8_1,
    float* __restrict__ y0, int n_out0,
    float* __restrict__ y1, int n_out1,
    float* __restrict__ y2, int n_out2,
    int nb, int n_rows) {
    __shared__ block_q8_1 sh_x[MaxRows][64];

    const int warp_id = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int total_out = n_out0 + n_out1 + n_out2;
    const int out_r = (int) blockIdx.x * 8 + warp_id;

    const block_q8_0* w_row = (out_r < total_out) ? (weights + (size_t) out_r * (size_t) nb) : nullptr;
    float acc[MaxRows];
#pragma unroll
    for (int m = 0; m < MaxRows; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 64) {
        const int tile_k = (kb + 64 <= nb) ? 64 : (nb - kb);
        const int total_sh = n_rows * tile_k;
        for (int idx = (int) threadIdx.x; idx < total_sh; idx += 256) {
            const int m = idx / tile_k;
            const int t = idx % tile_k;
            sh_x[m][t] = x_q8_1[(size_t) m * (size_t) nb + (size_t) (kb + t)];
        }
        __syncthreads();

        if (out_r < total_out) {
            for (int t = lane; t < tile_k; t += 32) {
                const block_q8_0* bq8_0 = &w_row[kb + t];
                const float wd = __half2float(bq8_0->d);
                int w_q[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w_q[j] = dflash_get_int_b2(bq8_0->qs, j);
                }
#pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m < n_rows) {
                        const block_q8_1* bq8 = &sh_x[m][t];
                        int sumi = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sumi = __dp4a(w_q[j], dflash_get_int_b4(bq8->qs, j), sumi);
                        }
                        acc[m] += wd * __low2float(bq8->ds) * (float) sumi;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_r < total_out) {
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int m = 0; m < MaxRows; ++m) {
                acc[m] += __shfl_xor(acc[m], offset, 32);
            }
        }

        if (lane == 0) {
            if (out_r < n_out0) {
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y0[(size_t) m * (size_t) n_out0 + (size_t) out_r] = acc[m];
                }
            } else if (out_r < n_out0 + n_out1) {
                const int o1 = out_r - n_out0;
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y1[(size_t) m * (size_t) n_out1 + (size_t) o1] = acc[m];
                }
            } else {
                const int o2 = out_r - (n_out0 + n_out1);
                for (int m = 0; m < n_rows && m < MaxRows; ++m) {
                    y2[(size_t) m * (size_t) n_out2 + (size_t) o2] = acc[m];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(64) dflash_knorm_rope_ring_write_kernel(
    const float* __restrict__ k_src, const float* __restrict__ v_src,
    const float* __restrict__ k_norm_w, float* __restrict__ ring_k, float* __restrict__ ring_v,
    int n_rows, int64_t pos0, int ring_cap, int n_kv_heads, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    __shared__ float sh_sq[64];
    const int blk = (int) blockIdx.x;
    const int row = blk / n_kv_heads;
    const int kh = blk % n_kv_heads;
    if (row >= n_rows) return;

    const int kv_dim = n_kv_heads * head_dim;
    const size_t src_head_off = (size_t) row * (size_t) kv_dim + (size_t) kh * (size_t) head_dim;
    const float* kh_src = k_src + src_head_off;
    const float* vh_src = v_src + src_head_off;

    const size_t slot = (size_t) ((pos0 + row) % (int64_t) ring_cap);
    const size_t dst_head_off = slot * (size_t) kv_dim + (size_t) kh * (size_t) head_dim;
    float* kh_dst = ring_k + dst_head_off;
    float* vh_dst = ring_v + dst_head_off;

    const int tid = (int) threadIdx.x;
    const int half_dim = head_dim >> 1;
    float acc = 0.0f;
    for (int i = tid; i < head_dim; i += 64) {
        const float val = kh_src[i];
        acc += val * val;
    }
    sh_sq[tid] = acc;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) sh_sq[tid] += sh_sq[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(sh_sq[0] / (float) head_dim + eps);

    for (int d = tid; d < half_dim; d += 64) {
        float v0 = kh_src[d] * inv_rms;
        float v1 = kh_src[d + half_dim] * inv_rms;
        if (k_norm_w != nullptr) {
            v0 *= k_norm_w[d];
            v1 *= k_norm_w[d + half_dim];
        }
        const int r_half = rotary_dim >> 1;
        if (d < r_half) {
            const float freq = powf(rope_theta, -2.0f * (float) d / (float) rotary_dim);
            const float angle = (float) (pos0 + row) * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float r0 = v0 * c - v1 * s;
            const float r1 = v0 * s + v1 * c;
            v0 = r0;
            v1 = r1;
        }
        kh_dst[d] = v0;
        kh_dst[d + half_dim] = v1;
    }

    for (int d = tid; d < head_dim; d += 64) {
        vh_dst[d] = vh_src[d];
    }
}

}  // namespace

void dflash_init_tokens(int32_t* tokens, const DFlashDevParams* params, int32_t mask_token_id, void* stream) {
    dflash_init_tokens_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(tokens, params, mask_token_id);
    check_dflash("dflash_init_tokens");
}

void dflash_q4_0_gemv_small(const void* weights_q4_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                            void* stream) {
    if (n_rows <= 0 || n_out <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    dflash_q4_0_gemv_small_kernel<8><<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q4_0*>(weights_q4_0), static_cast<const block_q8_1*>(x_q8_1), y, nb, n_out, n_rows);
    check_dflash("dflash_q4_0_gemv_small");
}

void dflash_q4_0_gemv_small_split2(const void* weights_q4_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, int n_in, int n_rows, void* stream) {
    if (n_rows <= 0 || n_in <= 0 || (n_out0 + n_out1) <= 0) return;
    const int nb = n_in / 32;
    const int total_out = n_out0 + n_out1;
    const unsigned blocks = (unsigned) ((total_out + 7) / 8);
    dflash_q4_0_gemv_small_split2_kernel<8><<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q4_0*>(weights_q4_0), static_cast<const block_q8_1*>(x_q8_1),
        y0, n_out0, y1, n_out1, nb, n_rows);
    check_dflash("dflash_q4_0_gemv_small_split2");
}

void dflash_q4_0_gemv_small_split3(const void* weights_q4_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, float* y2, int n_out2, int n_in, int n_rows, void* stream) {
    if (n_rows <= 0 || n_in <= 0 || (n_out0 + n_out1 + n_out2) <= 0) return;
    const int nb = n_in / 32;
    const int total_out = n_out0 + n_out1 + n_out2;
    const unsigned blocks = (unsigned) ((total_out + 7) / 8);
    dflash_q4_0_gemv_small_split3_kernel<8><<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q4_0*>(weights_q4_0), static_cast<const block_q8_1*>(x_q8_1),
        y0, n_out0, y1, n_out1, y2, n_out2, nb, n_rows);
    check_dflash("dflash_q4_0_gemv_small_split3");
}

void dflash_q8_0_gemv_small(const void* weights_q8_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                            void* stream) {
    if (n_rows <= 0 || n_out <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    dflash_q8_0_gemv_small_kernel<8><<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q8_0*>(weights_q8_0), static_cast<const block_q8_1*>(x_q8_1), y, nb, n_out, n_rows);
    check_dflash("dflash_q8_0_gemv_small");
}

void dflash_q8_0_gemv_small_split2(const void* weights_q8_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, int n_in, int n_rows, void* stream) {
    if (n_rows <= 0 || n_in <= 0 || (n_out0 + n_out1) <= 0) return;
    const int nb = n_in / 32;
    const int total_out = n_out0 + n_out1;
    const unsigned blocks = (unsigned) ((total_out + 7) / 8);
    dflash_q8_0_gemv_small_split2_kernel<8><<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q8_0*>(weights_q8_0), static_cast<const block_q8_1*>(x_q8_1),
        y0, n_out0, y1, n_out1, nb, n_rows);
    check_dflash("dflash_q8_0_gemv_small_split2");
}

void dflash_q8_0_gemv_small_split3(const void* weights_q8_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, float* y2, int n_out2, int n_in, int n_rows, void* stream) {
    if (n_rows <= 0 || n_in <= 0 || (n_out0 + n_out1 + n_out2) <= 0) return;
    const int nb = n_in / 32;
    const int total_out = n_out0 + n_out1 + n_out2;
    const unsigned blocks = (unsigned) ((total_out + 7) / 8);
    dflash_q8_0_gemv_small_split3_kernel<8><<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q8_0*>(weights_q8_0), static_cast<const block_q8_1*>(x_q8_1),
        y0, n_out0, y1, n_out1, y2, n_out2, nb, n_rows);
    check_dflash("dflash_q8_0_gemv_small_split3");
}

void dflash_knorm_rope_ring_write(const float* k_src, const float* v_src, const float* k_norm_w,
                                  float* ring_k, float* ring_v, int n_rows, int64_t pos0, int ring_cap,
                                  int n_kv_heads, int head_dim, int rotary_dim, float rope_theta, float eps,
                                  void* stream) {
    if (n_rows <= 0 || n_kv_heads <= 0) return;
    const unsigned grid = (unsigned) (n_rows * n_kv_heads);
    dflash_knorm_rope_ring_write_kernel<<<grid, 64, 0, (cudaStream_t) stream>>>(
        k_src, v_src, k_norm_w, ring_k, ring_v, n_rows, pos0, ring_cap, n_kv_heads, head_dim, rotary_dim, rope_theta, eps);
    check_dflash("dflash_knorm_rope_ring_write");
}

void dflash_tap_hc_mean(const float* R_src, float* feat_dst, int row_offset, int n_rows, int slot_idx, int n_slots,
                        int n_embd, int hc, void* stream) {
    if (n_rows <= 0 || n_embd <= 0) return;
    const int total = n_rows * n_embd;
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    dflash_tap_hc_mean_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        R_src, feat_dst, row_offset, n_rows, slot_idx, n_slots, n_embd, hc);
    check_dflash("dflash_tap_hc_mean");
}

void dflash_rmsnorm(const float* x, const float* w, float* y, int n_rows, int dim, float eps, void* stream) {
    if (n_rows <= 0 || dim <= 0) return;
    dflash_rmsnorm_kernel<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(x, w, y, dim, eps);
    check_dflash("dflash_rmsnorm");
}

void dflash_qknorm_rope(float* q, float* k, const float* q_norm_w, const float* k_norm_w, int n_rows, int64_t pos0,
                        int n_q_heads, int n_kv_heads, int head_dim, int rotary_dim, float rope_theta, float eps,
                        void* stream, const DFlashDevParams* dev_params) {
    if (n_rows <= 0 || (n_q_heads + n_kv_heads) <= 0) return;
    const unsigned grid = (unsigned) (n_rows * (n_q_heads + n_kv_heads));
    dflash_qknorm_rope_kernel<<<grid, 64, 0, (cudaStream_t) stream>>>(
        q, k, q_norm_w, k_norm_w, n_rows, pos0, n_q_heads, n_kv_heads, head_dim, rotary_dim, rope_theta, eps, dev_params);
    check_dflash("dflash_qknorm_rope");
}

void dflash_ring_kv_write(const float* k_src, const float* v_src, float* ring_k, float* ring_v, int n_rows,
                          int64_t pos0, int ring_cap, int kv_dim, void* stream) {
    if (n_rows <= 0 || kv_dim <= 0) return;
    const int total = n_rows * kv_dim;
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    dflash_ring_kv_write_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_src, v_src, ring_k, ring_v, n_rows, pos0, ring_cap, kv_dim);
    check_dflash("dflash_ring_kv_write");
}

void dflash_q4_0_gemm_many(const void* weights_q4_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                           void* stream) {
    if (n_rows <= 0 || n_out <= 0 || n_in <= 0) return;
    if (n_rows <= 8) {
        dflash_q4_0_gemv_small(weights_q4_0, x_q8_1, y, n_in, n_out, n_rows, stream);
        return;
    }
    const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) ((n_rows + 31) / 32));
    dflash_q4_0_gemm_many_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q4_0*>(weights_q4_0), static_cast<const block_q8_1*>(x_q8_1), y, n_in, n_out, n_rows);
    check_dflash("dflash_q4_0_gemm_many");
}

void dflash_q8_0_gemm_many(const void* weights_q8_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                           void* stream) {
    if (n_rows <= 0 || n_out <= 0 || n_in <= 0) return;
    if (n_rows <= 8) {
        dflash_q8_0_gemv_small(weights_q8_0, x_q8_1, y, n_in, n_out, n_rows, stream);
        return;
    }
    const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) ((n_rows + 31) / 32));
    dflash_q8_0_gemm_many_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const block_q8_0*>(weights_q8_0), static_cast<const block_q8_1*>(x_q8_1), y, n_in, n_out, n_rows);
    check_dflash("dflash_q8_0_gemm_many");
}

void dflash_grouped_dynamic_conv(const float* input, const float* dyn_coeff, const float* base_kernel, float* output,
                                 int n_rows, int hidden_size, int kernel_size, int group_size, int side, void* stream) {
    if (n_rows <= 0 || hidden_size <= 0) return;
    const int total = n_rows * hidden_size;
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    dflash_grouped_dynamic_conv_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        input, dyn_coeff, base_kernel, output, n_rows, hidden_size, kernel_size, group_size, side);
    check_dflash("dflash_grouped_dynamic_conv");
}

void dflash_silu_mul(float* gate, const float* up, int total_elems, void* stream) {
    if (total_elems <= 0) return;
    const unsigned blocks = (unsigned) ((total_elems + 255) / 256);
    dflash_silu_mul_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(gate, up, total_elems);
    check_dflash("dflash_silu_mul");
}

void dflash_residual_add(const float* a, const float* b, float* out, int total_elems, void* stream) {
    if (total_elems <= 0) return;
    const unsigned blocks = (unsigned) ((total_elems + 255) / 256);
    dflash_residual_add_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(a, b, out, total_elems);
    check_dflash("dflash_residual_add");
}

void dflash_noncausal_attention(const float* q, const float* ring_k, const float* ring_v, const float* block_k,
                                const float* block_v, float* out, int64_t current_pos, int64_t valid_begin,
                                int64_t valid_end, int block_count, int sliding_window, int n_q_heads, int n_kv_heads,
                                int head_dim, float scale, int ring_cap, void* stream,
                                const DFlashDevParams* dev_params) {
    if (block_count <= 0) return;
    if (head_dim == 128) {
        const dim3 grid((unsigned) block_count, (unsigned) n_q_heads);
        dflash_noncausal_flash_attn_128_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            q, ring_k, ring_v, block_k, block_v, out, current_pos, valid_begin, valid_end, block_count, sliding_window,
            n_q_heads, n_kv_heads, scale, ring_cap, dev_params);
        check_dflash("dflash_noncausal_flash_attn_128");
        return;
    }
    const int64_t cur_pos = (dev_params == nullptr) ? current_pos : 0;
    const int64_t v_begin = (dev_params == nullptr) ? valid_begin : 0;
    const int64_t v_end = (dev_params == nullptr) ? valid_end : 0;
    const int64_t win_start = (cur_pos + 1 > (int64_t) sliding_window)
                                  ? (cur_pos + 1 - (int64_t) sliding_window)
                                  : 0;
    const int64_t hist_start = v_begin > win_start ? v_begin : win_start;
    const int64_t hist_end = v_end < cur_pos ? v_end : cur_pos;
    const int hist_count = (dev_params == nullptr) ? (hist_end > hist_start ? (int) (hist_end - hist_start) : 0) : sliding_window;
    const int total_k = (dev_params == nullptr) ? (hist_count + block_count) : (sliding_window + block_count);
    const int gqa = n_q_heads / n_kv_heads;
    if (gqa == 4) {
        const dim3 grid((unsigned) block_count, (unsigned) (n_q_heads / 4));
        const size_t shmem = (size_t) 4 * (size_t) total_k * sizeof(float);
        dflash_noncausal_attention_kernel<4><<<grid, 256, shmem, (cudaStream_t) stream>>>(
            q, ring_k, ring_v, block_k, block_v, out, current_pos, valid_begin, valid_end, block_count, sliding_window,
            n_q_heads, n_kv_heads, head_dim, scale, ring_cap, dev_params);
    } else {
        const dim3 grid((unsigned) block_count, (unsigned) n_q_heads);
        const size_t shmem = (size_t) total_k * sizeof(float);
        dflash_noncausal_attention_kernel<1><<<grid, 256, shmem, (cudaStream_t) stream>>>(
            q, ring_k, ring_v, block_k, block_v, out, current_pos, valid_begin, valid_end, block_count, sliding_window,
            n_q_heads, n_kv_heads, head_dim, scale, ring_cap, dev_params);
    }
    check_dflash("dflash_noncausal_attention");
}

int dflash_selector_partial_count(int vocab_size) {
    return (vocab_size + kSelectorTokensPerBlock - 1) / kSelectorTokensPerBlock;
}

void dflash_selector_run(const float* logits, const float* proj_hidden, const void* pred_weights, int pred_type,
                         const void* succ_weights, int succ_type, int32_t anchor_token, int n_proposals,
                         float temperature, const float* uniforms, float* partial_scores, int32_t* partial_ids,
                         int32_t* out_tokens, float* out_confidences, int vocab_size, int selector_rank,
                         int selector_top_k, void* stream, const DFlashDevParams* dev_params) {
    if (n_proposals <= 0) return;
    const int partial_count = dflash_selector_partial_count(vocab_size);
    const int top_k = selector_top_k <= kMaxSelectorTopK ? selector_top_k : kMaxSelectorTopK;
    const dim3 grid_topk((unsigned) partial_count, (unsigned) n_proposals);
    dflash_selector_partial_topk_kernel<<<grid_topk, kSelectorThreads, 0, (cudaStream_t) stream>>>(
        logits, partial_scores, partial_ids, vocab_size, partial_count, top_k);
    dflash_selector_finalize_seq_kernel<<<1, kSelectorThreads, 0, (cudaStream_t) stream>>>(
        partial_scores, partial_ids, proj_hidden, pred_weights, pred_type, succ_weights, succ_type, anchor_token,
        n_proposals, temperature, uniforms, out_tokens, out_confidences, partial_count, selector_rank, top_k, dev_params);
    check_dflash("dflash_selector_run");
}

void dflash_quantize_q8_1_many(const float* x, void* x_q8_1, int n_in, int n_rows, void* stream) {
    if (n_rows <= 0 || n_in <= 0) return;
    const int total_blocks = n_rows * (n_in / 32);
    const unsigned grid = (unsigned) ((total_blocks + 7) / 8);
    dflash_quantize_q8_1_many_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, static_cast<block_q8_1*>(x_q8_1), total_blocks);
    check_dflash("dflash_quantize_q8_1_many");
}

void dflash_scale_inplace(float* x, float scale, int total_elems, void* stream) {
    if (total_elems <= 0 || scale == 1.0f) return;
    const unsigned blocks = (unsigned) ((total_elems + 255) / 256);
    dflash_scale_inplace_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, scale, total_elems);
    check_dflash("dflash_scale_inplace");
}

}  // namespace strata::kernels
