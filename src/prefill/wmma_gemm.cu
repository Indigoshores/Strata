// src/prefill/wmma_gemm.cu - RDNA3 WMMA FP16 & BF16 GEMM for Strata prefill (gfx1100).
//
// Computes Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA intrinsics:
//   * X is T x K row-major (leading dim K), fp16 or bf16
//   * W is N x K row-major (leading dim K), fp16 or bf16
//   * Y is T x N row-major with leading dimension ldy >= N, fp32
//
// Hardware: AMD RDNA3 (gfx1100, e.g. RX 7900 XTX)
//   * v_wmma_f32_16x16x16_f16_w32 intrinsic (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
//   * v_wmma_f32_16x16x16_bf16_w32 intrinsic (__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)
//   * Wave32 doubled input fragment: lane t (lane_lo = t & 15) holds row lane_lo of A (16 elements along K)
//     and column lane_lo of B (16 elements along K). Lanes 16..31 duplicate lanes 0..15.
//   * Wave32 C output mapping: lane t holds column lane_lo of 16x16 output tile,
//     with 8 elements alternating rows: row m = 2*i + lane_hi (lane_hi = t >> 4).
//   * Tile variants:
//       1. gemm_wmma_64x64_4w: 4 waves (128 threads), 64T x 64N x 16K tile, double-buffered LDS for W.
//       2. gemm_wmma_16x16_1w: 1 wave (32 threads), 16T x 16N x 16K tile, zero LDS/barriers, for small T/N.

#include "wmma_gemm.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include <cstdlib>
#include "strata/kernels/gfx_arch.hpp"

#include <atomic>
#include <cstring>

// STRATA_WMMA_GFX11 is defined by the BUILD (CMakeLists.txt, from CMAKE_HIP_ARCHITECTURES), not inferred
// from compiler macros: measured on this toolchain the HOST pass of a HIP compile does not define
// __gfx1100__ but does define __HIP_DEVICE_COMPILE__, so a compiler-macro guard here silently selected the
// "return false" stub at the bottom of this file for the very symbol the engine links - the WMMA path then
// never ran, while the same file compiled with hipcc (as the probes do) took the real branch.  One
// build-defined macro is uniform across the host and device passes.
#if defined(STRATA_WMMA_GFX11)

using v8fp32 = float __attribute__((ext_vector_type(8)));

// Does the CURRENT device run the gfx11 WMMA kernels of this file?  Exactly the targets whose intrinsics are selected
// below (gfx1100 / 1101 / 1102 / 1103 / 1150 / 1151): a gfx11 part outside the list (gfx1152) has no device code
// here, so it takes the hipBLASLt / hipBLAS paths instead of running a kernel that is not there.  Cached per device
// (hipGetDeviceProperties is not cheap, and a mixed-GPU box has more than one answer).
static bool strata_wmma_gfx11_device() {
    static std::atomic<int> cache[64];   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        hipDeviceProp_t prop{};
        const bool ok = hipGetDeviceProperties(&prop, dev) == hipSuccess && strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
        c = ok ? 1 : 2;
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 1;
}

template <typename ElemT>
struct WmmaTraits;

template <>
struct WmmaTraits<_Float16> {
    using vec_t = _Float16 __attribute__((ext_vector_type(16)));
    __device__ static inline v8fp32 mma(vec_t a, vec_t b, v8fp32 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();   // a device pass without the gfx11 intrinsic: the runtime gate never launches it, and a stray launch must not return zeros
#endif
    }
};

template <>
struct WmmaTraits<__bf16> {
    using vec_t = __bf16 __attribute__((ext_vector_type(16)));
    __device__ static inline v8fp32 mma(vec_t a, vec_t b, v8fp32 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();   // see above
#endif
    }
};

// ===========================================================================
// Variant 1: 16x16_1w - Single-wave kernel for small T / N.
// Zero LDS, zero barrier synchronization, full register residency.
// ===========================================================================
template <typename ElemT>
__global__ void gemm_wmma_16x16_1w(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    const int m_tile = blockIdx.y * 16;
    const int n_tile = blockIdx.x * 16;
    if (m_tile >= T || n_tile >= N) return;

    const int lane = threadIdx.x;   // 0..31
    const int lane_lo = lane & 15;  // 0..15
    const int lane_hi = lane >> 4;  // 0 or 1

    v8fp32 c_acc = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_row = m_tile + lane_lo;
    const int n_row = n_tile + lane_lo;

    for (int k_tile = 0; k_tile < K; k_tile += 16) {
        vec_t a_frag, b_frag;

        if (m_row < T) {
            __builtin_memcpy(&a_frag, X + (int64_t)m_row * K + k_tile, sizeof(a_frag));
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) a_frag[i] = 0;
        }

        if (n_row < N) {
            __builtin_memcpy(&b_frag, W + (int64_t)n_row * K + k_tile, sizeof(b_frag));
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) b_frag[i] = 0;
        }

        c_acc = WmmaTraits<ElemT>::mma(a_frag, b_frag, c_acc);
    }

    const int out_n = n_tile + lane_lo;
    if (out_n < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_m = m_tile + 2 * i + lane_hi;
            if (out_m < T) {
                float* dst = Y + (int64_t)out_m * ldy + out_n;
                if (beta == 0.0f) {
                    *dst = c_acc[i];
                } else {
                    *dst = beta * (*dst) + c_acc[i];
                }
            }
        }
    }
}

// ===========================================================================
// Variant 2: 64x64_4w - 4 waves per block (128 threads), 64T x 64N tile.
// Double-buffered LDS tile for W (4 KB LDS total), cooperative 128-bit global loads.
// ===========================================================================
template <typename ElemT>
__global__ void gemm_wmma_64x64_4w(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    const int m_tile = blockIdx.y * 64;
    const int n_tile = blockIdx.x * 64;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;   // 0..127
    const int wave_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int lane_lo = lane & 15; // 0..15
    const int lane_hi = lane >> 4; // 0 or 1

    // 4 accumulators per wave covering 4 x 16 N-subtiles
    v8fp32 c_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8fp32 c_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8fp32 c_acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8fp32 c_acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    // Double-buffered LDS tile: 64 rows of N x 16 elements of K (2 KB per buffer)
    alignas(16) __shared__ ElemT b_lds[2][64][16];

    // Thread mapping for cooperative loading of W into LDS (128 threads load 64x16 elements)
    // Each thread loads 8 halfs (16 bytes = uint4)
    const int row_in_tile = tid >> 1;     // 0..63
    const int k_sub = (tid & 1) << 3;     // 0 or 8
    const int actual_n = n_tile + row_in_tile;

    auto load_w_into_lds = [&](int buf, int k_tile) {
        const int actual_k = k_tile + k_sub;
        uint4 val = {0, 0, 0, 0};
        if (actual_n < N && actual_k < K) {
            const void* ptr = reinterpret_cast<const void*>(W + (int64_t)actual_n * K + actual_k);
            val = *reinterpret_cast<const uint4*>(ptr);
        }
        *reinterpret_cast<uint4*>(&b_lds[buf][row_in_tile][k_sub]) = val;
    };

    // Pre-fill buffer 0
    load_w_into_lds(0, 0);
    __syncthreads();

    const int m_row = m_tile + wave_id * 16 + lane_lo;
    int cur_buf = 0;

    for (int k_tile = 0; k_tile < K; k_tile += 16) {
        const int next_buf = 1 - cur_buf;
        const int k_next = k_tile + 16;

        // Prefetch next K-tile of W into LDS
        if (k_next < K) {
            load_w_into_lds(next_buf, k_next);
        }

        // Load A fragment from X for current wave's 16 M-rows
        vec_t a_frag;
        if (m_row < T) {
            __builtin_memcpy(&a_frag, X + (int64_t)m_row * K + k_tile, sizeof(a_frag));
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) a_frag[i] = 0;
        }

        // Read B fragments from LDS and compute WMMA
        vec_t b_frag0, b_frag1, b_frag2, b_frag3;
        __builtin_memcpy(&b_frag0, &b_lds[cur_buf][0 + lane_lo][0], sizeof(vec_t));
        __builtin_memcpy(&b_frag1, &b_lds[cur_buf][16 + lane_lo][0], sizeof(vec_t));
        __builtin_memcpy(&b_frag2, &b_lds[cur_buf][32 + lane_lo][0], sizeof(vec_t));
        __builtin_memcpy(&b_frag3, &b_lds[cur_buf][48 + lane_lo][0], sizeof(vec_t));

        c_acc0 = WmmaTraits<ElemT>::mma(a_frag, b_frag0, c_acc0);
        c_acc1 = WmmaTraits<ElemT>::mma(a_frag, b_frag1, c_acc1);
        c_acc2 = WmmaTraits<ElemT>::mma(a_frag, b_frag2, c_acc2);
        c_acc3 = WmmaTraits<ElemT>::mma(a_frag, b_frag3, c_acc3);

        __syncthreads();
        cur_buf = next_buf;
    }

    // Store C to Y (coalesced 64-byte writes per wave half)
    const int m_tile_wave = m_tile + wave_id * 16;
    auto store_acc = [&](const v8fp32& acc, int n_base) {
        const int out_n = n_base + lane_lo;
        if (out_n < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_m = m_tile_wave + 2 * i + lane_hi;
                if (out_m < T) {
                    float* dst = Y + (int64_t)out_m * ldy + out_n;
                    if (beta == 0.0f) {
                        *dst = acc[i];
                    } else {
                        *dst = beta * (*dst) + acc[i];
                    }
                }
            }
        }
    };

    store_acc(c_acc0, n_tile + 0);
    store_acc(c_acc1, n_tile + 16);
    store_acc(c_acc2, n_tile + 32);
    store_acc(c_acc3, n_tile + 48);
}

template <typename ElemT>
static inline bool strata_wmma_gemm_dispatch(const uint16_t* X, const uint16_t* W, float* Y,
                                             int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                             void* stream) {
    if (!X || !W || !Y) return false;
    if (T <= 0 || N <= 0 || K <= 0) return false;
    // Runtime gate (review): run only on gfx11 devices, whatever this build compiled for.  The build-time
    // STRATA_WMMA_GFX11 macro controls whether the intrinsics compile; this check controls whether they run.
    if (!strata_wmma_gfx11_device()) return false;
    if (K % 16 != 0) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return false;

    hipStream_t s = static_cast<hipStream_t>(stream);

    if (T >= 32 && N >= 32) {
        dim3 block(128);
        dim3 grid((uint32_t)((N + 63) / 64), (uint32_t)((T + 63) / 64), 1);
        gemm_wmma_64x64_4w<ElemT><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
    } else {
        dim3 block(32);
        dim3 grid((uint32_t)((N + 15) / 16), (uint32_t)((T + 15) / 16), 1);
        gemm_wmma_16x16_1w<ElemT><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
    }
    return true;
}

bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream) {
    return strata_wmma_gemm_dispatch<_Float16>(X, W, Y, T, N, K, ldy, beta, stream);
}

bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream) {
    return strata_wmma_gemm_dispatch<__bf16>(X, W, Y, T, N, K, ldy, beta, stream);
}

// ===========================================================================
// S23 (opt-in STRATA_PF_GEMM=1): the prompt projections' FP16 GEMM on gfx11 (gfx1151: 30-33 TFLOPS on the 16K-row
// projection shapes where the tuned hipBLASLt reaches 25-27; s23/gemm_probe4.hip).  Block 128 x BN (BN 256 or 128),
// BK 32, 8 waves of 64 x BN/4, LDS double buffer with the next stage prefetched into named registers (arrays there
// went to scratch), grouped tile order (8 row tiles sweep all column tiles: the weights stream from DRAM once per
// group).  FP32 accumulation, K in another order than hipBLASLt: rounding-level, quality-gated.
// ===========================================================================
namespace pfg {
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int BM = 128, BK = 32, LDK = BK + 8, GM = 8;
__device__ __forceinline__ h16 frag(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(h16, w);
}
template <int BN, int WN>
__global__ void __launch_bounds__(256) kernel(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                              float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                              int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TN = WN / 16, NB = BN / 64;
    __shared__ __align__(16) _Float16 sA[2][BM][LDK];
    __shared__ __align__(16) _Float16 sB[2][BN][LDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 2, sq = tid & 3;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    f8 acc[4][TN];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 ra0 = ldA(0, sr), ra1 = ldA(0, sr + 64), rb0 = ldB(0, sr), rb1 = ldB(0, sr + 64), rb2 = rb0, rb3 = rb0;
    if constexpr (NB > 2) { rb2 = ldB(0, sr + 128); rb3 = ldB(0, sr + 192); }
    int buf = 0;
    *reinterpret_cast<uint4*>(&sA[0][sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[0][sr + 64][8 * sq]) = ra1;
    *reinterpret_cast<uint4*>(&sB[0][sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[0][sr + 64][8 * sq]) = rb1;
    if constexpr (NB > 2) { *reinterpret_cast<uint4*>(&sB[0][sr + 128][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[0][sr + 192][8 * sq]) = rb3; }
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            ra0 = ldA(k0 + BK, sr); ra1 = ldA(k0 + BK, sr + 64); rb0 = ldB(k0 + BK, sr); rb1 = ldB(k0 + BK, sr + 64);
            if constexpr (NB > 2) { rb2 = ldB(k0 + BK, sr + 128); rb3 = ldB(k0 + BK, sr + 192); }
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            h16 a[4], bb[TN];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = frag(&sA[buf][64 * wm + 16 * i + l16][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[j] = frag(&sB[buf][WN * wn + 16 * j + l16][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], bb[j], acc[i][j]);
        }
        if (more) {
            const int nb = buf ^ 1;
            *reinterpret_cast<uint4*>(&sA[nb][sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[nb][sr + 64][8 * sq]) = ra1;
            *reinterpret_cast<uint4*>(&sB[nb][sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[nb][sr + 64][8 * sq]) = rb1;
            if constexpr (NB > 2) { *reinterpret_cast<uint4*>(&sB[nb][sr + 128][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[nb][sr + 192][8 * sq]) = rb3; }
            __syncthreads();
            buf = nb;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#endif
}
// The 128 x 256 kernel with a 64-k LDS tile (single buffer, the next tile in 12 named staging registers, 2 barriers
// per tile: half the loop trips and barriers per k of the BK 32 double buffer). Each accumulator takes the same
// WMMAs in the same k order as `kernel`: the same bits (s23/gemm_probe11.hip, memcmp). gfx1151, M 16384, both
// operands padded: 38.0 -> 41.3 TFLOPS (N 2560 K 6144), 38.9 -> 40.9 (N 12288 K 2560), 40.3 -> 40.4 (N 10240).
// K a multiple of 64.
template <int BM_T = 128, int BN = 256, int WN = 64>
__global__ void __launch_bounds__(256) kernel_bk64(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                                   float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                   int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(BM_T == 32 || BM_T == 64 || BM_T == 128, "bk64 BM_T");
    constexpr int WM = BM_T / 2, TM = WM / 16, TN = WN / 16, PASSA = BM_T / 32, PASSB = BN / 32, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) _Float16 sA[BM_T][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM_T - 1) / BM_T, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM_T, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;            // 32 rows per pass, 8 x 8 halves per row
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra[PASSA], rb[PASSB];
    auto load = [&](int k0) {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) ra[p] = ldA(k0, sr + 32 * p);
#pragma unroll
        for (int p = 0; p < PASSB; ++p) rb[p] = ldB(k0, sr + 32 * p);
    };
    auto store = [&]() {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) *reinterpret_cast<uint4*>(&sA[sr + 32 * p][8 * sq]) = ra[p];
#pragma unroll
        for (int p = 0; p < PASSB; ++p) *reinterpret_cast<uint4*>(&sB[sr + 32 * p][8 * sq]) = rb[p];
    };
    f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = WM * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            h16 a[TM], bb[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = frag(&sA[ar + 16 * i][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[j] = frag(&sB[br + 16 * j][ks]);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], bb[j], acc[i][j]);
        }
        if (more) {
            __syncthreads();   // every wave is done reading the tile
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + WM * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#endif
}
// S23 (STRATA_PF_HCDOWN=1): the hyper-connection read's down (N nd = 320) and inject (N ni = 4) projections of xn16
// (BF16, T x 10240, token stride ldx: 10240 + 64 avoids the 4 KB-multiple stride) as ONE GEMM - weight rows
// [w_down; w_inject] read from the two tensors, the epilogue splitting the columns into lo (T x nd) and inj (T x ni),
// so xn16 is read once.  128 x 128 blocks, the BK 64 single-buffer scheme of kernel_bk64.  s23/hcdown_probe.hip,
// 16K tokens: 3.60 / 3.77 ms (hipBLASLt in the engine: down 6.78 + inject 1.81).  FP32 accumulation in another k
// order than hipBLASLt: rounding-level.
typedef __bf16 hb16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ hb16 bfrag(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hb16, w);
}
template <int BM_T = 128, int BN = 128>
__global__ void __launch_bounds__(256) kernel_hcdown(const uint16_t* __restrict__ X, int ldx,
                                                     const uint16_t* __restrict__ Wd, const uint16_t* __restrict__ Wi,
                                                     int nd, int ni, float* __restrict__ lo, float* __restrict__ inj,
                                                     int M, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(BM_T == 32 || BM_T == 64 || BM_T == 128, "hcdown BM_T");
    static_assert(BN == 64 || BN == 128, "hcdown BN");
    constexpr int WM = BM_T / 2, WN = BN / 4, TM = WM / 16, TN = WN / 16, PASSA = BM_T / 32, PASSB = BN / 32, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) uint16_t sA[BM_T][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    const int N = nd + ni;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM_T - 1) / BM_T, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM_T, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int n = min(n0 + r, N - 1);
        const uint16_t* row = n < nd ? Wd + (size_t) n * K : Wi + (size_t) (n - nd) * K;
        return *reinterpret_cast<const uint4*>(row + k0 + 8 * sq);
    };
    uint4 ra[PASSA], rb[PASSB];
    auto load = [&](int k0) {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) ra[p] = ldA(k0, sr + 32 * p);
#pragma unroll
        for (int p = 0; p < PASSB; ++p) rb[p] = ldB(k0, sr + 32 * p);
    };
    auto store = [&]() {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) *reinterpret_cast<uint4*>(&sA[sr + 32 * p][8 * sq]) = ra[p];
#pragma unroll
        for (int p = 0; p < PASSB; ++p) *reinterpret_cast<uint4*>(&sB[sr + 32 * p][8 * sq]) = rb[p];
    };
    f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = WM * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            hb16 a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = bfrag(&sA[ar + 16 * i][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = bfrag(&sB[br + 16 * j][ks]);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + WM * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    if (n < nd) lo[(size_t) m * nd + n] = acc[i][j][e];
                    else inj[(size_t) m * ni + (n - nd)] = acc[i][j][e];
                }
            }
        }
#endif
}

// S23/S (STRATA_HCD_EXACT=1): the HC down projection (N 320, K 10240, BF16 in, FP32 out) bitwise equal to hipBLASLt
// solution 1176 / 1177 (MT32x96 / MT96x96, StaggerU 32, stride 256 B): every output is the k tiles of 32 accumulated in
// order, 16 per WMMA, starting at k tile 4 * (token tile of 96 % 32) and wrapping (hcd_bit / hcd_perm probes: 0 of
// 5.2 M outputs differ at T 16384).  96 x 160 blocks (two per token tile), 6 waves of 32 x 80.
typedef uint32_t hx_u4 __attribute__((ext_vector_type(4)));
constexpr int HX_N = 320, HX_BN = 160, HX_BM = 96, HX_BK = 64, HX_LDK = HX_BK + 8, HX_NT = 192, HX_K = 10240;
__device__ __forceinline__ hb16 hx_frag(const uint16_t* p) {
    const hx_u4 a = *reinterpret_cast<const hx_u4*>(p), b = *reinterpret_cast<const hx_u4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hb16, w);
}
__global__ void __launch_bounds__(HX_NT) kernel_hcd_exact(const uint16_t* __restrict__ X, int ldx,
                                                          const uint16_t* __restrict__ W, float* __restrict__ Y, int M) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int K = HX_K, BN = HX_BN, BMT = HX_BM, BK = HX_BK, NT = HX_NT;
    __shared__ __align__(16) uint16_t sA[BMT][HX_LDK];
    __shared__ __align__(16) uint16_t sB[BN][HX_LDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave % 3, wn = wave / 3, nbase = BN * (blockIdx.x & 1);
    const int tt = blockIdx.x >> 1, m0 = tt * BMT;
    constexpr int nslab = K / BK;
    const int rot = (2 * (tt & 31)) % nslab;   // 4 k tiles of 32 = 2 slabs of 64
    hx_u4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6;
#define HX_LDA(v, i) { const int idx = tid + NT * (i), r = idx >> 3, q = idx & 7; v = *reinterpret_cast<const hx_u4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * q); }
#define HX_LDB(v, i) { const int idx = min(tid + NT * (i), BN * 8 - 1), r = idx >> 3, q = idx & 7; v = *reinterpret_cast<const hx_u4*>(W + (size_t) (nbase + r) * K + k0 + 8 * q); }
#define HX_STA(v, i) { const int idx = tid + NT * (i); *reinterpret_cast<hx_u4*>(&sA[idx >> 3][8 * (idx & 7)]) = v; }
#define HX_STB(v, i) { const int idx = tid + NT * (i); if (idx < BN * 8) *reinterpret_cast<hx_u4*>(&sB[idx >> 3][8 * (idx & 7)]) = v; }
#define HX_LOAD(k0v) { const int k0 = (k0v); HX_LDA(ra0, 0) HX_LDA(ra1, 1) HX_LDA(ra2, 2) HX_LDA(ra3, 3) HX_LDB(rb0, 0) HX_LDB(rb1, 1) HX_LDB(rb2, 2) HX_LDB(rb3, 3) HX_LDB(rb4, 4) HX_LDB(rb5, 5) HX_LDB(rb6, 6) }
#define HX_STORE() { HX_STA(ra0, 0) HX_STA(ra1, 1) HX_STA(ra2, 2) HX_STA(ra3, 3) HX_STB(rb0, 0) HX_STB(rb1, 1) HX_STB(rb2, 2) HX_STB(rb3, 3) HX_STB(rb4, 4) HX_STB(rb5, 5) HX_STB(rb6, 6) }
    f8 acc[2][5];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 5; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    HX_LOAD(rot * BK);
    HX_STORE();
    __syncthreads();
    const int ar = 32 * wm + l16, br = 80 * wn + l16;
    for (int s = 0; s < nslab; ++s) {
        const bool more = s + 1 < nslab;
        if (more) HX_LOAD(((s + 1 + rot) % nslab) * BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 a0 = hx_frag(&sA[ar][ks]), a1 = hx_frag(&sA[ar + 16][ks]);
            const hb16 b0 = hx_frag(&sB[br][ks]), b1 = hx_frag(&sB[br + 16][ks]), b2 = hx_frag(&sB[br + 32][ks]),
                       b3 = hx_frag(&sB[br + 48][ks]), b4 = hx_frag(&sB[br + 64][ks]);
#define HX_W2(j, bj) acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]); acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
            HX_W2(0, b0) HX_W2(1, b1) HX_W2(2, b2) HX_W2(3, b3) HX_W2(4, b4)
#undef HX_W2
        }
        if (more) {
            __syncthreads();
            HX_STORE();
            __syncthreads();
        }
    }
#undef HX_LDA
#undef HX_LDB
#undef HX_STA
#undef HX_STB
#undef HX_LOAD
#undef HX_STORE
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int n = nbase + 80 * wn + 16 * j + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) Y[(size_t) m * HX_N + n] = acc[i][j][e];
            }
        }
#endif
}
typedef _Float16 pfg_fh2 __attribute__((ext_vector_type(2)));
struct PfgQ8Stage { uint32_t w0, w1; uint16_t d; };

__device__ __forceinline__ uint16_t pfg_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ uint4 pfg_q8_to_f16(const PfgQ8Stage& st) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const _Float16 dh = __builtin_bit_cast(_Float16, st.d);
    const pfg_fh2 d2 = pfg_fh2{dh, dh}, magic2 = pfg_fh2{(_Float16) -1152.0f, (_Float16) -1152.0f};
    const uint32_t c0 = st.w0 ^ 0x80808080u, c1 = st.w1 ^ 0x80808080u;
    const uint32_t p00 = __builtin_amdgcn_perm(c0, 0x64646464u, 0x01050004u);
    const uint32_t p01 = __builtin_amdgcn_perm(c0, 0x64646464u, 0x03070206u);
    const uint32_t p10 = __builtin_amdgcn_perm(c1, 0x64646464u, 0x01050004u);
    const uint32_t p11 = __builtin_amdgcn_perm(c1, 0x64646464u, 0x03070206u);
    const pfg_fh2 h0 = (__builtin_bit_cast(pfg_fh2, p00) + magic2) * d2;
    const pfg_fh2 h1 = (__builtin_bit_cast(pfg_fh2, p01) + magic2) * d2;
    const pfg_fh2 h2 = (__builtin_bit_cast(pfg_fh2, p10) + magic2) * d2;
    const pfg_fh2 h3 = (__builtin_bit_cast(pfg_fh2, p11) + magic2) * d2;
    return make_uint4(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                      __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
#else
    (void) st;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <int BM_T = 128, int BN = 128>
__global__ void __launch_bounds__(256) kernel_hcdown_q8_0(const uint16_t* __restrict__ X, int ldx,
                                                          const uint8_t* __restrict__ Wd, const uint16_t* __restrict__ Wi,
                                                          int nd, int ni, float* __restrict__ lo, float* __restrict__ inj,
                                                          int M, int K, uint16_t* __restrict__ lo16_out = nullptr) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(BM_T == 32 || BM_T == 64 || BM_T == 128, "hcdown_q8_0 BM_T");
    static_assert(BN == 64 || BN == 128, "hcdown_q8_0 BN");
    constexpr int WM = BM_T / 2, WN = BN / 4, TM = WM / 16, TN = WN / 16, PASSA = BM_T / 32, PASSB = BN / 32;
    constexpr int BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) uint16_t sA[BM_T][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    const int N = nd + ni;
    const size_t row_bytes = (size_t) (K / 32) * 34;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM_T - 1) / BM_T, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM_T, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int n = min(n0 + r, N - 1);
        if (n >= nd) return *reinterpret_cast<const uint4*>(Wi + (size_t) (n - nd) * K + k0 + 8 * sq);
        const uint8_t* blk = Wd + (size_t) n * row_bytes + (size_t) ((k0 >> 5) + (sq >> 2)) * 34;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * (sq & 3));
        __align__(16) uint16_t out8[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t w = q16[j];
            out8[2 * j] = pfg_f2bf((float) (int8_t) (w & 0xFFu) * d);
            out8[2 * j + 1] = pfg_f2bf((float) (int8_t) (w >> 8) * d);
        }
        return *reinterpret_cast<const uint4*>(out8);
    };
    uint4 ra[PASSA], rb[PASSB];
    auto load = [&](int k0) {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) ra[p] = ldA(k0, sr + 32 * p);
#pragma unroll
        for (int p = 0; p < PASSB; ++p) rb[p] = ldB(k0, sr + 32 * p);
    };
    auto store = [&]() {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) *reinterpret_cast<uint4*>(&sA[sr + 32 * p][8 * sq]) = ra[p];
#pragma unroll
        for (int p = 0; p < PASSB; ++p) *reinterpret_cast<uint4*>(&sB[sr + 32 * p][8 * sq]) = rb[p];
    };
    f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = WM * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            hb16 a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = bfrag(&sA[ar + 16 * i][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = bfrag(&sB[br + 16 * j][ks]);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + WM * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    if (n < nd) {
                        if (lo16_out) {
                            const float x = acc[i][j][e] * 0.25f;
                            lo16_out[(size_t) m * nd + n] = pfg_f2bf(x / (1.0f + __expf(-x)));
                        } else {
                            lo[(size_t) m * nd + n] = acc[i][j][e];
                        }
                    } else {
                        inj[(size_t) m * ni + (n - nd)] = acc[i][j][e];
                    }
                }
            }
        }
#endif
}

template <int BM_T = 128, int BN = 256, int WN = 64>
__global__ void __launch_bounds__(256) kernel_bk64_q8_0(const _Float16* __restrict__ X, const uint8_t* __restrict__ W_q8,
                                                        float* __restrict__ Y, int M, int N, int K, int ldy,
                                                        int accumulate, int ldx) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(BM_T == 32 || BM_T == 64 || BM_T == 128, "bk64_q8_0 BM_T");
    constexpr int WM = BM_T / 2, TM = WM / 16, TN = WN / 16, PASSA = BM_T / 32, PASSB = BN / 32, BK64 = 64, LDK64 = BK64 + 8;
    __shared__ __align__(16) _Float16 sA[BM_T][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    const size_t row_bytes = (size_t) (K / 32) * 34;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM_T - 1) / BM_T, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM_T, n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> PfgQ8Stage {
        const int n = min(n0 + r, N - 1);
        const uint8_t* blk = W_q8 + (size_t) n * row_bytes + (size_t) ((k0 >> 5) + (sq >> 2)) * 34;
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * (sq & 3));
        PfgQ8Stage st;
        st.d = *reinterpret_cast<const uint16_t*>(blk);
        st.w0 = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);
        st.w1 = (uint32_t) q16[2] | ((uint32_t) q16[3] << 16);
        return st;
    };
    uint4 ra[PASSA];
    PfgQ8Stage rb[PASSB];
    auto load = [&](int k0) {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) ra[p] = ldA(k0, sr + 32 * p);
#pragma unroll
        for (int p = 0; p < PASSB; ++p) rb[p] = ldB(k0, sr + 32 * p);
    };
    auto store = [&]() {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) *reinterpret_cast<uint4*>(&sA[sr + 32 * p][8 * sq]) = ra[p];
#pragma unroll
        for (int p = 0; p < PASSB; ++p) *reinterpret_cast<uint4*>(&sB[sr + 32 * p][8 * sq]) = pfg_q8_to_f16(rb[p]);
    };
    f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = WM * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            h16 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = frag(&sA[ar + 16 * i][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const h16 bj = frag(&sB[br + 16 * j][ks]);
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], bj, acc[i][j]);
            }
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + WM * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#endif
}
}  // namespace pfg

bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream) {
    if (!X || !Wd || !Wi || !lo || !inj || T < 16 || nd < 1 || ni < 0 || K % 64 != 0 || ldx < K || ldx % 8 != 0) return false;
    if (T > (1LL << 30) || K > (1LL << 30) || ldx > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    const int64_t N = nd + ni;
    const int64_t grid128 = ((T + pfg::BM - 1) / pfg::BM) * ((N + 127) / 128);
    if (K >= 64 && grid128 < 40) {
        hipStream_t s = static_cast<hipStream_t>(stream);
        const int64_t grid64 = ((T + 63) / 64) * ((N + 63) / 64);
        if (grid64 < 80) {
            const unsigned grid32 = (unsigned) (((T + 31) / 32) * ((N + 63) / 64));
            pfg::kernel_hcdown<32, 64>
                <<<grid32, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo, inj, (int) T, (int) K);
        } else {
            pfg::kernel_hcdown<64, 64>
                <<<(unsigned) grid64, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo, inj, (int) T, (int) K);
        }
    } else if (K >= 64) {
        pfg::kernel_hcdown<128, 128><<<(unsigned) grid128, 256, 0, static_cast<hipStream_t>(stream)>>>(
            X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo, inj, (int) T, (int) K);
    } else {
        return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_hcdown_q8_0(const uint16_t* X, int64_t ldx, const void* Wd_q8_0, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream,
                           uint16_t* lo16_out) {
    if (!X || !Wd_q8_0 || !Wi || (!lo && !lo16_out) || !inj || T < 16 || nd < 1 || ni < 0 || K % 64 != 0 || ldx < K || ldx % 8 != 0) return false;
    if ((reinterpret_cast<uintptr_t>(Wd_q8_0) & 1) != 0 || T > (1LL << 30) || K > (1LL << 30) || ldx > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    const int64_t N = nd + ni;
    const int64_t grid128 = ((T + pfg::BM - 1) / pfg::BM) * ((N + 127) / 128);
    if (K >= 64 && grid128 < 40) {
        hipStream_t s = static_cast<hipStream_t>(stream);
        const int64_t grid64 = ((T + 63) / 64) * ((N + 63) / 64);
        if (grid64 < 80) {
            const unsigned grid32 = (unsigned) (((T + 31) / 32) * ((N + 63) / 64));
            pfg::kernel_hcdown_q8_0<32, 64><<<grid32, 256, 0, s>>>(
                X, (int) ldx, static_cast<const uint8_t*>(Wd_q8_0), Wi, (int) nd, (int) ni, lo, inj, (int) T, (int) K, lo16_out);
        } else {
            pfg::kernel_hcdown_q8_0<64, 64><<<(unsigned) grid64, 256, 0, s>>>(
                X, (int) ldx, static_cast<const uint8_t*>(Wd_q8_0), Wi, (int) nd, (int) ni, lo, inj, (int) T, (int) K, lo16_out);
        }
    } else if (K >= 64) {
        pfg::kernel_hcdown_q8_0<128, 128><<<(unsigned) grid128, 256, 0, static_cast<hipStream_t>(stream)>>>(
            X, (int) ldx, static_cast<const uint8_t*>(Wd_q8_0), Wi, (int) nd, (int) ni, lo, inj, (int) T, (int) K, lo16_out);
    } else {
        return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_gemm_q8_0_ld(const uint16_t* X, int64_t ldx, const void* W_q8_0, float* Y, int64_t T,
                            int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
    if (!X || !W_q8_0 || !Y || T < 16 || N < 512 || K % 64 != 0 || K < 64) return false;
    if ((reinterpret_cast<uintptr_t>(W_q8_0) & 1) != 0 || (beta != 0.0f && beta != 1.0f)) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (ldx < K || ldx % 8 != 0 || ldx > (1LL << 30) || ldy < N || T > (1LL << 30) || N > (1LL << 30) || K > (1LL << 30))
        return false;
    if (!strata_wmma_gfx11_device()) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int acc = beta == 1.0f ? 1 : 0;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    const int64_t grid_def = mt * (N >= 1024 ? ((N + 255) / 256) : ((N + 127) / 128));
    const bool use_small_tile =
        (grid_def < 40) ||
        (T <= 2560 && (grid_def < 80 || (N == 2560 && T <= 1024) || (grid_def % 40 != 0 && grid_def < 160)));
    if (use_small_tile) {
        // Fill gfx1151's 40 CUs and avoid 1-block/CU wave tail loss at small/medium T.
        // kernel_bk64_q8_0<64, 128, 32> uses ~27 KB LDS (2 blocks/CU on gfx1151 vs 1 for <128, 256, 64>).
        const int64_t nt128 = (N + 127) / 128;
        const int64_t grid64 = ((T + 63) / 64) * nt128;
        if (grid64 >= 40) {
            pfg::kernel_bk64_q8_0<64, 128, 32><<<(unsigned) grid64, 256, 0, s>>>(
                (const _Float16*) X, (const uint8_t*) W_q8_0, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx);
        } else {
            const unsigned grid32 = (unsigned) (((T + 31) / 32) * nt128);
            pfg::kernel_bk64_q8_0<32, 128, 32><<<grid32, 256, 0, s>>>(
                (const _Float16*) X, (const uint8_t*) W_q8_0, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx);
        }
    } else if (N >= 1024) {
        pfg::kernel_bk64_q8_0<128, 256, 64><<<(unsigned) grid_def, 256, 0, s>>>(
            (const _Float16*) X, (const uint8_t*) W_q8_0, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx);
    } else {
        pfg::kernel_bk64_q8_0<128, 128, 32><<<(unsigned) grid_def, 256, 0, s>>>(
            (const _Float16*) X, (const uint8_t*) W_q8_0, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx);
    }
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_hcdown_exact_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                 int64_t K, void* stream) {
    if (!X || !W || !Y || T < 1 || N != pfg::HX_N || K != pfg::HX_K || ldx < K || ldx % 8 != 0 || ldx > (1LL << 30) ||
        T > (1LL << 30))
        return false;
    if (!strata_wmma_gfx11_device()) return false;
    const unsigned grid = (unsigned) (2 * ((T + pfg::HX_BM - 1) / pfg::HX_BM));
    pfg::kernel_hcd_exact<<<grid, pfg::HX_NT, 0, static_cast<hipStream_t>(stream)>>>(X, (int) ldx, W, Y, (int) T);
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream) {
    return strata_pf_gemm_f16_ld(X, K, W, K, Y, T, N, K, ldy, beta, stream);
}

bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
    if (!X || !W || !Y || T < 16 || N < 512 || K % pfg::BK != 0 || K < pfg::BK) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldx < K || ldw < K || ldx % 8 != 0 || ldw % 8 != 0 || ldx > (1LL << 30) || ldw > (1LL << 30)) return false;
    if (ldy < N || T > (1LL << 30) || N > (1LL << 30) || K > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int acc = beta == 1.0f ? 1 : 0;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    // STRATA_PF_BK64=0: the BK 32 kernel for the wide shapes too (the A/B; the same bits)
    static const bool bk64 = [] { const char* v = std::getenv("STRATA_PF_BK64"); return !v || v[0] != '0'; }();
    const int64_t grid_def = mt * (N >= 1024 ? ((N + 255) / 256) : ((N + 127) / 128));
    if (bk64 && K % 64 == 0 && (grid_def < 40 || (T <= 2560 && (grid_def < 80 || (N == 2560 && T <= 1024) || (grid_def % 40 != 0 && grid_def < 160))))) {
        const int64_t nt128 = (N + 127) / 128;
        const int64_t grid64 = ((T + 63) / 64) * nt128;
        if (grid64 >= 40) {
            pfg::kernel_bk64<64, 128, 32><<<(unsigned) grid64, 256, 0, s>>>(
                (const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
        } else {
            const unsigned grid32 = (unsigned) (((T + 31) / 32) * nt128);
            pfg::kernel_bk64<32, 128, 32><<<grid32, 256, 0, s>>>(
                (const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
        }
    } else if (N >= 1024 && bk64 && K % 64 == 0) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        pfg::kernel_bk64<128, 256, 64><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T,
                                                            (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
    } else if (N >= 1024) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        pfg::kernel<256, 64><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                  (int) ldy, acc, (int) ldx, (int) ldw);
    } else {
        const unsigned grid = (unsigned) (mt * ((N + 127) / 128));
        pfg::kernel<128, 32><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                  (int) ldy, acc, (int) ldx, (int) ldw);
    }
    return hipGetLastError() == hipSuccess;
}

namespace pfg_bf16 {
typedef __bf16 bf16_16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int BK64 = 64, LDK64 = BK64 + 8;
__device__ __forceinline__ bf16_16 frag(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(bf16_16, w);
}

template <int BN_T, int NW>
__global__ void __launch_bounds__(NW * 32) kernel_1m(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                      float* __restrict__ Y, int M, int N, int K, int ldy,
                                                      int accumulate, int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int NT = NW * 32, PASSB = (BN_T * 8) / NT;
    __shared__ __align__(16) uint16_t sA[16][LDK64];
    __shared__ __align__(16) uint16_t sB[BN_T][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int m0 = blockIdx.x * 16, n0 = blockIdx.y * BN_T;
    uint4 ra = {};
    uint4 rb[PASSB];
    auto load = [&](int k0) {
        if (tid < 128) {
            const int r = tid >> 3, sq = tid & 7;
            ra = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
        }
#pragma unroll
        for (int p = 0; p < PASSB; ++p) {
            const int idx = tid + p * NT, r = idx >> 3, sq = idx & 7;
            rb[p] = *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
        }
    };
    auto store = [&]() {
        if (tid < 128) *reinterpret_cast<uint4*>(&sA[tid >> 3][8 * (tid & 7)]) = ra;
#pragma unroll
        for (int p = 0; p < PASSB; ++p) {
            const int idx = tid + p * NT;
            *reinterpret_cast<uint4*>(&sB[idx >> 3][8 * (idx & 7)]) = rb[p];
        }
    };
    f8 acc = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int br = 16 * wave + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag(&sA[l16][ks]), frag(&sB[br][ks]), acc);
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    const int n = n0 + 16 * wave + l16;
    if (n < N) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 2 * e + hi;
            if (m < M) {
                float* y = Y + (size_t) m * ldy + n;
                *y = accumulate ? *y + acc[e] : acc[e];
            }
        }
    }
#endif
}

template <int BM_T, int BN_T, int WN_T>
__global__ void __launch_bounds__(256) kernel_2m(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                  float* __restrict__ Y, int M, int N, int K, int ldy,
                                                  int accumulate, int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int WM = BM_T / 2, TM = WM / 16, TN = WN_T / 16, PASSA = BM_T / 32, PASSB = BN_T / 32;
    __shared__ __align__(16) uint16_t sA[BM_T][LDK64];
    __shared__ __align__(16) uint16_t sB[BN_T][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int m0 = blockIdx.x * BM_T, n0 = blockIdx.y * BN_T;
    const int sr = tid >> 3, sq = tid & 7;
    uint4 ra[PASSA], rb[PASSB];
    auto load = [&](int k0) {
#pragma unroll
        for (int p = 0; p < PASSA; ++p)
            ra[p] = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + sr + 32 * p, M - 1) * ldx + k0 + 8 * sq);
#pragma unroll
        for (int p = 0; p < PASSB; ++p)
            rb[p] = *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + sr + 32 * p, N - 1) * ldw + k0 + 8 * sq);
    };
    auto store = [&]() {
#pragma unroll
        for (int p = 0; p < PASSA; ++p) *reinterpret_cast<uint4*>(&sA[sr + 32 * p][8 * sq]) = ra[p];
#pragma unroll
        for (int p = 0; p < PASSB; ++p) *reinterpret_cast<uint4*>(&sB[sr + 32 * p][8 * sq]) = rb[p];
    };
    f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = WM * wm + l16, br = WN_T * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            bf16_16 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = frag(&sA[ar + 16 * i][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const bf16_16 bj = frag(&sB[br + 16 * j][ks]);
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], bj, acc[i][j]);
            }
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN_T * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + WM * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
#endif
}

__global__ void __launch_bounds__(192) kernel_pair_48(const uint16_t* __restrict__ X, const uint16_t* __restrict__ Wa,
                                                      const uint16_t* __restrict__ Wb, float* __restrict__ Y,
                                                      int M, int K, int ldy, int ldx) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ __align__(16) uint16_t sA[16][LDK64];
    __shared__ __align__(16) uint16_t sB[96][LDK64];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int m0 = blockIdx.x * 16;
    uint4 ra = {}, rb[4];
    auto load = [&](int k0) {
        if (tid < 128) {
            const int r = tid >> 3, sq = tid & 7;
            ra = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 192, r = idx >> 3, sq = idx & 7;
            const uint16_t* wp = r < 48 ? (Wa + (size_t) r * K) : (Wb + (size_t) (r - 48) * K);
            rb[p] = *reinterpret_cast<const uint4*>(wp + k0 + 8 * sq);
        }
    };
    auto store = [&]() {
        if (tid < 128) *reinterpret_cast<uint4*>(&sA[tid >> 3][8 * (tid & 7)]) = ra;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 192;
            *reinterpret_cast<uint4*>(&sB[idx >> 3][8 * (idx & 7)]) = rb[p];
        }
    };
    f8 acc = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int br = 16 * wave + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(frag(&sA[l16][ks]), frag(&sB[br][ks]), acc);
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    const int n = 16 * wave + l16;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int m = m0 + 2 * e + hi;
        if (m < M) Y[(size_t) m * ldy + n] = acc[e];
    }
#endif
}
}  // namespace pfg_bf16

bool strata_pf_gemm_bf16_smalln(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T,
                                 int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
    if (!X || !W || !Y || T < 16 || N < 1 || N > 512 || K < 64 || K % 64 != 0) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (ldx < K || ldx % 8 != 0 || ldy < N || T > (1LL << 30) || N > (1LL << 30) || K > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int acc = beta == 1.0f ? 1 : 0;
    if (N <= 64) {
        pfg_bf16::kernel_1m<64, 4><<<dim3((unsigned) ((T + 15) / 16), 1), 128, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) K);
    } else if (N <= 128 && T < 1024) {
        pfg_bf16::kernel_1m<128, 8><<<dim3((unsigned) ((T + 15) / 16), 1), 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) K);
    } else if (T < 1024) {
        pfg_bf16::kernel_2m<32, 128, 32><<<dim3((unsigned) ((T + 31) / 32), (unsigned) ((N + 127) / 128)), 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) K);
    } else {
        pfg_bf16::kernel_2m<64, 128, 32><<<dim3((unsigned) ((T + 63) / 64), (unsigned) ((N + 127) / 128)), 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) K);
    }
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_gemm_bf16_pair48(const uint16_t* X, int64_t ldx, const uint16_t* Wa, const uint16_t* Wb, float* Y,
                                 int64_t T, int64_t K, int64_t ldy, void* stream) {
    if (!X || !Wa || !Wb || !Y || T < 16 || K < 64 || K % 64 != 0 || ldy < 96) return false;
    if (ldx <= 0) ldx = K;
    if (ldx < K || ldx % 8 != 0 || T > (1LL << 30) || K > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    pfg_bf16::kernel_pair_48<<<(unsigned) ((T + 15) / 16), 192, 0, static_cast<hipStream_t>(stream)>>>(
        X, Wa, Wb, Y, (int) T, (int) K, (int) ldy, (int) ldx);
    return hipGetLastError() == hipSuccess;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
typedef int q8_nw_i4 __attribute__((ext_vector_type(4)));
typedef int q8_nw_i8 __attribute__((ext_vector_type(8)));
typedef q8_nw_i4 q8_nw_ab;
__device__ __forceinline__ q8_nw_ab q8_nw_v(uint4 v) { return q8_nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
__device__ __forceinline__ q8_nw_i8 q8_nw_wmma(q8_nw_ab a, q8_nw_ab b, q8_nw_i8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#endif
constexpr int Q8_MAGIC = 0x4B400000;
constexpr float Q8_MAGICF = 12582912.0f;

__device__ __forceinline__ float cvt_x16_to_f32(uint16_t v, bool is_f16) {
    return is_f16 ? __half2float(__ushort_as_half(v)) : __uint_as_float((uint32_t) v << 16);
}

__global__ void __launch_bounds__(128) gemm_wmma_q8_0_64x64_4w(
    const void* __restrict__ X, bool x_is_f16, int64_t ldx,
    const void* __restrict__ W_q8_0, float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int m_tile = blockIdx.y * 64;
    const int n_tile = blockIdx.x * 64;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;   // 0..127
    const int wave_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int lane_lo = lane & 15; // 0..15
    const int lane_hi = lane >> 4; // 0 or 1

    v8fp32 acc[4] = {{0}, {0}, {0}, {0}};

    alignas(16) __shared__ float s_dw[2][64];
    alignas(16) __shared__ uint4 s_wk0[2][64];
    alignas(16) __shared__ uint4 s_wk1[2][64];
    alignas(16) __shared__ float s_dx[4][16];

    const size_t row_stride = (size_t) (K / 32) * 34;
    const int row_in_tile = tid >> 1;
    const int actual_n = n_tile + row_in_tile;

    auto load_w = [&](int buf, int k_tile) {
        if ((tid & 1) == 0) {
            float dw = 0.0f;
            uint4 wk0 = make_uint4(0, 0, 0, 0);
            if (actual_n < N && k_tile < K) {
                const uint8_t* ptr = reinterpret_cast<const uint8_t*>(W_q8_0) + (size_t) actual_n * row_stride + (size_t) (k_tile / 32) * 34;
                uint16_t d_raw = *reinterpret_cast<const uint16_t*>(ptr);
                dw = __half2float(__ushort_as_half(d_raw));
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr + 2);
                wk0.x = (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
                wk0.y = (uint32_t) p16[2] | ((uint32_t) p16[3] << 16);
                wk0.z = (uint32_t) p16[4] | ((uint32_t) p16[5] << 16);
                wk0.w = (uint32_t) p16[6] | ((uint32_t) p16[7] << 16);
            }
            s_dw[buf][row_in_tile] = dw;
            s_wk0[buf][row_in_tile] = wk0;
        } else {
            uint4 wk1 = make_uint4(0, 0, 0, 0);
            if (actual_n < N && k_tile < K) {
                const uint8_t* ptr = reinterpret_cast<const uint8_t*>(W_q8_0) + (size_t) actual_n * row_stride + (size_t) (k_tile / 32) * 34;
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr + 18);
                wk1.x = (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
                wk1.y = (uint32_t) p16[2] | ((uint32_t) p16[3] << 16);
                wk1.z = (uint32_t) p16[4] | ((uint32_t) p16[5] << 16);
                wk1.w = (uint32_t) p16[6] | ((uint32_t) p16[7] << 16);
            }
            s_wk1[buf][row_in_tile] = wk1;
        }
    };

    load_w(0, 0);
    __syncthreads();
    int cur_buf = 0;

    for (int k_tile = 0; k_tile < K; k_tile += 32) {
        const int next_buf = 1 - cur_buf;
        const int k_next = k_tile + 32;
        if (k_next < K) load_w(next_buf, k_next);

        const int m_row = m_tile + wave_id * 16 + lane_lo;
        const int k_off = k_tile + lane_hi * 16;
        float vals[16];
        float amax = 0.0f;
        if (m_row < T && k_off < K) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(X) + (size_t) m_row * ldx + k_off;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float v = cvt_x16_to_f32(p[i], x_is_f16);
                vals[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = 0.0f;
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        const float dx = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (lane_hi == 0) s_dx[wave_id][lane_lo] = dx;

        alignas(16) int8_t q_bytes[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_bytes[i] = (int8_t) __float2int_rn(vals[i] * inv);
        }
        uint4 q_frag;
        __builtin_memcpy(&q_frag, q_bytes, sizeof(uint4));

        const q8_nw_ab a0 = {
            __shfl_sync(0xffffffffu, (int) q_frag.x, lane_lo),
            __shfl_sync(0xffffffffu, (int) q_frag.y, lane_lo),
            __shfl_sync(0xffffffffu, (int) q_frag.z, lane_lo),
            __shfl_sync(0xffffffffu, (int) q_frag.w, lane_lo)
        };
        const q8_nw_ab a1 = {
            __shfl_sync(0xffffffffu, (int) q_frag.x, lane_lo + 16),
            __shfl_sync(0xffffffffu, (int) q_frag.y, lane_lo + 16),
            __shfl_sync(0xffffffffu, (int) q_frag.z, lane_lo + 16),
            __shfl_sync(0xffffffffu, (int) q_frag.w, lane_lo + 16)
        };

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const q8_nw_ab b0 = q8_nw_v(s_wk0[cur_buf][sub * 16 + lane_lo]);
            const q8_nw_ab b1 = q8_nw_v(s_wk1[cur_buf][sub * 16 + lane_lo]);
            const q8_nw_i8 m = q8_nw_i8{Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC};
            const q8_nw_i8 d0 = q8_nw_wmma(a0, b0, m);
            const q8_nw_i8 d1 = q8_nw_wmma(a1, b1, d0);
            const float dw = s_dw[cur_buf][sub * 16 + lane_lo];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dx_row = s_dx[wave_id][2 * i + lane_hi];
                const float dot = __builtin_bit_cast(float, d1[i]) - Q8_MAGICF;
                acc[sub][i] = fmaf(dx_row * dw, dot, acc[sub][i]);
            }
        }
        __syncthreads();
        cur_buf = next_buf;
    }

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int out_n = n_tile + sub * 16 + lane_lo;
        if (out_n < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_m = m_tile + wave_id * 16 + 2 * i + lane_hi;
                if (out_m < T) {
                    Y[(size_t) out_m * ldy + out_n] = acc[sub][i];
                }
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(32) gemm_wmma_q8_0_16x64_1w(
    const void* __restrict__ X, bool x_is_f16, int64_t ldx,
    const void* __restrict__ W_q8_0, float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int n_tile = blockIdx.x * 64;
    if (n_tile >= N) return;

    const int tid = threadIdx.x;   // 0..31
    const int lane_lo = tid & 15; // 0..15
    const int lane_hi = tid >> 4; // 0 or 1

    v8fp32 acc[4] = {{0}, {0}, {0}, {0}};

    alignas(16) __shared__ float s_dw[64];
    alignas(16) __shared__ uint4 s_wk0[64];
    alignas(16) __shared__ uint4 s_wk1[64];
    alignas(16) __shared__ float s_dx[16];

    const size_t row_stride = (size_t) (K / 32) * 34;

    for (int k_tile = 0; k_tile < K; k_tile += 32) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int row_in_tile = tid + step * 32;
            const int actual_n = n_tile + row_in_tile;
            float dw = 0.0f;
            uint4 wk0 = make_uint4(0, 0, 0, 0), wk1 = make_uint4(0, 0, 0, 0);
            if (actual_n < N && k_tile < K) {
                const uint8_t* ptr = reinterpret_cast<const uint8_t*>(W_q8_0) + (size_t) actual_n * row_stride + (size_t) (k_tile / 32) * 34;
                uint16_t d_raw = *reinterpret_cast<const uint16_t*>(ptr);
                dw = __half2float(__ushort_as_half(d_raw));
                const uint16_t* p16_0 = reinterpret_cast<const uint16_t*>(ptr + 2);
                wk0.x = (uint32_t) p16_0[0] | ((uint32_t) p16_0[1] << 16);
                wk0.y = (uint32_t) p16_0[2] | ((uint32_t) p16_0[3] << 16);
                wk0.z = (uint32_t) p16_0[4] | ((uint32_t) p16_0[5] << 16);
                wk0.w = (uint32_t) p16_0[6] | ((uint32_t) p16_0[7] << 16);
                const uint16_t* p16_1 = reinterpret_cast<const uint16_t*>(ptr + 18);
                wk1.x = (uint32_t) p16_1[0] | ((uint32_t) p16_1[1] << 16);
                wk1.y = (uint32_t) p16_1[2] | ((uint32_t) p16_1[3] << 16);
                wk1.z = (uint32_t) p16_1[4] | ((uint32_t) p16_1[5] << 16);
                wk1.w = (uint32_t) p16_1[6] | ((uint32_t) p16_1[7] << 16);
            }
            s_dw[row_in_tile] = dw;
            s_wk0[row_in_tile] = wk0;
            s_wk1[row_in_tile] = wk1;
        }

        const int m_row = lane_lo;
        const int k_off = k_tile + lane_hi * 16;
        float vals[16];
        float amax = 0.0f;
        if (m_row < T && k_off < K) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(X) + (size_t) m_row * ldx + k_off;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float v = cvt_x16_to_f32(p[i], x_is_f16);
                vals[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = 0.0f;
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        const float dx = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        if (lane_hi == 0) s_dx[lane_lo] = dx;

        alignas(16) int8_t q_bytes[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_bytes[i] = (int8_t) __float2int_rn(vals[i] * inv);
        }
        uint4 q_frag;
        __builtin_memcpy(&q_frag, q_bytes, sizeof(uint4));

        const q8_nw_ab a0 = {
            __shfl_sync(0xffffffffu, (int) q_frag.x, lane_lo),
            __shfl_sync(0xffffffffu, (int) q_frag.y, lane_lo),
            __shfl_sync(0xffffffffu, (int) q_frag.z, lane_lo),
            __shfl_sync(0xffffffffu, (int) q_frag.w, lane_lo)
        };
        const q8_nw_ab a1 = {
            __shfl_sync(0xffffffffu, (int) q_frag.x, lane_lo + 16),
            __shfl_sync(0xffffffffu, (int) q_frag.y, lane_lo + 16),
            __shfl_sync(0xffffffffu, (int) q_frag.z, lane_lo + 16),
            __shfl_sync(0xffffffffu, (int) q_frag.w, lane_lo + 16)
        };

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const q8_nw_ab b0 = q8_nw_v(s_wk0[sub * 16 + lane_lo]);
            const q8_nw_ab b1 = q8_nw_v(s_wk1[sub * 16 + lane_lo]);
            const q8_nw_i8 m = q8_nw_i8{Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC, Q8_MAGIC};
            const q8_nw_i8 d0 = q8_nw_wmma(a0, b0, m);
            const q8_nw_i8 d1 = q8_nw_wmma(a1, b1, d0);
            const float dw = s_dw[sub * 16 + lane_lo];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dx_row = s_dx[2 * i + lane_hi];
                const float dot = __builtin_bit_cast(float, d1[i]) - Q8_MAGICF;
                acc[sub][i] = fmaf(dx_row * dw, dot, acc[sub][i]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int out_n = n_tile + sub * 16 + lane_lo;
        if (out_n < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_m = 2 * i + lane_hi;
                if (out_m < T) {
                    Y[(size_t) out_m * ldy + out_n] = acc[sub][i];
                }
            }
        }
    }
#endif
}

bool strata_wmma_gemm_q8_0(const void* X, bool x_is_f16, int64_t ldx,
                           const void* W_q8_0, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy,
                           void* stream) {
    if (!X || !W_q8_0 || !Y || T <= 0 || N <= 0 || K <= 0 || K % 32 != 0 || N % 16 != 0) return false;
    if (!strata_wmma_gfx11_device()) return false;
    static const int64_t q8_min_t = [] {
        const char* v = std::getenv("STRATA_PF_GEMM_Q8_MIN_T");
        return v && v[0] != '\0' ? (int64_t) std::atoll(v) : (int64_t) 16;
    }();
    if (T < q8_min_t) return false;
    if (ldy <= 0) ldy = N;
    if (ldx < K) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T >= 16) {
        dim3 block(128);
        dim3 grid((uint32_t)((N + 63) / 64), (uint32_t)((T + 63) / 64), 1);
        gemm_wmma_q8_0_64x64_4w<<<grid, block, 0, s>>>(X, x_is_f16, ldx, W_q8_0, Y, T, N, K, ldy);
    } else {
        dim3 block(32);
        dim3 grid((uint32_t)((N + 63) / 64), 1, 1);
        gemm_wmma_q8_0_16x64_1w<<<grid, block, 0, s>>>(X, x_is_f16, ldx, W_q8_0, Y, T, N, K, ldy);
    }
    return hipGetLastError() == hipSuccess;
}

#else
// Non-HIP / Non-GFX11 compilation fallback
bool strata_pf_gemm_f16(const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t, float, void*) {
    return false;
}
bool strata_pf_gemm_f16_ld(const uint16_t*, int64_t, const uint16_t*, int64_t, float*, int64_t, int64_t, int64_t,
                           int64_t, float, void*) {
    return false;
}
bool strata_pf_hcdown_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, float*, float*,
                           int64_t, int64_t, void*) {
    return false;
}
bool strata_pf_hcdown_exact_bf16(const uint16_t*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t, void*) {
    return false;
}
bool strata_pf_hcdown_q8_0(const uint16_t*, int64_t, const void*, const uint16_t*, int64_t, int64_t, float*, float*,
                           int64_t, int64_t, void*, uint16_t*) {
    return false;
}
bool strata_pf_gemm_q8_0_ld(const uint16_t*, int64_t, const void*, float*, int64_t, int64_t, int64_t, int64_t, float, void*) {
    return false;
}
bool strata_wmma_gemm_f16(const uint16_t*, const uint16_t*, float*,
                          int64_t, int64_t, int64_t, int64_t, float,
                          void*) {
    return false;
}

bool strata_wmma_gemm_bf16(const uint16_t*, const uint16_t*, float*,
                           int64_t, int64_t, int64_t, int64_t, float,
                           void*) {
    return false;
}

bool strata_wmma_gemm_q8_0(const void*, bool, int64_t, const void*, float*,
                           int64_t, int64_t, int64_t, int64_t, void*) {
    return false;
}
bool strata_pf_gemm_bf16_smalln(const uint16_t*, int64_t, const uint16_t*, float*, int64_t,
                                 int64_t, int64_t, int64_t, float, void*) {
    return false;
}
bool strata_pf_gemm_bf16_pair48(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, float*,
                                 int64_t, int64_t, int64_t, void*) {
    return false;
}
#endif

