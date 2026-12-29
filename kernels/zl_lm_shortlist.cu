// A05.1 — Lossless 2-Stage Exact Cauchy-Schwarz lm_head Shortlist on sm_120a
// Zero host sync, CUDA-Graph safe, 100.0000% mathematically lossless greedy & min_p!
//
// Pipeline (4 launches on same stream, zero extra logits buffer):
//   0) lm_xnorm_init_kernel:       x_norm[b] = ||x[b]||_2, surv_cnt[b] = 0
//   1) lm_stage1_nvfp4_kernel:     453 MB NVFP4 scan (0-bank-conflict s_x for B=1) -> logits_out[b, i], block argmax
//   2a) lm_exact_lbest_kernel:     global idx_max[b], exact FP8 L_best = z_exact(idx_max), thresh[b], need_fb[b]
//   2b) lm_filter_survivors_kernel: vectorized scan U_i = z_q[i] + err_norm[i]*x_norm[b] >= thresh[b]
//   3) lm_stage2_sparse_or_fallback_fp8_kernel: 340-CTA persistent kernel (cached sparse rewrite
//      if surv_cnt <= K_CAP, else streaming full exact FP8 fallback; eliminates 1 launch & idle CTAs)

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int LM_K = 3072;
constexpr int LM_MAX_B = 32;
constexpr int LM_MAX_V = 262144;
constexpr int LM_K_CAP = 8192;
constexpr int LM_ROWS_PER_CTA = 64;
constexpr int LM_MAX_BLKS = LM_MAX_V / 32; // 8192 (supports TC 32 rows/CTA and scalar 64 rows/CTA)

struct ShortlistScratch {
    float* x_norm = nullptr;       // [8]
    float* blk_max_v = nullptr;    // [8 * 4096]
    int32_t* blk_max_i = nullptr;  // [8 * 4096]
    int32_t* idx_max = nullptr;    // [8]
    float* thresh = nullptr;       // [8]
    int32_t* need_fb = nullptr;    // [8]
    int32_t* surv_cnt = nullptr;   // [8]
    int32_t* surv_ids = nullptr;   // [8 * 8192]
};

ShortlistScratch& lm_shortlist_scratch_ensure() {
    static ShortlistScratch sc;
    if (sc.x_norm == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.x_norm));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.blk_max_v));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.blk_max_i));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.idx_max));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.thresh));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.need_fb));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.surv_cnt));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.surv_ids));
        auto chk = [](cudaError_t e, const char* msg) {
            ZL_CHECK((e == cudaSuccess), "lm_shortlist_scratch_ensure ");
        };
        chk(cudaMalloc(&sc.x_norm, LM_MAX_B * sizeof(float)), "x_norm");
        chk(cudaMalloc(&sc.blk_max_v, LM_MAX_B * LM_MAX_BLKS * sizeof(float)), "blk_max_v");
        chk(cudaMalloc(&sc.blk_max_i, LM_MAX_B * LM_MAX_BLKS * sizeof(int32_t)), "blk_max_i");
        chk(cudaMalloc(&sc.idx_max, LM_MAX_B * sizeof(int32_t)), "idx_max");
        chk(cudaMalloc(&sc.thresh, LM_MAX_B * sizeof(float)), "thresh");
        chk(cudaMalloc(&sc.need_fb, LM_MAX_B * sizeof(int32_t)), "need_fb");
        chk(cudaMalloc(&sc.surv_cnt, LM_MAX_B * sizeof(int32_t)), "surv_cnt");
        chk(cudaMalloc(&sc.surv_ids, LM_MAX_B * LM_K_CAP * sizeof(int32_t)), "surv_ids");
    }
    return sc;
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

template <int STREAM_L2>
__device__ __forceinline__ float fp8_dot_row_warp(
    const __nv_bfloat16* __restrict__ x_row,
    const uint8_t* __restrict__ w_fp8_row,
    float row_scale,
    int lane
) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8_row);
    float acc = 0.0f;
    // LM_K = 3072 -> 192 uint4s = 6 uint4s per lane across 32 lanes
    #pragma unroll
    for (int it = 0; it < 6; ++it) {
        int k16 = it * 32 + lane;
        uint4 w4 = STREAM_L2 ? ld_cs_u4(w_u4 + k16) : w_u4[k16];
        const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
        int k_off = k16 << 4;
        const uint4 x4a = *reinterpret_cast<const uint4*>(x_row + k_off);
        const uint4 x4b = *reinterpret_cast<const uint4*>(x_row + k_off + 8);
        const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&x4a);
        const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&x4b);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t w32 = ws[i];
            __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 & 0xFFFFu), __NV_E4M3);
            __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 >> 16), __NV_E4M3);
            float2 wf0 = __half22float2(*reinterpret_cast<__half2*>(&hr0));
            float2 wf1 = __half22float2(*reinterpret_cast<__half2*>(&hr1));
            float2 xf0 = __bfloat1622float2(x2a[i * 2 + 0]);
            float2 xf1 = __bfloat1622float2(x2a[i * 2 + 1]);
            acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc))));
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t w32 = ws[2 + i];
            __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 & 0xFFFFu), __NV_E4M3);
            __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 >> 16), __NV_E4M3);
            float2 wf0 = __half22float2(*reinterpret_cast<__half2*>(&hr0));
            float2 wf1 = __half22float2(*reinterpret_cast<__half2*>(&hr1));
            float2 xf0 = __bfloat1622float2(x2b[i * 2 + 0]);
            float2 xf1 = __bfloat1622float2(x2b[i * 2 + 1]);
            acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc))));
        }
    }
    return warp_sum_f(acc) * row_scale;
}

// Kernel 0: exact FP32 ||x[b]||_2 and zero surv_cnt[b]
template <bool USE_PDL = false>
__global__ void lm_xnorm_init_kernel(
    const __nv_bfloat16* __restrict__ x, // [B, 3072]
    float* __restrict__ x_norm,          // [B]
    int32_t* __restrict__ surv_cnt       // [B]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256
    zl::dev::pdl_wait<USE_PDL>();
    const __nv_bfloat16* xr = x + (int64_t)b * LM_K;
    float s = 0.0f;
    for (int k = tid; k < LM_K; k += 256) {
        float v = __bfloat162float(xr[k]);
        s = fmaf(v, v, s);
    }
    s = warp_sum_f(s);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
        x_norm[b] = sqrtf(tot);
        surv_cnt[b] = 0;
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

// Kernel 1: NVFP4 Stage-1 GEMV (B=1 uses bank-conflict-free SMEM float s_x[96][33] = 12.7 KB!)
template <int B_SZ, int STREAM_L2, bool USE_PDL = false>
__global__ void lm_stage1_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,        // [B, 3072]
    const uint8_t* __restrict__ nv_pay,         // [V, 1536]
    const uint8_t* __restrict__ nv_sc,          // [V, 192] fp8
    const float* __restrict__ nv_gs,            // [1]
    float* __restrict__ logits_out,             // [B, V] fp32
    float* __restrict__ blk_max_v,              // [B, N_BLK]
    int32_t* __restrict__ blk_max_i,            // [B, N_BLK]
    int V,
    int n_blk
) {
    int tid = threadIdx.x; // 256 threads = 8 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * LM_ROWS_PER_CTA;
    zl::dev::pdl_wait<USE_PDL>();
    float gs = *nv_gs;

    __shared__ float s_x_b1[96][33]; // +1 pad => 0 bank conflicts for stride-33 lane access!
    if constexpr (B_SZ == 1) {
        for (int idx = tid; idx < LM_K; idx += 256) {
            s_x_b1[idx >> 5][idx & 31] = __bfloat162float(x[idx]);
        }
        __syncthreads();
    }

    float best_v[B_SZ];
    int32_t best_i[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) { best_v[b] = -1e30f; best_i[b] = 0; }

    #pragma unroll 2
    for (int pass = 0; pass < (LM_ROWS_PER_CTA / 8); ++pass) {
        int row = row_base + pass * 8 + warp_id;
        if (row < V) {
            const uint4* w_row = reinterpret_cast<const uint4*>(nv_pay + (int64_t)row * (LM_K >> 1));
            const uint16_t* s_row = reinterpret_cast<const uint16_t*>(nv_sc + (int64_t)row * (LM_K >> 4));
            float acc[B_SZ];
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

            // LM_K / 32 = 96 -> exact 3 iterations per lane!
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                int k32 = it * 32 + lane;
                uint4 w4 = STREAM_L2 ? ld_cs_u4(w_row + k32) : w_row[k32];
                uint16_t sc2 = s_row[k32];
                __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)sc2, __NV_E4M3);
                float2 scf = __half22float2(*reinterpret_cast<__half2*>(&sh));
                const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};

                if constexpr (B_SZ == 1) {
                    const float* sx = s_x_b1[k32];
                    float a0 = 0.0f, a1 = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        uint32_t w32 = ws[i];
                        #pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
                            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
                            float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                            int o = i * 8 + bb * 2;
                            a0 = fmaf(f2.x, sx[o], fmaf(f2.y, sx[o + 1], a0));
                        }
                    }
                    #pragma unroll
                    for (int i = 2; i < 4; ++i) {
                        uint32_t w32 = ws[i];
                        #pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
                            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
                            float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                            int o = i * 8 + bb * 2;
                            a1 = fmaf(f2.x, sx[o], fmaf(f2.y, sx[o + 1], a1));
                        }
                    }
                    acc[0] = fmaf(a0, scf.x, fmaf(a1, scf.y, acc[0]));
                } else {
                    float wf[32];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t w32 = ws[i];
                        float s_cur = (i < 2) ? scf.x : scf.y;
                        #pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
                            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
                            float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                            wf[i * 8 + bb * 2 + 0] = f2.x * s_cur;
                            wf[i * 8 + bb * 2 + 1] = f2.y * s_cur;
                        }
                    }
                    int k_off = k32 << 5;
                    #pragma unroll
                    for (int b = 0; b < B_SZ; ++b) {
                        const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)b * LM_K + k_off);
                        float a = acc[b];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            uint4 x4 = xp[q];
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float2 xf = __bfloat1622float2(x2[i]);
                                a = fmaf(wf[q * 8 + i * 2 + 0], xf.x, fmaf(wf[q * 8 + i * 2 + 1], xf.y, a));
                            }
                        }
                        acc[b] = a;
                    }
                }
            }

            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) acc[b] = warp_sum_f(acc[b]);
            if (lane == 0) {
                #pragma unroll
                for (int b = 0; b < B_SZ; ++b) {
                    float z = acc[b] * gs;
                    logits_out[(int64_t)b * V + row] = z;
                    if (z > best_v[b] || (z == best_v[b] && row < best_i[b])) {
                        best_v[b] = z;
                        best_i[b] = row;
                    }
                }
            }
        }
    }

    __shared__ float s_bv[B_SZ][8];
    __shared__ int32_t s_bi[B_SZ][8];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            s_bv[b][warp_id] = best_v[b];
            s_bi[b][warp_id] = best_i[b];
        }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            float bv = s_bv[b][0];
            int32_t bi = s_bi[b][0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                float ov = s_bv[b][w];
                int32_t oi = s_bi[b][w];
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            blk_max_v[(int64_t)b * n_blk + blockIdx.x] = bv;
            blk_max_i[(int64_t)b * n_blk + blockIdx.x] = bi;
        }
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

// Kernel 2a: Reduce block argmax -> exact FP8 L_best = z_exact(idx_max) -> thresh & fallback flag
template <bool USE_PDL = false>
__global__ void lm_exact_lbest_kernel(
    const __nv_bfloat16* __restrict__ x,      // [B, 3072]
    const uint8_t* __restrict__ fp8_w,        // [V, 3072]
    const float* __restrict__ fp8_rs,         // [V]
    const float* __restrict__ blk_max_v,      // [B, n_blk]
    const int32_t* __restrict__ blk_max_i,    // [B, n_blk]
    const float* __restrict__ temp_ptr,       // [B]
    const float* __restrict__ min_p_ptr,      // [B]
    int32_t* __restrict__ idx_max_out,        // [B]
    float* __restrict__ thresh_out,           // [B]
    int32_t* __restrict__ need_fb_out,        // [B]
    int n_blk,
    int force_fallback
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256
    int warp_id = tid >> 5;
    int lane = tid & 31;
    zl::dev::pdl_wait<USE_PDL>();

    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < n_blk; i += 256) {
        float v = blk_max_v[(int64_t)b * n_blk + i];
        int32_t idx = blk_max_i[(int64_t)b * n_blk + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp_id] = bv; s_i[warp_id] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_v[0];
        int32_t gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        idx_max_out[b] = gi;
        s_i[0] = gi;
    }
    __syncthreads();

    if (warp_id == 0) {
        int gi = s_i[0];
        float l_best = fp8_dot_row_warp<0>(x + (int64_t)b * LM_K, fp8_w + (int64_t)gi * LM_K, fp8_rs[gi], lane);
        if (lane == 0) {
            float t = temp_ptr[b];
            float mp = min_p_ptr[b];
            float margin = 2e-3f * fmaxf(1.0f, t);
            if (force_fallback) {
                need_fb_out[b] = 1;
                thresh_out[b] = -1e30f;
            } else if (t <= 0.0f) {
                need_fb_out[b] = 0;
                thresh_out[b] = l_best - margin;
            } else if (mp <= 0.0f) {
                need_fb_out[b] = 1;
                thresh_out[b] = -1e30f;
            } else {
                need_fb_out[b] = 0;
                thresh_out[b] = l_best + t * logf(mp) - margin;
            }
        }
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

// Kernel 2b: Parallel vectorized Cauchy-Schwarz filter (U_i = z_q[i] + err_norm[i] * x_norm[b] >= thresh[b])
template <bool USE_PDL = false>
__global__ void lm_filter_survivors_kernel(
    const float* __restrict__ logits_in,      // [B, V]
    const __half* __restrict__ err_norm,      // [V]
    const float* __restrict__ x_norm_ptr,     // [B]
    const int32_t* __restrict__ idx_max_ptr,  // [B]
    const float* __restrict__ thresh_ptr,     // [B]
    const int32_t* __restrict__ need_fb_ptr,  // [B]
    int32_t* __restrict__ surv_cnt,           // [B]
    int32_t* __restrict__ surv_ids,           // [B, K_CAP]
    int V,
    int disable_err_bound
) {
    int b = blockIdx.y;
    zl::dev::pdl_wait<USE_PDL>();
    if (need_fb_ptr[b] != 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) surv_cnt[b] = LM_K_CAP + 1;
    } else {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int i4 = blockIdx.x * 256 + tid;
    int N4 = V >> 2;
    float xn = x_norm_ptr[b];
    float thr = thresh_ptr[b];
    int imax = idx_max_ptr[b];

    bool valid4 = (i4 < N4);
    float4 z4;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    if (valid4) {
        z4 = *reinterpret_cast<const float4*>(logits_in + (int64_t)b * V + (i4 << 2));
        if (!disable_err_bound) {
            const __half2* ep = reinterpret_cast<const __half2*>(err_norm + (i4 << 2));
            float2 ef0 = __half22float2(ep[0]);
            float2 ef1 = __half22float2(ep[1]);
            e0 = ef0.x; e1 = ef0.y; e2 = ef1.x; e3 = ef1.y;
        }
    }
    float zv[4] = {valid4 ? z4.x : -1e30f, valid4 ? z4.y : -1e30f, valid4 ? z4.z : -1e30f, valid4 ? z4.w : -1e30f};
    float ev[4] = {e0, e1, e2, e3};

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int idx = (i4 << 2) + q;
        float u = fmaf(ev[q], xn, zv[q]);
        bool keep = valid4 && ((u >= thr) || (idx == imax));
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        int wcnt = __popc(mask);
        uint32_t base = 0u;
        if (lane == 0 && wcnt > 0) base = (uint32_t)atomicAdd(&surv_cnt[b], wcnt);
        base = __shfl_sync(0xffffffffu, base, 0);
        if (keep) {
            uint32_t pos = base + (uint32_t)__popc(mask & ((1u << lane) - 1u));
            if (pos < (uint32_t)LM_K_CAP) surv_ids[(int64_t)b * LM_K_CAP + pos] = idx;
        }
    }
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

// Kernel 3: Persistent 340-CTA sparse exact FP8 rewrite (handles B=1..2 fallback inline; B>=4 uses shared-weight Kernel 3b!)
template <bool USE_PDL = false, bool DO_FALLBACK = true>
__global__ void lm_stage2_sparse_or_fallback_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,      // [B, 3072]
    const uint8_t* __restrict__ fp8_w,        // [V, 3072]
    const float* __restrict__ fp8_rs,         // [V]
    const int32_t* __restrict__ surv_cnt,     // [B]
    const int32_t* __restrict__ surv_ids,     // [B, K_CAP]
    float* __restrict__ logits_out,           // [B, V]
    int V
) {
    int b = blockIdx.y;
    zl::dev::pdl_wait<USE_PDL>();
    int cnt = surv_cnt[b];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* xr = x + (int64_t)b * LM_K;
    if (cnt <= LM_K_CAP) {
        for (int s = blockIdx.x * 8 + warp_id; s < cnt; s += 340 * 8) {
            int row = surv_ids[(int64_t)b * LM_K_CAP + s];
            float z_ex = fp8_dot_row_warp<0>(xr, fp8_w + (int64_t)row * LM_K, fp8_rs[row], lane);
            if (lane == 0) logits_out[(int64_t)b * V + row] = z_ex;
        }
    } else if constexpr (DO_FALLBACK) {
        for (int row = blockIdx.x * 8 + warp_id; row < V; row += 340 * 8) {
            float z_ex = fp8_dot_row_warp<1>(xr, fp8_w + (int64_t)row * LM_K, fp8_rs[row], lane);
            if (lane == 0) logits_out[(int64_t)b * V + row] = z_ex;
        }
    }
}

// Kernel 3b (B >= 4): Shared-weight FP8 fallback — reads 805 MB fp8_w ONCE across ALL lanes with surv_cnt[b] > LM_K_CAP!
// Exits immediately (< 1 us) when all lanes satisfy surv_cnt[b] <= LM_K_CAP.
template <int B_SZ>
__global__ void lm_stage2_fallback_shared_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,      // [B, 3072]
    const uint8_t* __restrict__ fp8_w,        // [V, 3072]
    const float* __restrict__ fp8_rs,         // [V]
    const int32_t* __restrict__ surv_cnt,     // [B]
    float* __restrict__ logits_out,           // [B, V]
    int V
) {
    uint32_t fb_mask = 0u;
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) {
        if (surv_cnt[b] > LM_K_CAP) fb_mask |= (1u << b);
    }
    if (fb_mask == 0u) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    for (int row = blockIdx.x * 8 + warp_id; row < V; row += 340 * 8) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(fp8_w + (int64_t)row * LM_K);
        float acc[B_SZ];
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int k16 = it * 32 + lane;
            uint4 w4 = ld_cs_u4(w_u4 + k16);
            const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
            int k_off = k16 << 4;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                float wf[8];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t w32 = ws[q * 2 + i];
                    __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 & 0xFFFFu), __NV_E4M3);
                    __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 >> 16), __NV_E4M3);
                    float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&hr0));
                    float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&hr1));
                    wf[i * 4 + 0] = f0.x; wf[i * 4 + 1] = f0.y;
                    wf[i * 4 + 2] = f1.x; wf[i * 4 + 3] = f1.y;
                }
                #pragma unroll
                for (int b = 0; b < B_SZ; ++b) {
                    if ((fb_mask >> b) & 1u) {
                        uint4 x4 = *reinterpret_cast<const uint4*>(x + (int64_t)b * LM_K + k_off + q * 8);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
                        float a = acc[b];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 xf = __bfloat1622float2(x2[i]);
                            a = fmaf(wf[i * 2 + 0], xf.x, fmaf(wf[i * 2 + 1], xf.y, a));
                        }
                        acc[b] = a;
                    }
                }
            }
        }
        float rs = fp8_rs[row];
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            if ((fb_mask >> b) & 1u) {
                float v = warp_sum_f(acc[b]) * rs;
                if (lane == 0) logits_out[(int64_t)b * V + row] = v;
            }
        }
    }
}

__device__ __forceinline__ uint4 ld_l2p_u4_lm(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_lm(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_fp4x2_sc_bf16x2_lm(uint8_t p2, float sc) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)p2, __NV_E2M1);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<uint32_t*>(&bf2);
}

// Kernel 1 (TC): Pipelined uint4 mma.m16n8k16 NVFP4 Stage-1 for B in {4, 8, 16} (2 warps = 32 rows/CTA!)
template <int B_SZ, int STREAM_L2, bool USE_PDL = false>
__global__ void lm_stage1_nvfp4_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ nv_pay,
    const uint8_t* __restrict__ nv_sc,
    const float* __restrict__ nv_gs,
    float* __restrict__ logits_out,
    float* __restrict__ blk_max_v,
    int32_t* __restrict__ blk_max_i,
    int V,
    int n_blk
) {
    constexpr int NT = (B_SZ + 7) / 8;
    int tid = threadIdx.x; // 64 threads = 2 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r0 = blockIdx.x * 32 + warp_id * 16 + gid;
    int r1 = r0 + 8;
    zl::dev::pdl_wait<USE_PDL>();

    float d0[NT], d1[NT], d2[NT], d3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { d0[t] = 0.0f; d1[t] = 0.0f; d2[t] = 0.0f; d3[t] = 0.0f; }

    float gs = *nv_gs;
    bool v0 = (r0 < V), v1 = (r1 < V);
    int r0s = v0 ? r0 : 0, r1s = v1 ? r1 : 0;
    const uint8_t* pay0 = nv_pay + (int64_t)r0s * (LM_K >> 1);
    const uint8_t* pay1 = nv_pay + (int64_t)r1s * (LM_K >> 1);
    const uint16_t* sc0_16 = reinterpret_cast<const uint16_t*>(nv_sc + (int64_t)r0s * (LM_K >> 4));
    const uint16_t* sc1_16 = reinterpret_cast<const uint16_t*>(nv_sc + (int64_t)r1s * (LM_K >> 4));
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

    constexpr int K_STEPS = LM_K >> 7; // 24
    uint4 w0_cur = STREAM_L2 ? ld_l2p_u4_lm(pay0 + tid4 * 16) : *reinterpret_cast<const uint4*>(pay0 + tid4 * 16);
    uint4 w1_cur = STREAM_L2 ? ld_l2p_u4_lm(pay1 + tid4 * 16) : *reinterpret_cast<const uint4*>(pay1 + tid4 * 16);
    uint16_t s0_cur = sc0_16[tid4];
    uint16_t s1_cur = sc1_16[tid4];

    #pragma unroll 1
    for (int ks = 0; ks < K_STEPS; ++ks) {
        uint4 w0_nxt, w1_nxt;
        uint16_t s0_nxt = 0, s1_nxt = 0;
        if (ks + 1 < K_STEPS) {
            int kn = (ks + 1) * 128;
            w0_nxt = STREAM_L2 ? ld_l2p_u4_lm(pay0 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(pay0 + (kn >> 1) + tid4 * 16);
            w1_nxt = STREAM_L2 ? ld_l2p_u4_lm(pay1 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(pay1 + (kn >> 1) + tid4 * 16);
            s0_nxt = sc0_16[(kn >> 5) + tid4];
            s1_nxt = sc1_16[(kn >> 5) + tid4];
        }
        int k_u32 = ks * 64 + tid4;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int src = (lane & ~3) | sb;
            uint32_t w0s[4] = {__shfl_sync(0xffffffffu, w0_cur.x, src), __shfl_sync(0xffffffffu, w0_cur.y, src),
                               __shfl_sync(0xffffffffu, w0_cur.z, src), __shfl_sync(0xffffffffu, w0_cur.w, src)};
            uint32_t w1s[4] = {__shfl_sync(0xffffffffu, w1_cur.x, src), __shfl_sync(0xffffffffu, w1_cur.y, src),
                               __shfl_sync(0xffffffffu, w1_cur.z, src), __shfl_sync(0xffffffffu, w1_cur.w, src)};
            uint32_t s0s = __shfl_sync(0xffffffffu, (uint32_t)s0_cur, src);
            uint32_t s1s = __shfl_sync(0xffffffffu, (uint32_t)s1_cur, src);
            int sh = tid4 * 8;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                __half_raw h0 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((s0s >> (hh * 8)) & 0xFFu), __NV_E4M3);
                __half_raw h1 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((s1s >> (hh * 8)) & 0xFFu), __NV_E4M3);
                float sc0 = __half2float(*reinterpret_cast<__half*>(&h0));
                float sc1 = __half2float(*reinterpret_cast<__half*>(&h1));
                uint32_t a0 = pack_fp4x2_sc_bf16x2_lm((uint8_t)((w0s[hh * 2 + 0] >> sh) & 0xFFu), sc0);
                uint32_t a2 = pack_fp4x2_sc_bf16x2_lm((uint8_t)((w0s[hh * 2 + 1] >> sh) & 0xFFu), sc0);
                uint32_t a1 = pack_fp4x2_sc_bf16x2_lm((uint8_t)((w1s[hh * 2 + 0] >> sh) & 0xFFu), sc1);
                uint32_t a3 = pack_fp4x2_sc_bf16x2_lm((uint8_t)((w1s[hh * 2 + 1] >> sh) & 0xFFu), sc1);
                int xo = k_u32 + sb * 16 + hh * 8;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    int bi = t * 8 + gid;
                    uint32_t b0 = (bi < B_SZ) ? __ldg(x_u32 + (int64_t)bi * (LM_K >> 1) + xo)     : 0u;
                    uint32_t b1 = (bi < B_SZ) ? __ldg(x_u32 + (int64_t)bi * (LM_K >> 1) + xo + 4) : 0u;
                    mma_m16n8k16_bf16_lm(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        w0_cur = w0_nxt; w1_cur = w1_nxt;
        s0_cur = s0_nxt; s1_cur = s1_nxt;
    }

    __shared__ float s_bv[B_SZ][2];
    __shared__ int32_t s_bi[B_SZ][2];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int bc0 = t * 8 + tid4 * 2;
        int bc1 = bc0 + 1;
        float z0 = d0[t] * gs, z2 = d2[t] * gs;
        float z1 = d1[t] * gs, z3 = d3[t] * gs;
        if (bc0 < B_SZ) {
            if (v0) logits_out[(int64_t)bc0 * V + r0] = z0;
            if (v1) logits_out[(int64_t)bc0 * V + r1] = z2;
        }
        if (bc1 < B_SZ) {
            if (v0) logits_out[(int64_t)bc1 * V + r0] = z1;
            if (v1) logits_out[(int64_t)bc1 * V + r1] = z3;
        }
        // Reduce per-tile across all 8 batch slots owned by this tile t
        #pragma unroll
        for (int b_loc = 0; b_loc < 8; ++b_loc) {
            int b = t * 8 + b_loc;
            if (b >= B_SZ) break;
            float bv = -1e30f;
            int32_t bi = 0;
            if (b == bc0) {
                if (v0 && (z0 > bv || (z0 == bv && r0 < bi))) { bv = z0; bi = r0; }
                if (v1 && (z2 > bv || (z2 == bv && r1 < bi))) { bv = z2; bi = r1; }
            }
            if (b == bc1) {
                if (v0 && (z1 > bv || (z1 == bv && r0 < bi))) { bv = z1; bi = r0; }
                if (v1 && (z3 > bv || (z3 == bv && r1 < bi))) { bv = z3; bi = r1; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_bv[b][warp_id] = bv; s_bi[b][warp_id] = bi; }
        }
    }
    __syncthreads();
    if (tid < B_SZ) {
        int b = tid;
        float bv = s_bv[b][0];
        int32_t bi = s_bi[b][0];
        if (s_bv[b][1] > bv || (s_bv[b][1] == bv && s_bi[b][1] < bi)) {
            bv = s_bv[b][1];
            bi = s_bi[b][1];
        }
        blk_max_v[(int64_t)b * n_blk + blockIdx.x] = bv;
        blk_max_i[(int64_t)b * n_blk + blockIdx.x] = bi;
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

#define LAUNCH_LM_S1(BVAL, SL2) \
    ZL_LAUNCH_PDL(use_pdl, (lm_stage1_nvfp4_kernel<BVAL, SL2, true>), (lm_stage1_nvfp4_kernel<BVAL, SL2, false>), \
        n_blk, 256, 0, st, \
        xp, pay_p, sc_p, gs_p, lg_p, scratch.blk_max_v, scratch.blk_max_i, V, n_blk)

#define LAUNCH_LM_S1_TC(BVAL, SL2) \
    ZL_LAUNCH_PDL(use_pdl, (lm_stage1_nvfp4_tc_kernel<BVAL, SL2, true>), (lm_stage1_nvfp4_tc_kernel<BVAL, SL2, false>), \
        n_blk, 64, 0, st, \
        xp, pay_p, sc_p, gs_p, lg_p, scratch.blk_max_v, scratch.blk_max_i, V, n_blk)

} // anonymous namespace


namespace zl {
namespace k {

void lm_head_shortlist_exact(
    const __nv_bfloat16* xp,
    const uint8_t* pay_p, const uint8_t* sc_p, const float* gs_p,
    const __half* en_p,
    const uint8_t* fw_p, const float* frs_p,
    const float* temp_p, const float* mp_p,
    float* lg_p, int B, int V,
    bool stream_l2, int32_t* surv_cnt_out,
    bool force_fallback, bool disable_err_bound,
    cudaStream_t st
) {
    ZL_CHECK(B >= 1 && B <= LM_MAX_B, "lm_head_shortlist_exact invalid B");
    ZL_CHECK(V > 0 && V <= LM_MAX_V && (V % 4) == 0, "lm_head_shortlist_exact invalid V");
    int n_blk = (B >= 4) ? ((V + 31) / 32) : ((V + LM_ROWS_PER_CTA - 1) / LM_ROWS_PER_CTA);
    bool use_pdl = zl::pdl_enabled_flag();
    auto& scratch = lm_shortlist_scratch_ensure();
    ZL_LAUNCH_PDL(use_pdl, lm_xnorm_init_kernel<true>, lm_xnorm_init_kernel<false>,
        B, 256, 0, st, xp, scratch.x_norm, scratch.surv_cnt);
    if (stream_l2) {
        if (B == 1) LAUNCH_LM_S1(1, 1);
        else if (B == 2) LAUNCH_LM_S1(2, 1);
        else if (B == 4) LAUNCH_LM_S1_TC(4, 1);
        else if (B == 8) LAUNCH_LM_S1_TC(8, 1);
        else if (B == 16) LAUNCH_LM_S1_TC(16, 1);
        else if (B == 24) LAUNCH_LM_S1_TC(24, 1);
        else if (B == 32) LAUNCH_LM_S1_TC(32, 1);
        else ZL_CHECK(false, "lm_head_shortlist_exact unsupported B");
    } else {
        if (B == 1) LAUNCH_LM_S1(1, 0);
        else if (B == 2) LAUNCH_LM_S1(2, 0);
        else if (B == 4) LAUNCH_LM_S1_TC(4, 0);
        else if (B == 8) LAUNCH_LM_S1_TC(8, 0);
        else if (B == 16) LAUNCH_LM_S1_TC(16, 0);
        else if (B == 24) LAUNCH_LM_S1_TC(24, 0);
        else if (B == 32) LAUNCH_LM_S1_TC(32, 0);
        else ZL_CHECK(false, "lm_head_shortlist_exact unsupported B");
    }
    ZL_LAUNCH_PDL(use_pdl, lm_exact_lbest_kernel<true>, lm_exact_lbest_kernel<false>,
        B, 256, 0, st,
        xp, fw_p, frs_p, scratch.blk_max_v, scratch.blk_max_i,
        temp_p, mp_p, scratch.idx_max, scratch.thresh, scratch.need_fb,
        n_blk, force_fallback ? 1 : 0);
    int n_fblk = ((V >> 2) + 255) / 256;
    ZL_LAUNCH_PDL(use_pdl, lm_filter_survivors_kernel<true>, lm_filter_survivors_kernel<false>,
        dim3(n_fblk, B), 256, 0, st,
        lg_p, en_p, scratch.x_norm, scratch.idx_max, scratch.thresh, scratch.need_fb,
        scratch.surv_cnt, scratch.surv_ids, V, disable_err_bound ? 1 : 0);
    if (surv_cnt_out != nullptr) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(surv_cnt_out, scratch.surv_cnt,
                                      (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
    }
    if (B <= 2) {
        ZL_LAUNCH_PDL(use_pdl,
            (lm_stage2_sparse_or_fallback_fp8_kernel<true, true>), (lm_stage2_sparse_or_fallback_fp8_kernel<false, true>),
            dim3(340, B), 256, 0, st,
            xp, fw_p, frs_p, scratch.surv_cnt, scratch.surv_ids, lg_p, V);
    } else {
        ZL_LAUNCH_PDL(use_pdl,
            (lm_stage2_sparse_or_fallback_fp8_kernel<true, false>), (lm_stage2_sparse_or_fallback_fp8_kernel<false, false>),
            dim3(340, B), 256, 0, st,
            xp, fw_p, frs_p, scratch.surv_cnt, scratch.surv_ids, lg_p, V);
        if (B == 4) lm_stage2_fallback_shared_fp8_kernel<4><<<340, 256, 0, st>>>(xp, fw_p, frs_p, scratch.surv_cnt, lg_p, V);
        else if (B == 8) lm_stage2_fallback_shared_fp8_kernel<8><<<340, 256, 0, st>>>(xp, fw_p, frs_p, scratch.surv_cnt, lg_p, V);
        else if (B == 16) lm_stage2_fallback_shared_fp8_kernel<16><<<340, 256, 0, st>>>(xp, fw_p, frs_p, scratch.surv_cnt, lg_p, V);
        else if (B == 24) lm_stage2_fallback_shared_fp8_kernel<24><<<340, 256, 0, st>>>(xp, fw_p, frs_p, scratch.surv_cnt, lg_p, V);
        else if (B == 32) lm_stage2_fallback_shared_fp8_kernel<32><<<340, 256, 0, st>>>(xp, fw_p, frs_p, scratch.surv_cnt, lg_p, V);
    }
}

} // namespace k
} // namespace zl
