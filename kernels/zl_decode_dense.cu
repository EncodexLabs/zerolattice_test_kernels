// A04.1 — Bare-Metal sm_120a CUDA C++/PTX Dense FP8, NVFP4, Fused GDP-Proj, DSA-QKV, Router & Wide-Res
// Strictly sm_120a (NO tcgen05/TMEM). Uses __nv_cvt_fp4x2_to_halfraw2 / __nv_cvt_fp8x2_to_halfraw2 + PDL.

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>

namespace {

constexpr int D_MODEL = 3072;
constexpr float WIDE_MAX_FORGET = 0.1f;
constexpr float NORM_EPS = 1e-5f;
constexpr float CLAMP_SCALE = 16.0f;
constexpr float INV_CLAMP = 0.0625f;
constexpr float MOE_ROUTED_SCALE = 3.16f;

__device__ __forceinline__ float sigmoidf_exact(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ float clamped_relu2_bf16(float v) {
    float cl = CLAMP_SCALE * tanhf(v * INV_CLAMP);
    float cl_bf = bf16_round(cl);
    float rl = cl_bf > 0.0f ? cl_bf : 0.0f;
    return rl * rl;
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

template <bool USE_PDL = false>
__device__ __forceinline__ void pdl_launch_dependents() {
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Convert 16 FP8 E4M3 bytes (uint4) and dot against 16 BF16 elements (from x_row)
__device__ __forceinline__ void fp8_u4_dot_b(
    uint4 w4, const __nv_bfloat162* x_b2, float& acc
) {
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w32 = ws[i];
        __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 & 0xFFFFu), __NV_E4M3);
        __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w32 >> 16), __NV_E4M3);
        float2 wf0 = __half22float2(*reinterpret_cast<__half2*>(&hr0));
        float2 wf1 = __half22float2(*reinterpret_cast<__half2*>(&hr1));
        float2 xf0 = __bfloat1622float2(x_b2[i * 2 + 0]);
        float2 xf1 = __bfloat1622float2(x_b2[i * 2 + 1]);
        acc = fmaf(wf0.x, xf0.x, acc);
        acc = fmaf(wf0.y, xf0.y, acc);
        acc = fmaf(wf1.x, xf1.x, acc);
        acc = fmaf(wf1.y, xf1.y, acc);
    }
}

// Convert 16 bytes (32 E2M1 FP4 weights) + 2 FP8 E4M3 scales (ushort) and dot against 32 BF16 elements
__device__ __forceinline__ void nvfp4_u4_dot_one(
    uint4 w4, uint16_t sc2, const __nv_bfloat162* x_b2_0, const __nv_bfloat162* x_b2_1, float& acc
) {
    __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)sc2, __NV_E4M3);
    float2 scf = __half22float2(*reinterpret_cast<__half2*>(&sh));
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t w32 = ws[i];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (b * 8)) & 0xFFu);
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
            float2 wf = __half22float2(*reinterpret_cast<__half2*>(&hr));
            float2 xf = __bfloat1622float2(x_b2_0[i * 4 + b]);
            a0 = fmaf(wf.x, xf.x, a0);
            a0 = fmaf(wf.y, xf.y, a0);
        }
    }
    #pragma unroll
    for (int i = 2; i < 4; ++i) {
        uint32_t w32 = ws[i];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (b * 8)) & 0xFFu);
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
            float2 wf = __half22float2(*reinterpret_cast<__half2*>(&hr));
            float2 xf = __bfloat1622float2(x_b2_1[(i - 2) * 4 + b]);
            a1 = fmaf(wf.x, xf.x, a1);
            a1 = fmaf(wf.y, xf.y, a1);
        }
    }
    acc = fmaf(a0, scf.x, fmaf(a1, scf.y, acc));
}

// ---------------------------------------------------------------------------
// 1. Standalone Wide-Residual Read+Norm & Write
// ---------------------------------------------------------------------------
template <bool USE_PDL = false>
__global__ void wide_read_norm_kernel(
    const __nv_bfloat16* __restrict__ streams,  // [B, 3, D]
    const __nv_bfloat16* __restrict__ read_logit, // [3] (or fp32 handled via templated)
    const float* __restrict__ read_logit_f,
    const __nv_bfloat16* __restrict__ norm_w,   // [D]
    __nv_bfloat16* __restrict__ out,            // [B, D]
    int D,
    int is_fp32_logit
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    zl::dev::pdl_wait<USE_PDL>();
    float l0 = is_fp32_logit ? read_logit_f[0] : __bfloat162float(read_logit[0]);
    float l1 = is_fp32_logit ? read_logit_f[1] : __bfloat162float(read_logit[1]);
    float l2 = is_fp32_logit ? read_logit_f[2] : __bfloat162float(read_logit[2]);
    float f0 = bf16_round(sigmoidf_exact(l0));
    float f1 = bf16_round(sigmoidf_exact(l1));
    float f2 = bf16_round(sigmoidf_exact(l2));

    const uint4* s0_4 = reinterpret_cast<const uint4*>(streams + (int64_t)b * 3 * D);
    const uint4* s1_4 = s0_4 + (D >> 3);
    const uint4* s2_4 = s1_4 + (D >> 3);
    uint4* o_4 = reinterpret_cast<uint4*>(out + (int64_t)b * D);
    const uint4* nw_4 = reinterpret_cast<const uint4*>(norm_w);
    int D8 = D >> 3;

    extern __shared__ float smem[];
    float lsum = 0.0f;
    for (int i8 = tid; i8 < D8; i8 += blockDim.x) {
        uint4 a0 = s0_4[i8], a1 = s1_4[i8], a2 = s2_4[i8];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v0 = __bfloat1622float2(p0[j]);
            float2 v1 = __bfloat1622float2(p1[j]);
            float2 v2 = __bfloat1622float2(p2[j]);
            float mx = bf16_round(f0 * v0.x + f1 * v1.x + f2 * v2.x);
            float my = bf16_round(f0 * v0.y + f1 * v1.y + f2 * v2.y);
            smem[i8 * 8 + j * 2 + 0] = mx;
            smem[i8 * 8 + j * 2 + 1] = my;
            lsum = fmaf(mx, mx, fmaf(my, my, lsum));
        }
    }
    lsum = warp_reduce_sum(lsum);
    __shared__ float ws[32];
    if ((tid & 31) == 0) ws[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? ws[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) ws[0] = rsqrtf(v / (float)D + NORM_EPS);
    }
    __syncthreads();
    float inv = ws[0];
    for (int i8 = tid; i8 < D8; i8 += blockDim.x) {
        uint4 wv = nw_4[i8];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            out2[j] = __floats2bfloat162_rn(smem[i8 * 8 + j * 2 + 0] * inv * wf.x,
                                            smem[i8 * 8 + j * 2 + 1] * inv * wf.y);
        }
        o_4[i8] = *reinterpret_cast<uint4*>(out2);
    }
    pdl_launch_dependents<USE_PDL>();
}

// Register-resident 384-thread (12 warps x uint4 = 3072 exact!) wide_read_norm (0 B dynamic SMEM!)
template <bool USE_PDL = false>
__global__ void wide_read_norm_3072_kernel(
    const __nv_bfloat16* __restrict__ streams,    // [B, 3, 3072]
    const float* __restrict__ read_logit_f,       // [3]
    const __nv_bfloat16* __restrict__ norm_w,     // [3072]
    __nv_bfloat16* __restrict__ out               // [B, 3072]
) {
    constexpr int D = 3072;
    constexpr int D8 = D >> 3; // 384
    int b = blockIdx.x;
    int tid = threadIdx.x; // 384
    zl::dev::pdl_wait<USE_PDL>();
    float f0 = bf16_round(sigmoidf_exact(read_logit_f[0]));
    float f1 = bf16_round(sigmoidf_exact(read_logit_f[1]));
    float f2 = bf16_round(sigmoidf_exact(read_logit_f[2]));

    const uint4* s0_4 = reinterpret_cast<const uint4*>(streams + (int64_t)b * 3 * D);
    uint4 a0 = s0_4[tid];
    uint4 a1 = s0_4[D8 + tid];
    uint4 a2 = s0_4[2 * D8 + tid];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
    float m[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 v0 = __bfloat1622float2(p0[j]);
        float2 v1 = __bfloat1622float2(p1[j]);
        float2 v2 = __bfloat1622float2(p2[j]);
        float mx = bf16_round(f0 * v0.x + f1 * v1.x + f2 * v2.x);
        float my = bf16_round(f0 * v0.y + f1 * v1.y + f2 * v2.y);
        m[j * 2 + 0] = mx;
        m[j * 2 + 1] = my;
        lsum = fmaf(mx, mx, fmaf(my, my, lsum));
    }
    lsum = warp_reduce_sum(lsum);
    __shared__ float ws[12];
    if ((tid & 31) == 0) ws[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 12) ? ws[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) ws[0] = rsqrtf(v / (float)D + NORM_EPS);
    }
    __syncthreads();
    float inv = ws[0];
    uint4 wv = reinterpret_cast<const uint4*>(norm_w)[tid];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162 out2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wp[j]);
        out2[j] = __floats2bfloat162_rn(m[j * 2 + 0] * inv * wf.x, m[j * 2 + 1] * inv * wf.y);
    }
    reinterpret_cast<uint4*>(out + (int64_t)b * D)[tid] = *reinterpret_cast<uint4*>(out2);
    pdl_launch_dependents<USE_PDL>();
}

// Fused pair (sc_norm + x_norm) in ONE launch (grid=(2, B), kills 28 serial launches/step in 2-stream MoE!)
template <bool USE_PDL = false>
__global__ void wide_read_norm_pair_3072_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ rl0, const __nv_bfloat16* __restrict__ nw0, __nv_bfloat16* __restrict__ out0,
    const float* __restrict__ rl1, const __nv_bfloat16* __restrict__ nw1, __nv_bfloat16* __restrict__ out1
) {
    constexpr int D = 3072;
    constexpr int D8 = D >> 3;
    int which = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 384
    const float* rl = (which == 0) ? rl0 : rl1;
    const __nv_bfloat16* nw = (which == 0) ? nw0 : nw1;
    __nv_bfloat16* dst = (which == 0) ? out0 : out1;
    zl::dev::pdl_wait<USE_PDL>();
    float f0 = bf16_round(sigmoidf_exact(rl[0]));
    float f1 = bf16_round(sigmoidf_exact(rl[1]));
    float f2 = bf16_round(sigmoidf_exact(rl[2]));

    const uint4* s0_4 = reinterpret_cast<const uint4*>(streams + (int64_t)b * 3 * D);
    uint4 a0 = s0_4[tid];
    uint4 a1 = s0_4[D8 + tid];
    uint4 a2 = s0_4[2 * D8 + tid];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&a2);
    float m[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 v0 = __bfloat1622float2(p0[j]);
        float2 v1 = __bfloat1622float2(p1[j]);
        float2 v2 = __bfloat1622float2(p2[j]);
        float mx = bf16_round(f0 * v0.x + f1 * v1.x + f2 * v2.x);
        float my = bf16_round(f0 * v0.y + f1 * v1.y + f2 * v2.y);
        m[j * 2 + 0] = mx;
        m[j * 2 + 1] = my;
        lsum = fmaf(mx, mx, fmaf(my, my, lsum));
    }
    lsum = warp_reduce_sum(lsum);
    __shared__ float ws[12];
    if ((tid & 31) == 0) ws[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 12) ? ws[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) ws[0] = rsqrtf(v / (float)D + NORM_EPS);
    }
    __syncthreads();
    float inv = ws[0];
    uint4 wv = reinterpret_cast<const uint4*>(nw)[tid];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162 out2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wp[j]);
        out2[j] = __floats2bfloat162_rn(m[j * 2 + 0] * inv * wf.x, m[j * 2 + 1] * inv * wf.y);
    }
    reinterpret_cast<uint4*>(dst + (int64_t)b * D)[tid] = *reinterpret_cast<uint4*>(out2);
    pdl_launch_dependents<USE_PDL>();
}

__global__ void wide_write_kernel(
    __nv_bfloat16* __restrict__ streams,          // [B, 3, D]
    const __nv_bfloat16* __restrict__ update,     // [B, D]
    const __nv_bfloat16* __restrict__ write_logit,
    const float* __restrict__ write_logit_f,
    const __nv_bfloat16* __restrict__ ret_logit,
    const float* __restrict__ ret_logit_f,
    int D,
    int is_fp32_logit
) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float u = __bfloat162float(update[(int64_t)b * D + d]);
    __nv_bfloat16* sb = streams + (int64_t)b * 3 * D;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float wl = is_fp32_logit ? write_logit_f[s] : __bfloat162float(write_logit[s]);
        float rl = is_fp32_logit ? ret_logit_f[s] : __bfloat162float(ret_logit[s]);
        float w = bf16_round(2.0f * sigmoidf_exact(wl));
        float ret = bf16_round(1.0f - WIDE_MAX_FORGET * sigmoidf_exact(-rl));
        float cur = __bfloat162float(sb[s * D + d]);
        sb[s * D + d] = __float2bfloat16(cur * ret + u * w);
    }
}

// ---------------------------------------------------------------------------
// 2. FP8 E4M3 GEMV (B=1..8, 1 warp per output row, uint4 vectorized, optional stream L2 hint)
//    act_mode: 0=plain, 1=clamped_relu2(16.0), 2=+residual
//    wide_write=true: fuse directly into streams[B, 3, N] with optional +residual!
// ---------------------------------------------------------------------------
template <int B_SZ, int WARPS_PER_CTA, int STREAM_L2, bool USE_PDL = false>
__global__ void fp8_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,        // [B, K]
    const uint8_t* __restrict__ w_fp8,          // [N, K]
    const float* __restrict__ row_scale,        // [N]
    const __nv_bfloat16* __restrict__ residual, // [B, N] or null
    __nv_bfloat16* __restrict__ out,            // [B, N] or streams [B, 3, N]
    const float* __restrict__ w_logit_f,
    const __nv_bfloat16* __restrict__ w_logit_b,
    const float* __restrict__ r_logit_f,
    const __nv_bfloat16* __restrict__ r_logit_b,
    int is_fp32_logit,
    int N,
    int K,
    int act_mode,
    int do_wide_write
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    zl::dev::pdl_wait<USE_PDL>();
    if (row < N) {

    int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_fp8 + (int64_t)row * K);
    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k16 = lane; k16 < K16; k16 += 32) {
        uint4 w4 = STREAM_L2 ? ld_stream_u4(w_row + k16) : w_row[k16];
        const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
        int k_off = k16 << 4;
        // Zero-spill chunking: decode 8 FP8 weights (2 u32) at a time into wf[8] instead of wf[16]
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
                const uint4 x4 = *reinterpret_cast<const uint4*>(x + (int64_t)b * K + k_off + q * 8);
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

    float rs = row_scale[row];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);

    if (lane == 0) {
        if (do_wide_write) {
            float w_s[3], ret_s[3];
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float wl = is_fp32_logit ? w_logit_f[s] : __bfloat162float(w_logit_b[s]);
                float rl = is_fp32_logit ? r_logit_f[s] : __bfloat162float(r_logit_b[s]);
                w_s[s] = bf16_round(2.0f * sigmoidf_exact(wl));
                ret_s[s] = bf16_round(1.0f - WIDE_MAX_FORGET * sigmoidf_exact(-rl));
            }
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                float u = acc[b] * rs;
                if (residual != nullptr) u += __bfloat162float(residual[(int64_t)b * N + row]);
                float ub = bf16_round(u);
                __nv_bfloat16* sb = out + (int64_t)b * 3 * N;
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    float cur = __bfloat162float(sb[s * N + row]);
                    sb[s * N + row] = __float2bfloat16(cur * ret_s[s] + ub * w_s[s]);
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                float v = acc[b] * rs;
                if (act_mode == 1) v = clamped_relu2_bf16(v);
                else if (act_mode == 2 && residual != nullptr) v += __bfloat162float(residual[(int64_t)b * N + row]);
                out[(int64_t)b * N + row] = __float2bfloat16(v);
            }
        }
    }
    }
    pdl_launch_dependents<USE_PDL>();
}

__device__ __forceinline__ void nvfp4_u4_dot_b1_fp32(
    uint4 w4, uint16_t sc2, const uint4* xp, float& acc
) {
    __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)sc2, __NV_E4M3);
    float2 scf = __half22float2(*reinterpret_cast<__half2*>(&sh));
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t w32 = ws[i];
        uint4 x4 = xp[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
            float2 wf = __half22float2(*reinterpret_cast<__half2*>(&hr));
            float2 xf = __bfloat1622float2(x2[bb]);
            a0 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, a0));
        }
    }
    #pragma unroll
    for (int i = 2; i < 4; ++i) {
        uint32_t w32 = ws[i];
        uint4 x4 = xp[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
            float2 wf = __half22float2(*reinterpret_cast<__half2*>(&hr));
            float2 xf = __bfloat1622float2(x2[bb]);
            a1 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, a1));
        }
    }
    acc = fmaf(a0, scf.x, fmaf(a1, scf.y, acc));
}

// ---------------------------------------------------------------------------
// 3. NVFP4 E2M1 GEMV (B=1..8, 1 warp/row, uint4 = 32 weights + 2 FP8 scales!)
//    Supports optional ch_scale [N] fp32, act_mode (0=plain, 1=clamped_relu2, 2=+residual),
//    and fused wide_write (+optional residual). B=1 uses packed __hfma2 inside 16-elem groups.
// ---------------------------------------------------------------------------
template <int B_SZ, int WARPS_PER_CTA, int STREAM_L2, bool USE_PDL = false>
__global__ void nvfp4_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,        // [B, K]
    const uint8_t* __restrict__ pay,            // [N, K/2]
    const uint8_t* __restrict__ sc,             // [N, K/16] fp8
    const float* __restrict__ gs_ptr,           // [1]
    const float* __restrict__ ch_scale,         // [N] fp32 or null
    const __nv_bfloat16* __restrict__ residual, // [B, N] bf16 or null
    __nv_bfloat16* __restrict__ out,            // [B, N] or streams [B, 3, N]
    const float* __restrict__ w_logit_f,
    const __nv_bfloat16* __restrict__ w_logit_b,
    const float* __restrict__ r_logit_f,
    const __nv_bfloat16* __restrict__ r_logit_b,
    int is_fp32_logit,
    int N,
    int K,
    int act_mode,
    int do_wide_write
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    zl::dev::pdl_wait<USE_PDL>();
    if (row < N) {

    int K32 = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(pay + (int64_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(sc + (int64_t)row * (K >> 4));
    float gs = *gs_ptr;

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    if constexpr (B_SZ == 1) {
        const uint4* x_base = reinterpret_cast<const uint4*>(x);
        for (int k32 = lane; k32 < K32; k32 += 32) {
            uint4 w4 = STREAM_L2 ? ld_stream_u4(w_row + k32) : w_row[k32];
            nvfp4_u4_dot_b1_fp32(w4, s_row[k32], x_base + (k32 << 2), acc[0]);
        }
    } else {
        for (int k32 = lane; k32 < K32; k32 += 32) {
            uint4 w4 = STREAM_L2 ? ld_stream_u4(w_row + k32) : w_row[k32];
            uint16_t sc2 = s_row[k32];
            __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)sc2, __NV_E4M3);
            float2 scf = __half22float2(*reinterpret_cast<__half2*>(&sh));
            const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
            int k_off = k32 << 5;
            // Zero-spill chunking: decode 8 FP4 weights (1 u32) at a time into wf[8] instead of wf[32]
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w32 = ws[i];
                float s_cur = (i < 2) ? scf.x : scf.y;
                float wf[8];
                #pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
                    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
                    float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                    wf[bb * 2 + 0] = f2.x * s_cur;
                    wf[bb * 2 + 1] = f2.y * s_cur;
                }
                #pragma unroll
                for (int b = 0; b < B_SZ; ++b) {
                    const uint4 x4 = *reinterpret_cast<const uint4*>(x + (int64_t)b * K + k_off + i * 8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
                    float a = acc[b];
                    #pragma unroll
                    for (int bb = 0; bb < 4; ++bb) {
                        float2 xf = __bfloat1622float2(x2[bb]);
                        a = fmaf(wf[bb * 2 + 0], xf.x, fmaf(wf[bb * 2 + 1], xf.y, a));
                    }
                    acc[b] = a;
                }
            }
        }
    }

    float eff_gs = (ch_scale != nullptr) ? (gs * ch_scale[row]) : gs;
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
    if (lane == 0) {
        if (do_wide_write) {
            float w_s[3], ret_s[3];
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float wl = is_fp32_logit ? w_logit_f[s] : __bfloat162float(w_logit_b[s]);
                float rl = is_fp32_logit ? r_logit_f[s] : __bfloat162float(r_logit_b[s]);
                w_s[s] = bf16_round(2.0f * sigmoidf_exact(wl));
                ret_s[s] = bf16_round(1.0f - WIDE_MAX_FORGET * sigmoidf_exact(-rl));
            }
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                float u = acc[b] * eff_gs;
                if (residual != nullptr) u += __bfloat162float(residual[(int64_t)b * N + row]);
                float ub = bf16_round(u);
                __nv_bfloat16* sb = out + (int64_t)b * 3 * N;
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    float cur = __bfloat162float(sb[s * N + row]);
                    sb[s * N + row] = __float2bfloat16(cur * ret_s[s] + ub * w_s[s]);
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                float v = acc[b] * eff_gs;
                if (act_mode == 1) v = clamped_relu2_bf16(v);
                else if (act_mode == 2 && residual != nullptr) v += __bfloat162float(residual[(int64_t)b * N + row]);
                out[(int64_t)b * N + row] = __float2bfloat16(v);
            }
        }
    }
    }
    pdl_launch_dependents<USE_PDL>();
}

// ---------------------------------------------------------------------------
// 4. Fused GDP Projections (wq 3072 + wk 9216 + wv 4608 + wo_gate 1536 + w_decay 24 + w_beta 72)
//    ONE launch reads x_norm [B, 3072] ONCE (total N = 18528 rows -> 2316 CTAs @ 8 warps/CTA!)
// ---------------------------------------------------------------------------
template <int B_SZ, int WARPS_PER_CTA, bool USE_PDL = false>
__global__ void gdp_qkvg_db_fused_kernel(
    const __nv_bfloat16* __restrict__ x,          // [B, 3072]
    const uint8_t* __restrict__ q_pay, const uint8_t* __restrict__ q_sc, const float* __restrict__ q_gs,
    const uint8_t* __restrict__ k_pay, const uint8_t* __restrict__ k_sc, const float* __restrict__ k_gs,
    const uint8_t* __restrict__ v_pay, const uint8_t* __restrict__ v_sc, const float* __restrict__ v_gs,
    const uint8_t* __restrict__ g_pay, const uint8_t* __restrict__ g_sc, const float* __restrict__ g_gs,
    const __nv_bfloat16* __restrict__ d_w,        // [24, 3072] bf16
    const __nv_bfloat16* __restrict__ b_w,        // [72, 3072] bf16
    __nv_bfloat16* __restrict__ q_out,            // [B, 3072]
    __nv_bfloat16* __restrict__ k_out,            // [B, 9216]
    __nv_bfloat16* __restrict__ v_out,            // [B, 4608]
    __nv_bfloat16* __restrict__ g_out,            // [B, 1536]
    __nv_bfloat16* __restrict__ d_out,            // [B, 24]
    __nv_bfloat16* __restrict__ b_out             // [B, 72]
) {
    constexpr int NQ = 3072, NK = 9216, NV = 4608, NG = 1536, ND = 24, NB = 72;
    constexpr int TOT_NV = NQ + NK + NV + NG;         // 18432
    constexpr int TOT_ALL = TOT_NV + ND + NB;         // 18528
    constexpr int K = 3072;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int grow = blockIdx.x * WARPS_PER_CTA + warp_id;
    zl::dev::pdl_wait<USE_PDL>();
    if (grow < TOT_ALL) {

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    if (grow < TOT_NV) {
        const uint8_t* pay; const uint8_t* sc; float gs; int row; int n_cur; __nv_bfloat16* dst;
        if (grow < NQ) {
            row = grow; pay = q_pay; sc = q_sc; gs = *q_gs; n_cur = NQ; dst = q_out;
        } else if (grow < NQ + NK) {
            row = grow - NQ; pay = k_pay; sc = k_sc; gs = *k_gs; n_cur = NK; dst = k_out;
        } else if (grow < NQ + NK + NV) {
            row = grow - (NQ + NK); pay = v_pay; sc = v_sc; gs = *v_gs; n_cur = NV; dst = v_out;
        } else {
            row = grow - (NQ + NK + NV); pay = g_pay; sc = g_sc; gs = *g_gs; n_cur = NG; dst = g_out;
        }
        const uint4* w_row = reinterpret_cast<const uint4*>(pay + (int64_t)row * (K >> 1));
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(sc + (int64_t)row * (K >> 4));
        if constexpr (B_SZ == 1) {
            const uint4* x_base = reinterpret_cast<const uint4*>(x);
            for (int k32 = lane; k32 < (K >> 5); k32 += 32) {
                uint4 w4 = ld_stream_u4(w_row + k32);
                nvfp4_u4_dot_b1_fp32(w4, s_row[k32], x_base + (k32 << 2), acc[0]);
            }
        } else {
            for (int k32 = lane; k32 < (K >> 5); k32 += 32) {
                uint4 w4 = ld_stream_u4(w_row + k32);
                uint16_t sc2 = s_row[k32];
                __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)sc2, __NV_E4M3);
                float2 scf = __half22float2(*reinterpret_cast<__half2*>(&sh));
                const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
                int k_off = k32 << 5;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t w32 = ws[i];
                    float s_cur = (i < 2) ? scf.x : scf.y;
                    float wf[8];
                    #pragma unroll
                    for (int bb = 0; bb < 4; ++bb) {
                        __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
                        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
                        float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                        wf[bb * 2 + 0] = f2.x * s_cur;
                        wf[bb * 2 + 1] = f2.y * s_cur;
                    }
                    #pragma unroll
                    for (int b = 0; b < B_SZ; ++b) {
                        const uint4 x4 = *reinterpret_cast<const uint4*>(x + (int64_t)b * K + k_off + i * 8);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
                        float a = acc[b];
                        #pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            float2 xf = __bfloat1622float2(x2[bb]);
                            a = fmaf(wf[bb * 2 + 0], xf.x, fmaf(wf[bb * 2 + 1], xf.y, a));
                        }
                        acc[b] = a;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) dst[(int64_t)b * n_cur + row] = __float2bfloat16(acc[b] * gs);
        }
    } else {
        int sub = grow - TOT_NV;
        const __nv_bfloat16* w_row; int row; int n_cur; __nv_bfloat16* dst;
        if (sub < ND) { row = sub; w_row = d_w + (int64_t)row * K; n_cur = ND; dst = d_out; }
        else { row = sub - ND; w_row = b_w + (int64_t)row * K; n_cur = NB; dst = b_out; }
        const uint4* w4p = reinterpret_cast<const uint4*>(w_row);
        for (int k8 = lane; k8 < (K >> 3); k8 += 32) {
            uint4 w4 = w4p[k8];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                uint4 x4 = reinterpret_cast<const uint4*>(x + (int64_t)b * K)[k8];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
                float a = acc[b];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 wf = __bfloat1622float2(w2[i]);
                    float2 xf = __bfloat1622float2(x2[i]);
                    a = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, a));
                }
                acc[b] = a;
            }
        }
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) dst[(int64_t)b * n_cur + row] = __float2bfloat16(acc[b]);
        }
    }
    }
    pdl_launch_dependents<USE_PDL>();
}

// ---------------------------------------------------------------------------
// 5. Fused DSA QKV FP8 GEMV (wq 4096 + wk 256 + wv 256 -> 1 launch reading x [B,3072]!)
// ---------------------------------------------------------------------------
template <int B_SZ, int WARPS_PER_CTA, bool USE_PDL = false>
__global__ void dsa_qkv_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q_w, const float* __restrict__ q_s,
    const uint8_t* __restrict__ k_w, const float* __restrict__ k_s,
    const uint8_t* __restrict__ v_w, const float* __restrict__ v_s,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out
) {
    constexpr int NQ = 4096, NK = 256, NV = 256, K = 3072;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int grow = blockIdx.x * WARPS_PER_CTA + warp_id;
    zl::dev::pdl_wait<USE_PDL>();
    if (grow < NQ + NK + NV) {
    const uint8_t* w; float rs; int row; int n_cur; __nv_bfloat16* dst;
    if (grow < NQ) { row = grow; w = q_w; rs = q_s[row]; n_cur = NQ; dst = q_out; }
    else if (grow < NQ + NK) { row = grow - NQ; w = k_w; rs = k_s[row]; n_cur = NK; dst = k_out; }
    else { row = grow - (NQ + NK); w = v_w; rs = v_s[row]; n_cur = NV; dst = v_out; }

    const uint4* w_row = reinterpret_cast<const uint4*>(w + (int64_t)row * K);
    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;
    for (int k16 = lane; k16 < (K >> 4); k16 += 32) {
        uint4 w4 = ld_stream_u4(w_row + k16);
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
                const uint4 x4 = *reinterpret_cast<const uint4*>(x + (int64_t)b * K + k_off + q * 8);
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
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) dst[(int64_t)b * n_cur + row] = __float2bfloat16(acc[b] * rs);
    }
    }
    pdl_launch_dependents<USE_PDL>();
}

// ---------------------------------------------------------------------------
// 6. Multi-CTA Parallel Fused Router (64 CTAs x 8 warps = 512 rows @ 1,550 GB/s!)
//    Splits gate_w [512, 3072] across 64 SMs (0.056 ms total across 28L vs 1.995 ms single-CTA!)
// ---------------------------------------------------------------------------
template <int B_SZ>
__global__ void router_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ sc_norm,      // [B, 3072]
    const __nv_bfloat16* __restrict__ gate_w,       // [512, 3072] bf16
    const float* __restrict__ router_bias_f,
    const __nv_bfloat16* __restrict__ router_bias_b,
    int is_fp32_bias,
    float* __restrict__ out_sc,                     // [B, 512]
    float* __restrict__ out_key                     // [B, 512]
) {
    constexpr int D = 3072, E = 512;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp_id;
    if (e >= E) return;

    const uint4* w4p = reinterpret_cast<const uint4*>(gate_w + (int64_t)e * D);
    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k8 = lane; k8 < (D >> 3); k8 += 32) {
        uint4 w4 = ld_stream_u4(w4p + k8);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(w2[i]);
            wf[i * 2 + 0] = f.x; wf[i * 2 + 1] = f.y;
        }
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            uint4 x4 = reinterpret_cast<const uint4*>(sc_norm + (int64_t)b * D)[k8];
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
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
    if (lane == 0) {
        float bi = is_fp32_bias ? router_bias_f[e] : __bfloat162float(router_bias_b[e]);
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            float sg = sigmoidf_exact(acc[b]);
            out_sc[b * E + e] = sg;
            out_key[b * E + e] = sg + bi;
        }
    }
}

// 1-warp (32 threads) pure-register top-10 from 512 scores (16 elems/lane, 0 __syncthreads()!)
__global__ void router_topk10_from_scores_kernel(
    const float* __restrict__ in_sc,                // [B, 512]
    const float* __restrict__ in_key,               // [B, 512]
    int32_t* __restrict__ ids_out,                  // [B, 10]
    float* __restrict__ wts_out                     // [B, 10]
) {
    constexpr int E = 512, TOPK = 10;
    int b = blockIdx.x;
    int lane = threadIdx.x; // 32 threads = 1 warp!
    float r_sc[16];
    float r_key[16];
    const float* sc_p = in_sc + b * E;
    const float* ky_p = in_key + b * E;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = i * 32 + lane;
        r_sc[i] = sc_p[e];
        r_key[i] = ky_p[e];
    }

    float wsum = 0.0f;
    float twts[TOPK];
    int32_t tids[TOPK];
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = r_key[0];
        int32_t bi = lane;
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (r_key[i] > bv) { bv = r_key[i]; bi = i * 32 + lane; }
        }
        // Deterministic lowest-index tie-break across warp
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        tids[k] = bi;
        int owner_i = bi >> 5;
        float w_win = __shfl_sync(0xffffffffu, r_sc[owner_i], bi & 31);
        twts[k] = w_win;
        wsum += w_win;
        if ((bi & 31) == lane) r_key[owner_i] = -1e30f;
    }
    if (lane == 0) {
        float inv_w = MOE_ROUTED_SCALE / fmaxf(wsum, 1e-12f);
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            ids_out[b * TOPK + k] = tids[k];
            wts_out[b * TOPK + k] = twts[k] * inv_w;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Load-Balanced Fused Router [512,3072] BF16 + DownProj [768,3072] FP8 + TopK10 + FWHT-128 x_lat
//    448 CTAs x 4 warps = 1792 warps across 170 SMs:
//      - CTAs 0..255:   2 gate rows/CTA x 2 warps/row (each warp does 6 uint4s -> 192 k8!)
//      - CTAs 256..447: 4 down rows/CTA x 1 warp/row  (each warp does 6 uint4s -> 192 k16!)
// ---------------------------------------------------------------------------
template <int B_SZ, int STREAM_L2, bool USE_PDL = false>
__global__ void router_down_fused_kernel(
    const __nv_bfloat16* __restrict__ sc_norm,      // [B, 3072]
    const __nv_bfloat16* __restrict__ gate_w,       // [512, 3072] bf16
    const float* __restrict__ router_bias_f,
    const __nv_bfloat16* __restrict__ router_bias_b,
    int is_fp32_bias,
    const uint8_t* __restrict__ down_w_fp8,         // [768, 3072] fp8
    const float* __restrict__ down_row_scale,       // [768] fp32
    float* __restrict__ out_sc,                     // [B, 512]
    float* __restrict__ out_key,                    // [B, 512]
    __nv_bfloat16* __restrict__ x_lat_out           // [B, 768]
) {
    constexpr int D = 3072, E = 512, LAT = 768;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    zl::dev::pdl_wait<USE_PDL>();

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    if (blockIdx.x < 256) {
        int row_in_cta = warp_id >> 1;
        int half = warp_id & 1;
        int row = blockIdx.x * 2 + row_in_cta;
        const uint4* w4p = reinterpret_cast<const uint4*>(gate_w + (int64_t)row * D);
        int k_beg = half * 192 + lane;
        int k_end = half * 192 + 192;
        for (int k8 = k_beg; k8 < k_end; k8 += 32) {
            uint4 w4 = STREAM_L2 ? ld_stream_u4(w4p + k8) : w4p[k8];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(w2[i]);
                wf[i * 2 + 0] = f.x; wf[i * 2 + 1] = f.y;
            }
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                uint4 x4 = reinterpret_cast<const uint4*>(sc_norm + (int64_t)b * D)[k8];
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
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
        __shared__ float s_half[2][B_SZ];
        if (half == 1 && lane == 0) {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) s_half[row_in_cta][b] = acc[b];
        }
        __syncthreads();
        if (half == 0 && lane == 0) {
            float bi = is_fp32_bias ? router_bias_f[row] : __bfloat162float(router_bias_b[row]);
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                float sg = sigmoidf_exact(acc[b] + s_half[row_in_cta][b]);
                out_sc[b * E + row] = sg;
                out_key[b * E + row] = sg + bi;
            }
        }
    } else {
        int row = (blockIdx.x - 256) * 4 + warp_id;
        if (row < LAT) {
        const uint4* w_row = reinterpret_cast<const uint4*>(down_w_fp8 + (int64_t)row * D);
        for (int k16 = lane; k16 < (D >> 4); k16 += 32) {
            uint4 w4 = STREAM_L2 ? ld_stream_u4(w_row + k16) : w_row[k16];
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
                    const uint4 x4 = *reinterpret_cast<const uint4*>(sc_norm + (int64_t)b * D + k_off + q * 8);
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
        float rs = down_row_scale[row];
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) x_lat_out[(int64_t)b * LAT + row] = __float2bfloat16(acc[b] * rs);
        }
        }
    }
    pdl_launch_dependents<USE_PDL>();
}

__global__ void router_topk10_fwht_xlat_kernel(
    const float* __restrict__ in_sc,                // [B, 512]
    const float* __restrict__ in_key,               // [B, 512]
    const __nv_bfloat16* __restrict__ x_lat,        // [B, 768]
    const __nv_bfloat16* __restrict__ rht_t,        // [128, 128]
    int32_t* __restrict__ ids_out,                  // [B, 10]
    float* __restrict__ wts_out,                    // [B, 10]
    __nv_bfloat16* __restrict__ x_lat_rht_out       // [B, 768]
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 128 threads
    if (blk == 0) {
        if (tid >= 32) return;
        constexpr int E = 512, TOPK = 10;
        int lane = tid;
        float r_sc[16], r_key[16];
        const float* sc_p = in_sc + b * E;
        const float* ky_p = in_key + b * E;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = i * 32 + lane;
            r_sc[i] = sc_p[e];
            r_key[i] = ky_p[e];
        }
        float wsum = 0.0f;
        float twts[TOPK];
        int32_t tids[TOPK];
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float bv = r_key[0];
            int32_t bi = lane;
            #pragma unroll
            for (int i = 1; i < 16; ++i) {
                if (r_key[i] > bv) { bv = r_key[i]; bi = i * 32 + lane; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            tids[k] = bi;
            int owner_i = bi >> 5;
            float w_win = __shfl_sync(0xffffffffu, r_sc[owner_i], bi & 31);
            twts[k] = w_win;
            wsum += w_win;
            if ((bi & 31) == lane) r_key[owner_i] = -1e30f;
        }
        if (lane == 0) {
            float inv_w = MOE_ROUTED_SCALE / fmaxf(wsum, 1e-12f);
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                ids_out[b * TOPK + k] = tids[k];
                wts_out[b * TOPK + k] = twts[k] * inv_w;
            }
        }
    } else {
        int seg = blk - 1; // 0..5
        __shared__ float s_h[128];
        float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
        int64_t off = (int64_t)b * 768 + seg * 128 + tid;
        float v = __bfloat162float(x_lat[off]) * sgn;
        #pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            float peer = __shfl_xor_sync(0xffffffffu, v, st);
            v = ((tid & st) == 0) ? (v + peer) : (peer - v);
        }
        s_h[tid] = v;
        __syncthreads();
        float p32 = s_h[tid ^ 32];
        float v32 = ((tid & 32) == 0) ? (v + p32) : (p32 - v);
        __syncthreads();
        s_h[tid] = v32;
        __syncthreads();
        float p64 = s_h[tid ^ 64];
        v = ((tid & 64) == 0) ? (v32 + p64) : (p64 - v32);
        x_lat_rht_out[off] = __float2bfloat16(v * 0.08838834764831845f);
    }
}

// ---------------------------------------------------------------------------
// 8. Fused DSA Indexer LayerNorm + 3 BF16 Projections + K-LayerNorm (3 launches vs 56!)
// ---------------------------------------------------------------------------
__global__ void layernorm_bf16_3072_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    float eps
) {
    // Register-resident 384-thread (12 warps x uint4 = 3072 exact!, 0 B dynamic SMEM!)
    constexpr int D = 3072;
    int b = blockIdx.x;
    int tid = threadIdx.x; // 384
    __shared__ float ws[12];

    uint4 xv = reinterpret_cast<const uint4*>(x + (int64_t)b * D)[tid];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float v[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xp[j]);
        v[j * 2 + 0] = xf.x;
        v[j * 2 + 1] = xf.y;
        lsum += xf.x + xf.y;
    }
    lsum = warp_reduce_sum(lsum);
    if ((tid & 31) == 0) ws[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 12) ? ws[tid] : 0.0f;
        s = warp_reduce_sum(s);
        if (tid == 0) ws[0] = s / (float)D;
    }
    __syncthreads();
    float mean = ws[0];
    __syncthreads();
    float lvar = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] -= mean;
        lvar = fmaf(v[j], v[j], lvar);
    }
    lvar = warp_reduce_sum(lvar);
    if ((tid & 31) == 0) ws[tid >> 5] = lvar;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 12) ? ws[tid] : 0.0f;
        s = warp_reduce_sum(s);
        if (tid == 0) ws[0] = rsqrtf(s / (float)D + eps);
    }
    __syncthreads();
    float inv = ws[0];
    uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
    uint4 bv = reinterpret_cast<const uint4*>(bias)[tid];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    __nv_bfloat162 out2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wp[j]);
        float2 bf = __bfloat1622float2(bp[j]);
        out2[j] = __floats2bfloat162_rn(
            v[j * 2 + 0] * inv * wf.x + bf.x,
            v[j * 2 + 1] * inv * wf.y + bf.y);
    }
    reinterpret_cast<uint4*>(out + (int64_t)b * D)[tid] = *reinterpret_cast<uint4*>(out2);
}

template <int B_SZ>
__global__ void dsa_idx_proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ qn,         // [B, 3072]
    const __nv_bfloat16* __restrict__ hn,         // [B, 3072]
    const __nv_bfloat16* __restrict__ wq_b,       // [512, 3072]
    const __nv_bfloat16* __restrict__ wk,         // [128, 3072]
    const __nv_bfloat16* __restrict__ wproj,      // [4, 3072]
    float idx_scale,
    __nv_bfloat16* __restrict__ q_idx_out,        // [B, 512]
    __nv_bfloat16* __restrict__ k_idx_out,        // [B, 128]
    float* __restrict__ w_idx_out                 // [B, 4]
) {
    constexpr int D = 3072, NQ = 512, NK = 128, NW = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int grow = blockIdx.x * 4 + warp_id;
    if (grow >= NQ + NK + NW) return;

    const __nv_bfloat16* x_src;
    const uint4* w4p;
    int row;
    if (grow < NQ) { row = grow; x_src = qn; w4p = reinterpret_cast<const uint4*>(wq_b + (int64_t)row * D); }
    else if (grow < NQ + NK) { row = grow - NQ; x_src = hn; w4p = reinterpret_cast<const uint4*>(wk + (int64_t)row * D); }
    else { row = grow - (NQ + NK); x_src = hn; w4p = reinterpret_cast<const uint4*>(wproj + (int64_t)row * D); }

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k8 = lane; k8 < (D >> 3); k8 += 32) {
        uint4 w4 = w4p[k8];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(w2[i]);
            wf[i * 2 + 0] = f.x; wf[i * 2 + 1] = f.y;
        }
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            uint4 x4 = reinterpret_cast<const uint4*>(x_src + (int64_t)b * D)[k8];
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
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
    if (lane == 0) {
        if (grow < NQ) {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) q_idx_out[(int64_t)b * NQ + row] = __float2bfloat16(acc[b]);
        } else if (grow < NQ + NK) {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) k_idx_out[(int64_t)b * NK + row] = __float2bfloat16(acc[b]);
        } else {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) w_idx_out[(int64_t)b * NW + row] = acc[b] * idx_scale;
        }
    }
}

__global__ void layernorm_bf16_128_inpl_kernel(
    __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 128 threads = 4 warps
    __shared__ float ws[4];
    float v = __bfloat162float(k_idx[(int64_t)b * 128 + tid]);
    float wm = warp_reduce_sum(v);
    if ((tid & 31) == 0) ws[tid >> 5] = wm;
    __syncthreads();
    float mean = (ws[0] + ws[1] + ws[2] + ws[3]) * (1.0f / 128.0f);
    __syncthreads();
    float c = v - mean;
    float wv = warp_reduce_sum(c * c);
    if ((tid & 31) == 0) ws[tid >> 5] = wv;
    __syncthreads();
    float inv = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) * (1.0f / 128.0f) + eps);
    k_idx[(int64_t)b * 128 + tid] = __float2bfloat16(c * inv * __bfloat162float(w[tid]) + __bfloat162float(bias[tid]));
}

void router_scratch_ensure(float** sc_p, float** key_p) {
    static float* g_sc = nullptr;
    static float* g_key = nullptr;
    if (g_sc == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_sc));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_key));
        cudaError_t e0 = cudaMalloc(&g_sc, 32 * 512 * sizeof(float));
        cudaError_t e1 = cudaMalloc(&g_key, 32 * 512 * sizeof(float));
        ZL_CHECK((e0 == cudaSuccess && e1 == cudaSuccess), "router_scratch_ensure cudaMalloc failed: ");
    }
    *sc_p = g_sc;
    *key_p = g_key;
}

// ---------------------------------------------------------------------------
// 9. Native sm_120a Tensor-Core mma.sync.aligned.m16n8k16 GEMM (gdp_qkvg B in {4, 8})
//    Strictly warp-level mma.sync + SMEM (NO tcgen05/TMEM!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint2 ld_stream_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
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

__device__ __forceinline__ uint32_t pack_fp4x2_sc_bf16x2(uint8_t p2, float sc) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)p2, __NV_E2M1);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<uint32_t*>(&bf2);
}

__device__ __forceinline__ uint4 ld_l2p_u4_d(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t cvt_fp8x2_bf16x2_d(uint16_t u16) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u16, __NV_E4M3);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t pick_u4_lane(uint4 v, int src, int tid4) {
    uint32_t r0 = __shfl_sync(0xffffffffu, v.x, src);
    uint32_t r1 = __shfl_sync(0xffffffffu, v.y, src);
    uint32_t r2 = __shfl_sync(0xffffffffu, v.z, src);
    uint32_t r3 = __shfl_sync(0xffffffffu, v.w, src);
    return (tid4 == 0) ? r0 : ((tid4 == 1) ? r1 : ((tid4 == 2) ? r2 : r3));
}

// Reusable 16 MiB FP32 scratch for Split-K TC projections (N <= 16384, B <= 32, KSPLIT <= 8)
float* tc_splitk_scratch_ensure() {
    static float* g_sk_part = nullptr;
    if (g_sk_part == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_sk_part));
        cudaError_t e = cudaMalloc(&g_sk_part, (size_t)8 * 32 * 16384 * sizeof(float));
        ZL_CHECK((e == cudaSuccess), "tc_splitk_scratch_ensure cudaMalloc failed: ");
    }
    return g_sk_part;
}

// Dedicated 4 MiB FP32 scratch for concurrent stream-2 Split-K TC projections (N <= 4096, B <= 32, KSPLIT <= 8)
float* tc_splitk_aux_scratch_ensure() {
    static float* g_sk_aux = nullptr;
    if (g_sk_aux == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_sk_aux));
        cudaError_t e = cudaMalloc(&g_sk_aux, (size_t)8 * 32 * 4096 * sizeof(float));
        ZL_CHECK((e == cudaSuccess), "tc_splitk_aux_scratch_ensure cudaMalloc failed: ");
    }
    return g_sk_aux;
}

// Templated 2-warp (624x64, winner B=4) / 4-warp (312x128, winner B>=8) SMEM s_x + Pipelined uint4 TC GEMM for gdp_qkvg:
// weights streamed via ld.global.nc.L1::no_allocate.L2::256B.v4.u32, coalesced uint4 s_x[B][68] (24 syncs total!).
template <int B_SZ, int WARPS>
__global__ void gdp_qkvg_db_tc_b48_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q_pay, const uint8_t* __restrict__ q_sc, const float* __restrict__ q_gs,
    const uint8_t* __restrict__ k_pay, const uint8_t* __restrict__ k_sc, const float* __restrict__ k_gs,
    const uint8_t* __restrict__ v_pay, const uint8_t* __restrict__ v_sc, const float* __restrict__ v_gs,
    const uint8_t* __restrict__ g_pay, const uint8_t* __restrict__ g_sc, const float* __restrict__ g_gs,
    const __nv_bfloat16* __restrict__ d_w,
    const __nv_bfloat16* __restrict__ b_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ g_out,
    __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ b_out
) {
    constexpr int K = 3072, NQ = 3072, NK = 9216, NV = 4608, NG = 1536, ND = 24, NB = 72;
    constexpr int NT = (B_SZ + 7) / 8;
    constexpr int ROWS_CTA = WARPS * 16;
    constexpr int CQ = NQ / ROWS_CTA, CK = NK / ROWS_CTA, CV = NV / ROWS_CTA, CG = NG / ROWS_CTA;
    constexpr int NV_BLKS = CQ + CK + CV + CG;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    if (blockIdx.x < NV_BLKS) {
        const uint8_t* pay; const uint8_t* sc; float gs; int n_cur; int blk_loc; __nv_bfloat16* dst;
        if (blockIdx.x < CQ) {
            pay = q_pay; sc = q_sc; gs = *q_gs; n_cur = NQ; blk_loc = blockIdx.x; dst = q_out;
        } else if (blockIdx.x < CQ + CK) {
            pay = k_pay; sc = k_sc; gs = *k_gs; n_cur = NK; blk_loc = blockIdx.x - CQ; dst = k_out;
        } else if (blockIdx.x < CQ + CK + CV) {
            pay = v_pay; sc = v_sc; gs = *v_gs; n_cur = NV; blk_loc = blockIdx.x - (CQ + CK); dst = v_out;
        } else {
            pay = g_pay; sc = g_sc; gs = *g_gs; n_cur = NG; blk_loc = blockIdx.x - (CQ + CK + CV); dst = g_out;
        }
        int gid = lane >> 2;
        int tid4 = lane & 3;
        int r0 = blk_loc * ROWS_CTA + warp_id * 16 + gid;
        int r1 = r0 + 8;
        __shared__ uint32_t s_x[B_SZ][68];
        float d0[NT], d1[NT], d2[NT], d3[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { d0[t] = 0.0f; d1[t] = 0.0f; d2[t] = 0.0f; d3[t] = 0.0f; }
        const uint8_t* pay0 = pay + (int64_t)r0 * (K >> 1);
        const uint8_t* pay1 = pay + (int64_t)r1 * (K >> 1);
        const uint16_t* sc0_16 = reinterpret_cast<const uint16_t*>(sc + (int64_t)r0 * (K >> 4));
        const uint16_t* sc1_16 = reinterpret_cast<const uint16_t*>(sc + (int64_t)r1 * (K >> 4));
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

        constexpr int K_STEPS = K / 128; // 24
        uint4 w0_cur = ld_l2p_u4_d(pay0 + tid4 * 16);
        uint4 w1_cur = ld_l2p_u4_d(pay1 + tid4 * 16);
        uint16_t s0_cur = sc0_16[tid4];
        uint16_t s1_cur = sc1_16[tid4];

        #pragma unroll 1
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int x_k0 = ks * 64;
            for (int idx = tid; idx < B_SZ * 16; idx += WARPS * 32) {
                int b = idx >> 4, q = idx & 15;
                *reinterpret_cast<uint4*>(&s_x[b][q * 4]) =
                    *reinterpret_cast<const uint4*>(x_u32 + (int64_t)b * (K >> 1) + x_k0 + q * 4);
            }
            __syncthreads();
            uint4 w0_nxt, w1_nxt;
            uint16_t s0_nxt = 0, s1_nxt = 0;
            if (ks + 1 < K_STEPS) {
                int kn = (ks + 1) * 128;
                w0_nxt = ld_l2p_u4_d(pay0 + (kn >> 1) + tid4 * 16);
                w1_nxt = ld_l2p_u4_d(pay1 + (kn >> 1) + tid4 * 16);
                s0_nxt = sc0_16[(kn >> 5) + tid4];
                s1_nxt = sc1_16[(kn >> 5) + tid4];
            }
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
                    uint32_t a0 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 0] >> sh) & 0xFFu), sc0);
                    uint32_t a2 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 1] >> sh) & 0xFFu), sc0);
                    uint32_t a1 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 0] >> sh) & 0xFFu), sc1);
                    uint32_t a3 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 1] >> sh) & 0xFFu), sc1);
                    int so = sb * 16 + hh * 8 + tid4;
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        int bi = t * 8 + gid;
                        uint32_t b0 = (bi < B_SZ) ? s_x[bi][so]     : 0u;
                        uint32_t b1 = (bi < B_SZ) ? s_x[bi][so + 4] : 0u;
                        mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            w0_cur = w0_nxt; w1_cur = w1_nxt;
            s0_cur = s0_nxt; s1_cur = s1_nxt;
            if (ks + 1 < K_STEPS) __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int bc0 = t * 8 + tid4 * 2;
            int bc1 = bc0 + 1;
            if (bc0 < B_SZ) {
                dst[(int64_t)bc0 * n_cur + r0] = __float2bfloat16(d0[t] * gs);
                dst[(int64_t)bc0 * n_cur + r1] = __float2bfloat16(d2[t] * gs);
            }
            if (bc1 < B_SZ) {
                dst[(int64_t)bc1 * n_cur + r0] = __float2bfloat16(d1[t] * gs);
                dst[(int64_t)bc1 * n_cur + r1] = __float2bfloat16(d3[t] * gs);
            }
        }
    } else {
        int sub = (blockIdx.x - NV_BLKS) * WARPS + warp_id;
        if (sub >= ND + NB) return;
        const __nv_bfloat16* w_row; int row; int n_cur; __nv_bfloat16* dst;
        if (sub < ND) { row = sub; w_row = d_w + (int64_t)row * K; n_cur = ND; dst = d_out; }
        else { row = sub - ND; w_row = b_w + (int64_t)row * K; n_cur = NB; dst = b_out; }
        const uint4* w4p = reinterpret_cast<const uint4*>(w_row);
        float acc[B_SZ];
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;
        for (int k8 = lane; k8 < (K >> 3); k8 += 32) {
            uint4 w4 = w4p[k8];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(w2[i]);
                wf[i * 2 + 0] = f.x; wf[i * 2 + 1] = f.y;
            }
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                uint4 x4 = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)b * K) + k8);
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
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
        if (lane == 0) {
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) dst[(int64_t)b * n_cur + row] = __float2bfloat16(acc[b]);
        }
    }
}

// Split-K + SMEM s_x NVFP4 TC GEMM (2.1-5.0x faster on N <= 16384!)
template <int B_SZ, int KSPLIT, int STREAM_L2>
__global__ void nvfp4_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ pay, const uint8_t* __restrict__ sc,
    float* __restrict__ part, int N, int K
) {
    constexpr int NT = (B_SZ + 7) / 8;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r0 = blockIdx.x * 32 + wid * 16 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    int r0s = v0 ? r0 : 0, r1s = v1 ? r1 : 0;
    int sp = blockIdx.y;
    int k_per = K / KSPLIT;
    int k_beg = sp * k_per;
    int k_steps = k_per >> 7;

    __shared__ uint32_t s_x[B_SZ][68];
    float d0[NT] = {}, d1[NT] = {}, d2[NT] = {}, d3[NT] = {};
    const uint8_t* p0 = pay + (int64_t)r0s * (K >> 1) + (k_beg >> 1);
    const uint8_t* p1 = pay + (int64_t)r1s * (K >> 1) + (k_beg >> 1);
    const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(sc + (int64_t)r0s * (K >> 4) + (k_beg >> 4));
    const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(sc + (int64_t)r1s * (K >> 4) + (k_beg >> 4));
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

    uint4 w0c = STREAM_L2 ? ld_l2p_u4_d(p0 + tid4 * 16) : *reinterpret_cast<const uint4*>(p0 + tid4 * 16);
    uint4 w1c = STREAM_L2 ? ld_l2p_u4_d(p1 + tid4 * 16) : *reinterpret_cast<const uint4*>(p1 + tid4 * 16);
    uint16_t s0c = sc0[tid4], s1c = sc1[tid4];

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        int x_k0 = (k_beg >> 1) + ks * 64;
        for (int idx = tid; idx < B_SZ * 16; idx += 64) {
            int b = idx >> 4, q = idx & 15;
            *reinterpret_cast<uint4*>(&s_x[b][q * 4]) =
                *reinterpret_cast<const uint4*>(x_u32 + (int64_t)b * (K >> 1) + x_k0 + q * 4);
        }
        __syncthreads();
        uint4 w0n, w1n; uint16_t s0n = 0, s1n = 0;
        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 128;
            w0n = STREAM_L2 ? ld_l2p_u4_d(p0 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(p0 + (kn >> 1) + tid4 * 16);
            w1n = STREAM_L2 ? ld_l2p_u4_d(p1 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(p1 + (kn >> 1) + tid4 * 16);
            s0n = sc0[(kn >> 5) + tid4]; s1n = sc1[(kn >> 5) + tid4];
        }
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int src = (lane & ~3) | sb;
            uint32_t w0s[4] = {__shfl_sync(0xffffffffu, w0c.x, src), __shfl_sync(0xffffffffu, w0c.y, src),
                               __shfl_sync(0xffffffffu, w0c.z, src), __shfl_sync(0xffffffffu, w0c.w, src)};
            uint32_t w1s[4] = {__shfl_sync(0xffffffffu, w1c.x, src), __shfl_sync(0xffffffffu, w1c.y, src),
                               __shfl_sync(0xffffffffu, w1c.z, src), __shfl_sync(0xffffffffu, w1c.w, src)};
            uint32_t s0s = __shfl_sync(0xffffffffu, (uint32_t)s0c, src);
            uint32_t s1s = __shfl_sync(0xffffffffu, (uint32_t)s1c, src);
            int sh = tid4 * 8;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                __half_raw h0 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((s0s >> (hh * 8)) & 0xFFu), __NV_E4M3);
                __half_raw h1 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((s1s >> (hh * 8)) & 0xFFu), __NV_E4M3);
                float f0 = __half2float(*reinterpret_cast<__half*>(&h0));
                float f1 = __half2float(*reinterpret_cast<__half*>(&h1));
                uint32_t a0 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2] >> sh) & 0xFFu), f0);
                uint32_t a2 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 1] >> sh) & 0xFFu), f0);
                uint32_t a1 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2] >> sh) & 0xFFu), f1);
                uint32_t a3 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 1] >> sh) & 0xFFu), f1);
                int so = sb * 16 + hh * 8 + tid4;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    int bi = t * 8 + gid;
                    uint32_t b0 = (bi < B_SZ) ? s_x[bi][so]     : 0u;
                    uint32_t b1 = (bi < B_SZ) ? s_x[bi][so + 4] : 0u;
                    mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        w0c = w0n; w1c = w1n; s0c = s0n; s1c = s1n;
        if (ks + 1 < k_steps) __syncthreads();
    }
    float* dst = part + (int64_t)sp * B_SZ * N;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int bc0 = t * 8 + tid4 * 2, bc1 = bc0 + 1;
        if (bc0 < B_SZ) {
            if (v0) dst[bc0 * N + r0] = d0[t];
            if (v1) dst[bc0 * N + r1] = d2[t];
        }
        if (bc1 < B_SZ) {
            if (v0) dst[bc1 * N + r0] = d1[t];
            if (v1) dst[bc1 * N + r1] = d3[t];
        }
    }
}

// Split-K + SMEM s_x FP8 TC GEMM (3.6-5.9x faster on N <= 16384!)
template <int B_SZ, int KSPLIT, int STREAM_L2>
__global__ void fp8_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
    float* __restrict__ part, int N, int K
) {
    constexpr int NT = (B_SZ + 7) / 8;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r0 = blockIdx.x * 32 + wid * 16 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    int r0s = v0 ? r0 : 0, r1s = v1 ? r1 : 0;
    int sp = blockIdx.y;
    int k_per = K / KSPLIT, k_beg = sp * k_per, k_steps = k_per >> 6;
    __shared__ uint32_t s_x[B_SZ][36];
    float d0[NT] = {}, d1[NT] = {}, d2[NT] = {}, d3[NT] = {};
    const uint8_t* w0 = w + (int64_t)r0s * K + k_beg;
    const uint8_t* w1 = w + (int64_t)r1s * K + k_beg;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);
    uint4 v0c = STREAM_L2 ? ld_l2p_u4_d(w0 + tid4 * 16) : *reinterpret_cast<const uint4*>(w0 + tid4 * 16);
    uint4 v1c = STREAM_L2 ? ld_l2p_u4_d(w1 + tid4 * 16) : *reinterpret_cast<const uint4*>(w1 + tid4 * 16);
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        int x_k0 = (k_beg >> 1) + ks * 32;
        for (int idx = tid; idx < B_SZ * 8; idx += 64) {
            int b = idx >> 3, q = idx & 7;
            *reinterpret_cast<uint4*>(&s_x[b][q * 4]) =
                *reinterpret_cast<const uint4*>(x_u32 + (int64_t)b * (K >> 1) + x_k0 + q * 4);
        }
        __syncthreads();
        uint4 v0n, v1n;
        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 64;
            v0n = STREAM_L2 ? ld_l2p_u4_d(w0 + kn + tid4 * 16) : *reinterpret_cast<const uint4*>(w0 + kn + tid4 * 16);
            v1n = STREAM_L2 ? ld_l2p_u4_d(w1 + kn + tid4 * 16) : *reinterpret_cast<const uint4*>(w1 + kn + tid4 * 16);
        }
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int src = (lane & ~3) | blk;
            uint32_t f0[4] = {__shfl_sync(0xffffffffu, v0c.x, src), __shfl_sync(0xffffffffu, v0c.y, src),
                              __shfl_sync(0xffffffffu, v0c.z, src), __shfl_sync(0xffffffffu, v0c.w, src)};
            uint32_t f1[4] = {__shfl_sync(0xffffffffu, v1c.x, src), __shfl_sync(0xffffffffu, v1c.y, src),
                              __shfl_sync(0xffffffffu, v1c.z, src), __shfl_sync(0xffffffffu, v1c.w, src)};
            int sh = (tid4 & 1) * 16;
            uint32_t a0 = cvt_fp8x2_bf16x2_d((uint16_t)((f0[tid4 >> 1] >> sh) & 0xFFFFu));
            uint32_t a2 = cvt_fp8x2_bf16x2_d((uint16_t)((f0[(tid4 >> 1) + 2] >> sh) & 0xFFFFu));
            uint32_t a1 = cvt_fp8x2_bf16x2_d((uint16_t)((f1[tid4 >> 1] >> sh) & 0xFFFFu));
            uint32_t a3 = cvt_fp8x2_bf16x2_d((uint16_t)((f1[(tid4 >> 1) + 2] >> sh) & 0xFFFFu));
            int so = blk * 8 + tid4;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int bi = t * 8 + gid;
                uint32_t b0 = (bi < B_SZ) ? s_x[bi][so]     : 0u;
                uint32_t b1 = (bi < B_SZ) ? s_x[bi][so + 4] : 0u;
                mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
            }
        }
        v0c = v0n; v1c = v1n;
        if (ks + 1 < k_steps) __syncthreads();
    }
    float* dst = part + (int64_t)sp * B_SZ * N;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int bc0 = t * 8 + tid4 * 2, bc1 = bc0 + 1;
        if (bc0 < B_SZ) {
            if (v0) dst[bc0 * N + r0] = d0[t];
            if (v1) dst[bc0 * N + r1] = d2[t];
        }
        if (bc1 < B_SZ) {
            if (v0) dst[bc1 * N + r0] = d1[t];
            if (v1) dst[bc1 * N + r1] = d3[t];
        }
    }
}

// Unified deterministic Split-K epilogue (handles NVFP4 gs*ch_scale, FP8 row_scale, act_mode, residual, wide_write!)
template <int KSPLIT>
__global__ void tc_splitk_epilogue_kernel(
    const float* __restrict__ part,
    const float* __restrict__ gs_ptr,
    const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ w_logit_f,
    const __nv_bfloat16* __restrict__ w_logit_b,
    const float* __restrict__ r_logit_f,
    const __nv_bfloat16* __restrict__ r_logit_b,
    int is_fp32_logit,
    int N, int B, int act_mode, int do_wide_write
) {
    int b = blockIdx.y;
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= N) return;
    float s = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < KSPLIT; ++sp) s += part[((int64_t)sp * B + b) * N + r];
    float eff_gs = (gs_ptr ? (*gs_ptr) : 1.0f) * (row_scale ? row_scale[r] : 1.0f);
    float u = s * eff_gs;
    if (do_wide_write) {
        if (res) u += __bfloat162float(res[(int64_t)b * N + r]);
        float ub = bf16_round(u);
        __nv_bfloat16* sb = out + (int64_t)b * 3 * N;
        #pragma unroll
        for (int st_i = 0; st_i < 3; ++st_i) {
            float wl = is_fp32_logit ? w_logit_f[st_i] : __bfloat162float(w_logit_b[st_i]);
            float rl = is_fp32_logit ? r_logit_f[st_i] : __bfloat162float(r_logit_b[st_i]);
            float ws = bf16_round(2.0f * sigmoidf_exact(wl));
            float ret = bf16_round(1.0f - WIDE_MAX_FORGET * sigmoidf_exact(-rl));
            float cur = __bfloat162float(sb[st_i * N + r]);
            sb[st_i * N + r] = __float2bfloat16(cur * ret + ub * ws);
        }
    } else {
        if (act_mode == 1) u = clamped_relu2_bf16(u);
        else if (act_mode == 2 && res) u += __bfloat162float(res[(int64_t)b * N + r]);
        out[(int64_t)b * N + r] = __float2bfloat16(u);
    }
}

// Zero-SMEM Pipelined uint4 NVFP4 TC GEMM (B in {4,8,16,24,32}, WARPS in {1,2,4})
// Fuses ch_scale, act_mode, residual, AND wide_write directly in epilogue!
template <int B_SZ, int WARPS, int STREAM_L2>
__global__ void nvfp4_tc_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ pay, const uint8_t* __restrict__ sc, const float* __restrict__ gs_ptr,
    const float* __restrict__ ch_scale, const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ w_logit_f,
    const __nv_bfloat16* __restrict__ w_logit_b,
    const float* __restrict__ r_logit_f,
    const __nv_bfloat16* __restrict__ r_logit_b,
    int is_fp32_logit,
    int N, int K, int act_mode, int do_wide_write
) {
    constexpr int NT = (B_SZ + 7) / 8;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r0 = blockIdx.x * (WARPS * 16) + warp_id * 16 + gid;
    int r1 = r0 + 8;
    int r0s = (r0 < N) ? r0 : (N - 1);
    int r1s = (r1 < N) ? r1 : r0s;

    float d0[NT], d1[NT], d2[NT], d3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { d0[t] = 0.0f; d1[t] = 0.0f; d2[t] = 0.0f; d3[t] = 0.0f; }
    float gs = *gs_ptr;
    const uint8_t* pay0 = pay + (int64_t)r0s * (K >> 1);
    const uint8_t* pay1 = pay + (int64_t)r1s * (K >> 1);
    const uint16_t* sc0_16 = reinterpret_cast<const uint16_t*>(sc + (int64_t)r0s * (K >> 4));
    const uint16_t* sc1_16 = reinterpret_cast<const uint16_t*>(sc + (int64_t)r1s * (K >> 4));
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

    int k_steps = K >> 7;
    uint4 w0_cur = STREAM_L2 ? ld_l2p_u4_d(pay0 + tid4 * 16) : *reinterpret_cast<const uint4*>(pay0 + tid4 * 16);
    uint4 w1_cur = STREAM_L2 ? ld_l2p_u4_d(pay1 + tid4 * 16) : *reinterpret_cast<const uint4*>(pay1 + tid4 * 16);
    uint16_t s0_cur = sc0_16[tid4];
    uint16_t s1_cur = sc1_16[tid4];

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        uint4 w0_nxt, w1_nxt;
        uint16_t s0_nxt = 0, s1_nxt = 0;
        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 128;
            w0_nxt = STREAM_L2 ? ld_l2p_u4_d(pay0 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(pay0 + (kn >> 1) + tid4 * 16);
            w1_nxt = STREAM_L2 ? ld_l2p_u4_d(pay1 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(pay1 + (kn >> 1) + tid4 * 16);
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
                uint32_t a0 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 0] >> sh) & 0xFFu), sc0);
                uint32_t a2 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 1] >> sh) & 0xFFu), sc0);
                uint32_t a1 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 0] >> sh) & 0xFFu), sc1);
                uint32_t a3 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 1] >> sh) & 0xFFu), sc1);
                int xo = k_u32 + sb * 16 + hh * 8;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    int bi = t * 8 + gid;
                    uint32_t b0 = (bi < B_SZ) ? __ldg(x_u32 + (int64_t)bi * (K >> 1) + xo)     : 0u;
                    uint32_t b1 = (bi < B_SZ) ? __ldg(x_u32 + (int64_t)bi * (K >> 1) + xo + 4) : 0u;
                    mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        w0_cur = w0_nxt; w1_cur = w1_nxt;
        s0_cur = s0_nxt; s1_cur = s1_nxt;
    }

    float cs0 = (ch_scale && r0 < N) ? ch_scale[r0] : 1.0f;
    float cs1 = (ch_scale && r1 < N) ? ch_scale[r1] : 1.0f;
    float w_s[3], ret_s[3];
    if (do_wide_write) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            float wl = is_fp32_logit ? w_logit_f[s] : __bfloat162float(w_logit_b[s]);
            float rl = is_fp32_logit ? r_logit_f[s] : __bfloat162float(r_logit_b[s]);
            w_s[s] = bf16_round(2.0f * sigmoidf_exact(wl));
            ret_s[s] = bf16_round(1.0f - WIDE_MAX_FORGET * sigmoidf_exact(-rl));
        }
    }
    auto epilogue = [&](float v, int bc, int rr, float cs) {
        float u = v * gs * cs;
        if (do_wide_write) {
            if (res) u += __bfloat162float(res[(int64_t)bc * N + rr]);
            float ub = bf16_round(u);
            __nv_bfloat16* sb = out + (int64_t)bc * 3 * N;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float cur = __bfloat162float(sb[s * N + rr]);
                sb[s * N + rr] = __float2bfloat16(cur * ret_s[s] + ub * w_s[s]);
            }
        } else {
            if (act_mode == 1) u = clamped_relu2_bf16(u);
            else if (act_mode == 2 && res) u += __bfloat162float(res[(int64_t)bc * N + rr]);
            out[(int64_t)bc * N + rr] = __float2bfloat16(u);
        }
    };
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int bc0 = t * 8 + tid4 * 2;
        int bc1 = bc0 + 1;
        if (bc0 < B_SZ) {
            if (r0 < N) epilogue(d0[t], bc0, r0, cs0);
            if (r1 < N) epilogue(d2[t], bc0, r1, cs1);
        }
        if (bc1 < B_SZ) {
            if (r0 < N) epilogue(d1[t], bc1, r0, cs0);
            if (r1 < N) epilogue(d3[t], bc1, r1, cs1);
        }
    }
}

// Zero-SMEM Pipelined uint4 FP8 TC GEMM (B in {4,8,16,24,32}, WARPS in {1,2,4})
// Fuses act_mode, residual, AND wide_write directly in epilogue!
template <int B_SZ, int WARPS, int STREAM_L2>
__global__ void fp8_tc_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8, const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ w_logit_f,
    const __nv_bfloat16* __restrict__ w_logit_b,
    const float* __restrict__ r_logit_f,
    const __nv_bfloat16* __restrict__ r_logit_b,
    int is_fp32_logit,
    int N, int K, int act_mode, int do_wide_write
) {
    constexpr int NT = (B_SZ + 7) / 8;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r0 = blockIdx.x * (WARPS * 16) + warp_id * 16 + gid;
    int r1 = r0 + 8;
    int r0s = (r0 < N) ? r0 : (N - 1);
    int r1s = (r1 < N) ? r1 : r0s;

    float d0[NT], d1[NT], d2[NT], d3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { d0[t] = 0.0f; d1[t] = 0.0f; d2[t] = 0.0f; d3[t] = 0.0f; }
    const uint8_t* w0_p = w_fp8 + (int64_t)r0s * K;
    const uint8_t* w1_p = w_fp8 + (int64_t)r1s * K;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

    int k_steps = K >> 6;
    uint4 v0_cur = STREAM_L2 ? ld_l2p_u4_d(w0_p + tid4 * 16) : *reinterpret_cast<const uint4*>(w0_p + tid4 * 16);
    uint4 v1_cur = STREAM_L2 ? ld_l2p_u4_d(w1_p + tid4 * 16) : *reinterpret_cast<const uint4*>(w1_p + tid4 * 16);

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        uint4 v0_nxt, v1_nxt;
        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 64;
            v0_nxt = STREAM_L2 ? ld_l2p_u4_d(w0_p + kn + tid4 * 16) : *reinterpret_cast<const uint4*>(w0_p + kn + tid4 * 16);
            v1_nxt = STREAM_L2 ? ld_l2p_u4_d(w1_p + kn + tid4 * 16) : *reinterpret_cast<const uint4*>(w1_p + kn + tid4 * 16);
        }
        int k_u32 = ks * 32 + tid4;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int src = (lane & ~3) | blk;
            uint32_t f0[4] = {
                __shfl_sync(0xffffffffu, v0_cur.x, src), __shfl_sync(0xffffffffu, v0_cur.y, src),
                __shfl_sync(0xffffffffu, v0_cur.z, src), __shfl_sync(0xffffffffu, v0_cur.w, src)};
            uint32_t f1[4] = {
                __shfl_sync(0xffffffffu, v1_cur.x, src), __shfl_sync(0xffffffffu, v1_cur.y, src),
                __shfl_sync(0xffffffffu, v1_cur.z, src), __shfl_sync(0xffffffffu, v1_cur.w, src)};
            uint32_t p0_lo = f0[tid4 >> 1];
            uint32_t p0_hi = f0[(tid4 >> 1) + 2];
            uint32_t p1_lo = f1[tid4 >> 1];
            uint32_t p1_hi = f1[(tid4 >> 1) + 2];
            int sh = (tid4 & 1) * 16;
            uint32_t a0 = cvt_fp8x2_bf16x2_d((uint16_t)((p0_lo >> sh) & 0xFFFFu));
            uint32_t a2 = cvt_fp8x2_bf16x2_d((uint16_t)((p0_hi >> sh) & 0xFFFFu));
            uint32_t a1 = cvt_fp8x2_bf16x2_d((uint16_t)((p1_lo >> sh) & 0xFFFFu));
            uint32_t a3 = cvt_fp8x2_bf16x2_d((uint16_t)((p1_hi >> sh) & 0xFFFFu));
            int xo = k_u32 + blk * 8;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int bi = t * 8 + gid;
                uint32_t b0 = (bi < B_SZ) ? __ldg(x_u32 + (int64_t)bi * (K >> 1) + xo)     : 0u;
                uint32_t b1 = (bi < B_SZ) ? __ldg(x_u32 + (int64_t)bi * (K >> 1) + xo + 4) : 0u;
                mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
            }
        }
        v0_cur = v0_nxt; v1_cur = v1_nxt;
    }

    float rs0 = (r0 < N) ? row_scale[r0] : 1.0f;
    float rs1 = (r1 < N) ? row_scale[r1] : 1.0f;
    float w_s[3], ret_s[3];
    if (do_wide_write) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            float wl = is_fp32_logit ? w_logit_f[s] : __bfloat162float(w_logit_b[s]);
            float rl = is_fp32_logit ? r_logit_f[s] : __bfloat162float(r_logit_b[s]);
            w_s[s] = bf16_round(2.0f * sigmoidf_exact(wl));
            ret_s[s] = bf16_round(1.0f - WIDE_MAX_FORGET * sigmoidf_exact(-rl));
        }
    }
    auto epilogue = [&](float v, int bc, int rr, float rs) {
        float u = v * rs;
        if (do_wide_write) {
            if (res) u += __bfloat162float(res[(int64_t)bc * N + rr]);
            float ub = bf16_round(u);
            __nv_bfloat16* sb = out + (int64_t)bc * 3 * N;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float cur = __bfloat162float(sb[s * N + rr]);
                sb[s * N + rr] = __float2bfloat16(cur * ret_s[s] + ub * w_s[s]);
            }
        } else {
            if (act_mode == 1) u = clamped_relu2_bf16(u);
            else if (act_mode == 2 && res) u += __bfloat162float(res[(int64_t)bc * N + rr]);
            out[(int64_t)bc * N + rr] = __float2bfloat16(u);
        }
    };
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int bc0 = t * 8 + tid4 * 2;
        int bc1 = bc0 + 1;
        if (bc0 < B_SZ) {
            if (r0 < N) epilogue(d0[t], bc0, r0, rs0);
            if (r1 < N) epilogue(d2[t], bc0, r1, rs1);
        }
        if (bc1 < B_SZ) {
            if (r0 < N) epilogue(d1[t], bc1, r0, rs0);
            if (r1 < N) epilogue(d3[t], bc1, r1, rs1);
        }
    }
}

// Split-K=4 SMEM s_x Pipelined uint4 FP8 TC DSA QKV (576 CTAs x 2 warps = 32 rows/CTA, K_per=768!)
template <int B_SZ>
__global__ void dsa_qkv_fp8_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q_w,
    const uint8_t* __restrict__ k_w,
    const uint8_t* __restrict__ v_w,
    float* __restrict__ part
) {
    constexpr int NQ = 4096, NK = 256, NV = 256, TOT = NQ + NK + NV, K = 3072;
    constexpr int NT = (B_SZ + 7) / 8;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const uint8_t* w; int blk_loc; int row_base;
    if (blockIdx.x < 128) {
        w = q_w; blk_loc = blockIdx.x; row_base = 0;
    } else if (blockIdx.x < 136) {
        w = k_w; blk_loc = blockIdx.x - 128; row_base = NQ;
    } else {
        w = v_w; blk_loc = blockIdx.x - 136; row_base = NQ + NK;
    }
    int r0 = blk_loc * 32 + wid * 16 + gid;
    int r1 = r0 + 8;
    int sp = blockIdx.y; // 0..3
    int k_beg = sp * 768;

    __shared__ uint32_t s_x[B_SZ][36];
    float d0[NT] = {}, d1[NT] = {}, d2[NT] = {}, d3[NT] = {};
    const uint8_t* w0_p = w + (int64_t)r0 * K + k_beg;
    const uint8_t* w1_p = w + (int64_t)r1 * K + k_beg;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

    constexpr int K_STEPS = 768 / 64; // 12
    uint4 v0_cur = ld_l2p_u4_d(w0_p + tid4 * 16);
    uint4 v1_cur = ld_l2p_u4_d(w1_p + tid4 * 16);
    #pragma unroll 1
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int x_k0 = (k_beg >> 1) + ks * 32;
        for (int idx = tid; idx < B_SZ * 8; idx += 64) {
            int b = idx >> 3, q = idx & 7;
            *reinterpret_cast<uint4*>(&s_x[b][q * 4]) =
                *reinterpret_cast<const uint4*>(x_u32 + (int64_t)b * (K >> 1) + x_k0 + q * 4);
        }
        __syncthreads();
        uint4 v0_nxt, v1_nxt;
        if (ks + 1 < K_STEPS) {
            int kn = (ks + 1) * 64;
            v0_nxt = ld_l2p_u4_d(w0_p + kn + tid4 * 16);
            v1_nxt = ld_l2p_u4_d(w1_p + kn + tid4 * 16);
        }
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int src = (lane & ~3) | blk;
            uint32_t f0[4] = {
                __shfl_sync(0xffffffffu, v0_cur.x, src), __shfl_sync(0xffffffffu, v0_cur.y, src),
                __shfl_sync(0xffffffffu, v0_cur.z, src), __shfl_sync(0xffffffffu, v0_cur.w, src)};
            uint32_t f1[4] = {
                __shfl_sync(0xffffffffu, v1_cur.x, src), __shfl_sync(0xffffffffu, v1_cur.y, src),
                __shfl_sync(0xffffffffu, v1_cur.z, src), __shfl_sync(0xffffffffu, v1_cur.w, src)};
            int sh = (tid4 & 1) * 16;
            uint32_t a0 = cvt_fp8x2_bf16x2_d((uint16_t)((f0[tid4 >> 1] >> sh) & 0xFFFFu));
            uint32_t a2 = cvt_fp8x2_bf16x2_d((uint16_t)((f0[(tid4 >> 1) + 2] >> sh) & 0xFFFFu));
            uint32_t a1 = cvt_fp8x2_bf16x2_d((uint16_t)((f1[tid4 >> 1] >> sh) & 0xFFFFu));
            uint32_t a3 = cvt_fp8x2_bf16x2_d((uint16_t)((f1[(tid4 >> 1) + 2] >> sh) & 0xFFFFu));
            int so = blk * 8 + tid4;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int bi = t * 8 + gid;
                uint32_t b0 = (bi < B_SZ) ? s_x[bi][so]     : 0u;
                uint32_t b1 = (bi < B_SZ) ? s_x[bi][so + 4] : 0u;
                mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
            }
        }
        v0_cur = v0_nxt; v1_cur = v1_nxt;
        if (ks + 1 < K_STEPS) __syncthreads();
    }
    float* dst = part + (int64_t)sp * B_SZ * TOT;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int bc0 = t * 8 + tid4 * 2, bc1 = bc0 + 1;
        if (bc0 < B_SZ) {
            dst[bc0 * TOT + row_base + r0] = d0[t];
            dst[bc0 * TOT + row_base + r1] = d2[t];
        }
        if (bc1 < B_SZ) {
            dst[bc1 * TOT + row_base + r0] = d1[t];
            dst[bc1 * TOT + row_base + r1] = d3[t];
        }
    }
}

__global__ void dsa_qkv_splitk_reduce_kernel(
    const float* __restrict__ part,
    const float* __restrict__ q_s, const float* __restrict__ k_s, const float* __restrict__ v_s,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    int B
) {
    constexpr int NQ = 4096, NK = 256, NV = 256, TOT = NQ + NK + NV;
    int b = blockIdx.y;
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= TOT) return;
    int64_t base = (int64_t)b * TOT + r;
    int64_t stride = (int64_t)B * TOT;
    float s = part[base] + part[base + stride] + part[base + 2 * stride] + part[base + 3 * stride];
    if (r < NQ) q_out[(int64_t)b * NQ + r] = __float2bfloat16(s * q_s[r]);
    else if (r < NQ + NK) k_out[(int64_t)b * NK + (r - NQ)] = __float2bfloat16(s * k_s[r - NQ]);
    else v_out[(int64_t)b * NV + (r - NQ - NK)] = __float2bfloat16(s * v_s[r - NQ - NK]);
}

// Split-K=8 Deterministic SMEM s_x TC Router [512,3072] BF16 + DownProj [768,3072] FP8
// Grid: (320,) = 128 gate + 192 down CTAs, 64 threads (2 warps = 32 rows/CTA), STACK:0!
constexpr int RTR_KSPLIT = 8;

void router_split_scratch_ensure(float** part_p) {
    static float* g_part = nullptr;
    if (g_part == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_part));
        // 8 splits * (512 + 768) rows * 32 max batch = 1.25 MiB
        cudaError_t e = cudaMalloc(&g_part, (size_t)RTR_KSPLIT * (512 + 768) * 32 * sizeof(float));
        ZL_CHECK((e == cudaSuccess), "router_split_scratch_ensure cudaMalloc failed: ");
    }
    *part_p = g_part;
}

template <int B_SZ, int STREAM_L2>
__global__ void router_down_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ sc_norm,      // [B, 3072]
    const __nv_bfloat16* __restrict__ gate_w,       // [512, 3072] bf16
    const uint8_t* __restrict__ down_w_fp8,         // [768, 3072] fp8
    float* __restrict__ part_buf                    // [RTR_KSPLIT, 1280, B_SZ]
) {
    constexpr int D = 3072, E = 512, LAT = 768, TOT = E + LAT; // 1280
    constexpr int NT = (B_SZ + 7) / 8;
    int tid = threadIdx.x; // 64 threads = 2 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(sc_norm);
    __shared__ uint32_t s_x[B_SZ][36];

    float d0[NT], d1[NT], d2[NT], d3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { d0[t] = 0.0f; d1[t] = 0.0f; d2[t] = 0.0f; d3[t] = 0.0f; }

    if (blockIdx.x < 128) {
        int tile = blockIdx.x & 15;       // 0..15 -> 32 rows/CTA = 512 rows
        int sp = blockIdx.x >> 4;         // 0..7
        int r0 = tile * 32 + warp_id * 16 + gid;
        int r1 = r0 + 8;
        int k_beg = sp * 384;
        const __nv_bfloat16* w0_p = gate_w + (int64_t)r0 * D + k_beg;
        const __nv_bfloat16* w1_p = gate_w + (int64_t)r1 * D + k_beg;
        constexpr int K_STEPS = 384 / 32; // 12
        uint4 v0_cur = STREAM_L2 ? ld_l2p_u4_d(w0_p + tid4 * 8) : *reinterpret_cast<const uint4*>(w0_p + tid4 * 8);
        uint4 v1_cur = STREAM_L2 ? ld_l2p_u4_d(w1_p + tid4 * 8) : *reinterpret_cast<const uint4*>(w1_p + tid4 * 8);
        #pragma unroll 1
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int x_k0 = (k_beg >> 1) + ks * 16;
            for (int idx = tid; idx < B_SZ * 4; idx += 64) {
                int b = idx >> 2, q = idx & 3;
                *reinterpret_cast<uint4*>(&s_x[b][q * 4]) =
                    *reinterpret_cast<const uint4*>(x_u32 + (int64_t)b * (D >> 1) + x_k0 + q * 4);
            }
            __syncthreads();
            uint4 v0_nxt, v1_nxt;
            if (ks + 1 < K_STEPS) {
                int kn = (ks + 1) * 32;
                v0_nxt = STREAM_L2 ? ld_l2p_u4_d(w0_p + kn + tid4 * 8) : *reinterpret_cast<const uint4*>(w0_p + kn + tid4 * 8);
                v1_nxt = STREAM_L2 ? ld_l2p_u4_d(w1_p + kn + tid4 * 8) : *reinterpret_cast<const uint4*>(w1_p + kn + tid4 * 8);
            }
            #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                int src_lo = (lane & ~3) | (blk * 2 + 0);
                int src_hi = (lane & ~3) | (blk * 2 + 1);
                uint32_t a0 = pick_u4_lane(v0_cur, src_lo, tid4);
                uint32_t a2 = pick_u4_lane(v0_cur, src_hi, tid4);
                uint32_t a1 = pick_u4_lane(v1_cur, src_lo, tid4);
                uint32_t a3 = pick_u4_lane(v1_cur, src_hi, tid4);
                int so = blk * 8 + tid4;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    int bi = t * 8 + gid;
                    uint32_t b0 = (bi < B_SZ) ? s_x[bi][so]     : 0u;
                    uint32_t b1 = (bi < B_SZ) ? s_x[bi][so + 4] : 0u;
                    mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
                }
            }
            v0_cur = v0_nxt; v1_cur = v1_nxt;
            if (ks + 1 < K_STEPS) __syncthreads();
        }
        float* dst = part_buf + (int64_t)sp * TOT * B_SZ;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int bc0 = t * 8 + tid4 * 2, bc1 = bc0 + 1;
            if (bc0 < B_SZ) { dst[bc0 * TOT + r0] = d0[t]; dst[bc0 * TOT + r1] = d2[t]; }
            if (bc1 < B_SZ) { dst[bc1 * TOT + r0] = d1[t]; dst[bc1 * TOT + r1] = d3[t]; }
        }
    } else {
        int idx = blockIdx.x - 128;
        int tile = idx % 24;              // 0..23 -> 32 rows/CTA = 768 rows
        int sp = idx / 24;                // 0..7
        int r0 = tile * 32 + warp_id * 16 + gid;
        int r1 = r0 + 8;
        int k_beg = sp * 384;
        const uint8_t* w0_p = down_w_fp8 + (int64_t)r0 * D + k_beg;
        const uint8_t* w1_p = down_w_fp8 + (int64_t)r1 * D + k_beg;
        constexpr int K_STEPS = 384 / 64; // 6
        uint4 v0_cur = STREAM_L2 ? ld_l2p_u4_d(w0_p + tid4 * 16) : *reinterpret_cast<const uint4*>(w0_p + tid4 * 16);
        uint4 v1_cur = STREAM_L2 ? ld_l2p_u4_d(w1_p + tid4 * 16) : *reinterpret_cast<const uint4*>(w1_p + tid4 * 16);
        #pragma unroll 1
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int x_k0 = (k_beg >> 1) + ks * 32;
            for (int i2 = tid; i2 < B_SZ * 8; i2 += 64) {
                int b = i2 >> 3, q = i2 & 7;
                *reinterpret_cast<uint4*>(&s_x[b][q * 4]) =
                    *reinterpret_cast<const uint4*>(x_u32 + (int64_t)b * (D >> 1) + x_k0 + q * 4);
            }
            __syncthreads();
            uint4 v0_nxt, v1_nxt;
            if (ks + 1 < K_STEPS) {
                int kn = (ks + 1) * 64;
                v0_nxt = STREAM_L2 ? ld_l2p_u4_d(w0_p + kn + tid4 * 16) : *reinterpret_cast<const uint4*>(w0_p + kn + tid4 * 16);
                v1_nxt = STREAM_L2 ? ld_l2p_u4_d(w1_p + kn + tid4 * 16) : *reinterpret_cast<const uint4*>(w1_p + kn + tid4 * 16);
            }
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int src = (lane & ~3) | blk;
                uint32_t f0[4] = {
                    __shfl_sync(0xffffffffu, v0_cur.x, src), __shfl_sync(0xffffffffu, v0_cur.y, src),
                    __shfl_sync(0xffffffffu, v0_cur.z, src), __shfl_sync(0xffffffffu, v0_cur.w, src)};
                uint32_t f1[4] = {
                    __shfl_sync(0xffffffffu, v1_cur.x, src), __shfl_sync(0xffffffffu, v1_cur.y, src),
                    __shfl_sync(0xffffffffu, v1_cur.z, src), __shfl_sync(0xffffffffu, v1_cur.w, src)};
                int sh = (tid4 & 1) * 16;
                uint32_t a0 = cvt_fp8x2_bf16x2_d((uint16_t)((f0[tid4 >> 1] >> sh) & 0xFFFFu));
                uint32_t a2 = cvt_fp8x2_bf16x2_d((uint16_t)((f0[(tid4 >> 1) + 2] >> sh) & 0xFFFFu));
                uint32_t a1 = cvt_fp8x2_bf16x2_d((uint16_t)((f1[tid4 >> 1] >> sh) & 0xFFFFu));
                uint32_t a3 = cvt_fp8x2_bf16x2_d((uint16_t)((f1[(tid4 >> 1) + 2] >> sh) & 0xFFFFu));
                int so = blk * 8 + tid4;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    int bi = t * 8 + gid;
                    uint32_t b0 = (bi < B_SZ) ? s_x[bi][so]     : 0u;
                    uint32_t b1 = (bi < B_SZ) ? s_x[bi][so + 4] : 0u;
                    mma_m16n8k16_bf16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);
                }
            }
            v0_cur = v0_nxt; v1_cur = v1_nxt;
            if (ks + 1 < K_STEPS) __syncthreads();
        }
        float* dst = part_buf + (int64_t)sp * TOT * B_SZ;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int bc0 = t * 8 + tid4 * 2, bc1 = bc0 + 1;
            if (bc0 < B_SZ) { dst[bc0 * TOT + E + r0] = d0[t]; dst[bc0 * TOT + E + r1] = d2[t]; }
            if (bc1 < B_SZ) { dst[bc1 * TOT + E + r0] = d1[t]; dst[bc1 * TOT + E + r1] = d3[t]; }
        }
    }
}

__global__ void router_down_splitk_reduce_kernel(
    const float* __restrict__ part_buf,             // [RTR_KSPLIT, 1280, B]
    const float* __restrict__ router_bias_f,
    const __nv_bfloat16* __restrict__ router_bias_b,
    int is_fp32_bias,
    const float* __restrict__ down_row_scale,       // [768]
    float* __restrict__ out_sc,                     // [B, 512]
    float* __restrict__ out_key,                    // [B, 512]
    __nv_bfloat16* __restrict__ x_lat_out,          // [B, 768]
    int B
) {
    constexpr int E = 512, LAT = 768, TOT = E + LAT;
    int b = blockIdx.y;
    int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= TOT) return;
    int64_t base = (int64_t)b * TOT + row;
    int64_t stride = (int64_t)TOT * B;
    float s = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < RTR_KSPLIT; ++sp) s += part_buf[base + sp * stride];
    if (row < E) {
        float bi = is_fp32_bias ? router_bias_f[row] : __bfloat162float(router_bias_b[row]);
        float sg = sigmoidf_exact(s);
        out_sc[b * E + row] = sg;
        out_key[b * E + row] = sg + bi;
    } else {
        int dr = row - E;
        x_lat_out[(int64_t)b * LAT + dr] = __float2bfloat16(s * down_row_scale[dr]);
    }
}

// (merged into anonymous namespace)

template <int B_SZ>
__global__ void dsa_idx_k_only_bf16_kernel(
    const __nv_bfloat16* __restrict__ hn,
    const __nv_bfloat16* __restrict__ wk,
    __nv_bfloat16* __restrict__ k_idx_out
) {
    constexpr int D = 3072, NK = 128;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= NK) return;
    const uint4* w4p = reinterpret_cast<const uint4*>(wk + (int64_t)row * D);
    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;
    for (int k8 = lane; k8 < (D >> 3); k8 += 32) {
        uint4 w4 = w4p[k8];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(w2[i]);
            wf[i * 2 + 0] = f.x; wf[i * 2 + 1] = f.y;
        }
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            uint4 x4 = reinterpret_cast<const uint4*>(hn + (int64_t)b * D)[k8];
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
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = warp_reduce_sum(acc[b]);
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) k_idx_out[(int64_t)b * NK + row] = __float2bfloat16(acc[b]);
    }
}


// ---------------------------------------------------------------------------
// Extra raw-pointer kernels replacing Python/Triton in zerolattice_cpp:
//   embed_fp8_lookup, min_p_gumbel_sample, dsa_fp8_indexer_score_batched,
//   zl2_box_coarse_batched, zl2_fine_score_batched
// ---------------------------------------------------------------------------
__global__ void embed_fp8_lookup_kernel(
    const int64_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ embed_fp8,
    const __half* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ out,
    int T, int broadcast_3streams
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int64_t tid_tok = tok_ids[t];
    float sc = __bfloat162float(__float2bfloat16(__half2float(row_scale[tid_tok])));
    const uint8_t* src = embed_fp8 + tid_tok * 3072;
    for (int d = threadIdx.x; d < 3072; d += blockDim.x) {
        __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src[d]), __NV_E4M3);
        float w = __bfloat162float(__float2bfloat16(__half2float(*reinterpret_cast<__half*>(&hr))));
        __nv_bfloat16 b = __float2bfloat16(w * sc);
        if (broadcast_3streams) {
            int64_t base = (int64_t)t * (3 * 3072) + d;
            out[base] = b;
            out[base + 3072] = b;
            out[base + 6144] = b;
        } else {
            out[(int64_t)t * 3072 + d] = b;
        }
    }
}

__device__ __forceinline__ float philox_u01(uint32_t seed, uint32_t idx) {
    // Philox4x32-7 lightweight hash -> uniform in (1e-7, 1 - 1e-7)
    uint32_t c0 = idx, c1 = 0u, c2 = 0x9E3779B9u, c3 = 0xBB67AE85u;
    uint32_t k0 = seed, k1 = seed ^ 0xA5A55A5Au;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        uint32_t lo0 = 0xD2511F53u * c0;
        uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        uint32_t lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    float u = (float)(c0 >> 8) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ void warp_argmax(float& v, int& idx) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, o);
        int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
}

constexpr int SAMP_MAX_B = 32;
constexpr int SAMP_BLOCK_V = 4096;
constexpr int SAMP_MAX_BLK = 64; // 262144 / 4096

struct SamplerScratch {
    float* part_max = nullptr;
    float* row_max = nullptr;
    float* part_val = nullptr;
    int32_t* part_idx = nullptr;
};

SamplerScratch& sampler_scratch_ensure() {
    static SamplerScratch s;
    if (s.part_max == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&s.part_max));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&s.row_max));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&s.part_val));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&s.part_idx));
        ZL_CUDA_CHECK(cudaMalloc(&s.part_max, (size_t)SAMP_MAX_B * SAMP_MAX_BLK * sizeof(float)));
        ZL_CUDA_CHECK(cudaMalloc(&s.row_max, (size_t)SAMP_MAX_B * sizeof(float)));
        ZL_CUDA_CHECK(cudaMalloc(&s.part_val, (size_t)SAMP_MAX_B * SAMP_MAX_BLK * sizeof(float)));
        ZL_CUDA_CHECK(cudaMalloc(&s.part_idx, (size_t)SAMP_MAX_B * SAMP_MAX_BLK * sizeof(int32_t)));
    }
    return s;
}

__global__ void samp_row_max_kernel(
    const float* __restrict__ logits, float* __restrict__ part_max, int V, int n_blk
) {
    int pid = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    int start = pid * SAMP_BLOCK_V;
    float m = -INFINITY;
    for (int i = tid; i < SAMP_BLOCK_V; i += 256) {
        int col = start + i;
        if (col < V) m = fmaxf(m, logits[(int64_t)b * V + col]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        float gm = sm[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sm[w]);
        part_max[b * n_blk + pid] = gm;
    }
}

__global__ void samp_reduce_max_kernel(
    const float* __restrict__ part_max, float* __restrict__ row_max, int n_blk
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float m = (tid < n_blk) ? part_max[b * n_blk + tid] : -INFINITY;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float sm[2];
    if ((tid & 31) == 0) sm[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) row_max[b] = fmaxf(sm[0], sm[1]);
}

__global__ void samp_min_p_gumbel_stage1_kernel(
    const float* __restrict__ logits, const float* __restrict__ row_max,
    const float* __restrict__ temp, const float* __restrict__ min_p,
    const int64_t* __restrict__ seed,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx,
    int V, int n_blk, int enable_min_p
) {
    int pid = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    int start = pid * SAMP_BLOCK_V;
    float t_val = temp[b];
    float rmax = row_max[b];
    float mp = fmaxf(min_p[b], 0.0f);
    float inv_t = (t_val > 0.0f) ? (1.0f / t_val) : 1.0f;
    float thresh = (enable_min_p && mp > 0.0f) ? (rmax * inv_t + logf(fmaxf(mp, 1e-30f))) : -INFINITY;
    uint32_t sd = static_cast<uint32_t>(seed[b]);

    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < SAMP_BLOCK_V; i += 256) {
        int col = start + i;
        if (col < V) {
            float lg = logits[(int64_t)b * V + col];
            float sc;
            if (t_val <= 0.0f) {
                sc = lg;
            } else {
                float scaled = lg * inv_t;
                if (enable_min_p && mp > 0.0f && scaled < thresh) {
                    sc = -INFINITY;
                } else {
                    float u = philox_u01(sd, (uint32_t)(b * 1048576 + col));
                    sc = scaled + (-logf(-logf(u)));
                }
            }
            if (sc > bv || (sc == bv && col < bi)) { bv = sc; bi = col; }
        }
    }
    warp_argmax(bv, bi);
    __shared__ float sv[8];
    __shared__ int si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int fi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) { fv = sv[w]; fi = si[w]; }
        }
        part_val[b * n_blk + pid] = fv;
        part_idx[b * n_blk + pid] = fi;
    }
}

__global__ void samp_argmax_final_kernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int64_t* __restrict__ out_tok, int n_blk
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float v = (tid < n_blk) ? part_val[b * n_blk + tid] : -INFINITY;
    int idx = (tid < n_blk) ? part_idx[b * n_blk + tid] : 0x7fffffff;
    warp_argmax(v, idx);
    __shared__ float sv[2];
    __shared__ int si[2];
    if ((tid & 31) == 0) { sv[tid >> 5] = v; si[tid >> 5] = idx; }
    __syncthreads();
    if (tid == 0) {
        int fi = (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) ? si[1] : si[0];
        out_tok[b] = (int64_t)fi;
    }
}

__global__ void dsa_fp8_indexer_score_batched_kernel(
    const uint8_t* __restrict__ q_if8,
    const float* __restrict__ w_i,
    const uint8_t* __restrict__ ikf8_pool,
    const float* __restrict__ iks_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int max_pages_seq, int cap_len, int broadcast_pt0
) {
    // 128 threads = 4 warps/CTA; 1 warp/token, 32 lanes x uint32_t (4 contiguous FP8 bytes = 128B coalesced!)
    int lp = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    int sl = seq_lens[b];
    int p_base = lp * 64;
    if (p_base >= sl) {
        if (tid < 64 && p_base + tid < cap_len) {
            scores_out[(int64_t)b * cap_len + p_base + tid] = -INFINITY;
        }
        return;
    }

    __shared__ float s_q[4][128];
    const uint8_t* qb = q_if8 + (int64_t)b * 4 * 128;
    for (int idx = tid; idx < 256; idx += 128) {
        int elem = idx * 2;
        __half2_raw qh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(qb + elem), __NV_E4M3);
        float2 qf = __half22float2(*reinterpret_cast<__half2*>(&qh));
        s_q[elem >> 7][elem & 127] = qf.x;
        s_q[elem >> 7][(elem & 127) + 1] = qf.y;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int d_off = lane * 4;
    int pt_row = broadcast_pt0 ? 0 : b;
    int64_t pp = (int64_t)page_tables[(int64_t)pt_row * max_pages_seq + lp];
    const float* wb = w_i + b * 4;
    float w0 = wb[0], w1 = wb[1], w2 = wb[2], w3 = wb[3];

    float q0[4] = {s_q[0][d_off], s_q[0][d_off + 1], s_q[0][d_off + 2], s_q[0][d_off + 3]};
    float q1[4] = {s_q[1][d_off], s_q[1][d_off + 1], s_q[1][d_off + 2], s_q[1][d_off + 3]};
    float q2[4] = {s_q[2][d_off], s_q[2][d_off + 1], s_q[2][d_off + 2], s_q[2][d_off + 3]};
    float q3[4] = {s_q[3][d_off], s_q[3][d_off + 1], s_q[3][d_off + 2], s_q[3][d_off + 3]};

    for (int t_base = 0; t_base < 64; t_base += 4) {
        int tok = t_base + warp_id;
        int n_pos = p_base + tok;
        if (n_pos >= cap_len) continue;
        if (n_pos >= sl) {
            if (lane == 0) scores_out[(int64_t)b * cap_len + n_pos] = -INFINITY;
            continue;
        }
        int64_t row = pp * 64 + tok;
        uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(ikf8_pool + row * 128 + d_off));
        __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(k4 & 0xFFFFu), __NV_E4M3);
        __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(k4 >> 16), __NV_E4M3);
        float2 kf0 = __half22float2(*reinterpret_cast<__half2*>(&kh0));
        float2 kf1 = __half22float2(*reinterpret_cast<__half2*>(&kh1));

        float d0 = fmaf(kf0.x, q0[0], fmaf(kf0.y, q0[1], fmaf(kf1.x, q0[2], kf1.y * q0[3])));
        float d1 = fmaf(kf0.x, q1[0], fmaf(kf0.y, q1[1], fmaf(kf1.x, q1[2], kf1.y * q1[3])));
        float d2 = fmaf(kf0.x, q2[0], fmaf(kf0.y, q2[1], fmaf(kf1.x, q2[2], kf1.y * q2[3])));
        float d3 = fmaf(kf0.x, q3[0], fmaf(kf0.y, q3[1], fmaf(kf1.x, q3[2], kf1.y * q3[3])));
        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        d2 = warp_reduce_sum(d2);
        d3 = warp_reduce_sum(d3);
        if (lane == 0) {
            float ks = iks_pool[row];
            float acc = w0 * fmaxf(d0, 0.0f) + w1 * fmaxf(d1, 0.0f) + w2 * fmaxf(d2, 0.0f) + w3 * fmaxf(d3, 0.0f);
            scores_out[(int64_t)b * cap_len + n_pos] = acc * ks;
        }
    }
}

__global__ void zl2_box_coarse_batched_kernel(
    const __nv_bfloat16* __restrict__ q_rot,
    const float* __restrict__ w_i,
    const __half* __restrict__ bmin,
    const __half* __restrict__ bmax,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ coarse_out,
    int max_pages_seq, int page_cap, int broadcast_pt0
) {
    // 16 pages/CTA, 512 threads = 16 warps (1 warp per page -> 4 dims/lane = crisp coalescing!)
    int b = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int lp = blockIdx.x * 16 + warp_id;
    if (lp >= page_cap) return;
    int sl = seq_lens[b];
    if (lp * 64 >= sl) {
        if (lane == 0) coarse_out[(int64_t)b * page_cap + lp] = -INFINITY;
        return;
    }
    int pt_row = broadcast_pt0 ? 0 : b;
    int64_t pp = (int64_t)page_tables[(int64_t)pt_row * max_pages_seq + lp];
    int d0 = lane * 4;
    float4 kmn, kmx;
    const __half* mn_p = bmin + pp * 128 + d0;
    const __half* mx_p = bmax + pp * 128 + d0;
    kmn.x = __half2float(mn_p[0]); kmn.y = __half2float(mn_p[1]); kmn.z = __half2float(mn_p[2]); kmn.w = __half2float(mn_p[3]);
    kmx.x = __half2float(mx_p[0]); kmx.y = __half2float(mx_p[1]); kmx.z = __half2float(mx_p[2]); kmx.w = __half2float(mx_p[3]);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float w0 = w_i[b * 4 + 0], w1 = w_i[b * 4 + 1], w2 = w_i[b * 4 + 2], w3 = w_i[b * 4 + 3];
    auto head_contrib = [&](int h, float w) -> float {
        const __nv_bfloat16* qh = q_rot + (b * 4 + h) * 128 + d0;
        float qv[4] = {__bfloat162float(qh[0]), __bfloat162float(qh[1]), __bfloat162float(qh[2]), __bfloat162float(qh[3])};
        float mn_a[4] = {kmn.x, kmn.y, kmn.z, kmn.w};
        float mx_a[4] = {kmx.x, kmx.y, kmx.z, kmx.w};
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float qp = fmaxf(qv[i], 0.0f);
            float qn = fminf(qv[i], 0.0f);
            sum += (w >= 0.0f) ? (mx_a[i] * qp + mn_a[i] * qn) : (mn_a[i] * qp + mx_a[i] * qn);
        }
        return sum;
    };
    s0 = warp_reduce_sum(head_contrib(0, w0));
    s1 = warp_reduce_sum(head_contrib(1, w1));
    s2 = warp_reduce_sum(head_contrib(2, w2));
    s3 = warp_reduce_sum(head_contrib(3, w3));
    if (lane == 0) {
        float acc = w0 * fmaxf(s0, 0.0f) + w1 * fmaxf(s1, 0.0f) + w2 * fmaxf(s2, 0.0f) + w3 * fmaxf(s3, 0.0f);
        coarse_out[(int64_t)b * page_cap + lp] = acc;
    }
}

__global__ void zl2_fine_score_batched_kernel(
    const __nv_bfloat16* __restrict__ q_rot,
    const float* __restrict__ w_i,
    const int16_t* __restrict__ pik_code,
    const __half* __restrict__ pik_sc,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ coarse_pages,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ fine_out,
    int max_pages_seq, int p_coarse, int broadcast_pt0
) {
    // 128 threads = 8 half-warps (16 lanes x 8 dims = 128 dims); zero SMEM, 100% coalesced pik_code!
    int c_idx = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    int sl = seq_lens[b];
    int lp = coarse_pages[(int64_t)b * p_coarse + c_idx];
    int64_t out_base = (int64_t)b * (p_coarse * 64) + (int64_t)c_idx * 64;
    if (lp < 0 || lp * 64 >= sl) {
        if (tid < 64) fine_out[out_base + tid] = -INFINITY;
        return;
    }

    int hw_id = tid >> 4; // 0..7
    int g = tid & 15;     // 0..15 -> dims [g*8 .. g*8+7]
    const uint4* q4_b = reinterpret_cast<const uint4*>(q_rot + (int64_t)b * 512);
    float q0[8], q1[8], q2[8], q3[8];
    auto load_q8 = [&](int h, float qd[8]) {
        uint4 v = __ldg(q4_b + h * 16 + g);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(b2[p]);
            qd[p * 2 + 0] = f.x;
            qd[p * 2 + 1] = f.y;
        }
    };
    load_q8(0, q0); load_q8(1, q1); load_q8(2, q2); load_q8(3, q3);

    const float* wb = w_i + b * 4;
    float w0 = wb[0], w1 = wb[1], w2 = wb[2], w3 = wb[3];
    int pt_row = broadcast_pt0 ? 0 : b;
    int64_t pp = (int64_t)page_tables[(int64_t)pt_row * max_pages_seq + lp];
    int64_t row_base = pp * 64;
    const uint2* lut64 = reinterpret_cast<const uint2*>(lut_i8);

    for (int t_base = 0; t_base < 64; t_base += 8) {
        int t_loc = t_base + hw_id;
        int abs_pos = lp * 64 + t_loc;
        bool valid = (abs_pos < sl);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int64_t row = row_base + t_loc;
        if (valid) {
            uint32_t code = (uint32_t)(uint16_t)__ldg(pik_code + row * 16 + g);
            uint32_t ai = code & 0xFFu;
            uint32_t nm = (code >> 8) & 0xFFu;
            uint2 lv = __ldg(lut64 + ai);
            const int8_t* lb = reinterpret_cast<const int8_t*>(&lv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float kv = (float)lb[j];
                if ((nm >> j) & 1u) kv = -kv;
                d0 = fmaf(kv, q0[j], d0);
                d1 = fmaf(kv, q1[j], d1);
                d2 = fmaf(kv, q2[j], d2);
                d3 = fmaf(kv, q3[j], d3);
            }
        }
        // Uniform half-warp reduction (no divergent shuffle!)
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        if (g == 0) {
            if (valid) {
                float sc = __half2float(__ldg(pik_sc + row)) * lut_sc;
                float acc = w0 * fmaxf(d0, 0.0f) + w1 * fmaxf(d1, 0.0f) + w2 * fmaxf(d2, 0.0f) + w3 * fmaxf(d3, 0.0f);
                fine_out[out_base + t_loc] = acc * sc;
            } else {
                fine_out[out_base + t_loc] = -INFINITY;
            }
        }
    }
}

} // anonymous namespace

namespace zl {
namespace k {

void wide_read_norm(
    const __nv_bfloat16* streams, const float* read_logit_f32, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int B, int D, cudaStream_t st
) {
    if (D == 3072) {
        ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), wide_read_norm_3072_kernel<true>, wide_read_norm_3072_kernel<false>,
            B, 384, 0, st, streams, read_logit_f32, norm_w, out);
        return;
    }
    ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), wide_read_norm_kernel<true>, wide_read_norm_kernel<false>,
        B, 256, (size_t)D * sizeof(float), st,
        streams, nullptr, read_logit_f32, norm_w, out, D, 1);
}

void wide_read_norm_pair(
    const __nv_bfloat16* streams,
    const float* read_logit_0, const __nv_bfloat16* norm_w_0, __nv_bfloat16* out_0,
    const float* read_logit_1, const __nv_bfloat16* norm_w_1, __nv_bfloat16* out_1,
    int B, cudaStream_t st
) {
    ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), wide_read_norm_pair_3072_kernel<true>, wide_read_norm_pair_3072_kernel<false>,
        dim3(2, B), 384, 0, st, streams, read_logit_0, norm_w_0, out_0, read_logit_1, norm_w_1, out_1);
}

void wide_write(
    __nv_bfloat16* streams, const __nv_bfloat16* update,
    const float* write_logit_f32, const float* ret_logit_f32,
    int B, int D, cudaStream_t st
) {
    wide_write_kernel<<<dim3((D + 255) / 256, B), 256, 0, st>>>(
        streams, update, nullptr, write_logit_f32, nullptr, ret_logit_f32, D, 1);
}

void embed_fp8_lookup(
    const int64_t* tok_ids, const uint8_t* embed_fp8, const __half* row_scale,
    __nv_bfloat16* out, int T, bool broadcast_3streams, cudaStream_t st
) {
    if (T <= 0) return;
    embed_fp8_lookup_kernel<<<T, 256, 0, st>>>(
        tok_ids, embed_fp8, row_scale, out, T, broadcast_3streams ? 1 : 0);
}

#define ZL_L_FP8(BVAL, SL2) \
    ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), \
        (fp8_gemv_kernel<BVAL, 8, SL2, true>), (fp8_gemv_kernel<BVAL, 8, SL2, false>), \
        (N + 7) / 8, 256, 0, st, \
        x, w_fp8, row_scale, residual, out, wl_f, nullptr, rl_f, nullptr, is_f32, N, K, act_mode, do_wide)
#define ZL_L_FP8_TC(BVAL, WVAL, SL2) \
    fp8_tc_fast_kernel<BVAL, WVAL, SL2><<<(N + (WVAL * 16) - 1) / (WVAL * 16), (WVAL * 32), 0, st>>>( \
        x, w_fp8, row_scale, residual, out, wl_f, nullptr, rl_f, nullptr, is_f32, N, K, act_mode, do_wide)
#define ZL_L_FP8_SK(BVAL, KSVAL, SL2) \
    do { \
        float* sk_p = aux_scratch ? tc_splitk_aux_scratch_ensure() : tc_splitk_scratch_ensure(); \
        fp8_tc_splitk_kernel<BVAL, KSVAL, SL2><<<dim3((N + 31) / 32, KSVAL), 64, 0, st>>>(x, w_fp8, sk_p, N, K); \
        tc_splitk_epilogue_kernel<KSVAL><<<dim3((N + 255) / 256, BVAL), 256, 0, st>>>( \
            sk_p, nullptr, row_scale, residual, out, wl_f, nullptr, rl_f, nullptr, is_f32, N, BVAL, act_mode, do_wide); \
    } while (0)
#define ZL_D_FP8_TC(BVAL, SL2) \
    do { \
        if (N <= 16384 && (K % 512) == 0) ZL_L_FP8_SK(BVAL, 8, SL2); \
        else if (N <= 16384 && (K % 256) == 0) ZL_L_FP8_SK(BVAL, 4, SL2); \
        else ZL_L_FP8_TC(BVAL, 2, SL2); \
    } while (0)

void fp8_gemv(
    const __nv_bfloat16* x, const uint8_t* w_fp8, const float* row_scale,
    __nv_bfloat16* out, int B, int N, int K,
    int act_mode, bool stream_l2, const __nv_bfloat16* residual,
    bool do_wide_write, const float* w_logit_f32, const float* r_logit_f32,
    bool aux_scratch, cudaStream_t st
) {
    ZL_CHECK((K % 16) == 0, "fp8_gemv requires K % 16 == 0");
    ZL_CHECK(!aux_scratch || N <= 4096, "fp8_gemv aux_scratch requires N <= 4096");
    int do_wide = do_wide_write ? 1 : 0;
    int is_f32 = (do_wide && w_logit_f32 != nullptr) ? 1 : 0;
    const float* wl_f = do_wide ? w_logit_f32 : nullptr;
    const float* rl_f = do_wide ? r_logit_f32 : nullptr;
    if (B >= 4 && (K % 64) == 0) {
        if (stream_l2) {
            if (B == 4) ZL_D_FP8_TC(4, 1);
            else if (B == 8) ZL_D_FP8_TC(8, 1);
            else if (B == 16) ZL_D_FP8_TC(16, 1);
            else if (B == 24) ZL_D_FP8_TC(24, 1);
            else if (B == 32) ZL_D_FP8_TC(32, 1);
            else ZL_CHECK(false, "fp8_gemv unsupported B");
        } else {
            if (B == 4) ZL_D_FP8_TC(4, 0);
            else if (B == 8) ZL_D_FP8_TC(8, 0);
            else if (B == 16) ZL_D_FP8_TC(16, 0);
            else if (B == 24) ZL_D_FP8_TC(24, 0);
            else if (B == 32) ZL_D_FP8_TC(32, 0);
            else ZL_CHECK(false, "fp8_gemv unsupported B");
        }
        return;
    }
    if (stream_l2) {
        if (B == 1) ZL_L_FP8(1, 1);
        else if (B == 2) ZL_L_FP8(2, 1);
        else if (B == 4) ZL_L_FP8(4, 1);
        else if (B == 8) ZL_L_FP8(8, 1);
        else if (B == 16) ZL_L_FP8(16, 1);
        else if (B == 24) ZL_L_FP8(24, 1);
        else ZL_CHECK(false, "fp8_gemv unsupported B");
    } else {
        if (B == 1) ZL_L_FP8(1, 0);
        else if (B == 2) ZL_L_FP8(2, 0);
        else if (B == 4) ZL_L_FP8(4, 0);
        else if (B == 8) ZL_L_FP8(8, 0);
        else if (B == 16) ZL_L_FP8(16, 0);
        else if (B == 24) ZL_L_FP8(24, 0);
        else ZL_CHECK(false, "fp8_gemv unsupported B");
    }
}

#define ZL_L_NV4(BVAL, SL2) \
    ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), \
        (nvfp4_gemv_kernel<BVAL, 8, SL2, true>), (nvfp4_gemv_kernel<BVAL, 8, SL2, false>), \
        (N + 7) / 8, 256, 0, st, \
        x, pay, sc, gs, ch_scale, residual, out, wl_f, nullptr, rl_f, nullptr, is_f32, N, K, act_mode, do_wide)
#define ZL_L_NV4_TC(BVAL, WVAL, SL2) \
    nvfp4_tc_fast_kernel<BVAL, WVAL, SL2><<<(N + (WVAL * 16) - 1) / (WVAL * 16), (WVAL * 32), 0, st>>>( \
        x, pay, sc, gs, ch_scale, residual, out, wl_f, nullptr, rl_f, nullptr, is_f32, N, K, act_mode, do_wide)
#define ZL_L_NV4_SK(BVAL, KSVAL, SL2) \
    do { \
        float* sk_p = tc_splitk_scratch_ensure(); \
        nvfp4_tc_splitk_kernel<BVAL, KSVAL, SL2><<<dim3((N + 31) / 32, KSVAL), 64, 0, st>>>(x, pay, sc, sk_p, N, K); \
        tc_splitk_epilogue_kernel<KSVAL><<<dim3((N + 255) / 256, BVAL), 256, 0, st>>>( \
            sk_p, gs, ch_scale, residual, out, wl_f, nullptr, rl_f, nullptr, is_f32, N, BVAL, act_mode, do_wide); \
    } while (0)
#define ZL_D_NV4_TC(BVAL, SL2) \
    do { \
        if (N <= 16384 && (K % 1024) == 0) ZL_L_NV4_SK(BVAL, 8, SL2); \
        else if (N <= 16384 && (K % 512) == 0) ZL_L_NV4_SK(BVAL, 4, SL2); \
        else ZL_L_NV4_TC(BVAL, 2, SL2); \
    } while (0)

void nvfp4_gemv(
    const __nv_bfloat16* x, const uint8_t* pay, const uint8_t* sc, const float* gs,
    __nv_bfloat16* out, int B, int N, int K,
    bool stream_l2, bool do_wide_write,
    const float* w_logit_f32, const float* r_logit_f32,
    int act_mode, const __nv_bfloat16* residual, const float* ch_scale,
    cudaStream_t st
) {
    ZL_CHECK((K % 32) == 0, "nvfp4_gemv requires K % 32 == 0");
    int do_wide = do_wide_write ? 1 : 0;
    int is_f32 = (do_wide && w_logit_f32 != nullptr) ? 1 : 0;
    const float* wl_f = do_wide ? w_logit_f32 : nullptr;
    const float* rl_f = do_wide ? r_logit_f32 : nullptr;
    if (B >= 4 && (K % 128) == 0) {
        if (stream_l2) {
            if (B == 4) ZL_D_NV4_TC(4, 1);
            else if (B == 8) ZL_D_NV4_TC(8, 1);
            else if (B == 16) ZL_D_NV4_TC(16, 1);
            else if (B == 24) ZL_D_NV4_TC(24, 1);
            else if (B == 32) ZL_D_NV4_TC(32, 1);
            else ZL_CHECK(false, "nvfp4_gemv unsupported B");
        } else {
            if (B == 4) ZL_D_NV4_TC(4, 0);
            else if (B == 8) ZL_D_NV4_TC(8, 0);
            else if (B == 16) ZL_D_NV4_TC(16, 0);
            else if (B == 24) ZL_D_NV4_TC(24, 0);
            else if (B == 32) ZL_D_NV4_TC(32, 0);
            else ZL_CHECK(false, "nvfp4_gemv unsupported B");
        }
        return;
    }
    if (stream_l2) {
        if (B == 1) ZL_L_NV4(1, 1);
        else if (B == 2) ZL_L_NV4(2, 1);
        else if (B == 4) ZL_L_NV4(4, 1);
        else if (B == 8) ZL_L_NV4(8, 1);
        else if (B == 16) ZL_L_NV4(16, 1);
        else if (B == 24) ZL_L_NV4(24, 1);
        else ZL_CHECK(false, "nvfp4_gemv unsupported B");
    } else {
        if (B == 1) ZL_L_NV4(1, 0);
        else if (B == 2) ZL_L_NV4(2, 0);
        else if (B == 4) ZL_L_NV4(4, 0);
        else if (B == 8) ZL_L_NV4(8, 0);
        else if (B == 16) ZL_L_NV4(16, 0);
        else if (B == 24) ZL_L_NV4(24, 0);
        else ZL_CHECK(false, "nvfp4_gemv unsupported B");
    }
}

void nvfp4_tc_2w(
    const __nv_bfloat16* x, const uint8_t* pay, const uint8_t* sc, const float* gs,
    const float* ch_scale, const __nv_bfloat16* residual, __nv_bfloat16* out,
    int B, int N, int K, int act_mode, bool stream_l2, cudaStream_t st
) {
    int grid = (N + 31) / 32;
    #define L_NV4_2W(BS, SL) nvfp4_tc_fast_kernel<BS, 2, SL><<<grid, 64, 0, st>>>( \
        x, pay, sc, gs, ch_scale, residual, out, nullptr, nullptr, nullptr, nullptr, 0, N, K, act_mode, 0)
    if (stream_l2) {
        if (B == 4) L_NV4_2W(4, 1);
        else if (B == 8) L_NV4_2W(8, 1);
        else if (B == 16) L_NV4_2W(16, 1);
        else if (B == 24) L_NV4_2W(24, 1);
        else if (B == 32) L_NV4_2W(32, 1);
        else ZL_CHECK(false, "nvfp4_tc_2w unsupported B");
    } else {
        if (B == 4) L_NV4_2W(4, 0);
        else if (B == 8) L_NV4_2W(8, 0);
        else if (B == 16) L_NV4_2W(16, 0);
        else if (B == 24) L_NV4_2W(24, 0);
        else if (B == 32) L_NV4_2W(32, 0);
        else ZL_CHECK(false, "nvfp4_tc_2w unsupported B");
    }
    #undef L_NV4_2W
}

void fp8_tc_2w(
    const __nv_bfloat16* x, const uint8_t* w_fp8, const float* row_scale,
    const __nv_bfloat16* residual, __nv_bfloat16* out,
    int B, int N, int K, int act_mode, bool stream_l2, cudaStream_t st
) {
    int grid = (N + 31) / 32;
    #define L_FP8_2W(BS, SL) fp8_tc_fast_kernel<BS, 2, SL><<<grid, 64, 0, st>>>( \
        x, w_fp8, row_scale, residual, out, nullptr, nullptr, nullptr, nullptr, 0, N, K, act_mode, 0)
    if (stream_l2) {
        if (B == 4) L_FP8_2W(4, 1);
        else if (B == 8) L_FP8_2W(8, 1);
        else if (B == 16) L_FP8_2W(16, 1);
        else if (B == 24) L_FP8_2W(24, 1);
        else if (B == 32) L_FP8_2W(32, 1);
        else ZL_CHECK(false, "fp8_tc_2w unsupported B");
    } else {
        if (B == 4) L_FP8_2W(4, 0);
        else if (B == 8) L_FP8_2W(8, 0);
        else if (B == 16) L_FP8_2W(16, 0);
        else if (B == 24) L_FP8_2W(24, 0);
        else if (B == 32) L_FP8_2W(32, 0);
        else ZL_CHECK(false, "fp8_tc_2w unsupported B");
    }
    #undef L_FP8_2W
}

void gdp_qkvg_db_fused(
    const __nv_bfloat16* x,
    const uint8_t* q_pay, const uint8_t* q_sc, const float* q_gs,
    const uint8_t* k_pay, const uint8_t* k_sc, const float* k_gs,
    const uint8_t* v_pay, const uint8_t* v_sc, const float* v_gs,
    const uint8_t* g_pay, const uint8_t* g_sc, const float* g_gs,
    const __nv_bfloat16* d_w, const __nv_bfloat16* b_w,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, __nv_bfloat16* g_out,
    __nv_bfloat16* d_out, __nv_bfloat16* b_out,
    int B, cudaStream_t st
) {
    #define LG(BV) ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), (gdp_qkvg_db_fused_kernel<BV, 8, true>), (gdp_qkvg_db_fused_kernel<BV, 8, false>), (18528 + 7) / 8, 256, 0, st, x, q_pay, q_sc, q_gs, k_pay, k_sc, k_gs, v_pay, v_sc, v_gs, g_pay, g_sc, g_gs, d_w, b_w, q_out, k_out, v_out, g_out, d_out, b_out)
    #define LGT(BV, WV, GR) gdp_qkvg_db_tc_b48_kernel<BV, WV><<<GR, WV * 32, 0, st>>>(x, q_pay, q_sc, q_gs, k_pay, k_sc, k_gs, v_pay, v_sc, v_gs, g_pay, g_sc, g_gs, d_w, b_w, q_out, k_out, v_out, g_out, d_out, b_out)
    if (B == 1) LG(1);
    else if (B == 2) LG(2);
    else if (B == 4) LGT(4, 2, 624);
    else if (B == 8) LGT(8, 4, 312);
    else if (B == 16) LGT(16, 4, 312);
    else if (B == 24) LGT(24, 4, 312);
    else if (B == 32) LGT(32, 4, 312);
    else ZL_CHECK(false, "gdp_qkvg_db_fused unsupported B");
    #undef LG
    #undef LGT
}

void dsa_qkv_fp8(
    const __nv_bfloat16* x,
    const uint8_t* q_w, const float* q_s,
    const uint8_t* k_w, const float* k_s,
    const uint8_t* v_w, const float* v_s,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int B, cudaStream_t st
) {
    #define LD(BV) ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), (dsa_qkv_fp8_kernel<BV, 8, true>), (dsa_qkv_fp8_kernel<BV, 8, false>), (4608 + 7) / 8, 256, 0, st, x, q_w, q_s, k_w, k_s, v_w, v_s, q_out, k_out, v_out)
    #define LDT(BV) do { float* sk_p = tc_splitk_scratch_ensure(); dsa_qkv_fp8_tc_kernel<BV><<<dim3(144, 4), 64, 0, st>>>(x, q_w, k_w, v_w, sk_p); dsa_qkv_splitk_reduce_kernel<<<dim3(18, BV), 256, 0, st>>>(sk_p, q_s, k_s, v_s, q_out, k_out, v_out, BV); } while (0)
    if (B == 1) LD(1);
    else if (B == 2) LD(2);
    else if (B == 4) LDT(4);
    else if (B == 8) LDT(8);
    else if (B == 16) LDT(16);
    else if (B == 24) LDT(24);
    else if (B == 32) LDT(32);
    else ZL_CHECK(false, "dsa_qkv_fp8 unsupported B");
    #undef LD
    #undef LDT
}

void router_bf16_topk10(
    const __nv_bfloat16* streams, const float* read_logit_f32, const __nv_bfloat16* sc_norm_w,
    const __nv_bfloat16* gate_w, const float* router_bias_f32,
    __nv_bfloat16* sc_norm_out, int32_t* ids_out, float* wts_out,
    int B, cudaStream_t st
) {
    ZL_CHECK(B <= 8, "router_bf16_topk10 supports B<=8");
    wide_read_norm_3072_kernel<false><<<B, 384, 0, st>>>(
        streams, read_logit_f32, sc_norm_w, sc_norm_out);
    float *r_sc = nullptr, *r_key = nullptr;
    router_scratch_ensure(&r_sc, &r_key);
    if (B == 1) router_gemv_bf16_kernel<1><<<128, 128, 0, st>>>(sc_norm_out, gate_w, router_bias_f32, nullptr, 1, r_sc, r_key);
    else if (B == 2) router_gemv_bf16_kernel<2><<<128, 128, 0, st>>>(sc_norm_out, gate_w, router_bias_f32, nullptr, 1, r_sc, r_key);
    else if (B == 4) router_gemv_bf16_kernel<4><<<128, 128, 0, st>>>(sc_norm_out, gate_w, router_bias_f32, nullptr, 1, r_sc, r_key);
    else if (B == 8) router_gemv_bf16_kernel<8><<<128, 128, 0, st>>>(sc_norm_out, gate_w, router_bias_f32, nullptr, 1, r_sc, r_key);
    else ZL_CHECK(false, "router_bf16_topk10 unsupported B");
    router_topk10_from_scores_kernel<<<B, 32, 0, st>>>(r_sc, r_key, ids_out, wts_out);
}

void router_down_fwht(
    const __nv_bfloat16* streams, const float* read_logit_f32, const __nv_bfloat16* sc_norm_w,
    const __nv_bfloat16* gate_w, const float* router_bias_f32,
    const uint8_t* down_w_fp8, const float* down_row_scale,
    const __nv_bfloat16* rht_t,
    __nv_bfloat16* sc_norm_out, int32_t* ids_out, float* wts_out,
    __nv_bfloat16* x_lat_out, __nv_bfloat16* x_lat_rht_out,
    int B, bool need_rht, bool stream_l2, bool skip_wide_read_norm,
    cudaStream_t st
) {
    ZL_CHECK(B <= 32, "router_down_fwht supports B<=32");
    if (!skip_wide_read_norm) {
        wide_read_norm_3072_kernel<false><<<B, 384, 0, st>>>(
            streams, read_logit_f32, sc_norm_w, sc_norm_out);
    }
    float *r_sc = nullptr, *r_key = nullptr;
    router_scratch_ensure(&r_sc, &r_key);
    #define LRD(BV, SL) ZL_LAUNCH_PDL(zl::pdl_enabled_flag(), (router_down_fused_kernel<BV, SL, true>), (router_down_fused_kernel<BV, SL, false>), 448, 128, 0, st, sc_norm_out, gate_w, router_bias_f32, nullptr, 1, down_w_fp8, down_row_scale, r_sc, r_key, x_lat_out)
    #define LRDT(BV, SL) do { router_down_tc_splitk_kernel<BV, SL><<<320, 64, 0, st>>>(sc_norm_out, gate_w, down_w_fp8, r_part); router_down_splitk_reduce_kernel<<<dim3(5, BV), 256, 0, st>>>(r_part, router_bias_f32, nullptr, 1, down_row_scale, r_sc, r_key, x_lat_out, BV); } while (0)
    if (B >= 4) {
        float* r_part = nullptr;
        router_split_scratch_ensure(&r_part);
        if (stream_l2) {
            if (B == 4) LRDT(4, 1);
            else if (B == 8) LRDT(8, 1);
            else if (B == 16) LRDT(16, 1);
            else if (B == 24) LRDT(24, 1);
            else if (B == 32) LRDT(32, 1);
            else ZL_CHECK(false, "router_down_fwht unsupported B");
        } else {
            if (B == 4) LRDT(4, 0);
            else if (B == 8) LRDT(8, 0);
            else if (B == 16) LRDT(16, 0);
            else if (B == 24) LRDT(24, 0);
            else if (B == 32) LRDT(32, 0);
            else ZL_CHECK(false, "router_down_fwht unsupported B");
        }
    } else if (stream_l2) {
        if (B == 1) LRD(1, 1);
        else if (B == 2) LRD(2, 1);
        else ZL_CHECK(false, "router_down_fwht unsupported B");
    } else {
        if (B == 1) LRD(1, 0);
        else if (B == 2) LRD(2, 0);
        else ZL_CHECK(false, "router_down_fwht unsupported B");
    }
    #undef LRD
    #undef LRDT
    router_topk10_fwht_xlat_kernel<<<dim3(need_rht ? 7 : 1, B), 128, 0, st>>>(
        r_sc, r_key, x_lat_out, rht_t, ids_out, wts_out, x_lat_rht_out);
}

void dsa_idx_proj(
    const __nv_bfloat16* hn,
    const __nv_bfloat16* q_in_ln_w, const __nv_bfloat16* q_in_ln_b,
    const __nv_bfloat16* idx_wq_b, const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_wproj,
    const __nv_bfloat16* k_ln_w, const __nv_bfloat16* k_ln_b,
    float idx_scale, float eps,
    __nv_bfloat16* qn_buf, __nv_bfloat16* q_idx_out, __nv_bfloat16* k_idx_out, float* w_idx_out,
    int B, cudaStream_t st
) {
    ZL_CHECK(B <= 32, "dsa_idx_proj supports B<=32");
    layernorm_bf16_3072_kernel<<<B, 384, 0, st>>>(hn, q_in_ln_w, q_in_ln_b, qn_buf, eps);
    #define LI(BV) dsa_idx_proj_bf16_kernel<BV><<<161, 128, 0, st>>>(qn_buf, hn, idx_wq_b, idx_wk, idx_wproj, idx_scale, q_idx_out, k_idx_out, w_idx_out)
    if (B == 1) LI(1);
    else if (B == 2) LI(2);
    else if (B == 4) LI(4);
    else if (B == 8) LI(8);
    else if (B == 16) LI(16);
    else if (B == 24) LI(24);
    else if (B == 32) LI(32);
    else ZL_CHECK(false, "dsa_idx_proj unsupported B");
    #undef LI
    layernorm_bf16_128_inpl_kernel<<<B, 128, 0, st>>>(k_idx_out, k_ln_w, k_ln_b, eps);
}

void dsa_idx_k_only(
    const __nv_bfloat16* hn, const __nv_bfloat16* idx_wk,
    const __nv_bfloat16* k_ln_w, const __nv_bfloat16* k_ln_b,
    float eps, __nv_bfloat16* k_idx_out, int B, cudaStream_t st
) {
    if (B == 1) dsa_idx_k_only_bf16_kernel<1><<<32, 128, 0, st>>>(hn, idx_wk, k_idx_out);
    else if (B == 2) dsa_idx_k_only_bf16_kernel<2><<<32, 128, 0, st>>>(hn, idx_wk, k_idx_out);
    else if (B == 4) dsa_idx_k_only_bf16_kernel<4><<<32, 128, 0, st>>>(hn, idx_wk, k_idx_out);
    else if (B == 8) dsa_idx_k_only_bf16_kernel<8><<<32, 128, 0, st>>>(hn, idx_wk, k_idx_out);
    else if (B == 16) dsa_idx_k_only_bf16_kernel<16><<<32, 128, 0, st>>>(hn, idx_wk, k_idx_out);
    else if (B == 24) dsa_idx_k_only_bf16_kernel<24><<<32, 128, 0, st>>>(hn, idx_wk, k_idx_out);
    else if (B == 32) dsa_idx_k_only_bf16_kernel<32><<<32, 128, 0, st>>>(hn, idx_wk, k_idx_out);
    else ZL_CHECK(false, "dsa_idx_k_only unsupported B");
    layernorm_bf16_128_inpl_kernel<<<B, 128, 0, st>>>(k_idx_out, k_ln_w, k_ln_b, eps);
}

void min_p_gumbel_sample(
    const float* logits, const float* temp, const float* min_p, const int64_t* seed,
    int64_t* out_tok, int B, int V, bool enable_min_p, cudaStream_t st
) {
    ZL_CHECK(B >= 1 && B <= SAMP_MAX_B, "min_p_gumbel_sample invalid B");
    int n_blk = (V + SAMP_BLOCK_V - 1) / SAMP_BLOCK_V;
    ZL_CHECK(n_blk <= SAMP_MAX_BLK, "min_p_gumbel_sample invalid V");
    auto& sc = sampler_scratch_ensure();
    samp_row_max_kernel<<<dim3(n_blk, B), 256, 0, st>>>(logits, sc.part_max, V, n_blk);
    samp_reduce_max_kernel<<<B, 64, 0, st>>>(sc.part_max, sc.row_max, n_blk);
    samp_min_p_gumbel_stage1_kernel<<<dim3(n_blk, B), 256, 0, st>>>(
        logits, sc.row_max, temp, min_p, seed, sc.part_val, sc.part_idx, V, n_blk, enable_min_p ? 1 : 0);
    samp_argmax_final_kernel<<<B, 64, 0, st>>>(sc.part_val, sc.part_idx, out_tok, n_blk);
}

void dsa_fp8_indexer_score_batched(
    const uint8_t* q_if8, const float* w_i,
    const uint8_t* idx_kf8_pool, const float* idx_ks_pool,
    const int32_t* page_tables, const int32_t* seq_lens,
    float* scores_out, int B, int max_pages_seq, int cap_len,
    bool broadcast_pt0, cudaStream_t st
) {
    int n_pages = (cap_len + 63) / 64;
    dsa_fp8_indexer_score_batched_kernel<<<dim3(n_pages, B), 128, 0, st>>>(
        q_if8, w_i, idx_kf8_pool, idx_ks_pool, page_tables, seq_lens,
        scores_out, max_pages_seq, cap_len, broadcast_pt0 ? 1 : 0);
}

void zl2_box_coarse_batched(
    const __nv_bfloat16* q_rot, const float* w_i,
    const __half* bmin, const __half* bmax,
    const int32_t* page_tables, const int32_t* seq_lens,
    float* coarse_out, int B, int max_pages_seq, int page_cap,
    bool broadcast_pt0, cudaStream_t st
) {
    int grid_p = (page_cap + 15) / 16;
    zl2_box_coarse_batched_kernel<<<dim3(grid_p, B), 512, 0, st>>>(
        q_rot, w_i, bmin, bmax, page_tables, seq_lens,
        coarse_out, max_pages_seq, page_cap, broadcast_pt0 ? 1 : 0);
}

void zl2_fine_score_batched(
    const __nv_bfloat16* q_rot, const float* w_i,
    const int16_t* pik_code, const __half* pik_sc,
    const int8_t* lut_i8, float lut_sc,
    const int32_t* page_tables, const int32_t* coarse_pages, const int32_t* seq_lens,
    float* fine_out, int B, int max_pages_seq, int p_coarse,
    bool broadcast_pt0, cudaStream_t st
) {
    zl2_fine_score_batched_kernel<<<dim3(p_coarse, B), 128, 0, st>>>(
        q_rot, w_i, pik_code, pik_sc, lut_i8, lut_sc, page_tables, coarse_pages, seq_lens,
        fine_out, max_pages_seq, p_coarse, broadcast_pt0 ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Tiny zero-sync CUDA-Graph decode/verify utilities
// ---------------------------------------------------------------------------
__global__ void decode_pre_seqlen_kernel(const int32_t* __restrict__ pos, int32_t* __restrict__ seq_len, int B) {
    int i = threadIdx.x;
    if (i < B) seq_len[i] = pos[i] + 1;
}

__global__ void decode_post_advance_kernel(
    int32_t* __restrict__ pos, int64_t* __restrict__ tok, int64_t* __restrict__ seed,
    const int64_t* __restrict__ next_tok, int B
) {
    int i = threadIdx.x;
    if (i < B) {
        pos[i] += 1;
        tok[i] = next_tok[i];
        seed[i] += 1;
    }
}

__global__ void bf16_to_f32_copy_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

template <bool IS_BF16>
__global__ void argmax_rows_kernel(
    const void* __restrict__ logits, int64_t* __restrict__ out_ids, int V
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 256 threads
    float bv = -1e38f;
    int bi = 0;
    if constexpr (IS_BF16) {
        const __nv_bfloat16* lr = static_cast<const __nv_bfloat16*>(logits) + (int64_t)row * V;
        for (int i = tid; i < V; i += 256) {
            float v = __bfloat162float(lr[i]);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    } else {
        const float* lr = static_cast<const float*>(logits) + (int64_t)row * V;
        for (int i = tid; i < V; i += 256) {
            float v = lr[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float pv = __shfl_xor_sync(0xffffffffu, bv, o);
        int pi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0];
        int mi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) { mv = sv[w]; mi = si[w]; }
        }
        out_ids[row] = (int64_t)mi;
    }
}

__global__ void fill_i32_kernel(int32_t* __restrict__ dst, int32_t val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void broadcast_row_i32_kernel(
    const int32_t* __restrict__ src_1d, int32_t* __restrict__ dst_2d, int rows, int cols
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (r < rows && c < cols) dst_2d[(int64_t)r * cols + c] = src_1d[c];
}

void decode_pre_seqlen(const int32_t* pos, int32_t* seq_len, int B, cudaStream_t st) {
    decode_pre_seqlen_kernel<<<1, 32, 0, st>>>(pos, seq_len, B);
}

void decode_post_advance(
    int32_t* pos, int64_t* tok, int64_t* seed, const int64_t* next_tok,
    int B, cudaStream_t st
) {
    decode_post_advance_kernel<<<1, 32, 0, st>>>(pos, tok, seed, next_tok, B);
}

void bf16_to_f32_copy(const __nv_bfloat16* src, float* dst, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    int grid = static_cast<int>((n + 255) / 256);
    bf16_to_f32_copy_kernel<<<grid, 256, 0, st>>>(src, dst, n);
}

void argmax_rows_f32_or_bf16(
    const void* logits, int64_t* out_ids, int K, int V, bool is_bf16, cudaStream_t st
) {
    if (K <= 0) return;
    if (is_bf16) argmax_rows_kernel<true><<<K, 256, 0, st>>>(logits, out_ids, V);
    else         argmax_rows_kernel<false><<<K, 256, 0, st>>>(logits, out_ids, V);
}

void fill_i32(int32_t* dst, int32_t val, int n, cudaStream_t st) {
    if (n <= 0) return;
    fill_i32_kernel<<<(n + 255) / 256, 256, 0, st>>>(dst, val, n);
}

void broadcast_row_i32(const int32_t* src_1d, int32_t* dst_2d, int rows, int cols, cudaStream_t st) {
    if (rows <= 0 || cols <= 0) return;
    broadcast_row_i32_kernel<<<dim3((cols + 255) / 256, rows), 256, 0, st>>>(src_1d, dst_2d, rows, cols);
}

template <bool IS_BF16>
__global__ void apply_vocab_bitmask_rows_kernel(
    void* __restrict__ logits, const uint32_t* __restrict__ masks, int vocab_size, int mask_words
) {
    int r = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vocab_size) return;
    uint32_t word = masks[(int64_t)r * mask_words + (idx >> 5)];
    if (((word >> (idx & 31)) & 1u) == 0u) {
        if constexpr (IS_BF16) {
            static_cast<__nv_bfloat16*>(logits)[(int64_t)r * vocab_size + idx] = __float2bfloat16(-1e30f);
        } else {
            static_cast<float*>(logits)[(int64_t)r * vocab_size + idx] = -1e30f;
        }
    }
}

void apply_vocab_bitmask_rows(
    void* logits, const uint32_t* masks, int rows, int vocab_size, bool is_bf16, cudaStream_t st
) {
    if (rows <= 0 || vocab_size <= 0) return;
    int mask_words = (vocab_size + 31) / 32;
    dim3 grid((vocab_size + 255) / 256, rows);
    if (is_bf16) apply_vocab_bitmask_rows_kernel<true><<<grid, 256, 0, st>>>(logits, masks, vocab_size, mask_words);
    else         apply_vocab_bitmask_rows_kernel<false><<<grid, 256, 0, st>>>(logits, masks, vocab_size, mask_words);
}

} // namespace k
} // namespace zl
