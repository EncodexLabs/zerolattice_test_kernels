// A04.3a — Bare-Metal sm_120a CUDA 1-Token Batched GDP Step (IEEE-exact FP32 recurrence!)
// Fuses conv1d(k=4)+SiLU + log_decay + 3 Householder FP32 delta updates + RMSNormGated(group=64) in 1 launch!

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace gdp_ns {

constexpr int Q_DIM = 3072;
constexpr int K_DIM = 9216;
constexpr int V_DIM_TOT = 4608;
constexpr int CONV_DIM = Q_DIM + K_DIM + V_DIM_TOT; // 16896
constexpr int V_HEADS = 24;
constexpr int QK_D = 128;
constexpr int V_D = 64;
constexpr int HH = 3;
constexpr int O_DIM = 1536;
constexpr float QK_EPS = 1e-6f;
constexpr float O_EPS = 1e-5f;
constexpr float INV_SQRT_128 = 0.08838834764831845f;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum_gdp(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 1 CTA per (b, ih) where ih in [0..23] -> 24 CTAs (B=1) .. 192 CTAs (B=8)!
// Each CTA handles its exact head slice of q (128), k (3*128=384), v (3*64=192) conv1d + SSM + RMSNormGated!
template <bool USE_PDL = false>
__global__ void gdp_1tok_fused_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,     // [B, 3072]
    const __nv_bfloat16* __restrict__ k_ptr,     // [B, 9216]
    const __nv_bfloat16* __restrict__ v_ptr,     // [B, 4608]
    const __nv_bfloat16* __restrict__ dec_ptr,   // [B, 24]
    const __nv_bfloat16* __restrict__ beta_ptr,  // [B, 72]
    const __nv_bfloat16* __restrict__ gate_ptr,  // [B, 1536]
    __nv_bfloat16* __restrict__ conv_pool,       // [max_slots, num_gdp, 16896, 3]
    float* __restrict__ ssm_pool,                // [max_slots, num_gdp, 24, 64, 128] fp32
    const int32_t* __restrict__ slot_ids,        // [B]
    const __nv_bfloat16* __restrict__ conv_w,    // [16896, 4]
    const float* __restrict__ a_log,             // [24]
    const float* __restrict__ dt_bias,           // [24]
    const __nv_bfloat16* __restrict__ o_norm,    // [1536]
    __nv_bfloat16* __restrict__ o_out,           // [B, 1536]
    int gdp_li,
    int num_gdp
) {
    int ih = blockIdx.x;
    int b = blockIdx.y;
    int slot = slot_ids[b];
    int tid = threadIdx.x; // 128 threads = 4 warps (maps cleanly to 128 QK dims and 64 V dims!)

    __nv_bfloat16* c_base = conv_pool + (((int64_t)slot * num_gdp + gdp_li) * CONV_DIM) * 3;
    float* s_base = ssm_pool + ((((int64_t)slot * num_gdp + gdp_li) * V_HEADS + ih) * V_D) * QK_D;

    __shared__ float s_q[QK_D];
    __shared__ float s_k[HH][QK_D];
    __shared__ float s_v[HH][V_D];
    __shared__ float s_red[4];

    // Helper lambda-style inline conv1d(k=4) + SiLU
    auto conv_elem = [&](int c_idx, float x_new) -> float {
        __nv_bfloat16* cs = c_base + c_idx * 3;
        const __nv_bfloat16* cw = conv_w + c_idx * 4;
        float s0 = __bfloat162float(cs[0]);
        float s1 = __bfloat162float(cs[1]);
        float s2 = __bfloat162float(cs[2]);
        float acc = fmaf(s0, __bfloat162float(cw[0]),
                    fmaf(s1, __bfloat162float(cw[1]),
                    fmaf(s2, __bfloat162float(cw[2]),
                         x_new * __bfloat162float(cw[3]))));
        cs[0] = __float2bfloat16(s1);
        cs[1] = __float2bfloat16(s2);
        cs[2] = __float2bfloat16(x_new);
        return __bfloat162float(__float2bfloat16(silu_f(acc)));
    };

    // 1. Conv1d for q[ih*128 + tid]
    zl::dev::pdl_wait<USE_PDL>();
    s_q[tid] = conv_elem(ih * QK_D + tid, __bfloat162float(q_ptr[b * Q_DIM + ih * QK_D + tid]));
    // 2. Conv1d for k[ih*3*128 + j*128 + tid]
    #pragma unroll
    for (int j = 0; j < HH; ++j) {
        int off = ih * (HH * QK_D) + j * QK_D + tid;
        s_k[j][tid] = conv_elem(Q_DIM + off, __bfloat162float(k_ptr[b * K_DIM + off]));
    }
    // 3. Conv1d for v[ih*3*64 + j*64 + tid] (tid < 64)
    if (tid < V_D) {
        #pragma unroll
        for (int j = 0; j < HH; ++j) {
            int off = ih * (HH * V_D) + j * V_D + tid;
            s_v[j][tid] = conv_elem(Q_DIM + K_DIM + off, __bfloat162float(v_ptr[b * V_DIM_TOT + off]));
        }
    }
    __syncthreads();

    // Exact L2 norm for q and each k[j]
    auto norm128 = [&](float* arr) {
        float v = arr[tid];
        float s = warp_sum_gdp(v * v);
        if ((tid & 31) == 0) s_red[tid >> 5] = s;
        __syncthreads();
        float inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + QK_EPS);
        arr[tid] = v * inv;
        __syncthreads();
    };
    norm128(s_q);
    s_q[tid] *= INV_SQRT_128;
    #pragma unroll
    for (int j = 0; j < HH; ++j) norm128(s_k[j]);

    // Decay scalar (exact IEEE FP32)
    float x_d = __bfloat162float(dec_ptr[b * V_HEADS + ih]) + dt_bias[ih];
    float sp = (x_d <= 20.0f) ? logf(1.0f + expf(x_d)) : x_d;
    float dec = expf(-expf(a_log[ih]) * sp);

    // 4 warps = 64 rows / 4 = 16 rows per warp? Better: 128 threads = 1 col k per thread!
    // Each thread loads its column s_base[v, tid] across v=0..63? No: 128-wide rows -> 4 warps each do 16 rows (or 2 rows per sub-loop).
    // Best register-resident layout: each warp owns 16 V rows (4 threads per row = 32 cols/thread? Wait: 64 rows x 128 cols = 8192 floats / 128 threads = 64 regs/thread!).
    // 1 warp (32 lanes) owns 16 V rows, 1 lane = 4 contiguous K cols (`float4`)!
    // Wait: simpler & zero shuffle overhead across rows: 1 thread per (v_row in 2 halves?):
    // 128 threads: warp_id in 0..3 handles v_base = warp_id * 16; loop r in 0..15 -> lane owns cols [lane*4 .. lane*4+3]!
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k0 = lane * 4;
    float h_reg[16][4];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int vr = warp_id * 16 + r;
        float4 s4 = *reinterpret_cast<float4*>(s_base + vr * QK_D + k0);
        h_reg[r][0] = s4.x * dec;
        h_reg[r][1] = s4.y * dec;
        h_reg[r][2] = s4.z * dec;
        h_reg[r][3] = s4.w * dec;
    }

    // 3 Householder updates strictly in order j=0,1,2 (EXACT IEEE FP32!)
    #pragma unroll
    for (int j = 0; j < HH; ++j) {
        float kv0 = s_k[j][k0 + 0], kv1 = s_k[j][k0 + 1], kv2 = s_k[j][k0 + 2], kv3 = s_k[j][k0 + 3];
        float bt = 1.0f / (1.0f + expf(-__bfloat162float(beta_ptr[b * (V_HEADS * HH) + ih * HH + j])));
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int vr = warp_id * 16 + r;
            float proj = fmaf(h_reg[r][0], kv0, fmaf(h_reg[r][1], kv1, fmaf(h_reg[r][2], kv2, h_reg[r][3] * kv3)));
            proj = warp_sum_gdp(proj);
            float delta = (s_v[j][vr] - proj) * bt;
            h_reg[r][0] = fmaf(delta, kv0, h_reg[r][0]);
            h_reg[r][1] = fmaf(delta, kv1, h_reg[r][1]);
            h_reg[r][2] = fmaf(delta, kv2, h_reg[r][2]);
            h_reg[r][3] = fmaf(delta, kv3, h_reg[r][3]);
        }
    }

    // Query readout + store updated FP32 state back
    __shared__ float s_og[V_D];
    float qv0 = s_q[k0 + 0], qv1 = s_q[k0 + 1], qv2 = s_q[k0 + 2], qv3 = s_q[k0 + 3];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int vr = warp_id * 16 + r;
        float4 s4 = make_float4(h_reg[r][0], h_reg[r][1], h_reg[r][2], h_reg[r][3]);
        *reinterpret_cast<float4*>(s_base + vr * QK_D + k0) = s4;
        float ov = fmaf(s4.x, qv0, fmaf(s4.y, qv1, fmaf(s4.z, qv2, s4.w * qv3)));
        ov = warp_sum_gdp(ov);
        if (lane == 0) {
            float g_val = __bfloat162float(gate_ptr[b * O_DIM + ih * V_D + vr]);
            s_og[vr] = ov * silu_f(g_val);
        }
    }
    __syncthreads();

    // Fused RMSNormGated(group=64, eps=1e-5)
    if (tid < V_D) {
        float og = s_og[tid];
        float v = og * og;
        float s = warp_sum_gdp(v);
        if (lane == 0) s_red[warp_id] = s;
    }
    __syncthreads();
    if (tid < V_D) {
        float inv = rsqrtf((s_red[0] + s_red[1]) / (float)V_D + O_EPS);
        float nw = __bfloat162float(o_norm[ih * V_D + tid]);
        o_out[b * O_DIM + ih * V_D + tid] = __float2bfloat16(s_og[tid] * inv * nw);
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

// Race-free Split-V 3-kernel GDP 1-token path (V_SPLITS in {4, 8}: 96..768 CTAs on 170-SM RTX 5090!)
static __nv_bfloat16* gdp1_qkvc_scratch_ensure() {
    static __nv_bfloat16* g_p = nullptr;
    if (g_p == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_p));
        ZL_CUDA_CHECK(cudaMalloc(&g_p, (size_t)8 * CONV_DIM * sizeof(__nv_bfloat16)));
    }
    return g_p;
}

static float* gdp1_og_scratch_ensure() {
    static float* g_p = nullptr;
    if (g_p == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_p));
        ZL_CUDA_CHECK(cudaMalloc(&g_p, (size_t)8 * O_DIM * sizeof(float)));
    }
    return g_p;
}

template <bool USE_PDL = false>
__global__ void gdp_1tok_conv_silu_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ conv_pool,
    const int32_t* __restrict__ slot_ids,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ qkv_c_out,
    int gdp_li, int num_gdp
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    zl::dev::pdl_wait<USE_PDL>();
    if (c < CONV_DIM) {
    int slot = slot_ids[b];
    float x_new;
    if (c < Q_DIM) x_new = __bfloat162float(q_ptr[(int64_t)b * Q_DIM + c]);
    else if (c < Q_DIM + K_DIM) x_new = __bfloat162float(k_ptr[(int64_t)b * K_DIM + (c - Q_DIM)]);
    else x_new = __bfloat162float(v_ptr[(int64_t)b * V_DIM_TOT + (c - Q_DIM - K_DIM)]);

    __nv_bfloat16* cs = conv_pool + (((int64_t)slot * num_gdp + gdp_li) * CONV_DIM + c) * 3;
    const __nv_bfloat16* cw = conv_w + c * 4;
    float s0 = __bfloat162float(cs[0]);
    float s1 = __bfloat162float(cs[1]);
    float s2 = __bfloat162float(cs[2]);
    float acc = fmaf(s0, __bfloat162float(cw[0]),
                fmaf(s1, __bfloat162float(cw[1]),
                fmaf(s2, __bfloat162float(cw[2]),
                     x_new * __bfloat162float(cw[3]))));
    cs[0] = __float2bfloat16(s1);
    cs[1] = __float2bfloat16(s2);
    cs[2] = __float2bfloat16(x_new);
    qkv_c_out[(int64_t)b * CONV_DIM + c] = __float2bfloat16(silu_f(acc));
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

template <int V_SPLITS, bool USE_PDL = false>
__global__ void gdp_1tok_state_splitv_kernel(
    const __nv_bfloat16* __restrict__ qkv_c,
    const __nv_bfloat16* __restrict__ dec_ptr,
    const __nv_bfloat16* __restrict__ beta_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    float* __restrict__ ssm_pool,
    const int32_t* __restrict__ slot_ids,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ og_f32_out,
    int gdp_li, int num_gdp
) {
    constexpr int VR_CTA = V_D / V_SPLITS;
    constexpr int VR_WARP = VR_CTA / 4;
    int ih = blockIdx.x;
    int vs = blockIdx.y;
    int b = blockIdx.z;
    int v_base = vs * VR_CTA;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k0 = lane * 4;

    __shared__ float s_q[QK_D];
    __shared__ float s_k[HH][QK_D];
    __shared__ float s_v[HH][VR_CTA];

    zl::dev::pdl_wait<USE_PDL>();
    int slot = slot_ids[b];
    const __nv_bfloat16* qb = qkv_c + (int64_t)b * CONV_DIM;

    // 1 warp per vector: warp 0 normalizes q, warps 1..3 normalize k[0..2] (zero extra barriers!)
    if (warp_id == 0) {
        const __nv_bfloat16* p = qb + ih * QK_D + k0;
        float v0 = __bfloat162float(p[0]), v1 = __bfloat162float(p[1]);
        float v2 = __bfloat162float(p[2]), v3 = __bfloat162float(p[3]);
        float ss = warp_sum_gdp(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float inv = rsqrtf(ss + QK_EPS) * INV_SQRT_128;
        s_q[k0 + 0] = v0 * inv; s_q[k0 + 1] = v1 * inv;
        s_q[k0 + 2] = v2 * inv; s_q[k0 + 3] = v3 * inv;
    } else {
        int j = warp_id - 1;
        const __nv_bfloat16* p = qb + Q_DIM + ih * (HH * QK_D) + j * QK_D + k0;
        float v0 = __bfloat162float(p[0]), v1 = __bfloat162float(p[1]);
        float v2 = __bfloat162float(p[2]), v3 = __bfloat162float(p[3]);
        float ss = warp_sum_gdp(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float inv = rsqrtf(ss + QK_EPS);
        s_k[j][k0 + 0] = v0 * inv; s_k[j][k0 + 1] = v1 * inv;
        s_k[j][k0 + 2] = v2 * inv; s_k[j][k0 + 3] = v3 * inv;
    }
    if (tid < HH * VR_CTA) {
        int j = tid / VR_CTA;
        int vl = tid - j * VR_CTA;
        s_v[j][vl] = __bfloat162float(qb[Q_DIM + K_DIM + ih * (HH * V_D) + j * V_D + v_base + vl]);
    }
    __syncthreads();

    float x_d = __bfloat162float(dec_ptr[(int64_t)b * V_HEADS + ih]) + dt_bias[ih];
    float sp = (x_d <= 20.0f) ? logf(1.0f + expf(x_d)) : x_d;
    float dec = expf(-expf(a_log[ih]) * sp);

    float* s_base = ssm_pool + ((((int64_t)slot * num_gdp + gdp_li) * V_HEADS + ih) * V_D) * QK_D;
    float h_reg[VR_WARP][4];
    #pragma unroll
    for (int r = 0; r < VR_WARP; ++r) {
        int vr = v_base + warp_id * VR_WARP + r;
        float4 s4 = *reinterpret_cast<float4*>(s_base + vr * QK_D + k0);
        h_reg[r][0] = s4.x * dec;
        h_reg[r][1] = s4.y * dec;
        h_reg[r][2] = s4.z * dec;
        h_reg[r][3] = s4.w * dec;
    }

    #pragma unroll
    for (int j = 0; j < HH; ++j) {
        float kv0 = s_k[j][k0 + 0], kv1 = s_k[j][k0 + 1], kv2 = s_k[j][k0 + 2], kv3 = s_k[j][k0 + 3];
        float bt = 1.0f / (1.0f + expf(-__bfloat162float(beta_ptr[(int64_t)b * (V_HEADS * HH) + ih * HH + j])));
        #pragma unroll
        for (int r = 0; r < VR_WARP; ++r) {
            int vl = warp_id * VR_WARP + r;
            float proj = fmaf(h_reg[r][0], kv0, fmaf(h_reg[r][1], kv1, fmaf(h_reg[r][2], kv2, h_reg[r][3] * kv3)));
            proj = warp_sum_gdp(proj);
            float delta = (s_v[j][vl] - proj) * bt;
            h_reg[r][0] = fmaf(delta, kv0, h_reg[r][0]);
            h_reg[r][1] = fmaf(delta, kv1, h_reg[r][1]);
            h_reg[r][2] = fmaf(delta, kv2, h_reg[r][2]);
            h_reg[r][3] = fmaf(delta, kv3, h_reg[r][3]);
        }
    }

    float qv0 = s_q[k0 + 0], qv1 = s_q[k0 + 1], qv2 = s_q[k0 + 2], qv3 = s_q[k0 + 3];
    #pragma unroll
    for (int r = 0; r < VR_WARP; ++r) {
        int vr = v_base + warp_id * VR_WARP + r;
        float4 s4 = make_float4(h_reg[r][0], h_reg[r][1], h_reg[r][2], h_reg[r][3]);
        *reinterpret_cast<float4*>(s_base + vr * QK_D + k0) = s4;
        float ov = fmaf(s4.x, qv0, fmaf(s4.y, qv1, fmaf(s4.z, qv2, s4.w * qv3)));
        ov = warp_sum_gdp(ov);
        if (lane == 0) {
            float g_val = __bfloat162float(gate_ptr[(int64_t)b * O_DIM + ih * V_D + vr]);
            og_f32_out[(int64_t)b * O_DIM + ih * V_D + vr] = ov * silu_f(g_val);
        }
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

template <bool USE_PDL = false>
__global__ void gdp_1tok_rmsnorm_kernel(
    const float* __restrict__ og_f32,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ o_out
) {
    int ih = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 64 threads = 2 warps
    __shared__ float s_red[2];
    zl::dev::pdl_wait<USE_PDL>();
    float og = og_f32[(int64_t)b * O_DIM + ih * V_D + tid];
    float ss = warp_sum_gdp(og * og);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((s_red[0] + s_red[1]) / (float)V_D + O_EPS);
    float nw = __bfloat162float(o_norm[ih * V_D + tid]);
    o_out[(int64_t)b * O_DIM + ih * V_D + tid] = __float2bfloat16(og * inv * nw);
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

} // namespace gdp_ns


// A04.3b — Bare-Metal sm_120a Fused ZL2 Quant/Pack/Box/HotFP8 Append + 2-Pass Radix-Bucket Top-K
// Targets: zl2_quant_append_1tok 0.710 ms -> ~0.07 ms/8L; 1M 8L full indexer 1.003 ms -> < 0.25 ms!

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace zl2_ns {

constexpr int DSA_D = 256;
constexpr int IDX_D = 128;
constexpr int HOT_PAGES = 4;
constexpr int PAGE_TOK = 64;

__device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------------------
// 1. ONE-LAUNCH Fused ZL2 Quant + Bitpack + FP16 Box + HotFP8 Sink/Ring Append
//    Grid: (B,) — Block: 512 threads = 16 warps (handles k_lo, k_hi, v_lo, v_hi, k_idx = 5x128 blocks!)
//    Each of 5 blocks has 16x 8-dim vectors -> 80 total 8-dim vectors!
//    First 5 warps do RHT-128 & RMS/128; then 16 warps each quantize 5 8-dim vectors vs 256-entry SMEM LUT!
// ---------------------------------------------------------------------------
__global__ void zl2_quant_append_1tok_kernel(
    const __nv_bfloat16* __restrict__ k_new,    // [B, 256]
    const __nv_bfloat16* __restrict__ v_new,    // [B, 256]
    const __nv_bfloat16* __restrict__ ki_new,   // [B, 128]
    const __nv_bfloat16* __restrict__ rht_t,    // [128, 128]
    const float* __restrict__ gvq_f32,          // [256, 8]
    const float* __restrict__ gvq_n2,           // [256]
    int16_t* __restrict__ pk_code,              // [max_pages, 64, 32]
    __half* __restrict__ pk_sc,                 // [max_pages, 64, 2]
    int16_t* __restrict__ pv_code,              // [max_pages, 64, 32]
    __half* __restrict__ pv_sc,                 // [max_pages, 64, 2]
    int16_t* __restrict__ pik_code,             // [max_pages, 64, 16]
    __half* __restrict__ pik_sc,                // [max_pages, 64]
    __half* __restrict__ bmin,                  // [max_pages, 128]
    __half* __restrict__ bmax,                  // [max_pages, 128]
    uint8_t* __restrict__ hkf8,                 // [max_slots, 8, 4, 64, 256]
    float* __restrict__ hks,                    // [max_slots, 8, 4, 64, 2]
    uint8_t* __restrict__ hvf8,                 // [max_slots, 8, 4, 64, 256]
    float* __restrict__ hvs,                    // [max_slots, 8, 4, 64, 2]
    int32_t* __restrict__ hlp,                  // [max_slots, 4]
    const int32_t* __restrict__ page_tables,    // [B, max_pages_seq]
    const int32_t* __restrict__ slot_ids,       // [B]
    const int32_t* __restrict__ pos_ptr,        // [B]
    int max_pages_seq,
    int dsa_li,
    int num_dsa,
    int update_hot_lp
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 512 threads = 16 warps
    int pos = pos_ptr[b];
    int lp = pos >> 6;
    int off = pos & 63;
    int64_t pp = (int64_t)page_tables[(int64_t)b * max_pages_seq + lp];
    int64_t slot = (int64_t)slot_ids[b];
    int64_t row = pp * 64 + off;

    // 5 blocks of 128 dims: 0=k_lo, 1=k_hi, 2=v_lo, 3=v_hi, 4=k_idx
    __shared__ float s_in[5][128];
    __shared__ float s_rot[5][128];
    __shared__ __half s_sc[5];
    __shared__ float s_gvq[256 * 8]; // 8 KB
    __shared__ float s_n2[256];      // 1 KB
    __shared__ float s_amax[4];      // for FP8 Hot K/V blocks

    // Load codebook & n2 into SMEM
    for (int i = tid; i < 256 * 8; i += 512) s_gvq[i] = gvq_f32[i];
    if (tid < 256) s_n2[tid] = gvq_n2[tid];

    // Load input vectors (5 * 128 = 640 elements)
    if (tid < 256) {
        s_in[tid >> 7][tid & 127] = __bfloat162float(k_new[b * DSA_D + tid]);
        s_in[2 + (tid >> 7)][tid & 127] = __bfloat162float(v_new[b * DSA_D + tid]);
    } else if (tid < 384) {
        s_in[4][tid - 256] = __bfloat162float(ki_new[b * IDX_D + (tid - 256)]);
    }
    __syncthreads();

    // Hot FP8 K/V quantization (4 blocks of 128: k_lo, k_hi, v_lo, v_hi)
    int hslot = (lp == 0) ? 0 : (1 + (lp % 3));
    int64_t h_row = (((slot * num_dsa + dsa_li) * HOT_PAGES + hslot) * PAGE_TOK + off);
    if (tid < 512) {
        int blk = tid >> 7; // 0..3
        int d = tid & 127;
        float av = fabsf(s_in[blk][d]);
        int warp_in_blk = d >> 5;
        float wm = warp_max_f(av);
        __shared__ float s_wm[4][4];
        if ((d & 31) == 0) s_wm[blk][warp_in_blk] = wm;
        __syncthreads();
        if (d == 0) {
            float am = fmaxf(fmaxf(s_wm[blk][0], s_wm[blk][1]), fmaxf(s_wm[blk][2], s_wm[blk][3]));
            s_amax[blk] = fmaxf(am, 1e-8f) * (1.0f / 448.0f);
        }
        __syncthreads();
        float sc_f8 = s_amax[blk];
        float qv = fminf(fmaxf(s_in[blk][d] / sc_f8, -448.0f), 448.0f);
        __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        if (blk < 2) hkf8[h_row * DSA_D + blk * 128 + d] = (uint8_t)q8;
        else hvf8[h_row * DSA_D + (blk - 2) * 128 + d] = (uint8_t)q8;
        if (d == 0) {
            if (blk < 2) hks[h_row * 2 + blk] = sc_f8;
            else hvs[h_row * 2 + (blk - 2)] = sc_f8;
        }
    }
    if (update_hot_lp && tid == 0) hlp[slot * HOT_PAGES + hslot] = lp;

    // RHT-128 for all 5 blocks (5 * 128 = 640 outputs; 512 threads do 1 pass + 128 tail!)
    for (int idx = tid; idx < 5 * 128; idx += 512) {
        int blk = idx >> 7;
        int col = idx & 127;
        float acc = 0.0f;
        for (int i = 0; i < 128; ++i) {
            acc = fmaf(s_in[blk][i], __bfloat162float(rht_t[i * 128 + col]), acc);
        }
        s_rot[blk][col] = acc;
    }
    __syncthreads();

    // Update FP16 signed [k_min, k_max] box from s_rot[4]
    if (tid < 128) {
        float kr = s_rot[4][tid];
        int64_t bp = pp * IDX_D + tid;
        if (off == 0) {
            bmin[bp] = __float2half(kr);
            bmax[bp] = __float2half(kr);
        } else {
            bmin[bp] = __float2half(fminf(__half2float(bmin[bp]), kr));
            bmax[bp] = __float2half(fmaxf(__half2float(bmax[bp]), kr));
        }
    }

    // RMS/128 scale per block (5 blocks)
    __shared__ float s_sq[5][4];
    for (int idx = tid; idx < 5 * 128; idx += 512) {
        int blk = idx >> 7;
        int d = idx & 127;
        float v = s_rot[blk][d];
        float sm = warp_sum_f(v * v);
        if ((d & 31) == 0) s_sq[blk][d >> 5] = sm;
    }
    __syncthreads();
    if (tid < 5) {
        float rms = sqrtf((s_sq[tid][0] + s_sq[tid][1] + s_sq[tid][2] + s_sq[tid][3]) * (1.0f / 128.0f));
        s_sc[tid] = __float2half(fmaxf(rms, 1e-8f));
    }
    __syncthreads();

    // Store scales
    if (tid == 0) {
        pk_sc[row * 2 + 0] = s_sc[0]; pk_sc[row * 2 + 1] = s_sc[1];
        pv_sc[row * 2 + 0] = s_sc[2]; pv_sc[row * 2 + 1] = s_sc[3];
        pik_sc[row] = s_sc[4];
    }

    // Warp-parallel nearest-codeword search across all 80 8-dim vectors (16 warps x 5 vectors!)
    int warp_id = tid >> 5; // 0..15 -> vector g in [0..15] within each of 5 blocks!
    int lane = tid & 31;    // 32 lanes x 8 codewords = 256 codewords!
    #pragma unroll
    for (int blk = 0; blk < 5; ++blk) {
        float inv_sc = 1.0f / __half2float(s_sc[blk]);
        float xa[8];
        uint32_t nm = 0;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float xn = s_rot[blk][warp_id * 8 + d] * inv_sc;
            if (xn < 0.0f) nm |= (1u << d);
            xa[d] = fabsf(xn);
        }
        float best_val = -1e30f;
        int best_idx = 0;
        #pragma unroll
        for (int c = lane; c < 256; c += 32) {
            const float* cv = s_gvq + c * 8;
            float dot = fmaf(xa[0], cv[0], fmaf(xa[1], cv[1], fmaf(xa[2], cv[2], fmaf(xa[3], cv[3],
                        fmaf(xa[4], cv[4], fmaf(xa[5], cv[5], fmaf(xa[6], cv[6], xa[7] * cv[7])))))));
            float score = dot - 0.5f * s_n2[c];
            if (score > best_val) { best_val = score; best_idx = c; }
        }
        // Warp argmax (deterministic lowest-index tie-break)
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_val, o);
            int oi = __shfl_xor_sync(0xffffffffu, best_idx, o);
            if (ov > best_val || (ov == best_val && oi < best_idx)) { best_val = ov; best_idx = oi; }
        }
        if (lane == 0) {
            int16_t packed = (int16_t)((best_idx & 0xFF) | ((int)(nm & 0xFFu) << 8));
            if (blk == 0) pk_code[row * 32 + warp_id] = packed;
            else if (blk == 1) pk_code[row * 32 + 16 + warp_id] = packed;
            else if (blk == 2) pv_code[row * 32 + warp_id] = packed;
            else if (blk == 3) pv_code[row * 32 + 16 + warp_id] = packed;
            else pik_code[row * 16 + warp_id] = packed;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Ultra-Fast Exact Register-Resident Parallel Radix-Bucket Top-K (replaces torch.topk!)
//    Fast path (N <= 32,768, e.g. 1M=16,384 pages & fine512=32,768 tokens):
//      - Loads ALL scores ONCE via float4 into up to 32 registers/thread (1024 threads!)
//      - Keeps 32-bit active predicate mask so Pass 1/2 skip non-matching keys in registers
//      - Single 2048-bin SMEM histogram (8 KB -> 2 stores/thread clear, 1x scan load!)
//      - Parallel 32-warp reverse inclusive scan (0 serial loops!)
//      - __ballot_sync + __popc warp-aggregated emission straight from registers!
//    Fallback path (N > 32,768): streaming float4 L2 passes with identical exactness.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t warp_rev_incl_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        uint32_t n = __shfl_down_sync(0xffffffffu, v, o);
        if (lane + o < 32) v += n;
    }
    return v;
}

__global__ void fast_topk_reg32k_kernel(
    const float* __restrict__ scores,         // [B, N] (N <= 32,768, multiple of 4)
    const int32_t* __restrict__ coarse_pages, // [B, P_COARSE] or null
    int32_t* __restrict__ out_idx,            // [B, K]
    int N,
    int K,
    int P_COARSE
) {
    constexpr int MAX_BINS = 2048; // 11 bits -> 8 KB SMEM!
    int b = blockIdx.x;
    int tid = threadIdx.x;         // 1024 threads = 32 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const float4* s4 = reinterpret_cast<const float4*>(scores + (int64_t)b * N);
    int32_t* o_row = out_idx + (int64_t)b * K;
    int N4 = N >> 2;

    // Load ALL keys ONCE into registers (max 8 float4 = 32 uint32 keys/thread!)
    uint32_t rk[8][4];
    int n_it = (N4 + 1023) >> 10; // <= 8
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        if (it < n_it) {
            int i4 = it * 1024 + tid;
            if (i4 < N4) {
                float4 v = s4[i4];
                rk[it][0] = float_to_ordered_u32(v.x);
                rk[it][1] = float_to_ordered_u32(v.y);
                rk[it][2] = float_to_ordered_u32(v.z);
                rk[it][3] = float_to_ordered_u32(v.w);
            } else {
                rk[it][0] = rk[it][1] = rk[it][2] = rk[it][3] = 0u;
            }
        }
    }

    __shared__ uint32_t hist[MAX_BINS]; // 8 KB!
    __shared__ uint32_t warp_tot[32];
    __shared__ uint32_t warp_hi[32];
    __shared__ uint32_t prefix_hi;
    __shared__ uint32_t need_rem;
    __shared__ uint32_t cut_key;
    __shared__ uint32_t out_gt;
    __shared__ uint32_t out_eq;
    __shared__ uint32_t done_exact;
    __shared__ uint32_t prev_tot;

    if (tid == 0) { prefix_hi = 0u; need_rem = (uint32_t)K; done_exact = 0u; }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const uint32_t masks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const uint32_t pmasks[3] = {0x00000000u, 0xFFE00000u, 0xFFFFFC00u};
    const int nbins_p[3] = {2048, 2048, 1024};

    for (int pass = 0; pass < 3; ++pass) {
        int nb = nbins_p[pass];
        int sh = shifts[pass];
        uint32_t mk = masks[pass];
        uint32_t pm = pmasks[pass];
        uint32_t pfx = prefix_hi;
        uint32_t rem = need_rem;

        hist[tid] = 0u;
        if (nb == 2048) hist[tid + 1024] = 0u;
        __syncthreads();

        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it >= n_it) break;
            int i4 = it * 1024 + tid;
            if (i4 < N4) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t key = rk[it][q];
                    if (pass == 0 || (key & pm) == pfx) atomicAdd(&hist[(key >> sh) & mk], 1u);
                }
            }
        }
        __syncthreads();

        uint32_t c_lo, c_hi = 0u, c_pair;
        if (nb == 2048) {
            int b0 = tid * 2;
            c_lo = hist[b0];
            c_hi = hist[b0 + 1];
            c_pair = c_lo + c_hi;
        } else {
            c_lo = hist[tid];
            c_pair = c_lo;
        }
        uint32_t w_inc = warp_rev_incl_scan(c_pair, lane);
        if (lane == 0) warp_tot[warp_id] = w_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = warp_tot[lane];
            uint32_t wt_i = warp_rev_incl_scan(wt, lane);
            warp_hi[lane] = wt_i - wt;
        }
        __syncthreads();

        uint32_t incl_ge = w_inc + warp_hi[warp_id];
        uint32_t excl_ge = incl_ge - c_pair;
        if (excl_ge < rem && incl_ge >= rem) {
            uint32_t chosen_bin, chosen_cnt, new_rem;
            if (nb == 2048) {
                if (excl_ge + c_hi >= rem) {
                    chosen_bin = (uint32_t)(tid * 2 + 1); chosen_cnt = c_hi; new_rem = rem - excl_ge;
                } else {
                    chosen_bin = (uint32_t)(tid * 2); chosen_cnt = c_lo; new_rem = rem - (excl_ge + c_hi);
                }
            } else {
                chosen_bin = (uint32_t)tid; chosen_cnt = c_lo; new_rem = rem - excl_ge;
            }
            uint32_t npfx = pfx | (chosen_bin << sh);
            prefix_hi = npfx;
            need_rem = new_rem;
            if (chosen_cnt == new_rem) done_exact = 1u;
            if (pass == 2 || chosen_cnt == new_rem) cut_key = npfx;
        }
        __syncthreads();
        if (done_exact) break;
    }

    if (tid == 0) { out_gt = 0u; out_eq = 0u; }
    __syncthreads();

    uint32_t ck = cut_key;
    uint32_t is_done = done_exact;
    auto emit_val = [&](int idx, uint32_t pos_o) {
        if (pos_o < (uint32_t)K) {
            int32_t val = idx;
            if (coarse_pages != nullptr) {
                int lp = coarse_pages[b * P_COARSE + (idx >> 6)];
                val = (lp >= 0) ? (lp * 64 + (idx & 63)) : -1;
            }
            o_row[pos_o] = val;
        }
    };

    if (is_done) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (it >= n_it) break;
            int i4 = it * 1024 + tid;
            bool ok = (i4 < N4);
            uint32_t tmask = 0u;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (ok && (rk[it][q] >= ck)) tmask |= (1u << q);
            }
            int tcnt = __popc(tmask);
            int incl = tcnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int x = __shfl_up_sync(0xffffffffu, incl, off);
                if (lane >= off) incl += x;
            }
            int excl = incl - tcnt;
            if (lane == 31) warp_tot[warp_id] = (uint32_t)incl;
            __syncthreads();
            if (warp_id == 0) {
                uint32_t wt = warp_tot[lane];
                uint32_t wi = wt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t x = __shfl_up_sync(0xffffffffu, wi, off);
                    if (lane >= off) wi += x;
                }
                warp_hi[lane] = wi - wt;
                if (lane == 31) { prev_tot = out_gt; out_gt += wi; }
            }
            __syncthreads();
            uint32_t base = prev_tot + warp_hi[warp_id] + (uint32_t)excl;
            uint32_t lq = 0u;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (tmask & (1u << q)) emit_val(i4 * 4 + q, base + lq++);
            }
            __syncthreads();
        }
        return;
    }

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        if (it >= n_it) break;
        int i4 = it * 1024 + tid;
        bool ok = (i4 < N4);
        uint32_t tmask = 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (ok && (rk[it][q] > ck)) tmask |= (1u << q);
        }
        int tcnt = __popc(tmask);
        int incl = tcnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += x;
        }
        int excl = incl - tcnt;
        if (lane == 31) warp_tot[warp_id] = (uint32_t)incl;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = warp_tot[lane];
            uint32_t wi = wt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t x = __shfl_up_sync(0xffffffffu, wi, off);
                if (lane >= off) wi += x;
            }
            warp_hi[lane] = wi - wt;
            if (lane == 31) { prev_tot = out_gt; out_gt += wi; }
        }
        __syncthreads();
        uint32_t base = prev_tot + warp_hi[warp_id] + (uint32_t)excl;
        uint32_t lq = 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (tmask & (1u << q)) emit_val(i4 * 4 + q, base + lq++);
        }
        __syncthreads();
    }
    uint32_t total_gt = out_gt;
    uint32_t ties_need = (total_gt < (uint32_t)K) ? ((uint32_t)K - total_gt) : 0u;
    if (ties_need == 0u) return;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        if (it >= n_it) break;
        int i4 = it * 1024 + tid;
        bool ok = (i4 < N4);
        uint32_t tmask = 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (ok && (rk[it][q] == ck)) tmask |= (1u << q);
        }
        int tcnt = __popc(tmask);
        int incl = tcnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += x;
        }
        int excl = incl - tcnt;
        if (lane == 31) warp_tot[warp_id] = (uint32_t)incl;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = warp_tot[lane];
            uint32_t wi = wt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t x = __shfl_up_sync(0xffffffffu, wi, off);
                if (lane >= off) wi += x;
            }
            warp_hi[lane] = wi - wt;
            if (lane == 31) { prev_tot = out_eq; out_eq += wi; }
        }
        __syncthreads();
        uint32_t base = prev_tot + warp_hi[warp_id] + (uint32_t)excl;
        uint32_t lq = 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (tmask & (1u << q)) {
                uint32_t t_pos = base + lq++;
                if (t_pos < ties_need) emit_val(i4 * 4 + q, total_gt + t_pos);
            }
        }
        __syncthreads();
    }
}

__global__ void fast_topk_radix_kernel(
    const float* __restrict__ scores,         // [B, N]
    const int32_t* __restrict__ coarse_pages, // [B, P_COARSE] or null (maps fine local idx -> abs pos!)
    int32_t* __restrict__ out_idx,            // [B, K]
    int N,
    int K,
    int P_COARSE
) {
    constexpr int MAX_BINS = 2048; // 11 bits
    constexpr int H_REPS = 4;      // 4 * 2048 * 4B = 32 KB SMEM
    int b = blockIdx.x;
    int tid = threadIdx.x;         // 1024 threads = 32 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int hrep = warp_id & (H_REPS - 1);

    const float* s_row = scores + (int64_t)b * N;
    int32_t* o_row = out_idx + (int64_t)b * K;

    __shared__ uint32_t hist[H_REPS][MAX_BINS];
    __shared__ uint32_t warp_tot[32];
    __shared__ uint32_t warp_hi[32];
    __shared__ uint32_t prefix_hi;
    __shared__ uint32_t need_rem;
    __shared__ uint32_t cut_key;
    __shared__ uint32_t out_gt;
    __shared__ uint32_t out_eq;
    __shared__ uint32_t done_exact;
    __shared__ uint32_t prev_tot;

    if (tid == 0) { prefix_hi = 0u; need_rem = (uint32_t)K; done_exact = 0u; }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const uint32_t masks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const uint32_t pmasks[3] = {0x00000000u, 0xFFE00000u, 0xFFFFFC00u};
    const int nbins_p[3] = {2048, 2048, 1024};
    int N4 = (((uintptr_t)s_row & 15u) == 0u) ? (N >> 2) : 0;
    const float4* s4 = reinterpret_cast<const float4*>(s_row);

    // 3 parallel radix passes of 11+11+10 = 32 bits -> EXACT kth threshold!
    for (int pass = 0; pass < 3; ++pass) {
        int nb = nbins_p[pass];
        int sh = shifts[pass];
        uint32_t mk = masks[pass];
        uint32_t pm = pmasks[pass];
        uint32_t pfx = prefix_hi;
        uint32_t rem = need_rem;

        // Zero histogram (2 or 1 bins/thread per rep -> 8 or 4 stores)
        if (nb == 2048) {
            #pragma unroll
            for (int r = 0; r < H_REPS; ++r) {
                hist[r][tid] = 0u;
                hist[r][tid + 1024] = 0u;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < H_REPS; ++r) hist[r][tid] = 0u;
        }
        __syncthreads();

        // Vectorized float4 histogram fill (4-way replicated -> low contention)
        uint32_t* my_hist = hist[hrep];
        for (int i4 = tid; i4 < N4; i4 += 1024) {
            float4 v = s4[i4];
            uint32_t k0 = float_to_ordered_u32(v.x);
            uint32_t k1 = float_to_ordered_u32(v.y);
            uint32_t k2 = float_to_ordered_u32(v.z);
            uint32_t k3 = float_to_ordered_u32(v.w);
            if (pass == 0) {
                atomicAdd(&my_hist[(k0 >> sh) & mk], 1u);
                atomicAdd(&my_hist[(k1 >> sh) & mk], 1u);
                atomicAdd(&my_hist[(k2 >> sh) & mk], 1u);
                atomicAdd(&my_hist[(k3 >> sh) & mk], 1u);
            } else {
                if ((k0 & pm) == pfx) atomicAdd(&my_hist[(k0 >> sh) & mk], 1u);
                if ((k1 & pm) == pfx) atomicAdd(&my_hist[(k1 >> sh) & mk], 1u);
                if ((k2 & pm) == pfx) atomicAdd(&my_hist[(k2 >> sh) & mk], 1u);
                if ((k3 & pm) == pfx) atomicAdd(&my_hist[(k3 >> sh) & mk], 1u);
            }
        }
        for (int i = N4 * 4 + tid; i < N; i += 1024) {
            uint32_t key = float_to_ordered_u32(s_row[i]);
            if (pass == 0 || (key & pm) == pfx) atomicAdd(&my_hist[(key >> sh) & mk], 1u);
        }
        __syncthreads();

        // Parallel reverse inclusive scan across all bins (1024 threads -> ~40 cycles!)
        uint32_t c_lo = 0u, c_hi = 0u, c_pair = 0u;
        if (nb == 2048) {
            int b0 = tid * 2;
            int b1 = b0 + 1;
            c_lo = hist[0][b0] + hist[1][b0] + hist[2][b0] + hist[3][b0];
            c_hi = hist[0][b1] + hist[1][b1] + hist[2][b1] + hist[3][b1];
            c_pair = c_lo + c_hi;
        } else {
            c_lo = hist[0][tid] + hist[1][tid] + hist[2][tid] + hist[3][tid];
            c_pair = c_lo;
        }
        uint32_t w_inc = warp_rev_incl_scan(c_pair, lane);
        if (lane == 0) warp_tot[warp_id] = w_inc;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = warp_tot[lane];
            uint32_t wt_i = warp_rev_incl_scan(wt, lane);
            warp_hi[lane] = wt_i - wt;
        }
        __syncthreads();

        uint32_t incl_ge = w_inc + warp_hi[warp_id];
        uint32_t excl_ge = incl_ge - c_pair;
        if (excl_ge < rem && incl_ge >= rem) {
            uint32_t chosen_bin;
            uint32_t chosen_cnt;
            uint32_t new_rem;
            if (nb == 2048) {
                if (excl_ge + c_hi >= rem) {
                    chosen_bin = (uint32_t)(tid * 2 + 1);
                    chosen_cnt = c_hi;
                    new_rem = rem - excl_ge;
                } else {
                    chosen_bin = (uint32_t)(tid * 2);
                    chosen_cnt = c_lo;
                    new_rem = rem - (excl_ge + c_hi);
                }
            } else {
                chosen_bin = (uint32_t)tid;
                chosen_cnt = c_lo;
                new_rem = rem - excl_ge;
            }
            uint32_t npfx = pfx | (chosen_bin << sh);
            prefix_hi = npfx;
            need_rem = new_rem;
            if (chosen_cnt == new_rem) done_exact = 1u;
            if (pass == 2 || chosen_cnt == new_rem) cut_key = npfx;
        }
        __syncthreads();
        if (done_exact) break;
    }

    if (tid == 0) { out_gt = 0u; out_eq = 0u; }
    __syncthreads();

    uint32_t ck = cut_key;
    uint32_t is_done = done_exact;

    // Warp-aggregated emit helper lambda (1 atomicAdd per warp!)
    auto emit_val = [&](int idx, uint32_t pos_o) {
        if (pos_o < (uint32_t)K) {
            int32_t val = idx;
            if (coarse_pages != nullptr) {
                int lp = coarse_pages[b * P_COARSE + (idx >> 6)];
                val = (lp >= 0) ? (lp * 64 + (idx & 63)) : -1;
            }
            o_row[pos_o] = val;
        }
    };

    if (is_done) {
        int N_rnd_d = (N + 1023) & ~1023;
        for (int base_i = 0; base_i < N_rnd_d; base_i += 1024) {
            int i = base_i + tid;
            bool take = (i < N) && (float_to_ordered_u32(s_row[i]) >= ck);
            uint32_t mask = __ballot_sync(0xffffffffu, take);
            uint32_t wcnt = (uint32_t)__popc(mask);
            if (lane == 0) warp_tot[warp_id] = wcnt;
            __syncthreads();
            if (warp_id == 0) {
                uint32_t wt = warp_tot[lane];
                uint32_t wi = wt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t x = __shfl_up_sync(0xffffffffu, wi, off);
                    if (lane >= off) wi += x;
                }
                warp_hi[lane] = wi - wt;
                if (lane == 31) { prev_tot = out_gt; out_gt += wi; }
            }
            __syncthreads();
            if (take) {
                uint32_t rank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
                emit_val(i, prev_tot + warp_hi[warp_id] + rank);
            }
            __syncthreads();
        }
        return;
    }

    int N_rnd = (N + 1023) & ~1023;
    // Pass A: emit strictly > ck in strictly ascending index order (0 atomics!)
    for (int base_i = 0; base_i < N_rnd; base_i += 1024) {
        int i = base_i + tid;
        bool take = (i < N) && (float_to_ordered_u32(s_row[i]) > ck);
        uint32_t mask = __ballot_sync(0xffffffffu, take);
        uint32_t wcnt = (uint32_t)__popc(mask);
        if (lane == 0) warp_tot[warp_id] = wcnt;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = warp_tot[lane];
            uint32_t wi = wt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t x = __shfl_up_sync(0xffffffffu, wi, off);
                if (lane >= off) wi += x;
            }
            warp_hi[lane] = wi - wt;
            if (lane == 31) { prev_tot = out_gt; out_gt += wi; }
        }
        __syncthreads();
        if (take) {
            uint32_t rank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
            emit_val(i, prev_tot + warp_hi[warp_id] + rank);
        }
        __syncthreads();
    }
    uint32_t total_gt = out_gt;
    uint32_t ties_need = (total_gt < (uint32_t)K) ? ((uint32_t)K - total_gt) : 0u;
    if (ties_need == 0u) return;

    // Pass B: fill exact remaining slots with keys == ck in strictly ascending index order!
    for (int base_i = 0; base_i < N_rnd; base_i += 1024) {
        int i = base_i + tid;
        bool take = (i < N) && (float_to_ordered_u32(s_row[i]) == ck);
        uint32_t mask = __ballot_sync(0xffffffffu, take);
        uint32_t wcnt = (uint32_t)__popc(mask);
        if (lane == 0) warp_tot[warp_id] = wcnt;
        __syncthreads();
        if (warp_id == 0) {
            uint32_t wt = warp_tot[lane];
            uint32_t wi = wt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t x = __shfl_up_sync(0xffffffffu, wi, off);
                if (lane >= off) wi += x;
            }
            warp_hi[lane] = wi - wt;
            if (lane == 31) { prev_tot = out_eq; out_eq += wi; }
        }
        __syncthreads();
        if (take) {
            uint32_t rank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
            uint32_t t_pos = prev_tot + warp_hi[warp_id] + rank;
            if (t_pos < ties_need) emit_val(i, total_gt + t_pos);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. ONE-LAUNCH Fused DSA FP8 KV + Indexer Q/K Quant (+ optional paged append!)
//    Kills PyTorch eager dsa_fp8_kv_quant (0.225 ms) + dsa_indexer_quant_fp8 (0.165 ms) -> ~0.015 ms/8L!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ue8m0_up_scale(float amax) {
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

__global__ void dsa_kv_idx_quant_append_kernel(
    const __nv_bfloat16* __restrict__ k_in,     // [B, 256] (nullable if !do_append)
    const __nv_bfloat16* __restrict__ v_in,     // [B, 256] (nullable if !do_append)
    const __nv_bfloat16* __restrict__ qi_in,    // [B, 4, 128]
    const __nv_bfloat16* __restrict__ ki_in,    // [B, 128] (nullable if !do_append)
    const float* __restrict__ wi_in,            // [B, 4]
    uint8_t* __restrict__ qif8_out,             // [B, 4, 128]
    float* __restrict__ wi_out,                 // [B, 4]
    uint8_t* __restrict__ pk_f8,                // [max_pages, 64, 256]
    float* __restrict__ pk_s,                   // [max_pages, 64, 2]
    uint8_t* __restrict__ pv_f8,                // [max_pages, 64, 256]
    float* __restrict__ pv_s,                   // [max_pages, 64, 2]
    uint8_t* __restrict__ pik_f8,               // [max_pages, 64, 128]
    float* __restrict__ pik_s,                  // [max_pages, 64]
    const int32_t* __restrict__ page_tables,    // [B, max_pages_seq]
    const int32_t* __restrict__ pos_ptr,        // [B]
    int max_pages_seq,
    int do_append
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_wm[4];

    auto quant_block128 = [&](const __nv_bfloat16* src, uint8_t* dst, float min_amax) -> float {
        float x = __bfloat162float(src[tid]);
        float am = warp_max_f(fabsf(x));
        if (lane == 0) s_wm[warp_id] = am;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
        amax = fmaxf(amax, min_amax);
        float sb = ue8m0_up_scale(amax);
        float inv = (sb == 0.0f) ? 0.0f : (1.0f / sb);
        float qv = fminf(fmaxf(x * inv, -448.0f), 448.0f);
        dst[tid] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        __syncthreads();
        return sb;
    };

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float qb = quant_block128(qi_in + (b * 4 + h) * 128, qif8_out + (b * 4 + h) * 128, 1e-10f);
        if (tid == 0) wi_out[b * 4 + h] = wi_in[b * 4 + h] * qb;
    }

    if (!do_append) return;
    int pos = pos_ptr[b];
    int64_t pp = (int64_t)page_tables[(int64_t)b * max_pages_seq + (pos >> 6)];
    int64_t row = pp * 64 + (pos & 63);

    float ks0 = quant_block128(k_in + b * 256 + 0,   pk_f8 + row * 256 + 0,   0.0f);
    float ks1 = quant_block128(k_in + b * 256 + 128, pk_f8 + row * 256 + 128, 0.0f);
    float vs0 = quant_block128(v_in + b * 256 + 0,   pv_f8 + row * 256 + 0,   0.0f);
    float vs1 = quant_block128(v_in + b * 256 + 128, pv_f8 + row * 256 + 128, 0.0f);
    float kis = quant_block128(ki_in + b * 128,      pik_f8 + row * 128,      1e-10f);
    if (tid == 0) {
        pk_s[row * 2 + 0] = ks0; pk_s[row * 2 + 1] = ks1;
        pv_s[row * 2 + 0] = vs0; pv_s[row * 2 + 1] = vs1;
        pik_s[row] = kis;
    }
}

// ---------------------------------------------------------------------------
// 4. MQA-Shared Split-K FP8 Sparse-MQA Decode (SPLIT_K=32 CTAs x B, 8 warps = 2 Q-heads/warp!)
//    Loads EACH valid K/V token ONCE into SMEM and dots against ALL 16 Q-heads (16x less K/V read!)
// ---------------------------------------------------------------------------
constexpr int MQA_SPLIT_K = 32;

void mqa_splitk_scratch_ensure(float** po, float** pm, float** pl) {
    static float* g_o = nullptr;
    static float* g_m = nullptr;
    static float* g_l = nullptr;
    if (g_o == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_o));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_m));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_l));
        // Max B=8, SPLIT_K=32, 16 Q-heads, 256 dims -> 4 MB (L2-resident!)
        cudaError_t e0 = cudaMalloc(&g_o, (size_t)8 * MQA_SPLIT_K * 16 * 256 * sizeof(float));
        cudaError_t e1 = cudaMalloc(&g_m, (size_t)8 * MQA_SPLIT_K * 16 * sizeof(float));
        cudaError_t e2 = cudaMalloc(&g_l, (size_t)8 * MQA_SPLIT_K * 16 * sizeof(float));
        ZL_CHECK((e0 == cudaSuccess && e1 == cudaSuccess && e2 == cudaSuccess), "mqa_splitk_scratch_ensure cudaMalloc failed: ");
    }
    *po = g_o; *pm = g_m; *pl = g_l;
}

__global__ void dsa_sparse_mqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [B, 16, 256]
    const uint8_t* __restrict__ kf8_pool,         // [max_pages, 64, 256]
    const float* __restrict__ ks_pool,            // [max_pages, 64, 2]
    const uint8_t* __restrict__ vf8_pool,         // [max_pages, 64, 256]
    const float* __restrict__ vs_pool,            // [max_pages, 64, 2]
    const int32_t* __restrict__ page_tables,      // [B, max_pages_seq]
    const int32_t* __restrict__ idx_ptr,          // [B, K_SEL]
    const int32_t* __restrict__ seq_len_ptr,      // [B]
    float* __restrict__ p_o,                      // [B, SPLIT_K, 16, 256]
    float* __restrict__ p_m,                      // [B, SPLIT_K, 16]
    float* __restrict__ p_l,                      // [B, SPLIT_K, 16]
    int max_pages_seq,
    int K_SEL,
    float sm_scale_log2
) {
    int sk = blockIdx.x; // 0..15
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256 threads = 8 warps (each warp owns 2 Q-heads!)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int d0 = lane * 8;
    int sl = seq_len_ptr[b];
    int h0 = warp_id * 2;
    int h1 = h0 + 1;

    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_ptr + ((int64_t)b * 16 + h0) * 256 + d0;
    const __nv_bfloat16* qp1 = qp0 + 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }

    float em0 = -1e30f, es0 = 0.0f, a0[8] = {0};
    float em1 = -1e30f, es1 = 0.0f, a1[8] = {0};

    int chunk = (K_SEL + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    int t_beg = sk * chunk;
    int t_end = min(K_SEL, t_beg + chunk);
    const int32_t* pt_b = page_tables + (int64_t)b * max_pages_seq;
    const int32_t* idx_b = idx_ptr + (int64_t)b * K_SEL;

    // 8-token parallel warp staging (8x fewer barriers + 0-barrier skip on empty/OOB chunks!)
    __shared__ float s_k[8][256];
    __shared__ float s_v[8][256];

    for (int t0 = t_beg; t0 < t_end; t0 += 8) {
        int n_val = 0;
        int toks[8];
        int lim = min(8, t_end - t0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= lim) break;
            int tok = idx_b[t0 + j];
            if (tok >= 0 && tok < sl) toks[n_val++] = tok;
        }
        if (n_val == 0) continue; // ZERO barriers, ZERO K/V reads!

        if (warp_id < n_val) {
            int tok = toks[warp_id];
            int64_t pp = (int64_t)pt_b[tok >> 6];
            int64_t row = pp * 64 + (tok & 63);
            int sc_idx = lane >> 4;
            float ksc = ks_pool[row * 2 + sc_idx];
            float vsc = vs_pool[row * 2 + sc_idx];
            uint2 k8 = *reinterpret_cast<const uint2*>(kf8_pool + row * 256 + d0);
            uint2 v8 = *reinterpret_cast<const uint2*>(vf8_pool + row * 256 + d0);
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k8);
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
            __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[0] | (kb[1] << 8)), __NV_E4M3);
            __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[2] | (kb[3] << 8)), __NV_E4M3);
            __half2_raw kh2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[4] | (kb[5] << 8)), __NV_E4M3);
            __half2_raw kh3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[6] | (kb[7] << 8)), __NV_E4M3);
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&kh0));
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&kh1));
            float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&kh2));
            float2 f3 = __half22float2(*reinterpret_cast<__half2*>(&kh3));
            *reinterpret_cast<float4*>(s_k[warp_id] + d0) = make_float4(f0.x * ksc, f0.y * ksc, f1.x * ksc, f1.y * ksc);
            *reinterpret_cast<float4*>(s_k[warp_id] + d0 + 4) = make_float4(f2.x * ksc, f2.y * ksc, f3.x * ksc, f3.y * ksc);
            __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[0] | (vb[1] << 8)), __NV_E4M3);
            __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[2] | (vb[3] << 8)), __NV_E4M3);
            __half2_raw vh2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[4] | (vb[5] << 8)), __NV_E4M3);
            __half2_raw vh3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[6] | (vb[7] << 8)), __NV_E4M3);
            float2 g0 = __half22float2(*reinterpret_cast<__half2*>(&vh0));
            float2 g1 = __half22float2(*reinterpret_cast<__half2*>(&vh1));
            float2 g2 = __half22float2(*reinterpret_cast<__half2*>(&vh2));
            float2 g3 = __half22float2(*reinterpret_cast<__half2*>(&vh3));
            *reinterpret_cast<float4*>(s_v[warp_id] + d0) = make_float4(g0.x * vsc, g0.y * vsc, g1.x * vsc, g1.y * vsc);
            *reinterpret_cast<float4*>(s_v[warp_id] + d0 + 4) = make_float4(g2.x * vsc, g2.y * vsc, g3.x * vsc, g3.y * vsc);
        }
        __syncthreads();
        for (int j = 0; j < n_val; ++j) {
            float4 k4a = *reinterpret_cast<const float4*>(s_k[j] + d0);
            float4 k4b = *reinterpret_cast<const float4*>(s_k[j] + d0 + 4);
            float4 v4a = *reinterpret_cast<const float4*>(s_v[j] + d0);
            float4 v4b = *reinterpret_cast<const float4*>(s_v[j] + d0 + 4);
            float dot0 = fmaf(q0[0], k4a.x, fmaf(q0[1], k4a.y, fmaf(q0[2], k4a.z, fmaf(q0[3], k4a.w,
                         fmaf(q0[4], k4b.x, fmaf(q0[5], k4b.y, fmaf(q0[6], k4b.z, q0[7] * k4b.w)))))));
            float dot1 = fmaf(q1[0], k4a.x, fmaf(q1[1], k4a.y, fmaf(q1[2], k4a.z, fmaf(q1[3], k4a.w,
                         fmaf(q1[4], k4b.x, fmaf(q1[5], k4b.y, fmaf(q1[6], k4b.z, q1[7] * k4b.w)))))));
            dot0 = warp_sum_f(dot0) * sm_scale_log2;
            dot1 = warp_sum_f(dot1) * sm_scale_log2;
            float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
            float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f;
            float r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
            float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
            em0 = nm0; em1 = nm1;
            es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
            a0[0] = fmaf(a0[0], r0, p0 * v4a.x); a0[1] = fmaf(a0[1], r0, p0 * v4a.y);
            a0[2] = fmaf(a0[2], r0, p0 * v4a.z); a0[3] = fmaf(a0[3], r0, p0 * v4a.w);
            a0[4] = fmaf(a0[4], r0, p0 * v4b.x); a0[5] = fmaf(a0[5], r0, p0 * v4b.y);
            a0[6] = fmaf(a0[6], r0, p0 * v4b.z); a0[7] = fmaf(a0[7], r0, p0 * v4b.w);
            a1[0] = fmaf(a1[0], r1, p1 * v4a.x); a1[1] = fmaf(a1[1], r1, p1 * v4a.y);
            a1[2] = fmaf(a1[2], r1, p1 * v4a.z); a1[3] = fmaf(a1[3], r1, p1 * v4a.w);
            a1[4] = fmaf(a1[4], r1, p1 * v4b.x); a1[5] = fmaf(a1[5], r1, p1 * v4b.y);
            a1[6] = fmaf(a1[6], r1, p1 * v4b.z); a1[7] = fmaf(a1[7], r1, p1 * v4b.w);
        }
        __syncthreads();
    }

    int64_t mb = ((int64_t)b * MQA_SPLIT_K + sk) * 16;
    if (lane == 0) {
        p_m[mb + h0] = em0; p_l[mb + h0] = es0;
        p_m[mb + h1] = em1; p_l[mb + h1] = es1;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p_o[(mb + h0) * 256 + d0 + i] = a0[i];
        p_o[(mb + h1) * 256 + d0 + i] = a1[i];
    }
}

__global__ void dsa_mqa_merge_splitk_kernel(
    const float* __restrict__ p_o,                // [B, MQA_SPLIT_K, 16, 256]
    const float* __restrict__ p_m,                // [B, MQA_SPLIT_K, 16]
    const float* __restrict__ p_l,                // [B, MQA_SPLIT_K, 16]
    __nv_bfloat16* __restrict__ o_bf16,           // [B, 16, 256] (if !out_raw_lse)
    float* __restrict__ o_f32_unnorm,             // [B, 16, 256] (if out_raw_lse)
    float* __restrict__ m_out,                    // [B, 16]
    float* __restrict__ l_out,                    // [B, 16]
    int out_raw_lse,
    int n_splits
) {
    int h = blockIdx.x; // 0..15
    int b = blockIdx.y;
    int d = threadIdx.x; // 256
    float g_max = -1e30f;
    for (int sk = 0; sk < n_splits; ++sk) {
        int64_t idx = ((int64_t)b * MQA_SPLIT_K + sk) * 16 + h;
        if (p_l[idx] > 0.0f) g_max = fmaxf(g_max, p_m[idx]);
    }
    float g_sum = 0.0f;
    float o_tot = 0.0f;
    for (int sk = 0; sk < n_splits; ++sk) {
        int64_t idx = ((int64_t)b * MQA_SPLIT_K + sk) * 16 + h;
        float lv = p_l[idx];
        if (lv > 0.0f) {
            float rw = exp2f(p_m[idx] - g_max);
            g_sum += lv * rw;
            o_tot += p_o[idx * 256 + d] * rw;
        }
    }
    if (out_raw_lse) {
        o_f32_unnorm[((int64_t)b * 16 + h) * 256 + d] = o_tot;
        if (d == 0) {
            m_out[b * 16 + h] = (g_sum > 0.0f) ? g_max : -__int_as_float(0x7f800000);
            l_out[b * 16 + h] = g_sum;
        }
    } else {
        o_bf16[((int64_t)b * 16 + h) * 256 + d] = __float2bfloat16((g_sum > 0.0f) ? (o_tot / g_sum) : 0.0f);
    }
}

// ---------------------------------------------------------------------------
// 4b. Multi-CTA Hot-FP8 Window Split-8 Decode (8 CTAs/batch: 4 hot pages x 2 halves of 32 toks!)
// ---------------------------------------------------------------------------
__global__ void zl2_decode_hot_fp8_split8_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [B, 16, 256]
    const uint8_t* __restrict__ hkf8_pool,        // [max_slots, num_dsa, 4, 64, 256]
    const float* __restrict__ hks_pool,           // [max_slots, num_dsa, 4, 64, 2]
    const uint8_t* __restrict__ hvf8_pool,        // [max_slots, num_dsa, 4, 64, 256]
    const float* __restrict__ hvs_pool,           // [max_slots, num_dsa, 4, 64, 2]
    const int32_t* __restrict__ hlp_pool,         // [max_slots, 4]
    const int32_t* __restrict__ slot_ids,         // [B]
    const int32_t* __restrict__ seq_lens,         // [B]
    float* __restrict__ p_o,                      // [B, MQA_SPLIT_K, 16, 256]
    float* __restrict__ p_m,                      // [B, MQA_SPLIT_K, 16]
    float* __restrict__ p_l,                      // [B, MQA_SPLIT_K, 16]
    int dsa_li,
    int num_dsa,
    float sm_scale_log2
) {
    int sk = blockIdx.x; // 0..7
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256 threads = 8 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int d0 = lane * 8;
    int h0 = warp_id * 2;
    int h1 = h0 + 1;
    int64_t mb = ((int64_t)b * MQA_SPLIT_K + sk) * 16;

    int hs = sk >> 1; // 0..3
    int off_beg = (sk & 1) * 32;
    int off_end = off_beg + 32;
    int64_t slot = (int64_t)slot_ids[b];
    int sl = seq_lens[b];
    int lp = hlp_pool[slot * HOT_PAGES + hs];
    if (lp < 0 || lp * PAGE_TOK + off_beg >= sl) {
        if (lane == 0) {
            p_m[mb + h0] = -1e30f; p_l[mb + h0] = 0.0f;
            p_m[mb + h1] = -1e30f; p_l[mb + h1] = 0.0f;
        }
        return;
    }

    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_ptr + ((int64_t)b * 16 + h0) * 256 + d0;
    const __nv_bfloat16* qp1 = qp0 + 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }

    float em0 = -1e30f, es0 = 0.0f, a0[8] = {0};
    float em1 = -1e30f, es1 = 0.0f, a1[8] = {0};

    int valid_end = min(off_end, sl - lp * PAGE_TOK);
    int64_t page_row_base = ((slot * num_dsa + dsa_li) * HOT_PAGES + hs) * PAGE_TOK;
    int sc_idx = lane >> 4;
    __shared__ float s_k[8][256];
    __shared__ float s_v[8][256];

    for (int off0 = off_beg; off0 < valid_end; off0 += 8) {
        int n_val = min(8, valid_end - off0);
        if (warp_id < n_val) {
            int64_t h_row = page_row_base + (off0 + warp_id);
            float ksc = hks_pool[h_row * 2 + sc_idx];
            float vsc = hvs_pool[h_row * 2 + sc_idx];
            uint2 k8 = *reinterpret_cast<const uint2*>(hkf8_pool + h_row * 256 + d0);
            uint2 v8 = *reinterpret_cast<const uint2*>(hvf8_pool + h_row * 256 + d0);
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k8);
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
            __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[0] | (kb[1] << 8)), __NV_E4M3);
            __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[2] | (kb[3] << 8)), __NV_E4M3);
            __half2_raw kh2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[4] | (kb[5] << 8)), __NV_E4M3);
            __half2_raw kh3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[6] | (kb[7] << 8)), __NV_E4M3);
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&kh0));
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&kh1));
            float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&kh2));
            float2 f3 = __half22float2(*reinterpret_cast<__half2*>(&kh3));
            *reinterpret_cast<float4*>(s_k[warp_id] + d0) = make_float4(f0.x * ksc, f0.y * ksc, f1.x * ksc, f1.y * ksc);
            *reinterpret_cast<float4*>(s_k[warp_id] + d0 + 4) = make_float4(f2.x * ksc, f2.y * ksc, f3.x * ksc, f3.y * ksc);
            __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[0] | (vb[1] << 8)), __NV_E4M3);
            __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[2] | (vb[3] << 8)), __NV_E4M3);
            __half2_raw vh2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[4] | (vb[5] << 8)), __NV_E4M3);
            __half2_raw vh3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[6] | (vb[7] << 8)), __NV_E4M3);
            float2 g0 = __half22float2(*reinterpret_cast<__half2*>(&vh0));
            float2 g1 = __half22float2(*reinterpret_cast<__half2*>(&vh1));
            float2 g2 = __half22float2(*reinterpret_cast<__half2*>(&vh2));
            float2 g3 = __half22float2(*reinterpret_cast<__half2*>(&vh3));
            *reinterpret_cast<float4*>(s_v[warp_id] + d0) = make_float4(g0.x * vsc, g0.y * vsc, g1.x * vsc, g1.y * vsc);
            *reinterpret_cast<float4*>(s_v[warp_id] + d0 + 4) = make_float4(g2.x * vsc, g2.y * vsc, g3.x * vsc, g3.y * vsc);
        }
        __syncthreads();
        for (int j = 0; j < n_val; ++j) {
            float4 k4a = *reinterpret_cast<const float4*>(s_k[j] + d0);
            float4 k4b = *reinterpret_cast<const float4*>(s_k[j] + d0 + 4);
            float4 v4a = *reinterpret_cast<const float4*>(s_v[j] + d0);
            float4 v4b = *reinterpret_cast<const float4*>(s_v[j] + d0 + 4);
            float dot0 = fmaf(q0[0], k4a.x, fmaf(q0[1], k4a.y, fmaf(q0[2], k4a.z, fmaf(q0[3], k4a.w,
                         fmaf(q0[4], k4b.x, fmaf(q0[5], k4b.y, fmaf(q0[6], k4b.z, q0[7] * k4b.w)))))));
            float dot1 = fmaf(q1[0], k4a.x, fmaf(q1[1], k4a.y, fmaf(q1[2], k4a.z, fmaf(q1[3], k4a.w,
                         fmaf(q1[4], k4b.x, fmaf(q1[5], k4b.y, fmaf(q1[6], k4b.z, q1[7] * k4b.w)))))));
            dot0 = warp_sum_f(dot0) * sm_scale_log2;
            dot1 = warp_sum_f(dot1) * sm_scale_log2;
            float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
            float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f;
            float r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
            float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
            em0 = nm0; em1 = nm1;
            es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
            a0[0] = fmaf(a0[0], r0, p0 * v4a.x); a0[1] = fmaf(a0[1], r0, p0 * v4a.y);
            a0[2] = fmaf(a0[2], r0, p0 * v4a.z); a0[3] = fmaf(a0[3], r0, p0 * v4a.w);
            a0[4] = fmaf(a0[4], r0, p0 * v4b.x); a0[5] = fmaf(a0[5], r0, p0 * v4b.y);
            a0[6] = fmaf(a0[6], r0, p0 * v4b.z); a0[7] = fmaf(a0[7], r0, p0 * v4b.w);
            a1[0] = fmaf(a1[0], r1, p1 * v4a.x); a1[1] = fmaf(a1[1], r1, p1 * v4a.y);
            a1[2] = fmaf(a1[2], r1, p1 * v4a.z); a1[3] = fmaf(a1[3], r1, p1 * v4a.w);
            a1[4] = fmaf(a1[4], r1, p1 * v4b.x); a1[5] = fmaf(a1[5], r1, p1 * v4b.y);
            a1[6] = fmaf(a1[6], r1, p1 * v4b.z); a1[7] = fmaf(a1[7], r1, p1 * v4b.w);
        }
        __syncthreads();
    }

    if (lane == 0) {
        p_m[mb + h0] = em0; p_l[mb + h0] = es0;
        p_m[mb + h1] = em1; p_l[mb + h1] = es1;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p_o[(mb + h0) * 256 + d0 + i] = a0[i];
        p_o[(mb + h1) * 256 + d0 + i] = a1[i];
    }
}

// ---------------------------------------------------------------------------
// 5. MQA-Shared Split-K Rotated ZL2 Decode (SPLIT_K=16, 8 KB float4 FP32 LUT!)
//    1 lane = 1 VQ8Z code (8 dims -> 32 * 8 = 256 dims!), loaded ONCE across ALL 16 Q-heads!
// ---------------------------------------------------------------------------
__global__ void zl2_decode_rotated_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_rot,      // [B, 16, 256]
    const int16_t* __restrict__ pk_code,          // [max_pages, 64, 32]
    const __half* __restrict__ pk_sc,             // [max_pages, 64, 2]
    const int16_t* __restrict__ pv_code,          // [max_pages, 64, 32]
    const __half* __restrict__ pv_sc,             // [max_pages, 64, 2]
    const int8_t* __restrict__ lut_i8,            // [256, 8]
    float lut_sc,
    const int32_t* __restrict__ page_tables,      // [B, max_pages_seq]
    const int32_t* __restrict__ topk_abs,         // [B, K_SEL]
    const int32_t* __restrict__ hlp,              // [max_slots, 4]
    const int32_t* __restrict__ slot_ids,         // [B]
    const int32_t* __restrict__ seq_lens,         // [B]
    float* __restrict__ p_o,                      // [B, SPLIT_K, 16, 256]
    float* __restrict__ p_m,                      // [B, SPLIT_K, 16]
    float* __restrict__ p_l,                      // [B, SPLIT_K, 16]
    int max_pages_seq,
    int K_SEL,
    float sm_scale_log2,
    int skip_hot
) {
    int sk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256 threads = 8 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int d0 = lane * 8;
    int sl = seq_lens[b];
    int slot = slot_ids[b];
    int hp0 = skip_hot ? hlp[slot * 4 + 0] : -99;
    int hp1 = skip_hot ? hlp[slot * 4 + 1] : -99;
    int hp2 = skip_hot ? hlp[slot * 4 + 2] : -99;
    int hp3 = skip_hot ? hlp[slot * 4 + 3] : -99;

    // Zero-SMEM L1 __ldg(uint2) LUT + 8-token parallel warp staging (0-barrier skip on empty/hot!)
    const uint2* lut64 = reinterpret_cast<const uint2*>(lut_i8);
    __shared__ float s_k[8][256];
    __shared__ float s_v[8][256];

    int h0 = warp_id * 2, h1 = h0 + 1;
    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_rot + ((int64_t)b * 16 + h0) * 256 + d0;
    const __nv_bfloat16* qp1 = qp0 + 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }

    float em0 = -1e30f, es0 = 0.0f, a0[8] = {0};
    float em1 = -1e30f, es1 = 0.0f, a1[8] = {0};

    int chunk = (K_SEL + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    int t_beg = sk * chunk;
    int t_end = min(K_SEL, t_beg + chunk);
    const int32_t* pt_b = page_tables + (int64_t)b * max_pages_seq;
    const int32_t* tk_b = topk_abs + (int64_t)b * K_SEL;

    for (int t0 = t_beg; t0 < t_end; t0 += 8) {
        int n_val = 0;
        int toks[8];
        int lim = min(8, t_end - t0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= lim) break;
            int tok = tk_b[t0 + j];
            int lp = tok >> 6;
            if (tok >= 0 && tok < sl && (!skip_hot || (lp != hp0 && lp != hp1 && lp != hp2 && lp != hp3))) {
                toks[n_val++] = tok;
            }
        }
        if (n_val == 0) continue; // ZERO barriers, ZERO K/V reads!

        if (warp_id < n_val) {
            int tok = toks[warp_id];
            int64_t pp = (int64_t)pt_b[tok >> 6];
            int64_t row = pp * 64 + (tok & 63);
            int blk = lane >> 4;
            float ksc = __half2float(pk_sc[row * 2 + blk]) * lut_sc;
            float vsc = __half2float(pv_sc[row * 2 + blk]) * lut_sc;
            uint32_t kc = (uint32_t)(uint16_t)pk_code[row * 32 + lane];
            uint32_t vc = (uint32_t)(uint16_t)pv_code[row * 32 + lane];
            uint32_t kai = kc & 0xFFu, knm = (kc >> 8) & 0xFFu;
            uint32_t vai = vc & 0xFFu, vnm = (vc >> 8) & 0xFFu;
            uint2 klv = __ldg(lut64 + kai);
            uint2 vlv = __ldg(lut64 + vai);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&klv);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vlv);
            auto dk = [&](int i) { float w = (float)kb[i]; return ((knm >> i) & 1u ? -w : w) * ksc; };
            auto dv = [&](int i) { float w = (float)vb[i]; return ((vnm >> i) & 1u ? -w : w) * vsc; };
            *reinterpret_cast<float4*>(s_k[warp_id] + d0) = make_float4(dk(0), dk(1), dk(2), dk(3));
            *reinterpret_cast<float4*>(s_k[warp_id] + d0 + 4) = make_float4(dk(4), dk(5), dk(6), dk(7));
            *reinterpret_cast<float4*>(s_v[warp_id] + d0) = make_float4(dv(0), dv(1), dv(2), dv(3));
            *reinterpret_cast<float4*>(s_v[warp_id] + d0 + 4) = make_float4(dv(4), dv(5), dv(6), dv(7));
        }
        __syncthreads();
        for (int j = 0; j < n_val; ++j) {
            float4 k4a = *reinterpret_cast<const float4*>(s_k[j] + d0);
            float4 k4b = *reinterpret_cast<const float4*>(s_k[j] + d0 + 4);
            float4 v4a = *reinterpret_cast<const float4*>(s_v[j] + d0);
            float4 v4b = *reinterpret_cast<const float4*>(s_v[j] + d0 + 4);
            float dot0 = fmaf(q0[0], k4a.x, fmaf(q0[1], k4a.y, fmaf(q0[2], k4a.z, fmaf(q0[3], k4a.w,
                         fmaf(q0[4], k4b.x, fmaf(q0[5], k4b.y, fmaf(q0[6], k4b.z, q0[7] * k4b.w)))))));
            float dot1 = fmaf(q1[0], k4a.x, fmaf(q1[1], k4a.y, fmaf(q1[2], k4a.z, fmaf(q1[3], k4a.w,
                         fmaf(q1[4], k4b.x, fmaf(q1[5], k4b.y, fmaf(q1[6], k4b.z, q1[7] * k4b.w)))))));
            dot0 = warp_sum_f(dot0) * sm_scale_log2;
            dot1 = warp_sum_f(dot1) * sm_scale_log2;
            float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
            float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f;
            float r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
            float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
            em0 = nm0; em1 = nm1;
            es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
            a0[0] = fmaf(a0[0], r0, p0 * v4a.x); a0[1] = fmaf(a0[1], r0, p0 * v4a.y);
            a0[2] = fmaf(a0[2], r0, p0 * v4a.z); a0[3] = fmaf(a0[3], r0, p0 * v4a.w);
            a0[4] = fmaf(a0[4], r0, p0 * v4b.x); a0[5] = fmaf(a0[5], r0, p0 * v4b.y);
            a0[6] = fmaf(a0[6], r0, p0 * v4b.z); a0[7] = fmaf(a0[7], r0, p0 * v4b.w);
            a1[0] = fmaf(a1[0], r1, p1 * v4a.x); a1[1] = fmaf(a1[1], r1, p1 * v4a.y);
            a1[2] = fmaf(a1[2], r1, p1 * v4a.z); a1[3] = fmaf(a1[3], r1, p1 * v4a.w);
            a1[4] = fmaf(a1[4], r1, p1 * v4b.x); a1[5] = fmaf(a1[5], r1, p1 * v4b.y);
            a1[6] = fmaf(a1[6], r1, p1 * v4b.z); a1[7] = fmaf(a1[7], r1, p1 * v4b.w);
        }
        __syncthreads();
    }

    int64_t mb = ((int64_t)b * MQA_SPLIT_K + sk) * 16;
    if (lane == 0) {
        p_m[mb + h0] = em0; p_l[mb + h0] = es0;
        p_m[mb + h1] = em1; p_l[mb + h1] = es1;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p_o[(mb + h0) * 256 + d0 + i] = a0[i];
        p_o[(mb + h1) * 256 + d0 + i] = a1[i];
    }
}

// ---------------------------------------------------------------------------
// 6. Exact 7-Stage FWHT-128 Helpers for ZL2 (q_rot + qi_rot, and o_inv + 2-way LSE merge!)
//    FORWARD: (x @ rht_t) = H_128 @ (s_row * x) / sqrt(128)
//    INVERSE: (o @ rht_bf16) = s_row * (H_128 @ o) / sqrt(128)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fwht128_block(float& v, int tid, float* s_tmp) {
    #pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, v, st);
        v = ((tid & st) == 0) ? (v + peer) : (peer - v);
    }
    s_tmp[tid] = v;
    __syncthreads();
    float p32 = s_tmp[tid ^ 32];
    v = ((tid & 32) == 0) ? (v + p32) : (p32 - v);
    __syncthreads();
    s_tmp[tid] = v;
    __syncthreads();
    float p64 = s_tmp[tid ^ 64];
    v = ((tid & 64) == 0) ? (v + p64) : (p64 - v);
}

__global__ void zl2_fwht_q_kernel(
    const __nv_bfloat16* __restrict__ q_in,       // [B, 16, 256] (32 vecs of 128 per B!)
    const uint8_t* __restrict__ qi_f8_in,         // [B, 4, 128] (4 vecs of 128 per B) or null
    const __nv_bfloat16* __restrict__ rht_t,      // [128, 128]
    __nv_bfloat16* __restrict__ q_rot_out,        // [B, 16, 256]
    __nv_bfloat16* __restrict__ qi_rot_out        // [B, 4, 128] or null
) {
    int vec = blockIdx.x; // 0..31 for Q, 32..35 for qi
    int b = blockIdx.y;
    int tid = threadIdx.x; // 128 threads
    __shared__ float s_tmp[128];
    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    float v;
    if (vec < 32) {
        v = __bfloat162float(q_in[(int64_t)b * 4096 + vec * 128 + tid]) * sgn;
        fwht128_block(v, tid, s_tmp);
        q_rot_out[(int64_t)b * 4096 + vec * 128 + tid] = __float2bfloat16(v * 0.08838834764831845f);
    } else if (qi_f8_in != nullptr) {
        int qiv = vec - 32;
        __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)qi_f8_in[(int64_t)b * 512 + qiv * 128 + tid], __NV_E4M3);
        v = __half2float(*reinterpret_cast<__half*>(&hr)) * sgn;
        fwht128_block(v, tid, s_tmp);
        qi_rot_out[(int64_t)b * 512 + qiv * 128 + tid] = __float2bfloat16(v * 0.08838834764831845f);
    }
}

__global__ void zl2_fwht_merge_kernel(
    const float* __restrict__ o_fp8,              // [B, 16, 256]
    const float* __restrict__ m_fp8,              // [B, 16]
    const float* __restrict__ l_fp8,              // [B, 16]
    const float* __restrict__ o_rot,              // [B, 16, 256]
    const float* __restrict__ m_zl2,              // [B, 16]
    const float* __restrict__ l_zl2,              // [B, 16]
    const __nv_bfloat16* __restrict__ rht_t,      // [128, 128]
    __nv_bfloat16* __restrict__ o_out             // [B, 16, 256]
) {
    // 1 CTA per (h, half in 0..1, b) -> grid (32, B), 128 threads!
    int hh = blockIdx.x; // 0..31 -> h = hh>>1, half = hh&1
    int b = blockIdx.y;
    int h = hh >> 1;
    int half = hh & 1;
    int tid = threadIdx.x; // 128
    __shared__ float s_tmp[128];

    int64_t off = ((int64_t)b * 16 + h) * 256 + half * 128 + tid;
    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    float v = o_rot[off];
    fwht128_block(v, tid, s_tmp);
    float o_inv = v * sgn * 0.08838834764831845f;

    float mf = m_fp8[b * 16 + h], lf = l_fp8[b * 16 + h];
    float mz = m_zl2[b * 16 + h], lz = l_zl2[b * 16 + h];
    float gm = fmaxf(mf, mz);
    float rf = (lf > 0.0f) ? exp2f(mf - gm) : 0.0f;
    float rz = (lz > 0.0f) ? exp2f(mz - gm) : 0.0f;
    float den = lf * rf + lz * rz;
    float merged = (den > 0.0f) ? ((o_fp8[off] * rf + o_inv * rz) / den) : 0.0f;
    o_out[off] = __float2bfloat16(merged);
}

} // namespace zl2_ns


namespace zl {
namespace k {

void gdp_1tok(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate,
    __nv_bfloat16* conv_pool, float* ssm_pool, const int32_t* slot_ids,
    const __nv_bfloat16* conv_w, const float* a_log, const float* dt_bias, const __nv_bfloat16* o_norm,
    __nv_bfloat16* o_out, int B, int gdp_li, int num_gdp, cudaStream_t st
) {
    bool use_pdl = zl::pdl_enabled_flag();
    int vs = get_gdp_1tok_vsplits();
    if (vs == 1 || B > 8) {
        ZL_LAUNCH_PDL(use_pdl,
            gdp_ns::gdp_1tok_fused_kernel<true>, gdp_ns::gdp_1tok_fused_kernel<false>,
            dim3(24, B), 128, 0, st,
            q, k, v, dec, beta, gate, conv_pool, ssm_pool, slot_ids,
            conv_w, a_log, dt_bias, o_norm, o_out, gdp_li, num_gdp);
        return;
    }
    __nv_bfloat16* qkv_c = gdp_ns::gdp1_qkvc_scratch_ensure();
    float* og_f32 = gdp_ns::gdp1_og_scratch_ensure();
    ZL_LAUNCH_PDL(use_pdl,
        gdp_ns::gdp_1tok_conv_silu_kernel<true>, gdp_ns::gdp_1tok_conv_silu_kernel<false>,
        dim3((gdp_ns::CONV_DIM + 63) / 64, B), 64, 0, st,
        q, k, v, conv_pool, slot_ids, conv_w, qkv_c, gdp_li, num_gdp);
    int eff_vs = (B > 1 && vs == 8) ? 4 : vs;
    if (eff_vs == 8) {
        ZL_LAUNCH_PDL(use_pdl,
            (gdp_ns::gdp_1tok_state_splitv_kernel<8, true>), (gdp_ns::gdp_1tok_state_splitv_kernel<8, false>),
            dim3(24, 8, B), 128, 0, st,
            qkv_c, dec, beta, gate, ssm_pool, slot_ids, a_log, dt_bias, og_f32, gdp_li, num_gdp);
    } else {
        ZL_LAUNCH_PDL(use_pdl,
            (gdp_ns::gdp_1tok_state_splitv_kernel<4, true>), (gdp_ns::gdp_1tok_state_splitv_kernel<4, false>),
            dim3(24, 4, B), 128, 0, st,
            qkv_c, dec, beta, gate, ssm_pool, slot_ids, a_log, dt_bias, og_f32, gdp_li, num_gdp);
    }
    ZL_LAUNCH_PDL(use_pdl,
        gdp_ns::gdp_1tok_rmsnorm_kernel<true>, gdp_ns::gdp_1tok_rmsnorm_kernel<false>,
        dim3(24, B), 64, 0, st,
        og_f32, o_norm, o_out);
}

void dsa_kv_idx_quant_append(
    const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const __nv_bfloat16* qi_in, const __nv_bfloat16* ki_in, const float* wi_in,
    uint8_t* qif8_out, float* wi_out,
    uint8_t* pk_f8, float* pk_s, uint8_t* pv_f8, float* pv_s,
    uint8_t* pik_f8, float* pik_s,
    const int32_t* page_tables, const int32_t* pos_ptr,
    int B, int max_pages_seq, bool do_append, cudaStream_t st
) {
    zl2_ns::dsa_kv_idx_quant_append_kernel<<<B, 128, 0, st>>>(
        do_append ? k_new : nullptr, do_append ? v_new : nullptr,
        qi_in, do_append ? ki_in : nullptr, wi_in,
        qif8_out, wi_out,
        do_append ? pk_f8 : nullptr, do_append ? pk_s : nullptr,
        do_append ? pv_f8 : nullptr, do_append ? pv_s : nullptr,
        do_append ? pik_f8 : nullptr, do_append ? pik_s : nullptr,
        do_append ? page_tables : nullptr, do_append ? pos_ptr : nullptr,
        max_pages_seq, do_append ? 1 : 0);
}

void dsa_sparse_mqa_fast(
    const __nv_bfloat16* q,
    const uint8_t* kf8_pool, const float* ks_pool,
    const uint8_t* vf8_pool, const float* vs_pool,
    const int32_t* page_tables, const int32_t* idx_ptr, const int32_t* seq_len_ptr,
    __nv_bfloat16* o_out, int B, int max_pages_seq, int K_SEL, float sm_scale_log2,
    cudaStream_t st
) {
    ZL_CHECK(B <= 8, "dsa_sparse_mqa_fast supports B<=8");
    float *po = nullptr, *pm = nullptr, *pl = nullptr;
    zl2_ns::mqa_splitk_scratch_ensure(&po, &pm, &pl);
    zl2_ns::dsa_sparse_mqa_splitk_kernel<<<dim3(zl2_ns::MQA_SPLIT_K, B), 256, 0, st>>>(
        q, kf8_pool, ks_pool, vf8_pool, vs_pool, page_tables, idx_ptr, seq_len_ptr,
        po, pm, pl, max_pages_seq, K_SEL, sm_scale_log2);
    zl2_ns::dsa_mqa_merge_splitk_kernel<<<dim3(16, B), 256, 0, st>>>(
        po, pm, pl, o_out, nullptr, nullptr, nullptr, 0, zl2_ns::MQA_SPLIT_K);
}

void zl2_decode_hot_fp8_lse(
    const __nv_bfloat16* q,
    const uint8_t* hkf8, const float* hks,
    const uint8_t* hvf8, const float* hvs,
    const int32_t* hlp, const int32_t* slot_ids, const int32_t* seq_lens,
    float* o_fp8_out, float* m_fp8_out, float* l_fp8_out,
    int B, int dsa_li, int num_dsa, float sm_scale_log2, cudaStream_t st
) {
    ZL_CHECK(B <= 8, "zl2_decode_hot_fp8_lse supports B<=8");
    float *po = nullptr, *pm = nullptr, *pl = nullptr;
    zl2_ns::mqa_splitk_scratch_ensure(&po, &pm, &pl);
    zl2_ns::zl2_decode_hot_fp8_split8_kernel<<<dim3(8, B), 256, 0, st>>>(
        q, hkf8, hks, hvf8, hvs, hlp, slot_ids, seq_lens, po, pm, pl, dsa_li, num_dsa, sm_scale_log2);
    zl2_ns::dsa_mqa_merge_splitk_kernel<<<dim3(16, B), 256, 0, st>>>(
        po, pm, pl, nullptr, o_fp8_out, m_fp8_out, l_fp8_out, 1, 8);
}

void zl2_decode_rotated_lse(
    const __nv_bfloat16* q_rot,
    const int16_t* pk_code, const __half* pk_sc,
    const int16_t* pv_code, const __half* pv_sc,
    const int8_t* lut_i8, float lut_sc,
    const int32_t* page_tables, const int32_t* topk_abs,
    const int32_t* hlp, const int32_t* slot_ids, const int32_t* seq_lens,
    float* o_rot_out, float* m_zl2_out, float* l_zl2_out,
    int B, int max_pages_seq, int K_SEL, float sm_scale_log2, bool skip_hot,
    cudaStream_t st
) {
    ZL_CHECK(B <= 8, "zl2_decode_rotated_lse supports B<=8");
    float *po = nullptr, *pm = nullptr, *pl = nullptr;
    zl2_ns::mqa_splitk_scratch_ensure(&po, &pm, &pl);
    zl2_ns::zl2_decode_rotated_splitk_kernel<<<dim3(zl2_ns::MQA_SPLIT_K, B), 256, 0, st>>>(
        q_rot, pk_code, pk_sc, pv_code, pv_sc, lut_i8, lut_sc, page_tables, topk_abs,
        hlp, slot_ids, seq_lens, po, pm, pl, max_pages_seq, K_SEL, sm_scale_log2, skip_hot ? 1 : 0);
    zl2_ns::dsa_mqa_merge_splitk_kernel<<<dim3(16, B), 256, 0, st>>>(
        po, pm, pl, nullptr, o_rot_out, m_zl2_out, l_zl2_out, 1, zl2_ns::MQA_SPLIT_K);
}

void zl2_fwht_q(
    const __nv_bfloat16* q, const uint8_t* qi_f8,
    const __nv_bfloat16* rht_t,
    __nv_bfloat16* q_rot_out, __nv_bfloat16* qi_rot_out,
    int B, cudaStream_t st
) {
    bool has_qi = (qi_f8 != nullptr && qi_rot_out != nullptr);
    zl2_ns::zl2_fwht_q_kernel<<<dim3(has_qi ? 36 : 32, B), 128, 0, st>>>(
        q, has_qi ? qi_f8 : nullptr, rht_t, q_rot_out, has_qi ? qi_rot_out : nullptr);
}

void zl2_fwht_merge(
    const float* o_fp8, const float* m_fp8, const float* l_fp8,
    const float* o_rot, const float* m_zl2, const float* l_zl2,
    const __nv_bfloat16* rht_t, __nv_bfloat16* o_out,
    int B, cudaStream_t st
) {
    zl2_ns::zl2_fwht_merge_kernel<<<dim3(32, B), 128, 0, st>>>(
        o_fp8, m_fp8, l_fp8, o_rot, m_zl2, l_zl2, rht_t, o_out);
}

void zl2_quant_append_1tok(
    const __nv_bfloat16* k_new, const __nv_bfloat16* v_new, const __nv_bfloat16* ki_new,
    const __nv_bfloat16* rht_t, const float* gvq_f32, const float* gvq_n2,
    int16_t* pk_code, __half* pk_sc,
    int16_t* pv_code, __half* pv_sc,
    int16_t* pik_code, __half* pik_sc,
    __half* bmin, __half* bmax,
    uint8_t* hkf8, float* hks, uint8_t* hvf8, float* hvs, int32_t* hlp,
    const int32_t* page_tables, const int32_t* slot_ids, const int32_t* pos_ptr,
    int B, int max_pages_seq, int dsa_li, int num_dsa, bool update_hot_lp,
    cudaStream_t st
) {
    zl2_ns::zl2_quant_append_1tok_kernel<<<B, 512, 0, st>>>(
        k_new, v_new, ki_new, rht_t, gvq_f32, gvq_n2,
        pk_code, pk_sc, pv_code, pv_sc, pik_code, pik_sc, bmin, bmax,
        hkf8, hks, hvf8, hvs, hlp, page_tables, slot_ids, pos_ptr,
        max_pages_seq, dsa_li, num_dsa, update_hot_lp ? 1 : 0);
}

void fast_topk(
    const float* scores, int32_t* out_idx, int B, int N, int K,
    const int32_t* coarse_pages, int p_coarse, cudaStream_t st
) {
    ZL_CHECK(K >= 1 && K <= N, "fast_topk invalid K");
    if (N <= 32768 && (N & 3) == 0 && (((uintptr_t)scores) & 15u) == 0u) {
        zl2_ns::fast_topk_reg32k_kernel<<<B, 1024, 0, st>>>(scores, coarse_pages, out_idx, N, K, p_coarse);
    } else {
        zl2_ns::fast_topk_radix_kernel<<<B, 1024, 0, st>>>(scores, coarse_pages, out_idx, N, K, p_coarse);
    }
}

} // namespace k
} // namespace zl
