// A06.3 — Bare-Metal sm_120a 1-bit RHT-128 MTP Drafter Kernels (0.4952 GiB, 1.125 bpw)
// Strictly sm_120a (NO tcgen05/TMEM), zero --use_fast_math, STACK:0, LOCAL:0.
//
// Exports:
//   - mtp_embed_concat_norm_sm120
//   - rms_norm_bf16_sm120
//   - residual_add_bf16_sm120
//   - mtp_moe_1bit_sm120          (W1 + clamped_relu2 + FWHT-128 + W2 + deterministic reduce+RMSNorm)
//   - mtp_kv_append_sm120         (rolling W_mtp ring append, race-free separate len bump)
//   - mtp_attn_tree_sm120         (Split-K=8 ring + ancestor-masked draft tree MQA LSE merge)
//   - mtp_lm_topk_nvfp4_sm120     (single-pass NVFP4 top-4 + exact LSE, ZERO [B,V] DRAM write!)
//   - mtp_lm_full_nvfp4_sm120     (full-vocab NVFP4 draft logits for stochastic temp > 0)

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>

namespace {

constexpr int D_MODEL = 3072;
constexpr int LATENT_D = 768;
constexpr int HIDDEN_D = 4096;
constexpr int NUM_E = 512;
constexpr int TOPK = 10;
constexpr int DSA_Q_HEADS = 16;
constexpr int DSA_D = 256;
constexpr int MTP_SPLIT_K = 8;
constexpr int MTP_MAX_DRAFT = 16;
constexpr int MTP_LM_MAX_B = 4;
constexpr int MTP_LM_MAX_BLK = 8192; // supports V <= 262144 @ 32 rows/CTA (TC) or 64 rows/CTA (scalar)
constexpr float CLAMP_SCALE = 16.0f;
constexpr float INV_CLAMP = 0.0625f;
constexpr float NORM_EPS = 1e-5f;
constexpr float INV_SQRT_128 = 0.08838834764831845f;

__device__ __forceinline__ float warp_sum_m(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float clamped_relu2_bf16_m(float v) {
    float cl = CLAMP_SCALE * tanhf(v * INV_CLAMP);
    float cb = __bfloat162float(__float2bfloat16(cl));
    float rl = cb > 0.0f ? cb : 0.0f;
    return rl * rl;
}

__device__ __forceinline__ uint4 ld_cs_u4_m(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_l2p_u4_m(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_m(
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

__device__ __forceinline__ uint32_t pack_fp4x2_sc_bf16x2_m(uint8_t p2, float sc) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)p2, __NV_E2M1);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<uint32_t*>(&bf2);
}

// Dot 32 little-endian sign bits (1 => +1, 0 => -1) against 32 BF16 activations (16 __nv_bfloat162)
__device__ __forceinline__ float dot_1bit_32(uint32_t bw, const __nv_bfloat162* x2_16) {
    float a = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 xf = __bfloat1622float2(x2_16[i]);
        float s0 = (bw & (1u << (2 * i)))     ? xf.x : -xf.x;
        float s1 = (bw & (1u << (2 * i + 1))) ? xf.y : -xf.y;
        a += s0 + s1;
    }
    return a;
}

// ---------------------------------------------------------------------------
// 1. Fused RMSNorm / Embed+H Concat / Residual Add Helpers
// ---------------------------------------------------------------------------
__global__ void mtp_embed_concat_norm_kernel(
    const __nv_bfloat16* __restrict__ emb,    // [B, 3072]
    const __nv_bfloat16* __restrict__ h_in,   // [B, 3072]
    const __nv_bfloat16* __restrict__ norm_e, // [3072]
    const __nv_bfloat16* __restrict__ norm_h, // [3072]
    __nv_bfloat16* __restrict__ out_cat       // [B, 6144]
) {
    int half = blockIdx.x; // 0 => emb, 1 => h_in
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256
    const __nv_bfloat16* src = (half == 0 ? emb : h_in) + (int64_t)b * D_MODEL;
    const __nv_bfloat16* nw = (half == 0 ? norm_e : norm_h);
    __nv_bfloat16* dst = out_cat + (int64_t)b * (D_MODEL * 2) + half * D_MODEL;

    __shared__ float s_x[D_MODEL];
    __shared__ float s_w[8];
    float lsum = 0.0f;
    for (int d = tid; d < D_MODEL; d += 256) {
        float v = __bfloat162float(src[d]);
        s_x[d] = v;
        lsum = fmaf(v, v, lsum);
    }
    lsum = warp_sum_m(lsum);
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_w[tid] : 0.0f;
        v = warp_sum_m(v);
        if (tid == 0) s_w[0] = rsqrtf(v / (float)D_MODEL + NORM_EPS);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int d = tid; d < D_MODEL; d += 256) {
        float y = __bfloat162float(__float2bfloat16(s_x[d] * inv)) * __bfloat162float(nw[d]);
        dst[d] = __float2bfloat16(y);
    }
}

__global__ void rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];
    __shared__ float s_w[8];
    const __nv_bfloat16* src = x + (int64_t)b * D;
    __nv_bfloat16* dst = out + (int64_t)b * D;
    float lsum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(src[d]);
        smem[d] = v;
        lsum = fmaf(v, v, lsum);
    }
    lsum = warp_sum_m(lsum);
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_w[tid] : 0.0f;
        v = warp_sum_m(v);
        if (tid == 0) s_w[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int d = tid; d < D; d += 256) {
        float y = __bfloat162float(__float2bfloat16(smem[d] * inv)) * __bfloat162float(w[d]);
        dst[d] = __float2bfloat16(y);
    }
}

__global__ void residual_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    __nv_bfloat16* __restrict__ out,
    int64_t N
) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    float v = __bfloat162float(a[i]) + __bfloat162float(b[i]);
    if (c != nullptr) v += __bfloat162float(c[i]);
    out[i] = __float2bfloat16(v);
}

// ---------------------------------------------------------------------------
// 2. 1-bit RHT-128 MTP MoE (W1 + clamped_relu2 + FWHT-128, W2, Reduce+RMSNorm)
// ---------------------------------------------------------------------------
__global__ void mtp_w1_1bit_rht_kernel(
    const __nv_bfloat16* __restrict__ x_lat_rht, // [B, 768]
    const int32_t* __restrict__ ids,             // [B, 10]
    const uint8_t* __restrict__ w1_bits,         // [512, 4096, 96]
    const __half* __restrict__ w1_sc,            // [512, 4096, 6]
    const __nv_bfloat16* __restrict__ rht_t,     // [128, 128]
    __nv_bfloat16* __restrict__ h_rht_out        // [B*10, 4096]
) {
    int slot = blockIdx.y; // 0..B*10-1
    int e = ids[slot];
    if (e < 0 || e >= NUM_E) return;
    int b = slot / TOPK;
    int blk128 = blockIdx.x; // 0..31 -> 128 rows/CTA in 1 pass!
    int tid = threadIdx.x;   // 256 threads = 128 rows * 2 threads/row

    __shared__ __nv_bfloat16 s_x[LATENT_D];
    __shared__ float s_h[128];

    // Coalesced load of x_lat_rht[b, 0..767] = 96 uint4s
    if (tid < 96) {
        reinterpret_cast<uint4*>(s_x)[tid] = reinterpret_cast<const uint4*>(x_lat_rht + (int64_t)b * LATENT_D)[tid];
    }
    __syncthreads();

    int row_loc = tid >> 1; // 0..127
    int sub = tid & 1;      // 0 or 1 (each owns 3 blocks of 128 -> exact 6 blocks = 768!)
    int row = blk128 * 128 + row_loc;
    const uint8_t* wp = w1_bits + ((int64_t)e * HIDDEN_D + row) * 96;
    const __half* sp = w1_sc + ((int64_t)e * HIDDEN_D + row) * 6;

    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int k128 = sub + it * 2;
        uint4 bw = *reinterpret_cast<const uint4*>(wp + k128 * 16);
        float sc = __half2float(sp[k128]);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(s_x + k128 * 128);
        float ba = dot_1bit_32(bw.x, x2)
                 + dot_1bit_32(bw.y, x2 + 16)
                 + dot_1bit_32(bw.z, x2 + 32)
                 + dot_1bit_32(bw.w, x2 + 48);
        acc = fmaf(ba, sc, acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (sub == 0) {
        s_h[row_loc] = __bfloat162float(__float2bfloat16(clamped_relu2_bf16_m(acc)));
    }
    __syncthreads();

    // Exact 7-stage Sylvester FWHT-128 with all 3 WAR barriers (Trap #46!)
    if (tid < 128) {
        float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
        float v = s_h[tid] * sgn;
        #pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            float peer = __shfl_xor_sync(0xffffffffu, v, st);
            v = ((tid & st) == 0) ? (v + peer) : (peer - v);
        }
        s_h[tid] = v;
    }
    __syncthreads();
    float v32 = 0.0f;
    if (tid < 128) {
        float v = s_h[tid];
        float p32 = s_h[tid ^ 32];
        v32 = ((tid & 32) == 0) ? (v + p32) : (p32 - v);
    }
    __syncthreads();
    if (tid < 128) s_h[tid] = v32;
    __syncthreads();
    if (tid < 128) {
        float v = s_h[tid];
        float p64 = s_h[tid ^ 64];
        v = ((tid & 64) == 0) ? (v + p64) : (p64 - v);
        h_rht_out[(int64_t)slot * HIDDEN_D + blk128 * 128 + tid] = __float2bfloat16(v * INV_SQRT_128);
    }
}

__global__ void mtp_w2_1bit_kernel(
    const __nv_bfloat16* __restrict__ h_rht,     // [B*10, 4096]
    const int32_t* __restrict__ ids,             // [B, 10]
    const uint8_t* __restrict__ w2_bits,         // [512, 768, 512]
    const __half* __restrict__ w2_sc,            // [512, 768, 32]
    float* __restrict__ y_out                    // [B*10, 768]
) {
    int slot = blockIdx.y;
    int e = ids[slot];
    int tid = threadIdx.x; // 256 threads = 8 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id; // 96 * 8 = 768 exact
    if (row >= LATENT_D) return;
    if (e < 0 || e >= NUM_E) {
        if (lane == 0) y_out[(int64_t)slot * LATENT_D + row] = 0.0f;
        return;
    }

    // 1 block of 128 weights per lane (exact 32 * 128 = 4096!)
    uint4 bw = *reinterpret_cast<const uint4*>(w2_bits + ((int64_t)e * LATENT_D + row) * 512 + lane * 16);
    float sc = __half2float(w2_sc[((int64_t)e * LATENT_D + row) * 32 + lane]);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(h_rht + (int64_t)slot * HIDDEN_D + lane * 128);
    float ba = dot_1bit_32(bw.x, x2)
             + dot_1bit_32(bw.y, x2 + 16)
             + dot_1bit_32(bw.z, x2 + 32)
             + dot_1bit_32(bw.w, x2 + 48);
    float a = warp_sum_m(ba * sc);
    if (lane == 0) y_out[(int64_t)slot * LATENT_D + row] = a;
}

__global__ void mtp_moe_reduce_norm_kernel(
    const float* __restrict__ y_buf,             // [B*10, 768]
    const float* __restrict__ wts,               // [B, 10]
    const __nv_bfloat16* __restrict__ r_norm_w,  // [768]
    __nv_bfloat16* __restrict__ out_normed       // [B, 768]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256
    __shared__ float s_y[LATENT_D];
    __shared__ float s_w[8];
    float lsum = 0.0f;
    for (int d = tid; d < LATENT_D; d += 256) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            acc = fmaf(y_buf[(int64_t)(b * TOPK + k) * LATENT_D + d], wts[b * TOPK + k], acc);
        }
        s_y[d] = acc;
        lsum = fmaf(acc, acc, lsum);
    }
    lsum = warp_sum_m(lsum);
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_w[tid] : 0.0f;
        v = warp_sum_m(v);
        if (tid == 0) s_w[0] = rsqrtf(v / (float)LATENT_D + NORM_EPS);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int d = tid; d < LATENT_D; d += 256) {
        out_normed[(int64_t)b * LATENT_D + d] =
            __float2bfloat16(__bfloat162float(__float2bfloat16(s_y[d] * inv)) * __bfloat162float(r_norm_w[d]));
    }
}

// ---------------------------------------------------------------------------
// 3. Rolling MTP KV Ring Append & Split-K=8 + Ancestor-Masked Draft Tree MQA
// ---------------------------------------------------------------------------
void mtp_attn_scratch_ensure(float** po, float** pm, float** pl, float** co, float** cm, float** cl) {
    static float *g_po = nullptr, *g_pm = nullptr, *g_pl = nullptr;
    static float *g_co = nullptr, *g_cm = nullptr, *g_cl = nullptr;
    if (g_po == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_po));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_pm));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_pl));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_co));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_cm));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_cl));
        auto chk = [](cudaError_t e, const char* msg) {
            ZL_CHECK((e == cudaSuccess), "mtp_attn_scratch_ensure ");
        };
        chk(cudaMalloc(&g_po, (size_t)MTP_LM_MAX_B * MTP_SPLIT_K * DSA_Q_HEADS * DSA_D * sizeof(float)), "po");
        chk(cudaMalloc(&g_pm, (size_t)MTP_LM_MAX_B * MTP_SPLIT_K * DSA_Q_HEADS * sizeof(float)), "pm");
        chk(cudaMalloc(&g_pl, (size_t)MTP_LM_MAX_B * MTP_SPLIT_K * DSA_Q_HEADS * sizeof(float)), "pl");
        chk(cudaMalloc(&g_co, (size_t)MTP_LM_MAX_B * DSA_Q_HEADS * DSA_D * sizeof(float)), "co");
        chk(cudaMalloc(&g_cm, (size_t)MTP_LM_MAX_B * DSA_Q_HEADS * sizeof(float)), "cm");
        chk(cudaMalloc(&g_cl, (size_t)MTP_LM_MAX_B * DSA_Q_HEADS * sizeof(float)), "cl");
    }
    *po = g_po; *pm = g_pm; *pl = g_pl; *co = g_co; *cm = g_cm; *cl = g_cl;
}

__global__ void mtp_kv_append_kernel(
    const __nv_bfloat16* __restrict__ k_new,     // [M, 256]
    const __nv_bfloat16* __restrict__ v_new,     // [M, 256]
    __nv_bfloat16* __restrict__ k_ring,          // [max_slots, W_mtp, 256]
    __nv_bfloat16* __restrict__ v_ring,          // [max_slots, W_mtp, 256]
    const int32_t* __restrict__ slot_buf,        // [1]
    const int32_t* __restrict__ kv_len_buf,      // [1]
    int W_mtp
) {
    int i = blockIdx.x;
    int d = threadIdx.x; // 256
    int slot = slot_buf[0];
    int pos = (kv_len_buf[0] + i) % W_mtp;
    int64_t dst = ((int64_t)slot * W_mtp + pos) * DSA_D + d;
    int64_t src = (int64_t)i * DSA_D + d;
    k_ring[dst] = k_new[src];
    v_ring[dst] = v_new[src];
}

__global__ void mtp_kv_bump_len_kernel(int32_t* __restrict__ kv_len_buf, int M) {
    kv_len_buf[0] += M;
}

__global__ void mtp_write_draft_kv_kernel(
    const __nv_bfloat16* __restrict__ k_new,     // [B, 256]
    const __nv_bfloat16* __restrict__ v_new,     // [B, 256]
    const int32_t* __restrict__ draft_widx,      // [B]
    __nv_bfloat16* __restrict__ draft_k,         // [16, 256]
    __nv_bfloat16* __restrict__ draft_v          // [16, 256]
) {
    int b = blockIdx.x;
    int d = threadIdx.x; // 256
    int wi = draft_widx[b];
    if (wi >= 0 && wi < MTP_MAX_DRAFT) {
        draft_k[(int64_t)wi * DSA_D + d] = k_new[(int64_t)b * DSA_D + d];
        draft_v[(int64_t)wi * DSA_D + d] = v_new[(int64_t)b * DSA_D + d];
    }
}

__global__ void mtp_attn_ring_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,     // [B, 16, 256]
    const __nv_bfloat16* __restrict__ k_ring,    // [max_slots, W_mtp, 256]
    const __nv_bfloat16* __restrict__ v_ring,    // [max_slots, W_mtp, 256]
    const int32_t* __restrict__ slot_buf,        // [1]
    const int32_t* __restrict__ kv_len_buf,      // [1]
    int W_mtp, float sm_scale_log2,
    float* __restrict__ p_o, float* __restrict__ p_m, float* __restrict__ p_l
) {
    int sk = blockIdx.x; // 0..7
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256 = 8 warps (2 Q-heads/warp)
    int warp_id = tid >> 5, lane = tid & 31, d0 = lane * 8;
    int h0 = warp_id * 2, h1 = h0 + 1;
    int64_t mb = ((int64_t)b * MTP_SPLIT_K + sk) * DSA_Q_HEADS;

    int n_ring = kv_len_buf[0];
    if (n_ring > W_mtp) n_ring = W_mtp;
    if (n_ring <= 0) {
        if (lane == 0) {
            p_m[mb + h0] = -1e30f; p_l[mb + h0] = 0.0f;
            p_m[mb + h1] = -1e30f; p_l[mb + h1] = 0.0f;
        }
        return;
    }

    int slot = slot_buf[0];
    int chunk = (n_ring + MTP_SPLIT_K - 1) / MTP_SPLIT_K;
    int t_beg = sk * chunk;
    int t_end = min(n_ring, t_beg + chunk);
    if (t_beg >= t_end) {
        if (lane == 0) {
            p_m[mb + h0] = -1e30f; p_l[mb + h0] = 0.0f;
            p_m[mb + h1] = -1e30f; p_l[mb + h1] = 0.0f;
        }
        return;
    }

    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_ptr + ((int64_t)b * DSA_Q_HEADS + h0) * DSA_D + d0;
    const __nv_bfloat16* qp1 = qp0 + DSA_D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }
    float em0 = -1e30f, es0 = 0.0f, a0[8] = {};
    float em1 = -1e30f, es1 = 0.0f, a1[8] = {};

    const __nv_bfloat16* kr_s = k_ring + (int64_t)slot * W_mtp * DSA_D;
    const __nv_bfloat16* vr_s = v_ring + (int64_t)slot * W_mtp * DSA_D;
    __shared__ __nv_bfloat16 s_k[8][DSA_D], s_v[8][DSA_D];

    for (int t0 = t_beg; t0 < t_end; t0 += 8) {
        int n_val = min(8, t_end - t0);
        if (warp_id < n_val) {
            int pos = t0 + warp_id;
            *reinterpret_cast<uint4*>(&s_k[warp_id][d0]) =
                *reinterpret_cast<const uint4*>(kr_s + (int64_t)pos * DSA_D + d0);
            *reinterpret_cast<uint4*>(&s_v[warp_id][d0]) =
                *reinterpret_cast<const uint4*>(vr_s + (int64_t)pos * DSA_D + d0);
        }
        __syncthreads();
        for (int q = 0; q < n_val; ++q) {
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&s_k[q][d0]);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&s_v[q][d0]);
            float kv[8], vv[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 kf = __bfloat1622float2(k2[p]);
                float2 vf = __bfloat1622float2(v2[p]);
                kv[p * 2] = kf.x; kv[p * 2 + 1] = kf.y;
                vv[p * 2] = vf.x; vv[p * 2 + 1] = vf.y;
            }
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { dot0 = fmaf(q0[i], kv[i], dot0); dot1 = fmaf(q1[i], kv[i], dot1); }
            dot0 = warp_sum_m(dot0) * sm_scale_log2;
            dot1 = warp_sum_m(dot1) * sm_scale_log2;
            float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
            float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f;
            float r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
            float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
            em0 = nm0; em1 = nm1;
            es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a0[i] = fmaf(a0[i], r0, p0 * vv[i]);
                a1[i] = fmaf(a1[i], r1, p1 * vv[i]);
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        p_m[mb + h0] = em0; p_l[mb + h0] = es0;
        p_m[mb + h1] = em1; p_l[mb + h1] = es1;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p_o[(mb + h0) * DSA_D + d0 + i] = a0[i];
        p_o[(mb + h1) * DSA_D + d0 + i] = a1[i];
    }
}

__global__ void mtp_attn_draft_lse_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,     // [B, 16, 256]
    const __nv_bfloat16* __restrict__ draft_k,   // [16, 256]
    const __nv_bfloat16* __restrict__ draft_v,   // [16, 256]
    const int32_t* __restrict__ draft_widx,      // [B]
    const uint32_t* __restrict__ anc_mask,       // [B]
    float sm_scale_log2,
    float* __restrict__ c_o, float* __restrict__ c_m, float* __restrict__ c_l
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5, lane = tid & 31, d0 = lane * 8;
    int h0 = warp_id * 2, h1 = h0 + 1;
    int wi = draft_widx[b];
    uint32_t mask = anc_mask[b] | ((wi >= 0 && wi < MTP_MAX_DRAFT) ? (1u << wi) : 0u);

    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_ptr + ((int64_t)b * DSA_Q_HEADS + h0) * DSA_D + d0;
    const __nv_bfloat16* qp1 = qp0 + DSA_D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }
    float em0 = -1e30f, es0 = 0.0f, a0[8] = {};
    float em1 = -1e30f, es1 = 0.0f, a1[8] = {};

    for (int c = 0; c < MTP_MAX_DRAFT; ++c) {
        if (!((mask >> c) & 1u)) continue;
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(draft_k + (int64_t)c * DSA_D + d0);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(draft_v + (int64_t)c * DSA_D + d0);
        float kv[8], vv[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 kf = __bfloat1622float2(k2[p]);
            float2 vf = __bfloat1622float2(v2[p]);
            kv[p * 2] = kf.x; kv[p * 2 + 1] = kf.y;
            vv[p * 2] = vf.x; vv[p * 2 + 1] = vf.y;
        }
        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dot0 = fmaf(q0[i], kv[i], dot0); dot1 = fmaf(q1[i], kv[i], dot1); }
        dot0 = warp_sum_m(dot0) * sm_scale_log2;
        dot1 = warp_sum_m(dot1) * sm_scale_log2;
        float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
        float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f;
        float r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
        float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
        em0 = nm0; em1 = nm1;
        es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a0[i] = fmaf(a0[i], r0, p0 * vv[i]);
            a1[i] = fmaf(a1[i], r1, p1 * vv[i]);
        }
    }
    int64_t mb = (int64_t)b * DSA_Q_HEADS;
    if (lane == 0) {
        c_m[mb + h0] = em0; c_l[mb + h0] = es0;
        c_m[mb + h1] = em1; c_l[mb + h1] = es1;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c_o[(mb + h0) * DSA_D + d0 + i] = a0[i];
        c_o[(mb + h1) * DSA_D + d0 + i] = a1[i];
    }
}

__global__ void mtp_attn_merge_kernel(
    const float* __restrict__ p_o, const float* __restrict__ p_m, const float* __restrict__ p_l,
    const float* __restrict__ c_o, const float* __restrict__ c_m, const float* __restrict__ c_l,
    __nv_bfloat16* __restrict__ o_out
) {
    int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    float gm = -1e30f;
    #pragma unroll
    for (int sk = 0; sk < MTP_SPLIT_K; ++sk) {
        int64_t idx = ((int64_t)b * MTP_SPLIT_K + sk) * DSA_Q_HEADS + h;
        if (p_l[idx] > 0.0f) gm = fmaxf(gm, p_m[idx]);
    }
    int64_t cidx = (int64_t)b * DSA_Q_HEADS + h;
    if (c_l[cidx] > 0.0f) gm = fmaxf(gm, c_m[cidx]);
    float gs = 0.0f, ot = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < MTP_SPLIT_K; ++sk) {
        int64_t idx = ((int64_t)b * MTP_SPLIT_K + sk) * DSA_Q_HEADS + h;
        float lv = p_l[idx];
        if (lv > 0.0f) {
            float rw = exp2f(p_m[idx] - gm);
            gs += lv * rw;
            ot += p_o[idx * DSA_D + d] * rw;
        }
    }
    if (c_l[cidx] > 0.0f) {
        float rw = exp2f(c_m[cidx] - gm);
        gs += c_l[cidx] * rw;
        ot += c_o[cidx * DSA_D + d] * rw;
    }
    o_out[cidx * DSA_D + d] = __float2bfloat16((gs > 0.0f) ? (ot / gs) : 0.0f);
}

// ---------------------------------------------------------------------------
// 4. Single-Pass NVFP4 Top-4 + Exact LSE (ZERO [B, V] DRAM write!) + Full NVFP4
// ---------------------------------------------------------------------------
struct MtpLmScratch {
    float* blk_v = nullptr;   // [4 * 8192 * 4]
    int32_t* blk_i = nullptr; // [4 * 8192 * 4]
    float* blk_m = nullptr;   // [4 * 8192]
    float* blk_l = nullptr;   // [4 * 8192]
};

MtpLmScratch& mtp_lm_scratch_ensure() {
    static MtpLmScratch sc;
    if (sc.blk_v == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.blk_v));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.blk_i));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.blk_m));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&sc.blk_l));
        auto chk = [](cudaError_t e, const char* msg) {
            ZL_CHECK((e == cudaSuccess), "mtp_lm_scratch_ensure ");
        };
        chk(cudaMalloc(&sc.blk_v, (size_t)MTP_LM_MAX_B * MTP_LM_MAX_BLK * 4 * sizeof(float)), "blk_v");
        chk(cudaMalloc(&sc.blk_i, (size_t)MTP_LM_MAX_B * MTP_LM_MAX_BLK * 4 * sizeof(int32_t)), "blk_i");
        chk(cudaMalloc(&sc.blk_m, (size_t)MTP_LM_MAX_B * MTP_LM_MAX_BLK * sizeof(float)), "blk_m");
        chk(cudaMalloc(&sc.blk_l, (size_t)MTP_LM_MAX_B * MTP_LM_MAX_BLK * sizeof(float)), "blk_l");
    }
    return sc;
}

__device__ __forceinline__ bool better_pair(float v0, int32_t i0, float v1, int32_t i1) {
    return (v0 > v1) || (v0 == v1 && i0 >= 0 && (i1 < 0 || i0 < i1));
}

__device__ __forceinline__ void insert_top4(
    float& v0, int32_t& i0, float& v1, int32_t& i1,
    float& v2, int32_t& i2, float& v3, int32_t& i3,
    float nv, int32_t ni
) {
    if (ni < 0) return;
    if (better_pair(nv, ni, v0, i0)) {
        v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = nv; i0 = ni;
    } else if (better_pair(nv, ni, v1, i1)) {
        v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = nv; i1 = ni;
    } else if (better_pair(nv, ni, v2, i2)) {
        v3 = v2; i3 = i2; v2 = nv; i2 = ni;
    } else if (better_pair(nv, ni, v3, i3)) {
        v3 = nv; i3 = ni;
    }
}

__device__ __forceinline__ void lse_add(float& m, float& l, float z) {
    if (z > m) {
        l = (m > -1e29f ? l * expf(m - z) : 0.0f) + 1.0f;
        m = z;
    } else {
        l += expf(z - m);
    }
}

__device__ __forceinline__ void lse_merge_into(float& m, float& l, float om, float ol) {
    if (ol <= 0.0f) return;
    if (l <= 0.0f) { m = om; l = ol; return; }
    float nm = fmaxf(m, om);
    l = l * expf(m - nm) + ol * expf(om - nm);
    m = nm;
}

template <int B_SZ, int STREAM_L2>
__global__ void mtp_lm_stage1_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ nv_pay,
    const uint8_t* __restrict__ nv_sc,
    const float* __restrict__ nv_gs,
    float* __restrict__ blk_v,
    int32_t* __restrict__ blk_i,
    float* __restrict__ blk_m,
    float* __restrict__ blk_l,
    int V_lim, int n_blk
) {
    int tid = threadIdx.x; // 256 = 8 warps
    int warp_id = tid >> 5, lane = tid & 31;
    int row_base = blockIdx.x * 64;
    float gs = *nv_gs;

    __shared__ float s_x_b1[96][33];
    if constexpr (B_SZ == 1) {
        for (int idx = tid; idx < D_MODEL; idx += 256) {
            s_x_b1[idx >> 5][idx & 31] = __bfloat162float(x[idx]);
        }
        __syncthreads();
    }

    float t0v[B_SZ], t1v[B_SZ], t2v[B_SZ], t3v[B_SZ];
    int32_t t0i[B_SZ], t1i[B_SZ], t2i[B_SZ], t3i[B_SZ];
    float wm[B_SZ], wl[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) {
        t0v[b] = t1v[b] = t2v[b] = t3v[b] = -1e30f;
        t0i[b] = t1i[b] = t2i[b] = t3i[b] = -1;
        wm[b] = -1e30f; wl[b] = 0.0f;
    }

    #pragma unroll 2
    for (int pass = 0; pass < 8; ++pass) {
        int row = row_base + pass * 8 + warp_id;
        if (row < V_lim) {
            const uint4* w_row = reinterpret_cast<const uint4*>(nv_pay + (int64_t)row * (D_MODEL >> 1));
            const uint16_t* s_row = reinterpret_cast<const uint16_t*>(nv_sc + (int64_t)row * (D_MODEL >> 4));
            float acc[B_SZ];
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                int k32 = it * 32 + lane;
                uint4 w4 = STREAM_L2 ? ld_cs_u4_m(w_row + k32) : w_row[k32];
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
                            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w32 >> (bb * 8)) & 0xFFu), __NV_E2M1);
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
                            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w32 >> (bb * 8)) & 0xFFu), __NV_E2M1);
                            float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                            int o = i * 8 + bb * 2;
                            a1 = fmaf(f2.x, sx[o], fmaf(f2.y, sx[o + 1], a1));
                        }
                    }
                    acc[0] = fmaf(a0, scf.x, fmaf(a1, scf.y, acc[0]));
                } else {
                    int k_off = k32 << 5;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t w32 = ws[i];
                        float s_cur = (i < 2) ? scf.x : scf.y;
                        float wf[8];
                        #pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w32 >> (bb * 8)) & 0xFFu), __NV_E2M1);
                            float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                            wf[bb * 2 + 0] = f2.x * s_cur;
                            wf[bb * 2 + 1] = f2.y * s_cur;
                        }
                        #pragma unroll
                        for (int b = 0; b < B_SZ; ++b) {
                            uint4 x4 = *reinterpret_cast<const uint4*>(x + (int64_t)b * D_MODEL + k_off + i * 8);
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
            for (int b = 0; b < B_SZ; ++b) acc[b] = warp_sum_m(acc[b]);
            if (lane == 0) {
                #pragma unroll
                for (int b = 0; b < B_SZ; ++b) {
                    float z = acc[b] * gs;
                    lse_add(wm[b], wl[b], z);
                    insert_top4(t0v[b], t0i[b], t1v[b], t1i[b], t2v[b], t2i[b], t3v[b], t3i[b], z, row);
                }
            }
        }
    }

    __shared__ float s_tv[B_SZ][8][4];
    __shared__ int32_t s_ti[B_SZ][8][4];
    __shared__ float s_m[B_SZ][8];
    __shared__ float s_l[B_SZ][8];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            s_tv[b][warp_id][0] = t0v[b]; s_ti[b][warp_id][0] = t0i[b];
            s_tv[b][warp_id][1] = t1v[b]; s_ti[b][warp_id][1] = t1i[b];
            s_tv[b][warp_id][2] = t2v[b]; s_ti[b][warp_id][2] = t2i[b];
            s_tv[b][warp_id][3] = t3v[b]; s_ti[b][warp_id][3] = t3i[b];
            s_m[b][warp_id] = wm[b]; s_l[b][warp_id] = wl[b];
        }
    }
    __syncthreads();
    if (tid < B_SZ) {
        int b = tid;
        float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
        int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
        float gm = -1e30f, gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            lse_merge_into(gm, gl, s_m[b][w], s_l[b][w]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) insert_top4(v0, i0, v1, i1, v2, i2, v3, i3, s_tv[b][w][k], s_ti[b][w][k]);
        }
        int64_t bo = (int64_t)b * n_blk + blockIdx.x;
        blk_m[bo] = gm; blk_l[bo] = gl;
        blk_v[bo * 4 + 0] = v0; blk_i[bo * 4 + 0] = i0;
        blk_v[bo * 4 + 1] = v1; blk_i[bo * 4 + 1] = i1;
        blk_v[bo * 4 + 2] = v2; blk_i[bo * 4 + 2] = i2;
        blk_v[bo * 4 + 3] = v3; blk_i[bo * 4 + 3] = i3;
    }
}

template <int STREAM_L2>
__global__ void mtp_lm_stage1_tc_b4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ nv_pay,
    const uint8_t* __restrict__ nv_sc,
    const float* __restrict__ nv_gs,
    float* __restrict__ blk_v,
    int32_t* __restrict__ blk_i,
    float* __restrict__ blk_m,
    float* __restrict__ blk_l,
    int V_lim, int n_blk
) {
    int tid = threadIdx.x; // 64 = 2 warps (32 rows/CTA)
    int warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int r0 = blockIdx.x * 32 + warp_id * 16 + gid;
    int r1 = r0 + 8;
    bool v0 = (r0 < V_lim), v1 = (r1 < V_lim);
    int r0s = v0 ? r0 : 0, r1s = v1 ? r1 : 0;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float gs = *nv_gs;
    const uint8_t* pay0 = nv_pay + (int64_t)r0s * (D_MODEL >> 1);
    const uint8_t* pay1 = nv_pay + (int64_t)r1s * (D_MODEL >> 1);
    const uint16_t* sc0_16 = reinterpret_cast<const uint16_t*>(nv_sc + (int64_t)r0s * (D_MODEL >> 4));
    const uint16_t* sc1_16 = reinterpret_cast<const uint16_t*>(nv_sc + (int64_t)r1s * (D_MODEL >> 4));
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

    constexpr int K_STEPS = D_MODEL >> 7; // 24
    uint4 w0_cur = STREAM_L2 ? ld_l2p_u4_m(pay0 + tid4 * 16) : *reinterpret_cast<const uint4*>(pay0 + tid4 * 16);
    uint4 w1_cur = STREAM_L2 ? ld_l2p_u4_m(pay1 + tid4 * 16) : *reinterpret_cast<const uint4*>(pay1 + tid4 * 16);
    uint16_t s0_cur = sc0_16[tid4], s1_cur = sc1_16[tid4];

    #pragma unroll 1
    for (int ks = 0; ks < K_STEPS; ++ks) {
        uint4 w0_nxt, w1_nxt;
        uint16_t s0_nxt = 0, s1_nxt = 0;
        if (ks + 1 < K_STEPS) {
            int kn = (ks + 1) * 128;
            w0_nxt = STREAM_L2 ? ld_l2p_u4_m(pay0 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(pay0 + (kn >> 1) + tid4 * 16);
            w1_nxt = STREAM_L2 ? ld_l2p_u4_m(pay1 + (kn >> 1) + tid4 * 16) : *reinterpret_cast<const uint4*>(pay1 + (kn >> 1) + tid4 * 16);
            s0_nxt = sc0_16[(kn >> 5) + tid4]; s1_nxt = sc1_16[(kn >> 5) + tid4];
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
                uint32_t a0 = pack_fp4x2_sc_bf16x2_m((uint8_t)((w0s[hh * 2 + 0] >> sh) & 0xFFu), sc0);
                uint32_t a2 = pack_fp4x2_sc_bf16x2_m((uint8_t)((w0s[hh * 2 + 1] >> sh) & 0xFFu), sc0);
                uint32_t a1 = pack_fp4x2_sc_bf16x2_m((uint8_t)((w1s[hh * 2 + 0] >> sh) & 0xFFu), sc1);
                uint32_t a3 = pack_fp4x2_sc_bf16x2_m((uint8_t)((w1s[hh * 2 + 1] >> sh) & 0xFFu), sc1);
                int xo = k_u32 + sb * 16 + hh * 8;
                uint32_t b0 = (gid < 4) ? __ldg(x_u32 + (int64_t)gid * (D_MODEL >> 1) + xo)     : 0u;
                uint32_t b1 = (gid < 4) ? __ldg(x_u32 + (int64_t)gid * (D_MODEL >> 1) + xo + 4) : 0u;
                mma_m16n8k16_bf16_m(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        w0_cur = w0_nxt; w1_cur = w1_nxt;
        s0_cur = s0_nxt; s1_cur = s1_nxt;
    }

    int bc0 = tid4 * 2, bc1 = bc0 + 1;
    float z0 = d0 * gs, z2 = d2 * gs, z1 = d1 * gs, z3 = d3 * gs;
    __shared__ float s_tv[4][2][4];
    __shared__ int32_t s_ti[4][2][4];
    __shared__ float s_m[4][2];
    __shared__ float s_l[4][2];

    // Each batch b in 0..3 is owned by lanes where bc0==b or bc1==b (8 lanes, 2 valid rows each = 16 rows/warp)
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float ov0 = -1e30f, ov1 = -1e30f;
        int32_t oi0 = -1, oi1 = -1;
        if (b == bc0) {
            if (v0) { ov0 = z0; oi0 = r0; }
            if (v1) { ov1 = z2; oi1 = r1; }
        } else if (b == bc1) {
            if (v0) { ov0 = z1; oi0 = r0; }
            if (v1) { ov1 = z3; oi1 = r1; }
        }
        float lm = fmaxf(ov0, ov1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
        float ll = 0.0f;
        if (oi0 >= 0) ll += expf(ov0 - lm);
        if (oi1 >= 0) ll += expf(ov1 - lm);
        ll = warp_sum_m(ll);

        // Extract top-4 across warp via 4 masked argmax passes (zero runtime array indexing!)
        float cur0 = ov0, cur1 = ov1;
        float tv0 = -1e30f, tv1 = -1e30f, tv2 = -1e30f, tv3 = -1e30f;
        int32_t ti0 = -1, ti1 = -1, ti2 = -1, ti3 = -1;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            float bv = cur0; int32_t bi = oi0;
            if (better_pair(cur1, oi1, bv, bi)) { bv = cur1; bi = oi1; }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (oi0 == bi && bi >= 0) cur0 = -1e30f;
            if (oi1 == bi && bi >= 0) cur1 = -1e30f;
            if (kk == 0) { tv0 = bv; ti0 = bi; }
            else if (kk == 1) { tv1 = bv; ti1 = bi; }
            else if (kk == 2) { tv2 = bv; ti2 = bi; }
            else { tv3 = bv; ti3 = bi; }
        }
        if (lane == 0) {
            s_m[b][warp_id] = lm; s_l[b][warp_id] = ll;
            s_tv[b][warp_id][0] = tv0; s_ti[b][warp_id][0] = ti0;
            s_tv[b][warp_id][1] = tv1; s_ti[b][warp_id][1] = ti1;
            s_tv[b][warp_id][2] = tv2; s_ti[b][warp_id][2] = ti2;
            s_tv[b][warp_id][3] = tv3; s_ti[b][warp_id][3] = ti3;
        }
    }
    __syncthreads();
    if (tid < 4) {
        int b = tid;
        float gm = s_m[b][0], gl = s_l[b][0];
        lse_merge_into(gm, gl, s_m[b][1], s_l[b][1]);
        float rv0 = -1e30f, rv1 = -1e30f, rv2 = -1e30f, rv3 = -1e30f;
        int32_t ri0 = -1, ri1 = -1, ri2 = -1, ri3 = -1;
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) insert_top4(rv0, ri0, rv1, ri1, rv2, ri2, rv3, ri3, s_tv[b][w][k], s_ti[b][w][k]);
        }
        int64_t bo = (int64_t)b * n_blk + blockIdx.x;
        blk_m[bo] = gm; blk_l[bo] = gl;
        blk_v[bo * 4 + 0] = rv0; blk_i[bo * 4 + 0] = ri0;
        blk_v[bo * 4 + 1] = rv1; blk_i[bo * 4 + 1] = ri1;
        blk_v[bo * 4 + 2] = rv2; blk_i[bo * 4 + 2] = ri2;
        blk_v[bo * 4 + 3] = rv3; blk_i[bo * 4 + 3] = ri3;
    }
}

__global__ void mtp_lm_stage2_top4_kernel(
    const float* __restrict__ blk_v,
    const int32_t* __restrict__ blk_i,
    const float* __restrict__ blk_m,
    const float* __restrict__ blk_l,
    int32_t* __restrict__ topk_ids_out,   // [B, 4]
    float* __restrict__ topk_probs_out,   // [B, 4]
    int n_blk
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256 = 8 warps
    int warp_id = tid >> 5, lane = tid & 31;
    int64_t base_b = (int64_t)b * n_blk;

    // 1. Reduce exact global LSE across n_blk
    float lm = -1e30f, ll = 0.0f;
    for (int i = tid; i < n_blk; i += 256) {
        lse_merge_into(lm, ll, blk_m[base_b + i], blk_l[base_b + i]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, lm, o);
        float ol = __shfl_xor_sync(0xffffffffu, ll, o);
        lse_merge_into(lm, ll, om, ol);
    }
    __shared__ float s_m[8], s_l[8];
    if (lane == 0) { s_m[warp_id] = lm; s_l[warp_id] = ll; }
    __syncthreads();
    if (tid == 0) {
        float gm = s_m[0], gl = s_l[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) lse_merge_into(gm, gl, s_m[w], s_l[w]);
        s_m[0] = (gl > 0.0f) ? (gm + logf(gl)) : 0.0f;
    }

    // 2. Local top-4 over n_blk * 4 distinct entries -> warp/CTA merge
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    int n_ent = n_blk * 4;
    for (int i = tid; i < n_ent; i += 256) {
        insert_top4(v0, i0, v1, i1, v2, i2, v3, i3, blk_v[base_b * 4 + i], blk_i[base_b * 4 + i]);
    }
    __shared__ float s_tv[8][4];
    __shared__ int32_t s_ti[8][4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float bv = v0; int32_t bi = i0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (i0 == bi && bi >= 0) { v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = v3; i2 = i3; v3 = -1e30f; i3 = -1; }
        if (lane == 0) { s_tv[warp_id][kk] = bv; s_ti[warp_id][kk] = bi; }
    }
    __syncthreads();
    if (tid == 0) {
        float lse = s_m[0];
        float rv0 = -1e30f, rv1 = -1e30f, rv2 = -1e30f, rv3 = -1e30f;
        int32_t ri0 = -1, ri1 = -1, ri2 = -1, ri3 = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) insert_top4(rv0, ri0, rv1, ri1, rv2, ri2, rv3, ri3, s_tv[w][k], s_ti[w][k]);
        }
        topk_ids_out[b * 4 + 0] = ri0; topk_probs_out[b * 4 + 0] = (ri0 >= 0) ? expf(rv0 - lse) : 0.0f;
        topk_ids_out[b * 4 + 1] = ri1; topk_probs_out[b * 4 + 1] = (ri1 >= 0) ? expf(rv1 - lse) : 0.0f;
        topk_ids_out[b * 4 + 2] = ri2; topk_probs_out[b * 4 + 2] = (ri2 >= 0) ? expf(rv2 - lse) : 0.0f;
        topk_ids_out[b * 4 + 3] = ri3; topk_probs_out[b * 4 + 3] = (ri3 >= 0) ? expf(rv3 - lse) : 0.0f;
    }
}

template <int B_SZ, int STREAM_L2>
__global__ void mtp_lm_full_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ nv_pay,
    const uint8_t* __restrict__ nv_sc,
    const float* __restrict__ nv_gs,
    float* __restrict__ logits_out,
    int V
) {
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= V) return;
    float gs = *nv_gs;
    const uint4* w_row = reinterpret_cast<const uint4*>(nv_pay + (int64_t)row * (D_MODEL >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(nv_sc + (int64_t)row * (D_MODEL >> 4));
    float acc[B_SZ] = {};
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int k32 = it * 32 + lane;
        uint4 w4 = STREAM_L2 ? ld_cs_u4_m(w_row + k32) : w_row[k32];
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
                __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w32 >> (bb * 8)) & 0xFFu), __NV_E2M1);
                float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&hr));
                wf[bb * 2 + 0] = f2.x * s_cur;
                wf[bb * 2 + 1] = f2.y * s_cur;
            }
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                uint4 x4 = *reinterpret_cast<const uint4*>(x + (int64_t)b * D_MODEL + k_off + i * 8);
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
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) {
        float v = warp_sum_m(acc[b]) * gs;
        if (lane == 0) logits_out[(int64_t)b * V + row] = v;
    }
}

// ---------------------------------------------------------------------------
// 5. Zero-Sync 1-Graph MTP Advance & Spine-Biased K=8 Tree Scatter Helpers
// ---------------------------------------------------------------------------
__global__ void mtp_chain_advance_kernel(
    int64_t* __restrict__ toks_buf,
    const int32_t* __restrict__ top4_ids,
    const float* __restrict__ top4_probs,
    const __nv_bfloat16* __restrict__ ho_norm,
    __nv_bfloat16* __restrict__ h_in_buf,
    int64_t* __restrict__ out_toks,
    float* __restrict__ out_p1,
    int step_d, int copy_h
) {
    int tid = threadIdx.x;
    if (tid == 0) {
        if (step_d == 0) out_toks[0] = toks_buf[0];
        int64_t nxt = (int64_t)top4_ids[0];
        out_toks[step_d + 1] = nxt;
        toks_buf[0] = nxt;
        out_p1[step_d] = top4_probs[0];
    }
    if (copy_h) {
        const uint4* src = reinterpret_cast<const uint4*>(ho_norm);
        uint4* dst = reinterpret_cast<uint4*>(h_in_buf);
        for (int i = tid; i < (D_MODEL * 2) / 16; i += 256) {
            dst[i] = src[i];
        }
    }
}

__global__ void mtp_tree8_scatter_kernel(
    int64_t* __restrict__ toks_buf,
    const int32_t* __restrict__ top4_ids,
    const float* __restrict__ top4_probs,
    const __nv_bfloat16* __restrict__ ho_norm,
    __nv_bfloat16* __restrict__ h_in_buf,
    int64_t* __restrict__ out_toks,
    float* __restrict__ out_p1,
    int stage
) {
    int tid = threadIdx.x;
    constexpr int N_U4 = (D_MODEL * 2) / 16; // 384
    if (stage == 0) {
        if (tid == 0) {
            out_toks[0] = toks_buf[0];
            int64_t t1 = (int64_t)top4_ids[0];
            int64_t t2 = (int64_t)top4_ids[1];
            out_toks[1] = t1;
            out_toks[2] = t2;
            toks_buf[0] = t1;
            toks_buf[1] = t2;
            out_p1[0] = top4_probs[0];
        }
        const uint4* src = reinterpret_cast<const uint4*>(ho_norm);
        uint4* dst0 = reinterpret_cast<uint4*>(h_in_buf);
        uint4* dst1 = reinterpret_cast<uint4*>(h_in_buf + D_MODEL);
        for (int i = tid; i < N_U4; i += 256) {
            uint4 v = src[i];
            dst0[i] = v;
            dst1[i] = v;
        }
    } else if (stage == 1) {
        if (tid == 0) {
            int64_t a0 = (int64_t)top4_ids[0];
            int64_t a1 = (int64_t)top4_ids[1];
            int64_t b0 = (int64_t)top4_ids[4]; // row 1, col 0
            out_toks[3] = a0;
            out_toks[4] = a1;
            out_toks[5] = b0;
            toks_buf[0] = a0;
        }
        const uint4* src = reinterpret_cast<const uint4*>(ho_norm);
        uint4* dst0 = reinterpret_cast<uint4*>(h_in_buf);
        for (int i = tid; i < N_U4; i += 256) {
            dst0[i] = src[i];
        }
    } else if (stage == 2) {
        if (tid == 0) {
            int64_t c0 = (int64_t)top4_ids[0];
            out_toks[6] = c0;
            toks_buf[0] = c0;
        }
        const uint4* src = reinterpret_cast<const uint4*>(ho_norm);
        uint4* dst0 = reinterpret_cast<uint4*>(h_in_buf);
        for (int i = tid; i < N_U4; i += 256) {
            dst0[i] = src[i];
        }
    } else if (stage == 3) {
        if (tid == 0) {
            out_toks[7] = (int64_t)top4_ids[0];
        }
    }
}

} // anonymous namespace


namespace zl {
namespace k {

void mtp_embed_concat_norm(
    const __nv_bfloat16* emb, const __nv_bfloat16* h_in,
    const __nv_bfloat16* norm_e, const __nv_bfloat16* norm_h,
    __nv_bfloat16* out_cat, int B, cudaStream_t st
) {
    mtp_embed_concat_norm_kernel<<<dim3(2, B), 256, 0, st>>>(emb, h_in, norm_e, norm_h, out_cat);
}

void rms_norm_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int B, int D, float eps, cudaStream_t st
) {
    rms_norm_bf16_kernel<<<B, 256, (size_t)D * sizeof(float), st>>>(x, w, out, D, eps);
}

void residual_add_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* c,
    __nv_bfloat16* out, int64_t N, cudaStream_t st
) {
    residual_add_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, st>>>(a, b, c, out, N);
}

void mtp_moe_1bit(
    const __nv_bfloat16* x_lat_rht, const int32_t* ids, const float* wts,
    const uint8_t* w1_bits, const __half* w1_sc,
    const uint8_t* w2_bits, const __half* w2_sc,
    const __nv_bfloat16* rht_t, const __nv_bfloat16* r_norm_w,
    __nv_bfloat16* h_rht_buf, float* y_buf, __nv_bfloat16* out_normed,
    int B, cudaStream_t st
) {
    ZL_CHECK(B >= 1 && B <= 4, "mtp_moe_1bit invalid B");
    int n_slots = B * TOPK;
    mtp_w1_1bit_rht_kernel<<<dim3(32, n_slots), 256, 0, st>>>(x_lat_rht, ids, w1_bits, w1_sc, rht_t, h_rht_buf);
    mtp_w2_1bit_kernel<<<dim3(96, n_slots), 256, 0, st>>>(h_rht_buf, ids, w2_bits, w2_sc, y_buf);
    mtp_moe_reduce_norm_kernel<<<B, 256, 0, st>>>(y_buf, wts, r_norm_w, out_normed);
}

void mtp_kv_append(
    const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
    const int32_t* slot_buf, int32_t* kv_len_buf, int W_mtp, int M,
    cudaStream_t st
) {
    if (M <= 0) return;
    mtp_kv_append_kernel<<<M, 256, 0, st>>>(k_new, v_new, k_ring, v_ring, slot_buf, kv_len_buf, W_mtp);
    mtp_kv_bump_len_kernel<<<1, 1, 0, st>>>(kv_len_buf, M);
}

void mtp_attn_tree(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const __nv_bfloat16* k_ring, const __nv_bfloat16* v_ring,
    __nv_bfloat16* draft_k, __nv_bfloat16* draft_v,
    const int32_t* draft_widx, const uint32_t* anc_mask,
    const int32_t* slot_buf, const int32_t* kv_len_buf,
    int B, int W_mtp, float sm_scale_log2, __nv_bfloat16* o_out,
    cudaStream_t st
) {
    ZL_CHECK(B >= 1 && B <= MTP_LM_MAX_B, "mtp_attn_tree invalid B");
    float *po, *pm, *pl, *co, *cm, *cl;
    mtp_attn_scratch_ensure(&po, &pm, &pl, &co, &cm, &cl);
    mtp_write_draft_kv_kernel<<<B, 256, 0, st>>>(k_new, v_new, draft_widx, draft_k, draft_v);
    mtp_attn_ring_splitk_kernel<<<dim3(MTP_SPLIT_K, B), 256, 0, st>>>(
        q, k_ring, v_ring, slot_buf, kv_len_buf, W_mtp, sm_scale_log2, po, pm, pl);
    mtp_attn_draft_lse_kernel<<<B, 256, 0, st>>>(
        q, draft_k, draft_v, draft_widx, anc_mask, sm_scale_log2, co, cm, cl);
    mtp_attn_merge_kernel<<<dim3(DSA_Q_HEADS, B), 256, 0, st>>>(po, pm, pl, co, cm, cl, o_out);
}

void mtp_lm_topk_nvfp4(
    const __nv_bfloat16* x, const uint8_t* nv_pay, const uint8_t* nv_sc, const float* nv_gs,
    int B, int V_tot, int V_limit, int32_t* topk_ids_out, float* topk_probs_out,
    bool stream_l2, cudaStream_t st
) {
    ZL_CHECK(B == 1 || B == 2 || B == 4, "mtp_lm_topk_nvfp4 supports B in {1,2,4}");
    ZL_CHECK(V_limit >= 64 && V_limit <= V_tot && (V_limit % 64) == 0, "mtp_lm_topk_nvfp4 invalid V_limit");
    auto& sc = mtp_lm_scratch_ensure();
    int n_blk = (B == 4) ? ((V_limit + 31) / 32) : ((V_limit + 63) / 64);
    ZL_CHECK(n_blk <= MTP_LM_MAX_BLK, "mtp_lm_topk_nvfp4 n_blk overflow");
    if (B == 1) {
        if (stream_l2) mtp_lm_stage1_scalar_kernel<1, 1><<<n_blk, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, sc.blk_v, sc.blk_i, sc.blk_m, sc.blk_l, V_limit, n_blk);
        else           mtp_lm_stage1_scalar_kernel<1, 0><<<n_blk, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, sc.blk_v, sc.blk_i, sc.blk_m, sc.blk_l, V_limit, n_blk);
    } else if (B == 2) {
        if (stream_l2) mtp_lm_stage1_scalar_kernel<2, 1><<<n_blk, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, sc.blk_v, sc.blk_i, sc.blk_m, sc.blk_l, V_limit, n_blk);
        else           mtp_lm_stage1_scalar_kernel<2, 0><<<n_blk, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, sc.blk_v, sc.blk_i, sc.blk_m, sc.blk_l, V_limit, n_blk);
    } else {
        if (stream_l2) mtp_lm_stage1_tc_b4_kernel<1><<<n_blk, 64, 0, st>>>(x, nv_pay, nv_sc, nv_gs, sc.blk_v, sc.blk_i, sc.blk_m, sc.blk_l, V_limit, n_blk);
        else           mtp_lm_stage1_tc_b4_kernel<0><<<n_blk, 64, 0, st>>>(x, nv_pay, nv_sc, nv_gs, sc.blk_v, sc.blk_i, sc.blk_m, sc.blk_l, V_limit, n_blk);
    }
    mtp_lm_stage2_top4_kernel<<<B, 256, 0, st>>>(sc.blk_v, sc.blk_i, sc.blk_m, sc.blk_l, topk_ids_out, topk_probs_out, n_blk);
}

void mtp_lm_full_nvfp4(
    const __nv_bfloat16* x, const uint8_t* nv_pay, const uint8_t* nv_sc, const float* nv_gs,
    float* logits_out, int B, int V, bool stream_l2, cudaStream_t st
) {
    ZL_CHECK(B == 1 || B == 2 || B == 4, "mtp_lm_full_nvfp4 supports B in {1,2,4}");
    int grid = (V + 7) / 8;
    if (stream_l2) {
        if (B == 1) mtp_lm_full_nvfp4_kernel<1, 1><<<grid, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, logits_out, V);
        else if (B == 2) mtp_lm_full_nvfp4_kernel<2, 1><<<grid, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, logits_out, V);
        else mtp_lm_full_nvfp4_kernel<4, 1><<<grid, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, logits_out, V);
    } else {
        if (B == 1) mtp_lm_full_nvfp4_kernel<1, 0><<<grid, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, logits_out, V);
        else if (B == 2) mtp_lm_full_nvfp4_kernel<2, 0><<<grid, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, logits_out, V);
        else mtp_lm_full_nvfp4_kernel<4, 0><<<grid, 256, 0, st>>>(x, nv_pay, nv_sc, nv_gs, logits_out, V);
    }
}

void mtp_chain_advance(
    int64_t* toks_buf, const int32_t* top4_ids, const float* top4_probs,
    const __nv_bfloat16* ho_norm, __nv_bfloat16* h_in_buf,
    int64_t* out_toks, float* out_p1, int step_d, int out_toks_len, int out_p1_len,
    bool copy_h, cudaStream_t st
) {
    ZL_CHECK(step_d >= 0 && step_d + 1 < out_toks_len && step_d < out_p1_len, "mtp_chain_advance step_d OOB");
    mtp_chain_advance_kernel<<<1, 256, 0, st>>>(
        toks_buf, top4_ids, top4_probs, ho_norm, h_in_buf, out_toks, out_p1, step_d, copy_h ? 1 : 0);
}

void mtp_tree8_scatter(
    int64_t* toks_buf, const int32_t* top4_ids, const float* top4_probs,
    const __nv_bfloat16* ho_norm, __nv_bfloat16* h_in_buf,
    int64_t* out_toks, float* out_p1, int stage, cudaStream_t st
) {
    ZL_CHECK(stage >= 0 && stage <= 3, "mtp_tree8_scatter invalid stage");
    mtp_tree8_scatter_kernel<<<1, 256, 0, st>>>(
        toks_buf, top4_ids, top4_probs, ho_norm, h_in_buf, out_toks, out_p1, stage);
}

} // namespace k
} // namespace zl
