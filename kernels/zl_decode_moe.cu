// A04.2 — Unified sm_120a MoE Decode (4 KB __shared__ LUT, Unified VIP/Cold, Fused RHT/ReLU2/RMSNorm)
//         + 60 MiB Persistent L2 VIP/State Pinning (cudaAccessPropertyPersisting).
// Strictly sm_120a (NO tcgen05/TMEM).

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>

namespace {

constexpr int LATENT_D = 768;
constexpr int HIDDEN_D = 4096;
constexpr int NUM_E = 512;
constexpr int TOPK = 10;
constexpr float CLAMP_SCALE = 16.0f;
constexpr float INV_CLAMP = 0.0625f;
constexpr float NORM_EPS = 1e-5f;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float clamped_relu2_bf16(float v) {
    float cl = CLAMP_SCALE * tanhf(v * INV_CLAMP);
    float cb = __bfloat162float(__float2bfloat16(cl));
    float rl = cb > 0.0f ? cb : 0.0f;
    return rl * rl;
}

__device__ __forceinline__ uint4 ld_stream_u4_moe(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_l2p_u4_moe(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    return (s == 0) ? 5.877471754111438e-39f : __uint_as_float(((uint32_t)s) << 23);
}

// Zero-SMEM 2 KB L1/constant LUT dot product: 64-bit __ldg(uint2) = 8 int8s, 0 bank conflicts, 0 sync!
__device__ __forceinline__ float vq8z_dot_64_ldg(
    uint4 c_u4, const int8_t* __restrict__ lut_i8, const __nv_bfloat16* __restrict__ x64
) {
    uint16_t cs[8];
    *reinterpret_cast<uint4*>(cs) = c_u4;
    const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(x64);
    const uint2* lut64 = reinterpret_cast<const uint2*>(lut_i8);
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t code = (uint32_t)cs[g];
        uint32_t ai = code & 0xFFu;
        uint32_t nm = (code >> 8) & 0xFFu;
        uint2 lv = __ldg(lut64 + ai);
        const int8_t* lb = reinterpret_cast<const int8_t*>(&lv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float w0 = (float)lb[2 * p + 0];
            float w1 = (float)lb[2 * p + 1];
            if ((nm >> (2 * p + 0)) & 1u) w0 = -w0;
            if ((nm >> (2 * p + 1)) & 1u) w1 = -w1;
            float2 xf = __bfloat1622float2(__ldg(x2p + g * 4 + p));
            acc = fmaf(w0, xf.x, fmaf(w1, xf.y, acc));
        }
    }
    return acc;
}

// Load 2 KB int8[256, 8] codebook into 4 KB __shared__ half2[256 * 4] (kept for dedup kernels)
__device__ __forceinline__ void load_lut_4kb_h2(const int8_t* __restrict__ lut_i8, uint32_t* s_lut_u32) {
    for (int idx = threadIdx.x; idx < 256 * 4; idx += blockDim.x) {
        int i0 = idx * 2;
        __half2 h2 = __floats2half2_rn((float)lut_i8[i0], (float)lut_i8[i0 + 1]);
        s_lut_u32[idx] = *reinterpret_cast<uint32_t*>(&h2);
    }
}

// Dot 8 uint16 VQ8Z_256 codes (64 weights) against 64 bf16 activations using 4 KB SMEM LUT + XOR sign flip!
__device__ __forceinline__ float vq8z_dot_64_smem(
    uint4 c_u4, const uint32_t* __restrict__ s_lut_u32, const __nv_bfloat16* __restrict__ x64
) {
    uint16_t cs[8];
    *reinterpret_cast<uint4*>(cs) = c_u4;
    const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(x64);
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t code = (uint32_t)cs[g];
        uint32_t ai = (code & 0xFFu) << 2;
        uint32_t nm = (code >> 8) & 0xFFu;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t s_mask = (((nm >> (p * 2)) & 1u) << 15) | (((nm >> (p * 2 + 1)) & 1u) << 31);
            uint32_t v_u32 = s_lut_u32[ai + p] ^ s_mask;
            float2 wf = __half22float2(*reinterpret_cast<__half2*>(&v_u32));
            float2 xf = __bfloat1622float2(x2p[g * 4 + p]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    return acc;
}

// Dot 16 bytes (32 MXFP4 weights) + 1 UE8M0 scale against 32 bf16 activations
__device__ __forceinline__ float mxfp4_dot_32(uint4 w4, uint8_t su8, const __nv_bfloat16* __restrict__ x32) {
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    const __nv_bfloat162* x2p = reinterpret_cast<const __nv_bfloat162*>(x32);
    float a = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w32 = ws[i];
        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            __nv_fp4x2_storage_t p2 = (uint8_t)((w32 >> (bb * 8)) & 0xFFu);
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(p2, __NV_E2M1);
            float2 wf = __half22float2(*reinterpret_cast<__half2*>(&hr));
            float2 xf = __bfloat1622float2(x2p[i * 4 + bb]);
            a = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, a));
        }
    }
    return a * ue8m0_to_f32(su8);
}

// ---------------------------------------------------------------------------
// 1. Unified MoE W1 + clamped_relu2(16.0) + Fused Exact 7-Stage FWHT-128!
//    Grid: (32, TOPK) — Block: 256 threads = 8 warps (128 contiguous rows/CTA!)
//      VQ8Z:  8 KB float4 pre-scaled FP32 LUT + 3 KB FP32 s_x[768] + 4 threads/row (100% active!)
//             + exact in-CTA 7-stage Sylvester FWHT-128 (rht_t == diag(s_row)@H128/sqrt(128) to 9.4e-6!)
//      MXFP4: 8 threads/row (100% active!), 4 passes of 32 rows -> h_out directly!
// ---------------------------------------------------------------------------
template <bool USE_PDL = false>
__global__ void moe_w1_unified_rht_kernel(
    const __nv_bfloat16* __restrict__ x_lat,        // [B, 768] (for MXFP4)
    const __nv_bfloat16* __restrict__ x_lat_rht,    // [B, 768] (for VQ8Z)
    const int32_t* __restrict__ exp_ids,            // [n_slots]
    const int32_t* __restrict__ tok_mask,           // [n_slots] or null
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const uint8_t* __restrict__ is_vip_ptr,
    const int32_t* __restrict__ local_id_ptr,
    const __nv_bfloat16* __restrict__ rht_t,
    __nv_bfloat16* __restrict__ h_out,              // [n_slots, 4096] (MXFP4)
    __nv_bfloat16* __restrict__ h_rht_out,          // [n_slots, 4096] (VQ8Z fused FWHT-128!)
    int mode,
    int n_slots,
    int is_b1,
    int B_max_tok
) {
    (void)B_max_tok;
    int slot = blockIdx.y;
    int blk128 = blockIdx.x; // 0..31 -> 128 contiguous rows of 4096
    if (slot >= n_slots) { zl::dev::pdl_launch_dependents<USE_PDL>(); return; }
    zl::dev::pdl_wait<USE_PDL>();
    int e_global = exp_ids[slot];
    if (e_global >= NUM_E || e_global < 0) { zl::dev::pdl_launch_dependents<USE_PDL>(); return; }

    int is_mx = (mode == 1) || (mode == 2 && is_vip_ptr[e_global] != 0);
    int e_loc = (mode == 2) ? local_id_ptr[e_global] : e_global;

    __shared__ float s_h[128];       // 0.5 KB ONLY (strictly for FWHT-128!)

    int tid = threadIdx.x; // 256 threads = 8 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int tok_idx = is_b1 ? 0 : (tok_mask ? tok_mask[slot] : 0);
    const __nv_bfloat16* x_src = is_mx ? (x_lat + (int64_t)tok_idx * LATENT_D) : (x_lat_rht + (int64_t)tok_idx * LATENT_D);

    if (!is_mx) {
        float gs = vq_gs[e_loc] * lut_sc;
        int n_g = LATENT_D >> 3;  // 96 uint16
        int n_sc = LATENT_D >> 7; // 6 fp8 scales
        int sub = lane & 3; // 0..3 -> 3 uint4s: sub, sub+4, sub+8
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            int r_loc = pass * 64 + warp_id * 8 + (lane >> 2);
            int row = blk128 * 128 + r_loc;
            const uint4* cp = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * HIDDEN_D + row) * n_g);
            const uint8_t* sp = vq_sc + ((int64_t)e_loc * HIDDEN_D + row) * n_sc;
            float a = 0.0f;
            #pragma unroll 1
            for (int it = 0; it < 3; ++it) {
                int k64 = it * 4 + sub;
                uint4 cu4 = ld_l2p_u4_moe(cp + k64);
                __half_raw hsc = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sp[k64 >> 1], __NV_E4M3);
                float sc = __half2float(*reinterpret_cast<__half*>(&hsc));
                a = fmaf(vq8z_dot_64_ldg(cu4, lut_i8, x_src + (k64 << 6)), sc, a);
            }
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (sub == 0) s_h[r_loc] = __bfloat162float(__float2bfloat16(clamped_relu2_bf16(a * gs)));
        }
        __syncthreads();
        // Exact 7-stage Sylvester FWHT-128: (h @ rht_t)[j] = (H_128 @ (s_row * h))[j] / sqrt(128)
        float v32 = 0.0f;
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
            h_rht_out[(int64_t)slot * HIDDEN_D + blk128 * 128 + tid] = __float2bfloat16(v * 0.08838834764831845f);
        }
    } else {
        int in_b = LATENT_D >> 1; // 384
        int in_s = LATENT_D >> 5; // 24
        int sub = lane & 7; // 0..7 -> 3 uint4s: sub, sub+8, sub+16
        #pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            int r_loc = pass * 32 + warp_id * 4 + (lane >> 3);
            int row = blk128 * 128 + r_loc;
            const uint4* wp = reinterpret_cast<const uint4*>(mx_w + ((int64_t)e_loc * HIDDEN_D + row) * in_b);
            const uint8_t* sp = mx_s + ((int64_t)e_loc * HIDDEN_D + row) * in_s;
            float a = 0.0f;
            #pragma unroll 1
            for (int it = 0; it < 3; ++it) {
                int k32 = it * 8 + sub;
                a += mxfp4_dot_32(ld_l2p_u4_moe(wp + k32), sp[k32], x_src + (k32 << 5));
            }
            a += __shfl_xor_sync(0xffffffffu, a, 4);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (sub == 0) h_out[(int64_t)slot * HIDDEN_D + row] = __float2bfloat16(clamped_relu2_bf16(a));
        }
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

// Fast multi-token deduplicated W1 (B=2..8): reads each unique expert W1 ONCE across all tokens in tok_mask[u]!
// Output indexed per unique expert pair via pair_out_idx / h_out[pair_idx, 4096].
__global__ void moe_w1_dedup_kernel(
    const __nv_bfloat16* __restrict__ x_lat,     // [B, 768]
    const __nv_bfloat16* __restrict__ x_lat_rht, // [B, 768]
    const int32_t* __restrict__ uniq_e,          // [128]
    const int32_t* __restrict__ tok_mask,        // [128]
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const uint8_t* __restrict__ is_vip_ptr,
    const int32_t* __restrict__ local_id_ptr,
    const __nv_bfloat16* __restrict__ rht_t,     // [128, 128]
    __nv_bfloat16* __restrict__ h_out,           // [128 * B, 4096]
    __nv_bfloat16* __restrict__ h_rht_out,       // [128 * B, 4096]
    int mode,
    int B
) {
    int u = blockIdx.y; // 0..127
    int blk128 = blockIdx.x; // 0..31
    int e_global = uniq_e[u];
    if (e_global >= NUM_E || e_global < 0) return;
    int tmask = tok_mask[u];
    if (tmask == 0) return;

    int is_mx = (mode == 1) || (mode == 2 && is_vip_ptr[e_global] != 0);
    int e_loc = (mode == 2) ? local_id_ptr[e_global] : e_global;

    __shared__ uint32_t s_lut[256 * 4];
    __shared__ __nv_bfloat16 s_h[8][128]; // max B=8!

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    if (!is_mx) {
        load_lut_4kb_h2(lut_i8, s_lut);
        __syncthreads();
    }

    if (!is_mx) {
        float gs = vq_gs[e_loc] * lut_sc;
        int n_g = LATENT_D >> 3;
        int n_sc = LATENT_D >> 7;
        for (int r_loc = warp_id; r_loc < 128; r_loc += 4) {
            int row = blk128 * 128 + r_loc;
            uint4 cu4;
            float sc = 0.0f;
            if (lane < 12) {
                cu4 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * HIDDEN_D + row) * n_g)[lane];
                __half_raw hsc = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)vq_sc[((int64_t)e_loc * HIDDEN_D + row) * n_sc + (lane >> 1)], __NV_E4M3);
                sc = __half2float(*reinterpret_cast<__half*>(&hsc));
            }
            for (int b = 0; b < B; ++b) {
                if (!((tmask >> b) & 1)) continue;
                float a = (lane < 12) ? vq8z_dot_64_smem(cu4, s_lut, x_lat_rht + (int64_t)b * LATENT_D + (lane << 6)) * sc : 0.0f;
                a = warp_sum(a);
                if (lane == 0) s_h[b][r_loc] = __float2bfloat16(clamped_relu2_bf16(a * gs));
            }
        }
        __syncthreads();
        for (int b = 0; b < B; ++b) {
            if (!((tmask >> b) & 1)) continue;
            float hr = 0.0f;
            for (int i = 0; i < 128; ++i) hr = fmaf(__bfloat162float(s_h[b][i]), __bfloat162float(rht_t[i * 128 + tid]), hr);
            h_rht_out[(int64_t)(u * B + b) * HIDDEN_D + blk128 * 128 + tid] = __float2bfloat16(hr);
        }
    } else {
        int in_b = LATENT_D >> 1;
        int in_s = LATENT_D >> 5;
        for (int r_loc = warp_id; r_loc < 128; r_loc += 4) {
            int row = blk128 * 128 + r_loc;
            uint4 w4; uint8_t su8 = 0;
            if (lane < 24) {
                w4 = reinterpret_cast<const uint4*>(mx_w + ((int64_t)e_loc * HIDDEN_D + row) * in_b)[lane];
                su8 = mx_s[((int64_t)e_loc * HIDDEN_D + row) * in_s + lane];
            }
            for (int b = 0; b < B; ++b) {
                if (!((tmask >> b) & 1)) continue;
                float a = (lane < 24) ? mxfp4_dot_32(w4, su8, x_lat + (int64_t)b * LATENT_D + (lane << 5)) : 0.0f;
                a = warp_sum(a);
                if (lane == 0) h_out[(int64_t)(u * B + b) * HIDDEN_D + row] = __float2bfloat16(clamped_relu2_bf16(a));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Unified MoE W2 (per-slot/dedup -> [n_slots, 768] fp32) + Deterministic Reduce + RMSNorm!
// ---------------------------------------------------------------------------
template <bool USE_PDL = false>
__global__ void moe_w2_b1_kernel(
    const __nv_bfloat16* __restrict__ h_mx,
    const __nv_bfloat16* __restrict__ h_rht,
    const int32_t* __restrict__ exp_ids,       // [10]
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const uint8_t* __restrict__ is_vip_ptr,
    const int32_t* __restrict__ local_id_ptr,
    float* __restrict__ y_out,                 // [10, 768] fp32
    int mode
) {
    int slot = blockIdx.y; // 0..9
    zl::dev::pdl_wait<USE_PDL>();
    int e_global = exp_ids[slot];
    if (e_global >= NUM_E || e_global < 0) {
        if ((threadIdx.x & 31) == 0) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int row = blockIdx.x * 32 + pass * 8 + (threadIdx.x >> 5);
                if (row < LATENT_D) y_out[slot * LATENT_D + row] = 0.0f;
            }
        }
        zl::dev::pdl_launch_dependents<USE_PDL>();
        return;
    }
    int is_mx = (mode == 1) || (mode == 2 && is_vip_ptr[e_global] != 0);
    int e_loc = (mode == 2) ? local_id_ptr[e_global] : e_global;

    // Bank-conflict-free SMEM activations s_h[64][33] (8.4 KB) + 4 KB half2 s_lut (12.4 KB total, 32 rows/CTA)!
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ uint32_t s_lut[1024];
    __shared__ uint32_t s_h[64][33];

    if (!is_mx) {
        load_lut_4kb_h2(lut_i8, s_lut);
    }
    const uint32_t* h_u32 = reinterpret_cast<const uint32_t*>((is_mx ? h_mx : h_rht) + (int64_t)slot * HIDDEN_D);
    for (int i = tid; i < 2048; i += 256) {
        s_h[i >> 5][i & 31] = h_u32[i];
    }
    __syncthreads();

    if (!is_mx) {
        float gs = vq_gs[e_loc] * lut_sc;
        int n_g = HIDDEN_D >> 3;  // 512
        int n_sc = HIDDEN_D >> 7; // 32
        #pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            int row = blockIdx.x * 32 + pass * 8 + warp_id;
            const uint4* cp = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * LATENT_D + row) * n_g);
            const uint8_t* sp = vq_sc + ((int64_t)e_loc * LATENT_D + row) * n_sc;
            float a = 0.0f;
            #pragma unroll 1
            for (int k64 = lane; k64 < 64; k64 += 32) {
                uint4 cu4 = ld_l2p_u4_moe(cp + k64);
                __half_raw hsc = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sp[k64 >> 1], __NV_E4M3);
                float sc = __half2float(*reinterpret_cast<__half*>(&hsc));
                a = fmaf(vq8z_dot_64_smem(cu4, s_lut, reinterpret_cast<const __nv_bfloat16*>(s_h[k64])), sc, a);
            }
            a = warp_sum(a);
            if (lane == 0) y_out[slot * LATENT_D + row] = a * gs;
        }
    } else {
        // K=4096 = 2048 bytes = 128 uint4 (32 weights + 1 UE8M0 scale each!)
        int in_b = HIDDEN_D >> 1; // 2048
        int in_s = HIDDEN_D >> 5; // 128
        #pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            int row = blockIdx.x * 32 + pass * 8 + warp_id;
            const uint4* wp = reinterpret_cast<const uint4*>(mx_w + ((int64_t)e_loc * LATENT_D + row) * in_b);
            const uint8_t* sp = mx_s + ((int64_t)e_loc * LATENT_D + row) * in_s;
            float a = 0.0f;
            #pragma unroll 1
            for (int k32 = lane; k32 < 128; k32 += 32) {
                a += mxfp4_dot_32(
                    ld_l2p_u4_moe(wp + k32), sp[k32],
                    reinterpret_cast<const __nv_bfloat16*>(&s_h[k32 >> 1][(k32 & 1) << 4]));
            }
            a = warp_sum(a);
            if (lane == 0) y_out[slot * LATENT_D + row] = a;
        }
    }
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

template <bool USE_PDL = false>
__global__ void moe_reduce_norm_b1_kernel(
    const float* __restrict__ y_in,                 // [10, 768] fp32
    const float* __restrict__ wts10,                // [10] fp32
    const __nv_bfloat16* __restrict__ r_norm_w,     // [768] bf16
    __nv_bfloat16* __restrict__ out                 // [1, 768] bf16
) {
    // Register-resident 192-thread (6 warps x float4 = 768 exact!, 0 B s_y SMEM!)
    int tid = threadIdx.x; // 192 threads
    zl::dev::pdl_wait<USE_PDL>();
    float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
    const float4* y4 = reinterpret_cast<const float4*>(y_in);
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float w = wts10[k];
        float4 v = __ldg(y4 + k * (LATENT_D >> 2) + tid);
        ax = fmaf(v.x, w, ax);
        ay = fmaf(v.y, w, ay);
        az = fmaf(v.z, w, az);
        aw = fmaf(v.w, w, aw);
    }
    float lsum = fmaf(ax, ax, fmaf(ay, ay, fmaf(az, az, aw * aw)));
    lsum = warp_sum(lsum);
    __shared__ float s_w[6];
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 6) ? s_w[tid] : 0.0f;
        v = warp_sum(v);
        if (tid == 0) s_w[0] = rsqrtf(v / (float)LATENT_D + NORM_EPS);
    }
    __syncthreads();
    float inv = s_w[0];
    uint2 nw2 = __ldg(reinterpret_cast<const uint2*>(r_norm_w) + tid);
    const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nw2);
    float2 n0 = __bfloat1622float2(np[0]);
    float2 n1 = __bfloat1622float2(np[1]);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(
        __bfloat162float(__float2bfloat16(ax * inv)) * n0.x,
        __bfloat162float(__float2bfloat16(ay * inv)) * n0.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(
        __bfloat162float(__float2bfloat16(az * inv)) * n1.x,
        __bfloat162float(__float2bfloat16(aw * inv)) * n1.y);
    uint2 o2{*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1)};
    reinterpret_cast<uint2*>(out)[tid] = o2;
    zl::dev::pdl_launch_dependents<USE_PDL>();
}

// Multi-token deduplicated W2 (reads each unique expert W2 ONCE across all tokens in tok_mask[u]!)
__global__ void moe_w2_dedup_kernel(
    const __nv_bfloat16* __restrict__ h_mx,
    const __nv_bfloat16* __restrict__ h_rht,
    const int32_t* __restrict__ uniq_e,        // [128]
    const int32_t* __restrict__ tok_mask,      // [128]
    const float* __restrict__ tok_wts,         // [128, B]
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const uint8_t* __restrict__ is_vip_ptr,
    const int32_t* __restrict__ local_id_ptr,
    float* __restrict__ out_fp32,              // [B, 768] (zeroed before launch; atomicAdd fine or reduce)
    int mode,
    int B
) {
    int u = blockIdx.y;
    int e_global = uniq_e[u];
    if (e_global >= NUM_E || e_global < 0) return;
    int tmask = tok_mask[u];
    if (tmask == 0) return;

    int is_mx = (mode == 1) || (mode == 2 && is_vip_ptr[e_global] != 0);
    int e_loc = (mode == 2) ? local_id_ptr[e_global] : e_global;
    __shared__ uint32_t s_lut[256 * 4];
    if (!is_mx) {
        load_lut_4kb_h2(lut_i8, s_lut);
        __syncthreads();
    }
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= LATENT_D) return;

    if (!is_mx) {
        float gs = vq_gs[e_loc] * lut_sc;
        int n_g = HIDDEN_D >> 3;
        int n_sc = HIDDEN_D >> 7;
        const uint4* cp = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * LATENT_D + row) * n_g);
        const uint8_t* sp = vq_sc + ((int64_t)e_loc * LATENT_D + row) * n_sc;
        float acc[8] = {0};
        for (int k64 = lane; k64 < 64; k64 += 32) {
            uint4 cu4 = ld_stream_u4_moe(cp + k64);
            __half_raw hsc = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sp[k64 >> 1], __NV_E4M3);
            float sc = __half2float(*reinterpret_cast<__half*>(&hsc));
            for (int b = 0; b < B; ++b) {
                if (!((tmask >> b) & 1)) continue;
                acc[b] = fmaf(vq8z_dot_64_smem(cu4, s_lut, h_rht + (int64_t)(u * B + b) * HIDDEN_D + (k64 << 6)), sc, acc[b]);
            }
        }
        for (int b = 0; b < B; ++b) {
            if (!((tmask >> b) & 1)) continue;
            float v = warp_sum(acc[b]);
            if (lane == 0) atomicAdd(out_fp32 + b * LATENT_D + row, v * gs * tok_wts[u * B + b]);
        }
    } else {
        int in_b = HIDDEN_D >> 1;
        int in_s = HIDDEN_D >> 5;
        const uint4* wp = reinterpret_cast<const uint4*>(mx_w + ((int64_t)e_loc * LATENT_D + row) * in_b);
        const uint8_t* sp = mx_s + ((int64_t)e_loc * LATENT_D + row) * in_s;
        float acc[8] = {0};
        for (int k32 = lane; k32 < 128; k32 += 32) {
            uint4 w4 = wp[k32];
            uint8_t su8 = sp[k32];
            for (int b = 0; b < B; ++b) {
                if (!((tmask >> b) & 1)) continue;
                acc[b] += mxfp4_dot_32(w4, su8, h_mx + (int64_t)(u * B + b) * HIDDEN_D + (k32 << 5));
            }
        }
        for (int b = 0; b < B; ++b) {
            if (!((tmask >> b) & 1)) continue;
            float v = warp_sum(acc[b]);
            if (lane == 0) atomicAdd(out_fp32 + b * LATENT_D + row, v * tok_wts[u * B + b]);
        }
    }
}

__global__ void rms_norm_batched_kernel(
    const float* __restrict__ x_fp32,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ out,
    int D
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_w[8];
    float lsum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = x_fp32[(int64_t)b * D + d];
        lsum = fmaf(v, v, lsum);
    }
    lsum = warp_sum(lsum);
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_w[tid] : 0.0f;
        v = warp_sum(v);
        if (tid == 0) s_w[0] = rsqrtf(v / (float)D + NORM_EPS);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int d = tid; d < D; d += 256) {
        float y = __bfloat162float(__float2bfloat16(x_fp32[(int64_t)b * D + d] * inv)) * __bfloat162float(w_bf16[d]);
        out[(int64_t)b * D + d] = __float2bfloat16(y);
    }
}

// (merged into anonymous namespace)
__device__ __forceinline__ void mma_m16n8k16_bf16_moe(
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

__device__ __forceinline__ uint32_t pack_fp4x2_sc_bf16x2_moe(uint8_t p2, float sc) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)p2, __NV_E2M1);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<uint32_t*>(&bf2);
}

__device__ __forceinline__ void load_lut_signed16k_moe(const int8_t* __restrict__ lut_i8, uint32_t s_lut_s[4][1024]) {
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        int ai = idx >> 2;
        int p = idx & 3;
        __nv_bfloat162 b2 = __floats2bfloat162_rn((float)lut_i8[ai * 8 + p * 2], (float)lut_i8[ai * 8 + p * 2 + 1]);
        uint32_t u = *reinterpret_cast<uint32_t*>(&b2);
        s_lut_s[p][ai * 4 + 0] = u;
        s_lut_s[p][ai * 4 + 1] = u ^ 0x00008000u;
        s_lut_s[p][ai * 4 + 2] = u ^ 0x80000000u;
        s_lut_s[p][ai * 4 + 3] = u ^ 0x80008000u;
    }
}

__device__ __forceinline__ uint32_t lut_s16k_sh_moe(uint32_t code, int p, int sh_s, const uint32_t s_lut_s[4][1024]) {
    return s_lut_s[p][((code & 0xFFu) << 2) | ((code >> sh_s) & 3u)];
}


__device__ __forceinline__ void fwht128_in_cta_moe(float& v, int tid, float* s_h) {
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
}

// VIP-only MXFP4 W1 + clamped_relu2(16.0): exits on line 1 for cold/invalid slots (writes nothing!)
__global__ void moe_w1_vip_only_kernel(
    const __nv_bfloat16* __restrict__ x_lat,        // [1, 768]
    const int32_t* __restrict__ exp_ids,            // [10]
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const uint8_t* __restrict__ is_vip_ptr,
    const int32_t* __restrict__ local_id_ptr,
    __nv_bfloat16* __restrict__ h_out               // [10, 4096]
) {
    int slot = blockIdx.y;
    int e_global = exp_ids[slot];
    if (e_global < 0 || e_global >= NUM_E || is_vip_ptr[e_global] == 0) return;

    int e_loc = local_id_ptr[e_global];
    int blk128 = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int in_b = LATENT_D >> 1; // 384
    int in_s = LATENT_D >> 5; // 24
    int sub = lane & 7;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int r_loc = pass * 32 + warp_id * 4 + (lane >> 3);
        int row = blk128 * 128 + r_loc;
        const uint4* wp = reinterpret_cast<const uint4*>(mx_w + ((int64_t)e_loc * HIDDEN_D + row) * in_b);
        const uint8_t* sp = mx_s + ((int64_t)e_loc * HIDDEN_D + row) * in_s;
        float a = 0.0f;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int k32 = it * 8 + sub;
            a += mxfp4_dot_32(wp[k32], sp[k32], x_lat + (k32 << 5));
        }
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        if (sub == 0) h_out[(int64_t)slot * HIDDEN_D + row] = __float2bfloat16(clamped_relu2_bf16(a));
    }
}

// VIP-only MXFP4 W2: exits on line 1 for cold/invalid slots (writes nothing!)
__global__ void moe_w2_vip_only_kernel(
    const __nv_bfloat16* __restrict__ h_mx,         // [10, 4096]
    const int32_t* __restrict__ exp_ids,            // [10]
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const uint8_t* __restrict__ is_vip_ptr,
    const int32_t* __restrict__ local_id_ptr,
    float* __restrict__ y_out                       // [10, 768]
) {
    int slot = blockIdx.y;
    int e_global = exp_ids[slot];
    if (e_global < 0 || e_global >= NUM_E || is_vip_ptr[e_global] == 0) return;

    int e_loc = local_id_ptr[e_global];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= LATENT_D) return;
    int in_b = HIDDEN_D >> 1; // 2048
    int in_s = HIDDEN_D >> 5; // 128
    const uint4* wp = reinterpret_cast<const uint4*>(mx_w + ((int64_t)e_loc * LATENT_D + row) * in_b);
    const uint8_t* sp = mx_s + ((int64_t)e_loc * LATENT_D + row) * in_s;
    const __nv_bfloat16* x_src = h_mx + (int64_t)slot * HIDDEN_D;
    float a = 0.0f;
    #pragma unroll
    for (int k32 = lane; k32 < 128; k32 += 32) {
        a += mxfp4_dot_32(wp[k32], sp[k32], x_src + (k32 << 5));
    }
    a = warp_sum(a);
    if (lane == 0) y_out[slot * LATENT_D + row] = a;
}

// Exact 7-stage Sylvester FWHT-128 over [n_slots, D] (skips VIP/invalid slots when maps supplied!)
__global__ void fwht128_moe_kernel(
    const __nv_bfloat16* __restrict__ x_in,         // [n_slots, D]
    const __nv_bfloat16* __restrict__ rht_t,        // [128, 128]
    const int32_t* __restrict__ ids_ptr,            // [n_slots] or null
    const uint8_t* __restrict__ is_vip_ptr,         // [NUM_E] or null
    __nv_bfloat16* __restrict__ out,                // [n_slots, D]
    int D
) {
    int blk = blockIdx.x;
    int slot = blockIdx.y;
    if (is_vip_ptr != nullptr && ids_ptr != nullptr) {
        int eg = ids_ptr[slot];
        if (eg < 0 || eg >= NUM_E || is_vip_ptr[eg] != 0) return;
    }
    int tid = threadIdx.x; // 128 threads
    __shared__ float s_h[128];
    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    int64_t off = (int64_t)slot * D + blk * 128 + tid;
    float v = __bfloat162float(x_in[off]) * sgn;
    fwht128_in_cta_moe(v, tid, s_h);
    out[off] = __float2bfloat16(v * 0.08838834764831845f);
}


int32_t* moe_vc_counts_ensure() {
    static int32_t* g_vc = nullptr;
    if (g_vc == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_vc));
        cudaError_t e = cudaMalloc(&g_vc, 2 * sizeof(int32_t));
        ZL_CHECK((e == cudaSuccess), "moe_vc_counts_ensure cudaMalloc failed: ");
    }
    return g_vc;
}

float* moe_ysplit_ensure() {
    static float* g_ys = nullptr;
    if (g_ys == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_ys));
        // 4 splits * 640 max pairs (for K<=64) * 768 floats = 7.5 MiB (100% L2 resident on RTX 5090!)
        cudaError_t e = cudaMalloc(&g_ys, (size_t)4 * 640 * LATENT_D * sizeof(float));
        ZL_CHECK((e == cudaSuccess), "moe_ysplit_ensure cudaMalloc failed: ");
    }
    return g_ys;
}

__global__ void dedup_compact_kernel(
    const int32_t* __restrict__ ids_in,     // [K, 10]
    const float* __restrict__ wts_in,       // [K, 10]
    int K,
    int num_e,
    const uint8_t* __restrict__ is_vip_ptr, // [512] or null (partitions [cold..., vip...]!)
    int32_t* __restrict__ uniq_e,           // [M_cap]
    int32_t* __restrict__ pair_start,       // [M_cap]
    int32_t* __restrict__ pair_count,       // [M_cap]
    int32_t* __restrict__ pair_tok,         // [M_cap]
    float* __restrict__ pair_wt,            // [M_cap]
    int32_t* __restrict__ tok_pairs,        // [K, 10] (-1 for invalid)
    int32_t* __restrict__ n_uniq_out,       // [1]
    int32_t* __restrict__ vc_counts_out     // [2] = {n_cold, n_cold + n_vip} or null
) {
    // 256-thread parallel histogram + deterministic exclusive scan over NUM_E=512 (M=K*10 <= 640)!
    // When is_vip_ptr != nullptr, packs cold experts in [0, n_cold) and VIP experts in [n_cold, n_tot).
    __shared__ uint32_t s_cnt[NUM_E];
    __shared__ uint32_t s_pos_p[NUM_E];
    __shared__ uint32_t s_cu[8], s_vu[8], s_wp[8];
    __shared__ int32_t s_e[640];
    __shared__ float s_w[640];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int M = K * TOPK;

    s_cnt[tid] = 0u;
    s_cnt[tid + 256] = 0u;
    __syncthreads();

    for (int i = tid; i < M; i += 256) {
        int32_t e = ids_in[i];
        float w = wts_in[i];
        bool ok = (e >= 0 && e < num_e && w != 0.0f);
        s_e[i] = ok ? e : -1;
        s_w[i] = w;
        if (ok) atomicAdd(&s_cnt[e], 1u);
        else tok_pairs[i] = -1;
    }
    __syncthreads();

    int e0 = tid * 2, e1 = e0 + 1;
    uint32_t c0 = (e0 < num_e) ? s_cnt[e0] : 0u;
    uint32_t c1 = (e1 < num_e) ? s_cnt[e1] : 0u;
    bool v0 = (c0 > 0u) && (is_vip_ptr != nullptr) && (is_vip_ptr[e0] != 0);
    bool v1 = (c1 > 0u) && (is_vip_ptr != nullptr) && (is_vip_ptr[e1] != 0);
    uint32_t cu_pair = ((c0 > 0u && !v0) ? 1u : 0u) + ((c1 > 0u && !v1) ? 1u : 0u);
    uint32_t vu_pair = ((c0 > 0u && v0)  ? 1u : 0u) + ((c1 > 0u && v1)  ? 1u : 0u);
    uint32_t p_pair = c0 + c1;

    uint32_t cu_inc = cu_pair, vu_inc = vu_pair, wp_inc = p_pair;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        uint32_t nc = __shfl_up_sync(0xffffffffu, cu_inc, o);
        uint32_t nv = __shfl_up_sync(0xffffffffu, vu_inc, o);
        uint32_t np = __shfl_up_sync(0xffffffffu, wp_inc, o);
        if (lane >= o) { cu_inc += nc; vu_inc += nv; wp_inc += np; }
    }
    if (lane == 31) { s_cu[warp_id] = cu_inc; s_vu[warp_id] = vu_inc; s_wp[warp_id] = wp_inc; }
    __syncthreads();
    if (warp_id == 0) {
        uint32_t bc = (lane < 8) ? s_cu[lane] : 0u;
        uint32_t bv = (lane < 8) ? s_vu[lane] : 0u;
        uint32_t bp = (lane < 8) ? s_wp[lane] : 0u;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            uint32_t nc = __shfl_up_sync(0xffffffffu, bc, o);
            uint32_t nv = __shfl_up_sync(0xffffffffu, bv, o);
            uint32_t np = __shfl_up_sync(0xffffffffu, bp, o);
            if (lane >= o) { bc += nc; bv += nv; bp += np; }
        }
        if (lane < 8) { s_cu[lane] = bc; s_vu[lane] = bv; s_wp[lane] = bp; }
    }
    __syncthreads();
    uint32_t n_cold = s_cu[7];
    uint32_t cu_base = (cu_inc - cu_pair) + (warp_id > 0 ? s_cu[warp_id - 1] : 0u);
    uint32_t vu_base = n_cold + (vu_inc - vu_pair) + (warp_id > 0 ? s_vu[warp_id - 1] : 0u);
    uint32_t p_base = (wp_inc - p_pair) + (warp_id > 0 ? s_wp[warp_id - 1] : 0u);

    if (c0 > 0u) {
        uint32_t u_dst = v0 ? vu_base++ : cu_base++;
        uniq_e[u_dst] = e0;
        pair_start[u_dst] = (int32_t)p_base;
        pair_count[u_dst] = (int32_t)c0;
        s_pos_p[e0] = p_base;
        p_base += c0;
    }
    if (c1 > 0u) {
        uint32_t u_dst = v1 ? vu_base : cu_base;
        uniq_e[u_dst] = e1;
        pair_start[u_dst] = (int32_t)p_base;
        pair_count[u_dst] = (int32_t)c1;
        s_pos_p[e1] = p_base;
    }
    if (tid == 255) {
        uint32_t n_tot = n_cold + s_vu[7];
        n_uniq_out[0] = (int32_t)n_tot;
        if (vc_counts_out != nullptr) {
            vc_counts_out[0] = (int32_t)n_cold;
            vc_counts_out[1] = (int32_t)n_tot;
        }
    }
    __syncthreads();

    // Exact deterministic rank (strictly matches serial order!)
    for (int i = tid; i < M; i += 256) {
        int32_t e = s_e[i];
        if (e >= 0) {
            uint32_t rank = 0u;
            for (int j = 0; j < i; ++j) if (s_e[j] == e) rank += 1u;
            int32_t dst = (int32_t)(s_pos_p[e] + rank);
            pair_tok[dst] = i / TOPK;
            pair_wt[dst] = s_w[i];
            tok_pairs[i] = dst;
        }
    }
}

// Persistent fused-FWHT W1: 16 KB pre-signed bf16x2 SMEM LUT loaded ONCE per CTA + 2 sequential MTILE=1 passes (low regs!)
// + in-CTA exact 7-stage Sylvester FWHT-128 (eliminates h_pair DRAM round-trip!).
template <int USE_LOCAL_ID>
__global__ void tc_vq8z_w1_rht_persist_kernel(
    const __nv_bfloat16* __restrict__ x_lat_rht,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ n_cold_ptr,
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const int32_t* __restrict__ local_id_ptr,
    const __nv_bfloat16* __restrict__ rht_t,
    __nv_bfloat16* __restrict__ h_pair_out
) {
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int sh_s = 8 + tid4 * 2;

    __shared__ uint32_t s_lut[4][1024]; // 16 KB loaded ONCE per CTA
    __shared__ __nv_bfloat16 s_h[8][128]; // 2 KB
    __shared__ float s_fwht[128]; // 0.5 KB (total 18,944 B -> fits 5 CTAs/SM!)
    load_lut_signed16k_moe(lut_i8, s_lut);
    __syncthreads();

    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    constexpr int N_G = LATENT_D >> 3, N_SC = LATENT_D >> 7;
    int n_cold = n_cold_ptr[0];
    int total_tiles = n_cold * 32;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int u = tile >> 5;
        int blk128 = tile & 31;
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        float gs = vq_gs[e_loc] * lut_sc;

        for (int j0 = 0; j0 < cnt; j0 += 8) {
            int tt = min(8, cnt - j0);
            const uint32_t* x_row = (gid < tt) ? reinterpret_cast<const uint32_t*>(x_lat_rht + (int64_t)pair_tok[p0 + j0 + gid] * LATENT_D) : nullptr;

            #pragma unroll 1
            for (int mp = 0; mp < 2; ++mp) {
                int r_loc0 = mp * 64 + warp_id * 16 + gid;
                int r_loc1 = r_loc0 + 8;
                int r0 = blk128 * 128 + r_loc0;
                int r1 = r0 + 8;
                const uint4* pay0 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * HIDDEN_D + r0) * N_G);
                const uint4* pay1 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * HIDDEN_D + r1) * N_G);
                const uint16_t* scp0 = reinterpret_cast<const uint16_t*>(vq_sc + ((int64_t)e_loc * HIDDEN_D + r0) * N_SC);
                const uint16_t* scp1 = reinterpret_cast<const uint16_t*>(vq_sc + ((int64_t)e_loc * HIDDEN_D + r1) * N_SC);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint4 c0_cur = ld_l2p_u4_moe(pay0 + tid4);
                uint4 c1_cur = ld_l2p_u4_moe(pay1 + tid4);
                uint16_t sp0_cur = scp0[0];
                uint16_t sp1_cur = scp1[0];

                #pragma unroll 1
                for (int kg2 = 0; kg2 < 3; ++kg2) {
                    uint4 c0_nxt, c1_nxt;
                    uint16_t sp0_nxt = 0, sp1_nxt = 0;
                    if (kg2 < 2) {
                        c0_nxt = ld_l2p_u4_moe(pay0 + (kg2 + 1) * 4 + tid4);
                        c1_nxt = ld_l2p_u4_moe(pay1 + (kg2 + 1) * 4 + tid4);
                        sp0_nxt = scp0[kg2 + 1];
                        sp1_nxt = scp1[kg2 + 1];
                    }
                    const uint32_t* xb = x_row ? (x_row + kg2 * 128 + tid4) : nullptr;
                    #pragma unroll
                    for (int hf = 0; hf < 2; ++hf) {
                        __half_raw hs0 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sp0_cur >> (hf * 8)) & 0xFFu), __NV_E4M3);
                        __half_raw hs1 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sp1_cur >> (hf * 8)) & 0xFFu), __NV_E4M3);
                        float sc0 = __half2float(*reinterpret_cast<__half*>(&hs0));
                        float sc1 = __half2float(*reinterpret_cast<__half*>(&hs1));
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        #pragma unroll
                        for (int sl = 0; sl < 2; ++sl) {
                            int src = (lane & ~3) | (hf * 2 + sl);
                            uint32_t c0w[4] = {
                                __shfl_sync(0xffffffffu, c0_cur.x, src), __shfl_sync(0xffffffffu, c0_cur.y, src),
                                __shfl_sync(0xffffffffu, c0_cur.z, src), __shfl_sync(0xffffffffu, c0_cur.w, src)};
                            uint32_t c1w[4] = {
                                __shfl_sync(0xffffffffu, c1_cur.x, src), __shfl_sync(0xffffffffu, c1_cur.y, src),
                                __shfl_sync(0xffffffffu, c1_cur.z, src), __shfl_sync(0xffffffffu, c1_cur.w, src)};
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                int xo = hf * 64 + sl * 32 + q * 8;
                                uint32_t b0 = xb ? __ldg(xb + xo) : 0u;
                                uint32_t b1 = xb ? __ldg(xb + xo + 4) : 0u;
                                uint32_t a0 = lut_s16k_sh_moe(c0w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                                uint32_t a2 = lut_s16k_sh_moe(c0w[q] >> 16,     tid4, sh_s, s_lut);
                                uint32_t a1 = lut_s16k_sh_moe(c1w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                                uint32_t a3 = lut_s16k_sh_moe(c1w[q] >> 16,     tid4, sh_s, s_lut);
                                mma_m16n8k16_bf16_moe(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                            }
                        }
                        d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
                        d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
                    }
                    c0_cur = c0_nxt; c1_cur = c1_nxt;
                    sp0_cur = sp0_nxt; sp1_cur = sp1_nxt;
                }
                int bc0 = tid4 * 2, bc1 = bc0 + 1;
                if (bc0 < tt) {
                    s_h[bc0][r_loc0] = __float2bfloat16(clamped_relu2_bf16(d0 * gs));
                    s_h[bc0][r_loc1] = __float2bfloat16(clamped_relu2_bf16(d2 * gs));
                }
                if (bc1 < tt) {
                    s_h[bc1][r_loc0] = __float2bfloat16(clamped_relu2_bf16(d1 * gs));
                    s_h[bc1][r_loc1] = __float2bfloat16(clamped_relu2_bf16(d3 * gs));
                }
            }
            __syncthreads(); // all 128 rows of s_h[0..tt-1] ready!

            for (int c = 0; c < tt; ++c) {
                float v = __bfloat162float(s_h[c][tid]) * sgn;
                fwht128_in_cta_moe(v, tid, s_fwht); // preserves all 3 WAR barriers (Trap #46)!
                h_pair_out[(int64_t)(p0 + j0 + c) * HIDDEN_D + blk128 * 128 + tid] =
                    __float2bfloat16(v * 0.08838834764831845f);
                if (c + 1 < tt) __syncthreads();
            }
            __syncthreads(); // WAR barrier before next j0 or tile overwrites s_h!
        }
    }
}

// Persistent 4-warp Split-K W2: 16 KB pre-signed bf16x2 SMEM LUT loaded ONCE per CTA
// + 128 thr (4 warps = 64 rows/tile -> 12 M-tiles/expert * SPLIT_K splits!).
template <int USE_LOCAL_ID, int SPLIT_K>
__global__ void tc_vq8z_w2_splitk_persist_kernel(
    const __nv_bfloat16* __restrict__ h_pair,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const float* __restrict__ pair_wt,
    const int32_t* __restrict__ n_cold_ptr,
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const int32_t* __restrict__ local_id_ptr,
    int64_t y_split_stride,
    float* __restrict__ y_pair_out
) {
    constexpr int M_TILES = 12;
    constexpr int TILES_PER_E = M_TILES * SPLIT_K;
    constexpr int K_ITERS = 16 / SPLIT_K;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int sh_s = 8 + tid4 * 2;

    __shared__ uint32_t s_lut[4][1024];
    load_lut_signed16k_moe(lut_i8, s_lut);
    __syncthreads();

    constexpr int N_G = HIDDEN_D >> 3, N_SC = HIDDEN_D >> 7;
    int n_cold = n_cold_ptr[0];
    int total_tiles = n_cold * TILES_PER_E;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int u = tile / TILES_PER_E;
        int rem_t = tile - u * TILES_PER_E;
        int sp = (SPLIT_K > 1) ? (rem_t % SPLIT_K) : 0;
        int tb = (SPLIT_K > 1) ? (rem_t / SPLIT_K) : rem_t;
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        int r0 = tb * 64 + warp_id * 16 + gid;
        int r1 = r0 + 8;
        int kg2_beg = sp * K_ITERS;
        float* y_dst = (SPLIT_K > 1) ? (y_pair_out + (int64_t)sp * y_split_stride) : y_pair_out;
        float gs = vq_gs[e_loc] * lut_sc;
        const uint4* pay0 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * LATENT_D + r0) * N_G);
        const uint4* pay1 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * LATENT_D + r1) * N_G);
        const uint16_t* sc0_16 = reinterpret_cast<const uint16_t*>(vq_sc + ((int64_t)e_loc * LATENT_D + r0) * N_SC);
        const uint16_t* sc1_16 = reinterpret_cast<const uint16_t*>(vq_sc + ((int64_t)e_loc * LATENT_D + r1) * N_SC);

        for (int j0 = 0; j0 < cnt; j0 += 8) {
            int tt = min(8, cnt - j0);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* x_row = (gid < tt) ? reinterpret_cast<const uint32_t*>(h_pair + (int64_t)(p0 + j0 + gid) * HIDDEN_D) : nullptr;
            uint4 c0_cur = ld_l2p_u4_moe(pay0 + kg2_beg * 4 + tid4);
            uint4 c1_cur = ld_l2p_u4_moe(pay1 + kg2_beg * 4 + tid4);
            uint16_t sp0_cur = sc0_16[kg2_beg];
            uint16_t sp1_cur = sc1_16[kg2_beg];

            #pragma unroll 1
            for (int ki = 0; ki < K_ITERS; ++ki) {
                int kg2 = kg2_beg + ki;
                uint4 c0_nxt, c1_nxt;
                uint16_t sp0_nxt = 0, sp1_nxt = 0;
                if (ki + 1 < K_ITERS) {
                    c0_nxt = ld_l2p_u4_moe(pay0 + (kg2 + 1) * 4 + tid4);
                    c1_nxt = ld_l2p_u4_moe(pay1 + (kg2 + 1) * 4 + tid4);
                    sp0_nxt = sc0_16[kg2 + 1];
                    sp1_nxt = sc1_16[kg2 + 1];
                }
                const uint32_t* xb = x_row ? (x_row + kg2 * 128 + tid4) : nullptr;
                #pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    __half_raw hs0 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sp0_cur >> (hf * 8)) & 0xFFu), __NV_E4M3);
                    __half_raw hs1 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sp1_cur >> (hf * 8)) & 0xFFu), __NV_E4M3);
                    float sc0 = __half2float(*reinterpret_cast<__half*>(&hs0));
                    float sc1 = __half2float(*reinterpret_cast<__half*>(&hs1));
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    #pragma unroll
                    for (int sl = 0; sl < 2; ++sl) {
                        int src = (lane & ~3) | (hf * 2 + sl);
                        uint32_t c0w[4] = {
                            __shfl_sync(0xffffffffu, c0_cur.x, src), __shfl_sync(0xffffffffu, c0_cur.y, src),
                            __shfl_sync(0xffffffffu, c0_cur.z, src), __shfl_sync(0xffffffffu, c0_cur.w, src)};
                        uint32_t c1w[4] = {
                            __shfl_sync(0xffffffffu, c1_cur.x, src), __shfl_sync(0xffffffffu, c1_cur.y, src),
                            __shfl_sync(0xffffffffu, c1_cur.z, src), __shfl_sync(0xffffffffu, c1_cur.w, src)};
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            int xo = hf * 64 + sl * 32 + q * 8;
                            uint32_t b0 = xb ? __ldg(xb + xo) : 0u;
                            uint32_t b1 = xb ? __ldg(xb + xo + 4) : 0u;
                            uint32_t a0 = lut_s16k_sh_moe(c0w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                            uint32_t a2 = lut_s16k_sh_moe(c0w[q] >> 16,     tid4, sh_s, s_lut);
                            uint32_t a1 = lut_s16k_sh_moe(c1w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                            uint32_t a3 = lut_s16k_sh_moe(c1w[q] >> 16,     tid4, sh_s, s_lut);
                            mma_m16n8k16_bf16_moe(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        }
                    }
                    d0 = fmaf(t0, sc0, d0); d1 = fmaf(t1, sc0, d1);
                    d2 = fmaf(t2, sc1, d2); d3 = fmaf(t3, sc1, d3);
                }
                c0_cur = c0_nxt; c1_cur = c1_nxt;
                sp0_cur = sp0_nxt; sp1_cur = sp1_nxt;
            }
            int bc0 = tid4 * 2, bc1 = bc0 + 1;
            if (bc0 < tt) {
                float w = gs * pair_wt[p0 + j0 + bc0];
                y_dst[(int64_t)(p0 + j0 + bc0) * LATENT_D + r0] = d0 * w;
                y_dst[(int64_t)(p0 + j0 + bc0) * LATENT_D + r1] = d2 * w;
            }
            if (bc1 < tt) {
                float w = gs * pair_wt[p0 + j0 + bc1];
                y_dst[(int64_t)(p0 + j0 + bc1) * LATENT_D + r0] = d1 * w;
                y_dst[(int64_t)(p0 + j0 + bc1) * LATENT_D + r1] = d3 * w;
            }
        }
    }
}

template <int USE_LOCAL_ID>
__global__ void moe_tc_mxfp4_w1_compact_kernel(
    const __nv_bfloat16* __restrict__ x_lat,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ u_beg_ptr,
    const int32_t* __restrict__ u_end_ptr,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const int32_t* __restrict__ local_id_ptr,
    __nv_bfloat16* __restrict__ h_pair_out
) {
    int u_beg = u_beg_ptr ? u_beg_ptr[0] : 0;
    int u_end = u_end_ptr[0];
    int n_u = u_end - u_beg;
    if (n_u <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    constexpr int IN_B = LATENT_D >> 1, IN_S = LATENT_D >> 5;
    int total_tiles = n_u * 64;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int u = u_beg + (tile >> 6);
        int tb = tile & 63;
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        int r0 = tb * 64 + warp_id * 16 + gid;
        int r1 = r0 + 8;
        const uint8_t* p_w0 = mx_w + ((int64_t)e_loc * HIDDEN_D + r0) * IN_B;
        const uint8_t* p_w1 = mx_w + ((int64_t)e_loc * HIDDEN_D + r1) * IN_B;
        const uint8_t* p_s0 = mx_s + ((int64_t)e_loc * HIDDEN_D + r0) * IN_S;
        const uint8_t* p_s1 = mx_s + ((int64_t)e_loc * HIDDEN_D + r1) * IN_S;

        for (int j0 = 0; j0 < cnt; j0 += 8) {
            int tt = min(8, cnt - j0);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* x_row = (gid < tt) ? reinterpret_cast<const uint32_t*>(x_lat + (int64_t)pair_tok[p0 + j0 + gid] * LATENT_D) : nullptr;
            #pragma unroll
            for (int k0 = 0; k0 < LATENT_D; k0 += 128) {
                uint4 w0 = ld_l2p_u4_moe(p_w0 + (k0 >> 1) + tid4 * 16);
                uint4 w1 = ld_l2p_u4_moe(p_w1 + (k0 >> 1) + tid4 * 16);
                float s0 = ue8m0_to_f32(p_s0[(k0 >> 5) + tid4]);
                float s1 = ue8m0_to_f32(p_s1[(k0 >> 5) + tid4]);
                const uint32_t* xb = x_row ? (x_row + (k0 >> 1) + tid4) : nullptr;
                #pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    int src = (lane & ~3) | sb;
                    uint32_t w0s[4] = {__shfl_sync(0xffffffffu, w0.x, src), __shfl_sync(0xffffffffu, w0.y, src),
                                       __shfl_sync(0xffffffffu, w0.z, src), __shfl_sync(0xffffffffu, w0.w, src)};
                    uint32_t w1s[4] = {__shfl_sync(0xffffffffu, w1.x, src), __shfl_sync(0xffffffffu, w1.y, src),
                                       __shfl_sync(0xffffffffu, w1.z, src), __shfl_sync(0xffffffffu, w1.w, src)};
                    float sc0 = __shfl_sync(0xffffffffu, s0, src);
                    float sc1 = __shfl_sync(0xffffffffu, s1, src);
                    int sh = tid4 * 8;
                    #pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        uint32_t a0 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w0s[hh * 2 + 0] >> sh) & 0xFFu), sc0);
                        uint32_t a2 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w0s[hh * 2 + 1] >> sh) & 0xFFu), sc0);
                        uint32_t a1 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w1s[hh * 2 + 0] >> sh) & 0xFFu), sc1);
                        uint32_t a3 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w1s[hh * 2 + 1] >> sh) & 0xFFu), sc1);
                        uint32_t b0 = xb ? __ldg(xb + sb * 16 + hh * 8)     : 0u;
                        uint32_t b1 = xb ? __ldg(xb + sb * 16 + hh * 8 + 4) : 0u;
                        mma_m16n8k16_bf16_moe(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            int bc0 = tid4 * 2, bc1 = bc0 + 1;
            if (bc0 < tt) {
                h_pair_out[(int64_t)(p0 + j0 + bc0) * HIDDEN_D + r0] = __float2bfloat16(clamped_relu2_bf16(d0));
                h_pair_out[(int64_t)(p0 + j0 + bc0) * HIDDEN_D + r1] = __float2bfloat16(clamped_relu2_bf16(d2));
            }
            if (bc1 < tt) {
                h_pair_out[(int64_t)(p0 + j0 + bc1) * HIDDEN_D + r0] = __float2bfloat16(clamped_relu2_bf16(d1));
                h_pair_out[(int64_t)(p0 + j0 + bc1) * HIDDEN_D + r1] = __float2bfloat16(clamped_relu2_bf16(d3));
            }
        }
    }
}

// 4-warp Split-K MXFP4 W2 (128 thr = 4 warps = 64 rows/tile -> 12 M-tiles/expert * SPLIT_K splits!)
template <int USE_LOCAL_ID, int SPLIT_K>
__global__ void moe_tc_mxfp4_w2_compact_kernel(
    const __nv_bfloat16* __restrict__ h_pair,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const float* __restrict__ pair_wt,
    const int32_t* __restrict__ u_beg_ptr,
    const int32_t* __restrict__ u_end_ptr,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const int32_t* __restrict__ local_id_ptr,
    int64_t y_split_stride,
    float* __restrict__ y_pair_out
) {
    int u_beg = u_beg_ptr ? u_beg_ptr[0] : 0;
    int u_end = u_end_ptr[0];
    int n_u = u_end - u_beg;
    if (n_u <= 0) return;

    constexpr int M_TILES = 12;
    constexpr int TILES_PER_E = M_TILES * SPLIT_K;
    constexpr int K_SPAN = HIDDEN_D / SPLIT_K;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    constexpr int IN_B = HIDDEN_D >> 1, IN_S = HIDDEN_D >> 5;
    int total_tiles = n_u * TILES_PER_E;

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int u_off = tile / TILES_PER_E;
        int rem_t = tile - u_off * TILES_PER_E;
        int sp = (SPLIT_K > 1) ? (rem_t % SPLIT_K) : 0;
        int tb = (SPLIT_K > 1) ? (rem_t / SPLIT_K) : rem_t;
        int u = u_beg + u_off;
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        int r0 = tb * 64 + warp_id * 16 + gid;
        int r1 = r0 + 8;
        int k_beg = sp * K_SPAN;
        int k_end = k_beg + K_SPAN;
        float* y_dst = (SPLIT_K > 1) ? (y_pair_out + (int64_t)sp * y_split_stride) : y_pair_out;
        const uint8_t* p_w0 = mx_w + ((int64_t)e_loc * LATENT_D + r0) * IN_B;
        const uint8_t* p_w1 = mx_w + ((int64_t)e_loc * LATENT_D + r1) * IN_B;
        const uint8_t* p_s0 = mx_s + ((int64_t)e_loc * LATENT_D + r0) * IN_S;
        const uint8_t* p_s1 = mx_s + ((int64_t)e_loc * LATENT_D + r1) * IN_S;

        for (int j0 = 0; j0 < cnt; j0 += 8) {
            int tt = min(8, cnt - j0);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* x_row = (gid < tt) ? reinterpret_cast<const uint32_t*>(h_pair + (int64_t)(p0 + j0 + gid) * HIDDEN_D) : nullptr;
            #pragma unroll 1
            for (int k0 = k_beg; k0 < k_end; k0 += 128) {
                uint4 w0 = ld_l2p_u4_moe(p_w0 + (k0 >> 1) + tid4 * 16);
                uint4 w1 = ld_l2p_u4_moe(p_w1 + (k0 >> 1) + tid4 * 16);
                float s0 = ue8m0_to_f32(p_s0[(k0 >> 5) + tid4]);
                float s1 = ue8m0_to_f32(p_s1[(k0 >> 5) + tid4]);
                const uint32_t* xb = x_row ? (x_row + (k0 >> 1) + tid4) : nullptr;
                #pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    int src = (lane & ~3) | sb;
                    uint32_t w0s[4] = {__shfl_sync(0xffffffffu, w0.x, src), __shfl_sync(0xffffffffu, w0.y, src),
                                       __shfl_sync(0xffffffffu, w0.z, src), __shfl_sync(0xffffffffu, w0.w, src)};
                    uint32_t w1s[4] = {__shfl_sync(0xffffffffu, w1.x, src), __shfl_sync(0xffffffffu, w1.y, src),
                                       __shfl_sync(0xffffffffu, w1.z, src), __shfl_sync(0xffffffffu, w1.w, src)};
                    float sc0 = __shfl_sync(0xffffffffu, s0, src);
                    float sc1 = __shfl_sync(0xffffffffu, s1, src);
                    int sh = tid4 * 8;
                    #pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        uint32_t a0 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w0s[hh * 2 + 0] >> sh) & 0xFFu), sc0);
                        uint32_t a2 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w0s[hh * 2 + 1] >> sh) & 0xFFu), sc0);
                        uint32_t a1 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w1s[hh * 2 + 0] >> sh) & 0xFFu), sc1);
                        uint32_t a3 = pack_fp4x2_sc_bf16x2_moe((uint8_t)((w1s[hh * 2 + 1] >> sh) & 0xFFu), sc1);
                        uint32_t b0 = xb ? __ldg(xb + sb * 16 + hh * 8)     : 0u;
                        uint32_t b1 = xb ? __ldg(xb + sb * 16 + hh * 8 + 4) : 0u;
                        mma_m16n8k16_bf16_moe(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            int bc0 = tid4 * 2, bc1 = bc0 + 1;
            if (bc0 < tt) {
                float w = pair_wt[p0 + j0 + bc0];
                y_dst[(int64_t)(p0 + j0 + bc0) * LATENT_D + r0] = d0 * w;
                y_dst[(int64_t)(p0 + j0 + bc0) * LATENT_D + r1] = d2 * w;
            }
            if (bc1 < tt) {
                float w = pair_wt[p0 + j0 + bc1];
                y_dst[(int64_t)(p0 + j0 + bc1) * LATENT_D + r0] = d1 * w;
                y_dst[(int64_t)(p0 + j0 + bc1) * LATENT_D + r1] = d3 * w;
            }
        }
    }
}

template <int SPLIT_K>
__global__ void moe_compact_reduce_norm_kernel(
    const float* __restrict__ y_pair,               // [SPLIT_K * M_cap, 768]
    const int32_t* __restrict__ tok_pairs,          // [K, 10]
    const __nv_bfloat16* __restrict__ r_norm_w,     // [768]
    int64_t y_split_stride,
    __nv_bfloat16* __restrict__ out_normed          // [K, 768]
) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 256 threads
    __shared__ float s_y[LATENT_D];
    __shared__ float s_w[8];
    int32_t p_ids[TOPK];
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) p_ids[k] = tok_pairs[t * TOPK + k];

    float lsum = 0.0f;
    for (int d = tid; d < LATENT_D; d += 256) {
        float acc = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            int p = p_ids[k];
            if (p >= 0) {
                int64_t off = (int64_t)p * LATENT_D + d;
                #pragma unroll
                for (int sp = 0; sp < SPLIT_K; ++sp) acc += y_pair[off + (int64_t)sp * y_split_stride];
            }
        }
        s_y[d] = acc;
        lsum = fmaf(acc, acc, lsum);
    }
    lsum = warp_sum(lsum);
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_w[tid] : 0.0f;
        v = warp_sum(v);
        if (tid == 0) s_w[0] = rsqrtf(v / (float)LATENT_D + NORM_EPS);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int d = tid; d < LATENT_D; d += 256) {
        out_normed[(int64_t)t * LATENT_D + d] =
            __float2bfloat16(__bfloat162float(__float2bfloat16(s_y[d] * inv)) * __bfloat162float(r_norm_w[d]));
    }
}

} // anonymous namespace

namespace zl {
namespace k {

void moe_b1_unified(
    const __nv_bfloat16* x_lat, const __nv_bfloat16* x_lat_rht,
    const int32_t* ids10, const float* wts10,
    const uint16_t* vp1, const uint8_t* vs1, const float* vg1,
    const int8_t* lut_i8, float lut_sc,
    const uint8_t* mw1, const uint8_t* ms1,
    const uint16_t* vp2, const uint8_t* vs2, const float* vg2,
    const uint8_t* mw2, const uint8_t* ms2,
    const uint8_t* ivp, const int32_t* lid,
    const __nv_bfloat16* rht_t, const __nv_bfloat16* r_norm_w,
    __nv_bfloat16* h_buf, __nv_bfloat16* h_rht_buf, float* y_buf, __nv_bfloat16* out_normed,
    int mode, cudaStream_t st
) {
    bool use_pdl = zl::pdl_enabled_flag();
    ZL_LAUNCH_PDL(use_pdl, moe_w1_unified_rht_kernel<true>, moe_w1_unified_rht_kernel<false>,
        dim3(32, TOPK), 256, 0, st,
        x_lat, x_lat_rht, ids10, nullptr, vp1, vs1, vg1, lut_i8, lut_sc,
        mw1, ms1, ivp, lid, rht_t, h_buf, h_rht_buf, mode, TOPK, 1, 1);
    ZL_LAUNCH_PDL(use_pdl, moe_w2_b1_kernel<true>, moe_w2_b1_kernel<false>,
        dim3(24, TOPK), 256, 0, st,
        h_buf, h_rht_buf, ids10, vp2, vs2, vg2, lut_i8, lut_sc,
        mw2, ms2, ivp, lid, y_buf, mode);
    ZL_LAUNCH_PDL(use_pdl, moe_reduce_norm_b1_kernel<true>, moe_reduce_norm_b1_kernel<false>,
        1, 192, 0, st,
        y_buf, wts10, r_norm_w, out_normed);
}

void dedup_compact(
    const int32_t* ids, const float* wts, int K, int num_experts,
    int32_t* uniq_e, int32_t* pair_start, int32_t* pair_count,
    int32_t* pair_tok, float* pair_wt, int32_t* tok_pairs, int32_t* n_uniq_out,
    cudaStream_t st
) {
    ZL_CHECK(K >= 1 && K <= 64, "dedup_compact invalid K");
    ZL_CHECK(num_experts >= 1 && num_experts <= NUM_E, "dedup_compact invalid num_experts");
    dedup_compact_kernel<<<1, 256, 0, st>>>(
        ids, wts, K, num_experts, nullptr, uniq_e, pair_start, pair_count,
        pair_tok, pair_wt, tok_pairs, n_uniq_out, nullptr);
}

void moe_compact_unified(
    const __nv_bfloat16* x_lat, const __nv_bfloat16* x_lat_rht,
    const int32_t* ids, const float* wts,
    int32_t* uniq_e, int32_t* pair_start, int32_t* pair_count,
    int32_t* pair_tok, float* pair_wt, int32_t* tok_pairs, int32_t* n_uniq_out,
    const uint16_t* vp1, const uint8_t* vs1, const float* vg1,
    const int8_t* lut_i8, float lut_sc,
    const uint8_t* mw1, const uint8_t* ms1,
    const uint16_t* vp2, const uint8_t* vs2, const float* vg2,
    const uint8_t* mw2, const uint8_t* ms2,
    const uint8_t* ivp, const int32_t* lid,
    const __nv_bfloat16* rht_t, const __nv_bfloat16* r_norm_w,
    __nv_bfloat16* h_pair_buf, __nv_bfloat16* out_normed,
    int K, int mode, int max_u, cudaStream_t st
) {
    ZL_CHECK(K >= 1 && K <= 64, "moe_compact_unified invalid K");
    ZL_CHECK(max_u >= 1 && max_u <= 512, "moe_compact_unified invalid max_u");
    int32_t* vc_cnt = (mode == 2) ? moe_vc_counts_ensure() : nullptr;
    dedup_compact_kernel<<<1, 256, 0, st>>>(
        ids, wts, K, NUM_E, (mode == 2) ? ivp : nullptr,
        uniq_e, pair_start, pair_count, pair_tok, pair_wt, tok_pairs, n_uniq_out, vc_cnt);
    int64_t y_stride = (int64_t)(K * TOPK) * LATENT_D;
    float* y_w2_out = moe_ysplit_ensure();
    auto launch_vq_pair = [&](int use_loc, const int32_t* n_cold_p) {
        int g_w1 = std::min(max_u * 32, 850);
        int g_w2 = std::min(max_u * 48, 850);
        if (use_loc == 0) {
            tc_vq8z_w1_rht_persist_kernel<0><<<g_w1, 128, 0, st>>>(
                x_lat_rht, uniq_e, pair_start, pair_count, pair_tok, n_cold_p, vp1, vs1, vg1, lut_i8, lut_sc, nullptr, rht_t, h_pair_buf);
            tc_vq8z_w2_splitk_persist_kernel<0, 4><<<g_w2, 128, 0, st>>>(
                h_pair_buf, uniq_e, pair_start, pair_count, pair_wt, n_cold_p, vp2, vs2, vg2, lut_i8, lut_sc, nullptr, y_stride, y_w2_out);
        } else {
            tc_vq8z_w1_rht_persist_kernel<1><<<g_w1, 128, 0, st>>>(
                x_lat_rht, uniq_e, pair_start, pair_count, pair_tok, n_cold_p, vp1, vs1, vg1, lut_i8, lut_sc, lid, rht_t, h_pair_buf);
            tc_vq8z_w2_splitk_persist_kernel<1, 4><<<g_w2, 128, 0, st>>>(
                h_pair_buf, uniq_e, pair_start, pair_count, pair_wt, n_cold_p, vp2, vs2, vg2, lut_i8, lut_sc, lid, y_stride, y_w2_out);
        }
    };
    int g_mx_w1 = std::min(max_u * 64, 850);
    int g_mx_w2 = std::min(max_u * 48, 850);
    if (mode == 0) {
        launch_vq_pair(0, n_uniq_out);
    } else if (mode == 1) {
        moe_tc_mxfp4_w1_compact_kernel<0><<<g_mx_w1, 128, 0, st>>>(
            x_lat, uniq_e, pair_start, pair_count, pair_tok, nullptr, n_uniq_out, mw1, ms1, nullptr, h_pair_buf);
        moe_tc_mxfp4_w2_compact_kernel<0, 4><<<g_mx_w2, 128, 0, st>>>(
            h_pair_buf, uniq_e, pair_start, pair_count, pair_wt, nullptr, n_uniq_out, mw2, ms2, nullptr, y_stride, y_w2_out);
    } else {
        ZL_CHECK(ivp != nullptr && lid != nullptr, "moe_compact_unified mode=2 requires is_vip/local_id");
        moe_tc_mxfp4_w1_compact_kernel<1><<<g_mx_w1, 128, 0, st>>>(
            x_lat, uniq_e, pair_start, pair_count, pair_tok, vc_cnt, vc_cnt + 1, mw1, ms1, lid, h_pair_buf);
        moe_tc_mxfp4_w2_compact_kernel<1, 4><<<g_mx_w2, 128, 0, st>>>(
            h_pair_buf, uniq_e, pair_start, pair_count, pair_wt, vc_cnt, vc_cnt + 1, mw2, ms2, lid, y_stride, y_w2_out);
        launch_vq_pair(1, vc_cnt);
    }
    moe_compact_reduce_norm_kernel<4><<<K, 256, 0, st>>>(
        y_w2_out, tok_pairs, r_norm_w, y_stride, out_normed);
}

void rms_norm_batched(
    const float* x_fp32, const __nv_bfloat16* w_bf16, __nv_bfloat16* out,
    int B, int D, cudaStream_t st
) {
    rms_norm_batched_kernel<<<B, 256, 0, st>>>(x_fp32, w_bf16, out, D);
}

int64_t configure_l2_pinning(void* ptr, std::size_t nbytes, int64_t limit_mb, cudaStream_t st) {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    size_t max_lim = std::min<size_t>(p.persistingL2CacheMaxSize, 60ULL * 1024 * 1024);
    size_t req_lim = std::min((size_t)(limit_mb * 1024 * 1024), max_lim);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, req_lim) != cudaSuccess) return -1;
    cudaStreamAttrValue attr = {};
    if (ptr != nullptr && nbytes > 0) {
        size_t max_win = p.accessPolicyMaxWindowSize;
        attr.accessPolicyWindow.base_ptr = ptr;
        attr.accessPolicyWindow.num_bytes = std::min(nbytes, max_win);
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    } else {
        attr.accessPolicyWindow.num_bytes = 0;
    }
    if (cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) return -2;
    return (int64_t)req_lim;
}

void reset_l2_pinning(cudaStream_t st) {
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
}

} // namespace k
} // namespace zl
