// A06.2 — Bare-Metal sm_120a Speculative Chain/Tree Verification & Exact FP32 GDP Rollback
// Strictly sm_120a (NO tcgen05/TMEM), zero --use_fast_math (IEEE-exact FP32 GDP recurrence!).
//
// Exports:
//   - gdp_tree_step_sm120: single-layer K-node chain/tree GDP step (never mutates live slot!),
//     saves raw (q,k,v,dec,beta) trace for exact O(m) commit replay.
//   - gdp_commit_replay_sm120: replays accepted path accept_idx[0..n_accept-1] across ALL 32 GDP
//     layers in parallel (768 CTAs in ONE kernel launch, supports src_slot == dst_slot or backup->dst!).
//   - dsa_tree_verify_fp8_sm120: exact FP8 prefix+candidate tree MQA verify (LSE merge, zero prefix mutation).
//   - dsa_tree_verify_zl2_sm120: exact ZL2 (HotFP8 + Rotated ZL2 + CandFP8) 3-way LSE merge verify.

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

constexpr int Q_DIM = 3072;
constexpr int K_DIM = 9216;
constexpr int V_DIM_TOT = 4608;
constexpr int CONV_DIM = Q_DIM + K_DIM + V_DIM_TOT; // 16896
constexpr int V_HEADS = 24;
constexpr int QK_D = 128;
constexpr int V_D = 64;
constexpr int HH = 3;
constexpr int O_DIM = 1536;
constexpr int DB_DIM = V_HEADS + V_HEADS * HH; // 24 + 72 = 96
constexpr float QK_EPS = 1e-6f;
constexpr float O_EPS = 1e-5f;
constexpr float INV_SQRT_128 = 0.08838834764831845f;

constexpr int DSA_Q_HEADS = 16;
constexpr int DSA_D = 256;
constexpr int IDX_D = 128;
constexpr int HOT_PAGES = 4;
constexpr int PAGE_TOK = 64;
constexpr int TREE_SPLIT_K = 16;
constexpr int TREE_MAX_K = 64;
constexpr int TREE_MAX_BRANCH_K = 32;
constexpr int QK_CONV_DIM = Q_DIM + K_DIM; // 12288

__device__ __forceinline__ float warp_max_sv(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float silu_sv(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum_sv(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float ue8m0_up_scale_sv(float amax) {
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// ---------------------------------------------------------------------------
// 1. GDP Single-Layer Split-V Chain/Tree Step (IEEE-exact FP32, zero live-slot mutation!)
//    Grid: (24, V_SPLITS) — Block: 128 threads (4 warps).
//    V_SPLITS=4 -> 96 CTAs, h_reg[4][4] (16 regs/thr!); V_SPLITS=8 -> 192 CTAs, h_reg[2][4] (8 regs/thr!).
//    Zero cross-CTA sync inside j loop; fused gdp_o_rmsnorm_kernel runs once after all K steps!
// ---------------------------------------------------------------------------
float* gdp_og_scratch_ensure() {
    static float* g_og = nullptr;
    if (g_og == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_og));
        cudaError_t e = cudaMalloc(&g_og, (size_t)TREE_MAX_K * O_DIM * sizeof(float));
        ZL_CHECK((e == cudaSuccess), "gdp_og_scratch_ensure cudaMalloc failed: ");
    }
    return g_og;
}

__nv_bfloat16* gdp_tree_cqk_ensure() {
    static __nv_bfloat16* g_cqk = nullptr;
    if (g_cqk == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_cqk));
        cudaError_t e = cudaMalloc(&g_cqk, (size_t)8 * TREE_MAX_BRANCH_K * QK_CONV_DIM * 3 * sizeof(__nv_bfloat16));
        ZL_CHECK((e == cudaSuccess), "gdp_tree_cqk_ensure cudaMalloc failed: ");
    }
    return g_cqk;
}

template <int V_SPLITS>
__global__ void gdp_tree_step_splitv_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,        // [K, 3072]
    const __nv_bfloat16* __restrict__ k_ptr,        // [K, 9216]
    const __nv_bfloat16* __restrict__ v_ptr,        // [K, 4608]
    const __nv_bfloat16* __restrict__ dec_ptr,      // [K, 24]
    const __nv_bfloat16* __restrict__ beta_ptr,     // [K, 72]
    const __nv_bfloat16* __restrict__ gate_ptr,     // [K, 1536]
    const __nv_bfloat16* __restrict__ conv_pool,    // [max_slots, num_gdp, 16896, 3] (READ-ONLY!)
    const float* __restrict__ ssm_pool,             // [max_slots, num_gdp, 24, 64, 128] (READ-ONLY!)
    const int32_t* __restrict__ slot_ptr,           // [1] GPU int32
    const __nv_bfloat16* __restrict__ conv_w,       // [16896, 4]
    const float* __restrict__ a_log,                // [24]
    const float* __restrict__ dt_bias,              // [24]
    const int32_t* __restrict__ parent_idx,         // [K] (-1 = read live slot, else parent < j)
    const int32_t* __restrict__ store_mask_ptr,     // [1] GPU int32 (bit j set => save tree_conv/ssm[j])
    __nv_bfloat16* __restrict__ tree_conv,          // [K_tree_max, 16896, 3] (nullable if is_chain)
    float* __restrict__ tree_ssm,                   // [K_tree_max, 24, 64, 128] (nullable if is_chain)
    __nv_bfloat16* __restrict__ tree_conv_qk,       // [V_SPLITS, TREE_MAX_BRANCH_K, 12288, 3] (nullable if is_chain)
    __nv_bfloat16* __restrict__ trace_qkv,          // [num_gdp, K_max, 16896]
    __nv_bfloat16* __restrict__ trace_db,           // [num_gdp, K_max, 96]
    float* __restrict__ og_f32,                     // [K, 1536] fp32 gated output pre-RMSNorm
    int gdp_li, int num_gdp, int K, int K_max, int is_chain
) {
    constexpr int VR_CTA = V_D / V_SPLITS;
    constexpr int VR_WARP = VR_CTA / 4;

    int slot = slot_ptr[0];
    uint32_t store_mask = (uint32_t)store_mask_ptr[0];
    int ih = blockIdx.x;    // 0..23
    int vs = blockIdx.y;    // 0..V_SPLITS-1
    int v_base = vs * VR_CTA;
    int tid = threadIdx.x;  // 128 threads = 4 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k0 = lane * 4;

    const __nv_bfloat16* c_slot = conv_pool + (((int64_t)slot * num_gdp + gdp_li) * CONV_DIM) * 3;
    const float* s_slot = ssm_pool + ((((int64_t)slot * num_gdp + gdp_li) * V_HEADS + ih) * V_D) * QK_D;
    __nv_bfloat16* tr_qkv_l = trace_qkv + ((int64_t)gdp_li * K_max) * CONV_DIM;
    __nv_bfloat16* tr_db_l = trace_db + ((int64_t)gdp_li * K_max) * DB_DIM;

    float a_l = expf(a_log[ih]);
    float dt_b = dt_bias[ih];

    // 1-warp-per-vector conv+norm register state: warp 0 owns q (4 elems/lane) + cv (lane<VR_CTA);
    // warps 1..3 own k[0..2] (4 elems/lane). Cuts conv regs 4x & barriers 10 -> 2 per token!
    __nv_bfloat16 c_qk[4][3];
    __nv_bfloat16 cv[HH][3];
    float h_reg[VR_WARP][4];
    int cur_node = -99;
    int qk_c_base = (warp_id == 0)
        ? (ih * QK_D + k0)
        : (Q_DIM + ih * (HH * QK_D) + (warp_id - 1) * QK_D + k0);

    __shared__ float s_q[QK_D];
    __shared__ float s_k[HH][QK_D];
    __shared__ float s_v[HH][VR_CTA];

    auto load_state_from = [&](int p_idx) {
        const __nv_bfloat16* cp = (p_idx < 0) ? c_slot : (tree_conv + ((int64_t)p_idx * CONV_DIM) * 3);
        const __nv_bfloat16* cqk_p = (p_idx < 0)
            ? c_slot
            : (tree_conv_qk + (((int64_t)vs * TREE_MAX_BRANCH_K + p_idx) * QK_CONV_DIM) * 3);
        const float* sp = (p_idx < 0) ? s_slot : (tree_ssm + (((int64_t)p_idx * V_HEADS + ih) * V_D) * QK_D);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = qk_c_base + c;
            c_qk[c][0] = cqk_p[idx * 3 + 0]; c_qk[c][1] = cqk_p[idx * 3 + 1]; c_qk[c][2] = cqk_p[idx * 3 + 2];
        }
        if (warp_id == 0 && lane < VR_CTA) {
            #pragma unroll
            for (int m = 0; m < HH; ++m) {
                int voff = Q_DIM + K_DIM + ih * (HH * V_D) + m * V_D + (v_base + lane);
                cv[m][0] = cp[voff * 3 + 0]; cv[m][1] = cp[voff * 3 + 1]; cv[m][2] = cp[voff * 3 + 2];
            }
        }
        #pragma unroll
        for (int r = 0; r < VR_WARP; ++r) {
            int vr = v_base + warp_id * VR_WARP + r;
            float4 s4 = *reinterpret_cast<const float4*>(sp + vr * QK_D + k0);
            h_reg[r][0] = s4.x; h_reg[r][1] = s4.y; h_reg[r][2] = s4.z; h_reg[r][3] = s4.w;
        }
    };

    auto save_state_to = [&](int j) {
        __nv_bfloat16* cp = tree_conv + ((int64_t)j * CONV_DIM) * 3;
        __nv_bfloat16* cqk_p = tree_conv_qk + (((int64_t)vs * TREE_MAX_BRANCH_K + j) * QK_CONV_DIM) * 3;
        float* sp = tree_ssm + (((int64_t)j * V_HEADS + ih) * V_D) * QK_D;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = qk_c_base + c;
            cqk_p[idx * 3 + 0] = c_qk[c][0]; cqk_p[idx * 3 + 1] = c_qk[c][1]; cqk_p[idx * 3 + 2] = c_qk[c][2];
        }
        if (warp_id == 0 && lane < VR_CTA) {
            #pragma unroll
            for (int m = 0; m < HH; ++m) {
                int voff = Q_DIM + K_DIM + ih * (HH * V_D) + m * V_D + (v_base + lane);
                cp[voff * 3 + 0] = cv[m][0]; cp[voff * 3 + 1] = cv[m][1]; cp[voff * 3 + 2] = cv[m][2];
            }
        }
        #pragma unroll
        for (int r = 0; r < VR_WARP; ++r) {
            int vr = v_base + warp_id * VR_WARP + r;
            *reinterpret_cast<float4*>(sp + vr * QK_D + k0) = make_float4(h_reg[r][0], h_reg[r][1], h_reg[r][2], h_reg[r][3]);
        }
    };

    for (int j = 0; j < K; ++j) {
        int par = is_chain ? (j - 1) : parent_idx[j];
        if (par != cur_node) {
            load_state_from(par);
        }

        // Save raw (q,k,v,dec,beta) trace for exact commit replay (q,k,dec,beta strictly from vs==0!).
        __nv_bfloat16* tq = tr_qkv_l + (int64_t)j * CONV_DIM;
        __nv_bfloat16* tdb = tr_db_l + (int64_t)j * DB_DIM;

        auto conv_reg = [&](int c_idx, __nv_bfloat16* cs, __nv_bfloat16 xn_b) -> float {
            const __nv_bfloat16* cw = conv_w + c_idx * 4;
            float s0 = __bfloat162float(cs[0]), s1 = __bfloat162float(cs[1]), s2 = __bfloat162float(cs[2]);
            float xn = __bfloat162float(xn_b);
            float acc = fmaf(s0, __bfloat162float(cw[0]),
                        fmaf(s1, __bfloat162float(cw[1]),
                        fmaf(s2, __bfloat162float(cw[2]),
                             xn * __bfloat162float(cw[3]))));
            cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = xn_b;
            return __bfloat162float(__float2bfloat16(silu_sv(acc)));
        };

        // 1-warp-per-vector conv + RMSNorm with ZERO __syncthreads()!
        float vals[4];
        float ss = 0.0f;
        const __nv_bfloat16* qk_src = (warp_id == 0)
            ? (q_ptr + (int64_t)j * Q_DIM + ih * QK_D + k0)
            : (k_ptr + (int64_t)j * K_DIM + ih * (HH * QK_D) + (warp_id - 1) * QK_D + k0);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            __nv_bfloat16 xb = qk_src[c];
            if (vs == 0) tq[qk_c_base + c] = xb;
            float cv_val = conv_reg(qk_c_base + c, c_qk[c], xb);
            vals[c] = cv_val;
            ss = fmaf(cv_val, cv_val, ss);
        }
        ss = warp_sum_sv(ss);
        float inv = rsqrtf(ss + QK_EPS);
        if (warp_id == 0) inv *= INV_SQRT_128;
        float* qk_dst = (warp_id == 0) ? (s_q + k0) : (s_k[warp_id - 1] + k0);
        *reinterpret_cast<float4*>(qk_dst) = make_float4(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);

        if (warp_id == 0 && lane < VR_CTA) {
            #pragma unroll
            for (int m = 0; m < HH; ++m) {
                int off = ih * (HH * V_D) + m * V_D + (v_base + lane);
                __nv_bfloat16 vb = v_ptr[(int64_t)j * V_DIM_TOT + off];
                tq[Q_DIM + K_DIM + off] = vb;
                s_v[m][lane] = conv_reg(Q_DIM + K_DIM + off, cv[m], vb);
            }
        }
        __nv_bfloat16 db = dec_ptr[(int64_t)j * V_HEADS + ih];
        if (vs == 0 && warp_id == 0) {
            if (lane == 0) tdb[ih] = db;
            if (lane < HH) tdb[V_HEADS + ih * HH + lane] = beta_ptr[(int64_t)j * (V_HEADS * HH) + ih * HH + lane];
        }
        __syncthreads();

        float x_d = __bfloat162float(db) + dt_b;
        float sp = (x_d <= 20.0f) ? logf(1.0f + expf(x_d)) : x_d;
        float dec = expf(-a_l * sp);
        #pragma unroll
        for (int r = 0; r < VR_WARP; ++r) {
            h_reg[r][0] *= dec; h_reg[r][1] *= dec; h_reg[r][2] *= dec; h_reg[r][3] *= dec;
        }
        #pragma unroll
        for (int m = 0; m < HH; ++m) {
            float kv0 = s_k[m][k0 + 0], kv1 = s_k[m][k0 + 1], kv2 = s_k[m][k0 + 2], kv3 = s_k[m][k0 + 3];
            float bt = 1.0f / (1.0f + expf(-__bfloat162float(beta_ptr[(int64_t)j * (V_HEADS * HH) + ih * HH + m])));
            #pragma unroll
            for (int r = 0; r < VR_WARP; ++r) {
                int vr_loc = warp_id * VR_WARP + r;
                float proj = fmaf(h_reg[r][0], kv0, fmaf(h_reg[r][1], kv1, fmaf(h_reg[r][2], kv2, h_reg[r][3] * kv3)));
                proj = warp_sum_sv(proj);
                float delta = (s_v[m][vr_loc] - proj) * bt;
                h_reg[r][0] = fmaf(delta, kv0, h_reg[r][0]);
                h_reg[r][1] = fmaf(delta, kv1, h_reg[r][1]);
                h_reg[r][2] = fmaf(delta, kv2, h_reg[r][2]);
                h_reg[r][3] = fmaf(delta, kv3, h_reg[r][3]);
            }
        }
        if (!is_chain && tree_conv != nullptr && tree_ssm != nullptr && tree_conv_qk != nullptr && ((store_mask >> j) & 1u)) {
            save_state_to(j);
        }
        cur_node = j;

        float qv0 = s_q[k0 + 0], qv1 = s_q[k0 + 1], qv2 = s_q[k0 + 2], qv3 = s_q[k0 + 3];
        #pragma unroll
        for (int r = 0; r < VR_WARP; ++r) {
            int vr = v_base + warp_id * VR_WARP + r;
            float ov = fmaf(h_reg[r][0], qv0, fmaf(h_reg[r][1], qv1, fmaf(h_reg[r][2], qv2, h_reg[r][3] * qv3)));
            ov = warp_sum_sv(ov);
            if (lane == 0) {
                float g_val = __bfloat162float(gate_ptr[(int64_t)j * O_DIM + ih * V_D + vr]);
                og_f32[(int64_t)j * O_DIM + ih * V_D + vr] = ov * silu_sv(g_val);
            }
        }
        if (j + 1 < K) __syncthreads();
    }
}

__global__ void gdp_o_rmsnorm_kernel(
    const float* __restrict__ og_f32,               // [K, 1536]
    const __nv_bfloat16* __restrict__ o_norm,       // [1536]
    __nv_bfloat16* __restrict__ o_out               // [K, 1536]
) {
    int ih = blockIdx.x; // 0..23
    int j = blockIdx.y;  // 0..K-1
    int tid = threadIdx.x; // 0..63 (2 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_w[2];
    int off = ih * V_D + tid;
    float og = og_f32[(int64_t)j * O_DIM + off];
    float s = warp_sum_sv(og * og);
    if (lane == 0) s_w[warp_id] = s;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1]) / (float)V_D + O_EPS);
    float nw = __bfloat162float(o_norm[off]);
    o_out[(int64_t)j * O_DIM + off] = __float2bfloat16(og * inv * nw);
}

// ---------------------------------------------------------------------------
// 2. Parallel 32-Layer Exact FP32 GDP Commit Replay (768 CTAs in ONE launch!)
//    Reads initial state from src_slot (backup/live), replays accept_idx[0..n_accept-1]
//    in exact order, writes final state to dst_slot. Safe when src_slot == dst_slot!
// ---------------------------------------------------------------------------
__global__ void gdp_commit_replay_kernel(
    const __nv_bfloat16* __restrict__ trace_qkv,    // [num_gdp, K_max, 16896]
    const __nv_bfloat16* __restrict__ trace_db,     // [num_gdp, K_max, 96]
    const __nv_bfloat16* __restrict__ conv_w_all,   // [num_gdp, 16896, 4]
    const float* __restrict__ a_log_all,            // [num_gdp, 24]
    const float* __restrict__ dt_bias_all,          // [num_gdp, 24]
    const int32_t* __restrict__ accept_idx,         // [n_accept]
    int n_accept,
    __nv_bfloat16* __restrict__ conv_pool,          // [max_slots, num_gdp, 16896, 3]
    float* __restrict__ ssm_pool,                   // [max_slots, num_gdp, 24, 64, 128]
    int src_slot, int dst_slot, int num_gdp, int K_max
) {
    int ih = blockIdx.x;     // 0..23
    int gdp_li = blockIdx.y; // 0..31
    int tid = threadIdx.x;   // 128
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int k0 = lane * 4;

    const __nv_bfloat16* c_src = conv_pool + (((int64_t)src_slot * num_gdp + gdp_li) * CONV_DIM) * 3;
    __nv_bfloat16* c_dst = conv_pool + (((int64_t)dst_slot * num_gdp + gdp_li) * CONV_DIM) * 3;
    const float* s_src = ssm_pool + ((((int64_t)src_slot * num_gdp + gdp_li) * V_HEADS + ih) * V_D) * QK_D;
    float* s_dst = ssm_pool + ((((int64_t)dst_slot * num_gdp + gdp_li) * V_HEADS + ih) * V_D) * QK_D;
    const __nv_bfloat16* cw_l = conv_w_all + ((int64_t)gdp_li * CONV_DIM) * 4;
    const __nv_bfloat16* tr_qkv_l = trace_qkv + ((int64_t)gdp_li * K_max) * CONV_DIM;
    const __nv_bfloat16* tr_db_l = trace_db + ((int64_t)gdp_li * K_max) * DB_DIM;

    float a_l = expf(a_log_all[gdp_li * V_HEADS + ih]);
    float dt_b = dt_bias_all[gdp_li * V_HEADS + ih];

    // 1-warp-per-vector register conv+norm matching gdp_tree_step_splitv_kernel (2 barriers/tok, IEEE bit-exact!)
    __nv_bfloat16 c_qk[4][3];
    __nv_bfloat16 cv[HH][2][3];
    int qk_c_base = (warp_id == 0)
        ? (ih * QK_D + k0)
        : (Q_DIM + ih * (HH * QK_D) + (warp_id - 1) * QK_D + k0);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = qk_c_base + c;
        c_qk[c][0] = c_src[idx * 3 + 0]; c_qk[c][1] = c_src[idx * 3 + 1]; c_qk[c][2] = c_src[idx * 3 + 2];
    }
    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < HH; ++m) {
            int voff0 = Q_DIM + K_DIM + ih * (HH * V_D) + m * V_D + lane;
            int voff1 = voff0 + 32;
            cv[m][0][0] = c_src[voff0 * 3 + 0]; cv[m][0][1] = c_src[voff0 * 3 + 1]; cv[m][0][2] = c_src[voff0 * 3 + 2];
            cv[m][1][0] = c_src[voff1 * 3 + 0]; cv[m][1][1] = c_src[voff1 * 3 + 1]; cv[m][1][2] = c_src[voff1 * 3 + 2];
        }
    }
    float h_reg[16][4];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int vr = warp_id * 16 + r;
        float4 s4 = *reinterpret_cast<const float4*>(s_src + vr * QK_D + k0);
        h_reg[r][0] = s4.x; h_reg[r][1] = s4.y; h_reg[r][2] = s4.z; h_reg[r][3] = s4.w;
    }

    __shared__ float s_k[HH][QK_D];
    __shared__ float s_v[HH][V_D];

    for (int t = 0; t < n_accept; ++t) {
        int j = accept_idx[t];
        const __nv_bfloat16* tq = tr_qkv_l + (int64_t)j * CONV_DIM;
        const __nv_bfloat16* tdb = tr_db_l + (int64_t)j * DB_DIM;

        auto conv_reg = [&](int c_idx, __nv_bfloat16* cs, __nv_bfloat16 xn_b) -> float {
            const __nv_bfloat16* cw = cw_l + c_idx * 4;
            float s0 = __bfloat162float(cs[0]), s1 = __bfloat162float(cs[1]), s2 = __bfloat162float(cs[2]);
            float xn = __bfloat162float(xn_b);
            float acc = fmaf(s0, __bfloat162float(cw[0]),
                        fmaf(s1, __bfloat162float(cw[1]),
                        fmaf(s2, __bfloat162float(cw[2]),
                             xn * __bfloat162float(cw[3]))));
            cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = xn_b;
            return __bfloat162float(__float2bfloat16(silu_sv(acc)));
        };

        if (warp_id == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                c_qk[c][0] = c_qk[c][1];
                c_qk[c][1] = c_qk[c][2];
                c_qk[c][2] = tq[qk_c_base + c];
            }
            #pragma unroll
            for (int m = 0; m < HH; ++m) {
                int voff0 = Q_DIM + K_DIM + ih * (HH * V_D) + m * V_D + lane;
                int voff1 = voff0 + 32;
                s_v[m][lane]      = conv_reg(voff0, cv[m][0], tq[voff0]);
                s_v[m][lane + 32] = conv_reg(voff1, cv[m][1], tq[voff1]);
            }
        } else {
            float vals[4];
            float ss = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float cv_val = conv_reg(qk_c_base + c, c_qk[c], tq[qk_c_base + c]);
                vals[c] = cv_val;
                ss = fmaf(cv_val, cv_val, ss);
            }
            ss = warp_sum_sv(ss);
            float inv = rsqrtf(ss + QK_EPS);
            *reinterpret_cast<float4*>(s_k[warp_id - 1] + k0) =
                make_float4(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
        }
        __syncthreads();

        float x_d = __bfloat162float(tdb[ih]) + dt_b;
        float sp = (x_d <= 20.0f) ? logf(1.0f + expf(x_d)) : x_d;
        float dec = expf(-a_l * sp);
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            h_reg[r][0] *= dec; h_reg[r][1] *= dec; h_reg[r][2] *= dec; h_reg[r][3] *= dec;
        }
        #pragma unroll
        for (int m = 0; m < HH; ++m) {
            float kv0 = s_k[m][k0 + 0], kv1 = s_k[m][k0 + 1], kv2 = s_k[m][k0 + 2], kv3 = s_k[m][k0 + 3];
            float bt = 1.0f / (1.0f + expf(-__bfloat162float(tdb[V_HEADS + ih * HH + m])));
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                int vr = warp_id * 16 + r;
                float proj = fmaf(h_reg[r][0], kv0, fmaf(h_reg[r][1], kv1, fmaf(h_reg[r][2], kv2, h_reg[r][3] * kv3)));
                proj = warp_sum_sv(proj);
                float delta = (s_v[m][vr] - proj) * bt;
                h_reg[r][0] = fmaf(delta, kv0, h_reg[r][0]);
                h_reg[r][1] = fmaf(delta, kv1, h_reg[r][1]);
                h_reg[r][2] = fmaf(delta, kv2, h_reg[r][2]);
                h_reg[r][3] = fmaf(delta, kv3, h_reg[r][3]);
            }
        }
        if (t + 1 < n_accept) __syncthreads();
    }

    // Write final state ONCE to dst_slot!
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = qk_c_base + c;
        c_dst[idx * 3 + 0] = c_qk[c][0]; c_dst[idx * 3 + 1] = c_qk[c][1]; c_dst[idx * 3 + 2] = c_qk[c][2];
    }
    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < HH; ++m) {
            int voff0 = Q_DIM + K_DIM + ih * (HH * V_D) + m * V_D + lane;
            int voff1 = voff0 + 32;
            c_dst[voff0 * 3 + 0] = cv[m][0][0]; c_dst[voff0 * 3 + 1] = cv[m][0][1]; c_dst[voff0 * 3 + 2] = cv[m][0][2];
            c_dst[voff1 * 3 + 0] = cv[m][1][0]; c_dst[voff1 * 3 + 1] = cv[m][1][1]; c_dst[voff1 * 3 + 2] = cv[m][1][2];
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int vr = warp_id * 16 + r;
        *reinterpret_cast<float4*>(s_dst + vr * QK_D + k0) = make_float4(h_reg[r][0], h_reg[r][1], h_reg[r][2], h_reg[r][3]);
    }
}

// ---------------------------------------------------------------------------
// 3. Exact Tree Candidate Quantization (matches FP8 ue8m0_up_scale or ZL2 HotFP8 /448!)
//    + Exact Split-K Prefix + Candidate Ancestor-Masked LSE Merge (FP8 & ZL2)!
// ---------------------------------------------------------------------------
void tree_mqa_scratch_ensure(float** po, float** pm, float** pl, float** co, float** cm, float** cl) {
    static float *g_po = nullptr, *g_pm = nullptr, *g_pl = nullptr;
    static float *g_co = nullptr, *g_cm = nullptr, *g_cl = nullptr;
    if (g_po == nullptr) {
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_po));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_pm));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_pl));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_co));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_cm));
        zl::register_scratch_ptr(reinterpret_cast<void**>(&g_cl));
        cudaError_t e = cudaSuccess;
        e = cudaMalloc(&g_po, (size_t)TREE_MAX_K * TREE_SPLIT_K * DSA_Q_HEADS * DSA_D * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&g_pm, (size_t)TREE_MAX_K * TREE_SPLIT_K * DSA_Q_HEADS * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&g_pl, (size_t)TREE_MAX_K * TREE_SPLIT_K * DSA_Q_HEADS * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&g_co, (size_t)TREE_MAX_K * DSA_Q_HEADS * DSA_D * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&g_cm, (size_t)TREE_MAX_K * DSA_Q_HEADS * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc(&g_cl, (size_t)TREE_MAX_K * DSA_Q_HEADS * sizeof(float));
        ZL_CHECK((e == cudaSuccess), "tree_mqa_scratch_ensure cudaMalloc failed: ");
    }
    *po = g_po; *pm = g_pm; *pl = g_pl; *co = g_co; *cm = g_cm; *cl = g_cl;
}

__global__ void tree_quant_cand_kv_kernel(
    const __nv_bfloat16* __restrict__ k_in,     // [K, 256]
    const __nv_bfloat16* __restrict__ v_in,     // [K, 256]
    uint8_t* __restrict__ ck_f8,                // [K, 256]
    float* __restrict__ ck_s,                   // [K, 2]
    uint8_t* __restrict__ cv_f8,                // [K, 256]
    float* __restrict__ cv_s,                   // [K, 2]
    int is_zl2_hot
) {
    int j = blockIdx.x;
    int tid = threadIdx.x; // 128
    int warp_id = tid >> 5, lane = tid & 31;
    __shared__ float s_wm[4];
    auto q128 = [&](const __nv_bfloat16* src, uint8_t* dst) -> float {
        float x = __bfloat162float(src[tid]);
        float am = fabsf(x);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) s_wm[warp_id] = am;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
        float sb = is_zl2_hot ? (fmaxf(amax, 1e-8f) * (1.0f / 448.0f)) : ue8m0_up_scale_sv(amax);
        float inv = (sb == 0.0f) ? 0.0f : (1.0f / sb);
        float qv = fminf(fmaxf(x * inv, -448.0f), 448.0f);
        dst[tid] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        __syncthreads();
        return sb;
    };
    float ks0 = q128(k_in + (int64_t)j * DSA_D + 0,   ck_f8 + (int64_t)j * DSA_D + 0);
    float ks1 = q128(k_in + (int64_t)j * DSA_D + 128, ck_f8 + (int64_t)j * DSA_D + 128);
    float vs0 = q128(v_in + (int64_t)j * DSA_D + 0,   cv_f8 + (int64_t)j * DSA_D + 0);
    float vs1 = q128(v_in + (int64_t)j * DSA_D + 128, cv_f8 + (int64_t)j * DSA_D + 128);
    if (tid == 0) {
        ck_s[j * 2 + 0] = ks0; ck_s[j * 2 + 1] = ks1;
        cv_s[j * 2 + 0] = vs0; cv_s[j * 2 + 1] = vs1;
    }
}

__global__ void tree_cand_attn_fp8_lse_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,    // [K, 16, 256]
    const uint8_t* __restrict__ ck_f8,          // [K, 256]
    const float* __restrict__ ck_s,             // [K, 2]
    const uint8_t* __restrict__ cv_f8,          // [K, 256]
    const float* __restrict__ cv_s,             // [K, 2]
    const uint32_t* __restrict__ anc_mask,      // [K]
    float* __restrict__ o_cand,                 // [K, 16, 256] unnorm numerator
    float* __restrict__ m_cand,                 // [K, 16]
    float* __restrict__ l_cand,                 // [K, 16]
    int K, float sm_scale_log2, int is_chain
) {
    int j = blockIdx.x;
    int tid = threadIdx.x; // 256 = 8 warps (2 Q-heads/warp)
    int warp_id = tid >> 5, lane = tid & 31, d0 = lane * 8;
    int h0 = warp_id * 2, h1 = h0 + 1;
    uint32_t mask = is_chain ? 0u : anc_mask[j];
    int c_lim = is_chain ? (j + 1) : K;

    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_ptr + ((int64_t)j * DSA_Q_HEADS + h0) * DSA_D + d0;
    const __nv_bfloat16* qp1 = qp0 + DSA_D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }

    float em0 = -1e30f, es0 = 0.0f, a0[8] = {};
    float em1 = -1e30f, es1 = 0.0f, a1[8] = {};
    int sc_idx = lane >> 4;
    for (int c = 0; c < c_lim; ++c) {
        if (!is_chain && !((mask >> c) & 1u)) continue;
        float ksc = ck_s[c * 2 + sc_idx], vsc = cv_s[c * 2 + sc_idx];
        uint2 k8 = *reinterpret_cast<const uint2*>(ck_f8 + (int64_t)c * DSA_D + d0);
        uint2 v8 = *reinterpret_cast<const uint2*>(cv_f8 + (int64_t)c * DSA_D + d0);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k8);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
        float kv[8], vv[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[p*2] | (kb[p*2+1]<<8)), __NV_E4M3);
            __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[p*2] | (vb[p*2+1]<<8)), __NV_E4M3);
            float2 kf = __half22float2(*reinterpret_cast<__half2*>(&kh));
            float2 vf = __half22float2(*reinterpret_cast<__half2*>(&vh));
            kv[p*2] = kf.x * ksc; kv[p*2+1] = kf.y * ksc;
            vv[p*2] = vf.x * vsc; vv[p*2+1] = vf.y * vsc;
        }
        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dot0 = fmaf(q0[i], kv[i], dot0); dot1 = fmaf(q1[i], kv[i], dot1); }
        dot0 = warp_sum_sv(dot0) * sm_scale_log2;
        dot1 = warp_sum_sv(dot1) * sm_scale_log2;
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
    int64_t mb = (int64_t)j * DSA_Q_HEADS;
    if (lane == 0) {
        m_cand[mb + h0] = em0; l_cand[mb + h0] = es0;
        m_cand[mb + h1] = em1; l_cand[mb + h1] = es1;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        o_cand[(mb + h0) * DSA_D + d0 + i] = a0[i];
        o_cand[(mb + h1) * DSA_D + d0 + i] = a1[i];
    }
}

__global__ void tree_fp8_pfx_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,    // [K, 16, 256]
    const uint8_t* __restrict__ kf8_pool,       // [max_pages, 64, 256]
    const float* __restrict__ ks_pool,          // [max_pages, 64, 2]
    const uint8_t* __restrict__ vf8_pool,       // [max_pages, 64, 256]
    const float* __restrict__ vs_pool,          // [max_pages, 64, 2]
    const int32_t* __restrict__ page_tbl,       // [max_pages_seq] (shared across ALL K!)
    const int32_t* __restrict__ topk_ptr,       // [K, K_SEL]
    const int32_t* __restrict__ base_seq_len_ptr, // [1] GPU int32
    int K_SEL, float sm_scale_log2,
    float* __restrict__ p_o, float* __restrict__ p_m, float* __restrict__ p_l
) {
    int base_seq_len = base_seq_len_ptr[0];
    int sk = blockIdx.x, j = blockIdx.y;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, d0 = lane * 8;
    int h0 = warp_id * 2, h1 = h0 + 1;
    int64_t mb = ((int64_t)j * TREE_SPLIT_K + sk) * DSA_Q_HEADS;

    if (base_seq_len <= 0) {
        if (lane == 0) {
            p_m[mb + h0] = -1e30f; p_l[mb + h0] = 0.0f;
            p_m[mb + h1] = -1e30f; p_l[mb + h1] = 0.0f;
        }
        return;
    }

    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_ptr + ((int64_t)j * DSA_Q_HEADS + h0) * DSA_D + d0;
    const __nv_bfloat16* qp1 = qp0 + DSA_D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }
    float em0 = -1e30f, es0 = 0.0f, a0[8] = {};
    float em1 = -1e30f, es1 = 0.0f, a1[8] = {};

    int chunk = (K_SEL + TREE_SPLIT_K - 1) / TREE_SPLIT_K;
    int t_beg = sk * chunk, t_end = min(K_SEL, t_beg + chunk);
    const int32_t* idx_b = topk_ptr + (int64_t)j * K_SEL;
    __shared__ float s_k[8][DSA_D], s_v[8][DSA_D];

    for (int t0 = t_beg; t0 < t_end; t0 += 8) {
        int n_val = 0, toks[8], lim = min(8, t_end - t0);
        for (int q = 0; q < lim; ++q) {
            int tok = idx_b[t0 + q];
            if (tok >= 0 && tok < base_seq_len) toks[n_val++] = tok;
        }
        if (n_val == 0) continue;
        if (warp_id < n_val) {
            int tok = toks[warp_id];
            int64_t row = (int64_t)page_tbl[tok >> 6] * 64 + (tok & 63);
            int sc_idx = lane >> 4;
            float ksc = ks_pool[row * 2 + sc_idx], vsc = vs_pool[row * 2 + sc_idx];
            uint2 k8 = *reinterpret_cast<const uint2*>(kf8_pool + row * DSA_D + d0);
            uint2 v8 = *reinterpret_cast<const uint2*>(vf8_pool + row * DSA_D + d0);
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k8);
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[p*2] | (kb[p*2+1]<<8)), __NV_E4M3);
                __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[p*2] | (vb[p*2+1]<<8)), __NV_E4M3);
                float2 kf = __half22float2(*reinterpret_cast<__half2*>(&kh));
                float2 vf = __half22float2(*reinterpret_cast<__half2*>(&vh));
                s_k[warp_id][d0 + p*2] = kf.x * ksc; s_k[warp_id][d0 + p*2 + 1] = kf.y * ksc;
                s_v[warp_id][d0 + p*2] = vf.x * vsc; s_v[warp_id][d0 + p*2 + 1] = vf.y * vsc;
            }
        }
        __syncthreads();
        for (int q = 0; q < n_val; ++q) {
            float4 k4a = *reinterpret_cast<const float4*>(s_k[q] + d0);
            float4 k4b = *reinterpret_cast<const float4*>(s_k[q] + d0 + 4);
            float4 v4a = *reinterpret_cast<const float4*>(s_v[q] + d0);
            float4 v4b = *reinterpret_cast<const float4*>(s_v[q] + d0 + 4);
            float dot0 = fmaf(q0[0],k4a.x,fmaf(q0[1],k4a.y,fmaf(q0[2],k4a.z,fmaf(q0[3],k4a.w,fmaf(q0[4],k4b.x,fmaf(q0[5],k4b.y,fmaf(q0[6],k4b.z,q0[7]*k4b.w)))))));
            float dot1 = fmaf(q1[0],k4a.x,fmaf(q1[1],k4a.y,fmaf(q1[2],k4a.z,fmaf(q1[3],k4a.w,fmaf(q1[4],k4b.x,fmaf(q1[5],k4b.y,fmaf(q1[6],k4b.z,q1[7]*k4b.w)))))));
            dot0 = warp_sum_sv(dot0) * sm_scale_log2;
            dot1 = warp_sum_sv(dot1) * sm_scale_log2;
            float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
            float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f;
            float r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
            float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
            em0 = nm0; em1 = nm1;
            es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
            a0[0]=fmaf(a0[0],r0,p0*v4a.x); a0[1]=fmaf(a0[1],r0,p0*v4a.y); a0[2]=fmaf(a0[2],r0,p0*v4a.z); a0[3]=fmaf(a0[3],r0,p0*v4a.w);
            a0[4]=fmaf(a0[4],r0,p0*v4b.x); a0[5]=fmaf(a0[5],r0,p0*v4b.y); a0[6]=fmaf(a0[6],r0,p0*v4b.z); a0[7]=fmaf(a0[7],r0,p0*v4b.w);
            a1[0]=fmaf(a1[0],r1,p1*v4a.x); a1[1]=fmaf(a1[1],r1,p1*v4a.y); a1[2]=fmaf(a1[2],r1,p1*v4a.z); a1[3]=fmaf(a1[3],r1,p1*v4a.w);
            a1[4]=fmaf(a1[4],r1,p1*v4b.x); a1[5]=fmaf(a1[5],r1,p1*v4b.y); a1[6]=fmaf(a1[6],r1,p1*v4b.z); a1[7]=fmaf(a1[7],r1,p1*v4b.w);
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

__global__ void tree_zl2_hot_split8_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ hkf8_pool, const float* __restrict__ hks_pool,
    const uint8_t* __restrict__ hvf8_pool, const float* __restrict__ hvs_pool,
    const int32_t* __restrict__ hlp_pool,
    const int32_t* __restrict__ slot_ptr, const int32_t* __restrict__ base_seq_len_ptr,
    int dsa_li, int num_dsa, float sm_scale_log2,
    float* __restrict__ p_o, float* __restrict__ p_m, float* __restrict__ p_l
) {
    int slot = slot_ptr[0];
    int base_seq_len = base_seq_len_ptr[0];
    int sk = blockIdx.x, j = blockIdx.y;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, d0 = lane * 8;
    int h0 = warp_id * 2, h1 = h0 + 1;
    int64_t mb = ((int64_t)j * TREE_SPLIT_K + sk) * DSA_Q_HEADS;
    int hs = sk >> 1, off_beg = (sk & 1) * 32, off_end = off_beg + 32;
    int lp = hlp_pool[slot * HOT_PAGES + hs];
    if (lp < 0 || lp * PAGE_TOK + off_beg >= base_seq_len) {
        if (lane == 0) { p_m[mb + h0] = -1e30f; p_l[mb + h0] = 0.0f; p_m[mb + h1] = -1e30f; p_l[mb + h1] = 0.0f; }
        return;
    }
    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_ptr + ((int64_t)j * DSA_Q_HEADS + h0) * DSA_D + d0;
    const __nv_bfloat16* qp1 = qp0 + DSA_D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }
    float em0 = -1e30f, es0 = 0.0f, a0[8] = {}, em1 = -1e30f, es1 = 0.0f, a1[8] = {};
    int valid_end = min(off_end, base_seq_len - lp * PAGE_TOK);
    int64_t base_r = ((int64_t)(slot * num_dsa + dsa_li) * HOT_PAGES + hs) * PAGE_TOK;
    int sc_idx = lane >> 4;
    __shared__ float s_k[8][DSA_D], s_v[8][DSA_D];
    for (int off0 = off_beg; off0 < valid_end; off0 += 8) {
        int n_val = min(8, valid_end - off0);
        if (warp_id < n_val) {
            int64_t hr = base_r + off0 + warp_id;
            float ksc = hks_pool[hr * 2 + sc_idx], vsc = hvs_pool[hr * 2 + sc_idx];
            uint2 k8 = *reinterpret_cast<const uint2*>(hkf8_pool + hr * DSA_D + d0);
            uint2 v8 = *reinterpret_cast<const uint2*>(hvf8_pool + hr * DSA_D + d0);
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k8);
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb[p*2] | (kb[p*2+1]<<8)), __NV_E4M3);
                __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb[p*2] | (vb[p*2+1]<<8)), __NV_E4M3);
                float2 kf = __half22float2(*reinterpret_cast<__half2*>(&kh));
                float2 vf = __half22float2(*reinterpret_cast<__half2*>(&vh));
                s_k[warp_id][d0 + p*2] = kf.x * ksc; s_k[warp_id][d0 + p*2 + 1] = kf.y * ksc;
                s_v[warp_id][d0 + p*2] = vf.x * vsc; s_v[warp_id][d0 + p*2 + 1] = vf.y * vsc;
            }
        }
        __syncthreads();
        for (int q = 0; q < n_val; ++q) {
            float4 k4a = *reinterpret_cast<const float4*>(s_k[q] + d0), k4b = *reinterpret_cast<const float4*>(s_k[q] + d0 + 4);
            float4 v4a = *reinterpret_cast<const float4*>(s_v[q] + d0), v4b = *reinterpret_cast<const float4*>(s_v[q] + d0 + 4);
            float dot0 = fmaf(q0[0],k4a.x,fmaf(q0[1],k4a.y,fmaf(q0[2],k4a.z,fmaf(q0[3],k4a.w,fmaf(q0[4],k4b.x,fmaf(q0[5],k4b.y,fmaf(q0[6],k4b.z,q0[7]*k4b.w)))))));
            float dot1 = fmaf(q1[0],k4a.x,fmaf(q1[1],k4a.y,fmaf(q1[2],k4a.z,fmaf(q1[3],k4a.w,fmaf(q1[4],k4b.x,fmaf(q1[5],k4b.y,fmaf(q1[6],k4b.z,q1[7]*k4b.w)))))));
            dot0 = warp_sum_sv(dot0) * sm_scale_log2; dot1 = warp_sum_sv(dot1) * sm_scale_log2;
            float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
            float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f, r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
            float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
            em0 = nm0; em1 = nm1; es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
            a0[0]=fmaf(a0[0],r0,p0*v4a.x); a0[1]=fmaf(a0[1],r0,p0*v4a.y); a0[2]=fmaf(a0[2],r0,p0*v4a.z); a0[3]=fmaf(a0[3],r0,p0*v4a.w);
            a0[4]=fmaf(a0[4],r0,p0*v4b.x); a0[5]=fmaf(a0[5],r0,p0*v4b.y); a0[6]=fmaf(a0[6],r0,p0*v4b.z); a0[7]=fmaf(a0[7],r0,p0*v4b.w);
            a1[0]=fmaf(a1[0],r1,p1*v4a.x); a1[1]=fmaf(a1[1],r1,p1*v4a.y); a1[2]=fmaf(a1[2],r1,p1*v4a.z); a1[3]=fmaf(a1[3],r1,p1*v4a.w);
            a1[4]=fmaf(a1[4],r1,p1*v4b.x); a1[5]=fmaf(a1[5],r1,p1*v4b.y); a1[6]=fmaf(a1[6],r1,p1*v4b.z); a1[7]=fmaf(a1[7],r1,p1*v4b.w);
        }
        __syncthreads();
    }
    if (lane == 0) { p_m[mb + h0] = em0; p_l[mb + h0] = es0; p_m[mb + h1] = em1; p_l[mb + h1] = es1; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { p_o[(mb + h0)*DSA_D+d0+i] = a0[i]; p_o[(mb + h1)*DSA_D+d0+i] = a1[i]; }
}

__global__ void tree_zl2_rot_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_rot,
    const int16_t* __restrict__ pk_code, const __half* __restrict__ pk_sc,
    const int16_t* __restrict__ pv_code, const __half* __restrict__ pv_sc,
    const int8_t* __restrict__ lut_i8, float lut_sc,
    const int32_t* __restrict__ page_tbl, const int32_t* __restrict__ topk_abs,
    const int32_t* __restrict__ hlp,
    const int32_t* __restrict__ slot_ptr, const int32_t* __restrict__ base_seq_len_ptr,
    int K_SEL, float sm_scale_log2,
    float* __restrict__ p_o, float* __restrict__ p_m, float* __restrict__ p_l
) {
    int slot = slot_ptr[0];
    int base_seq_len = base_seq_len_ptr[0];
    int sk = blockIdx.x, j = blockIdx.y;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, d0 = lane * 8;
    int h0 = warp_id * 2, h1 = h0 + 1;
    int64_t mb = ((int64_t)j * TREE_SPLIT_K + sk) * DSA_Q_HEADS;
    if (base_seq_len <= 0) {
        if (lane == 0) { p_m[mb + h0] = -1e30f; p_l[mb + h0] = 0.0f; p_m[mb + h1] = -1e30f; p_l[mb + h1] = 0.0f; }
        return;
    }
    int hp0 = hlp[slot * 4 + 0], hp1 = hlp[slot * 4 + 1], hp2 = hlp[slot * 4 + 2], hp3 = hlp[slot * 4 + 3];
    const uint2* lut64 = reinterpret_cast<const uint2*>(lut_i8);
    __shared__ float s_k[8][DSA_D], s_v[8][DSA_D];
    float q0[8], q1[8];
    const __nv_bfloat16* qp0 = q_rot + ((int64_t)j * DSA_Q_HEADS + h0) * DSA_D + d0;
    const __nv_bfloat16* qp1 = qp0 + DSA_D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { q0[i] = __bfloat162float(qp0[i]); q1[i] = __bfloat162float(qp1[i]); }
    float em0 = -1e30f, es0 = 0.0f, a0[8] = {}, em1 = -1e30f, es1 = 0.0f, a1[8] = {};
    int chunk = (K_SEL + TREE_SPLIT_K - 1) / TREE_SPLIT_K;
    int t_beg = sk * chunk, t_end = min(K_SEL, t_beg + chunk);
    const int32_t* tk_b = topk_abs + (int64_t)j * K_SEL;
    for (int t0 = t_beg; t0 < t_end; t0 += 8) {
        int n_val = 0, toks[8], lim = min(8, t_end - t0);
        for (int q = 0; q < lim; ++q) {
            int tok = tk_b[t0 + q], lp = tok >> 6;
            if (tok >= 0 && tok < base_seq_len && lp != hp0 && lp != hp1 && lp != hp2 && lp != hp3) toks[n_val++] = tok;
        }
        if (n_val == 0) continue;
        if (warp_id < n_val) {
            int tok = toks[warp_id];
            int64_t row = (int64_t)page_tbl[tok >> 6] * 64 + (tok & 63);
            int blk = lane >> 4;
            float ksc = __half2float(pk_sc[row * 2 + blk]) * lut_sc;
            float vsc = __half2float(pv_sc[row * 2 + blk]) * lut_sc;
            uint32_t kc = (uint32_t)(uint16_t)pk_code[row * 32 + lane];
            uint32_t vc = (uint32_t)(uint16_t)pv_code[row * 32 + lane];
            uint2 klv = __ldg(lut64 + (kc & 0xFFu)), vlv = __ldg(lut64 + (vc & 0xFFu));
            const int8_t* kb = reinterpret_cast<const int8_t*>(&klv);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vlv);
            uint32_t knm = (kc >> 8) & 0xFFu, vnm = (vc >> 8) & 0xFFu;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float kw = (float)kb[i]; s_k[warp_id][d0 + i] = (((knm >> i) & 1u) ? -kw : kw) * ksc;
                float vw = (float)vb[i]; s_v[warp_id][d0 + i] = (((vnm >> i) & 1u) ? -vw : vw) * vsc;
            }
        }
        __syncthreads();
        for (int q = 0; q < n_val; ++q) {
            float4 k4a = *reinterpret_cast<const float4*>(s_k[q] + d0), k4b = *reinterpret_cast<const float4*>(s_k[q] + d0 + 4);
            float4 v4a = *reinterpret_cast<const float4*>(s_v[q] + d0), v4b = *reinterpret_cast<const float4*>(s_v[q] + d0 + 4);
            float dot0 = fmaf(q0[0],k4a.x,fmaf(q0[1],k4a.y,fmaf(q0[2],k4a.z,fmaf(q0[3],k4a.w,fmaf(q0[4],k4b.x,fmaf(q0[5],k4b.y,fmaf(q0[6],k4b.z,q0[7]*k4b.w)))))));
            float dot1 = fmaf(q1[0],k4a.x,fmaf(q1[1],k4a.y,fmaf(q1[2],k4a.z,fmaf(q1[3],k4a.w,fmaf(q1[4],k4b.x,fmaf(q1[5],k4b.y,fmaf(q1[6],k4b.z,q1[7]*k4b.w)))))));
            dot0 = warp_sum_sv(dot0) * sm_scale_log2; dot1 = warp_sum_sv(dot1) * sm_scale_log2;
            float nm0 = fmaxf(em0, dot0), nm1 = fmaxf(em1, dot1);
            float r0 = (em0 > -1e29f) ? exp2f(em0 - nm0) : 0.0f, r1 = (em1 > -1e29f) ? exp2f(em1 - nm1) : 0.0f;
            float p0 = exp2f(dot0 - nm0), p1 = exp2f(dot1 - nm1);
            em0 = nm0; em1 = nm1; es0 = es0 * r0 + p0; es1 = es1 * r1 + p1;
            a0[0]=fmaf(a0[0],r0,p0*v4a.x); a0[1]=fmaf(a0[1],r0,p0*v4a.y); a0[2]=fmaf(a0[2],r0,p0*v4a.z); a0[3]=fmaf(a0[3],r0,p0*v4a.w);
            a0[4]=fmaf(a0[4],r0,p0*v4b.x); a0[5]=fmaf(a0[5],r0,p0*v4b.y); a0[6]=fmaf(a0[6],r0,p0*v4b.z); a0[7]=fmaf(a0[7],r0,p0*v4b.w);
            a1[0]=fmaf(a1[0],r1,p1*v4a.x); a1[1]=fmaf(a1[1],r1,p1*v4a.y); a1[2]=fmaf(a1[2],r1,p1*v4a.z); a1[3]=fmaf(a1[3],r1,p1*v4a.w);
            a1[4]=fmaf(a1[4],r1,p1*v4b.x); a1[5]=fmaf(a1[5],r1,p1*v4b.y); a1[6]=fmaf(a1[6],r1,p1*v4b.z); a1[7]=fmaf(a1[7],r1,p1*v4b.w);
        }
        __syncthreads();
    }
    if (lane == 0) { p_m[mb + h0] = em0; p_l[mb + h0] = es0; p_m[mb + h1] = em1; p_l[mb + h1] = es1; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { p_o[(mb + h0)*DSA_D+d0+i] = a0[i]; p_o[(mb + h1)*DSA_D+d0+i] = a1[i]; }
}

__global__ void tree_merge_2way_lse_kernel(
    const float* __restrict__ p_o, const float* __restrict__ p_m, const float* __restrict__ p_l,
    const float* __restrict__ c_o, const float* __restrict__ c_m, const float* __restrict__ c_l,
    __nv_bfloat16* __restrict__ o_bf16,
    float* __restrict__ o_f32_opt, float* __restrict__ m_opt, float* __restrict__ l_opt,
    int n_splits, int out_raw_lse
) {
    int h = blockIdx.x, j = blockIdx.y, d = threadIdx.x; // 256
    float gm = -1e30f;
    for (int sk = 0; sk < n_splits; ++sk) {
        int64_t idx = ((int64_t)j * TREE_SPLIT_K + sk) * DSA_Q_HEADS + h;
        if (p_l[idx] > 0.0f) gm = fmaxf(gm, p_m[idx]);
    }
    int64_t cidx = (int64_t)j * DSA_Q_HEADS + h;
    if (c_l != nullptr && c_l[cidx] > 0.0f) gm = fmaxf(gm, c_m[cidx]);
    float gs = 0.0f, ot = 0.0f;
    for (int sk = 0; sk < n_splits; ++sk) {
        int64_t idx = ((int64_t)j * TREE_SPLIT_K + sk) * DSA_Q_HEADS + h;
        float lv = p_l[idx];
        if (lv > 0.0f) {
            float rw = exp2f(p_m[idx] - gm);
            gs += lv * rw;
            ot += p_o[idx * DSA_D + d] * rw;
        }
    }
    if (c_l != nullptr && c_l[cidx] > 0.0f) {
        float rw = exp2f(c_m[cidx] - gm);
        gs += c_l[cidx] * rw;
        ot += c_o[cidx * DSA_D + d] * rw;
    }
    if (out_raw_lse) {
        o_f32_opt[cidx * DSA_D + d] = ot;
        if (d == 0) {
            m_opt[cidx] = (gs > 0.0f) ? gm : -__int_as_float(0x7f800000);
            l_opt[cidx] = gs;
        }
    } else {
        o_bf16[cidx * DSA_D + d] = __float2bfloat16((gs > 0.0f) ? (ot / gs) : 0.0f);
    }
}

__global__ void tree_zl2_fwht_merge3_kernel(
    const float* __restrict__ o_fp8c, const float* __restrict__ m_fp8c, const float* __restrict__ l_fp8c,
    const float* __restrict__ o_rot,  const float* __restrict__ m_rot,  const float* __restrict__ l_rot,
    const __nv_bfloat16* __restrict__ rht_t,
    __nv_bfloat16* __restrict__ o_out
) {
    int hh = blockIdx.x, j = blockIdx.y;
    int h = hh >> 1, half = hh & 1, tid = threadIdx.x; // 128
    __shared__ float s_tmp[128];
    int64_t off = ((int64_t)j * DSA_Q_HEADS + h) * DSA_D + half * 128 + tid;
    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    float v = o_rot[off];
    #pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, v, st);
        v = ((tid & st) == 0) ? (v + peer) : (peer - v);
    }
    s_tmp[tid] = v; __syncthreads();
    float p32 = s_tmp[tid ^ 32];
    float v32 = ((tid & 32) == 0) ? (v + p32) : (p32 - v);
    __syncthreads();
    s_tmp[tid] = v32; __syncthreads();
    float p64 = s_tmp[tid ^ 64];
    float o_inv = (((tid & 64) == 0) ? (v32 + p64) : (p64 - v32)) * sgn * INV_SQRT_128;

    int64_t hi = (int64_t)j * DSA_Q_HEADS + h;
    float mf = m_fp8c[hi], lf = l_fp8c[hi], mz = m_rot[hi], lz = l_rot[hi];
    float gm = fmaxf(mf, mz);
    float rf = (lf > 0.0f) ? exp2f(mf - gm) : 0.0f;
    float rz = (lz > 0.0f) ? exp2f(mz - gm) : 0.0f;
    float den = lf * rf + lz * rz;
    o_out[off] = __float2bfloat16((den > 0.0f) ? ((o_fp8c[off] * rf + o_inv * rz) / den) : 0.0f);
}

// ---------------------------------------------------------------------------
// 4. 1-Launch Batched Accepted DSA Commit (FP8 full-parallel & ZL2 race-free per-layer!)
// ---------------------------------------------------------------------------
__global__ void dsa_commit_accepted_fp8_kernel(
    const __nv_bfloat16* __restrict__ cand_k,   // [num_dsa, K_max, 256]
    const __nv_bfloat16* __restrict__ cand_v,   // [num_dsa, K_max, 256]
    const __nv_bfloat16* __restrict__ cand_ki,  // [num_dsa, K_max, 128]
    const int32_t* __restrict__ accept_idx,     // [m]
    uint8_t* __restrict__ kf8_all,              // [num_dsa, max_pages, 64, 256]
    float* __restrict__ ks_all,                 // [num_dsa, max_pages, 64, 2]
    uint8_t* __restrict__ vf8_all,              // [num_dsa, max_pages, 64, 256]
    float* __restrict__ vs_all,                 // [num_dsa, max_pages, 64, 2]
    uint8_t* __restrict__ ikf8_all,             // [num_dsa, max_pages, 64, 128]
    float* __restrict__ iks_all,                // [num_dsa, max_pages, 64]
    const int32_t* __restrict__ page_tbl_1d,    // [max_pages_seq]
    int K_max, int max_pages, int base_seq_len
) {
    int step = blockIdx.x;
    int li_d = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_wm[4];

    int j = accept_idx[step];
    int pos = base_seq_len + step;
    int64_t pp = (int64_t)page_tbl_1d[pos >> 6];
    int64_t row = ((int64_t)li_d * max_pages + pp) * PAGE_TOK + (pos & 63);
    int64_t c_row = (int64_t)li_d * K_max + j;

    auto quant_block128 = [&](const __nv_bfloat16* src, uint8_t* dst, float min_amax) -> float {
        float x = __bfloat162float(src[tid]);
        float am = warp_max_sv(fabsf(x));
        if (lane == 0) s_wm[warp_id] = am;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
        amax = fmaxf(amax, min_amax);
        float sb = ue8m0_up_scale_sv(amax);
        float inv = (sb == 0.0f) ? 0.0f : (1.0f / sb);
        float qv = fminf(fmaxf(x * inv, -448.0f), 448.0f);
        dst[tid] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        __syncthreads();
        return sb;
    };

    float ks0 = quant_block128(cand_k + c_row * DSA_D + 0,   kf8_all + row * DSA_D + 0,   0.0f);
    float ks1 = quant_block128(cand_k + c_row * DSA_D + 128, kf8_all + row * DSA_D + 128, 0.0f);
    float vs0 = quant_block128(cand_v + c_row * DSA_D + 0,   vf8_all + row * DSA_D + 0,   0.0f);
    float vs1 = quant_block128(cand_v + c_row * DSA_D + 128, vf8_all + row * DSA_D + 128, 0.0f);
    float kis = quant_block128(cand_ki + c_row * IDX_D,      ikf8_all + row * IDX_D,      1e-10f);
    if (tid == 0) {
        ks_all[row * 2 + 0] = ks0; ks_all[row * 2 + 1] = ks1;
        vs_all[row * 2 + 0] = vs0; vs_all[row * 2 + 1] = vs1;
        iks_all[row] = kis;
    }
}

__global__ void dsa_commit_accepted_zl2_kernel(
    const __nv_bfloat16* __restrict__ cand_k,   // [num_dsa, K_max, 256]
    const __nv_bfloat16* __restrict__ cand_v,   // [num_dsa, K_max, 256]
    const __nv_bfloat16* __restrict__ cand_ki,  // [num_dsa, K_max, 128]
    const int32_t* __restrict__ accept_idx,     // [m]
    int m,
    const __nv_bfloat16* __restrict__ rht_t,    // [128, 128]
    const float* __restrict__ gvq_f32,          // [256, 8]
    const float* __restrict__ gvq_n2,           // [256]
    int16_t* __restrict__ pk_code,              // [num_dsa, max_pages, 64, 32]
    __half* __restrict__ pk_sc,                 // [num_dsa, max_pages, 64, 2]
    int16_t* __restrict__ pv_code,              // [num_dsa, max_pages, 64, 32]
    __half* __restrict__ pv_sc,                 // [num_dsa, max_pages, 64, 2]
    int16_t* __restrict__ pik_code,             // [num_dsa, max_pages, 64, 16]
    __half* __restrict__ pik_sc,                // [num_dsa, max_pages, 64]
    __half* __restrict__ bmin,                  // [num_dsa, max_pages, 128]
    __half* __restrict__ bmax,                  // [num_dsa, max_pages, 128]
    uint8_t* __restrict__ hkf8,                 // [max_slots, num_dsa, 4, 64, 256]
    float* __restrict__ hks,                    // [max_slots, num_dsa, 4, 64, 2]
    uint8_t* __restrict__ hvf8,                 // [max_slots, num_dsa, 4, 64, 256]
    float* __restrict__ hvs,                    // [max_slots, num_dsa, 4, 64, 2]
    int32_t* __restrict__ hlp,                  // [max_slots, 4]
    const int32_t* __restrict__ page_tbl_1d,    // [max_pages_seq]
    int K_max, int max_pages, int num_dsa, int slot, int base_seq_len
) {
    int li_d = blockIdx.x; // 0..num_dsa-1 (sequential over step=0..m-1 => zero bmin/bmax/hlp races!)
    int tid = threadIdx.x; // 512 threads = 16 warps
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_in[5][128];
    __shared__ float s_rot[5][128];
    __shared__ __half s_sc[5];
    __shared__ float s_gvq[256 * 8]; // 8 KB
    __shared__ float s_n2[256];      // 1 KB
    __shared__ float s_amax[4];
    __shared__ float s_wm[4][4];
    __shared__ float s_sq[5][4];

    // Load codebook & n2 ONCE across all m committed tokens!
    for (int i = tid; i < 256 * 8; i += 512) s_gvq[i] = gvq_f32[i];
    if (tid < 256) s_n2[tid] = gvq_n2[tid];

    for (int step = 0; step < m; ++step) {
        int j = accept_idx[step];
        int pos = base_seq_len + step;
        int lp = pos >> 6;
        int off = pos & 63;
        int64_t pp = (int64_t)page_tbl_1d[lp];
        int64_t row = ((int64_t)li_d * max_pages + pp) * PAGE_TOK + off;
        int64_t c_row = (int64_t)li_d * K_max + j;

        if (tid < 256) {
            s_in[tid >> 7][tid & 127] = __bfloat162float(cand_k[c_row * DSA_D + tid]);
            s_in[2 + (tid >> 7)][tid & 127] = __bfloat162float(cand_v[c_row * DSA_D + tid]);
        } else if (tid < 384) {
            s_in[4][tid - 256] = __bfloat162float(cand_ki[c_row * IDX_D + (tid - 256)]);
        }
        __syncthreads();

        // Hot FP8 K/V quantization (4 blocks of 128: k_lo, k_hi, v_lo, v_hi; /448 exact match to zl2_fast.cu)
        int hslot = (lp == 0) ? 0 : (1 + (lp % 3));
        int64_t h_row = (((int64_t)slot * num_dsa + li_d) * HOT_PAGES + hslot) * PAGE_TOK + off;
        {
            int blk = tid >> 7; // 0..3
            int d = tid & 127;
            float av = fabsf(s_in[blk][d]);
            int warp_in_blk = d >> 5;
            float wm = warp_max_sv(av);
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
        if (li_d == 0 && tid == 0) hlp[slot * HOT_PAGES + hslot] = lp;

        // RHT-128 for all 5 blocks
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
            int64_t bp = ((int64_t)li_d * max_pages + pp) * IDX_D + tid;
            if (off == 0) {
                bmin[bp] = __float2half(kr);
                bmax[bp] = __float2half(kr);
            } else {
                bmin[bp] = __float2half(fminf(__half2float(bmin[bp]), kr));
                bmax[bp] = __float2half(fmaxf(__half2float(bmax[bp]), kr));
            }
        }

        // RMS/128 scale per block (5 blocks)
        for (int idx = tid; idx < 5 * 128; idx += 512) {
            int blk = idx >> 7;
            int d = idx & 127;
            float v = s_rot[blk][d];
            float sm = warp_sum_sv(v * v);
            if ((d & 31) == 0) s_sq[blk][d >> 5] = sm;
        }
        __syncthreads();
        if (tid < 5) {
            float rms = sqrtf((s_sq[tid][0] + s_sq[tid][1] + s_sq[tid][2] + s_sq[tid][3]) * (1.0f / 128.0f));
            s_sc[tid] = __float2half(fmaxf(rms, 1e-8f));
        }
        __syncthreads();

        if (tid == 0) {
            pk_sc[row * 2 + 0] = s_sc[0]; pk_sc[row * 2 + 1] = s_sc[1];
            pv_sc[row * 2 + 0] = s_sc[2]; pv_sc[row * 2 + 1] = s_sc[3];
            pik_sc[row] = s_sc[4];
        }

        // Warp-parallel nearest-codeword search across all 80 8-dim vectors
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
        if (step + 1 < m) __syncthreads();
    }
}

} // anonymous namespace


namespace zl {
namespace k {

void gdp_tree_step(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate,
    const __nv_bfloat16* conv_pool, const float* ssm_pool, const int32_t* slot_buf,
    const __nv_bfloat16* conv_w, const float* a_log, const float* dt_bias, const __nv_bfloat16* o_norm,
    const int32_t* parent_idx, const int32_t* store_mask_buf,
    __nv_bfloat16* tree_conv, float* tree_ssm,
    __nv_bfloat16* trace_qkv, __nv_bfloat16* trace_db,
    __nv_bfloat16* o_out, int K, int K_max, int gdp_li, int num_gdp, bool is_chain,
    cudaStream_t st
) {
    ZL_CHECK(K >= 1 && K <= TREE_MAX_K && K <= K_max, "gdp_tree_step invalid K");
    ZL_CHECK(is_chain || K <= TREE_MAX_BRANCH_K, "gdp_tree_step branching requires K<=32");
    if (!is_chain) {
        ZL_CHECK(tree_conv != nullptr && tree_ssm != nullptr, "gdp_tree_step tree mode needs tree_conv/tree_ssm");
    }
    __nv_bfloat16* cqk_p = is_chain ? nullptr : gdp_tree_cqk_ensure();
    float* og_f32 = gdp_og_scratch_ensure();
    gdp_tree_step_splitv_kernel<8><<<dim3(V_HEADS, 8), 128, 0, st>>>(
        q, k, v, dec, beta, gate, conv_pool, ssm_pool, slot_buf,
        conv_w, a_log, dt_bias, parent_idx, store_mask_buf,
        tree_conv, tree_ssm, cqk_p, trace_qkv, trace_db,
        og_f32, gdp_li, num_gdp, K, K_max, is_chain ? 1 : 0);
    gdp_o_rmsnorm_kernel<<<dim3(V_HEADS, K), 64, 0, st>>>(og_f32, o_norm, o_out);
}

void gdp_commit_replay(
    const __nv_bfloat16* trace_qkv, const __nv_bfloat16* trace_db,
    const __nv_bfloat16* conv_w_all, const float* a_log_all, const float* dt_bias_all,
    const int32_t* accept_idx, int n_accept,
    __nv_bfloat16* conv_pool, float* ssm_pool,
    int src_slot, int dst_slot, int num_gdp, int K_max,
    cudaStream_t st
) {
    if (n_accept <= 0) {
        if (src_slot != dst_slot) {
            size_t conv_bytes = (size_t)num_gdp * CONV_DIM * 3 * sizeof(__nv_bfloat16);
            size_t ssm_bytes = (size_t)num_gdp * V_HEADS * V_D * QK_D * sizeof(float);
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<uint8_t*>(conv_pool) + (size_t)dst_slot * conv_bytes,
                reinterpret_cast<const uint8_t*>(conv_pool) + (size_t)src_slot * conv_bytes,
                conv_bytes, cudaMemcpyDeviceToDevice, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<uint8_t*>(ssm_pool) + (size_t)dst_slot * ssm_bytes,
                reinterpret_cast<const uint8_t*>(ssm_pool) + (size_t)src_slot * ssm_bytes,
                ssm_bytes, cudaMemcpyDeviceToDevice, st));
        }
        return;
    }
    gdp_commit_replay_kernel<<<dim3(V_HEADS, num_gdp), 128, 0, st>>>(
        trace_qkv, trace_db, conv_w_all, a_log_all, dt_bias_all,
        accept_idx, n_accept, conv_pool, ssm_pool, src_slot, dst_slot, num_gdp, K_max);
}

void dsa_tree_verify_fp8(
    const __nv_bfloat16* q, const __nv_bfloat16* k_cand, const __nv_bfloat16* v_cand,
    uint8_t* ck_f8, float* ck_s, uint8_t* cv_f8, float* cv_s,
    const uint8_t* kf8_pool, const float* ks_pool,
    const uint8_t* vf8_pool, const float* vs_pool,
    const int32_t* page_tbl_1d, const int32_t* topk_k, const uint32_t* anc_mask,
    const int32_t* base_seq_len_buf, int K, int K_SEL, float sm_scale_log2,
    __nv_bfloat16* o_out, bool is_chain, cudaStream_t st
) {
    ZL_CHECK(K >= 1 && K <= TREE_MAX_K, "dsa_tree_verify_fp8 invalid K");
    ZL_CHECK(is_chain || K <= 32, "dsa_tree_verify_fp8 branching requires K<=32");
    float *po, *pm, *pl, *co, *cm, *cl;
    tree_mqa_scratch_ensure(&po, &pm, &pl, &co, &cm, &cl);
    tree_quant_cand_kv_kernel<<<K, 128, 0, st>>>(k_cand, v_cand, ck_f8, ck_s, cv_f8, cv_s, 0);
    tree_cand_attn_fp8_lse_kernel<<<K, 256, 0, st>>>(
        q, ck_f8, ck_s, cv_f8, cv_s, anc_mask, co, cm, cl, K, sm_scale_log2, is_chain ? 1 : 0);
    tree_fp8_pfx_splitk_kernel<<<dim3(TREE_SPLIT_K, K), 256, 0, st>>>(
        q, kf8_pool, ks_pool, vf8_pool, vs_pool, page_tbl_1d, topk_k,
        base_seq_len_buf, K_SEL, sm_scale_log2, po, pm, pl);
    tree_merge_2way_lse_kernel<<<dim3(DSA_Q_HEADS, K), 256, 0, st>>>(
        po, pm, pl, co, cm, cl, o_out, nullptr, nullptr, nullptr, TREE_SPLIT_K, 0);
}

void dsa_tree_verify_zl2(
    const __nv_bfloat16* q, const __nv_bfloat16* q_rot,
    const __nv_bfloat16* k_cand, const __nv_bfloat16* v_cand,
    uint8_t* ck_f8, float* ck_s, uint8_t* cv_f8, float* cv_s,
    const uint8_t* hkf8, const float* hks, const uint8_t* hvf8, const float* hvs, const int32_t* hlp,
    const int16_t* pk_code, const __half* pk_sc, const int16_t* pv_code, const __half* pv_sc,
    const int8_t* lut_i8, float lut_sc,
    const int32_t* page_tbl_1d, const int32_t* topk_abs, const uint32_t* anc_mask,
    const __nv_bfloat16* rht_t,
    float* o_fp8c, float* m_fp8c, float* l_fp8c,
    float* o_rot, float* m_rot, float* l_rot,
    const int32_t* slot_buf, const int32_t* base_seq_len_buf,
    int dsa_li, int num_dsa, int K, int K_SEL, float sm_scale_log2,
    __nv_bfloat16* o_out, bool is_chain, cudaStream_t st
) {
    ZL_CHECK(K >= 1 && K <= TREE_MAX_K, "dsa_tree_verify_zl2 invalid K");
    ZL_CHECK(is_chain || K <= 32, "dsa_tree_verify_zl2 branching requires K<=32");
    float *po, *pm, *pl, *co, *cm, *cl;
    tree_mqa_scratch_ensure(&po, &pm, &pl, &co, &cm, &cl);
    tree_quant_cand_kv_kernel<<<K, 128, 0, st>>>(k_cand, v_cand, ck_f8, ck_s, cv_f8, cv_s, 1);
    tree_cand_attn_fp8_lse_kernel<<<K, 256, 0, st>>>(
        q, ck_f8, ck_s, cv_f8, cv_s, anc_mask, co, cm, cl, K, sm_scale_log2, is_chain ? 1 : 0);
    tree_zl2_hot_split8_kernel<<<dim3(8, K), 256, 0, st>>>(
        q, hkf8, hks, hvf8, hvs, hlp, slot_buf, base_seq_len_buf, dsa_li, num_dsa, sm_scale_log2, po, pm, pl);
    tree_merge_2way_lse_kernel<<<dim3(DSA_Q_HEADS, K), 256, 0, st>>>(
        po, pm, pl, co, cm, cl, nullptr, o_fp8c, m_fp8c, l_fp8c, 8, 1);
    tree_zl2_rot_splitk_kernel<<<dim3(TREE_SPLIT_K, K), 256, 0, st>>>(
        q_rot, pk_code, pk_sc, pv_code, pv_sc, lut_i8, lut_sc, page_tbl_1d, topk_abs,
        hlp, slot_buf, base_seq_len_buf, K_SEL, sm_scale_log2, po, pm, pl);
    tree_merge_2way_lse_kernel<<<dim3(DSA_Q_HEADS, K), 256, 0, st>>>(
        po, pm, pl, nullptr, nullptr, nullptr, nullptr, o_rot, m_rot, l_rot, TREE_SPLIT_K, 1);
    tree_zl2_fwht_merge3_kernel<<<dim3(DSA_Q_HEADS * 2, K), 128, 0, st>>>(
        o_fp8c, m_fp8c, l_fp8c, o_rot, m_rot, l_rot, rht_t, o_out);
}

void dsa_commit_accepted_fp8(
    const __nv_bfloat16* cand_k, const __nv_bfloat16* cand_v, const __nv_bfloat16* cand_ki,
    const int32_t* accept_idx, int m,
    uint8_t* kf8_all, float* ks_all, uint8_t* vf8_all, float* vs_all,
    uint8_t* ikf8_all, float* iks_all,
    const int32_t* page_tbl_1d, int num_dsa, int K_max, int max_pages, int base_seq_len,
    cudaStream_t st
) {
    if (m <= 0) return;
    dsa_commit_accepted_fp8_kernel<<<dim3(m, num_dsa), 128, 0, st>>>(
        cand_k, cand_v, cand_ki, accept_idx, kf8_all, ks_all, vf8_all, vs_all,
        ikf8_all, iks_all, page_tbl_1d, K_max, max_pages, base_seq_len);
}

void dsa_commit_accepted_zl2(
    const __nv_bfloat16* cand_k, const __nv_bfloat16* cand_v, const __nv_bfloat16* cand_ki,
    const int32_t* accept_idx, int m,
    const __nv_bfloat16* rht_t, const float* gvq_f32, const float* gvq_n2,
    int16_t* pk_code, __half* pk_sc, int16_t* pv_code, __half* pv_sc,
    int16_t* pik_code, __half* pik_sc, __half* bmin, __half* bmax,
    uint8_t* hkf8, float* hks, uint8_t* hvf8, float* hvs, int32_t* hlp,
    const int32_t* page_tbl_1d, int num_dsa, int K_max, int max_pages, int slot, int base_seq_len,
    cudaStream_t st
) {
    if (m <= 0) return;
    dsa_commit_accepted_zl2_kernel<<<num_dsa, 512, 0, st>>>(
        cand_k, cand_v, cand_ki, accept_idx, m, rht_t, gvq_f32, gvq_n2,
        pk_code, pk_sc, pv_code, pv_sc, pik_code, pik_sc, bmin, bmax,
        hkf8, hks, hvf8, hvs, hlp, page_tbl_1d, K_max, max_pages, num_dsa, slot, base_seq_len);
}

} // namespace k
} // namespace zl
