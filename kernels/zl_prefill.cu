// M07 A07.3 — Native sm_120a Zero-PyTorch High-Throughput Prefill Stack (target 5,000-8,000+ tok/s)
// Strictly -arch=sm_120a (NO tcgen05/TMEM) and NO --use_fast_math (IEEE-exact FP32 GDP!).
// Components:
//   1. cublasLt RowWise FP8 (OUTER_VEC_32F, auto-fallback to BF16 deq if unsupported) + NVFP4->BF16 cublasLt
//   2. Persistent Tensor-Core VQ8Z/MXFP4 Grouped MoE (NTILE=2 vs NTILE=4 race!) w/ fused FWHT-128 & deterministic reduce
//   3. IEEE-exact FP32 bv=4 (384-CTA) GDP prefill w/ coalesced register conv1d+SiLU+L2norm & zero sync/tok
//   4. Native sm_120a FP8 & ZL2 DSA prefill (dense <=2048, tiled coarse-box + fast_topk + sparse >2048)
//   5. 40-block chunk runner with 2-stream MoE || (Mixer + shared) overlap

#include "zl_cuda_common.cuh"
#include "zl_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>

namespace {

using zl::dev::clamped_relu2_bf16;
using zl::dev::cp_async_cg_16;
using zl::dev::cp_async_commit;
using zl::dev::cp_async_wait;
using zl::dev::fwht128_in_cta;
using zl::dev::kClampScale;
using zl::dev::kInvClamp;
using zl::dev::kInvSqrt128;
using zl::dev::ld_l2p_u4;
using zl::dev::load_lut_signed16k;
using zl::dev::lut_s16k_sh;
using zl::dev::mma_m16n8k16_bf16;
using zl::dev::pack_fp4x2_sc_bf16x2;
using zl::dev::silu_f;
using zl::dev::ue8m0_to_f32;
using zl::dev::ue8m0_up_scale;
using zl::dev::warp_max;
using zl::dev::warp_sum;

constexpr int PF_DIM = zl::DIM;
constexpr int PF_LATENT_D = zl::MOE_LATENT_DIM;
constexpr int PF_HIDDEN_D = zl::MOE_HIDDEN_DIM;
constexpr int PF_NUM_E = zl::MOE_NUM_EXPERTS;
constexpr int PF_TOPK = zl::MOE_TOP_K;
constexpr int PF_V_HEADS = zl::GDP_V_HEADS;
constexpr int PF_QK_D = zl::GDP_QK_DIM;
constexpr int PF_V_D = zl::GDP_V_DIM;
constexpr int PF_HH = zl::GDP_HOUSEHOLDER;
constexpr int PF_CONV_DIM = zl::GDP_CONV_DIM;
constexpr int PF_Q_DIM = zl::GDP_Q_DIM;
constexpr int PF_K_DIM = zl::GDP_K_DIM;
constexpr int PF_V_DIM_TOT = zl::GDP_V_DIM_TOT;
constexpr int PF_O_DIM = zl::GDP_O_DIM;
constexpr int PF_DSA_QH = zl::DSA_Q_HEADS;
constexpr int PF_DSA_D = zl::DSA_HEAD_DIM;
constexpr int PF_IDX_H = zl::DSA_IDX_HEADS;
constexpr int PF_IDX_D = zl::DSA_IDX_DIM;
constexpr int PF_TOPK_DSA = zl::DSA_TOPK;
constexpr float PF_SM_SCALE_LOG2 = 0.0625f * 1.4426950408889634f; // (256^-0.5) * log2(e)
constexpr float PF_NORM_EPS = 1e-5f;
constexpr float PF_QK_EPS = 1e-6f;
constexpr float PF_WIDE_MAX_FORGET = 0.1f;

static inline uint64_t pack_algo_key(uint32_t op, int M, int N, int K) {
    return (static_cast<uint64_t>(op) << 56) ^
           (static_cast<uint64_t>(M & 0xFFFF) << 36) ^
           (static_cast<uint64_t>(N & 0x3FFFF) << 18) ^
           static_cast<uint64_t>(K & 0x3FFFF);
}

// ---------------------------------------------------------------------------
// 1. Dense Linear Helpers & Elementwise Ops
// ---------------------------------------------------------------------------
__global__ void fp8_rowwise_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ xq,
    float* __restrict__ sa,
    int T, int K
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 256 threads
    if (row >= T) {
        if (tid == 0) sa[row] = 1.0f;
        uint8_t* dst = xq + (int64_t)row * K;
        for (int k = tid; k < K; k += 256) dst[k] = 0u;
        return;
    }
    const __nv_bfloat16* src = x + (int64_t)row * K;
    float am = 1e-12f;
    for (int k = tid; k < K; k += 256) {
        am = fmaxf(am, fabsf(__bfloat162float(src[k])));
    }
    am = warp_max(am);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float g = sm[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g = fmaxf(g, sm[w]);
        sm[0] = g * (1.0f / 448.0f);
        sa[row] = sm[0];
    }
    __syncthreads();
    float inv_s = 1.0f / sm[0];
    uint8_t* dst = xq + (int64_t)row * K;
    for (int k = tid; k < K; k += 256) {
        float v = fminf(fmaxf(__bfloat162float(src[k]) * inv_s, -448.0f), 448.0f);
        dst[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

__global__ void fp8_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int N, int K
) {
    int64_t idx16 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot16 = ((int64_t)N * K) >> 4;
    if (idx16 >= tot16) return;
    int64_t elem = idx16 << 4;
    int row = static_cast<int>(elem / K);
    float rs = row_scale[row];
    uint4 w4 = reinterpret_cast<const uint4*>(w_fp8)[idx16];
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ws[i] & 0xFFFFu), __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ws[i] >> 16), __NV_E4M3);
        float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
        out2[i * 2 + 0] = __floats2bfloat162_rn(f0.x * rs, f0.y * rs);
        out2[i * 2 + 1] = __floats2bfloat162_rn(f1.x * rs, f1.y * rs);
    }
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(w_bf16) + (idx16 << 3);
    reinterpret_cast<uint4*>(dst)[0] = *reinterpret_cast<uint4*>(out2);
    reinterpret_cast<uint4*>(dst)[1] = *reinterpret_cast<uint4*>(out2 + 4);
}

__global__ void nvfp4_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ pay,
    const uint8_t* __restrict__ sc,
    const float* __restrict__ gs_ptr,
    __nv_bfloat16* __restrict__ w_bf16,
    int N, int K
) {
    // 1 thread decodes 1 uint4 = 32 FP4 weights + 2 FP8 scales!
    int64_t idx32 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot32 = ((int64_t)N * K) >> 5;
    if (idx32 >= tot32) return;
    float gs = gs_ptr[0];
    uint4 w4 = reinterpret_cast<const uint4*>(pay)[idx32];
    uint16_t s2 = reinterpret_cast<const uint16_t*>(sc)[idx32];
    __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)s2, __NV_E4M3);
    float2 scf = __half22float2(*reinterpret_cast<__half2*>(&sh));
    float sc0 = scf.x * gs, sc1 = scf.y * gs;
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    __nv_bfloat162 out2[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float scv = (i < 2) ? sc0 : sc1;
        uint32_t w32 = ws[i];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w32 >> (b * 8)) & 0xFFu), __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
            out2[i * 4 + b] = __floats2bfloat162_rn(f.x * scv, f.y * scv);
        }
    }
    uint4* dst4 = reinterpret_cast<uint4*>(w_bf16) + (idx32 << 2);
    dst4[0] = *reinterpret_cast<uint4*>(out2 + 0);
    dst4[1] = *reinterpret_cast<uint4*>(out2 + 4);
    dst4[2] = *reinterpret_cast<uint4*>(out2 + 8);
    dst4[3] = *reinterpret_cast<uint4*>(out2 + 12);
}

__global__ void mul_ch_scale_inplace_kernel(
    __nv_bfloat16* __restrict__ y, const float* __restrict__ cs, int T, int N
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)T * N;
    if (idx >= tot) return;
    int col = static_cast<int>(idx % N);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) * cs[col]);
}

__global__ void clamped_relu2_inplace_kernel(__nv_bfloat16* __restrict__ x, int64_t n_el) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_el) return;
    x[idx] = __float2bfloat16(clamped_relu2_bf16(__bfloat162float(x[idx])));
}

__global__ void bf16_add_inplace_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t n_el) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_el) return;
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void wide_read_norm_pf_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 256
    float w0 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-read_logit[0]))));
    float w1 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-read_logit[1]))));
    float w2 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-read_logit[2]))));

    const __nv_bfloat16* sb = streams + (int64_t)t * (3 * PF_DIM);
    __shared__ float s_x[PF_DIM];
    __shared__ float s_w[8];
    float lsum = 0.0f;
    for (int d = tid; d < PF_DIM; d += 256) {
        float v = w0 * __bfloat162float(sb[d]) + w1 * __bfloat162float(sb[PF_DIM + d]) + w2 * __bfloat162float(sb[2 * PF_DIM + d]);
        s_x[d] = v;
        lsum = fmaf(v, v, lsum);
    }
    lsum = warp_sum(lsum);
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) g += s_w[w];
        s_w[0] = rsqrtf(g / (float)PF_DIM + PF_NORM_EPS);
    }
    __syncthreads();
    float inv = s_w[0];
    __nv_bfloat16* dst = out + (int64_t)t * PF_DIM;
    for (int d = tid; d < PF_DIM; d += 256) {
        dst[d] = __float2bfloat16(__bfloat162float(__float2bfloat16(s_x[d] * inv)) * __bfloat162float(norm_w[d]));
    }
}

__global__ void wide_write_pf_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ upd,
    const float* __restrict__ write_logit,
    const float* __restrict__ ret_logit,
    int T
) {
    int t = blockIdx.y;
    int d = blockIdx.x * 256 + threadIdx.x;
    if (t >= T || d >= PF_DIM) return;
    float w0 = __bfloat162float(__float2bfloat16(2.0f / (1.0f + expf(-write_logit[0]))));
    float w1 = __bfloat162float(__float2bfloat16(2.0f / (1.0f + expf(-write_logit[1]))));
    float w2 = __bfloat162float(__float2bfloat16(2.0f / (1.0f + expf(-write_logit[2]))));
    float r0 = __bfloat162float(__float2bfloat16(1.0f - PF_WIDE_MAX_FORGET / (1.0f + expf(ret_logit[0]))));
    float r1 = __bfloat162float(__float2bfloat16(1.0f - PF_WIDE_MAX_FORGET / (1.0f + expf(ret_logit[1]))));
    float r2 = __bfloat162float(__float2bfloat16(1.0f - PF_WIDE_MAX_FORGET / (1.0f + expf(ret_logit[2]))));
    float u = __bfloat162float(upd[(int64_t)t * PF_DIM + d]);
    __nv_bfloat16* sb = streams + (int64_t)t * (3 * PF_DIM);
    sb[d] = __float2bfloat16(r0 * __bfloat162float(sb[d]) + w0 * u);
    sb[PF_DIM + d] = __float2bfloat16(r1 * __bfloat162float(sb[PF_DIM + d]) + w1 * u);
    sb[2 * PF_DIM + d] = __float2bfloat16(r2 * __bfloat162float(sb[2 * PF_DIM + d]) + w2 * u);
}

__global__ void rht128_fwht_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rht_t,
    __nv_bfloat16* __restrict__ out,
    int n_vecs
) {
    int vec = blockIdx.x;
    if (vec >= n_vecs) return;
    int tid = threadIdx.x; // 128
    __shared__ float s_fwht[128];
    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    float v = __bfloat162float(x[(int64_t)vec * 128 + tid]) * sgn;
    fwht128_in_cta(v, tid, s_fwht);
    out[(int64_t)vec * 128 + tid] = __float2bfloat16(v * kInvSqrt128);
}

__global__ void router_sigmoid_bias_topk10_pf_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ ids_out,
    float* __restrict__ wts_out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x; // 32 threads = 1 warp!
    float sc[16], key[16];
    const float* lg = logits + (int64_t)t * PF_NUM_E;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = i * 32 + lane;
        float p = 1.0f / (1.0f + expf(-lg[e]));
        sc[i] = p;
        key[i] = p + bias[e];
    }
    int sel_e[PF_TOPK];
    float sel_p[PF_TOPK];
    float wsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < PF_TOPK; ++k) {
        float bv = -1e30f;
        int bi = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = i * 32 + lane;
            if (key[i] > bv || (key[i] == bv && e < bi)) { bv = key[i]; bi = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        int owner = bi & 31;
        float chosen_p = 0.0f;
        if (lane == owner) {
            int slot = bi >> 5;
            chosen_p = sc[slot];
            key[slot] = -1e30f;
        }
        chosen_p = __shfl_sync(0xffffffffu, chosen_p, owner);
        sel_e[k] = bi;
        sel_p[k] = chosen_p;
        wsum += chosen_p;
    }
    if (lane == 0) {
        float inv = zl::MOE_ROUTED_SCALE / fmaxf(wsum, 1e-20f);
        #pragma unroll
        for (int k = 0; k < PF_TOPK; ++k) {
            ids_out[(int64_t)t * PF_TOPK + k] = sel_e[k];
            wts_out[(int64_t)t * PF_TOPK + k] = sel_p[k] * inv;
        }
    }
}

__global__ void layernorm_bf16_3072_pf_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int T, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    __shared__ float s_x[PF_DIM];
    __shared__ float s_r[8];
    const __nv_bfloat16* src = x + (int64_t)t * PF_DIM;
    float sum = 0.0f;
    for (int d = tid; d < PF_DIM; d += 256) {
        float v = __bfloat162float(src[d]);
        s_x[d] = v;
        sum += v;
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) s_r[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_r[i];
        s_r[0] = tot / (float)PF_DIM;
    }
    __syncthreads();
    float mean = s_r[0];
    __syncthreads(); // Mandatory WAR barrier before overwriting s_r!
    float vsum = 0.0f;
    for (int d = tid; d < PF_DIM; d += 256) {
        float df = s_x[d] - mean;
        vsum = fmaf(df, df, vsum);
    }
    vsum = warp_sum(vsum);
    if ((tid & 31) == 0) s_r[tid >> 5] = vsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_r[i];
        s_r[0] = rsqrtf(tot / (float)PF_DIM + eps);
    }
    __syncthreads();
    float inv = s_r[0];
    __nv_bfloat16* dst = out + (int64_t)t * PF_DIM;
    for (int d = tid; d < PF_DIM; d += 256) {
        dst[d] = __float2bfloat16((s_x[d] - mean) * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]));
    }
}

__global__ void layernorm_bf16_128_pf_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    int T, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 128
    __nv_bfloat16* row = x + (int64_t)t * PF_IDX_D;
    float v = __bfloat162float(row[tid]);
    __shared__ float s_r[4];
    float sm = warp_sum(v);
    if ((tid & 31) == 0) s_r[tid >> 5] = sm;
    __syncthreads();
    float mean = (s_r[0] + s_r[1] + s_r[2] + s_r[3]) * (1.0f / 128.0f);
    __syncthreads(); // Mandatory WAR barrier!
    float df = v - mean;
    float vs = warp_sum(df * df);
    if ((tid & 31) == 0) s_r[tid >> 5] = vs;
    __syncthreads();
    float inv = rsqrtf((s_r[0] + s_r[1] + s_r[2] + s_r[3]) * (1.0f / 128.0f) + eps);
    row[tid] = __float2bfloat16(df * inv * __bfloat162float(w[tid]) + __bfloat162float(b[tid]));
}

// ---------------------------------------------------------------------------
// 2. cublasLt Dense GEMM Helpers (BF16 + RowWise FP8 OUTER_VEC_32F w/ fallback)
// ---------------------------------------------------------------------------
static void run_cublas_bf16(
    cublasLtHandle_t lt, void* ws_buf, std::size_t ws_bytes,
    std::unordered_map<uint64_t, zl::k::CachedAlgo>& cache,
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    void* out, bool out_f32, int M, int N, int K, cudaStream_t st
) {
    // Row-major Y[M,N] = X[M,K] @ W[N,K]^T <=> Col-major Y^T[N,M] = W_col[K,N]^T @ X_col[K,M]
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    ZL_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    cudaDataType_t ctype = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    ZL_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K, N, K));
    ZL_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K, M, K));
    ZL_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layC, ctype, N, M, N));

    uint64_t key = pack_algo_key(out_f32 ? 2u : 1u, M, N, K);
    auto& entry = cache[key];
    if (!entry.valid) {
        cublasLtMatmulPreference_t pref = nullptr;
        ZL_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ZL_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur{};
        int n_ret = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 1, &heur, &n_ret);
        cublasLtMatmulPreferenceDestroy(pref);
        entry.valid = true;
        entry.use_heuristic = (hs == CUBLAS_STATUS_SUCCESS && n_ret > 0);
        if (entry.use_heuristic) entry.algo = heur.algo;
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t ms = cublasLtMatmul(
        lt, desc, &alpha, w, layA, x, layB, &beta, out, layC, out, layC,
        entry.use_heuristic ? &entry.algo : nullptr, ws_buf, ws_bytes, st);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);
    ZL_CUBLAS_CHECK(ms);
}

__global__ void fp8_rowwise_epilogue_bf16_kernel(
    const float* __restrict__ z_f32,
    const float* __restrict__ sa,
    const float* __restrict__ row_scale,
    __nv_bfloat16* __restrict__ out,
    int T, int N
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)T * N;
    if (idx >= tot) return;
    int row = static_cast<int>(idx / N);
    int col = static_cast<int>(idx - (int64_t)row * N);
    out[idx] = __float2bfloat16(z_f32[idx] * sa[row] * row_scale[col]);
}

static void run_cublas_fp8_scalar_f32(
    cublasLtHandle_t lt, void* ws_buf, std::size_t ws_bytes,
    std::unordered_map<uint64_t, zl::k::CachedAlgo>& cache,
    const uint8_t* xq, const uint8_t* w_fp8, const float* d_one,
    float* z_f32, int M_pad, int N, int K, cudaStream_t st
) {
    // Row-major Z[M,N] = Xq[M,K] @ W[N,K]^T <=> Col-major Z^T[N,M] = W_col[K,N]^T @ Xq_col[K,M]
    // SCALAR_32F (scale=1.0f) returns heur=0 mm=0 on CUDA 13.5 sm_120 (OUTER_VEC_32F returns 15).
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    ZL_CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    int8_t fast_accum = 0;
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one)));
    ZL_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one)));

    ZL_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K, N, K));
    ZL_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K, M_pad, K));
    ZL_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, N, M_pad, N));

    uint64_t key = pack_algo_key(3u, M_pad, N, K);
    auto& entry = cache[key];
    if (!entry.valid) {
        cublasLtMatmulPreference_t pref = nullptr;
        ZL_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ZL_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur{};
        int n_ret = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 1, &heur, &n_ret);
        cublasLtMatmulPreferenceDestroy(pref);
        entry.valid = true;
        entry.use_heuristic = (hs == CUBLAS_STATUS_SUCCESS && n_ret > 0);
        if (entry.use_heuristic) entry.algo = heur.algo;
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t ms = cublasLtMatmul(
        lt, desc, &alpha, w_fp8, layA, xq, layB, &beta, z_f32, layC, z_f32, layC,
        entry.use_heuristic ? &entry.algo : nullptr, ws_buf, ws_bytes, st);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);
    ZL_CUBLAS_CHECK(ms);
}

// ---------------------------------------------------------------------------
// 3. Deterministic 16-Slice Bucket Routing + Persistent TC MoE Prefill (NTILE=2/4)
// ---------------------------------------------------------------------------
constexpr int PF_SORT_SLICES = 16;

__global__ void moe_pf_hist_slices_kernel(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_wts,
    int32_t* __restrict__ slice_cnt, // [PF_SORT_SLICES * PF_NUM_E] (or use moe_exp_counts? Wait: passed temp in y_all!)
    int M
) {
    int s = blockIdx.x; // 0..15
    int tid = threadIdx.x; // 256
    __shared__ int32_t sh[PF_NUM_E];
    sh[tid] = 0;
    sh[tid + 256] = 0;
    __syncthreads();
    int chunk = (M + PF_SORT_SLICES - 1) / PF_SORT_SLICES;
    int beg = s * chunk;
    int end = min(M, beg + chunk);
    for (int i = beg + tid; i < end; i += 256) {
        int e = top_ids[i];
        if (e >= 0 && e < PF_NUM_E && top_wts[i] != 0.0f) atomicAdd(&sh[e], 1);
    }
    __syncthreads();
    slice_cnt[s * PF_NUM_E + tid] = sh[tid];
    slice_cnt[s * PF_NUM_E + tid + 256] = sh[tid + 256];
}

__global__ void moe_pf_scan_buckets_kernel(
    int32_t* __restrict__ slice_cnt,     // [16, 512] -> becomes slice_off!
    const uint8_t* __restrict__ is_vip,  // nullable (mode 2 only)
    int32_t* __restrict__ exp_counts,    // [512]
    int32_t* __restrict__ exp_offsets,   // [513]
    int32_t* __restrict__ uniq_e,        // [512]
    int32_t* __restrict__ pair_start,    // [512]
    int32_t* __restrict__ pair_count,    // [512]
    int32_t* __restrict__ vc_counts,     // [2] = {n_cold, n_tot}
    int32_t* __restrict__ work_u,        // [work_cap]
    int32_t* __restrict__ work_j0,       // [work_cap]
    int32_t* __restrict__ uniq_work_off, // [513]
    int j_blk, int work_cap
) {
    // 1 CTA, 256 threads
    int tid = threadIdx.x;
    __shared__ int32_t e_tot[PF_NUM_E];
    __shared__ int32_t s_ord[PF_NUM_E];
    for (int e = tid; e < PF_NUM_E; e += 256) {
        int acc = 0;
        #pragma unroll
        for (int s = 0; s < PF_SORT_SLICES; ++s) {
            int c = slice_cnt[s * PF_NUM_E + e];
            slice_cnt[s * PF_NUM_E + e] = acc; // exclusive within expert e
            acc += c;
        }
        e_tot[e] = acc;
        exp_counts[e] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        int p_cur = 0;
        int n_cold = 0;
        int n_tot = 0;
        if (is_vip == nullptr) {
            for (int e = 0; e < PF_NUM_E; ++e) {
                exp_offsets[e] = p_cur;
                if (e_tot[e] > 0) {
                    uniq_e[n_tot] = e;
                    pair_start[n_tot] = p_cur;
                    pair_count[n_tot] = e_tot[e];
                    s_ord[e] = p_cur;
                    p_cur += e_tot[e];
                    ++n_tot;
                } else {
                    s_ord[e] = p_cur;
                }
            }
            n_cold = n_tot;
        } else {
            for (int e = 0; e < PF_NUM_E; ++e) {
                if (is_vip[e] == 0 && e_tot[e] > 0) {
                    uniq_e[n_tot] = e;
                    pair_start[n_tot] = p_cur;
                    pair_count[n_tot] = e_tot[e];
                    s_ord[e] = p_cur;
                    p_cur += e_tot[e];
                    ++n_tot;
                }
            }
            n_cold = n_tot;
            for (int e = 0; e < PF_NUM_E; ++e) {
                if (is_vip[e] != 0 && e_tot[e] > 0) {
                    uniq_e[n_tot] = e;
                    pair_start[n_tot] = p_cur;
                    pair_count[n_tot] = e_tot[e];
                    s_ord[e] = p_cur;
                    p_cur += e_tot[e];
                    ++n_tot;
                }
            }
            for (int e = 0; e < PF_NUM_E; ++e) exp_offsets[e] = (e_tot[e] > 0) ? s_ord[e] : 0;
        }
        exp_offsets[PF_NUM_E] = p_cur;
        vc_counts[0] = n_cold;
        vc_counts[1] = n_tot;
        // Build 2D (u, j0) work queue to eliminate hot-expert straggler serialization!
        int w_cur = 0;
        for (int u = 0; u < n_tot; ++u) {
            uniq_work_off[u] = w_cur;
            int nj = (pair_count[u] + j_blk - 1) / j_blk;
            for (int jt = 0; jt < nj && w_cur < work_cap; ++jt) {
                work_u[w_cur] = u;
                work_j0[w_cur] = jt * j_blk;
                ++w_cur;
            }
        }
        for (int u = n_tot; u <= PF_NUM_E; ++u) uniq_work_off[u] = w_cur;
    }
    __syncthreads();
    for (int e = tid; e < PF_NUM_E; e += 256) {
        int base = s_ord[e];
        #pragma unroll
        for (int s = 0; s < PF_SORT_SLICES; ++s) {
            slice_cnt[s * PF_NUM_E + e] += base;
        }
    }
}

__global__ void moe_pf_scatter_det_kernel(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_wts,
    const int32_t* __restrict__ slice_off, // [16, 512]
    int32_t* __restrict__ pair_tok,
    float* __restrict__ pair_wt,
    int32_t* __restrict__ tok_pairs,
    int M
) {
    // 16 independent CTAs, 32 threads each own a subset of experts mod 32 -> strictly ascending!
    int s = blockIdx.x;
    int tid = threadIdx.x; // 32 threads
    __shared__ int32_t cur[PF_NUM_E];
    for (int e = tid; e < PF_NUM_E; e += 32) cur[e] = slice_off[s * PF_NUM_E + e];
    __syncthreads();
    int chunk = (M + PF_SORT_SLICES - 1) / PF_SORT_SLICES;
    int beg = s * chunk;
    int end = min(M, beg + chunk);
    for (int i = beg; i < end; ++i) {
        int e = top_ids[i];
        if ((e & 31) == tid) {
            if (e >= 0 && e < PF_NUM_E && top_wts[i] != 0.0f) {
                int dst = cur[e]++;
                pair_tok[dst] = i / PF_TOPK;
                pair_wt[dst] = top_wts[i];
                tok_pairs[i] = dst;
            } else {
                tok_pairs[i] = -1;
            }
        }
    }
}

// 2D work-queue + 256-thread (8 warps = 128 rows/CTA) + cp.async double-buffered SMEM B
// + L1-cached weight loads + parallel 2-token Trap-#46 FWHT-128 epilogue!
template <int USE_LOCAL_ID, int NTILE>
__global__ void tc_vq8z_pf_w1_rht_kernel(
    const __nv_bfloat16* __restrict__ x_lat_rht,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ work_u,
    const int32_t* __restrict__ work_j0,
    int w_beg, int w_end, int p_base,
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const int32_t* __restrict__ local_id_ptr,
    const __nv_bfloat16* __restrict__ rht_t,
    __nv_bfloat16* __restrict__ h_pair_out
) {
    constexpr int J_BLK = 8 * NTILE;
    constexpr int N_G = PF_LATENT_D >> 3, N_SC = PF_LATENT_D >> 7;
    constexpr int N_STAGES = PF_LATENT_D >> 6; // 12 stages of 64
    int n_w = w_end - w_beg;
    if (n_w <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int sh_s = 8 + tid4 * 2;
    int cp_r = tid >> 3, cp_c = tid & 7;
    int half_id = tid >> 7, htid = tid & 127;

    __shared__ uint32_t s_lut[4][1024]; // 16 KB loaded ONCE per CTA
    __shared__ union {
        __nv_bfloat16 s_x[2][J_BLK][72]; // 9 KB (NTILE=4) or 4.5 KB (NTILE=2), 0-way bank conflicts!
        struct {
            __nv_bfloat16 s_h[8][128];
            float s_fwht[2][128];
        } ep;
    } sh;
    load_lut_signed16k(lut_i8, s_lut);
    __syncthreads();

    float sgn = (__bfloat162float(rht_t[htid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    int total_tiles = n_w * 32; // 4096 / 128 = 32 row-blocks!

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int w_idx = w_beg + (tile >> 5);
        int blk128 = tile & 31;
        int u = work_u[w_idx];
        int j0 = work_j0[w_idx];
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= PF_NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        int tt_all = min(J_BLK, cnt - j0);
        int n_act_t = (tt_all + 7) >> 3;
        float gs = vq_gs[e_loc] * lut_sc;

        int r_loc0 = warp_id * 16 + gid;
        int r_loc1 = r_loc0 + 8;
        int r0 = blk128 * 128 + r_loc0;
        int r1 = r0 + 8;
        const uint4* pay0 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * PF_HIDDEN_D + r0) * N_G);
        const uint4* pay1 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * PF_HIDDEN_D + r1) * N_G);
        const uint8_t* scp0 = vq_sc + ((int64_t)e_loc * PF_HIDDEN_D + r0) * N_SC;
        const uint8_t* scp1 = vq_sc + ((int64_t)e_loc * PF_HIDDEN_D + r1) * N_SC;

        bool cp_vld = (cp_r < tt_all);
        int cp_tok = cp_vld ? pair_tok[p0 + j0 + cp_r] : 0;
        const __nv_bfloat16* cp_src = x_lat_rht + (int64_t)cp_tok * PF_LATENT_D + cp_c * 8;

        // Prime stage 0
        if (cp_r < J_BLK) cp_async_cg_16(&sh.s_x[0][cp_r][cp_c * 8], cp_src, cp_vld);
        cp_async_commit();

        float d0[NTILE], d1[NTILE], d2[NTILE], d3[NTILE];
        #pragma unroll
        for (int nt = 0; nt < NTILE; ++nt) d0[nt] = d1[nt] = d2[nt] = d3[nt] = 0.0f;

        uint4 c0_cur{}, c1_cur{};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        #pragma unroll 1
        for (int st = 0; st < N_STAGES; ++st) {
            int buf = st & 1;
            if (st + 1 < N_STAGES) {
                if (cp_r < J_BLK) cp_async_cg_16(&sh.s_x[buf ^ 1][cp_r][cp_c * 8], cp_src + (st + 1) * 64, cp_vld);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            if ((st & 3) == 0) {
                c0_cur = __ldg(pay0 + st + tid4);
                c1_cur = __ldg(pay1 + st + tid4);
                int s_idx = st >> 1;
                sc0_pack = (uint32_t)scp0[s_idx] | ((uint32_t)scp0[s_idx + 1] << 8);
                sc1_pack = (uint32_t)scp1[s_idx] | ((uint32_t)scp1[s_idx + 1] << 8);
            }
            __syncthreads();

            int sb_b = (st >> 1) & 1;
            __half_raw hs0 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sc0_pack >> (sb_b * 8)) & 0xFFu), __NV_E4M3);
            __half_raw hs1 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sc1_pack >> (sb_b * 8)) & 0xFFu), __NV_E4M3);
            float sc0 = __half2float(*reinterpret_cast<__half*>(&hs0));
            float sc1 = __half2float(*reinterpret_cast<__half*>(&hs1));

            int src = (lane & ~3) | (st & 3);
            uint32_t c0w[4] = {
                __shfl_sync(0xffffffffu, c0_cur.x, src), __shfl_sync(0xffffffffu, c0_cur.y, src),
                __shfl_sync(0xffffffffu, c0_cur.z, src), __shfl_sync(0xffffffffu, c0_cur.w, src)};
            uint32_t c1w[4] = {
                __shfl_sync(0xffffffffu, c1_cur.x, src), __shfl_sync(0xffffffffu, c1_cur.y, src),
                __shfl_sync(0xffffffffu, c1_cur.z, src), __shfl_sync(0xffffffffu, c1_cur.w, src)};

            float t0[NTILE], t1[NTILE], t2[NTILE], t3[NTILE];
            #pragma unroll
            for (int nt = 0; nt < NTILE; ++nt) t0[nt] = t1[nt] = t2[nt] = t3[nt] = 0.0f;

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t a0 = lut_s16k_sh(c0w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                uint32_t a2 = lut_s16k_sh(c0w[q] >> 16,     tid4, sh_s, s_lut);
                uint32_t a1 = lut_s16k_sh(c1w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                uint32_t a3 = lut_s16k_sh(c1w[q] >> 16,     tid4, sh_s, s_lut);
                int k_u32 = q * 8 + tid4;
                #pragma unroll
                for (int nt = 0; nt < NTILE; ++nt) {
                    if (nt < n_act_t) {
                        const uint32_t* xr = reinterpret_cast<const uint32_t*>(&sh.s_x[buf][nt * 8 + gid][0]);
                        mma_m16n8k16_bf16(t0[nt], t1[nt], t2[nt], t3[nt], a0, a1, a2, a3, xr[k_u32], xr[k_u32 + 4]);
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILE; ++nt) {
                d0[nt] = fmaf(t0[nt], sc0, d0[nt]);
                d1[nt] = fmaf(t1[nt], sc0, d1[nt]);
                d2[nt] = fmaf(t2[nt], sc1, d2[nt]);
                d3[nt] = fmaf(t3[nt], sc1, d3[nt]);
            }
            __syncthreads();
        }

        // Epilogue: reuse sh union for clamped_relu2 + parallel 2-token FWHT-128 (Trap #46 safe!)
        int bc0 = tid4 * 2, bc1 = bc0 + 1;
        for (int nt = 0; nt < n_act_t; ++nt) {
            int tt = min(8, tt_all - nt * 8);
            if (bc0 < tt) {
                sh.ep.s_h[bc0][r_loc0] = __float2bfloat16(clamped_relu2_bf16(d0[nt] * gs));
                sh.ep.s_h[bc0][r_loc1] = __float2bfloat16(clamped_relu2_bf16(d2[nt] * gs));
            }
            if (bc1 < tt) {
                sh.ep.s_h[bc1][r_loc0] = __float2bfloat16(clamped_relu2_bf16(d1[nt] * gs));
                sh.ep.s_h[bc1][r_loc1] = __float2bfloat16(clamped_relu2_bf16(d3[nt] * gs));
            }
            __syncthreads();
            for (int c = 0; c < tt; c += 2) {
                int tc = c + half_id;
                float v = (tc < tt) ? (__bfloat162float(sh.ep.s_h[tc][htid]) * sgn) : 0.0f;
                fwht128_in_cta(v, htid, sh.ep.s_fwht[half_id]);
                if (tc < tt) {
                    h_pair_out[(int64_t)(p0 + j0 + nt * 8 + tc - p_base) * PF_HIDDEN_D + blk128 * 128 + htid] =
                        __float2bfloat16(v * kInvSqrt128);
                }
                if (c + 2 < tt) __syncthreads();
            }
            __syncthreads();
        }
    }
}

template <int USE_LOCAL_ID, int NTILE>
__global__ void tc_vq8z_pf_w2_kernel(
    const __nv_bfloat16* __restrict__ h_pair,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const float* __restrict__ pair_wt,
    const int32_t* __restrict__ work_u,
    const int32_t* __restrict__ work_j0,
    int w_beg, int w_end, int p_base,
    const uint16_t* __restrict__ vq_pay,
    const uint8_t* __restrict__ vq_sc,
    const float* __restrict__ vq_gs,
    const int8_t* __restrict__ lut_i8,
    float lut_sc,
    const int32_t* __restrict__ local_id_ptr,
    float* __restrict__ y_all_out
) {
    constexpr int J_BLK = 8 * NTILE;
    constexpr int N_G = PF_HIDDEN_D >> 3, N_SC = PF_HIDDEN_D >> 7;
    constexpr int N_STAGES = PF_HIDDEN_D >> 6; // 64 stages of 64
    int n_w = w_end - w_beg;
    if (n_w <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int sh_s = 8 + tid4 * 2;
    int cp_r = tid >> 3, cp_c = tid & 7;

    __shared__ uint32_t s_lut[4][1024];
    __shared__ __nv_bfloat16 s_x[2][J_BLK][72];
    load_lut_signed16k(lut_i8, s_lut);
    __syncthreads();

    int total_tiles = n_w * 6; // 768 / 128 = 6 row-blocks!
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int w_idx = w_beg + (tile / 6);
        int tb = tile - (w_idx - w_beg) * 6;
        int u = work_u[w_idx];
        int j0 = work_j0[w_idx];
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= PF_NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        int tt_all = min(J_BLK, cnt - j0);
        int n_act_t = (tt_all + 7) >> 3;
        int r0 = tb * 128 + warp_id * 16 + gid;
        int r1 = r0 + 8;
        float gs = vq_gs[e_loc] * lut_sc;
        const uint4* pay0 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * PF_LATENT_D + r0) * N_G);
        const uint4* pay1 = reinterpret_cast<const uint4*>(vq_pay + ((int64_t)e_loc * PF_LATENT_D + r1) * N_G);
        const uint8_t* scp0 = vq_sc + ((int64_t)e_loc * PF_LATENT_D + r0) * N_SC;
        const uint8_t* scp1 = vq_sc + ((int64_t)e_loc * PF_LATENT_D + r1) * N_SC;

        bool cp_vld = (cp_r < tt_all);
        int cp_row = cp_vld ? (p0 + j0 + cp_r - p_base) : 0;
        const __nv_bfloat16* cp_src = h_pair + (int64_t)cp_row * PF_HIDDEN_D + cp_c * 8;

        if (cp_r < J_BLK) cp_async_cg_16(&s_x[0][cp_r][cp_c * 8], cp_src, cp_vld);
        cp_async_commit();

        float d0[NTILE], d1[NTILE], d2[NTILE], d3[NTILE];
        #pragma unroll
        for (int nt = 0; nt < NTILE; ++nt) d0[nt] = d1[nt] = d2[nt] = d3[nt] = 0.0f;

        uint4 c0_cur{}, c1_cur{};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        #pragma unroll 1
        for (int st = 0; st < N_STAGES; ++st) {
            int buf = st & 1;
            if (st + 1 < N_STAGES) {
                if (cp_r < J_BLK) cp_async_cg_16(&s_x[buf ^ 1][cp_r][cp_c * 8], cp_src + (st + 1) * 64, cp_vld);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            if ((st & 3) == 0) {
                c0_cur = __ldg(pay0 + st + tid4);
                c1_cur = __ldg(pay1 + st + tid4);
                int s_idx = st >> 1;
                sc0_pack = (uint32_t)scp0[s_idx] | ((uint32_t)scp0[s_idx + 1] << 8);
                sc1_pack = (uint32_t)scp1[s_idx] | ((uint32_t)scp1[s_idx + 1] << 8);
            }
            __syncthreads();

            int sb_b = (st >> 1) & 1;
            __half_raw hs0 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sc0_pack >> (sb_b * 8)) & 0xFFu), __NV_E4M3);
            __half_raw hs1 = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((sc1_pack >> (sb_b * 8)) & 0xFFu), __NV_E4M3);
            float sc0 = __half2float(*reinterpret_cast<__half*>(&hs0));
            float sc1 = __half2float(*reinterpret_cast<__half*>(&hs1));

            int src = (lane & ~3) | (st & 3);
            uint32_t c0w[4] = {
                __shfl_sync(0xffffffffu, c0_cur.x, src), __shfl_sync(0xffffffffu, c0_cur.y, src),
                __shfl_sync(0xffffffffu, c0_cur.z, src), __shfl_sync(0xffffffffu, c0_cur.w, src)};
            uint32_t c1w[4] = {
                __shfl_sync(0xffffffffu, c1_cur.x, src), __shfl_sync(0xffffffffu, c1_cur.y, src),
                __shfl_sync(0xffffffffu, c1_cur.z, src), __shfl_sync(0xffffffffu, c1_cur.w, src)};

            float t0[NTILE], t1[NTILE], t2[NTILE], t3[NTILE];
            #pragma unroll
            for (int nt = 0; nt < NTILE; ++nt) t0[nt] = t1[nt] = t2[nt] = t3[nt] = 0.0f;

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t a0 = lut_s16k_sh(c0w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                uint32_t a2 = lut_s16k_sh(c0w[q] >> 16,     tid4, sh_s, s_lut);
                uint32_t a1 = lut_s16k_sh(c1w[q] & 0xFFFFu, tid4, sh_s, s_lut);
                uint32_t a3 = lut_s16k_sh(c1w[q] >> 16,     tid4, sh_s, s_lut);
                int k_u32 = q * 8 + tid4;
                #pragma unroll
                for (int nt = 0; nt < NTILE; ++nt) {
                    if (nt < n_act_t) {
                        const uint32_t* xr = reinterpret_cast<const uint32_t*>(&s_x[buf][nt * 8 + gid][0]);
                        mma_m16n8k16_bf16(t0[nt], t1[nt], t2[nt], t3[nt], a0, a1, a2, a3, xr[k_u32], xr[k_u32 + 4]);
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILE; ++nt) {
                d0[nt] = fmaf(t0[nt], sc0, d0[nt]);
                d1[nt] = fmaf(t1[nt], sc0, d1[nt]);
                d2[nt] = fmaf(t2[nt], sc1, d2[nt]);
                d3[nt] = fmaf(t3[nt], sc1, d3[nt]);
            }
            __syncthreads();
        }

        int bc0 = tid4 * 2, bc1 = bc0 + 1;
        #pragma unroll
        for (int nt = 0; nt < NTILE; ++nt) {
            int jb = j0 + nt * 8;
            if (jb + bc0 < cnt) {
                int p = p0 + jb + bc0;
                float w = gs * pair_wt[p];
                y_all_out[(int64_t)p * PF_LATENT_D + r0] = d0[nt] * w;
                y_all_out[(int64_t)p * PF_LATENT_D + r1] = d2[nt] * w;
            }
            if (jb + bc1 < cnt) {
                int p = p0 + jb + bc1;
                float w = gs * pair_wt[p];
                y_all_out[(int64_t)p * PF_LATENT_D + r0] = d1[nt] * w;
                y_all_out[(int64_t)p * PF_LATENT_D + r1] = d3[nt] * w;
            }
        }
    }
}

template <int USE_LOCAL_ID, int NTILE>
__global__ void tc_mxfp4_pf_w1_kernel(
    const __nv_bfloat16* __restrict__ x_lat,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ work_u,
    const int32_t* __restrict__ work_j0,
    int w_beg, int w_end, int p_base,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const int32_t* __restrict__ local_id_ptr,
    __nv_bfloat16* __restrict__ h_pair_out
) {
    constexpr int J_BLK = 8 * NTILE;
    constexpr int IN_B = PF_LATENT_D >> 1, IN_S = PF_LATENT_D >> 5;
    constexpr int N_STAGES = PF_LATENT_D >> 6; // 12 stages of 64
    int n_w = w_end - w_beg;
    if (n_w <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int cp_r = tid >> 3, cp_c = tid & 7;
    __shared__ __nv_bfloat16 s_x[2][J_BLK][72];

    int total_tiles = n_w * 32; // 4096 / 128 = 32
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int w_idx = w_beg + (tile >> 5);
        int tb = tile & 31;
        int u = work_u[w_idx];
        int j0 = work_j0[w_idx];
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= PF_NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        int tt_all = min(J_BLK, cnt - j0);
        int n_act_t = (tt_all + 7) >> 3;
        int r0 = tb * 128 + warp_id * 16 + gid, r1 = r0 + 8;
        const uint8_t* p_w0 = mx_w + ((int64_t)e_loc * PF_HIDDEN_D + r0) * IN_B;
        const uint8_t* p_w1 = mx_w + ((int64_t)e_loc * PF_HIDDEN_D + r1) * IN_B;
        const uint8_t* p_s0 = mx_s + ((int64_t)e_loc * PF_HIDDEN_D + r0) * IN_S;
        const uint8_t* p_s1 = mx_s + ((int64_t)e_loc * PF_HIDDEN_D + r1) * IN_S;

        bool cp_vld = (cp_r < tt_all);
        int cp_tok = cp_vld ? pair_tok[p0 + j0 + cp_r] : 0;
        const __nv_bfloat16* cp_src = x_lat + (int64_t)cp_tok * PF_LATENT_D + cp_c * 8;

        if (cp_r < J_BLK) cp_async_cg_16(&s_x[0][cp_r][cp_c * 8], cp_src, cp_vld);
        cp_async_commit();

        float d0[NTILE], d1[NTILE], d2[NTILE], d3[NTILE];
        #pragma unroll
        for (int nt = 0; nt < NTILE; ++nt) d0[nt] = d1[nt] = d2[nt] = d3[nt] = 0.0f;

        uint4 w0{}, w1{};
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll 1
        for (int st = 0; st < N_STAGES; ++st) {
            int buf = st & 1;
            if (st + 1 < N_STAGES) {
                if (cp_r < J_BLK) cp_async_cg_16(&s_x[buf ^ 1][cp_r][cp_c * 8], cp_src + (st + 1) * 64, cp_vld);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            if ((st & 1) == 0) {
                int k0 = st * 64;
                w0 = __ldg(reinterpret_cast<const uint4*>(p_w0 + (k0 >> 1) + tid4 * 16));
                w1 = __ldg(reinterpret_cast<const uint4*>(p_w1 + (k0 >> 1) + tid4 * 16));
                s0 = ue8m0_to_f32(__ldg(p_s0 + (k0 >> 5) + tid4));
                s1 = ue8m0_to_f32(__ldg(p_s1 + (k0 >> 5) + tid4));
            }
            __syncthreads();

            int hf = st & 1;
            #pragma unroll
            for (int sb_l = 0; sb_l < 2; ++sb_l) {
                int src = (lane & ~3) | (hf * 2 + sb_l);
                uint32_t w0s[4] = {__shfl_sync(0xffffffffu, w0.x, src), __shfl_sync(0xffffffffu, w0.y, src),
                                   __shfl_sync(0xffffffffu, w0.z, src), __shfl_sync(0xffffffffu, w0.w, src)};
                uint32_t w1s[4] = {__shfl_sync(0xffffffffu, w1.x, src), __shfl_sync(0xffffffffu, w1.y, src),
                                   __shfl_sync(0xffffffffu, w1.z, src), __shfl_sync(0xffffffffu, w1.w, src)};
                float sc0 = __shfl_sync(0xffffffffu, s0, src);
                float sc1 = __shfl_sync(0xffffffffu, s1, src);
                int shf = tid4 * 8;
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    uint32_t a0 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 0] >> shf) & 0xFFu), sc0);
                    uint32_t a2 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 1] >> shf) & 0xFFu), sc0);
                    uint32_t a1 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 0] >> shf) & 0xFFu), sc1);
                    uint32_t a3 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 1] >> shf) & 0xFFu), sc1);
                    int k_u32 = sb_l * 16 + hh * 8 + tid4;
                    #pragma unroll
                    for (int nt = 0; nt < NTILE; ++nt) {
                        if (nt < n_act_t) {
                            const uint32_t* xr = reinterpret_cast<const uint32_t*>(&s_x[buf][nt * 8 + gid][0]);
                            mma_m16n8k16_bf16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, xr[k_u32], xr[k_u32 + 4]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        int bc0 = tid4 * 2, bc1 = bc0 + 1;
        #pragma unroll
        for (int nt = 0; nt < NTILE; ++nt) {
            int jb = j0 + nt * 8;
            if (jb + bc0 < cnt) {
                int dst = p0 + jb + bc0 - p_base;
                h_pair_out[(int64_t)dst * PF_HIDDEN_D + r0] = __float2bfloat16(clamped_relu2_bf16(d0[nt]));
                h_pair_out[(int64_t)dst * PF_HIDDEN_D + r1] = __float2bfloat16(clamped_relu2_bf16(d2[nt]));
            }
            if (jb + bc1 < cnt) {
                int dst = p0 + jb + bc1 - p_base;
                h_pair_out[(int64_t)dst * PF_HIDDEN_D + r0] = __float2bfloat16(clamped_relu2_bf16(d1[nt]));
                h_pair_out[(int64_t)dst * PF_HIDDEN_D + r1] = __float2bfloat16(clamped_relu2_bf16(d3[nt]));
            }
        }
    }
}

template <int USE_LOCAL_ID, int NTILE>
__global__ void tc_mxfp4_pf_w2_kernel(
    const __nv_bfloat16* __restrict__ h_pair,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ pair_start,
    const int32_t* __restrict__ pair_count,
    const float* __restrict__ pair_wt,
    const int32_t* __restrict__ work_u,
    const int32_t* __restrict__ work_j0,
    int w_beg, int w_end, int p_base,
    const uint8_t* __restrict__ mx_w,
    const uint8_t* __restrict__ mx_s,
    const int32_t* __restrict__ local_id_ptr,
    float* __restrict__ y_all_out
) {
    constexpr int J_BLK = 8 * NTILE;
    constexpr int IN_B = PF_HIDDEN_D >> 1, IN_S = PF_HIDDEN_D >> 5;
    constexpr int N_STAGES = PF_HIDDEN_D >> 6; // 64 stages of 64
    int n_w = w_end - w_beg;
    if (n_w <= 0) return;

    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int cp_r = tid >> 3, cp_c = tid & 7;
    __shared__ __nv_bfloat16 s_x[2][J_BLK][72];

    int total_tiles = n_w * 6; // 768 / 128 = 6
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int w_idx = w_beg + (tile / 6);
        int tb = tile - (w_idx - w_beg) * 6;
        int u = work_u[w_idx];
        int j0 = work_j0[w_idx];
        int e_global = uniq_e[u];
        if (e_global < 0 || e_global >= PF_NUM_E) continue;
        int e_loc = USE_LOCAL_ID ? local_id_ptr[e_global] : e_global;

        int p0 = pair_start[u], cnt = pair_count[u];
        int tt_all = min(J_BLK, cnt - j0);
        int n_act_t = (tt_all + 7) >> 3;
        int r0 = tb * 128 + warp_id * 16 + gid, r1 = r0 + 8;
        const uint8_t* p_w0 = mx_w + ((int64_t)e_loc * PF_LATENT_D + r0) * IN_B;
        const uint8_t* p_w1 = mx_w + ((int64_t)e_loc * PF_LATENT_D + r1) * IN_B;
        const uint8_t* p_s0 = mx_s + ((int64_t)e_loc * PF_LATENT_D + r0) * IN_S;
        const uint8_t* p_s1 = mx_s + ((int64_t)e_loc * PF_LATENT_D + r1) * IN_S;

        bool cp_vld = (cp_r < tt_all);
        int cp_row = cp_vld ? (p0 + j0 + cp_r - p_base) : 0;
        const __nv_bfloat16* cp_src = h_pair + (int64_t)cp_row * PF_HIDDEN_D + cp_c * 8;

        if (cp_r < J_BLK) cp_async_cg_16(&s_x[0][cp_r][cp_c * 8], cp_src, cp_vld);
        cp_async_commit();

        float d0[NTILE], d1[NTILE], d2[NTILE], d3[NTILE];
        #pragma unroll
        for (int nt = 0; nt < NTILE; ++nt) d0[nt] = d1[nt] = d2[nt] = d3[nt] = 0.0f;

        uint4 w0{}, w1{};
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll 1
        for (int st = 0; st < N_STAGES; ++st) {
            int buf = st & 1;
            if (st + 1 < N_STAGES) {
                if (cp_r < J_BLK) cp_async_cg_16(&s_x[buf ^ 1][cp_r][cp_c * 8], cp_src + (st + 1) * 64, cp_vld);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            if ((st & 1) == 0) {
                int k0 = st * 64;
                w0 = __ldg(reinterpret_cast<const uint4*>(p_w0 + (k0 >> 1) + tid4 * 16));
                w1 = __ldg(reinterpret_cast<const uint4*>(p_w1 + (k0 >> 1) + tid4 * 16));
                s0 = ue8m0_to_f32(__ldg(p_s0 + (k0 >> 5) + tid4));
                s1 = ue8m0_to_f32(__ldg(p_s1 + (k0 >> 5) + tid4));
            }
            __syncthreads();

            int hf = st & 1;
            #pragma unroll
            for (int sb_l = 0; sb_l < 2; ++sb_l) {
                int src = (lane & ~3) | (hf * 2 + sb_l);
                uint32_t w0s[4] = {__shfl_sync(0xffffffffu, w0.x, src), __shfl_sync(0xffffffffu, w0.y, src),
                                   __shfl_sync(0xffffffffu, w0.z, src), __shfl_sync(0xffffffffu, w0.w, src)};
                uint32_t w1s[4] = {__shfl_sync(0xffffffffu, w1.x, src), __shfl_sync(0xffffffffu, w1.y, src),
                                   __shfl_sync(0xffffffffu, w1.z, src), __shfl_sync(0xffffffffu, w1.w, src)};
                float sc0 = __shfl_sync(0xffffffffu, s0, src);
                float sc1 = __shfl_sync(0xffffffffu, s1, src);
                int shf = tid4 * 8;
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    uint32_t a0 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 0] >> shf) & 0xFFu), sc0);
                    uint32_t a2 = pack_fp4x2_sc_bf16x2((uint8_t)((w0s[hh * 2 + 1] >> shf) & 0xFFu), sc0);
                    uint32_t a1 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 0] >> shf) & 0xFFu), sc1);
                    uint32_t a3 = pack_fp4x2_sc_bf16x2((uint8_t)((w1s[hh * 2 + 1] >> shf) & 0xFFu), sc1);
                    int k_u32 = sb_l * 16 + hh * 8 + tid4;
                    #pragma unroll
                    for (int nt = 0; nt < NTILE; ++nt) {
                        if (nt < n_act_t) {
                            const uint32_t* xr = reinterpret_cast<const uint32_t*>(&s_x[buf][nt * 8 + gid][0]);
                            mma_m16n8k16_bf16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, xr[k_u32], xr[k_u32 + 4]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        int bc0 = tid4 * 2, bc1 = bc0 + 1;
        #pragma unroll
        for (int nt = 0; nt < NTILE; ++nt) {
            int jb = j0 + nt * 8;
            if (jb + bc0 < cnt) {
                int p = p0 + jb + bc0;
                float w = pair_wt[p];
                y_all_out[(int64_t)p * PF_LATENT_D + r0] = d0[nt] * w;
                y_all_out[(int64_t)p * PF_LATENT_D + r1] = d2[nt] * w;
            }
            if (jb + bc1 < cnt) {
                int p = p0 + jb + bc1;
                float w = pair_wt[p];
                y_all_out[(int64_t)p * PF_LATENT_D + r0] = d1[nt] * w;
                y_all_out[(int64_t)p * PF_LATENT_D + r1] = d3[nt] * w;
            }
        }
    }
}

__global__ void moe_pf_reduce_norm_kernel(
    const float* __restrict__ y_all,
    const int32_t* __restrict__ tok_pairs,
    const __nv_bfloat16* __restrict__ r_norm_w,
    __nv_bfloat16* __restrict__ out_normed,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 256
    __shared__ float s_y[PF_LATENT_D];
    __shared__ float s_w[8];
    int32_t p_ids[PF_TOPK];
    #pragma unroll
    for (int k = 0; k < PF_TOPK; ++k) p_ids[k] = tok_pairs[(int64_t)t * PF_TOPK + k];
    float lsum = 0.0f;
    for (int d = tid; d < PF_LATENT_D; d += 256) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < PF_TOPK; ++k) {
            int p = p_ids[k];
            if (p >= 0) acc += y_all[(int64_t)p * PF_LATENT_D + d];
        }
        s_y[d] = acc;
        lsum = fmaf(acc, acc, lsum);
    }
    lsum = warp_sum(lsum);
    if ((tid & 31) == 0) s_w[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / (float)PF_LATENT_D + PF_NORM_EPS);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int d = tid; d < PF_LATENT_D; d += 256) {
        out_normed[(int64_t)t * PF_LATENT_D + d] =
            __float2bfloat16(__bfloat162float(__float2bfloat16(s_y[d] * inv)) * __bfloat162float(r_norm_w[d]));
    }
}

// ---------------------------------------------------------------------------
// 4. IEEE-Exact FP32 bv=4 GDP Prefill (ZERO --use_fast_math!)
// ---------------------------------------------------------------------------
__global__ void gdp_pf_conv_silu_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ conv_w, // [16896, 4]
    const __nv_bfloat16* __restrict__ conv_state, // [16896, 3] read-only here!
    __nv_bfloat16* __restrict__ qkv_c,        // [T, 16896]
    int T, int n_tc
) {
    int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= PF_CONV_DIM) return;
    int t_len = (T + n_tc - 1) / n_tc;
    int t_beg = blockIdx.y * t_len;
    int t_end = min(T, t_beg + t_len);
    if (t_beg >= t_end) return;

    const __nv_bfloat16* cs = conv_state + c * 3;
    const __nv_bfloat16* cw = conv_w + c * 4;
    float w0 = __bfloat162float(cw[0]);
    float w1 = __bfloat162float(cw[1]);
    float w2 = __bfloat162float(cw[2]);
    float w3 = __bfloat162float(cw[3]);
    const __nv_bfloat16* src;
    int src_stride, src_col;
    if (c < PF_Q_DIM) {
        src = q_in; src_stride = PF_Q_DIM; src_col = c;
    } else if (c < PF_Q_DIM + PF_K_DIM) {
        src = k_in; src_stride = PF_K_DIM; src_col = c - PF_Q_DIM;
    } else {
        src = v_in; src_stride = PF_V_DIM_TOT; src_col = c - PF_Q_DIM - PF_K_DIM;
    }
    auto get_v = [&](int pos) -> float {
        return (pos < 0) ? __bfloat162float(cs[pos + 3]) : __bfloat162float(src[(int64_t)pos * src_stride + src_col]);
    };
    float s0 = get_v(t_beg - 3);
    float s1 = get_v(t_beg - 2);
    float s2 = get_v(t_beg - 1);
    for (int t = t_beg; t < t_end; ++t) {
        float xn = __bfloat162float(src[(int64_t)t * src_stride + src_col]);
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xn * w3)));
        qkv_c[(int64_t)t * PF_CONV_DIM + c] = __float2bfloat16(silu_f(acc));
        s0 = s1; s1 = s2; s2 = xn;
    }
}

__global__ void gdp_pf_conv_state_update_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ conv_state,
    int T
) {
    int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= PF_CONV_DIM) return;
    __nv_bfloat16* cs = conv_state + c * 3;
    const __nv_bfloat16* src;
    int src_stride, src_col;
    if (c < PF_Q_DIM) {
        src = q_in; src_stride = PF_Q_DIM; src_col = c;
    } else if (c < PF_Q_DIM + PF_K_DIM) {
        src = k_in; src_stride = PF_K_DIM; src_col = c - PF_Q_DIM;
    } else {
        src = v_in; src_stride = PF_V_DIM_TOT; src_col = c - PF_Q_DIM - PF_K_DIM;
    }
    auto get_v = [&](int pos) -> __nv_bfloat16 {
        return (pos < 0) ? cs[pos + 3] : src[(int64_t)pos * src_stride + src_col];
    };
    __nv_bfloat16 n0 = get_v(T - 3);
    __nv_bfloat16 n1 = get_v(T - 2);
    __nv_bfloat16 n2 = get_v(T - 1);
    cs[0] = n0; cs[1] = n1; cs[2] = n2;
}

__global__ void gdp_pf_l2norm_qk_kernel(
    const __nv_bfloat16* __restrict__ qkv_c,
    __half* __restrict__ q_norm_h16, // [T, 24, 128] aliases ws.gdp_q
    __half* __restrict__ k_norm_h16, // [T, 24, 3, 128] aliases ws.gdp_k
    int T
) {
    // Grid: (T, 24), Block: 128 (warp 0 = q, warps 1..3 = k[0..2]) -> ZERO barriers!
    int t = blockIdx.x;
    int ih = blockIdx.y;
    if (t >= T) return;
    int w = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int k0 = lane * 4;
    const __nv_bfloat16* src = (w == 0)
        ? (qkv_c + (int64_t)t * PF_CONV_DIM + ih * PF_QK_D + k0)
        : (qkv_c + (int64_t)t * PF_CONV_DIM + PF_Q_DIM + (ih * PF_HH + (w - 1)) * PF_QK_D + k0);
    float v0 = __bfloat162float(src[0]), v1 = __bfloat162float(src[1]);
    float v2 = __bfloat162float(src[2]), v3 = __bfloat162float(src[3]);
    float ss = warp_sum(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
    float inv = rsqrtf(ss + PF_QK_EPS) * ((w == 0) ? kInvSqrt128 : 1.0f);
    __half2 h0 = __floats2half2_rn(v0 * inv, v1 * inv);
    __half2 h1 = __floats2half2_rn(v2 * inv, v3 * inv);
    uint2 u{ *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1) };
    if (w == 0) {
        *reinterpret_cast<uint2*>(q_norm_h16 + ((int64_t)t * PF_V_HEADS + ih) * PF_QK_D + k0) = u;
    } else {
        *reinterpret_cast<uint2*>(k_norm_h16 + (((int64_t)t * PF_V_HEADS + ih) * PF_HH + (w - 1)) * PF_QK_D + k0) = u;
    }
}

__global__ void gdp_pf_g_beta_kernel(
    const __nv_bfloat16* __restrict__ dec_in,
    const __nv_bfloat16* __restrict__ beta_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int T
) {
    int t = blockIdx.x * 16 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (t >= T) return;
    if (lane < PF_V_HEADS) {
        float xd = __bfloat162float(dec_in[(int64_t)t * PF_V_HEADS + lane]) + dt_bias[lane];
        float sp = (xd <= 20.0f) ? logf(1.0f + expf(xd)) : xd;
        g_out[(int64_t)t * PF_V_HEADS + lane] = -expf(a_log[lane]) * sp;
        #pragma unroll
        for (int j = 0; j < PF_HH; ++j) {
            float bv = __bfloat162float(beta_in[(int64_t)t * (PF_V_HEADS * PF_HH) + lane * PF_HH + j]);
            beta_out[(int64_t)t * (PF_V_HEADS * PF_HH) + lane * PF_HH + j] = 1.0f / (1.0f + expf(-bv));
        }
    }
}

// Zero-SMEM, Zero-Barrier, Dual-V-Row IEEE-Exact FP32 GDP Recurrence!
// Grid: (16, 24) = 384 CTAs, Block: 64 threads (2 warps/CTA, 2 v_rows/warp -> 8 floats/lane, 0 B SMEM!)
__global__ void gdp_pf_bv4_kernel(
    const __half* __restrict__ q_norm_h16, // [T, 24, 128]
    const __half* __restrict__ k_norm_h16, // [T, 24, 3, 128]
    const __nv_bfloat16* __restrict__ qkv_c,
    const float* __restrict__ g_ptr,
    const float* __restrict__ beta_ptr,
    float* __restrict__ ssm_state,         // [24, 64, 128] FP32
    __nv_bfloat16* __restrict__ o_out,     // [T, 24, 64]
    int T, int negctrl_decay_all_substeps
) {
    int v_blk = blockIdx.x; // 0..15 -> vr_base = v_blk * 4
    int ih = blockIdx.y;    // 0..23
    int tid = threadIdx.x;  // 64
    int warp_id = tid >> 5; // 0..1
    int lane = tid & 31;    // 0..31
    int vr0 = v_blk * 4 + warp_id * 2;
    int vr1 = vr0 + 1;
    int k0 = lane * 4;

    float* s_base0 = ssm_state + (ih * PF_V_D + vr0) * PF_QK_D;
    float* s_base1 = ssm_state + (ih * PF_V_D + vr1) * PF_QK_D;
    float4 hA = *reinterpret_cast<const float4*>(s_base0 + k0);
    float4 hB = *reinterpret_cast<const float4*>(s_base1 + k0);

    auto load_f4_h16 = [](const __half* ptr) -> float4 {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr));
        float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&u.x));
        float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    auto load_step = [&](int t, float4& q, float4 k[PF_HH], float vA[PF_HH], float vB[PF_HH], float& g, float bt[PF_HH]) {
        q = load_f4_h16(q_norm_h16 + ((int64_t)t * PF_V_HEADS + ih) * PF_QK_D + k0);
        const __half* kb = k_norm_h16 + (int64_t)t * (PF_V_HEADS * PF_HH * PF_QK_D) + ih * (PF_HH * PF_QK_D) + k0;
        const __nv_bfloat16* vb = qkv_c + (int64_t)t * PF_CONV_DIM + PF_Q_DIM + PF_K_DIM + ih * (PF_HH * PF_V_D);
        g = __ldg(g_ptr + (int64_t)t * PF_V_HEADS + ih);
        const float* bp = beta_ptr + (int64_t)t * (PF_V_HEADS * PF_HH) + ih * PF_HH;
        #pragma unroll
        for (int j = 0; j < PF_HH; ++j) {
            k[j] = load_f4_h16(kb + j * PF_QK_D);
            vA[j] = __bfloat162float(__ldg(vb + j * PF_V_D + vr0));
            vB[j] = __bfloat162float(__ldg(vb + j * PF_V_D + vr1));
            bt[j] = __ldg(bp + j);
        }
    };

    if (T <= 0) return;
    float4 qc, kc[PF_HH], qn, kn[PF_HH];
    float vAc[PF_HH], vBc[PF_HH], vAn[PF_HH], vBn[PF_HH], gc, gn, btc[PF_HH], btn[PF_HH];
    load_step(0, qc, kc, vAc, vBc, gc, btc);

    for (int t = 0; t < T; ++t) {
        if (t + 1 < T) load_step(t + 1, qn, kn, vAn, vBn, gn, btn);
        float dec = expf(gc);
        hA.x *= dec; hA.y *= dec; hA.z *= dec; hA.w *= dec;
        hB.x *= dec; hB.y *= dec; hB.z *= dec; hB.w *= dec;
        #pragma unroll
        for (int j = 0; j < PF_HH; ++j) {
            if (negctrl_decay_all_substeps && j > 0) {
                hA.x *= dec; hA.y *= dec; hA.z *= dec; hA.w *= dec;
                hB.x *= dec; hB.y *= dec; hB.z *= dec; hB.w *= dec;
            }
            float4 k4 = kc[j];
            float pA = fmaf(hA.x, k4.x, fmaf(hA.y, k4.y, fmaf(hA.z, k4.z, hA.w * k4.w)));
            float pB = fmaf(hB.x, k4.x, fmaf(hB.y, k4.y, fmaf(hB.z, k4.z, hB.w * k4.w)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                pA += __shfl_xor_sync(0xffffffffu, pA, o);
                pB += __shfl_xor_sync(0xffffffffu, pB, o);
            }
            float dA = (vAc[j] - pA) * btc[j];
            float dB = (vBc[j] - pB) * btc[j];
            hA.x = fmaf(dA, k4.x, hA.x); hA.y = fmaf(dA, k4.y, hA.y); hA.z = fmaf(dA, k4.z, hA.z); hA.w = fmaf(dA, k4.w, hA.w);
            hB.x = fmaf(dB, k4.x, hB.x); hB.y = fmaf(dB, k4.y, hB.y); hB.z = fmaf(dB, k4.z, hB.z); hB.w = fmaf(dB, k4.w, hB.w);
        }
        float oA = fmaf(hA.x, qc.x, fmaf(hA.y, qc.y, fmaf(hA.z, qc.z, hA.w * qc.w)));
        float oB = fmaf(hB.x, qc.x, fmaf(hB.y, qc.y, fmaf(hB.z, qc.z, hB.w * qc.w)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            oA += __shfl_xor_sync(0xffffffffu, oA, o);
            oB += __shfl_xor_sync(0xffffffffu, oB, o);
        }
        if (lane == 0) {
            int64_t base = ((int64_t)t * PF_V_HEADS + ih) * PF_V_D;
            o_out[base + vr0] = __float2bfloat16(oA);
            o_out[base + vr1] = __float2bfloat16(oB);
        }
        qc = qn; gc = gn;
        #pragma unroll
        for (int j = 0; j < PF_HH; ++j) {
            kc[j] = kn[j]; vAc[j] = vAn[j]; vBc[j] = vBn[j]; btc[j] = btn[j];
        }
    }
    *reinterpret_cast<float4*>(s_base0 + k0) = hA;
    *reinterpret_cast<float4*>(s_base1 + k0) = hB;
}

__global__ void rms_norm_gated_64_pf_kernel(
    const __nv_bfloat16* __restrict__ o_in,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ o_out,
    int T
) {
    int ih = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x; // 64 threads
    int off = (t * PF_V_HEADS + ih) * PF_V_D + tid;
    float ov = __bfloat162float(o_in[off]);
    float gv = __bfloat162float(gate[off]);
    float og = ov * silu_f(gv);
    float sm = warp_sum(og * og);
    __shared__ float s_r[2];
    if ((tid & 31) == 0) s_r[tid >> 5] = sm;
    __syncthreads();
    float inv = rsqrtf((s_r[0] + s_r[1]) * (1.0f / 64.0f) + PF_NORM_EPS);
    o_out[off] = __float2bfloat16(og * inv * __bfloat162float(o_norm_w[ih * PF_V_D + tid]));
}

// ---------------------------------------------------------------------------
// 5. Native sm_120a DSA FP8 & ZL2 Prefill Kernels
// ---------------------------------------------------------------------------
__global__ void dsa_pf_scale_widx_kernel(float* __restrict__ wi, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) wi[i] *= scale;
}

__global__ void dsa_pf_quant_append_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ qi_in,
    const __nv_bfloat16* __restrict__ ki_in,
    const float* __restrict__ wi_in,
    uint8_t* __restrict__ qif8_out,
    float* __restrict__ wi_out,
    uint8_t* __restrict__ kf8_pool, float* __restrict__ ks_pool,
    uint8_t* __restrict__ vf8_pool, float* __restrict__ vs_pool,
    uint8_t* __restrict__ ikf8_pool, float* __restrict__ iks_pool,
    const int32_t* __restrict__ page_tbl,
    int start_pos, int T, int do_append
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 128
    int warp_id = tid >> 5;
    int lane = tid & 31;

    // 1. q_idx FP8 upward-pow2 UE8M0
    for (int h = 0; h < PF_IDX_H; ++h) {
        float qv = __bfloat162float(qi_in[((int64_t)t * PF_IDX_H + h) * PF_IDX_D + tid]);
        float am = warp_max(fabsf(qv));
        __shared__ float sm[4];
        if (lane == 0) sm[warp_id] = am;
        __syncthreads();
        float g = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float sb = ue8m0_up_scale(fmaxf(g, 1e-10f));
        float fq = fminf(fmaxf(qv / sb, -448.0f), 448.0f);
        qif8_out[((int64_t)t * PF_IDX_H + h) * PF_IDX_D + tid] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(fq, __NV_SATFINITE, __NV_E4M3));
        if (tid == 0) wi_out[(int64_t)t * PF_IDX_H + h] = wi_in[(int64_t)t * PF_IDX_H + h] * sb;
        __syncthreads();
    }
    if (!do_append) return;

    int pos = start_pos + t;
    int64_t pp = (int64_t)page_tbl[pos >> 6];
    int64_t row = pp * 64 + (pos & 63);
    __shared__ float sm2[4];
    auto quant_store_128 = [&](const __nv_bfloat16* src, uint8_t* dst, float* dst_s, bool clamp_eps) {
        float val = __bfloat162float(src[tid]);
        float am = warp_max(fabsf(val));
        if (lane == 0) sm2[warp_id] = am;
        __syncthreads();
        float g = fmaxf(fmaxf(sm2[0], sm2[1]), fmaxf(sm2[2], sm2[3]));
        float sb = ue8m0_up_scale(clamp_eps ? fmaxf(g, 1e-10f) : g);
        float inv = (sb == 0.0f) ? 0.0f : (1.0f / sb);
        float fq = fminf(fmaxf(val * inv, -448.0f), 448.0f);
        dst[tid] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fq, __NV_SATFINITE, __NV_E4M3));
        if (tid == 0) dst_s[0] = sb;
        __syncthreads();
    };
    quant_store_128(k_in + (int64_t)t * PF_DSA_D,       kf8_pool + row * PF_DSA_D,       ks_pool + row * 2, false);
    quant_store_128(k_in + (int64_t)t * PF_DSA_D + 128, kf8_pool + row * PF_DSA_D + 128, ks_pool + row * 2 + 1, false);
    quant_store_128(v_in + (int64_t)t * PF_DSA_D,       vf8_pool + row * PF_DSA_D,       vs_pool + row * 2, false);
    quant_store_128(v_in + (int64_t)t * PF_DSA_D + 128, vf8_pool + row * PF_DSA_D + 128, vs_pool + row * 2 + 1, false);
    quant_store_128(ki_in + (int64_t)t * PF_IDX_D,      ikf8_pool + row * PF_IDX_D,      iks_pool + row, true);
}

__global__ void zl2_pf_quant_append_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    const __nv_bfloat16* __restrict__ ki_new,
    const __nv_bfloat16* __restrict__ rht_t,
    const float* __restrict__ gvq_f32,
    const float* __restrict__ gvq_n2,
    int16_t* __restrict__ pk_code, __half* __restrict__ pk_sc,
    int16_t* __restrict__ pv_code, __half* __restrict__ pv_sc,
    int16_t* __restrict__ pik_code, __half* __restrict__ pik_sc,
    uint8_t* __restrict__ hkf8, float* __restrict__ hks,
    uint8_t* __restrict__ hvf8, float* __restrict__ hvs,
    int32_t* __restrict__ hlp,
    const int32_t* __restrict__ page_tbl,
    int slot, int li_d, int num_dsa, int start_pos, int T
) {
    // 1 CTA/token, 512 threads = 16 warps (reuses exact zl2_quant_append_1tok math + HotFP8 for tail 4 pages!)
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int pos = start_pos + t;
    int lp = pos >> 6;
    int off = pos & 63;
    int64_t pp = (int64_t)page_tbl[lp];
    int64_t row = pp * 64 + off;
    int end_lp = (start_pos + T - 1) >> 6;
    bool write_hot = (lp == 0) || (lp >= end_lp - 2);

    __shared__ float s_rot[5][128];
    __shared__ float s_fwht[128];
    __shared__ float s_in[5][128];
    __shared__ __half s_sc[5];
    __shared__ float s_gvq[256 * 8];
    __shared__ float s_n2[256];
    __shared__ float s_amax[4];
    __shared__ float s_sq[5][4];

    for (int i = tid; i < 256 * 8; i += 512) s_gvq[i] = gvq_f32[i];
    if (tid < 256) s_n2[tid] = gvq_n2[tid];
    if (tid < 256) {
        s_in[tid >> 7][tid & 127] = __bfloat162float(k_new[(int64_t)t * PF_DSA_D + tid]);
        s_in[2 + (tid >> 7)][tid & 127] = __bfloat162float(v_new[(int64_t)t * PF_DSA_D + tid]);
    } else if (tid < 384) {
        s_in[4][tid - 256] = __bfloat162float(ki_new[(int64_t)t * PF_IDX_D + (tid - 256)]);
    }
    __syncthreads();

    if (write_hot) {
        int hslot = (lp == 0) ? 0 : (1 + (lp % 3));
        int64_t h_row = (((int64_t)slot * num_dsa + li_d) * 4 + hslot) * 64 + off;
        int blk = tid >> 7, d = tid & 127;
        float val = s_in[blk][d];
        float am = warp_max(fabsf(val));
        __shared__ float s_wm[4][4];
        if (lane == 0) s_wm[blk][d >> 5] = am;
        __syncthreads();
        if (d == 0) {
            float g = fmaxf(fmaxf(s_wm[blk][0], s_wm[blk][1]), fmaxf(s_wm[blk][2], s_wm[blk][3]));
            s_amax[blk] = ue8m0_up_scale(fmaxf(g, 1e-10f));
        }
        __syncthreads();
        float sc_f8 = s_amax[blk];
        float qv = fminf(fmaxf(val / sc_f8, -448.0f), 448.0f);
        uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
        if (blk < 2) hkf8[h_row * PF_DSA_D + blk * 128 + d] = q8;
        else hvf8[h_row * PF_DSA_D + (blk - 2) * 128 + d] = q8;
        if (d == 0) {
            if (blk < 2) hks[h_row * 2 + blk] = sc_f8;
            else hvs[h_row * 2 + (blk - 2)] = sc_f8;
        }
        if (li_d == 0 && tid == 0) hlp[slot * 4 + hslot] = lp;
    }

    // Exact 7-stage Sylvester FWHT-128 for all 5 blocks sequentially using threads 0..127
    for (int blk = 0; blk < 5; ++blk) {
        if (tid < 128) {
            float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
            float v = s_in[blk][tid] * sgn;
            fwht128_in_cta(v, tid, s_fwht);
            s_rot[blk][tid] = v * kInvSqrt128;
        } else {
            // Keep CTA barriers aligned across all 512 threads!
            __syncthreads();
            __syncthreads();
            __syncthreads();
        }
        __syncthreads();
    }

    // RMS/128 scale per block
    for (int blk = 0; blk < 5; ++blk) {
        if (tid < 128) {
            float v = s_rot[blk][tid];
            float sm = warp_sum(v * v);
            if (lane == 0) s_sq[blk][tid >> 5] = sm;
        }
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

    // Nearest-codeword search across all 5 x 16 = 80 8-dim vectors (1 warp per vector!)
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
        float bv = -1e30f;
        int bi = 0;
        #pragma unroll
        for (int c = lane; c < 256; c += 32) {
            const float* cv = s_gvq + c * 8;
            float dot = fmaf(xa[0], cv[0], fmaf(xa[1], cv[1], fmaf(xa[2], cv[2], fmaf(xa[3], cv[3],
                        fmaf(xa[4], cv[4], fmaf(xa[5], cv[5], fmaf(xa[6], cv[6], xa[7] * cv[7])))))));
            float sc = dot - 0.5f * s_n2[c];
            if (sc > bv) { bv = sc; bi = c; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            int16_t packed = static_cast<int16_t>((bi & 0xFF) | ((int)(nm & 0xFFu) << 8));
            if (blk == 0) pk_code[row * 32 + warp_id] = packed;
            else if (blk == 1) pk_code[row * 32 + 16 + warp_id] = packed;
            else if (blk == 2) pv_code[row * 32 + warp_id] = packed;
            else if (blk == 3) pv_code[row * 32 + 16 + warp_id] = packed;
            else pik_code[row * 16 + warp_id] = packed;
        }
    }
}

__global__ void zl2_pf_update_boxes_kernel(
    const __nv_bfloat16* __restrict__ ki_new,
    const __nv_bfloat16* __restrict__ rht_t,
    __half* __restrict__ bmin, __half* __restrict__ bmax,
    const int32_t* __restrict__ page_tbl,
    int start_pos, int T, int lp_beg, int n_lp
) {
    // 1 CTA per touched logical page, 128 threads -> deterministic min/max across page tokens!
    int idx = blockIdx.x;
    if (idx >= n_lp) return;
    int lp = lp_beg + idx;
    int tid = threadIdx.x;
    int64_t pp = (int64_t)page_tbl[lp];
    int p_start = max(start_pos, lp * 64);
    int p_end = min(start_pos + T, (lp + 1) * 64);
    bool init = (p_start == lp * 64);
    float mn = init ? 1e30f : __half2float(bmin[pp * PF_IDX_D + tid]);
    float mx = init ? -1e30f : __half2float(bmax[pp * PF_IDX_D + tid]);
    __shared__ float s_fwht[128];
    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    for (int pos = p_start; pos < p_end; ++pos) {
        int t = pos - start_pos;
        float v = __bfloat162float(ki_new[(int64_t)t * PF_IDX_D + tid]) * sgn;
        fwht128_in_cta(v, tid, s_fwht);
        float kr = v * kInvSqrt128;
        mn = fminf(mn, kr);
        mx = fmaxf(mx, kr);
        __syncthreads();
    }
    bmin[pp * PF_IDX_D + tid] = __float2half(mn);
    bmax[pp * PF_IDX_D + tid] = __float2half(mx);
}

__global__ void dsa_pf_fp8_indexer_kernel(
    const uint8_t* __restrict__ q_if8,
    const float* __restrict__ w_i,
    const uint8_t* __restrict__ ikf8_pool,
    const float* __restrict__ iks_pool,
    const int32_t* __restrict__ page_tbl,
    float* __restrict__ scores,
    int cur_start, int cur_end, int c_len, int apply_causal
) {
    int lp = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; // 64 threads = 1 page
    if (t >= c_len) return;
    __shared__ uint8_t s_q[4][PF_IDX_D];
    __shared__ float s_w[4];
    for (int i = tid; i < 4 * (PF_IDX_D / 4); i += 64) {
        reinterpret_cast<uint32_t*>(&s_q[0][0])[i] = reinterpret_cast<const uint32_t*>(q_if8 + (int64_t)t * 4 * PF_IDX_D)[i];
    }
    if (tid < 4) s_w[tid] = w_i[(int64_t)t * 4 + tid];
    __syncthreads();

    int k_pos = lp * 64 + tid;
    if (k_pos >= cur_end) return;
    int q_pos = cur_start + t;
    if (apply_causal && k_pos > q_pos) {
        scores[(int64_t)t * cur_end + k_pos] = -INFINITY;
        return;
    }
    int64_t pp = (int64_t)page_tbl[lp];
    const uint4* kr4 = reinterpret_cast<const uint4*>(ikf8_pool + (pp * 64 + tid) * PF_IDX_D);
    float ks = iks_pool[pp * 64 + tid];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int c = 0; c < PF_IDX_D / 16; ++c) {
        uint4 kv = kr4[c];
        const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
        uint4 qv0 = reinterpret_cast<const uint4*>(&s_q[0][0])[c];
        uint4 qv1 = reinterpret_cast<const uint4*>(&s_q[1][0])[c];
        uint4 qv2 = reinterpret_cast<const uint4*>(&s_q[2][0])[c];
        uint4 qv3 = reinterpret_cast<const uint4*>(&s_q[3][0])[c];
        const uint32_t qw0[4] = {qv0.x, qv0.y, qv0.z, qv0.w};
        const uint32_t qw1[4] = {qv1.x, qv1.y, qv1.z, qv1.w};
        const uint32_t qw2[4] = {qv2.x, qv2.y, qv2.z, qv2.w};
        const uint32_t qw3[4] = {qv3.x, qv3.y, qv3.z, qv3.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int sh = p * 16;
                __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((kw[u] >> sh) & 0xFFFFu), __NV_E4M3);
                float2 kf = __half22float2(*reinterpret_cast<__half2*>(&kh));
                __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((qw0[u] >> sh) & 0xFFFFu), __NV_E4M3);
                __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((qw1[u] >> sh) & 0xFFFFu), __NV_E4M3);
                __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((qw2[u] >> sh) & 0xFFFFu), __NV_E4M3);
                __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)((qw3[u] >> sh) & 0xFFFFu), __NV_E4M3);
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
                float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&h2));
                float2 f3 = __half22float2(*reinterpret_cast<__half2*>(&h3));
                d0 = fmaf(kf.x, f0.x, fmaf(kf.y, f0.y, d0));
                d1 = fmaf(kf.x, f1.x, fmaf(kf.y, f1.y, d1));
                d2 = fmaf(kf.x, f2.x, fmaf(kf.y, f2.y, d2));
                d3 = fmaf(kf.x, f3.x, fmaf(kf.y, f3.y, d3));
            }
        }
    }
    scores[(int64_t)t * cur_end + k_pos] =
        (s_w[0] * fmaxf(d0, 0.0f) + s_w[1] * fmaxf(d1, 0.0f) + s_w[2] * fmaxf(d2, 0.0f) + s_w[3] * fmaxf(d3, 0.0f)) * ks;
}

__device__ __forceinline__ uint32_t pack_bf16_pair(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    uint16_t a = *reinterpret_cast<const uint16_t*>(&lo);
    uint16_t b = *reinterpret_cast<const uint16_t*>(&hi);
    return (uint32_t)a | ((uint32_t)b << 16);
}

// Tensor-Core mma.m16n8k16 FP8 Sparse-MQA Prefill (128 thr, BN=32, 28.4 KB SMEM -> 3 CTAs/SM!)
// Cooperative 1x K/V dequant (kills 16x redundant loads!) + exact online softmax.
__global__ void dsa_pf_fp8_mqa_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kf8_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ vf8_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ page_tbl,
    const int32_t* __restrict__ topk_opt, // nullptr => dense [0, cur_end)
    __nv_bfloat16* __restrict__ ao_out,
    int cur_start, int cur_end, int c_len, int k_sel, int apply_causal
) {
    int t = blockIdx.x;
    if (t >= c_len) return;
    int tid = threadIdx.x; // 128 = 4 warps
    int warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int q_pos = cur_start + t;
    int n_iter = (topk_opt != nullptr) ? k_sel : cur_end;
    int half_idx = (lane >= 16) ? 1 : 0;

    __shared__ __nv_bfloat16 s_q[16][264];   // 8,448 B
    __shared__ __nv_bfloat16 s_kv[32][264];  // 16,896 B
    __shared__ float s_s[16][32];            // 2,048 B
    __shared__ __nv_bfloat16 s_p[16][32];    // 1,024 B
    __shared__ float s_emax[16], s_esum[16], s_re[16];
    __shared__ int32_t s_idx[32];

    for (int h = warp_id; h < 16; h += 4) {
        *reinterpret_cast<uint4*>(&s_q[h][lane * 8]) =
            *reinterpret_cast<const uint4*>(q + ((int64_t)t * PF_DSA_QH + h) * PF_DSA_D + lane * 8);
    }
    if (tid < 16) { s_emax[tid] = -INFINITY; s_esum[tid] = 0.0f; s_re[tid] = 0.0f; }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int nc = 0; nc < 8; ++nc) acc[nc][0] = acc[nc][1] = acc[nc][2] = acc[nc][3] = 0.0f;

    int w_n0 = warp_id * 8;
    int w_d0 = warp_id * 64;

    for (int j0 = 0; j0 < n_iter; j0 += 32) {
        if (tid < 32) {
            int j = j0 + tid;
            int idx = -1;
            if (j < n_iter) {
                int cand = (topk_opt != nullptr) ? topk_opt[(int64_t)t * k_sel + j] : j;
                if (cand >= 0 && cand < cur_end && (!apply_causal || cand <= q_pos)) idx = cand;
            }
            s_idx[tid] = idx;
        }
        __syncthreads();

        // Cooperative 1x load & dequant K[32, 256] -> s_kv
        for (int r = warp_id; r < 32; r += 4) {
            int idx = s_idx[r];
            __nv_bfloat162 b2[4];
            if (idx >= 0) {
                int64_t pp = (int64_t)page_tbl[idx >> 6];
                int64_t row = pp * 64 + (idx & 63);
                float ks = ks_pool[row * 2 + half_idx];
                uint2 kv = *reinterpret_cast<const uint2*>(kf8_pool + row * PF_DSA_D + lane * 8);
                uint32_t kw[2] = {kv.x, kv.y};
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[u] & 0xFFFFu), __NV_E4M3);
                    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[u] >> 16), __NV_E4M3);
                    float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
                    float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
                    b2[u * 2 + 0] = __floats2bfloat162_rn(f0.x * ks, f0.y * ks);
                    b2[u * 2 + 1] = __floats2bfloat162_rn(f1.x * ks, f1.y * ks);
                }
            } else {
                uint32_t z = 0u;
                b2[0] = b2[1] = b2[2] = b2[3] = *reinterpret_cast<__nv_bfloat162*>(&z);
            }
            *reinterpret_cast<uint4*>(&s_kv[r][lane * 8]) = *reinterpret_cast<uint4*>(b2);
        }
        __syncthreads();

        // Phase A: S[16, 8] = Q[16, 256] @ K_w[8, 256]^T via Tensor Cores
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            int kc0 = k0 + tid4 * 2, kc1 = kc0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][kc0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][kc0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][kc1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][kc1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[w_n0 + gid][kc0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[w_n0 + gid][kc1]);
            mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
        }
        int c0 = w_n0 + tid4 * 2, c1 = c0 + 1;
        s_s[gid][c0]     = (s_idx[c0] >= 0) ? (sd0 * PF_SM_SCALE_LOG2) : -INFINITY;
        s_s[gid][c1]     = (s_idx[c1] >= 0) ? (sd1 * PF_SM_SCALE_LOG2) : -INFINITY;
        s_s[gid + 8][c0] = (s_idx[c0] >= 0) ? (sd2 * PF_SM_SCALE_LOG2) : -INFINITY;
        s_s[gid + 8][c1] = (s_idx[c1] >= 0) ? (sd3 * PF_SM_SCALE_LOG2) : -INFINITY;
        __syncthreads();

        // Phase B: Softmax (threads 0..15) OVERLAPPED with cooperative V load into s_kv (disjoint from s_s!)
        if (tid < 16) {
            float tmax = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 32; ++c) tmax = fmaxf(tmax, s_s[tid][c]);
            float em = s_emax[tid];
            float nm = fmaxf(em, tmax);
            float re = (em == -INFINITY || nm == -INFINITY) ? 0.0f : exp2f(em - nm);
            float psum = 0.0f;
            if (nm == -INFINITY) {
                #pragma unroll
                for (int c = 0; c < 32; ++c) s_p[tid][c] = __float2bfloat16(0.0f);
            } else {
                #pragma unroll
                for (int c = 0; c < 32; ++c) {
                    float sv = s_s[tid][c];
                    float pv = (sv == -INFINITY) ? 0.0f : exp2f(sv - nm);
                    s_p[tid][c] = __float2bfloat16(pv);
                    psum += pv;
                }
            }
            s_emax[tid] = nm;
            s_re[tid] = re;
            s_esum[tid] = s_esum[tid] * re + psum;
        }
        // Wait: all 4 warps can load V right after softmax-safe s_kv (s_s is separate)!
        for (int r = warp_id; r < 32; r += 4) {
            int idx = s_idx[r];
            __nv_bfloat162 b2[4];
            if (idx >= 0) {
                int64_t pp = (int64_t)page_tbl[idx >> 6];
                int64_t row = pp * 64 + (idx & 63);
                float vs = vs_pool[row * 2 + half_idx];
                uint2 vv = *reinterpret_cast<const uint2*>(vf8_pool + row * PF_DSA_D + lane * 8);
                uint32_t vw[2] = {vv.x, vv.y};
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[u] & 0xFFFFu), __NV_E4M3);
                    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[u] >> 16), __NV_E4M3);
                    float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
                    float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
                    b2[u * 2 + 0] = __floats2bfloat162_rn(f0.x * vs, f0.y * vs);
                    b2[u * 2 + 1] = __floats2bfloat162_rn(f1.x * vs, f1.y * vs);
                }
            } else {
                uint32_t z = 0u;
                b2[0] = b2[1] = b2[2] = b2[3] = *reinterpret_cast<__nv_bfloat162*>(&z);
            }
            *reinterpret_cast<uint4*>(&s_kv[r][lane * 8]) = *reinterpret_cast<uint4*>(b2);
        }
        __syncthreads();

        // Phase C: O_w[16, 64] = re * O_w + P[16, 32] @ V_w[32, 64] via Tensor Cores
        float re0 = s_re[gid], re1 = s_re[gid + 8];
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            acc[nc][0] *= re0; acc[nc][1] *= re0;
            acc[nc][2] *= re1; acc[nc][3] *= re1;
        }
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            int k0 = kp * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][k0 + tid4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][k0 + tid4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][k0 + tid4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][k0 + tid4 * 2 + 8]);
            #pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                int col = w_d0 + nc * 8 + gid;
                uint32_t b0 = pack_bf16_pair(s_kv[k0 + tid4 * 2][col], s_kv[k0 + tid4 * 2 + 1][col]);
                uint32_t b1 = pack_bf16_pair(s_kv[k0 + tid4 * 2 + 8][col], s_kv[k0 + tid4 * 2 + 9][col]);
                mma_m16n8k16_bf16(acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv0 = (s_esum[gid] > 0.0f) ? (1.0f / s_esum[gid]) : 0.0f;
    float inv1 = (s_esum[gid + 8] > 0.0f) ? (1.0f / s_esum[gid + 8]) : 0.0f;
    #pragma unroll
    for (int nc = 0; nc < 8; ++nc) {
        int col = w_d0 + nc * 8 + tid4 * 2;
        __nv_bfloat16* op0 = ao_out + ((int64_t)t * PF_DSA_QH + gid) * PF_DSA_D + col;
        __nv_bfloat16* op1 = ao_out + ((int64_t)t * PF_DSA_QH + gid + 8) * PF_DSA_D + col;
        op0[0] = __float2bfloat16(acc[nc][0] * inv0);
        op0[1] = __float2bfloat16(acc[nc][1] * inv0);
        op1[0] = __float2bfloat16(acc[nc][2] * inv1);
        op1[1] = __float2bfloat16(acc[nc][3] * inv1);
    }
}

__global__ void zl2_pf_box_coarse_kernel(
    const __nv_bfloat16* __restrict__ q_rot,
    const float* __restrict__ w_i,
    const __half* __restrict__ bmin, const __half* __restrict__ bmax,
    const int32_t* __restrict__ page_tbl,
    float* __restrict__ coarse_out,
    int cur_start, int n_pages, int c_len, int apply_causal
) {
    int t = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int lp = blockIdx.x * 16 + warp_id;
    if (t >= c_len || lp >= n_pages) return;
    int q_lp = (cur_start + t) >> 6;
    if (apply_causal && lp > q_lp) {
        if (lane == 0) coarse_out[(int64_t)t * n_pages + lp] = -INFINITY;
        return;
    }
    int64_t pp = (int64_t)page_tbl[lp];
    int d0 = lane * 4;
    const __half* mn_p = bmin + pp * PF_IDX_D + d0;
    const __half* mx_p = bmax + pp * PF_IDX_D + d0;
    float mn[4] = {__half2float(mn_p[0]), __half2float(mn_p[1]), __half2float(mn_p[2]), __half2float(mn_p[3])};
    float mx[4] = {__half2float(mx_p[0]), __half2float(mx_p[1]), __half2float(mx_p[2]), __half2float(mx_p[3])};
    float acc = 0.0f;
    for (int h = 0; h < PF_IDX_H; ++h) {
        float w = w_i[t * PF_IDX_H + h];
        const __nv_bfloat16* qp = q_rot + (t * PF_IDX_H + h) * PF_IDX_D + d0;
        float sm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float qv = __bfloat162float(qp[i]);
            float qp_ = fmaxf(qv, 0.0f), qn_ = fminf(qv, 0.0f);
            sm += (w >= 0.0f) ? (mx[i] * qp_ + mn[i] * qn_) : (mn[i] * qp_ + mx[i] * qn_);
        }
        sm = warp_sum(sm);
        acc += w * fmaxf(sm, 0.0f);
    }
    if (lane == 0) coarse_out[(int64_t)t * n_pages + lp] = acc;
}

__global__ void zl2_pf_fine_score_kernel(
    const __nv_bfloat16* __restrict__ q_rot,
    const float* __restrict__ w_i,
    const int16_t* __restrict__ pik_code, const __half* __restrict__ pik_sc,
    const int8_t* __restrict__ lut_i8, float lut_sc,
    const int32_t* __restrict__ page_tbl,
    const int32_t* __restrict__ coarse_pages,
    float* __restrict__ fine_out,
    int cur_start, int cur_end, int p_coarse, int apply_causal
) {
    int c_idx = blockIdx.x, t = blockIdx.y, tid = threadIdx.x; // 64
    int q_pos = cur_start + t;
    int lp = coarse_pages[(int64_t)t * p_coarse + c_idx];
    __shared__ int8_t s_lut[256 * 8];
    for (int i = tid; i < 256 * 8; i += 64) s_lut[i] = lut_i8[i];
    __shared__ float s_q[4][128];
    for (int i = tid; i < 512; i += 64) s_q[i >> 7][i & 127] = __bfloat162float(q_rot[t * 512 + i]);
    __syncthreads();
    int abs_pos = lp * 64 + tid;
    if (lp < 0 || abs_pos >= cur_end || (apply_causal && abs_pos > q_pos)) {
        fine_out[(int64_t)t * (p_coarse * 64) + c_idx * 64 + tid] = -INFINITY;
        return;
    }
    int64_t pp = (int64_t)page_tbl[lp];
    int64_t row = pp * 64 + tid;
    const uint16_t* cp = reinterpret_cast<const uint16_t*>(pik_code + row * 16);
    float sc = __half2float(pik_sc[row]) * lut_sc;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        uint32_t code = (uint32_t)cp[g];
        uint32_t ai = (code & 0xFFu) << 3;
        uint32_t nm = (code >> 8) & 0xFFu;
        int db = g * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float kv = (float)s_lut[ai + j];
            if ((nm >> j) & 1u) kv = -kv;
            int col = db + j;
            d0 = fmaf(kv, s_q[0][col], d0); d1 = fmaf(kv, s_q[1][col], d1);
            d2 = fmaf(kv, s_q[2][col], d2); d3 = fmaf(kv, s_q[3][col], d3);
        }
    }
    const float* wb = w_i + t * 4;
    fine_out[(int64_t)t * (p_coarse * 64) + c_idx * 64 + tid] =
        (wb[0] * fmaxf(d0, 0.0f) + wb[1] * fmaxf(d1, 0.0f) + wb[2] * fmaxf(d2, 0.0f) + wb[3] * fmaxf(d3, 0.0f)) * sc;
}

// Tensor-Core mma.m16n8k16 ZL2 Sparse-MQA Prefill (128 thr, BN=32, 30.4 KB SMEM -> 3 CTAs/SM!)
__global__ void zl2_pf_mqa_rotated_kernel(
    const __nv_bfloat16* __restrict__ q_rot,
    const int16_t* __restrict__ pk_code, const __half* __restrict__ pk_sc,
    const int16_t* __restrict__ pv_code, const __half* __restrict__ pv_sc,
    const int8_t* __restrict__ lut_i8, float lut_sc,
    const int32_t* __restrict__ page_tbl,
    const int32_t* __restrict__ topk_opt,
    __nv_bfloat16* __restrict__ o_rot_out,
    int cur_start, int cur_end, int c_len, int k_sel, int apply_causal
) {
    int t = blockIdx.x;
    if (t >= c_len) return;
    int tid = threadIdx.x; // 128 = 4 warps
    int warp_id = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int q_pos = cur_start + t;
    int n_iter = (topk_opt != nullptr) ? k_sel : cur_end;
    int half_idx = (lane >= 16) ? 1 : 0;

    __shared__ int8_t s_lut[256 * 8];        // 2,048 B
    __shared__ __nv_bfloat16 s_q[16][264];   // 8,448 B
    __shared__ __nv_bfloat16 s_kv[32][264];  // 16,896 B
    __shared__ float s_s[16][32];            // 2,048 B
    __shared__ __nv_bfloat16 s_p[16][32];    // 1,024 B
    __shared__ float s_emax[16], s_esum[16], s_re[16];
    __shared__ int32_t s_idx[32];

    for (int i = tid; i < 256 * 8; i += 128) s_lut[i] = lut_i8[i];
    for (int h = warp_id; h < 16; h += 4) {
        *reinterpret_cast<uint4*>(&s_q[h][lane * 8]) =
            *reinterpret_cast<const uint4*>(q_rot + ((int64_t)t * PF_DSA_QH + h) * PF_DSA_D + lane * 8);
    }
    if (tid < 16) { s_emax[tid] = -INFINITY; s_esum[tid] = 0.0f; s_re[tid] = 0.0f; }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int nc = 0; nc < 8; ++nc) acc[nc][0] = acc[nc][1] = acc[nc][2] = acc[nc][3] = 0.0f;

    int w_n0 = warp_id * 8;
    int w_d0 = warp_id * 64;

    auto decode_vq8z_row = [&](int64_t row, const int16_t* pcode, const __half* psc, __nv_bfloat16* dst) {
        uint32_t kc = (uint32_t)(uint16_t)pcode[row * 32 + lane];
        float sc = __half2float(psc[row * 2 + half_idx]) * lut_sc;
        uint32_t ai = (kc & 0xFFu) << 3, nm = (kc >> 8) & 0xFFu;
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0 = (float)s_lut[ai + i * 2 + 0];
            float v1 = (float)s_lut[ai + i * 2 + 1];
            if ((nm >> (i * 2 + 0)) & 1u) v0 = -v0;
            if ((nm >> (i * 2 + 1)) & 1u) v1 = -v1;
            b2[i] = __floats2bfloat162_rn(v0 * sc, v1 * sc);
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(b2);
    };

    for (int j0 = 0; j0 < n_iter; j0 += 32) {
        if (tid < 32) {
            int j = j0 + tid;
            int idx = -1;
            if (j < n_iter) {
                int cand = (topk_opt != nullptr) ? topk_opt[(int64_t)t * k_sel + j] : j;
                if (cand >= 0 && cand < cur_end && (!apply_causal || cand <= q_pos)) idx = cand;
            }
            s_idx[tid] = idx;
        }
        __syncthreads();

        for (int r = warp_id; r < 32; r += 4) {
            int idx = s_idx[r];
            if (idx >= 0) {
                int64_t pp = (int64_t)page_tbl[idx >> 6];
                decode_vq8z_row(pp * 64 + (idx & 63), pk_code, pk_sc, &s_kv[r][lane * 8]);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            int kc0 = k0 + tid4 * 2, kc1 = kc0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][kc0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][kc0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][kc1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][kc1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[w_n0 + gid][kc0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[w_n0 + gid][kc1]);
            mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
        }
        int c0 = w_n0 + tid4 * 2, c1 = c0 + 1;
        s_s[gid][c0]     = (s_idx[c0] >= 0) ? (sd0 * PF_SM_SCALE_LOG2) : -INFINITY;
        s_s[gid][c1]     = (s_idx[c1] >= 0) ? (sd1 * PF_SM_SCALE_LOG2) : -INFINITY;
        s_s[gid + 8][c0] = (s_idx[c0] >= 0) ? (sd2 * PF_SM_SCALE_LOG2) : -INFINITY;
        s_s[gid + 8][c1] = (s_idx[c1] >= 0) ? (sd3 * PF_SM_SCALE_LOG2) : -INFINITY;
        __syncthreads();

        if (tid < 16) {
            float tmax = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 32; ++c) tmax = fmaxf(tmax, s_s[tid][c]);
            float em = s_emax[tid];
            float nm = fmaxf(em, tmax);
            float re = (em == -INFINITY || nm == -INFINITY) ? 0.0f : exp2f(em - nm);
            float psum = 0.0f;
            if (nm == -INFINITY) {
                #pragma unroll
                for (int c = 0; c < 32; ++c) s_p[tid][c] = __float2bfloat16(0.0f);
            } else {
                #pragma unroll
                for (int c = 0; c < 32; ++c) {
                    float sv = s_s[tid][c];
                    float pv = (sv == -INFINITY) ? 0.0f : exp2f(sv - nm);
                    s_p[tid][c] = __float2bfloat16(pv);
                    psum += pv;
                }
            }
            s_emax[tid] = nm;
            s_re[tid] = re;
            s_esum[tid] = s_esum[tid] * re + psum;
        }
        for (int r = warp_id; r < 32; r += 4) {
            int idx = s_idx[r];
            if (idx >= 0) {
                int64_t pp = (int64_t)page_tbl[idx >> 6];
                decode_vq8z_row(pp * 64 + (idx & 63), pv_code, pv_sc, &s_kv[r][lane * 8]);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[r][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float re0 = s_re[gid], re1 = s_re[gid + 8];
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            acc[nc][0] *= re0; acc[nc][1] *= re0;
            acc[nc][2] *= re1; acc[nc][3] *= re1;
        }
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            int k0 = kp * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][k0 + tid4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][k0 + tid4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][k0 + tid4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][k0 + tid4 * 2 + 8]);
            #pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                int col = w_d0 + nc * 8 + gid;
                uint32_t b0 = pack_bf16_pair(s_kv[k0 + tid4 * 2][col], s_kv[k0 + tid4 * 2 + 1][col]);
                uint32_t b1 = pack_bf16_pair(s_kv[k0 + tid4 * 2 + 8][col], s_kv[k0 + tid4 * 2 + 9][col]);
                mma_m16n8k16_bf16(acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv0 = (s_esum[gid] > 0.0f) ? (1.0f / s_esum[gid]) : 0.0f;
    float inv1 = (s_esum[gid + 8] > 0.0f) ? (1.0f / s_esum[gid + 8]) : 0.0f;
    #pragma unroll
    for (int nc = 0; nc < 8; ++nc) {
        int col = w_d0 + nc * 8 + tid4 * 2;
        __nv_bfloat16* op0 = o_rot_out + ((int64_t)t * PF_DSA_QH + gid) * PF_DSA_D + col;
        __nv_bfloat16* op1 = o_rot_out + ((int64_t)t * PF_DSA_QH + gid + 8) * PF_DSA_D + col;
        op0[0] = __float2bfloat16(acc[nc][0] * inv0);
        op0[1] = __float2bfloat16(acc[nc][1] * inv0);
        op1[0] = __float2bfloat16(acc[nc][2] * inv1);
        op1[1] = __float2bfloat16(acc[nc][3] * inv1);
    }
}

__global__ void zl2_pf_mqa_hot_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ hkf8, const float* __restrict__ hks,
    const uint8_t* __restrict__ hvf8, const float* __restrict__ hvs,
    int slot, int li_d, int num_dsa,
    int cur_start, int cur_end, int c_len, int apply_causal,
    __nv_bfloat16* __restrict__ ao_out
) {
    int t = blockIdx.x;
    if (t >= c_len) return;
    int tid = threadIdx.x;
    int h = tid >> 5, lane = tid & 31, d0 = lane * 8, half_idx = (lane >= 16) ? 1 : 0;
    int q_pos = cur_start + t;
    float qv[8];
    const __nv_bfloat16* qp = q + ((int64_t)t * PF_DSA_QH + h) * PF_DSA_D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]);
    float e_max = -INFINITY, e_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int pos = 0; pos < cur_end; ++pos) {
        if (apply_causal && pos > q_pos) break;
        int lp = pos >> 6, off = pos & 63;
        int hs = (lp == 0) ? 0 : (1 + (lp % 3));
        int64_t hr = (((int64_t)slot * num_dsa + li_d) * 4 + hs) * 64 + off;
        const uint8_t* kp = hkf8 + hr * PF_DSA_D + d0;
        const uint8_t* vp = hvf8 + hr * PF_DSA_D + d0;
        float ks = hks[hr * 2 + half_idx], vs = hvs[hr * 2 + half_idx];
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(kp + i), __NV_E4M3);
            float2 kf = __half22float2(*reinterpret_cast<__half2*>(&kh));
            dot = fmaf(qv[i], kf.x * ks, fmaf(qv[i + 1], kf.y * ks, dot));
        }
        float qk = warp_sum(dot) * PF_SM_SCALE_LOG2;
        float nm = fmaxf(e_max, qk);
        float re = (e_max == -INFINITY) ? 0.0f : exp2f(e_max - nm);
        float p = exp2f(qk - nm);
        e_max = nm; e_sum = e_sum * re + p;
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            __half2_raw vh = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const __nv_fp8x2_storage_t*>(vp + i), __NV_E4M3);
            float2 vf = __half22float2(*reinterpret_cast<__half2*>(&vh));
            acc[i] = fmaf(p, vf.x * vs, acc[i] * re);
            acc[i + 1] = fmaf(p, vf.y * vs, acc[i + 1] * re);
        }
    }
    float inv = (e_sum > 0.0f) ? (1.0f / e_sum) : 0.0f;
    __nv_bfloat16* op = ao_out + ((int64_t)t * PF_DSA_QH + h) * PF_DSA_D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) op[i] = __float2bfloat16(acc[i] * inv);
}

__global__ void zl2_pf_inv_rht_kernel(
    const __nv_bfloat16* __restrict__ x_rot,
    const __nv_bfloat16* __restrict__ rht_t,
    __nv_bfloat16* __restrict__ out,
    int n_vecs
) {
    // Inverse of H_128 @ (s_row * x) / sqrt(128) is s_row * (H_128 @ x_rot) / sqrt(128) (Trap #46)!
    int vec = blockIdx.x;
    if (vec >= n_vecs) return;
    int tid = threadIdx.x; // 128
    __shared__ float s_fwht[128];
    float sgn = (__bfloat162float(rht_t[tid * 128]) >= 0.0f) ? 1.0f : -1.0f;
    float v = __bfloat162float(x_rot[(int64_t)vec * 128 + tid]);
    fwht128_in_cta(v, tid, s_fwht);
    out[(int64_t)vec * 128 + tid] = __float2bfloat16(v * sgn * kInvSqrt128);
}

} // anonymous namespace

namespace zl {
namespace k {

__global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void fp8_linear_prefill(
    const __nv_bfloat16* x, const FP8LinearView& w, __nv_bfloat16* out, int T,
    PrefillWorkspace& ws, bool use_moe_stream, cudaStream_t st
) {
    if (T <= 0) return;
    int N = w.out_features, K = w.in_features;
    int T_pad = ((T + 15) / 16) * 16;
    ZL_CHECK((K % 16) == 0 && (N % 16) == 0, "fp8_linear_prefill requires K,N % 16 == 0");

    cublasLtHandle_t lt = use_moe_stream ? ws.lt_moe : ws.lt_main;
    void* lws = use_moe_stream ? ws.lt_ws_moe : ws.lt_ws_main;
    std::size_t lws_b = use_moe_stream ? ws.lt_ws_moe_bytes : ws.lt_ws_main_bytes;
    auto& cache = use_moe_stream ? ws.algo_cache_moe : ws.algo_cache_main;
    uint8_t* xq = use_moe_stream ? ws.moe_fp8_xq : ws.main_fp8_xq;
    float* sa = use_moe_stream ? ws.moe_fp8_sa : ws.main_fp8_sa;

    // Disjoint FP32 intermediate scratch (0 extra VRAM!):
    // s_main aliases main_nvfp4_deq (72 MiB >= 2048*4096*4 = 32 MiB)
    // s_moe aliases moe_y_all (60 MiB >= 2048*3072*4 = 24 MiB, unused during r_down/r_up!)
    float* z_f32 = use_moe_stream ? ws.moe_y_all : reinterpret_cast<float*>(ws.main_nvfp4_deq);
    std::size_t z_cap_bytes = use_moe_stream
        ? ((std::size_t)ws.max_chunk() * MOE_TOP_K * MOE_LATENT_DIM * sizeof(float))
        : ((std::size_t)DENSE_FFN_DIM * DIM * 2);
    ZL_CHECK((std::size_t)T_pad * N * sizeof(float) <= z_cap_bytes,
             "fp8_linear_prefill z_f32 scratch exceeded");

    fp8_rowwise_quant_kernel<<<T_pad, 256, 0, st>>>(x, xq, sa, T, K);
    run_cublas_fp8_scalar_f32(lt, lws, lws_b, cache, xq, w.weight_fp8, ws.d_one_f32, z_f32, T_pad, N, K, st);
    int64_t tot = (int64_t)T * N;
    fp8_rowwise_epilogue_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(
        z_f32, sa, w.row_scale, out, T, N);
}

void nvfp4_linear_prefill(
    const __nv_bfloat16* x, const NVFP4LinearView& w, __nv_bfloat16* out, int T,
    PrefillWorkspace& ws, cudaStream_t st
) {
    if (T <= 0) return;
    int N = w.out_features, K = w.in_features;
    int64_t tot32 = ((int64_t)N * K) >> 5;
    ZL_CHECK((std::size_t)N * K * 2 <= (std::size_t)DENSE_FFN_DIM * DIM * 2,
             "nvfp4_linear_prefill dequant exceeds 72 MiB scratch");
    nvfp4_dequant_to_bf16_kernel<<<(int)((tot32 + 255) / 256), 256, 0, st>>>(
        w.payload, w.scales, w.global_scales, ws.main_nvfp4_deq, N, K);
    run_cublas_bf16(ws.lt_main, ws.lt_ws_main, ws.lt_ws_main_bytes, ws.algo_cache_main,
                    x, ws.main_nvfp4_deq, out, false, T, N, K, st);
    if (w.ch_scale != nullptr) {
        int64_t tot = (int64_t)T * N;
        mul_ch_scale_inplace_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(out, w.ch_scale, T, N);
    }
}

void bf16_linear_prefill(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out_bf16, float* out_f32,
    int T, int N, int K, PrefillWorkspace& ws, bool use_moe_stream, cudaStream_t st
) {
    if (T <= 0) return;
    cublasLtHandle_t lt = use_moe_stream ? ws.lt_moe : ws.lt_main;
    void* lws = use_moe_stream ? ws.lt_ws_moe : ws.lt_ws_main;
    std::size_t lws_b = use_moe_stream ? ws.lt_ws_moe_bytes : ws.lt_ws_main_bytes;
    auto& cache = use_moe_stream ? ws.algo_cache_moe : ws.algo_cache_main;
    bool is_f32 = (out_f32 != nullptr);
    run_cublas_bf16(lt, lws, lws_b, cache, x, w,
                    is_f32 ? static_cast<void*>(out_f32) : static_cast<void*>(out_bf16),
                    is_f32, T, N, K, st);
}

void rht128_fwht_batched(
    const __nv_bfloat16* x, const __nv_bfloat16* rht_t, __nv_bfloat16* out,
    int n_vecs, cudaStream_t st
) {
    if (n_vecs <= 0) return;
    rht128_fwht_batched_kernel<<<n_vecs, 128, 0, st>>>(x, rht_t, out, n_vecs);
}

void clamped_relu2_bf16_inplace(__nv_bfloat16* x, int64_t n_el, cudaStream_t st) {
    if (n_el <= 0) return;
    clamped_relu2_inplace_kernel<<<(int)((n_el + 255) / 256), 256, 0, st>>>(x, n_el);
}

void router_sigmoid_bias_topk10_prefill(
    const float* logits, const float* bias,
    int32_t* ids_out, float* wts_out, int T, cudaStream_t st
) {
    if (T <= 0) return;
    router_sigmoid_bias_topk10_pf_kernel<<<T, 32, 0, st>>>(logits, bias, ids_out, wts_out, T);
}

void moe_prefill_tc(
    const BlockWeights& bw, const __nv_bfloat16* x_lat, const __nv_bfloat16* x_lat_rht,
    const int32_t* top_ids, const float* top_wts,
    const int8_t* lut_i8, float lut_sc, const __nv_bfloat16* rht_t,
    __nv_bfloat16* out_normed, int T, int ntile,
    PrefillWorkspace& ws, cudaStream_t st
) {
    int M = T * PF_TOPK;
    int j_blk = (ntile == 4) ? 32 : 16;
    int32_t* slice_cnt = reinterpret_cast<int32_t*>(ws.moe_y_all); // temp 32 KB before W2 writes y_all!
    moe_pf_hist_slices_kernel<<<PF_SORT_SLICES, 256, 0, st>>>(top_ids, top_wts, slice_cnt, M);
    const uint8_t* is_vip = (bw.expert_mode == ExpertMode::VIP_MXFP4_COLD_PACKED) ? bw.is_vip : nullptr;
    moe_pf_scan_buckets_kernel<<<1, 256, 0, st>>>(
        slice_cnt, is_vip, ws.moe_exp_counts, ws.moe_exp_offsets,
        ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_vc_counts,
        ws.moe_work_u, ws.moe_work_j0, ws.moe_uniq_work_off,
        j_blk, PrefillWorkspace::kMoeWorkCap);
    moe_pf_scatter_det_kernel<<<PF_SORT_SLICES, 32, 0, st>>>(
        top_ids, top_wts, slice_cnt, ws.moe_pair_tok, ws.moe_pair_wt, ws.moe_tok_pairs, M);

    auto launch_vq_slice = [&](int w_beg, int w_end, int p_base, int use_loc) {
        int n_w = w_end - w_beg;
        if (n_w <= 0) return;
        int gw1 = std::min(n_w * 32, 1020);
        int gw2 = std::min(n_w * 6, 1020);
        if (ntile == 4) {
            if (use_loc) {
                tc_vq8z_pf_w1_rht_kernel<1, 4><<<gw1, 256, 0, st>>>(
                    x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
                    lut_i8, lut_sc, bw.local_id, rht_t, ws.moe_h_pair);
                tc_vq8z_pf_w2_kernel<1, 4><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
                    lut_i8, lut_sc, bw.local_id, ws.moe_y_all);
            } else {
                tc_vq8z_pf_w1_rht_kernel<0, 4><<<gw1, 256, 0, st>>>(
                    x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
                    lut_i8, lut_sc, nullptr, rht_t, ws.moe_h_pair);
                tc_vq8z_pf_w2_kernel<0, 4><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
                    lut_i8, lut_sc, nullptr, ws.moe_y_all);
            }
        } else {
            if (use_loc) {
                tc_vq8z_pf_w1_rht_kernel<1, 2><<<gw1, 256, 0, st>>>(
                    x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
                    lut_i8, lut_sc, bw.local_id, rht_t, ws.moe_h_pair);
                tc_vq8z_pf_w2_kernel<1, 2><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
                    lut_i8, lut_sc, bw.local_id, ws.moe_y_all);
            } else {
                tc_vq8z_pf_w1_rht_kernel<0, 2><<<gw1, 256, 0, st>>>(
                    x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
                    lut_i8, lut_sc, nullptr, rht_t, ws.moe_h_pair);
                tc_vq8z_pf_w2_kernel<0, 2><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
                    lut_i8, lut_sc, nullptr, ws.moe_y_all);
            }
        }
    };

    auto launch_mx_slice = [&](int w_beg, int w_end, int p_base, int use_loc) {
        int n_w = w_end - w_beg;
        if (n_w <= 0) return;
        int gw1 = n_w * 32;
        int gw2 = n_w * 6;
        if (ntile == 4) {
            if (use_loc) {
                tc_mxfp4_pf_w1_kernel<1, 4><<<gw1, 256, 0, st>>>(
                    x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w1.weight, bw.mx_w1.scales, bw.local_id, ws.moe_h_pair);
                tc_mxfp4_pf_w2_kernel<1, 4><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w2.weight, bw.mx_w2.scales, bw.local_id, ws.moe_y_all);
            } else {
                tc_mxfp4_pf_w1_kernel<0, 4><<<gw1, 256, 0, st>>>(
                    x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w1.weight, bw.mx_w1.scales, nullptr, ws.moe_h_pair);
                tc_mxfp4_pf_w2_kernel<0, 4><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w2.weight, bw.mx_w2.scales, nullptr, ws.moe_y_all);
            }
        } else {
            if (use_loc) {
                tc_mxfp4_pf_w1_kernel<1, 2><<<gw1, 256, 0, st>>>(
                    x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w1.weight, bw.mx_w1.scales, bw.local_id, ws.moe_h_pair);
                tc_mxfp4_pf_w2_kernel<1, 2><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w2.weight, bw.mx_w2.scales, bw.local_id, ws.moe_y_all);
            } else {
                tc_mxfp4_pf_w1_kernel<0, 2><<<gw1, 256, 0, st>>>(
                    x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w1.weight, bw.mx_w1.scales, nullptr, ws.moe_h_pair);
                tc_mxfp4_pf_w2_kernel<0, 2><<<gw2, 256, 0, st>>>(
                    ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt,
                    ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base,
                    bw.mx_w2.weight, bw.mx_w2.scales, nullptr, ws.moe_y_all);
            }
        }
    };

    auto run_range = [&](int u_lo, int u_hi, bool is_vq, int use_loc) {
        if (u_lo >= u_hi) return;
        const int pair_cap = ws.moe_pair_cap();
        if (M <= pair_cap) {
            int w_lo = ws.h_uniq_work_off[u_lo];
            int w_hi = ws.h_uniq_work_off[u_hi];
            if (is_vq) launch_vq_slice(w_lo, w_hi, 0, use_loc);
            else       launch_mx_slice(w_lo, w_hi, 0, use_loc);
            return;
        }
        int u = u_lo;
        while (u < u_hi) {
            int p_start = ws.h_uniq_start[u];
            int u_end = u + 1;
            while (u_end < u_hi && (ws.h_uniq_start[u_end] + ws.h_uniq_count[u_end] - p_start) <= pair_cap) {
                ++u_end;
            }
            int w_lo = ws.h_uniq_work_off[u];
            int w_hi = ws.h_uniq_work_off[u_end];
            if (is_vq) launch_vq_slice(w_lo, w_hi, p_start, use_loc);
            else       launch_mx_slice(w_lo, w_hi, p_start, use_loc);
            u = u_end;
        }
    };

    ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_vc_counts, ws.moe_vc_counts, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_uniq_work_off, ws.moe_uniq_work_off, (PF_NUM_E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    if (M > ws.moe_pair_cap()) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_uniq_start, ws.moe_pair_start, PF_NUM_E * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_uniq_count, ws.moe_pair_count, PF_NUM_E * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));
    int n_cold = ws.h_vc_counts[0];
    int n_tot = ws.h_vc_counts[1];

    if (bw.expert_mode == ExpertMode::PACKED_FULL) {
        run_range(0, n_tot, true, 0);
    } else if (bw.expert_mode == ExpertMode::MXFP4_FULL) {
        run_range(0, n_tot, false, 0);
    } else {
        run_range(n_cold, n_tot, false, 1);
        run_range(0, n_cold, true, 1);
    }
    moe_pf_reduce_norm_kernel<<<T, 256, 0, st>>>(
        ws.moe_y_all, ws.moe_tok_pairs,
        static_cast<const __nv_bfloat16*>(bw.routed_expert_norm),
        out_normed, T);
}

void gdp_prefill_run(
    const BlockWeights& bw,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta_in, const __nv_bfloat16* gate,
    __nv_bfloat16* conv_state, float* ssm_state,
    __nv_bfloat16* o_norm_out, int T, bool negctrl_decay_all_substeps,
    PrefillWorkspace& ws, cudaStream_t st
) {
    if (T <= 0) return;
    int n_tc = (T >= 512) ? 8 : 1;
    gdp_pf_conv_silu_kernel<<<dim3((PF_CONV_DIM + 127) / 128, n_tc), 128, 0, st>>>(
        q, k, v, static_cast<const __nv_bfloat16*>(bw.gdp_conv_w), conv_state, ws.gdp_qkv_c, T, n_tc);
    gdp_pf_conv_state_update_kernel<<<(PF_CONV_DIM + 127) / 128, 128, 0, st>>>(q, k, v, conv_state, T);
    __half* q_norm_h16 = reinterpret_cast<__half*>(ws.gdp_q);
    __half* k_norm_h16 = reinterpret_cast<__half*>(ws.gdp_k);
    gdp_pf_l2norm_qk_kernel<<<dim3(T, PF_V_HEADS), 128, 0, st>>>(ws.gdp_qkv_c, q_norm_h16, k_norm_h16, T);
    gdp_pf_g_beta_kernel<<<(T + 15) / 16, 512, 0, st>>>(
        dec, beta_in, bw.gdp_a_log, bw.gdp_dt_bias, ws.gdp_g_f32, ws.gdp_beta_f32, T);
    gdp_pf_bv4_kernel<<<dim3(16, PF_V_HEADS), 64, 0, st>>>(
        q_norm_h16, k_norm_h16, ws.gdp_qkv_c, ws.gdp_g_f32, ws.gdp_beta_f32, ssm_state, ws.gdp_o, T,
        negctrl_decay_all_substeps ? 1 : 0);
    rms_norm_gated_64_pf_kernel<<<dim3(PF_V_HEADS, T), 64, 0, st>>>(
        ws.gdp_o, gate, static_cast<const __nv_bfloat16*>(bw.gdp_o_norm), o_norm_out, T);
}

void dsa_prefill_run(
    const BlockWeights& bw, const ModelWeights& mw,
    const __nv_bfloat16* mx_in, int li_d, int slot,
    const int32_t* page_tbl_1d, int start_pos, int T,
    const PrefillDSAViews& dv,
    bool apply_causal, __nv_bfloat16* ao_out,
    PrefillWorkspace& ws, cudaStream_t st
) {
    if (T <= 0) return;
    fp8_linear_prefill(mx_in, bw.dsa_wq, ws.dsa_q, T, ws, false, st);
    fp8_linear_prefill(mx_in, bw.dsa_wk, ws.dsa_k, T, ws, false, st);
    fp8_linear_prefill(mx_in, bw.dsa_wv, ws.dsa_v, T, ws, false, st);

    layernorm_bf16_3072_pf_kernel<<<T, 256, 0, st>>>(
        mx_in, static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_w),
        static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_b), ws.dsa_qn, T, DSA_IDX_NORM_EPS);
    bf16_linear_prefill(ws.dsa_qn, static_cast<const __nv_bfloat16*>(bw.dsa_idx_wq_b), ws.dsa_qi, nullptr,
                        T, PF_IDX_H * PF_IDX_D, PF_DIM, ws, false, st);
    bf16_linear_prefill(mx_in, static_cast<const __nv_bfloat16*>(bw.dsa_idx_wk), ws.dsa_ki, nullptr,
                        T, PF_IDX_D, PF_DIM, ws, false, st);
    layernorm_bf16_128_pf_kernel<<<T, 128, 0, st>>>(
        ws.dsa_ki, static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_w),
        static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_b), T, DSA_IDX_NORM_EPS);
    bf16_linear_prefill(mx_in, static_cast<const __nv_bfloat16*>(bw.dsa_idx_wproj), nullptr, ws.dsa_wi_raw,
                        T, PF_IDX_H, PF_DIM, ws, false, st);
    dsa_pf_scale_widx_kernel<<<(T * PF_IDX_H + 255) / 256, 256, 0, st>>>(
        ws.dsa_wi_raw, bw.dsa_idx_scale, T * PF_IDX_H);

    int end_all = start_pos + T;
    if (!dv.is_zl2) {
        dsa_pf_quant_append_fp8_kernel<<<T, 128, 0, st>>>(
            ws.dsa_k, ws.dsa_v, ws.dsa_qi, ws.dsa_ki, ws.dsa_wi_raw,
            ws.dsa_qif8, ws.dsa_wi,
            dv.fp8_kf8[li_d], dv.fp8_ks[li_d], dv.fp8_vf8[li_d], dv.fp8_vs[li_d],
            dv.fp8_ikf8[li_d], dv.fp8_iks[li_d],
            page_tbl_1d, start_pos, T, 1);
        if (end_all <= PF_TOPK_DSA) {
            dsa_pf_fp8_mqa_kernel<<<T, 128, 0, st>>>(
                ws.dsa_q, dv.fp8_kf8[li_d], dv.fp8_ks[li_d], dv.fp8_vf8[li_d], dv.fp8_vs[li_d],
                page_tbl_1d, nullptr, ao_out, start_pos, end_all, T, 0, apply_causal ? 1 : 0);
            return;
        }
        int max_elems = ws.dsa_scores_elems(); // 32 or 64 MiB FP32
        int tile_t = std::max(1, std::min(256, max_elems / std::max(end_all, 1)));
        for (int t0 = 0; t0 < T; t0 += tile_t) {
            int t1 = std::min(T, t0 + tile_t);
            int c = t1 - t0;
            int cur_start = start_pos + t0;
            int cur_end = start_pos + t1;
            if (cur_end <= PF_TOPK_DSA) {
                dsa_pf_fp8_mqa_kernel<<<c, 128, 0, st>>>(
                    ws.dsa_q + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
                    dv.fp8_kf8[li_d], dv.fp8_ks[li_d], dv.fp8_vf8[li_d], dv.fp8_vs[li_d],
                    page_tbl_1d, nullptr, ao_out + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
                    cur_start, cur_end, c, 0, apply_causal ? 1 : 0);
                continue;
            }
            int n_p = (cur_end + 63) / 64;
            dsa_pf_fp8_indexer_kernel<<<dim3(n_p, c), 64, 0, st>>>(
                ws.dsa_qif8 + (int64_t)t0 * PF_IDX_H * PF_IDX_D,
                ws.dsa_wi + (int64_t)t0 * PF_IDX_H,
                dv.fp8_ikf8[li_d], dv.fp8_iks[li_d], page_tbl_1d,
                ws.dsa_scores, cur_start, cur_end, c, apply_causal ? 1 : 0);
            fast_topk(ws.dsa_scores, ws.dsa_topk, c, cur_end, PF_TOPK_DSA, nullptr, 0, st);
            dsa_pf_fp8_mqa_kernel<<<c, 128, 0, st>>>(
                ws.dsa_q + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
                dv.fp8_kf8[li_d], dv.fp8_ks[li_d], dv.fp8_vf8[li_d], dv.fp8_vs[li_d],
                page_tbl_1d, ws.dsa_topk, ao_out + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
                cur_start, cur_end, c, PF_TOPK_DSA, apply_causal ? 1 : 0);
        }
        return;
    }

    // ZL2 path: quantize + append + deterministic box reduction
    // (ws.dsa_wi_raw is already scaled by bw.dsa_idx_scale; do NOT multiply by FP8 q_if8 UE8M0 sb(t,h)
    //  since ws.dsa_qi_rot is rotated directly from unscaled ws.dsa_qi!)
    const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);
    zl2_pf_quant_append_kernel<<<T, 512, 0, st>>>(
        ws.dsa_k, ws.dsa_v, ws.dsa_ki, rht_t, mw.gvq256_f32, mw.gvq256_n2,
        dv.zl2_k_code[li_d], dv.zl2_k_sc[li_d],
        dv.zl2_v_code[li_d], dv.zl2_v_sc[li_d],
        dv.zl2_ik_code[li_d], dv.zl2_ik_sc[li_d],
        dv.hot_kf8, dv.hot_ks, dv.hot_vf8, dv.hot_vs, dv.hot_lp,
        page_tbl_1d, slot, li_d, NUM_DSA_LAYERS, start_pos, T);
    int lp_beg = start_pos >> 6;
    int lp_end = (end_all - 1) >> 6;
    zl2_pf_update_boxes_kernel<<<lp_end - lp_beg + 1, 128, 0, st>>>(
        ws.dsa_ki, rht_t, dv.zl2_bmin[li_d], dv.zl2_bmax[li_d],
        page_tbl_1d, start_pos, T, lp_beg, lp_end - lp_beg + 1);

    if (end_all <= HOT_PAGES * 64) {
        zl2_pf_mqa_hot_kernel<<<T, 512, 0, st>>>(
            ws.dsa_q, dv.hot_kf8, dv.hot_ks, dv.hot_vf8, dv.hot_vs,
            slot, li_d, NUM_DSA_LAYERS, start_pos, end_all, T, apply_causal ? 1 : 0, ao_out);
        return;
    }

    rht128_fwht_batched(ws.dsa_q, rht_t, ws.dsa_q_rot, T * PF_DSA_QH * 2, st);
    rht128_fwht_batched(ws.dsa_qi, rht_t, ws.dsa_qi_rot, T * PF_IDX_H, st);

    int max_elems_z = ws.dsa_scores_elems();
    int n_p_all = (end_all + 63) / 64;
    int tile_t = std::max(1, std::min(256, max_elems_z / std::max({PrefillWorkspace::kPCoarse * 64, n_p_all, 1})));
    for (int t0 = 0; t0 < T; t0 += tile_t) {
        int t1 = std::min(T, t0 + tile_t);
        int c = t1 - t0;
        int cur_start = start_pos + t0;
        int cur_end = start_pos + t1;
        int n_p = (cur_end + 63) / 64;
        if (cur_end <= PF_TOPK_DSA) {
            zl2_pf_mqa_rotated_kernel<<<c, 128, 0, st>>>(
                ws.dsa_q_rot + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
                dv.zl2_k_code[li_d], dv.zl2_k_sc[li_d], dv.zl2_v_code[li_d], dv.zl2_v_sc[li_d],
                mw.gvq256_i8, mw.gvq256_sc, page_tbl_1d, nullptr,
                ws.dsa_ao_rot + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
                cur_start, cur_end, c, 0, apply_causal ? 1 : 0);
            continue;
        }
        int p_coarse = std::min(PrefillWorkspace::kPCoarse, n_p);
        zl2_pf_box_coarse_kernel<<<dim3((n_p + 15) / 16, c), 512, 0, st>>>(
            ws.dsa_qi_rot + (int64_t)t0 * PF_IDX_H * PF_IDX_D,
            ws.dsa_wi_raw + (int64_t)t0 * PF_IDX_H,
            dv.zl2_bmin[li_d], dv.zl2_bmax[li_d], page_tbl_1d,
            ws.dsa_scores, cur_start, n_p, c, apply_causal ? 1 : 0);
        fast_topk(ws.dsa_scores, ws.dsa_coarse_pages, c, n_p, p_coarse, nullptr, 0, st);
        zl2_pf_fine_score_kernel<<<dim3(p_coarse, c), 64, 0, st>>>(
            ws.dsa_qi_rot + (int64_t)t0 * PF_IDX_H * PF_IDX_D,
            ws.dsa_wi_raw + (int64_t)t0 * PF_IDX_H,
            dv.zl2_ik_code[li_d], dv.zl2_ik_sc[li_d], mw.gvq256_i8, mw.gvq256_sc,
            page_tbl_1d, ws.dsa_coarse_pages, ws.dsa_scores,
            cur_start, cur_end, p_coarse, apply_causal ? 1 : 0);
        fast_topk(ws.dsa_scores, ws.dsa_topk, c, p_coarse * 64, PF_TOPK_DSA, ws.dsa_coarse_pages, p_coarse, st);
        zl2_pf_mqa_rotated_kernel<<<c, 128, 0, st>>>(
            ws.dsa_q_rot + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
            dv.zl2_k_code[li_d], dv.zl2_k_sc[li_d], dv.zl2_v_code[li_d], dv.zl2_v_sc[li_d],
            mw.gvq256_i8, mw.gvq256_sc, page_tbl_1d, ws.dsa_topk,
            ws.dsa_ao_rot + (int64_t)t0 * PF_DSA_QH * PF_DSA_D,
            cur_start, cur_end, c, PF_TOPK_DSA, apply_causal ? 1 : 0);
    }
    zl2_pf_inv_rht_kernel<<<T * PF_DSA_QH * 2, 128, 0, st>>>(ws.dsa_ao_rot, rht_t, ao_out, T * PF_DSA_QH * 2);
}

void prefill_40blocks_run(
    const ModelWeights& mw,
    const int64_t* tok_ids, int T,
    int gdp_slot, int dsa_slot,
    __nv_bfloat16* conv_pool, float* ssm_pool,
    const int32_t* page_tbl_1d, int start_pos,
    const PrefillDSAViews& dv,
    PrefillWorkspace& ws,
    bool use_2stream, int moe_ntile, bool apply_causal,
    bool compute_last_logits, float* logits_last_out,
    cudaStream_t st,
    PrefillTimings* timings_opt,
    __nv_bfloat16* final_h_all_out
) {
    ZL_CHECK(T >= 1 && T <= ws.max_chunk(), "prefill_40blocks_run T exceeds max_chunk");
    cudaEvent_t t_beg = nullptr, t_end = nullptr, e0 = nullptr, e1 = nullptr;
    if (timings_opt != nullptr) {
        *timings_opt = {};
        ZL_CUDA_CHECK(cudaEventCreate(&t_beg));
        ZL_CUDA_CHECK(cudaEventCreate(&t_end));
        ZL_CUDA_CHECK(cudaEventCreate(&e0));
        ZL_CUDA_CHECK(cudaEventCreate(&e1));
        ZL_CUDA_CHECK(cudaEventRecord(t_beg, st));
    }
    auto timed_start = [&](cudaStream_t s) { if (timings_opt && !use_2stream) cudaEventRecord(e0, s); };
    auto timed_stop = [&](cudaStream_t s, double& acc) {
        if (timings_opt && !use_2stream) {
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            acc += ms;
        }
    };

    embed_fp8_lookup(tok_ids, mw.embed_fp8, static_cast<const __half*>(mw.embed_row_scale),
                     ws.streams, T, true, st);
    const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);

    for (int bi = 0; bi < NUM_BLOCKS; ++bi) {
        const BlockWeights& bw = mw.blocks[bi];
        const BlockSpec& sp = bw.spec;
        bool has_moe = sp.is_moe();
        bool overlap_moe = has_moe && use_2stream;

        // Read shortcut input on `st` BEFORE fork so s_moe NEVER reads ws.streams concurrently with wide_write!
        if (has_moe) {
            wide_read_norm_pf_kernel<<<T, 256, 0, st>>>(
                ws.streams, bw.shortcut_read_logit,
                static_cast<const __nv_bfloat16*>(bw.shortcut_norm), ws.moe_sc_in, T);
        }

        auto launch_moe_prep_on = [&](cudaStream_t ms) {
            bf16_linear_prefill(ws.moe_sc_in, static_cast<const __nv_bfloat16*>(bw.gate),
                                nullptr, ws.moe_router_logits, T, PF_NUM_E, PF_DIM, ws, overlap_moe, ms);
            router_sigmoid_bias_topk10_prefill(ws.moe_router_logits, bw.router_biases,
                                               ws.moe_top_ids, ws.moe_top_wts, T, ms);
            fp8_linear_prefill(ws.moe_sc_in, bw.r_down, ws.moe_x_lat, T, ws, overlap_moe, ms);
            if (bw.expert_mode != ExpertMode::MXFP4_FULL) {
                rht128_fwht_batched(ws.moe_x_lat, rht_t, ws.moe_x_lat_rht, T * (PF_LATENT_D / 128), ms);
            }
            int M = T * PF_TOPK;
            int j_blk = (moe_ntile == 4) ? 32 : 16;
            int32_t* slice_cnt = reinterpret_cast<int32_t*>(ws.moe_y_all);
            moe_pf_hist_slices_kernel<<<PF_SORT_SLICES, 256, 0, ms>>>(ws.moe_top_ids, ws.moe_top_wts, slice_cnt, M);
            const uint8_t* is_vip = (bw.expert_mode == ExpertMode::VIP_MXFP4_COLD_PACKED) ? bw.is_vip : nullptr;
            moe_pf_scan_buckets_kernel<<<1, 256, 0, ms>>>(
                slice_cnt, is_vip, ws.moe_exp_counts, ws.moe_exp_offsets,
                ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_vc_counts,
                ws.moe_work_u, ws.moe_work_j0, ws.moe_uniq_work_off,
                j_blk, PrefillWorkspace::kMoeWorkCap);
            moe_pf_scatter_det_kernel<<<PF_SORT_SLICES, 32, 0, ms>>>(
                ws.moe_top_ids, ws.moe_top_wts, slice_cnt, ws.moe_pair_tok, ws.moe_pair_wt, ws.moe_tok_pairs, M);
            ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_vc_counts, ws.moe_vc_counts, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, ms));
            ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_uniq_work_off, ws.moe_uniq_work_off, (PF_NUM_E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, ms));
            if (M > ws.moe_pair_cap()) {
                ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_uniq_start, ws.moe_pair_start, PF_NUM_E * sizeof(int32_t), cudaMemcpyDeviceToHost, ms));
                ZL_CUDA_CHECK(cudaMemcpyAsync(ws.h_uniq_count, ws.moe_pair_count, PF_NUM_E * sizeof(int32_t), cudaMemcpyDeviceToHost, ms));
            }
        };

        auto launch_moe_body_on = [&](cudaStream_t ms) {
            ZL_CUDA_CHECK(cudaStreamSynchronize(ms));
            int M = T * PF_TOPK;
            int n_cold = ws.h_vc_counts[0];
            int n_tot = ws.h_vc_counts[1];
            auto l_vq = [&](int w_beg, int w_end, int p_base, int use_loc) {
                int n_w = w_end - w_beg;
                if (n_w <= 0) return;
                int gw1 = std::min(n_w * 32, 1020), gw2 = std::min(n_w * 6, 1020);
                if (moe_ntile == 4) {
                    if (use_loc) {
                        tc_vq8z_pf_w1_rht_kernel<1, 4><<<gw1, 256, 0, ms>>>(ws.moe_x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, bw.local_id, rht_t, ws.moe_h_pair);
                        tc_vq8z_pf_w2_kernel<1, 4><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, bw.local_id, ws.moe_y_all);
                    } else {
                        tc_vq8z_pf_w1_rht_kernel<0, 4><<<gw1, 256, 0, ms>>>(ws.moe_x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, nullptr, rht_t, ws.moe_h_pair);
                        tc_vq8z_pf_w2_kernel<0, 4><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, nullptr, ws.moe_y_all);
                    }
                } else {
                    if (use_loc) {
                        tc_vq8z_pf_w1_rht_kernel<1, 2><<<gw1, 256, 0, ms>>>(ws.moe_x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, bw.local_id, rht_t, ws.moe_h_pair);
                        tc_vq8z_pf_w2_kernel<1, 2><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, bw.local_id, ws.moe_y_all);
                    } else {
                        tc_vq8z_pf_w1_rht_kernel<0, 2><<<gw1, 256, 0, ms>>>(ws.moe_x_lat_rht, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, nullptr, rht_t, ws.moe_h_pair);
                        tc_vq8z_pf_w2_kernel<0, 2><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales, mw.gvq256_i8, mw.gvq256_sc, nullptr, ws.moe_y_all);
                    }
                }
            };
            auto l_mx = [&](int w_beg, int w_end, int p_base, int use_loc) {
                int n_w = w_end - w_beg;
                if (n_w <= 0) return;
                int gw1 = n_w * 32, gw2 = n_w * 6;
                if (moe_ntile == 4) {
                    if (use_loc) {
                        tc_mxfp4_pf_w1_kernel<1, 4><<<gw1, 256, 0, ms>>>(ws.moe_x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w1.weight, bw.mx_w1.scales, bw.local_id, ws.moe_h_pair);
                        tc_mxfp4_pf_w2_kernel<1, 4><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w2.weight, bw.mx_w2.scales, bw.local_id, ws.moe_y_all);
                    } else {
                        tc_mxfp4_pf_w1_kernel<0, 4><<<gw1, 256, 0, ms>>>(ws.moe_x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w1.weight, bw.mx_w1.scales, nullptr, ws.moe_h_pair);
                        tc_mxfp4_pf_w2_kernel<0, 4><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w2.weight, bw.mx_w2.scales, nullptr, ws.moe_y_all);
                    }
                } else {
                    if (use_loc) {
                        tc_mxfp4_pf_w1_kernel<1, 2><<<gw1, 256, 0, ms>>>(ws.moe_x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w1.weight, bw.mx_w1.scales, bw.local_id, ws.moe_h_pair);
                        tc_mxfp4_pf_w2_kernel<1, 2><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w2.weight, bw.mx_w2.scales, bw.local_id, ws.moe_y_all);
                    } else {
                        tc_mxfp4_pf_w1_kernel<0, 2><<<gw1, 256, 0, ms>>>(ws.moe_x_lat, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_tok, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w1.weight, bw.mx_w1.scales, nullptr, ws.moe_h_pair);
                        tc_mxfp4_pf_w2_kernel<0, 2><<<gw2, 256, 0, ms>>>(ws.moe_h_pair, ws.moe_uniq_e, ws.moe_pair_start, ws.moe_pair_count, ws.moe_pair_wt, ws.moe_work_u, ws.moe_work_j0, w_beg, w_end, p_base, bw.mx_w2.weight, bw.mx_w2.scales, nullptr, ws.moe_y_all);
                    }
                }
            };
            auto rr = [&](int u_lo, int u_hi, bool is_vq, int use_loc) {
                if (u_lo >= u_hi) return;
                const int pair_cap = ws.moe_pair_cap();
                if (M <= pair_cap) {
                    if (is_vq) l_vq(ws.h_uniq_work_off[u_lo], ws.h_uniq_work_off[u_hi], 0, use_loc);
                    else       l_mx(ws.h_uniq_work_off[u_lo], ws.h_uniq_work_off[u_hi], 0, use_loc);
                    return;
                }
                int u = u_lo;
                while (u < u_hi) {
                    int ps = ws.h_uniq_start[u], ue = u + 1;
                    while (ue < u_hi && (ws.h_uniq_start[ue] + ws.h_uniq_count[ue] - ps) <= pair_cap) ++ue;
                    if (is_vq) l_vq(ws.h_uniq_work_off[u], ws.h_uniq_work_off[ue], ps, use_loc);
                    else       l_mx(ws.h_uniq_work_off[u], ws.h_uniq_work_off[ue], ps, use_loc);
                    u = ue;
                }
            };
            if (bw.expert_mode == ExpertMode::PACKED_FULL) rr(0, n_tot, true, 0);
            else if (bw.expert_mode == ExpertMode::MXFP4_FULL) rr(0, n_tot, false, 0);
            else { rr(n_cold, n_tot, false, 1); rr(0, n_cold, true, 1); }
            moe_pf_reduce_norm_kernel<<<T, 256, 0, ms>>>(ws.moe_y_all, ws.moe_tok_pairs, static_cast<const __nv_bfloat16*>(bw.routed_expert_norm), ws.moe_out_normed, T);
            fp8_linear_prefill(ws.moe_out_normed, bw.r_up, ws.moe_routed_out, T, ws, overlap_moe, ms);
        };

        if (has_moe) {
            if (overlap_moe) {
                // Enqueue MoE prep async on s_moe, launch mixer on st BEFORE waiting for s_moe metadata!
                ZL_CUDA_CHECK(cudaEventRecord(ws.ev_fork, st));
                ZL_CUDA_CHECK(cudaStreamWaitEvent(ws.s_moe, ws.ev_fork, 0));
                launch_moe_prep_on(ws.s_moe);
            } else {
                timed_start(st);
                launch_moe_prep_on(st);
                launch_moe_body_on(st);
                if (timings_opt) timed_stop(st, timings_opt->moe_ms);
            }
        }

        // Mixer on s_main
        wide_read_norm_pf_kernel<<<T, 256, 0, st>>>(
            ws.streams, bw.attn_read_logit,
            static_cast<const __nv_bfloat16*>(bw.attn_norm), ws.mx_in, T);
        if (sp.is_gdp()) {
            timed_start(st);
            nvfp4_linear_prefill(ws.mx_in, bw.gdp_wq, ws.gdp_q, T, ws, st);
            nvfp4_linear_prefill(ws.mx_in, bw.gdp_wk, ws.gdp_k, T, ws, st);
            nvfp4_linear_prefill(ws.mx_in, bw.gdp_wv, ws.gdp_v, T, ws, st);
            nvfp4_linear_prefill(ws.mx_in, bw.gdp_wo_gate, ws.gdp_gate, T, ws, st);
            bf16_linear_prefill(ws.mx_in, static_cast<const __nv_bfloat16*>(bw.gdp_w_decay), ws.gdp_dec, nullptr,
                                T, PF_V_HEADS, PF_DIM, ws, false, st);
            bf16_linear_prefill(ws.mx_in, static_cast<const __nv_bfloat16*>(bw.gdp_w_beta), ws.gdp_beta_in, nullptr,
                                T, PF_V_HEADS * PF_HH, PF_DIM, ws, false, st);
            __nv_bfloat16* c_st = conv_pool + (((int64_t)gdp_slot * NUM_GDP_LAYERS + sp.mixer_li) * PF_CONV_DIM) * 3;
            float* s_st = ssm_pool + (((int64_t)gdp_slot * NUM_GDP_LAYERS + sp.mixer_li) * PF_V_HEADS * PF_V_D) * PF_QK_D;
            gdp_prefill_run(bw, ws.gdp_q, ws.gdp_k, ws.gdp_v, ws.gdp_dec, ws.gdp_beta_in, ws.gdp_gate,
                            c_st, s_st, ws.gdp_o_norm, T, false, ws, st);
            nvfp4_linear_prefill(ws.gdp_o_norm, bw.gdp_wo, ws.mx_out, T, ws, st);
            if (timings_opt) timed_stop(st, timings_opt->gdp_ms);
        } else {
            timed_start(st);
            dsa_prefill_run(bw, mw, ws.mx_in, sp.mixer_li, dsa_slot, page_tbl_1d, start_pos, T, dv,
                            apply_causal, ws.dsa_ao, ws, st);
            fp8_linear_prefill(ws.dsa_ao, bw.dsa_wo, ws.mx_out, T, ws, false, st);
            if (timings_opt) timed_stop(st, timings_opt->dsa_ms);
        }
        wide_write_pf_kernel<<<dim3((PF_DIM + 255) / 256, T), 256, 0, st>>>(
            ws.streams, ws.mx_out, bw.attn_write_logit, bw.attn_ret_logit, T);

        // Now launch MoE body on s_moe (mixer already in flight on GPU!), then run shared FFN on st!
        if (overlap_moe) {
            launch_moe_body_on(ws.s_moe);
            ZL_CUDA_CHECK(cudaEventRecord(ws.ev_join, ws.s_moe));
        }

        // FFN on s_main
        if (sp.is_moe() || sp.is_dense()) {
            timed_start(st);
            wide_read_norm_pf_kernel<<<T, 256, 0, st>>>(
                ws.streams, bw.ffn_read_logit,
                static_cast<const __nv_bfloat16*>(bw.ffn_norm), ws.ffn_in, T);
            if (sp.is_moe()) {
                nvfp4_linear_prefill(ws.ffn_in, bw.shared_w1, ws.ffn_h, T, ws, st);
                clamped_relu2_bf16_inplace(ws.ffn_h, (int64_t)T * MOE_SHARED_DIM, st);
                fp8_linear_prefill(ws.ffn_h, bw.shared_w2, ws.ffn_out, T, ws, false, st);
                if (overlap_moe) ZL_CUDA_CHECK(cudaStreamWaitEvent(st, ws.ev_join, 0));
                bf16_add_inplace_kernel<<<((int64_t)T * PF_DIM + 255) / 256, 256, 0, st>>>(
                    ws.ffn_out, ws.moe_routed_out, (int64_t)T * PF_DIM);
            } else {
                nvfp4_linear_prefill(ws.ffn_in, bw.dense_w1, ws.ffn_h, T, ws, st);
                clamped_relu2_bf16_inplace(ws.ffn_h, (int64_t)T * DENSE_FFN_DIM, st);
                nvfp4_linear_prefill(ws.ffn_h, bw.dense_w2, ws.ffn_out, T, ws, st);
            }
            wide_write_pf_kernel<<<dim3((PF_DIM + 255) / 256, T), 256, 0, st>>>(
                ws.streams, ws.ffn_out, bw.ffn_write_logit, bw.ffn_ret_logit, T);
            if (timings_opt) timed_stop(st, timings_opt->dense_ffn_ms);
        }
    }

    if (final_h_all_out != nullptr) {
        wide_read_norm_pf_kernel<<<T, 256, 0, st>>>(
            ws.streams, mw.final_read_logit,
            static_cast<const __nv_bfloat16*>(mw.final_norm), final_h_all_out, T);
    }

    if (compute_last_logits && logits_last_out != nullptr) {
        const __nv_bfloat16* last_stream = ws.streams + (int64_t)(T - 1) * (3 * PF_DIM);
        wide_read_norm_pf_kernel<<<1, 256, 0, st>>>(
            last_stream, mw.final_read_logit,
            static_cast<const __nv_bfloat16*>(mw.final_norm), ws.final_h, 1);
        __nv_bfloat16* tmp_bf16 = ws.main_nvfp4_deq; // 72 MiB >> 0.5 MiB logits
        fp8_gemv(ws.final_h, mw.lm_head.weight_fp8, mw.lm_head.row_scale, tmp_bf16,
                 1, VOCAB_SIZE, PF_DIM, 0, true, nullptr, false, nullptr, nullptr, false, st);
        bf16_to_f32_kernel<<<(VOCAB_SIZE + 255) / 256, 256, 0, st>>>(tmp_bf16, logits_last_out, VOCAB_SIZE);
    }

    if (timings_opt != nullptr) {
        ZL_CUDA_CHECK(cudaEventRecord(t_end, st));
        ZL_CUDA_CHECK(cudaEventSynchronize(t_end));
        float tot_ms = 0.0f;
        ZL_CUDA_CHECK(cudaEventElapsedTime(&tot_ms, t_beg, t_end));
        timings_opt->total_ms = tot_ms;
        cudaEventDestroy(t_beg);
        cudaEventDestroy(t_end);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
}

} // namespace k
} // namespace zl
