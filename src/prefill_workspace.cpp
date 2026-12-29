#include "zl_kernels.h"
#include "../kernels/zl_cuda_common.cuh"

#include <algorithm>
#include <cstdint>

namespace zl {
namespace k {

PrefillWorkspace::PrefillWorkspace(int max_chunk) : max_chunk_(max_chunk) {
    ZL_CHECK(max_chunk_ >= 64 && max_chunk_ <= 2048, "PrefillWorkspace max_chunk out of range (64..2048)");
    const int T = max_chunk_;
    const int T_pad = ((T + 15) / 16) * 16;
    if (max_chunk_ <= 1024) {
        lt_ws_main_bytes = 16ULL * 1024 * 1024;
        lt_ws_moe_bytes = 8ULL * 1024 * 1024;
        dsa_scores_elems_ = 8 * 1024 * 1024; // 32 MiB FP32
        moe_pair_cap_ = 4096;
    } else {
        lt_ws_main_bytes = 32ULL * 1024 * 1024;
        lt_ws_moe_bytes = 16ULL * 1024 * 1024;
        dsa_scores_elems_ = 16 * 1024 * 1024; // 64 MiB FP32
        moe_pair_cap_ = 8192;
    }

    auto cleanup = [&]() noexcept {
        if (h_exp_offsets) { cudaFreeHost(h_exp_offsets); h_exp_offsets = nullptr; }
        if (h_vc_counts) { cudaFreeHost(h_vc_counts); h_vc_counts = nullptr; }
        if (h_uniq_start) { cudaFreeHost(h_uniq_start); h_uniq_start = nullptr; }
        if (h_uniq_count) { cudaFreeHost(h_uniq_count); h_uniq_count = nullptr; }
        if (h_uniq_work_off) { cudaFreeHost(h_uniq_work_off); h_uniq_work_off = nullptr; }
        if (ev_fork) { cudaEventDestroy(ev_fork); ev_fork = nullptr; }
        if (ev_join) { cudaEventDestroy(ev_join); ev_join = nullptr; }
        if (s_moe) { cudaStreamDestroy(s_moe); s_moe = nullptr; }
        if (lt_main) { cublasLtDestroy(lt_main); lt_main = nullptr; }
        if (lt_moe) { cublasLtDestroy(lt_moe); lt_moe = nullptr; }
    };

    try {
        // Create disjoint cublasLt handles, stream & events for 2-stream overlap
        ZL_CUBLAS_CHECK(cublasLtCreate(&lt_main));
        ZL_CUBLAS_CHECK(cublasLtCreate(&lt_moe));
        ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&s_moe, cudaStreamNonBlocking));
        ZL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        ZL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    // Compute exact slab size (strictly 256-byte aligned)
    auto add_sz = [](std::size_t& off, std::size_t bytes) { off += align_up_256(bytes); };

    std::size_t total = 0;
    add_sz(total, lt_ws_main_bytes);
    add_sz(total, lt_ws_moe_bytes);

    // Shared block IO
    add_sz(total, (std::size_t)T * WIDE_NUM_STREAMS * DIM * 2); // streams
    add_sz(total, (std::size_t)T * DIM * 2);                    // mx_in
    add_sz(total, (std::size_t)T * DIM * 2);                    // mx_out
    add_sz(total, (std::size_t)T * DIM * 2);                    // ffn_in
    add_sz(total, (std::size_t)T * DIM * 2);                    // ffn_out

    // s_main linear scratch
    const std::size_t nvfp4_deq_bytes = (std::size_t)DENSE_FFN_DIM * DIM * 2; // 72 MiB
    add_sz(total, nvfp4_deq_bytes);
    add_sz(total, (std::size_t)T_pad * DENSE_FFN_DIM);          // main_fp8_xq
    add_sz(total, (std::size_t)T_pad * sizeof(float));          // main_fp8_sa

    // s_main GDP/DSA union (strictly sequential within a single block!)
    std::size_t gdp_bytes = 0;
    add_sz(gdp_bytes, (std::size_t)T * GDP_Q_DIM * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_K_DIM * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_V_DIM_TOT * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_CONV_DIM * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_O_DIM * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_O_DIM * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_O_DIM * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_V_HEADS * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_V_HEADS * GDP_HOUSEHOLDER * 2);
    add_sz(gdp_bytes, (std::size_t)T * GDP_V_HEADS * sizeof(float));
    add_sz(gdp_bytes, (std::size_t)T * GDP_V_HEADS * GDP_HOUSEHOLDER * sizeof(float));

    std::size_t dsa_bytes = 0;
    add_sz(dsa_bytes, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_HEAD_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_HEAD_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_IDX_HEADS * DSA_IDX_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_IDX_HEADS * DSA_IDX_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_IDX_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_IDX_HEADS * sizeof(float));
    add_sz(dsa_bytes, (std::size_t)T * DSA_IDX_HEADS * DSA_IDX_DIM);
    add_sz(dsa_bytes, (std::size_t)T * DSA_IDX_HEADS * sizeof(float));
    add_sz(dsa_bytes, (std::size_t)T * DSA_HEAD_DIM);
    add_sz(dsa_bytes, (std::size_t)T * 2 * sizeof(float));
    add_sz(dsa_bytes, (std::size_t)T * DSA_HEAD_DIM);
    add_sz(dsa_bytes, (std::size_t)T * 2 * sizeof(float));
    add_sz(dsa_bytes, (std::size_t)T * DSA_IDX_DIM);
    add_sz(dsa_bytes, (std::size_t)T * sizeof(float));
    add_sz(dsa_bytes, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add_sz(dsa_bytes, (std::size_t)dsa_scores_elems_ * sizeof(float)); // dsa_scores (32/64 MiB)
    add_sz(dsa_bytes, (std::size_t)256 * kPCoarse * sizeof(int32_t));
    add_sz(dsa_bytes, (std::size_t)256 * DSA_TOPK * sizeof(int32_t));

    std::size_t ffn_h_bytes = align_up_256((std::size_t)T * DENSE_FFN_DIM * 2);
    std::size_t union_bytes = std::max({gdp_bytes, dsa_bytes, ffn_h_bytes});
    add_sz(total, union_bytes);

    // s_moe disjoint buffers
    add_sz(total, (std::size_t)T * DIM * 2);                       // moe_sc_in
    add_sz(total, (std::size_t)T * DIM * 2);                       // moe_routed_out
    add_sz(total, (std::size_t)T_pad * DIM);                       // moe_fp8_xq
    add_sz(total, (std::size_t)T_pad * sizeof(float));             // moe_fp8_sa
    add_sz(total, (std::size_t)T * MOE_LATENT_DIM * 2);            // moe_x_lat
    add_sz(total, (std::size_t)T * MOE_LATENT_DIM * 2);            // moe_x_lat_rht
    add_sz(total, (std::size_t)T * MOE_NUM_EXPERTS * sizeof(float)); // moe_router_logits
    add_sz(total, (std::size_t)T * MOE_TOP_K * sizeof(int32_t));   // moe_top_ids
    add_sz(total, (std::size_t)T * MOE_TOP_K * sizeof(float));     // moe_top_wts
    add_sz(total, (std::size_t)moe_pair_cap_ * MOE_HIDDEN_DIM * 2);  // moe_h_pair
    add_sz(total, (std::size_t)T * MOE_TOP_K * MOE_LATENT_DIM * sizeof(float)); // moe_y_all
    add_sz(total, (std::size_t)T * MOE_LATENT_DIM * 2);            // moe_out_normed
    add_sz(total, MOE_NUM_EXPERTS * sizeof(int32_t));              // moe_uniq_e
    add_sz(total, MOE_NUM_EXPERTS * sizeof(int32_t));              // moe_pair_start
    add_sz(total, MOE_NUM_EXPERTS * sizeof(int32_t));              // moe_pair_count
    add_sz(total, (std::size_t)T * MOE_TOP_K * sizeof(int32_t));   // moe_pair_tok
    add_sz(total, (std::size_t)T * MOE_TOP_K * sizeof(float));     // moe_pair_wt
    add_sz(total, (std::size_t)T * MOE_TOP_K * sizeof(int32_t));   // moe_tok_pairs
    add_sz(total, 2 * sizeof(int32_t));                            // moe_vc_counts
    add_sz(total, MOE_NUM_EXPERTS * sizeof(int32_t));              // moe_exp_counts
    add_sz(total, (MOE_NUM_EXPERTS + 1) * sizeof(int32_t));        // moe_exp_offsets
    add_sz(total, (std::size_t)kMoeWorkCap * sizeof(int32_t));     // moe_work_u
    add_sz(total, (std::size_t)kMoeWorkCap * sizeof(int32_t));     // moe_work_j0
    add_sz(total, (MOE_NUM_EXPERTS + 1) * sizeof(int32_t));        // moe_uniq_work_off

    add_sz(total, DIM * 2);                                        // final_h
    add_sz(total, (std::size_t)VOCAB_SIZE * sizeof(float));        // logits_last
    add_sz(total, 256);                                            // d_one_f32

    slab_ = CudaSlab(total);

    auto take = [&](std::size_t bytes) -> void* { return slab_.alloc_aligned(bytes, kAlign256); };

    lt_ws_main = take(lt_ws_main_bytes);
    lt_ws_moe = take(lt_ws_moe_bytes);

    streams = static_cast<__nv_bfloat16*>(take((std::size_t)T * WIDE_NUM_STREAMS * DIM * 2));
    mx_in = static_cast<__nv_bfloat16*>(take((std::size_t)T * DIM * 2));
    mx_out = static_cast<__nv_bfloat16*>(take((std::size_t)T * DIM * 2));
    ffn_in = static_cast<__nv_bfloat16*>(take((std::size_t)T * DIM * 2));
    ffn_out = static_cast<__nv_bfloat16*>(take((std::size_t)T * DIM * 2));

    main_nvfp4_deq = static_cast<__nv_bfloat16*>(take(nvfp4_deq_bytes));
    main_fp8_xq = static_cast<uint8_t*>(take((std::size_t)T_pad * DENSE_FFN_DIM));
    main_fp8_sa = static_cast<float*>(take((std::size_t)T_pad * sizeof(float)));

    uint8_t* union_base = static_cast<uint8_t*>(take(union_bytes));
    auto sub = [](uint8_t*& cur, std::size_t bytes) -> void* {
        void* p = cur;
        cur += align_up_256(bytes);
        return p;
    };

    // GDP overlay inside union_base
    uint8_t* cur = union_base;
    gdp_q = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_Q_DIM * 2));
    gdp_k = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_K_DIM * 2));
    gdp_v = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_V_DIM_TOT * 2));
    gdp_qkv_c = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_CONV_DIM * 2));
    gdp_gate = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_O_DIM * 2));
    gdp_o = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_O_DIM * 2));
    gdp_o_norm = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_O_DIM * 2));
    gdp_dec = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_V_HEADS * 2));
    gdp_beta_in = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * GDP_V_HEADS * GDP_HOUSEHOLDER * 2));
    gdp_g_f32 = static_cast<float*>(sub(cur, (std::size_t)T * GDP_V_HEADS * sizeof(float)));
    gdp_beta_f32 = static_cast<float*>(sub(cur, (std::size_t)T * GDP_V_HEADS * GDP_HOUSEHOLDER * sizeof(float)));

    // DSA overlay inside union_base
    cur = union_base;
    dsa_q = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    dsa_k = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_HEAD_DIM * 2));
    dsa_v = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_HEAD_DIM * 2));
    dsa_q_rot = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    dsa_qn = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DIM * 2));
    dsa_qi = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_IDX_HEADS * DSA_IDX_DIM * 2));
    dsa_qi_rot = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_IDX_HEADS * DSA_IDX_DIM * 2));
    dsa_ki = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_IDX_DIM * 2));
    dsa_wi_raw = static_cast<float*>(sub(cur, (std::size_t)T * DSA_IDX_HEADS * sizeof(float)));
    dsa_qif8 = static_cast<uint8_t*>(sub(cur, (std::size_t)T * DSA_IDX_HEADS * DSA_IDX_DIM));
    dsa_wi = static_cast<float*>(sub(cur, (std::size_t)T * DSA_IDX_HEADS * sizeof(float)));
    dsa_kf8 = static_cast<uint8_t*>(sub(cur, (std::size_t)T * DSA_HEAD_DIM));
    dsa_ks = static_cast<float*>(sub(cur, (std::size_t)T * 2 * sizeof(float)));
    dsa_vf8 = static_cast<uint8_t*>(sub(cur, (std::size_t)T * DSA_HEAD_DIM));
    dsa_vs = static_cast<float*>(sub(cur, (std::size_t)T * 2 * sizeof(float)));
    dsa_ikf8 = static_cast<uint8_t*>(sub(cur, (std::size_t)T * DSA_IDX_DIM));
    dsa_iks = static_cast<float*>(sub(cur, (std::size_t)T * sizeof(float)));
    dsa_ao = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    dsa_ao_rot = static_cast<__nv_bfloat16*>(sub(cur, (std::size_t)T * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    dsa_scores = static_cast<float*>(sub(cur, (std::size_t)dsa_scores_elems_ * sizeof(float)));
    dsa_coarse_pages = static_cast<int32_t*>(sub(cur, (std::size_t)256 * kPCoarse * sizeof(int32_t)));
    dsa_topk = static_cast<int32_t*>(sub(cur, (std::size_t)256 * DSA_TOPK * sizeof(int32_t)));

    // Dense/shared FFN hidden overlay inside union_base
    ffn_h = reinterpret_cast<__nv_bfloat16*>(union_base);

    // s_moe disjoint allocations
    moe_sc_in = static_cast<__nv_bfloat16*>(take((std::size_t)T * DIM * 2));
    moe_routed_out = static_cast<__nv_bfloat16*>(take((std::size_t)T * DIM * 2));
    moe_fp8_xq = static_cast<uint8_t*>(take((std::size_t)T_pad * DIM));
    moe_fp8_sa = static_cast<float*>(take((std::size_t)T_pad * sizeof(float)));
    moe_x_lat = static_cast<__nv_bfloat16*>(take((std::size_t)T * MOE_LATENT_DIM * 2));
    moe_x_lat_rht = static_cast<__nv_bfloat16*>(take((std::size_t)T * MOE_LATENT_DIM * 2));
    moe_router_logits = static_cast<float*>(take((std::size_t)T * MOE_NUM_EXPERTS * sizeof(float)));
    moe_top_ids = static_cast<int32_t*>(take((std::size_t)T * MOE_TOP_K * sizeof(int32_t)));
    moe_top_wts = static_cast<float*>(take((std::size_t)T * MOE_TOP_K * sizeof(float)));
    moe_h_pair = static_cast<__nv_bfloat16*>(take((std::size_t)moe_pair_cap_ * MOE_HIDDEN_DIM * 2));
    moe_y_all = static_cast<float*>(take((std::size_t)T * MOE_TOP_K * MOE_LATENT_DIM * sizeof(float)));
    moe_out_normed = static_cast<__nv_bfloat16*>(take((std::size_t)T * MOE_LATENT_DIM * 2));
    moe_uniq_e = static_cast<int32_t*>(take(MOE_NUM_EXPERTS * sizeof(int32_t)));
    moe_pair_start = static_cast<int32_t*>(take(MOE_NUM_EXPERTS * sizeof(int32_t)));
    moe_pair_count = static_cast<int32_t*>(take(MOE_NUM_EXPERTS * sizeof(int32_t)));
    moe_pair_tok = static_cast<int32_t*>(take((std::size_t)T * MOE_TOP_K * sizeof(int32_t)));
    moe_pair_wt = static_cast<float*>(take((std::size_t)T * MOE_TOP_K * sizeof(float)));
    moe_tok_pairs = static_cast<int32_t*>(take((std::size_t)T * MOE_TOP_K * sizeof(int32_t)));
    moe_vc_counts = static_cast<int32_t*>(take(2 * sizeof(int32_t)));
    moe_exp_counts = static_cast<int32_t*>(take(MOE_NUM_EXPERTS * sizeof(int32_t)));
    moe_exp_offsets = static_cast<int32_t*>(take((MOE_NUM_EXPERTS + 1) * sizeof(int32_t)));
    moe_work_u = static_cast<int32_t*>(take((std::size_t)kMoeWorkCap * sizeof(int32_t)));
    moe_work_j0 = static_cast<int32_t*>(take((std::size_t)kMoeWorkCap * sizeof(int32_t)));
    moe_uniq_work_off = static_cast<int32_t*>(take((MOE_NUM_EXPERTS + 1) * sizeof(int32_t)));

    final_h = static_cast<__nv_bfloat16*>(take(DIM * 2));
    logits_last = static_cast<float*>(take((std::size_t)VOCAB_SIZE * sizeof(float)));
    d_one_f32 = static_cast<float*>(take(256));
    const float one = 1.0f;
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_one_f32, &one, sizeof(float), cudaMemcpyHostToDevice, s_moe));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_moe));

    // Small pinned host staging buffers for exact-expert sub-batching (>819 tokens)
    ZL_CUDA_CHECK(cudaMallocHost(&h_exp_offsets, (MOE_NUM_EXPERTS + 1) * sizeof(int32_t)));
    ZL_CUDA_CHECK(cudaMallocHost(&h_vc_counts, 2 * sizeof(int32_t)));
    ZL_CUDA_CHECK(cudaMallocHost(&h_uniq_start, MOE_NUM_EXPERTS * sizeof(int32_t)));
    ZL_CUDA_CHECK(cudaMallocHost(&h_uniq_count, MOE_NUM_EXPERTS * sizeof(int32_t)));
    ZL_CUDA_CHECK(cudaMallocHost(&h_uniq_work_off, (MOE_NUM_EXPERTS + 1) * sizeof(int32_t)));
    } catch (...) {
        cleanup();
        throw;
    }
}

PrefillWorkspace::~PrefillWorkspace() {
    if (h_exp_offsets) cudaFreeHost(h_exp_offsets);
    if (h_vc_counts) cudaFreeHost(h_vc_counts);
    if (h_uniq_start) cudaFreeHost(h_uniq_start);
    if (h_uniq_count) cudaFreeHost(h_uniq_count);
    if (h_uniq_work_off) cudaFreeHost(h_uniq_work_off);
    if (ev_fork) cudaEventDestroy(ev_fork);
    if (ev_join) cudaEventDestroy(ev_join);
    if (s_moe) cudaStreamDestroy(s_moe);
    if (lt_main) cublasLtDestroy(lt_main);
    if (lt_moe) cublasLtDestroy(lt_moe);
}

} // namespace k
} // namespace zl
