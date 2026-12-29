#pragma once

#include "zl_arena.h"
#include "zl_config.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <unordered_map>

namespace zl {

// Frees every lazy scratch pointer registered by kernel TUs (safe to call multiple times).
void release_kernel_scratches();

namespace k {

// Runtime optimization toggles raced in A07.4 IMPROVE
void set_pdl_enabled(bool enabled);
bool is_pdl_enabled();
void set_gdp_1tok_vsplits(int vsplits);
int get_gdp_1tok_vsplits();

// Tiny zero-sync CUDA-Graph decode/verify utilities (zl_decode_dense.cu)
void decode_pre_seqlen(const int32_t* pos, int32_t* seq_len, int B, cudaStream_t stream);
void decode_post_advance(
    int32_t* pos, int64_t* tok, int64_t* seed, const int64_t* next_tok,
    int B, cudaStream_t stream);
void bf16_to_f32_copy(const __nv_bfloat16* src, float* dst, int64_t n, cudaStream_t stream);
void argmax_rows_f32_or_bf16(
    const void* logits, int64_t* out_ids, int K, int V, bool is_bf16, cudaStream_t stream);
void fill_i32(int32_t* dst, int32_t val, int n, cudaStream_t stream);
void broadcast_row_i32(const int32_t* src_1d, int32_t* dst_2d, int rows, int cols, cudaStream_t stream);
void apply_vocab_bitmask_rows(
    void* logits, const uint32_t* masks, int rows, int vocab_size, bool is_bf16, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 1. Decode Dense / Norm / Embed / Sampler / Indexer Scorers (zl_decode_dense.cu)
// ---------------------------------------------------------------------------
void wide_read_norm(
    const __nv_bfloat16* streams, const float* read_logit_f32, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int B, int D, cudaStream_t stream);

void wide_read_norm_pair(
    const __nv_bfloat16* streams,
    const float* read_logit_0, const __nv_bfloat16* norm_w_0, __nv_bfloat16* out_0,
    const float* read_logit_1, const __nv_bfloat16* norm_w_1, __nv_bfloat16* out_1,
    int B, cudaStream_t stream);

void wide_write(
    __nv_bfloat16* streams, const __nv_bfloat16* update,
    const float* write_logit_f32, const float* ret_logit_f32,
    int B, int D, cudaStream_t stream);

void embed_fp8_lookup(
    const int64_t* tok_ids, const uint8_t* embed_fp8, const __half* row_scale,
    __nv_bfloat16* out, int T, bool broadcast_3streams, cudaStream_t stream);

void fp8_gemv(
    const __nv_bfloat16* x, const uint8_t* w_fp8, const float* row_scale,
    __nv_bfloat16* out, int B, int N, int K,
    int act_mode, bool stream_l2, const __nv_bfloat16* residual,
    bool do_wide_write, const float* w_logit_f32, const float* r_logit_f32,
    bool aux_scratch, cudaStream_t stream);

void nvfp4_gemv(
    const __nv_bfloat16* x, const uint8_t* pay, const uint8_t* sc, const float* gs,
    __nv_bfloat16* out, int B, int N, int K,
    bool stream_l2, bool do_wide_write,
    const float* w_logit_f32, const float* r_logit_f32,
    int act_mode, const __nv_bfloat16* residual, const float* ch_scale,
    cudaStream_t stream);

void nvfp4_tc_2w(
    const __nv_bfloat16* x, const uint8_t* pay, const uint8_t* sc, const float* gs,
    const float* ch_scale, const __nv_bfloat16* residual, __nv_bfloat16* out,
    int B, int N, int K, int act_mode, bool stream_l2, cudaStream_t stream);

void fp8_tc_2w(
    const __nv_bfloat16* x, const uint8_t* w_fp8, const float* row_scale,
    const __nv_bfloat16* residual, __nv_bfloat16* out,
    int B, int N, int K, int act_mode, bool stream_l2, cudaStream_t stream);

void gdp_qkvg_db_fused(
    const __nv_bfloat16* x,
    const uint8_t* q_pay, const uint8_t* q_sc, const float* q_gs,
    const uint8_t* k_pay, const uint8_t* k_sc, const float* k_gs,
    const uint8_t* v_pay, const uint8_t* v_sc, const float* v_gs,
    const uint8_t* g_pay, const uint8_t* g_sc, const float* g_gs,
    const __nv_bfloat16* d_w, const __nv_bfloat16* b_w,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, __nv_bfloat16* g_out,
    __nv_bfloat16* d_out, __nv_bfloat16* b_out,
    int B, cudaStream_t stream);

void dsa_qkv_fp8(
    const __nv_bfloat16* x,
    const uint8_t* q_w, const float* q_s,
    const uint8_t* k_w, const float* k_s,
    const uint8_t* v_w, const float* v_s,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int B, cudaStream_t stream);

void router_bf16_topk10(
    const __nv_bfloat16* streams, const float* read_logit_f32, const __nv_bfloat16* sc_norm_w,
    const __nv_bfloat16* gate_w, const float* router_bias_f32,
    __nv_bfloat16* sc_norm_out, int32_t* ids_out, float* wts_out,
    int B, cudaStream_t stream);

void router_down_fwht(
    const __nv_bfloat16* streams, const float* read_logit_f32, const __nv_bfloat16* sc_norm_w,
    const __nv_bfloat16* gate_w, const float* router_bias_f32,
    const uint8_t* down_w_fp8, const float* down_row_scale,
    const __nv_bfloat16* rht_t,
    __nv_bfloat16* sc_norm_out, int32_t* ids_out, float* wts_out,
    __nv_bfloat16* x_lat_out, __nv_bfloat16* x_lat_rht_out,
    int B, bool need_rht, bool stream_l2, bool skip_wide_read_norm,
    cudaStream_t stream);

void dsa_idx_proj(
    const __nv_bfloat16* hn,
    const __nv_bfloat16* q_in_ln_w, const __nv_bfloat16* q_in_ln_b,
    const __nv_bfloat16* idx_wq_b, const __nv_bfloat16* idx_wk, const __nv_bfloat16* idx_wproj,
    const __nv_bfloat16* k_ln_w, const __nv_bfloat16* k_ln_b,
    float idx_scale, float eps,
    __nv_bfloat16* qn_buf, __nv_bfloat16* q_idx_out, __nv_bfloat16* k_idx_out, float* w_idx_out,
    int B, cudaStream_t stream);

void dsa_idx_k_only(
    const __nv_bfloat16* hn, const __nv_bfloat16* idx_wk,
    const __nv_bfloat16* k_ln_w, const __nv_bfloat16* k_ln_b,
    float eps, __nv_bfloat16* k_idx_out, int B, cudaStream_t stream);

// Zero-sync GPU min_p + temperature Philox Gumbel-Max sampler (max_batch <= 32, V=262144)
void min_p_gumbel_sample(
    const float* logits, const float* temp, const float* min_p, const int64_t* seed,
    int64_t* out_tok, int B, int V, bool enable_min_p, cudaStream_t stream);

// Native CUDA decode/verify indexer scorers (replace Triton completely!)
void dsa_fp8_indexer_score_batched(
    const uint8_t* q_if8, const float* w_i,
    const uint8_t* idx_kf8_pool, const float* idx_ks_pool,
    const int32_t* page_tables, const int32_t* seq_lens,
    float* scores_out, int B, int max_pages_seq, int cap_len,
    bool broadcast_pt0, cudaStream_t stream);

void zl2_box_coarse_batched(
    const __nv_bfloat16* q_rot, const float* w_i,
    const __half* bmin, const __half* bmax,
    const int32_t* page_tables, const int32_t* seq_lens,
    float* coarse_out, int B, int max_pages_seq, int page_cap,
    bool broadcast_pt0, cudaStream_t stream);

void zl2_fine_score_batched(
    const __nv_bfloat16* q_rot, const float* w_i,
    const int16_t* pik_code, const __half* pik_sc,
    const int8_t* lut_i8, float lut_sc,
    const int32_t* page_tables, const int32_t* coarse_pages, const int32_t* seq_lens,
    float* fine_out, int B, int max_pages_seq, int p_coarse,
    bool broadcast_pt0, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 2. Lossless 2-Stage lm_head Shortlist (zl_lm_shortlist.cu)
// ---------------------------------------------------------------------------
void lm_head_shortlist_exact(
    const __nv_bfloat16* x,
    const uint8_t* nv_pay, const uint8_t* nv_sc, const float* nv_gs,
    const __half* err_norm,
    const uint8_t* fp8_w, const float* fp8_rs,
    const float* temp, const float* min_p,
    float* logits_out, int B, int V,
    bool stream_l2, int32_t* surv_cnt_out,
    bool force_fallback, bool disable_err_bound,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 3. MoE Decode & L2 Pinning (zl_decode_moe.cu)
// ---------------------------------------------------------------------------
void moe_b1_unified(
    const __nv_bfloat16* x_lat, const __nv_bfloat16* x_lat_rht,
    const int32_t* ids10, const float* wts10,
    const uint16_t* vq_pay1, const uint8_t* vq_sc1, const float* vq_gs1,
    const int8_t* lut_i8, float lut_sc,
    const uint8_t* mx_w1, const uint8_t* mx_s1,
    const uint16_t* vq_pay2, const uint8_t* vq_sc2, const float* vq_gs2,
    const uint8_t* mx_w2, const uint8_t* mx_s2,
    const uint8_t* is_vip, const int32_t* local_id,
    const __nv_bfloat16* rht_t, const __nv_bfloat16* r_norm_w,
    __nv_bfloat16* h_buf, __nv_bfloat16* h_rht_buf, float* y_buf, __nv_bfloat16* out_normed,
    int mode, cudaStream_t stream);

void dedup_compact(
    const int32_t* ids, const float* wts, int K, int num_experts,
    int32_t* uniq_e, int32_t* pair_start, int32_t* pair_count,
    int32_t* pair_tok, float* pair_wt, int32_t* tok_pairs, int32_t* n_uniq_out,
    cudaStream_t stream);

void moe_compact_unified(
    const __nv_bfloat16* x_lat, const __nv_bfloat16* x_lat_rht,
    const int32_t* ids, const float* wts,
    int32_t* uniq_e, int32_t* pair_start, int32_t* pair_count,
    int32_t* pair_tok, float* pair_wt, int32_t* tok_pairs, int32_t* n_uniq_out,
    const uint16_t* vq_pay1, const uint8_t* vq_sc1, const float* vq_gs1,
    const int8_t* lut_i8, float lut_sc,
    const uint8_t* mx_w1, const uint8_t* mx_s1,
    const uint16_t* vq_pay2, const uint8_t* vq_sc2, const float* vq_gs2,
    const uint8_t* mx_w2, const uint8_t* mx_s2,
    const uint8_t* is_vip, const int32_t* local_id,
    const __nv_bfloat16* rht_t, const __nv_bfloat16* r_norm_w,
    __nv_bfloat16* h_pair_buf, __nv_bfloat16* out_normed,
    int K, int mode, int max_u, cudaStream_t stream);

void rms_norm_batched(
    const float* x_fp32, const __nv_bfloat16* w_bf16, __nv_bfloat16* out,
    int B, int D, cudaStream_t stream);

int64_t configure_l2_pinning(void* ptr, std::size_t nbytes, int64_t limit_mb, cudaStream_t stream);
void reset_l2_pinning(cudaStream_t stream);

// ---------------------------------------------------------------------------
// 4. GDP 1-Tok, DSA FP8 & ZL2 Fast Decode + Top-K (zl_gdp_dsa_zl2.cu)
// ---------------------------------------------------------------------------
void gdp_1tok(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate,
    __nv_bfloat16* conv_pool, float* ssm_pool, const int32_t* slot_ids,
    const __nv_bfloat16* conv_w, const float* a_log, const float* dt_bias, const __nv_bfloat16* o_norm,
    __nv_bfloat16* o_out, int B, int gdp_li, int num_gdp, cudaStream_t stream);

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
    cudaStream_t stream);

void fast_topk(
    const float* scores, int32_t* out_idx, int B, int N, int K,
    const int32_t* coarse_pages, int p_coarse, cudaStream_t stream);

void dsa_kv_idx_quant_append(
    const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const __nv_bfloat16* qi_in, const __nv_bfloat16* ki_in, const float* wi_in,
    uint8_t* qif8_out, float* wi_out,
    uint8_t* pk_f8, float* pk_s, uint8_t* pv_f8, float* pv_s,
    uint8_t* pik_f8, float* pik_s,
    const int32_t* page_tables, const int32_t* pos_ptr,
    int B, int max_pages_seq, bool do_append, cudaStream_t stream);

void dsa_sparse_mqa_fast(
    const __nv_bfloat16* q,
    const uint8_t* kf8_pool, const float* ks_pool,
    const uint8_t* vf8_pool, const float* vs_pool,
    const int32_t* page_tables, const int32_t* idx_ptr, const int32_t* seq_len_ptr,
    __nv_bfloat16* o_out, int B, int max_pages_seq, int K_SEL, float sm_scale_log2,
    cudaStream_t stream);

void zl2_decode_hot_fp8_lse(
    const __nv_bfloat16* q,
    const uint8_t* hkf8, const float* hks,
    const uint8_t* hvf8, const float* hvs,
    const int32_t* hlp, const int32_t* slot_ids, const int32_t* seq_lens,
    float* o_fp8_out, float* m_fp8_out, float* l_fp8_out,
    int B, int dsa_li, int num_dsa, float sm_scale_log2, cudaStream_t stream);

void zl2_decode_rotated_lse(
    const __nv_bfloat16* q_rot,
    const int16_t* pk_code, const __half* pk_sc,
    const int16_t* pv_code, const __half* pv_sc,
    const int8_t* lut_i8, float lut_sc,
    const int32_t* page_tables, const int32_t* topk_abs,
    const int32_t* hlp, const int32_t* slot_ids, const int32_t* seq_lens,
    float* o_rot_out, float* m_zl2_out, float* l_zl2_out,
    int B, int max_pages_seq, int K_SEL, float sm_scale_log2, bool skip_hot,
    cudaStream_t stream);

void zl2_fwht_q(
    const __nv_bfloat16* q, const uint8_t* qi_f8,
    const __nv_bfloat16* rht_t,
    __nv_bfloat16* q_rot_out, __nv_bfloat16* qi_rot_out,
    int B, cudaStream_t stream);

void zl2_fwht_merge(
    const float* o_fp8, const float* m_fp8, const float* l_fp8,
    const float* o_rot, const float* m_zl2, const float* l_zl2,
    const __nv_bfloat16* rht_t, __nv_bfloat16* o_out,
    int B, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 5. Speculative Chain/Tree Verify & Exact GDP/DSA Commit Replay (zl_spec_verify.cu)
// ---------------------------------------------------------------------------
void gdp_tree_step(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta, const __nv_bfloat16* gate,
    const __nv_bfloat16* conv_pool, const float* ssm_pool, const int32_t* slot_buf,
    const __nv_bfloat16* conv_w, const float* a_log, const float* dt_bias, const __nv_bfloat16* o_norm,
    const int32_t* parent_idx, const int32_t* store_mask_buf,
    __nv_bfloat16* tree_conv, float* tree_ssm,
    __nv_bfloat16* trace_qkv, __nv_bfloat16* trace_db,
    __nv_bfloat16* o_out, int K, int K_max, int gdp_li, int num_gdp, bool is_chain,
    cudaStream_t stream);

void gdp_commit_replay(
    const __nv_bfloat16* trace_qkv, const __nv_bfloat16* trace_db,
    const __nv_bfloat16* conv_w_all, const float* a_log_all, const float* dt_bias_all,
    const int32_t* accept_idx, int n_accept,
    __nv_bfloat16* conv_pool, float* ssm_pool,
    int src_slot, int dst_slot, int num_gdp, int K_max,
    cudaStream_t stream);

void dsa_tree_verify_fp8(
    const __nv_bfloat16* q, const __nv_bfloat16* k_cand, const __nv_bfloat16* v_cand,
    uint8_t* ck_f8, float* ck_s, uint8_t* cv_f8, float* cv_s,
    const uint8_t* kf8_pool, const float* ks_pool,
    const uint8_t* vf8_pool, const float* vs_pool,
    const int32_t* page_tbl_1d, const int32_t* topk_k, const uint32_t* anc_mask,
    const int32_t* base_seq_len_buf, int K, int K_SEL, float sm_scale_log2,
    __nv_bfloat16* o_out, bool is_chain, cudaStream_t stream);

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
    __nv_bfloat16* o_out, bool is_chain, cudaStream_t stream);

void dsa_commit_accepted_fp8(
    const __nv_bfloat16* cand_k, const __nv_bfloat16* cand_v, const __nv_bfloat16* cand_ki,
    const int32_t* accept_idx, int m,
    uint8_t* kf8_all, float* ks_all, uint8_t* vf8_all, float* vs_all,
    uint8_t* ikf8_all, float* iks_all,
    const int32_t* page_tbl_1d, int num_dsa, int K_max, int max_pages, int base_seq_len,
    cudaStream_t stream);

void dsa_commit_accepted_zl2(
    const __nv_bfloat16* cand_k, const __nv_bfloat16* cand_v, const __nv_bfloat16* cand_ki,
    const int32_t* accept_idx, int m,
    const __nv_bfloat16* rht_t, const float* gvq_f32, const float* gvq_n2,
    int16_t* pk_code, __half* pk_sc, int16_t* pv_code, __half* pv_sc,
    int16_t* pik_code, __half* pik_sc, __half* bmin, __half* bmax,
    uint8_t* hkf8, float* hks, uint8_t* hvf8, float* hvs, int32_t* hlp,
    const int32_t* page_tbl_1d, int num_dsa, int K_max, int max_pages, int slot, int base_seq_len,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 6. 1-Bit RHT-128 MTP Drafter Kernels (zl_mtp_1bit.cu)
// ---------------------------------------------------------------------------
void mtp_embed_concat_norm(
    const __nv_bfloat16* emb, const __nv_bfloat16* h_in,
    const __nv_bfloat16* norm_e, const __nv_bfloat16* norm_h,
    __nv_bfloat16* out_cat, int B, cudaStream_t stream);

void rms_norm_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int B, int D, float eps, cudaStream_t stream);

void residual_add_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* c,
    __nv_bfloat16* out, int64_t N, cudaStream_t stream);

void mtp_moe_1bit(
    const __nv_bfloat16* x_lat_rht, const int32_t* ids, const float* wts,
    const uint8_t* w1_bits, const __half* w1_sc,
    const uint8_t* w2_bits, const __half* w2_sc,
    const __nv_bfloat16* rht_t, const __nv_bfloat16* r_norm_w,
    __nv_bfloat16* h_rht_buf, float* y_buf, __nv_bfloat16* out_normed,
    int B, cudaStream_t stream);

void mtp_kv_append(
    const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
    const int32_t* slot_buf, int32_t* kv_len_buf, int W_mtp, int M,
    cudaStream_t stream);

void mtp_attn_tree(
    const __nv_bfloat16* q, const __nv_bfloat16* k_new, const __nv_bfloat16* v_new,
    const __nv_bfloat16* k_ring, const __nv_bfloat16* v_ring,
    __nv_bfloat16* draft_k, __nv_bfloat16* draft_v,
    const int32_t* draft_widx, const uint32_t* anc_mask,
    const int32_t* slot_buf, const int32_t* kv_len_buf,
    int B, int W_mtp, float sm_scale_log2, __nv_bfloat16* o_out,
    cudaStream_t stream);

void mtp_lm_topk_nvfp4(
    const __nv_bfloat16* x, const uint8_t* nv_pay, const uint8_t* nv_sc, const float* nv_gs,
    int B, int V_tot, int V_limit, int32_t* topk_ids_out, float* topk_probs_out,
    bool stream_l2, cudaStream_t stream);

void mtp_lm_full_nvfp4(
    const __nv_bfloat16* x, const uint8_t* nv_pay, const uint8_t* nv_sc, const float* nv_gs,
    float* logits_out, int B, int V, bool stream_l2, cudaStream_t stream);

void mtp_chain_advance(
    int64_t* toks_buf, const int32_t* top4_ids, const float* top4_probs,
    const __nv_bfloat16* ho_norm, __nv_bfloat16* h_in_buf,
    int64_t* out_toks, float* out_p1, int step_d, int out_toks_len, int out_p1_len,
    bool copy_h, cudaStream_t stream);

void mtp_tree8_scatter(
    int64_t* toks_buf, const int32_t* top4_ids, const float* top4_probs,
    const __nv_bfloat16* ho_norm, __nv_bfloat16* h_in_buf,
    int64_t* out_toks, float* out_p1, int stage, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 7. High-Throughput sm_120a Prefill Stack (zl_prefill.cu + src/prefill_workspace.cpp)
// ---------------------------------------------------------------------------
struct CachedAlgo {
    bool valid = false;
    bool use_heuristic = false;
    cublasLtMatmulAlgo_t algo{};
};

struct PrefillDSAViews {
    // FP8 pools: [8][max_pages, 64, ...]
    uint8_t* const* fp8_kf8 = nullptr;
    float* const* fp8_ks = nullptr;
    uint8_t* const* fp8_vf8 = nullptr;
    float* const* fp8_vs = nullptr;
    uint8_t* const* fp8_ikf8 = nullptr;
    float* const* fp8_iks = nullptr;
    // ZL2 pools: [8][max_pages, 64, ...]
    int16_t* const* zl2_k_code = nullptr;
    __half* const* zl2_k_sc = nullptr;
    int16_t* const* zl2_v_code = nullptr;
    __half* const* zl2_v_sc = nullptr;
    int16_t* const* zl2_ik_code = nullptr;
    __half* const* zl2_ik_sc = nullptr;
    __half* const* zl2_bmin = nullptr;
    __half* const* zl2_bmax = nullptr;
    // ZL2 HotFP8 window: [max_slots, 8, 4, 64, ...]
    uint8_t* hot_kf8 = nullptr;
    float* hot_ks = nullptr;
    uint8_t* hot_vf8 = nullptr;
    float* hot_vs = nullptr;
    int32_t* hot_lp = nullptr;
    int max_pages = 0;
    bool is_zl2 = false;
};

class PrefillWorkspace {
public:
    static constexpr int kMoePairCap = 8192;
    static constexpr int kPCoarse = P_COARSE_DEFAULT;

    explicit PrefillWorkspace(int max_chunk = 2048);
    ~PrefillWorkspace();

    PrefillWorkspace(const PrefillWorkspace&) = delete;
    PrefillWorkspace& operator=(const PrefillWorkspace&) = delete;

    int max_chunk() const { return max_chunk_; }
    int moe_pair_cap() const { return moe_pair_cap_; }
    int dsa_scores_elems() const { return dsa_scores_elems_; }
    std::size_t slab_bytes() const { return slab_.size_bytes(); }

    // Disjoint streams + cublasLt handles for 2-stream overlap
    cublasLtHandle_t lt_main = nullptr;
    cublasLtHandle_t lt_moe = nullptr;
    void* lt_ws_main = nullptr;
    void* lt_ws_moe = nullptr;
    std::size_t lt_ws_main_bytes = 32ULL * 1024 * 1024;
    std::size_t lt_ws_moe_bytes = 16ULL * 1024 * 1024;
    cudaStream_t s_moe = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;

    // Shared block IO buffers ([max_chunk, ...])
    __nv_bfloat16* streams = nullptr;     // [T, 3, 3072]
    __nv_bfloat16* mx_in = nullptr;       // [T, 3072]
    __nv_bfloat16* mx_out = nullptr;      // [T, 3072]
    __nv_bfloat16* ffn_in = nullptr;      // [T, 3072]
    __nv_bfloat16* ffn_out = nullptr;     // [T, 3072]

    // s_main reusable scratch (aliased strictly sequentially within s_main!)
    __nv_bfloat16* main_nvfp4_deq = nullptr; // 72 MiB (covers 12288*3072 = 72 MiB!)
    uint8_t* main_fp8_xq = nullptr;          // [T_pad, 12288] (24 MiB @ T=2048)
    float* main_fp8_sa = nullptr;            // [T_pad]
    // GDP s_main buffers
    __nv_bfloat16* gdp_q = nullptr;          // [T, 3072]
    __nv_bfloat16* gdp_k = nullptr;          // [T, 9216]
    __nv_bfloat16* gdp_v = nullptr;          // [T, 4608]
    __nv_bfloat16* gdp_qkv_c = nullptr;      // [T, 16896] (66 MiB)
    __nv_bfloat16* gdp_gate = nullptr;       // [T, 1536]
    __nv_bfloat16* gdp_o = nullptr;          // [T, 1536]
    __nv_bfloat16* gdp_o_norm = nullptr;     // [T, 1536]
    __nv_bfloat16* gdp_dec = nullptr;        // [T, 24]
    __nv_bfloat16* gdp_beta_in = nullptr;    // [T, 72]
    float* gdp_g_f32 = nullptr;              // [T, 24]
    float* gdp_beta_f32 = nullptr;           // [T, 72]
    // DSA s_main buffers (disjoint from gdp_qkv_c? No, aliased strictly with GDP buffers since block is either GDP or DSA!)
    __nv_bfloat16* dsa_q = nullptr;          // [T, 4096]
    __nv_bfloat16* dsa_k = nullptr;          // [T, 256]
    __nv_bfloat16* dsa_v = nullptr;          // [T, 256]
    __nv_bfloat16* dsa_q_rot = nullptr;      // [T, 4096]
    __nv_bfloat16* dsa_qn = nullptr;         // [T, 3072]
    __nv_bfloat16* dsa_qi = nullptr;         // [T, 512]
    __nv_bfloat16* dsa_qi_rot = nullptr;     // [T, 512]
    __nv_bfloat16* dsa_ki = nullptr;         // [T, 128]
    float* dsa_wi_raw = nullptr;             // [T, 4]
    uint8_t* dsa_qif8 = nullptr;             // [T, 512]
    float* dsa_wi = nullptr;                 // [T, 4]
    uint8_t* dsa_kf8 = nullptr;              // [T, 256]
    float* dsa_ks = nullptr;                 // [T, 2]
    uint8_t* dsa_vf8 = nullptr;              // [T, 256]
    float* dsa_vs = nullptr;                 // [T, 2]
    uint8_t* dsa_ikf8 = nullptr;             // [T, 128]
    float* dsa_iks = nullptr;                // [T]
    __nv_bfloat16* dsa_ao = nullptr;         // [T, 4096]
    __nv_bfloat16* dsa_ao_rot = nullptr;     // [T, 4096]
    float* dsa_scores = nullptr;             // 64 MiB reusable (FP8 or ZL2 coarse/fine!)
    int32_t* dsa_coarse_pages = nullptr;     // [256, 512]
    int32_t* dsa_topk = nullptr;             // [256, 2048]
    // Dense/shared FFN hidden buffer (aliased cleanly after mixer finishes)
    __nv_bfloat16* ffn_h = nullptr;          // [T, 12288] (48 MiB)

    // s_moe DISJOINT buffers (safe to run concurrently with s_main!)
    static constexpr int kMoeWorkCap = 2048;
    __nv_bfloat16* moe_sc_in = nullptr;      // [T, 3072]
    __nv_bfloat16* moe_routed_out = nullptr; // [T, 3072]
    uint8_t* moe_fp8_xq = nullptr;           // [T_pad, 3072] (6 MiB)
    float* moe_fp8_sa = nullptr;             // [T_pad]
    __nv_bfloat16* moe_x_lat = nullptr;      // [T, 768]
    __nv_bfloat16* moe_x_lat_rht = nullptr;  // [T, 768]
    float* moe_router_logits = nullptr;      // [T, 512]
    int32_t* moe_top_ids = nullptr;          // [T, 10]
    float* moe_top_wts = nullptr;            // [T, 10]
    __nv_bfloat16* moe_h_pair = nullptr;     // [kMoePairCap, 4096] (64 MiB)
    float* moe_y_all = nullptr;              // [T * 10, 768] (60 MiB @ T=2048)
    __nv_bfloat16* moe_out_normed = nullptr; // [T, 768]
    int32_t* moe_uniq_e = nullptr;           // [512]
    int32_t* moe_pair_start = nullptr;       // [512]
    int32_t* moe_pair_count = nullptr;       // [512]
    int32_t* moe_pair_tok = nullptr;         // [T * 10]
    float* moe_pair_wt = nullptr;            // [T * 10]
    int32_t* moe_tok_pairs = nullptr;        // [T, 10]
    int32_t* moe_vc_counts = nullptr;        // [2]
    int32_t* moe_exp_counts = nullptr;       // [512]
    int32_t* moe_exp_offsets = nullptr;      // [513]
    int32_t* moe_work_u = nullptr;           // [kMoeWorkCap]
    int32_t* moe_work_j0 = nullptr;          // [kMoeWorkCap]
    int32_t* moe_uniq_work_off = nullptr;    // [513]
    int32_t* h_exp_offsets = nullptr;        // pinned host [513]
    int32_t* h_vc_counts = nullptr;          // pinned host [2]
    int32_t* h_uniq_start = nullptr;         // pinned host [512]
    int32_t* h_uniq_count = nullptr;         // pinned host [512]
    int32_t* h_uniq_work_off = nullptr;      // pinned host [513]

    // Final readout
    __nv_bfloat16* final_h = nullptr;        // [1, 3072] (or [T, 3072] alias)
    float* logits_last = nullptr;            // [VOCAB_SIZE]
    float* d_one_f32 = nullptr;              // scalar 1.0f on GPU for cublasLt SCALAR_32F FP8

    // Algo caches keyed by packed (op, M, N, K)
    std::unordered_map<uint64_t, CachedAlgo> algo_cache_main;
    std::unordered_map<uint64_t, CachedAlgo> algo_cache_moe;

private:
    int max_chunk_ = 2048;
    int moe_pair_cap_ = 8192;
    int dsa_scores_elems_ = 16 * 1024 * 1024;
    CudaSlab slab_;
};

// Individual prefill ops (exposed for unit tests & benchmarks!)
void fp8_linear_prefill(
    const __nv_bfloat16* x, const FP8LinearView& w, __nv_bfloat16* out, int T,
    PrefillWorkspace& ws, bool use_moe_stream, cudaStream_t stream);

void nvfp4_linear_prefill(
    const __nv_bfloat16* x, const NVFP4LinearView& w, __nv_bfloat16* out, int T,
    PrefillWorkspace& ws, cudaStream_t stream);

void bf16_linear_prefill(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out_bf16, float* out_f32,
    int T, int N, int K, PrefillWorkspace& ws, bool use_moe_stream, cudaStream_t stream);

void rht128_fwht_batched(
    const __nv_bfloat16* x, const __nv_bfloat16* rht_t, __nv_bfloat16* out,
    int n_vecs, cudaStream_t stream);

void clamped_relu2_bf16_inplace(__nv_bfloat16* x, int64_t n_el, cudaStream_t stream);

void router_sigmoid_bias_topk10_prefill(
    const float* logits, const float* bias,
    int32_t* ids_out, float* wts_out, int T, cudaStream_t stream);

void moe_prefill_tc(
    const BlockWeights& bw, const __nv_bfloat16* x_lat, const __nv_bfloat16* x_lat_rht,
    const int32_t* top_ids, const float* top_wts,
    const int8_t* lut_i8, float lut_sc, const __nv_bfloat16* rht_t,
    __nv_bfloat16* out_normed, int T, int ntile,
    PrefillWorkspace& ws, cudaStream_t stream);

void gdp_prefill_run(
    const BlockWeights& bw,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* dec, const __nv_bfloat16* beta_in, const __nv_bfloat16* gate,
    __nv_bfloat16* conv_state, float* ssm_state,
    __nv_bfloat16* o_norm_out, int T, bool negctrl_decay_all_substeps,
    PrefillWorkspace& ws, cudaStream_t stream);

void dsa_prefill_run(
    const BlockWeights& bw, const ModelWeights& mw,
    const __nv_bfloat16* mx_in, int li_d, int slot,
    const int32_t* page_tbl_1d, int start_pos, int T,
    const PrefillDSAViews& dsa_views,
    bool apply_causal, __nv_bfloat16* ao_out,
    PrefillWorkspace& ws, cudaStream_t stream);

struct PrefillTimings {
    double moe_ms = 0.0;
    double gdp_ms = 0.0;
    double dsa_ms = 0.0;
    double dense_ffn_ms = 0.0;
    double total_ms = 0.0;
};

// Full 40-layer prefill chunk runner (supports 1-stream or 2-stream MoE || (Mixer+shared) overlap!)
void prefill_40blocks_run(
    const ModelWeights& mw,
    const int64_t* tok_ids, int T,
    int gdp_slot, int dsa_slot,
    __nv_bfloat16* conv_pool, float* ssm_pool,
    const int32_t* page_tbl_1d, int start_pos,
    const PrefillDSAViews& dsa_views,
    PrefillWorkspace& ws,
    bool use_2stream, int moe_ntile, bool apply_causal,
    bool compute_last_logits, float* logits_last_out,
    cudaStream_t stream,
    PrefillTimings* timings_opt = nullptr,
    __nv_bfloat16* final_h_all_out = nullptr);

} // namespace k
} // namespace zl
