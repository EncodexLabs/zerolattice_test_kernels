#pragma once

#include "zl_config.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zl {

inline constexpr std::size_t kAlign256 = 256;

inline std::size_t align_up_256(std::size_t n) {
    return (n + (kAlign256 - 1)) & ~(kAlign256 - 1);
}

// Single-allocation RAII GPU slab (zero fragmentation, move-only)
class CudaSlab {
public:
    CudaSlab() = default;
    explicit CudaSlab(std::size_t bytes);
    ~CudaSlab();

    CudaSlab(const CudaSlab&) = delete;
    CudaSlab& operator=(const CudaSlab&) = delete;
    CudaSlab(CudaSlab&& o) noexcept;
    CudaSlab& operator=(CudaSlab&& o) noexcept;

    void* data() const { return ptr_; }
    std::size_t size_bytes() const { return size_; }
    void* alloc_aligned(std::size_t nbytes, std::size_t align = kAlign256);

private:
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    std::size_t offset_ = 0;
};

struct TensorView {
    const void* ptr = nullptr;
    std::size_t nbytes = 0;
    std::string dtype;
    std::string section;
    std::string sha256_8;
    uint64_t head_fnv1a64 = 0;
    std::vector<int64_t> shape;

    bool defined() const { return ptr != nullptr; }
    template <typename T>
    const T* as() const { return static_cast<const T*>(ptr); }
};

struct FP8LinearView {
    const uint8_t* weight_fp8 = nullptr;
    const float* row_scale = nullptr;
    int out_features = 0;
    int in_features = 0;
};

struct NVFP4LinearView {
    const uint8_t* payload = nullptr;
    const uint8_t* scales = nullptr;
    const float* global_scales = nullptr;
    const float* ch_scale = nullptr; // optional nullptr
    int out_features = 0;
    int in_features = 0;
};

struct VQ8ZBatchView {
    const uint16_t* payload = nullptr;
    const uint8_t* scales = nullptr;
    const float* global_scales = nullptr;
    int num_experts = 0;
    int out_features = 0;
    int in_features = 0;
};

struct MXFP4BatchView {
    const uint8_t* weight = nullptr;
    const uint8_t* scales = nullptr;
    int num_experts = 0;
    int out_features = 0;
    int in_features = 0;
};

struct BlockWeights {
    BlockSpec spec{};
    const void* attn_norm = nullptr;       // bf16 [3072]
    const float* attn_read_logit = nullptr;// f32 [3]
    const float* attn_write_logit = nullptr;
    const float* attn_ret_logit = nullptr;

    // GDP mixer
    NVFP4LinearView gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate, gdp_wo;
    const void* gdp_w_decay = nullptr;     // bf16 [24, 3072]
    const void* gdp_w_beta = nullptr;      // bf16 [72, 3072]
    const void* gdp_o_norm = nullptr;      // bf16 [1536]
    const void* gdp_conv_w = nullptr;      // points into gdp_all.conv_w[li]
    const float* gdp_a_log = nullptr;      // points into gdp_all.a_log[li]
    const float* gdp_dt_bias = nullptr;    // points into gdp_all.dt_bias[li]

    // DSA mixer
    FP8LinearView dsa_wq, dsa_wk, dsa_wv, dsa_wo;
    const void* dsa_q_in_ln_w = nullptr;
    const void* dsa_q_in_ln_b = nullptr;
    const void* dsa_k_ln_w = nullptr;
    const void* dsa_k_ln_b = nullptr;
    const void* dsa_idx_wq_b = nullptr;
    const void* dsa_idx_wk = nullptr;
    const void* dsa_idx_wproj = nullptr;
    float dsa_idx_scale = DSA_IDX_SCALE;

    // FFN common
    const void* ffn_norm = nullptr;
    const float* ffn_read_logit = nullptr;
    const float* ffn_write_logit = nullptr;
    const float* ffn_ret_logit = nullptr;

    // Dense FFN
    NVFP4LinearView dense_w1, dense_w2;

    // MoE FFN
    const void* shortcut_norm = nullptr;
    const float* shortcut_read_logit = nullptr;
    const void* gate = nullptr;            // bf16 [512, 3072]
    const float* router_biases = nullptr;  // f32 [512]
    const void* routed_expert_norm = nullptr; // bf16 [768]
    FP8LinearView r_down, r_up;
    NVFP4LinearView shared_w1;
    FP8LinearView shared_w2;
    ExpertMode expert_mode = ExpertMode::PACKED_FULL;
    VQ8ZBatchView w1_b, w2_b;              // PACKED_FULL or cold in VIP_MXFP4_COLD_PACKED
    MXFP4BatchView mx_w1, mx_w2;           // MXFP4_FULL or vip in VIP_MXFP4_COLD_PACKED
    const uint8_t* is_vip = nullptr;       // u8 [512] (mode 2)
    const int32_t* local_id = nullptr;     // i32 [512] (mode 2)
};

struct ShortlistWeights {
    bool loaded = false;
    const uint8_t* nv_pay = nullptr;
    const uint8_t* nv_sc = nullptr;
    const float* nv_gs = nullptr;
    const void* err_norm = nullptr; // fp16 [262144]
};

struct MTPWeights {
    bool loaded = false;
    FP8LinearView linear, wq, wk, wv, wo, sh_w1, sh_w2, r_down, r_up;
    const void* norm_h = nullptr;
    const void* norm_e = nullptr;
    const void* norm_out = nullptr;
    const void* sc_norm = nullptr;
    const void* gate = nullptr;
    const float* rbias = nullptr;
    const void* r_norm = nullptr;
    const void* attn_norm = nullptr;
    const void* ffn_norm = nullptr;
    const uint8_t* w1_bits = nullptr;
    const void* w1_sc = nullptr; // fp16
    const uint8_t* w2_bits = nullptr;
    const void* w2_sc = nullptr; // fp16
};

struct ModelWeights {
    // Tables
    const void* rht_128_t_bf16 = nullptr;
    const int8_t* gvq256_i8 = nullptr;
    const float* gvq256_f32 = nullptr;
    const float* gvq256_n2 = nullptr;
    float gvq256_sc = 0.0f;

    // Global
    const uint8_t* embed_fp8 = nullptr;
    const void* embed_row_scale = nullptr; // fp16 [262144]
    FP8LinearView lm_head;
    const float* final_read_logit = nullptr;
    const void* final_norm = nullptr;

    // Stacked GDP tables for 1-launch 32L commit replay
    const void* gdp_all_conv_w = nullptr;  // bf16 [32, 16896, 4]
    const float* gdp_all_a_log = nullptr;  // f32 [32, 24]
    const float* gdp_all_dt_bias = nullptr;// f32 [32, 24]

    std::array<BlockWeights, NUM_BLOCKS> blocks{};
    ShortlistWeights shortlist{};
    MTPWeights mtp{};
};

struct ZLBinHeader {
    char magic[4];
    uint32_t version;
    uint32_t num_tensors;
    uint32_t flags;
    uint64_t meta_json_offset;
    uint64_t meta_json_size;
    uint64_t data_offset;
    uint64_t total_file_bytes;
    uint64_t base_bytes;
    uint64_t shortlist_bytes;
    uint64_t mtp_bytes;
    uint64_t meta_fnv1a64;
};
static_assert(sizeof(ZLBinHeader) == 80, "ZLBinHeader must be exactly 80 bytes");

uint64_t fnv1a64(const void* data, std::size_t nbytes);
bool verify_ptr_is_device(const void* ptr);

class ZLBinModel {
public:
    static ZLBinModel load(const std::string& path, bool load_shortlist = true, bool load_mtp = true);

    const ModelWeights& weights() const { return weights_; }
    const TensorView* find(const std::string& name) const;
    const ZLBinHeader& header() const { return header_; }
    double load_elapsed_s() const { return load_elapsed_s_; }
    std::size_t loaded_logical_bytes() const { return loaded_logical_bytes_; }
    std::size_t slab_bytes() const { return slab_.size_bytes(); }
    bool has_shortlist() const { return weights_.shortlist.loaded; }
    bool has_mtp() const { return weights_.mtp.loaded; }

    // Verifies every loaded tensor resides strictly on GPU device memory (0% offload!)
    std::size_t assert_zero_offload() const;

private:
    ZLBinHeader header_{};
    ModelWeights weights_{};
    CudaSlab slab_;
    std::unordered_map<std::string, TensorView> tensors_;
    std::size_t loaded_logical_bytes_ = 0;
    double load_elapsed_s_ = 0.0;
};

} // namespace zl
