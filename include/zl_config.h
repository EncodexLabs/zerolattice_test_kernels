#pragma once

#include <array>
#include <cstdint>

namespace zl {

// Exact Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) architecture constants (matches v2/config_m5.py)
inline constexpr int DIM = 3072;
inline constexpr int VOCAB_SIZE = 262144;
inline constexpr float NORM_EPS = 1e-5f;
inline constexpr int MAX_POS = 1048576;
inline constexpr int MAX_CTX_EXTENDED = 2097152;
inline constexpr const char* HYBRID_PATTERN =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline constexpr int NUM_SUBLAYERS = 72;
inline constexpr int NUM_BLOCKS = 40;
inline constexpr int NUM_GDP_LAYERS = 32;
inline constexpr int NUM_DSA_LAYERS = 8;
inline constexpr int NUM_MOE_LAYERS = 28;
inline constexpr int NUM_DENSE_FFN_LAYERS = 4;

inline constexpr int WIDE_NUM_STREAMS = 3;
inline constexpr float WIDE_MAX_FORGET = 0.1f;
inline constexpr float CLAMP_SCALE = 16.0f;
inline constexpr int DENSE_FFN_DIM = 12288;

// Gated DeltaProduct (32 layers)
inline constexpr int GDP_QK_HEADS = 24;
inline constexpr int GDP_V_HEADS = 24;
inline constexpr int GDP_QK_DIM = 128;
inline constexpr int GDP_V_DIM = 64;
inline constexpr int GDP_CONV_K = 4;
inline constexpr int GDP_HOUSEHOLDER = 3;
inline constexpr int GDP_Q_DIM = GDP_QK_HEADS * GDP_QK_DIM;                    // 3072
inline constexpr int GDP_K_DIM = GDP_QK_HEADS * GDP_HOUSEHOLDER * GDP_QK_DIM;  // 9216
inline constexpr int GDP_V_DIM_TOT = GDP_V_HEADS * GDP_HOUSEHOLDER * GDP_V_DIM;// 4608
inline constexpr int GDP_O_DIM = GDP_V_HEADS * GDP_V_DIM;                      // 1536
inline constexpr int GDP_CONV_DIM = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM_TOT;     // 16896
inline constexpr int GDP_DB_DIM = GDP_V_HEADS + GDP_V_HEADS * GDP_HOUSEHOLDER; // 96

// DSA Sparse MQA (8 layers, NoPE)
inline constexpr int DSA_Q_HEADS = 16;
inline constexpr int DSA_KV_HEADS = 1;
inline constexpr int DSA_HEAD_DIM = 256;
inline constexpr int DSA_TOPK = 2048;
inline constexpr int DSA_IDX_HEADS = 4;
inline constexpr int DSA_IDX_DIM = 128;
inline constexpr float DSA_IDX_NORM_EPS = 1e-6f;
inline constexpr float DSA_IDX_SCALE = 0.04419417382415922f; // (128^-0.5) * (4^-0.5)

// Shortcut Latent MoE (28 layers)
inline constexpr int MOE_NUM_EXPERTS = 512;
inline constexpr int MOE_TOP_K = 10;
inline constexpr int MOE_LATENT_DIM = 768;
inline constexpr int MOE_HIDDEN_DIM = 4096;
inline constexpr float MOE_ROUTED_SCALE = 3.16f;
inline constexpr int MOE_SHARED_DIM = 4096;

// Paging & KV geometry
inline constexpr int PAGE_TOKENS = 64;
inline constexpr int HOT_PAGES = 4;
inline constexpr int P_COARSE_DEFAULT = 512;
inline constexpr std::array<int, 12> PAGE_CAP_BUCKETS = {8, 32, 64, 128, 256, 384, 544, 1024, 2048, 8192, 16384, 32768};
inline constexpr std::size_t ZL2_PAGE_BYTES_PER_LAYER = 11392; // 178 B/tok * 64 tok
inline constexpr std::size_t ZL2_PAGE_BYTES_8L = NUM_DSA_LAYERS * ZL2_PAGE_BYTES_PER_LAYER; // 91,136 B (89.0 KiB)
inline constexpr std::size_t FP8_PAGE_BYTES_PER_LAYER = 64 * (256 + 8 + 256 + 8 + 128 + 4); // 42,240 B
inline constexpr std::size_t FP8_PAGE_BYTES_8L = NUM_DSA_LAYERS * FP8_PAGE_BYTES_PER_LAYER; // 337,920 B

// Hardware longevity hard limits (NEVER raise!)
inline constexpr double MAX_POWER_LIMIT_W = 420.5;
inline constexpr double MAX_CORE_TEMP_C = 78.0;
inline constexpr double MAX_MEM_TEMP_C = 92.0;

// Tekken v15 special token IDs
inline constexpr int TOK_BOS = 1;
inline constexpr int TOK_EOS = 2;
inline constexpr int TOK_THINK = 34;
inline constexpr int TOK_END_THINK = 35;
inline constexpr int TOK_TOOL_CALLS = 9;

enum class MixerType : uint8_t { GDP = 0, DSA = 1 };
enum class FFNType : uint8_t { NONE = 0, DENSE = 1, MOE = 2 };
enum class ExpertMode : uint8_t { PACKED_FULL = 0, MXFP4_FULL = 1, VIP_MXFP4_COLD_PACKED = 2 };

struct BlockSpec {
    int block_idx;
    MixerType mixer;
    FFNType ffn;
    int mixer_sublayer;
    int ffn_sublayer; // -1 if NONE
    int mixer_li;     // index in [0..31] for GDP or [0..7] for DSA
    bool is_gdp() const { return mixer == MixerType::GDP; }
    bool is_dsa() const { return mixer == MixerType::DSA; }
    bool is_moe() const { return ffn == FFNType::MOE; }
    bool is_dense() const { return ffn == FFNType::DENSE; }
};

inline constexpr std::array<BlockSpec, NUM_BLOCKS> make_block_specs() {
    std::array<BlockSpec, NUM_BLOCKS> specs{};
    int blk = -1;
    int gdp_li = 0;
    int dsa_li = 0;
    for (int si = 0; si < NUM_SUBLAYERS; ++si) {
        char ch = HYBRID_PATTERN[si];
        if (ch == 'M' || ch == '*') {
            ++blk;
            MixerType mt = (ch == 'M') ? MixerType::GDP : MixerType::DSA;
            int mli = (ch == 'M') ? gdp_li++ : dsa_li++;
            specs[blk] = BlockSpec{blk, mt, FFNType::NONE, si, -1, mli};
        } else {
            specs[blk].ffn = (ch == '-') ? FFNType::DENSE : FFNType::MOE;
            specs[blk].ffn_sublayer = (ch == '-') ? si : specs[blk].mixer_sublayer;
        }
    }
    return specs;
}

inline constexpr std::array<BlockSpec, NUM_BLOCKS> BLOCK_SPECS = make_block_specs();

} // namespace zl
