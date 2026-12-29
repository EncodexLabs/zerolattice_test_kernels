#include "zl_arena.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <variant>

namespace zl {
namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// ---------------------------------------------------------------------------
// Minimal self-contained JSON value & recursive-descent parser (0 external deps!)
// ---------------------------------------------------------------------------
struct JsonVal {
    using Object = std::unordered_map<std::string, JsonVal>;
    using Array = std::vector<JsonVal>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v = nullptr;

    bool is_obj() const { return std::holds_alternative<Object>(v); }
    bool is_arr() const { return std::holds_alternative<Array>(v); }
    bool is_str() const { return std::holds_alternative<std::string>(v); }
    bool is_num() const { return std::holds_alternative<double>(v); }

    const Object& as_obj() const { return std::get<Object>(v); }
    const Array& as_arr() const { return std::get<Array>(v); }
    const std::string& as_str() const { return std::get<std::string>(v); }
    double as_num() const { return std::get<double>(v); }
    uint64_t as_u64() const { return static_cast<uint64_t>(std::llround(std::get<double>(v))); }
    int64_t as_i64() const { return static_cast<int64_t>(std::llround(std::get<double>(v))); }

    const JsonVal& at(const std::string& k) const {
        const auto& o = as_obj();
        auto it = o.find(k);
        if (it == o.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }
    const JsonVal* get(const std::string& k) const {
        if (!is_obj()) return nullptr;
        const auto& o = as_obj();
        auto it = o.find(k);
        return (it == o.end()) ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        if (pos_ != s_.size()) throw std::runtime_error("JSON trailing chars");
        return v;
    }

private:
    const std::string& s_;
    std::size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("JSON unexpected EOF");
        return s_[pos_];
    }
    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') return JsonVal{parse_str()};
        if (c == 't') { expect("true"); return JsonVal{true}; }
        if (c == 'f') { expect("false"); return JsonVal{false}; }
        if (c == 'n') { expect("null"); return JsonVal{nullptr}; }
        return parse_num();
    }
    void expect(const char* lit) {
        for (const char* p = lit; *p; ++p) {
            if (peek() != *p) throw std::runtime_error("JSON invalid literal");
            ++pos_;
        }
    }
    std::string parse_str() {
        if (peek() != '"') throw std::runtime_error("JSON expected quote");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                char e = peek(); ++pos_;
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    // Minimal ASCII escape pass-through
                    if (pos_ + 4 > s_.size()) throw std::runtime_error("JSON bad unicode escape");
                    unsigned int cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = s_[pos_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                        else throw std::runtime_error("JSON bad hex");
                    }
                    out.push_back(cp < 128 ? static_cast<char>(cp) : '?');
                } else {
                    throw std::runtime_error("JSON bad escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }
    JsonVal parse_num() {
        std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
            if ((s_[pos_] == '+' || s_[pos_] == '-') && pos_ > start && s_[pos_ - 1] != 'e' && s_[pos_ - 1] != 'E') break;
            ++pos_;
        }
        std::string sub = s_.substr(start, pos_ - start);
        if (sub.empty()) throw std::runtime_error("JSON bad number");
        return JsonVal{std::stod(sub)};
    }
    JsonVal parse_arr() {
        ++pos_; // '['
        JsonVal::Array arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return JsonVal{std::move(arr)}; }
        while (true) {
            arr.push_back(parse_val());
            skip_ws();
            char c = peek(); ++pos_;
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("JSON expected comma in array");
        }
        return JsonVal{std::move(arr)};
    }
    JsonVal parse_obj() {
        ++pos_; // '{'
        JsonVal::Object obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return JsonVal{std::move(obj)}; }
        while (true) {
            skip_ws();
            std::string k = parse_str();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("JSON expected colon");
            ++pos_;
            obj.emplace(std::move(k), parse_val());
            skip_ws();
            char c = peek(); ++pos_;
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("JSON expected comma in object");
        }
        return JsonVal{std::move(obj)};
    }
};

void pread_exact(int fd, void* dst, std::size_t nbytes, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    std::size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) {
            throw std::runtime_error("pread failed at offset " + std::to_string(offset + done));
        }
        done += static_cast<std::size_t>(r);
    }
}

struct FileGuard {
    int fd = -1;
    explicit FileGuard(const std::string& p) : fd(::open(p.c_str(), O_RDONLY)) {
        if (fd < 0) throw std::runtime_error("Failed to open zlbin: " + p);
    }
    ~FileGuard() { if (fd >= 0) ::close(fd); }
};

struct PinnedHostGuard {
    void* ptr = nullptr;
    explicit PinnedHostGuard(std::size_t nbytes) {
        cuda_check(cudaMallocHost(&ptr, nbytes), "cudaMallocHost staging");
    }
    ~PinnedHostGuard() { if (ptr) cudaFreeHost(ptr); }
};

struct StreamGuard {
    cudaStream_t s = nullptr;
    StreamGuard() { cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~StreamGuard() { if (s) cudaStreamDestroy(s); }
};

} // namespace

// ---------------------------------------------------------------------------
// CudaSlab
// ---------------------------------------------------------------------------
CudaSlab::CudaSlab(std::size_t bytes) : size_(bytes) {
    if (bytes > 0) {
        cuda_check(cudaMalloc(&ptr_, bytes), "CudaSlab cudaMalloc");
    }
}

CudaSlab::~CudaSlab() {
    if (ptr_) {
        cudaFree(ptr_);
        ptr_ = nullptr;
    }
}

CudaSlab::CudaSlab(CudaSlab&& o) noexcept
    : ptr_(o.ptr_), size_(o.size_), offset_(o.offset_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
    o.offset_ = 0;
}

CudaSlab& CudaSlab::operator=(CudaSlab&& o) noexcept {
    if (this != &o) {
        if (ptr_) cudaFree(ptr_);
        ptr_ = o.ptr_;
        size_ = o.size_;
        offset_ = o.offset_;
        o.ptr_ = nullptr;
        o.size_ = 0;
        o.offset_ = 0;
    }
    return *this;
}

void* CudaSlab::alloc_aligned(std::size_t nbytes, std::size_t align) {
    std::size_t base = (offset_ + align - 1) & ~(align - 1);
    if (base + nbytes > size_) {
        throw std::runtime_error("CudaSlab overflow: need " + std::to_string(base + nbytes) + " > " + std::to_string(size_));
    }
    void* out = static_cast<uint8_t*>(ptr_) + base;
    offset_ = base + nbytes;
    return out;
}

uint64_t fnv1a64(const void* data, std::size_t nbytes) {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool verify_ptr_is_device(const void* ptr) {
    if (ptr == nullptr) return false;
    cudaPointerAttributes attr{};
    cudaError_t rc = cudaPointerGetAttributes(&attr, ptr);
    if (rc != cudaSuccess) {
        cudaGetLastError(); // clear sticky error from host pointer probe
        return false;
    }
    return attr.type == cudaMemoryTypeDevice;
}

// ---------------------------------------------------------------------------
// ZLBinModel
// ---------------------------------------------------------------------------
const TensorView* ZLBinModel::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

std::size_t ZLBinModel::assert_zero_offload() const {
    if (tensors_.empty()) {
        throw std::runtime_error("assert_zero_offload called on empty model");
    }
    std::size_t tot = 0;
    for (const auto& [name, tv] : tensors_) {
        if (!verify_ptr_is_device(tv.ptr)) {
            throw std::runtime_error("Offload violation: tensor not on GPU device: " + name);
        }
        tot += tv.nbytes;
    }
    return tot;
}

ZLBinModel ZLBinModel::load(const std::string& path, bool load_shortlist, bool load_mtp) {
    auto t0 = std::chrono::steady_clock::now();
    ZLBinModel model;
    FileGuard fg(path);

    pread_exact(fg.fd, &model.header_, sizeof(ZLBinHeader), 0);
    const auto& h = model.header_;
    if (std::memcmp(h.magic, "ZLBN", 4) != 0) {
        throw std::runtime_error("Invalid ZLBN magic in " + path);
    }
    if (h.version != 1) {
        throw std::runtime_error("Unsupported ZLBN version: " + std::to_string(h.version));
    }
    if (h.meta_json_size == 0 || h.meta_json_size > (64ULL << 20)) {
        throw std::runtime_error("Invalid ZLBN meta_json_size");
    }

    std::string meta_str(h.meta_json_size, '\0');
    pread_exact(fg.fd, meta_str.data(), h.meta_json_size, h.meta_json_offset);
    uint64_t got_hash = fnv1a64(meta_str.data(), meta_str.size());
    if (got_hash != h.meta_fnv1a64) {
        throw std::runtime_error("ZLBN metadata checksum mismatch (corrupt header or JSON)");
    }

    JsonVal root = JsonParser(meta_str).parse();
    const auto& j_tensors = root.at("tensors").as_arr();
    if (j_tensors.size() != h.num_tensors) {
        throw std::runtime_error("ZLBN num_tensors mismatch");
    }

    auto want_section = [&](const std::string& sec) -> bool {
        if (sec == "base") return true;
        if (sec == "shortlist") return load_shortlist;
        if (sec == "mtp") return load_mtp;
        return false;
    };

    // Pass 1: compute exact aligned slab size for requested sections
    struct Entry {
        std::string name, dtype, section, sha256_8;
        uint64_t head_fnv1a64 = 0;
        std::vector<int64_t> shape;
        uint64_t file_offset = 0;
        std::size_t nbytes = 0;
        std::size_t slab_offset = 0;
    };
    std::vector<Entry> entries;
    entries.reserve(j_tensors.size());
    std::size_t slab_need = 0;
    for (const auto& jt : j_tensors) {
        std::string sec = jt.at("section").as_str();
        if (!want_section(sec)) continue;
        Entry e;
        e.name = jt.at("name").as_str();
        e.dtype = jt.at("dtype").as_str();
        e.section = sec;
        e.sha256_8 = jt.at("sha256_8").as_str();
        if (const auto* hf = jt.get("head_fnv1a64")) e.head_fnv1a64 = std::stoull(hf->as_str());
        for (const auto& d : jt.at("shape").as_arr()) e.shape.push_back(d.as_i64());
        e.file_offset = jt.at("offset").as_u64();
        e.nbytes = static_cast<std::size_t>(jt.at("nbytes").as_u64());
        if (e.file_offset + e.nbytes > h.total_file_bytes) {
            throw std::runtime_error("ZLBN tensor out of file bounds: " + e.name);
        }
        e.slab_offset = slab_need;
        slab_need += align_up_256(e.nbytes);
        model.loaded_logical_bytes_ += e.nbytes;
        entries.push_back(std::move(e));
    }

    // Allocate ONE single contiguous GPU slab (zero PyTorch allocator fragmentation!)
    model.slab_ = CudaSlab(slab_need);

    // Stream contiguous file runs via 64 MiB pinned staging buffer (peak host RSS < 256 MiB!)
    constexpr std::size_t kStageBytes = 64ULL << 20;
    PinnedHostGuard stage(kStageBytes);
    StreamGuard stream;

    uint8_t* gpu_base = static_cast<uint8_t*>(model.slab_.data());
    for (const auto& e : entries) {
        uint8_t* dst = gpu_base + e.slab_offset;
        std::size_t done = 0;
        while (done < e.nbytes) {
            std::size_t chunk = std::min(kStageBytes, e.nbytes - done);
            pread_exact(fg.fd, stage.ptr, chunk, e.file_offset + done);
            cuda_check(cudaMemcpyAsync(dst + done, stage.ptr, chunk, cudaMemcpyHostToDevice, stream.s), "H2D copy");
            cuda_check(cudaStreamSynchronize(stream.s), "H2D sync");
            done += chunk;
        }
        TensorView tv;
        tv.ptr = dst;
        tv.nbytes = e.nbytes;
        tv.dtype = e.dtype;
        tv.section = e.section;
        tv.sha256_8 = e.sha256_8;
        tv.head_fnv1a64 = e.head_fnv1a64;
        tv.shape = e.shape;
        model.tensors_.emplace(e.name, std::move(tv));
    }

    // Wire typed ModelWeights struct
    auto req = [&](const std::string& name) -> const TensorView& {
        const auto* tv = model.find(name);
        if (!tv) throw std::runtime_error("ZLBN missing required tensor: " + name);
        return *tv;
    };
    auto opt = [&](const std::string& name) -> const void* {
        const auto* tv = model.find(name);
        return tv ? tv->ptr : nullptr;
    };
    auto bind_fp8 = [&](const std::string& pref) -> FP8LinearView {
        const auto& w = req(pref + ".weight_fp8");
        const auto& rs = req(pref + ".row_scale");
        return FP8LinearView{w.as<uint8_t>(), rs.as<float>(), static_cast<int>(w.shape[0]), static_cast<int>(w.shape[1])};
    };
    auto bind_nvfp4 = [&](const std::string& pref) -> NVFP4LinearView {
        const auto& p = req(pref + ".payload");
        const auto& s = req(pref + ".scales");
        const auto& g = req(pref + ".global_scales");
        NVFP4LinearView v{p.as<uint8_t>(), s.as<uint8_t>(), g.as<float>(), nullptr, 0, 0};
        if (const auto* cs = model.find(pref + ".ch_scale")) v.ch_scale = cs->as<float>();
        if (p.shape.size() >= 2) {
            v.out_features = static_cast<int>(p.shape[0]);
            v.in_features = static_cast<int>(p.shape[1] * 2);
        }
        return v;
    };

    auto& mw = model.weights_;
    mw.rht_128_t_bf16 = req("tables.rht_128_t_bf16").ptr;
    mw.gvq256_i8 = req("tables.gvq256_i8").as<int8_t>();
    mw.gvq256_f32 = req("tables.gvq256_f32").as<float>();
    mw.gvq256_n2 = req("tables.gvq256_n2").as<float>();
    mw.gvq256_sc = static_cast<float>(root.at("gvq256_sc").as_num());

    mw.embed_fp8 = req("embed.weight_fp8").as<uint8_t>();
    mw.embed_row_scale = req("embed.row_scale").ptr;
    mw.lm_head = bind_fp8("lm_head");
    mw.final_read_logit = req("final.read_logit").as<float>();
    mw.final_norm = req("final.norm").ptr;

    mw.gdp_all_conv_w = req("gdp_all.conv_w").ptr;
    mw.gdp_all_a_log = req("gdp_all.a_log").as<float>();
    mw.gdp_all_dt_bias = req("gdp_all.dt_bias").as<float>();

    const auto& j_blocks = root.at("blocks").as_obj();
    for (int bi = 0; bi < NUM_BLOCKS; ++bi) {
        char bbuf[16];
        std::snprintf(bbuf, sizeof(bbuf), "b%02d", bi);
        std::string bp(bbuf);
        auto& bw = mw.blocks[bi];
        bw.spec = BLOCK_SPECS[bi];
        bw.attn_norm = req(bp + ".attn_norm").ptr;
        bw.attn_read_logit = req(bp + ".attn_read_logit").as<float>();
        bw.attn_write_logit = req(bp + ".attn_write_logit").as<float>();
        bw.attn_ret_logit = req(bp + ".attn_ret_logit").as<float>();

        if (bw.spec.is_gdp()) {
            bw.gdp_wq = bind_nvfp4(bp + ".mixer.wq"); bw.gdp_wq.out_features = GDP_Q_DIM; bw.gdp_wq.in_features = DIM;
            bw.gdp_wk = bind_nvfp4(bp + ".mixer.wk"); bw.gdp_wk.out_features = GDP_K_DIM; bw.gdp_wk.in_features = DIM;
            bw.gdp_wv = bind_nvfp4(bp + ".mixer.wv"); bw.gdp_wv.out_features = GDP_V_DIM_TOT; bw.gdp_wv.in_features = DIM;
            bw.gdp_wo_gate = bind_nvfp4(bp + ".mixer.wo_gate"); bw.gdp_wo_gate.out_features = GDP_O_DIM; bw.gdp_wo_gate.in_features = DIM;
            bw.gdp_wo = bind_nvfp4(bp + ".mixer.wo"); bw.gdp_wo.out_features = DIM; bw.gdp_wo.in_features = GDP_O_DIM;
            bw.gdp_w_decay = req(bp + ".mixer.w_decay").ptr;
            bw.gdp_w_beta = req(bp + ".mixer.w_beta").ptr;
            bw.gdp_o_norm = req(bp + ".mixer.o_norm").ptr;
            int lg = bw.spec.mixer_li;
            bw.gdp_conv_w = static_cast<const uint16_t*>(mw.gdp_all_conv_w) + static_cast<std::size_t>(lg) * GDP_CONV_DIM * GDP_CONV_K;
            bw.gdp_a_log = mw.gdp_all_a_log + static_cast<std::size_t>(lg) * GDP_V_HEADS;
            bw.gdp_dt_bias = mw.gdp_all_dt_bias + static_cast<std::size_t>(lg) * GDP_V_HEADS;
        } else {
            bw.dsa_wq = bind_fp8(bp + ".mixer.wq");
            bw.dsa_wk = bind_fp8(bp + ".mixer.wk");
            bw.dsa_wv = bind_fp8(bp + ".mixer.wv");
            bw.dsa_wo = bind_fp8(bp + ".mixer.wo");
            bw.dsa_q_in_ln_w = req(bp + ".mixer.q_in_ln_w").ptr;
            bw.dsa_q_in_ln_b = req(bp + ".mixer.q_in_ln_b").ptr;
            bw.dsa_k_ln_w = req(bp + ".mixer.k_ln_w").ptr;
            bw.dsa_k_ln_b = req(bp + ".mixer.k_ln_b").ptr;
            bw.dsa_idx_wq_b = req(bp + ".mixer.idx_wq_b").ptr;
            bw.dsa_idx_wk = req(bp + ".mixer.idx_wk").ptr;
            bw.dsa_idx_wproj = req(bp + ".mixer.idx_wproj").ptr;
            bw.dsa_idx_scale = static_cast<float>(j_blocks.at(bp).at("idx_scale").as_num());
        }

        if (bw.spec.is_dense()) {
            bw.ffn_norm = req(bp + ".ffn_norm").ptr;
            bw.ffn_read_logit = req(bp + ".ffn_read_logit").as<float>();
            bw.ffn_write_logit = req(bp + ".ffn_write_logit").as<float>();
            bw.ffn_ret_logit = req(bp + ".ffn_ret_logit").as<float>();
            bw.dense_w1 = bind_nvfp4(bp + ".mlp.w1"); bw.dense_w1.out_features = DENSE_FFN_DIM; bw.dense_w1.in_features = DIM;
            bw.dense_w2 = bind_nvfp4(bp + ".mlp.w2"); bw.dense_w2.out_features = DIM; bw.dense_w2.in_features = DENSE_FFN_DIM;
        } else if (bw.spec.is_moe()) {
            bw.ffn_norm = req(bp + ".ffn_norm").ptr;
            bw.ffn_read_logit = req(bp + ".ffn_read_logit").as<float>();
            bw.ffn_write_logit = req(bp + ".ffn_write_logit").as<float>();
            bw.ffn_ret_logit = req(bp + ".ffn_ret_logit").as<float>();
            bw.shortcut_norm = req(bp + ".mlp.shortcut_norm").ptr;
            bw.shortcut_read_logit = req(bp + ".mlp.shortcut_read_logit").as<float>();
            bw.gate = req(bp + ".mlp.gate").ptr;
            bw.router_biases = req(bp + ".mlp.router_biases").as<float>();
            bw.routed_expert_norm = req(bp + ".mlp.routed_expert_norm").ptr;
            bw.r_down = bind_fp8(bp + ".mlp.r_down");
            bw.r_up = bind_fp8(bp + ".mlp.r_up");
            bw.shared_w1 = bind_nvfp4(bp + ".mlp.shared_w1"); bw.shared_w1.out_features = MOE_SHARED_DIM; bw.shared_w1.in_features = DIM;
            bw.shared_w2 = bind_fp8(bp + ".mlp.shared_w2");

            int mode_i = static_cast<int>(j_blocks.at(bp).at("expert_mode").as_i64());
            bw.expert_mode = static_cast<ExpertMode>(mode_i);
            if (bw.expert_mode == ExpertMode::PACKED_FULL) {
                const auto& p1 = req(bp + ".mlp.experts.w1_pay");
                const auto& s1 = req(bp + ".mlp.experts.w1_sc");
                const auto& g1 = req(bp + ".mlp.experts.w1_gs");
                const auto& p2 = req(bp + ".mlp.experts.w2_pay");
                const auto& s2 = req(bp + ".mlp.experts.w2_sc");
                const auto& g2 = req(bp + ".mlp.experts.w2_gs");
                bw.w1_b = VQ8ZBatchView{p1.as<uint16_t>(), s1.as<uint8_t>(), g1.as<float>(), static_cast<int>(p1.shape[0]), MOE_HIDDEN_DIM, MOE_LATENT_DIM};
                bw.w2_b = VQ8ZBatchView{p2.as<uint16_t>(), s2.as<uint8_t>(), g2.as<float>(), static_cast<int>(p2.shape[0]), MOE_LATENT_DIM, MOE_HIDDEN_DIM};
            } else if (bw.expert_mode == ExpertMode::MXFP4_FULL) {
                const auto& w1 = req(bp + ".mlp.experts.mx_w1_w");
                const auto& s1 = req(bp + ".mlp.experts.mx_w1_s");
                const auto& w2 = req(bp + ".mlp.experts.mx_w2_w");
                const auto& s2 = req(bp + ".mlp.experts.mx_w2_s");
                bw.mx_w1 = MXFP4BatchView{w1.as<uint8_t>(), s1.as<uint8_t>(), static_cast<int>(w1.shape[0]), MOE_HIDDEN_DIM, MOE_LATENT_DIM};
                bw.mx_w2 = MXFP4BatchView{w2.as<uint8_t>(), s2.as<uint8_t>(), static_cast<int>(w2.shape[0]), MOE_LATENT_DIM, MOE_HIDDEN_DIM};
            } else {
                bw.is_vip = req(bp + ".mlp.experts.is_vip").as<uint8_t>();
                bw.local_id = req(bp + ".mlp.experts.local_id").as<int32_t>();
                const auto& vw1 = req(bp + ".mlp.experts.vip_w1_w");
                const auto& vs1 = req(bp + ".mlp.experts.vip_w1_s");
                const auto& vw2 = req(bp + ".mlp.experts.vip_w2_w");
                const auto& vs2 = req(bp + ".mlp.experts.vip_w2_s");
                bw.mx_w1 = MXFP4BatchView{vw1.as<uint8_t>(), vs1.as<uint8_t>(), static_cast<int>(vw1.shape[0]), MOE_HIDDEN_DIM, MOE_LATENT_DIM};
                bw.mx_w2 = MXFP4BatchView{vw2.as<uint8_t>(), vs2.as<uint8_t>(), static_cast<int>(vw2.shape[0]), MOE_LATENT_DIM, MOE_HIDDEN_DIM};
                const auto& cp1 = req(bp + ".mlp.experts.cold_w1_pay");
                const auto& cs1 = req(bp + ".mlp.experts.cold_w1_sc");
                const auto& cg1 = req(bp + ".mlp.experts.cold_w1_gs");
                const auto& cp2 = req(bp + ".mlp.experts.cold_w2_pay");
                const auto& cs2 = req(bp + ".mlp.experts.cold_w2_sc");
                const auto& cg2 = req(bp + ".mlp.experts.cold_w2_gs");
                bw.w1_b = VQ8ZBatchView{cp1.as<uint16_t>(), cs1.as<uint8_t>(), cg1.as<float>(), static_cast<int>(cp1.shape[0]), MOE_HIDDEN_DIM, MOE_LATENT_DIM};
                bw.w2_b = VQ8ZBatchView{cp2.as<uint16_t>(), cs2.as<uint8_t>(), cg2.as<float>(), static_cast<int>(cp2.shape[0]), MOE_LATENT_DIM, MOE_HIDDEN_DIM};
            }
        }
        (void)opt;
    }

    if (load_shortlist && model.find("sl.nv_pay")) {
        mw.shortlist.loaded = true;
        mw.shortlist.nv_pay = req("sl.nv_pay").as<uint8_t>();
        mw.shortlist.nv_sc = req("sl.nv_sc").as<uint8_t>();
        mw.shortlist.nv_gs = req("sl.nv_gs").as<float>();
        mw.shortlist.err_norm = req("sl.err_norm").ptr;
    }

    if (load_mtp && model.find("mtp.experts.w1_bits")) {
        mw.mtp.loaded = true;
        mw.mtp.linear = bind_fp8("mtp.dense.linear");
        mw.mtp.wq = bind_fp8("mtp.dense.wq");
        mw.mtp.wk = bind_fp8("mtp.dense.wk");
        mw.mtp.wv = bind_fp8("mtp.dense.wv");
        mw.mtp.wo = bind_fp8("mtp.dense.wo");
        mw.mtp.sh_w1 = bind_fp8("mtp.dense.sh_w1");
        mw.mtp.sh_w2 = bind_fp8("mtp.dense.sh_w2");
        mw.mtp.r_down = bind_fp8("mtp.dense.r_down");
        mw.mtp.r_up = bind_fp8("mtp.dense.r_up");
        mw.mtp.norm_h = req("mtp.vec.norm_h").ptr;
        mw.mtp.norm_e = req("mtp.vec.norm_e").ptr;
        mw.mtp.norm_out = req("mtp.vec.norm_out").ptr;
        mw.mtp.sc_norm = req("mtp.vec.sc_norm").ptr;
        mw.mtp.gate = req("mtp.vec.gate").ptr;
        mw.mtp.rbias = req("mtp.vec.rbias").as<float>();
        mw.mtp.r_norm = req("mtp.vec.r_norm").ptr;
        mw.mtp.attn_norm = req("mtp.vec.attn_norm").ptr;
        mw.mtp.ffn_norm = req("mtp.vec.ffn_norm").ptr;
        mw.mtp.w1_bits = req("mtp.experts.w1_bits").as<uint8_t>();
        mw.mtp.w1_sc = req("mtp.experts.w1_sc").ptr;
        mw.mtp.w2_bits = req("mtp.experts.w2_bits").as<uint8_t>();
        mw.mtp.w2_sc = req("mtp.experts.w2_sc").ptr;
    }

    auto t1 = std::chrono::steady_clock::now();
    model.load_elapsed_s_ = std::chrono::duration<double>(t1 - t0).count();
    return model;
}

} // namespace zl
