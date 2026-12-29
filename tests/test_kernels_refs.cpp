#include "zl_arena.h"
#include "zl_config.h"
#include "zl_kernels.h"
#include "zl_telemetry.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct RefBlob {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
    std::size_t numel() const {
        std::size_t n = 1;
        for (auto s : shape) n *= (std::size_t)s;
        return n;
    }
};

static uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}
static uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

static std::string skip_ws(const std::string& s, std::size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    return {};
}
static std::string parse_str(const std::string& s, std::size_t& p) {
    skip_ws(s, p);
    if (s[p++] != '"') throw std::runtime_error("Expected quote");
    std::string o;
    while (p < s.size() && s[p] != '"') { o.push_back(s[p++]); }
    ++p;
    return o;
}
static int64_t parse_i64(const std::string& s, std::size_t& p) {
    skip_ws(s, p);
    std::size_t end = p;
    if (s[end] == '-') ++end;
    while (end < s.size() && s[end] >= '0' && s[end] <= '9') ++end;
    int64_t v = std::stoll(s.substr(p, end - p));
    p = end;
    return v;
}

std::unordered_map<std::string, RefBlob> load_refs(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open refs: " + path);
    uint8_t hdr[16];
    f.read(reinterpret_cast<char*>(hdr), 16);
    if (std::memcmp(hdr, "ZLRF", 4) != 0) throw std::runtime_error("Bad ZLRF magic");
    uint32_t meta_len = read_u32_le(hdr + 4);
    uint64_t data_off = read_u64_le(hdr + 8);
    std::string meta(meta_len, '\0');
    f.read(meta.data(), meta_len);

    std::unordered_map<std::string, RefBlob> out;
    std::size_t pos = meta.find('[');
    if (pos == std::string::npos) throw std::runtime_error("Bad ZLRF meta");
    ++pos;
    while (pos < meta.size()) {
        skip_ws(meta, pos);
        if (meta[pos] == ']') break;
        if (meta[pos] == ',') { ++pos; continue; }
        if (meta[pos] != '{') throw std::runtime_error("Bad ZLRF entry");
        ++pos;
        std::string name, dtype;
        std::vector<int64_t> shape;
        uint64_t off = 0, nbytes = 0;
        while (pos < meta.size()) {
            skip_ws(meta, pos);
            if (meta[pos] == '}') { ++pos; break; }
            if (meta[pos] == ',') { ++pos; continue; }
            std::string k = parse_str(meta, pos);
            skip_ws(meta, pos); ++pos; // ':'
            if (k == "name") name = parse_str(meta, pos);
            else if (k == "dtype") dtype = parse_str(meta, pos);
            else if (k == "offset") off = (uint64_t)parse_i64(meta, pos);
            else if (k == "nbytes") nbytes = (uint64_t)parse_i64(meta, pos);
            else if (k == "shape") {
                skip_ws(meta, pos); ++pos; // '['
                while (pos < meta.size()) {
                    skip_ws(meta, pos);
                    if (meta[pos] == ']') { ++pos; break; }
                    if (meta[pos] == ',') { ++pos; continue; }
                    shape.push_back(parse_i64(meta, pos));
                }
            }
        }
        RefBlob b{dtype, shape, std::vector<uint8_t>(nbytes)};
        f.seekg((std::streamoff)(data_off + off));
        f.read(reinterpret_cast<char*>(b.data.data()), (std::streamsize)nbytes);
        out[name] = std::move(b);
    }
    return out;
}

template <typename T>
static T* upload_blob(const RefBlob& b, cudaStream_t st) {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<std::size_t>(16, b.data.size())) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
    if (!b.data.empty()) {
        if (cudaMemcpyAsync(p, b.data.data(), b.data.size(), cudaMemcpyHostToDevice, st) != cudaSuccess) throw std::runtime_error("H2D failed");
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("H2D sync failed");
    }
    return static_cast<T*>(p);
}

static std::vector<float> to_f32_host(const RefBlob& b) {
    std::size_t n = b.numel();
    std::vector<float> out(n);
    if (b.dtype == "f32") {
        std::memcpy(out.data(), b.data.data(), n * 4);
    } else if (b.dtype == "bf16") {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(b.data.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = __bfloat162float(p[i]);
    } else if (b.dtype == "fp16") {
        const __half* p = reinterpret_cast<const __half*>(b.data.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = __half2float(p[i]);
    } else {
        throw std::runtime_error("Unsupported float conversion dtype: " + b.dtype);
    }
    return out;
}

static std::vector<float> d2h_f32(const void* d_ptr, std::size_t n, bool is_bf16, cudaStream_t st) {
    std::vector<float> out(n);
    if (is_bf16) {
        std::vector<__nv_bfloat16> tmp(n);
        cudaMemcpyAsync(tmp.data(), d_ptr, n * 2, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        for (std::size_t i = 0; i < n; ++i) out[i] = __bfloat162float(tmp[i]);
    } else {
        cudaMemcpyAsync(out.data(), d_ptr, n * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
    }
    return out;
}

struct Metrics {
    double cos = 0.0;
    double rel_err = 0.0;
    double max_abs = 0.0;
};

static Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("size mismatch");
    double dot = 0, ng = 0, nr = 0, nd = 0, ma = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        double a = got[i], b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            if (std::isinf(a) && std::isinf(b) && (a > 0) == (b > 0)) continue;
            return {0.0, 1e9, 1e9};
        }
        dot += a * b;
        ng += a * a;
        nr += b * b;
        double df = a - b;
        nd += df * df;
        ma = std::max(ma, std::abs(df));
    }
    double denom = std::sqrt(ng) * std::sqrt(nr);
    double cs = (denom > 0) ? (dot / denom) : ((ng == 0 && nr == 0) ? 1.0 : 0.0);
    double re = (nr > 0) ? (std::sqrt(nd) / std::sqrt(nr)) : std::sqrt(nd);
    return {cs, re, ma};
}

static void require_gate(const char* name, const Metrics& m, double min_cos, double max_rel) {
    std::printf("[CHECK] %-28s cos=%.6f rel_err=%.6f max_abs=%.6f\n", name, m.cos, m.rel_err, m.max_abs);
    if (m.cos < min_cos || m.rel_err > max_rel) {
        throw std::runtime_error(std::string("Gate FAILED for ") + name);
    }
}

struct FP8PoolOwner {
    std::vector<uint8_t*> kf8, vf8, ikf8;
    std::vector<float*> ks, vs, iks;
    FP8PoolOwner(int max_pages) {
        kf8.resize(zl::NUM_DSA_LAYERS); ks.resize(zl::NUM_DSA_LAYERS);
        vf8.resize(zl::NUM_DSA_LAYERS); vs.resize(zl::NUM_DSA_LAYERS);
        ikf8.resize(zl::NUM_DSA_LAYERS); iks.resize(zl::NUM_DSA_LAYERS);
        for (int i = 0; i < zl::NUM_DSA_LAYERS; ++i) {
            cudaMalloc(&kf8[i], (size_t)max_pages * 64 * 256);
            cudaMalloc(&ks[i], (size_t)max_pages * 64 * 2 * 4);
            cudaMalloc(&vf8[i], (size_t)max_pages * 64 * 256);
            cudaMalloc(&vs[i], (size_t)max_pages * 64 * 2 * 4);
            cudaMalloc(&ikf8[i], (size_t)max_pages * 64 * 128);
            cudaMalloc(&iks[i], (size_t)max_pages * 64 * 4);
        }
    }
    ~FP8PoolOwner() {
        for (int i = 0; i < zl::NUM_DSA_LAYERS; ++i) {
            cudaFree(kf8[i]); cudaFree(ks[i]); cudaFree(vf8[i]);
            cudaFree(vs[i]); cudaFree(ikf8[i]); cudaFree(iks[i]);
        }
    }
    zl::k::PrefillDSAViews views(int max_pages) const {
        zl::k::PrefillDSAViews v{};
        v.fp8_kf8 = kf8.data(); v.fp8_ks = ks.data();
        v.fp8_vf8 = vf8.data(); v.fp8_vs = vs.data();
        v.fp8_ikf8 = ikf8.data(); v.fp8_iks = iks.data();
        v.max_pages = max_pages; v.is_zl2 = false;
        return v;
    }
};

struct ZL2PoolOwner {
    std::vector<int16_t*> kc, vc, ikc;
    std::vector<__half*> ksc, vsc, iksc, bmin, bmax;
    uint8_t *hkf8 = nullptr, *hvf8 = nullptr;
    float *hks = nullptr, *hvs = nullptr;
    int32_t* hlp = nullptr;
    ZL2PoolOwner(int max_pages, int max_slots, cudaStream_t st) {
        kc.resize(zl::NUM_DSA_LAYERS); ksc.resize(zl::NUM_DSA_LAYERS);
        vc.resize(zl::NUM_DSA_LAYERS); vsc.resize(zl::NUM_DSA_LAYERS);
        ikc.resize(zl::NUM_DSA_LAYERS); iksc.resize(zl::NUM_DSA_LAYERS);
        bmin.resize(zl::NUM_DSA_LAYERS); bmax.resize(zl::NUM_DSA_LAYERS);
        for (int i = 0; i < zl::NUM_DSA_LAYERS; ++i) {
            cudaMalloc(&kc[i], (size_t)max_pages * 64 * 32 * 2);
            cudaMalloc(&ksc[i], (size_t)max_pages * 64 * 2 * 2);
            cudaMalloc(&vc[i], (size_t)max_pages * 64 * 32 * 2);
            cudaMalloc(&vsc[i], (size_t)max_pages * 64 * 2 * 2);
            cudaMalloc(&ikc[i], (size_t)max_pages * 64 * 16 * 2);
            cudaMalloc(&iksc[i], (size_t)max_pages * 64 * 2);
            cudaMalloc(&bmin[i], (size_t)max_pages * 128 * 2);
            cudaMalloc(&bmax[i], (size_t)max_pages * 128 * 2);
        }
        size_t h_rows = (size_t)max_slots * zl::NUM_DSA_LAYERS * 4 * 64;
        cudaMalloc(&hkf8, h_rows * 256); cudaMalloc(&hks, h_rows * 8);
        cudaMalloc(&hvf8, h_rows * 256); cudaMalloc(&hvs, h_rows * 8);
        cudaMalloc(&hlp, (size_t)max_slots * 4 * 4);
        cudaMemsetAsync(hlp, 0xFF, (size_t)max_slots * 4 * 4, st);
        cudaStreamSynchronize(st);
    }
    ~ZL2PoolOwner() {
        for (int i = 0; i < zl::NUM_DSA_LAYERS; ++i) {
            cudaFree(kc[i]); cudaFree(ksc[i]); cudaFree(vc[i]); cudaFree(vsc[i]);
            cudaFree(ikc[i]); cudaFree(iksc[i]); cudaFree(bmin[i]); cudaFree(bmax[i]);
        }
        cudaFree(hkf8); cudaFree(hks); cudaFree(hvf8); cudaFree(hvs); cudaFree(hlp);
    }
    zl::k::PrefillDSAViews views(int max_pages) const {
        zl::k::PrefillDSAViews v{};
        v.zl2_k_code = kc.data(); v.zl2_k_sc = ksc.data();
        v.zl2_v_code = vc.data(); v.zl2_v_sc = vsc.data();
        v.zl2_ik_code = ikc.data(); v.zl2_ik_sc = iksc.data();
        v.zl2_bmin = bmin.data(); v.zl2_bmax = bmax.data();
        v.hot_kf8 = hkf8; v.hot_ks = hks; v.hot_vf8 = hvf8; v.hot_vs = hvs; v.hot_lp = hlp;
        v.max_pages = max_pages; v.is_zl2 = true;
        return v;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::cerr << "Usage: zerolattice_test_kernels <model.zlbin> <refs.bin>\n";
        return 2;
    }
    zl::ThermalPowerGuard guard;
    auto snap0 = guard.assert_safe();
    std::printf("[GUARD] idle nvsmi=%.1f MiB power_limit=%.1f W core=%.1f C\n",
                snap0.vram_used_mib, snap0.power_limit_w, snap0.core_temp_c);
    if (snap0.vram_used_mib > 1000.0) throw std::runtime_error("GPU VRAM not idle!");

    auto model = zl::ZLBinModel::load(argv[1], true, true);
    model.assert_zero_offload();
    const auto& mw = model.weights();
    auto refs = load_refs(argv[2]);
    const int32_t* mb = reinterpret_cast<const int32_t*>(refs.at("meta_blocks").data.data());
    int bi_gdp = mb[0], bi_dsa = mb[1], bi_vq = mb[2], bi_mx = mb[3], bi_mix = mb[4];
    std::printf("[REFS] loaded %zu blobs (gdp=%d dsa=%d vq=%d mx=%d mix=%d)\n",
                refs.size(), bi_gdp, bi_dsa, bi_vq, bi_mx, bi_mix);

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    zl::k::PrefillWorkspace ws(2048);
    std::printf("[WS] PrefillWorkspace(2048) slab=%.1f MiB\n", ws.slab_bytes() / 1048576.0);

    auto snap_l = guard.assert_safe();
    auto hm_l = zl::read_linux_host_memory();
    std::printf("[VRAM] model+ws nvsmi=%.1f MiB (rss=%.1f MiB)\n", snap_l.vram_used_mib, hm_l.process_rss_mib);

    // 1. Embed lookup check
    {
        auto* d_ids = upload_blob<int64_t>(refs.at("emb_ids"), st);
        __nv_bfloat16* d_out = nullptr; cudaMalloc(&d_out, 8 * zl::DIM * 2);
        zl::k::embed_fp8_lookup(d_ids, mw.embed_fp8, static_cast<const __half*>(mw.embed_row_scale), d_out, 8, false, st);
        cudaStreamSynchronize(st);
        require_gate("embed_fp8_lookup", compare_f32(d2h_f32(d_out, 8 * zl::DIM, true, st), to_f32_host(refs.at("emb_ref"))), 0.9999, 0.005);
        cudaFree(d_ids); cudaFree(d_out);
    }

    // 2. Dense FP8 & NVFP4 prefill (T=256)
    {
        auto* d_x = upload_blob<__nv_bfloat16>(refs.at("lin_x"), st);
        __nv_bfloat16* d_fp8 = nullptr; cudaMalloc(&d_fp8, 256 * 4096 * 2);
        zl::k::fp8_linear_prefill(d_x, mw.blocks[bi_dsa].dsa_wq, d_fp8, 256, ws, false, st);
        cudaStreamSynchronize(st);
        require_gate("fp8_linear_prefill", compare_f32(d2h_f32(d_fp8, 256 * 4096, true, st), to_f32_host(refs.at("fp8_ref"))), 0.999, 0.02);

        __nv_bfloat16* d_nv4 = nullptr; cudaMalloc(&d_nv4, 256 * 3072 * 2);
        zl::k::nvfp4_linear_prefill(d_x, mw.blocks[bi_gdp].gdp_wq, d_nv4, 256, ws, st);
        cudaStreamSynchronize(st);
        require_gate("nvfp4_linear_prefill", compare_f32(d2h_f32(d_nv4, 256 * 3072, true, st), to_f32_host(refs.at("nv4_ref"))), 0.9999, 0.01);

        auto* d_x2 = upload_blob<__nv_bfloat16>(refs.at("nv4_dense_w2_x"), st);
        zl::k::nvfp4_linear_prefill(d_x2, mw.blocks[bi_gdp].dense_w2, d_nv4, 256, ws, st);
        cudaStreamSynchronize(st);
        require_gate("nvfp4_dense_w2_ch_scale", compare_f32(d2h_f32(d_nv4, 256 * 3072, true, st), to_f32_host(refs.at("nv4_dense_w2_ref"))), 0.9999, 0.01);
        cudaFree(d_x); cudaFree(d_x2); cudaFree(d_fp8); cudaFree(d_nv4);
    }

    // 3. MoE prefill modes 0, 1, 2 (T=256)
    {
        auto* d_sc = upload_blob<__nv_bfloat16>(refs.at("moe_sc_x"), st);
        const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);
        __nv_bfloat16* d_out = nullptr; cudaMalloc(&d_out, 256 * zl::MOE_LATENT_DIM * 2);
        for (auto [tag, bi] : std::vector<std::pair<const char*, int>>{{"vq", bi_vq}, {"mx", bi_mx}, {"mix", bi_mix}}) {
            std::string t = tag;
            auto* d_ids = upload_blob<int32_t>(refs.at("moe_" + t + "_ids"), st);
            auto* d_wts = upload_blob<float>(refs.at("moe_" + t + "_wts"), st);
            auto* d_xl = upload_blob<__nv_bfloat16>(refs.at("moe_" + t + "_xlat"), st);
            zl::k::rht128_fwht_batched(d_xl, rht_t, ws.moe_x_lat_rht, 256 * (zl::MOE_LATENT_DIM / 128), st);
            for (int nt : {2, 4}) {
                zl::k::moe_prefill_tc(mw.blocks[bi], d_xl, ws.moe_x_lat_rht, d_ids, d_wts,
                                      mw.gvq256_i8, mw.gvq256_sc, rht_t, d_out, 256, nt, ws, st);
                cudaStreamSynchronize(st);
                std::string label = "moe_pf_" + t + "_nt" + std::to_string(nt);
                require_gate(label.c_str(), compare_f32(d2h_f32(d_out, 256 * zl::MOE_LATENT_DIM, true, st), to_f32_host(refs.at("moe_" + t + "_ref"))), 0.999, 0.02);
            }
            cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_xl);
        }
        cudaFree(d_sc); cudaFree(d_out);
    }

    // 4. GDP prefill + Red-First negative control (negctrl_decay_all_substeps=true!)
    {
        auto* dq = upload_blob<__nv_bfloat16>(refs.at("gdp_q"), st);
        auto* dk = upload_blob<__nv_bfloat16>(refs.at("gdp_k"), st);
        auto* dv = upload_blob<__nv_bfloat16>(refs.at("gdp_v"), st);
        auto* dg = upload_blob<__nv_bfloat16>(refs.at("gdp_gate"), st);
        auto* dd = upload_blob<__nv_bfloat16>(refs.at("gdp_dec"), st);
        auto* db = upload_blob<__nv_bfloat16>(refs.at("gdp_beta_in"), st);
        auto* dcs = upload_blob<__nv_bfloat16>(refs.at("gdp_cs0"), st);
        auto* dss = upload_blob<float>(refs.at("gdp_ss0"), st);
        __nv_bfloat16* do_out = nullptr; cudaMalloc(&do_out, 256 * zl::GDP_O_DIM * 2);
        zl::k::gdp_prefill_run(mw.blocks[bi_gdp], dq, dk, dv, dd, db, dg, dcs, dss, do_out, 256, false, ws, st);
        cudaStreamSynchronize(st);
        require_gate("gdp_prefill_bv4_out", compare_f32(d2h_f32(do_out, 256 * zl::GDP_O_DIM, true, st), to_f32_host(refs.at("gdp_onorm_ref"))), 0.9999, 0.01);
        require_gate("gdp_prefill_bv4_ssm", compare_f32(d2h_f32(dss, 24 * 64 * 128, false, st), to_f32_host(refs.at("gdp_ss_end_ref"))), 0.9999, 0.01);
        require_gate("gdp_prefill_bv4_conv", compare_f32(d2h_f32(dcs, zl::GDP_CONV_DIM * 3, true, st), to_f32_host(refs.at("gdp_cs_end_ref"))), 0.9999, 0.005);

        // Negative control: MUST diverge sharply!
        auto* dcs_n = upload_blob<__nv_bfloat16>(refs.at("gdp_cs0"), st);
        auto* dss_n = upload_blob<float>(refs.at("gdp_ss0"), st);
        zl::k::gdp_prefill_run(mw.blocks[bi_gdp], dq, dk, dv, dd, db, dg, dcs_n, dss_n, do_out, 256, true, ws, st);
        cudaStreamSynchronize(st);
        auto mneg = compare_f32(d2h_f32(do_out, 256 * zl::GDP_O_DIM, true, st), to_f32_host(refs.at("gdp_onorm_ref")));
        std::printf("[NEGCTRL] gdp_decay_all_substeps   cos=%.6f rel_err=%.6f (must fail parity!)\n", mneg.cos, mneg.rel_err);
        if (mneg.cos > 0.99 && mneg.rel_err < 0.05) throw std::runtime_error("NEGCTRL FAILED: gdp_decay_all_substeps did not diverge!");
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dd); cudaFree(db);
        cudaFree(dcs); cudaFree(dss); cudaFree(dcs_n); cudaFree(dss_n); cudaFree(do_out);
    }

    // 5. lm_head exact shortlist + Red-First min_p Gumbel negative control
    {
        auto* d_hx = upload_blob<__nv_bfloat16>(refs.at("lm_hx"), st);
        float *d_lg = nullptr, *d_temp = nullptr, *d_mp = nullptr;
        int64_t *d_seed = nullptr, *d_tok = nullptr;
        cudaMalloc(&d_lg, zl::VOCAB_SIZE * 4);
        cudaMalloc(&d_temp, 4); cudaMalloc(&d_mp, 4);
        cudaMalloc(&d_seed, 8); cudaMalloc(&d_tok, 8);
        float tv = 0.0f, mpv = 0.005f;
        cudaMemcpyAsync(d_temp, &tv, 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_mp, &mpv, 4, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
        zl::k::lm_head_shortlist_exact(
            d_hx, mw.shortlist.nv_pay, mw.shortlist.nv_sc, mw.shortlist.nv_gs,
            static_cast<const __half*>(mw.shortlist.err_norm),
            mw.lm_head.weight_fp8, mw.lm_head.row_scale,
            d_temp, d_mp, d_lg, 1, zl::VOCAB_SIZE, true, nullptr, false, false, st);
        cudaStreamSynchronize(st);
        auto got_lg = d2h_f32(d_lg, zl::VOCAB_SIZE, false, st);
        auto ref_lg = to_f32_host(refs.at("lm_exact_ref"));
        int g_top = (int)(std::max_element(got_lg.begin(), got_lg.end()) - got_lg.begin());
        int r_top = (int)(std::max_element(ref_lg.begin(), ref_lg.end()) - ref_lg.begin());
        std::printf("[CHECK] %-28s top1=%d ref=%d diff=%.6f\n", "lm_head_shortlist_exact", g_top, r_top, std::abs(got_lg[g_top] - ref_lg[r_top]));
        if (g_top != r_top) throw std::runtime_error("lm_head_shortlist_exact top1 mismatch!");

        // Sampler negative control: token 0 logit=10.0, all others=0.0 -> p(tail) ~ 4.5e-5 < min_p=0.01
        std::vector<float> peak(zl::VOCAB_SIZE, 0.0f);
        peak[0] = 10.0f;
        cudaMemcpyAsync(d_lg, peak.data(), zl::VOCAB_SIZE * 4, cudaMemcpyHostToDevice, st);
        float s_t = 1.0f, s_mp = 0.01f;
        cudaMemcpyAsync(d_temp, &s_t, 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_mp, &s_mp, 4, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
        int bad_on = 0, bad_off = 0;
        for (int64_t sd = 1; sd <= 256; ++sd) {
            cudaMemcpyAsync(d_seed, &sd, 8, cudaMemcpyHostToDevice, st);
            zl::k::min_p_gumbel_sample(d_lg, d_temp, d_mp, d_seed, d_tok, 1, zl::VOCAB_SIZE, true, st);
            int64_t tok = -1;
            cudaMemcpyAsync(&tok, d_tok, 8, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            if (tok != 0) ++bad_on;
            zl::k::min_p_gumbel_sample(d_lg, d_temp, d_mp, d_seed, d_tok, 1, zl::VOCAB_SIZE, false, st);
            cudaMemcpyAsync(&tok, d_tok, 8, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            if (tok != 0) ++bad_off;
        }
        std::printf("[NEGCTRL] min_p_gumbel_sample      tail_on=%d tail_off=%d (expect 0 and >0!)\n", bad_on, bad_off);
        if (bad_on != 0 || bad_off == 0) throw std::runtime_error("min_p_gumbel_sample negctrl failed!");
        cudaFree(d_hx); cudaFree(d_lg); cudaFree(d_temp); cudaFree(d_mp); cudaFree(d_seed); cudaFree(d_tok);
    }

    // 6. Native CUDA decode indexer scorers (FP8 + ZL2 coarse box + ZL2 fine)
    {
        auto* dq = upload_blob<uint8_t>(refs.at("idx_q_if8"), st);
        auto* dw = upload_blob<float>(refs.at("idx_w_i"), st);
        auto* dk = upload_blob<uint8_t>(refs.at("idx_ikf8_p"), st);
        auto* ds = upload_blob<float>(refs.at("idx_iks_p"), st);
        auto* dpt = upload_blob<int32_t>(refs.at("idx_pt"), st);
        auto* dsl = upload_blob<int32_t>(refs.at("idx_seq_lens"), st);
        float* dout = nullptr; cudaMalloc(&dout, 4 * 1024 * 4);
        zl::k::dsa_fp8_indexer_score_batched(dq, dw, dk, ds, dpt, dsl, dout, 4, 16, 1024, false, st);
        cudaStreamSynchronize(st);
        require_gate("dsa_fp8_idx_score_cuda", compare_f32(d2h_f32(dout, 4 * 1024, false, st), to_f32_host(refs.at("idx_fp8_ref"))), 0.9999, 0.005);

        auto* dqr = upload_blob<__nv_bfloat16>(refs.at("idx_q_rot"), st);
        auto* dmn = upload_blob<__half>(refs.at("idx_bmin"), st);
        auto* dmx = upload_blob<__half>(refs.at("idx_bmax"), st);
        float* dco = nullptr; cudaMalloc(&dco, 4 * 16 * 4);
        zl::k::zl2_box_coarse_batched(dqr, dw, dmn, dmx, dpt, dsl, dco, 4, 16, 16, false, st);
        cudaStreamSynchronize(st);
        require_gate("zl2_box_coarse_cuda", compare_f32(d2h_f32(dco, 4 * 16, false, st), to_f32_host(refs.at("idx_coarse_ref"))), 0.9999, 0.005);

        auto* dic = upload_blob<int16_t>(refs.at("idx_ik_c"), st);
        auto* dis = upload_blob<__half>(refs.at("idx_ik_s"), st);
        auto* dcp = upload_blob<int32_t>(refs.at("idx_cp"), st);
        zl::k::zl2_fine_score_batched(dqr, dw, dic, dis, mw.gvq256_i8, mw.gvq256_sc, dpt, dcp, dsl, dout, 4, 16, 16, false, st);
        cudaStreamSynchronize(st);
        require_gate("zl2_fine_score_cuda", compare_f32(d2h_f32(dout, 4 * 1024, false, st), to_f32_host(refs.at("idx_fine_ref"))), 0.9999, 0.005);
        cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(ds); cudaFree(dpt); cudaFree(dsl);
        cudaFree(dout); cudaFree(dqr); cudaFree(dmn); cudaFree(dmx); cudaFree(dco);
        cudaFree(dic); cudaFree(dis); cudaFree(dcp);
    }

    // 7. DSA 1-layer FP8 & ZL2 prefill + non-causal negative control
    {
        auto* dx = upload_blob<__nv_bfloat16>(refs.at("lin_x"), st);
        int32_t hpt[4] = {0, 1, 2, 3};
        int32_t* dpt = nullptr; cudaMalloc(&dpt, 16);
        cudaMemcpyAsync(dpt, hpt, 16, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
        __nv_bfloat16* dao = nullptr; cudaMalloc(&dao, 256 * 16 * 256 * 2);

        FP8PoolOwner fpool(8);
        zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, 0, 256, fpool.views(8), true, dao, ws, st);
        cudaStreamSynchronize(st);
        require_gate("dsa_fp8_prefill_256", compare_f32(d2h_f32(dao, 256 * 4096, true, st), to_f32_host(refs.at("dsa_fp8_ao_ref"))), 0.999, 0.02);

        zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, 0, 256, fpool.views(8), false, dao, ws, st);
        cudaStreamSynchronize(st);
        auto mnc_f = compare_f32(d2h_f32(dao, 256 * 4096, true, st), to_f32_host(refs.at("dsa_fp8_ao_ref")));
        std::printf("[NEGCTRL] dsa_fp8_noncausal        cos=%.6f rel_err=%.6f (must fail parity!)\n", mnc_f.cos, mnc_f.rel_err);
        if (mnc_f.rel_err < 0.05) throw std::runtime_error("NEGCTRL FAILED: dsa_fp8_noncausal!");

        ZL2PoolOwner zpool(8, 1, st);
        zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, 0, 256, zpool.views(8), true, dao, ws, st);
        cudaStreamSynchronize(st);
        require_gate("dsa_zl2_prefill_256", compare_f32(d2h_f32(dao, 256 * 4096, true, st), to_f32_host(refs.at("dsa_zl2_ao_ref"))), 0.999, 0.02);

        zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, 0, 256, zpool.views(8), false, dao, ws, st);
        cudaStreamSynchronize(st);
        auto mnc_z = compare_f32(d2h_f32(dao, 256 * 4096, true, st), to_f32_host(refs.at("dsa_zl2_ao_ref")));
        std::printf("[NEGCTRL] dsa_zl2_noncausal        cos=%.6f rel_err=%.6f (must fail parity!)\n", mnc_z.cos, mnc_z.rel_err);
        if (mnc_z.rel_err < 0.05) throw std::runtime_error("NEGCTRL FAILED: dsa_zl2_noncausal!");
        cudaFree(dx); cudaFree(dpt); cudaFree(dao);
    }

    // 7b. DSA ZL2 prefill >2048 tokens (T_total=2560 = 10x256 chunks) -> actually exercises
    // zl2_pf_box_coarse_kernel + zl2_pf_fine_score_kernel + fast_topk + zl2_pf_mqa_rotated_kernel!
    // Compares chunk 9 (start_pos=2304, end_all=2560 > PF_TOPK_DSA=2048) against exact FP8 reference.
    {
        auto x_base = to_f32_host(refs.at("lin_x"));
        const int T_chunk = 256, n_chunks = 10, n_pages = 40;
        const int d_in = (int)(x_base.size() / T_chunk);
        std::vector<int32_t> hpt(n_pages);
        for (int i = 0; i < n_pages; ++i) hpt[i] = i;
        int32_t* dpt = nullptr; cudaMalloc(&dpt, n_pages * 4);
        cudaMemcpyAsync(dpt, hpt.data(), n_pages * 4, cudaMemcpyHostToDevice, st);
        __nv_bfloat16* dx = nullptr; cudaMalloc(&dx, x_base.size() * 2);
        __nv_bfloat16* dao_fp8 = nullptr; cudaMalloc(&dao_fp8, T_chunk * 4096 * 2);
        __nv_bfloat16* dao_zl2 = nullptr; cudaMalloc(&dao_zl2, T_chunk * 4096 * 2);
        std::vector<__nv_bfloat16> hx(x_base.size());
        auto fill_chunk = [&](int ci) {
            // Deterministic per-chunk & per-token scale variation so head-wise sb(t,h) scales differ sharply
            for (int t = 0; t < T_chunk; ++t) {
                float sc = 0.45f + 0.17f * (float)((ci * 7 + t * 13) % 11);
                int src_t = (t + ci * 29) % T_chunk;
                for (int d = 0; d < d_in; ++d) {
                    hx[(size_t)t * d_in + d] = __float2bfloat16(x_base[(size_t)src_t * d_in + d] * sc);
                }
            }
            cudaMemcpyAsync(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, st);
        };
        {
            FP8PoolOwner fpool(n_pages);
            for (int ci = 0; ci < n_chunks; ++ci) {
                fill_chunk(ci);
                zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, ci * T_chunk, T_chunk, fpool.views(n_pages), true, dao_fp8, ws, st);
            }
            cudaStreamSynchronize(st);
        }
        auto ref_2560 = d2h_f32(dao_fp8, T_chunk * 4096, true, st);
        {
            ZL2PoolOwner zpool(n_pages, 1, st);
            for (int ci = 0; ci < n_chunks; ++ci) {
                fill_chunk(ci);
                zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, ci * T_chunk, T_chunk, zpool.views(n_pages), true, dao_zl2, ws, st);
            }
            cudaStreamSynchronize(st);
        }
        auto got_2560 = d2h_f32(dao_zl2, T_chunk * 4096, true, st);
        // Also measure chunk 3 (end_all=1024, no indexer — pure 2.15 bpw VQ KV floor vs FP8!)
        std::vector<float> ref_1024, got_1024;
        {
            FP8PoolOwner fp2(16);
            for (int ci = 0; ci < 4; ++ci) {
                fill_chunk(ci);
                zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, ci * T_chunk, T_chunk, fp2.views(16), true, dao_fp8, ws, st);
            }
            cudaStreamSynchronize(st);
            ref_1024 = d2h_f32(dao_fp8, T_chunk * 4096, true, st);
            ZL2PoolOwner zp2(16, 1, st);
            for (int ci = 0; ci < 4; ++ci) {
                fill_chunk(ci);
                zl::k::dsa_prefill_run(mw.blocks[bi_dsa], mw, dx, 0, 0, dpt, ci * T_chunk, T_chunk, zp2.views(16), true, dao_zl2, ws, st);
            }
            cudaStreamSynchronize(st);
            got_1024 = d2h_f32(dao_zl2, T_chunk * 4096, true, st);
        }
        auto m1024 = compare_f32(got_1024, ref_1024);
        auto m2560 = compare_f32(got_2560, ref_2560);
        std::printf("[DIAG] dsa_zl2_prefill_1024_noidx   cos=%.6f rel_err=%.6f max_abs=%.6f\n", m1024.cos, m1024.rel_err, m1024.max_abs);
        std::printf("[DIAG] dsa_zl2_prefill_2560_idx     cos=%.6f rel_err=%.6f max_abs=%.6f\n", m2560.cos, m2560.rel_err, m2560.max_abs);
        require_gate("dsa_zl2_prefill_2560_idx", m2560, 0.90, 0.45);
        cudaFree(dx); cudaFree(dpt); cudaFree(dao_fp8); cudaFree(dao_zl2);
    }

    // 8. Full 40-layer T=256 parity & exact 0.0 determinism
    bool g_best_2s = false;
    int g_best_nt = 4;
    {
        __nv_bfloat16* conv_pool = nullptr;
        float* ssm_pool = nullptr;
        size_t conv_sz = (size_t)zl::NUM_GDP_LAYERS * zl::GDP_CONV_DIM * 3 * 2;
        size_t ssm_sz = (size_t)zl::NUM_GDP_LAYERS * 24 * 64 * 128 * 4;
        cudaMalloc(&conv_pool, conv_sz);
        cudaMalloc(&ssm_pool, ssm_sz);
        FP8PoolOwner fpool(512);
        std::vector<int32_t> hpt(512);
        for (int i = 0; i < 512; ++i) hpt[i] = i;
        int32_t* dpt = nullptr; cudaMalloc(&dpt, 512 * 4);
        cudaMemcpyAsync(dpt, hpt.data(), 512 * 4, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
        auto* d_toks = upload_blob<int64_t>(refs.at("full256_toks"), st);
        float* d_lg = nullptr; cudaMalloc(&d_lg, zl::VOCAB_SIZE * 4);

        cudaMemsetAsync(conv_pool, 0, conv_sz, st); cudaMemsetAsync(ssm_pool, 0, ssm_sz, st);
        zl::k::prefill_40blocks_run(mw, d_toks, 256, 0, 0, conv_pool, ssm_pool, dpt, 0, fpool.views(512), ws, false, 4, true, true, d_lg, st, nullptr);
        cudaStreamSynchronize(st);
        auto lg1 = d2h_f32(d_lg, zl::VOCAB_SIZE, false, st);
        auto lg_ref = to_f32_host(refs.at("full256_logits_ref"));
        auto mlg = compare_f32(lg1, lg_ref);
        int t1 = (int)(std::max_element(lg1.begin(), lg1.end()) - lg1.begin());
        int tr = (int)(std::max_element(lg_ref.begin(), lg_ref.end()) - lg_ref.begin());
        std::printf("[CHECK] full40_T256_logits           cos=%.6f rel_err=%.6f top1=%d ref=%d\n", mlg.cos, mlg.rel_err, t1, tr);
        if (mlg.cos < 0.9985 || t1 != tr) throw std::runtime_error("full40_T256 parity FAILED!");
        require_gate("full40_T256_ssm0", compare_f32(d2h_f32(ssm_pool, 24 * 64 * 128, false, st), to_f32_host(refs.at("full256_ssm0_ref"))), 0.9999, 0.01);
        require_gate("full40_T256_ssm31", compare_f32(d2h_f32(ssm_pool + (size_t)31 * 24 * 64 * 128, 24 * 64 * 128, false, st), to_f32_host(refs.at("full256_ssm31_ref"))), 0.997, 0.08);

        // Determinism check (exact 0.0 max_abs!)
        cudaMemsetAsync(conv_pool, 0, conv_sz, st); cudaMemsetAsync(ssm_pool, 0, ssm_sz, st);
        zl::k::prefill_40blocks_run(mw, d_toks, 256, 0, 0, conv_pool, ssm_pool, dpt, 0, fpool.views(512), ws, true, 4, true, true, d_lg, st, nullptr);
        cudaStreamSynchronize(st);
        auto lg2 = d2h_f32(d_lg, zl::VOCAB_SIZE, false, st);
        auto mdet = compare_f32(lg1, lg2);
        std::printf("[DET] full40_T256 1s vs 2s max_abs=%.6f cos=%.6f\n", mdet.max_abs, mdet.cos);
        if (mdet.max_abs != 0.0) throw std::runtime_error("full40_T256 determinism FAILED!");

        // 9. T=2048 Prefill Speed Race (NTILE=2 vs NTILE=4, 1-stream vs 2-stream) + 32k sustained!
        std::vector<int64_t> h2048(2048);
        for (int i = 0; i < 2048; ++i) h2048[i] = 100 + (i * 37) % 40000;
        int64_t* d2048 = nullptr; cudaMalloc(&d2048, 2048 * 8);
        cudaMemcpyAsync(d2048, h2048.data(), 2048 * 8, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);

        // Warmup algo caches & clocks
        zl::k::prefill_40blocks_run(mw, d2048, 2048, 0, 0, conv_pool, ssm_pool, dpt, 0, fpool.views(512), ws, false, 4, true, false, nullptr, st, nullptr);
        cudaStreamSynchronize(st);

        auto bench_cfg = [&](const char* label, bool two_s, int nt) -> zl::k::PrefillTimings {
            zl::k::PrefillTimings tm{};
            cudaMemsetAsync(conv_pool, 0, conv_sz, st); cudaMemsetAsync(ssm_pool, 0, ssm_sz, st);
            zl::k::prefill_40blocks_run(mw, d2048, 2048, 0, 0, conv_pool, ssm_pool, dpt, 0, fpool.views(512), ws, two_s, nt, true, false, nullptr, st, &tm);
            auto sn = guard.assert_safe();
            std::printf("[RACE] %-18s total=%.2f ms (%.1f tok/s) | moe=%.2f gdp=%.2f dsa=%.2f ffn=%.2f | %.1f W %.1f C %.1f MiB\n",
                        label, tm.total_ms, 2048.0 * 1000.0 / tm.total_ms,
                        tm.moe_ms, tm.gdp_ms, tm.dsa_ms, tm.dense_ffn_ms,
                        sn.power_w, sn.core_temp_c, sn.vram_used_mib);
            return tm;
        };
        auto t1_nt2 = bench_cfg("1s_nt2_T2048", false, 2);
        auto t1_nt4 = bench_cfg("1s_nt4_T2048", false, 4);
        auto t2_nt2 = bench_cfg("2s_nt2_T2048", true, 2);
        auto t2_nt4 = bench_cfg("2s_nt4_T2048", true, 4);
        struct Cfg { const char* name; bool two_s; int nt; double ms; };
        std::vector<Cfg> cfgs = {
            {"1s_nt2", false, 2, t1_nt2.total_ms},
            {"1s_nt4", false, 4, t1_nt4.total_ms},
            {"2s_nt2", true,  2, t2_nt2.total_ms},
            {"2s_nt4", true,  4, t2_nt4.total_ms},
        };
        auto best = *std::min_element(cfgs.begin(), cfgs.end(), [](const Cfg& a, const Cfg& b){ return a.ms < b.ms; });
        bool best_2s = best.two_s;
        int best_nt = best.nt;
        g_best_2s = best_2s;
        g_best_nt = best_nt;
        double best_ms = best.ms;
        double best_toks = 2048.0 * 1000.0 / best_ms;
        std::printf("[WINNER] best_cfg=%s %.2f ms (%.1f tok/s)\n", best.name, best_ms, best_toks);

        // 32k sustained chunked prefill (16 x 2048 = 32,768 tokens) on FP8 pool + determinism check
        auto run_32k_fp8 = [&](bool det_check_buf, std::vector<float>& out_lg) -> double {
            cudaMemsetAsync(conv_pool, 0, conv_sz, st); cudaMemsetAsync(ssm_pool, 0, ssm_sz, st);
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a, st);
            for (int c = 0; c < 16; ++c) {
                bool last = (c == 15) && det_check_buf;
                zl::k::prefill_40blocks_run(mw, d2048, 2048, 0, 0, conv_pool, ssm_pool, dpt, c * 2048, fpool.views(512), ws, best_2s, best_nt, true, last, d_lg, st, nullptr);
            }
            cudaEventRecord(b, st); cudaEventSynchronize(b);
            float ms = 0; cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            if (det_check_buf) out_lg = d2h_f32(d_lg, zl::VOCAB_SIZE, false, st);
            return ms;
        };
        std::vector<float> lg32a, lg32b;
        double ms32a = run_32k_fp8(true, lg32a);
        double ms32b = run_32k_fp8(true, lg32b);
        (void)ms32b;
        auto mdet32 = compare_f32(lg32a, lg32b);
        auto sn32 = guard.assert_safe();
        std::printf("[32K_FP8] %.2f ms (%.1f tok/s) det_max_abs=%.6f | %.1f W %.1f C %.1f MiB\n",
                    ms32a, 32768.0 * 1000.0 / ms32a, mdet32.max_abs, sn32.power_w, sn32.core_temp_c, sn32.vram_used_mib);
        if (mdet32.max_abs != 0.0) throw std::runtime_error("32k FP8 determinism FAILED!");

        cudaFree(d2048); cudaFree(d_toks); cudaFree(d_lg); cudaFree(dpt);
        cudaFree(conv_pool); cudaFree(ssm_pool);
    }

    // 10. 32k ZL2 sustained prefill + determinism (after FP8PoolOwner freed!)
    {
        __nv_bfloat16* conv_pool = nullptr;
        float* ssm_pool = nullptr;
        size_t conv_sz = (size_t)zl::NUM_GDP_LAYERS * zl::GDP_CONV_DIM * 3 * 2;
        size_t ssm_sz = (size_t)zl::NUM_GDP_LAYERS * 24 * 64 * 128 * 4;
        cudaMalloc(&conv_pool, conv_sz);
        cudaMalloc(&ssm_pool, ssm_sz);
        ZL2PoolOwner zpool(512, 1, st);
        std::vector<int32_t> hpt(512);
        for (int i = 0; i < 512; ++i) hpt[i] = i;
        int32_t* dpt = nullptr; cudaMalloc(&dpt, 512 * 4);
        cudaMemcpyAsync(dpt, hpt.data(), 512 * 4, cudaMemcpyHostToDevice, st);
        std::vector<int64_t> h2048(2048);
        for (int i = 0; i < 2048; ++i) h2048[i] = 100 + (i * 37) % 40000;
        int64_t* d2048 = nullptr; cudaMalloc(&d2048, 2048 * 8);
        cudaMemcpyAsync(d2048, h2048.data(), 2048 * 8, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
        float* d_lg = nullptr; cudaMalloc(&d_lg, zl::VOCAB_SIZE * 4);

        auto run_32k_zl2 = [&](std::vector<float>& out_lg) -> double {
            cudaMemsetAsync(conv_pool, 0, conv_sz, st); cudaMemsetAsync(ssm_pool, 0, ssm_sz, st);
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a, st);
            for (int c = 0; c < 16; ++c) {
                zl::k::prefill_40blocks_run(mw, d2048, 2048, 0, 0, conv_pool, ssm_pool, dpt, c * 2048, zpool.views(512), ws, g_best_2s, g_best_nt, true, c == 15, d_lg, st, nullptr);
            }
            cudaEventRecord(b, st); cudaEventSynchronize(b);
            float ms = 0; cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            out_lg = d2h_f32(d_lg, zl::VOCAB_SIZE, false, st);
            return ms;
        };
        std::vector<float> lza, lzb;
        double mza = run_32k_zl2(lza);
        double mzb = run_32k_zl2(lzb);
        (void)mzb;
        auto mdet_z = compare_f32(lza, lzb);
        auto snz = guard.assert_safe();
        std::printf("[32K_ZL2] %.2f ms (%.1f tok/s) det_max_abs=%.6f | %.1f W %.1f C %.1f MiB\n",
                    mza, 32768.0 * 1000.0 / mza, mdet_z.max_abs, snz.power_w, snz.core_temp_c, snz.vram_used_mib);
        if (mdet_z.max_abs != 0.0) throw std::runtime_error("32k ZL2 determinism FAILED!");

        // 11. Live smoke checks exercising ported decode/GDP/MTP TUs (zero CUDA errors!)
        const auto& bw_vq = mw.blocks[bi_vq];
        const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);
        __nv_bfloat16 *d_xl = nullptr, *d_xlr = nullptr, *d_h1 = nullptr, *d_hr1 = nullptr, *d_on = nullptr;
        float *d_y1 = nullptr, *d_w10 = nullptr; int32_t* d_i10 = nullptr;
        cudaMalloc(&d_xl, zl::MOE_LATENT_DIM * 2); cudaMalloc(&d_xlr, zl::MOE_LATENT_DIM * 2);
        cudaMalloc(&d_h1, 10 * zl::MOE_HIDDEN_DIM * 2); cudaMalloc(&d_hr1, 10 * zl::MOE_HIDDEN_DIM * 2);
        cudaMalloc(&d_y1, 10 * zl::MOE_LATENT_DIM * 4); cudaMalloc(&d_on, zl::MOE_LATENT_DIM * 2);
        cudaMalloc(&d_i10, 40); cudaMalloc(&d_w10, 40);
        int32_t hi[10] = {0,1,2,3,4,5,6,7,8,9}; float hw[10]; for (int k=0;k<10;++k) hw[k]=0.316f;
        cudaMemcpyAsync(d_i10, hi, 40, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_w10, hw, 40, cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(d_xl, 0, zl::MOE_LATENT_DIM * 2, st);
        cudaMemsetAsync(d_xlr, 0, zl::MOE_LATENT_DIM * 2, st);
        cudaStreamSynchronize(st);
        zl::k::moe_b1_unified(d_xl, d_xlr, d_i10, d_w10, bw_vq.w1_b.payload, bw_vq.w1_b.scales, bw_vq.w1_b.global_scales,
                              mw.gvq256_i8, mw.gvq256_sc, nullptr, nullptr,
                              bw_vq.w2_b.payload, bw_vq.w2_b.scales, bw_vq.w2_b.global_scales,
                              nullptr, nullptr, nullptr, nullptr, rht_t,
                              static_cast<const __nv_bfloat16*>(bw_vq.routed_expert_norm),
                              d_h1, d_hr1, d_y1, d_on, 0, st);
        const auto& bw_g = mw.blocks[bi_gdp];
        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dd = nullptr, *db = nullptr, *dg = nullptr, *do1 = nullptr;
        int32_t* d_sl = nullptr;
        cudaMalloc(&dq, zl::GDP_Q_DIM * 2); cudaMalloc(&dk, zl::GDP_K_DIM * 2); cudaMalloc(&dv, zl::GDP_V_DIM_TOT * 2);
        cudaMalloc(&dd, 24 * 2); cudaMalloc(&db, 72 * 2); cudaMalloc(&dg, zl::GDP_O_DIM * 2); cudaMalloc(&do1, zl::GDP_O_DIM * 2);
        cudaMalloc(&d_sl, 4); cudaMemsetAsync(d_sl, 0, 4, st);
        cudaMemsetAsync(dq, 0, zl::GDP_Q_DIM * 2, st); cudaMemsetAsync(dk, 0, zl::GDP_K_DIM * 2, st); cudaMemsetAsync(dv, 0, zl::GDP_V_DIM_TOT * 2, st);
        cudaMemsetAsync(dd, 0, 24 * 2, st); cudaMemsetAsync(db, 0, 72 * 2, st); cudaMemsetAsync(dg, 0, zl::GDP_O_DIM * 2, st);
        cudaStreamSynchronize(st);
        zl::k::gdp_1tok(dq, dk, dv, dd, db, dg, conv_pool, ssm_pool, d_sl,
                        static_cast<const __nv_bfloat16*>(bw_g.gdp_conv_w), bw_g.gdp_a_log, bw_g.gdp_dt_bias,
                        static_cast<const __nv_bfloat16*>(bw_g.gdp_o_norm), do1, 1, 0, zl::NUM_GDP_LAYERS, st);
        __nv_bfloat16* d_hx = nullptr; int32_t* d_t4i = nullptr; float* d_t4p = nullptr;
        cudaMalloc(&d_hx, zl::DIM * 2); cudaMemsetAsync(d_hx, 0, zl::DIM * 2, st);
        cudaStreamSynchronize(st);
        cudaMalloc(&d_t4i, 16); cudaMalloc(&d_t4p, 16);
        zl::k::mtp_lm_topk_nvfp4(d_hx, mw.shortlist.nv_pay, mw.shortlist.nv_sc, mw.shortlist.nv_gs,
                                 1, zl::VOCAB_SIZE, 98304, d_t4i, d_t4p, true, st);
        cudaStreamSynchronize(st);
        auto e_smoke = cudaGetLastError();
        if (e_smoke != cudaSuccess) throw std::runtime_error(std::string("Smoke failed: ") + cudaGetErrorString(e_smoke));
        std::printf("[SMOKE] moe_b1_unified + gdp_1tok + mtp_lm_topk_nvfp4 OK\n");
        cudaFree(d_xl); cudaFree(d_xlr); cudaFree(d_h1); cudaFree(d_hr1); cudaFree(d_y1); cudaFree(d_on); cudaFree(d_i10); cudaFree(d_w10);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dd); cudaFree(db); cudaFree(dg); cudaFree(do1); cudaFree(d_sl);
        cudaFree(d_hx); cudaFree(d_t4i); cudaFree(d_t4p);
        cudaFree(d2048); cudaFree(d_lg); cudaFree(dpt); cudaFree(conv_pool); cudaFree(ssm_pool);
    }

    zl::k::reset_l2_pinning(st);
    zl::release_kernel_scratches();
    cudaStreamDestroy(st);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) throw std::runtime_error(std::string("Residual CUDA error: ") + cudaGetErrorString(ce));
    std::printf("ALL_M07_KERNEL_TESTS_PASSED\n");
    return 0;
}
