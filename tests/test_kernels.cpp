// Encodex ZeroLattice v2 — Standalone sm_120a Kernel Test Harness (Apache-2.0)
// Supports:
//   ./test_kernels --synthetic                      # Zero-weight <60s CI parity & smoke test
//   ./test_kernels --refs <zerolattice_m5.zlbin> <m07_kernel_refs.bin>  # Bit-exact parity vs real model tensors

#include "zl_config.h"
#include "zl_kernels.h"
#include "zl_telemetry.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

extern int zl_refs_main(int argc, char** argv);

namespace {

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

template <typename T>
T* dalloc(std::size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, std::max<std::size_t>(16, n * sizeof(T))), "cudaMalloc");
    ck(cudaMemset(p, 0, std::max<std::size_t>(16, n * sizeof(T))), "cudaMemset");
    return static_cast<T*>(p);
}

template <typename T>
void h2d(T* dst, const std::vector<T>& src, cudaStream_t st) {
    ck(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, st), "H2D");
    ck(cudaStreamSynchronize(st), "H2D sync");
}

template <typename T>
std::vector<T> d2h(const T* src, std::size_t n, cudaStream_t st) {
    std::vector<T> out(n);
    ck(cudaMemcpyAsync(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost, st), "D2H");
    ck(cudaStreamSynchronize(st), "D2H sync");
    return out;
}

struct ErrStats {
    double cos = 0.0;
    double rel_err = 0.0;
    double max_abs = 0.0;
};

ErrStats compare(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("size mismatch");
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0, ma = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        double a = got[i], b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) return {0.0, 1e9, 1e9};
        dot += a * b; ng += a * a; nr += b * b;
        double d = a - b; nd += d * d; ma = std::max(ma, std::abs(d));
    }
    double denom = std::sqrt(ng) * std::sqrt(nr);
    double cs = (denom > 0.0) ? (dot / denom) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);
    double re = (nr > 0.0) ? (std::sqrt(nd) / std::sqrt(nr)) : std::sqrt(nd);
    return {cs, re, ma};
}

void gate(const char* name, const ErrStats& s, double min_cos, double max_rel) {
    std::printf("  [PASS?] %-30s cos=%.6f rel_err=%.6f max_abs=%.6f\n", name, s.cos, s.rel_err, s.max_abs);
    if (s.cos < min_cos || s.rel_err > max_rel) {
        throw std::runtime_error(std::string("Synthetic gate FAILED: ") + name);
    }
}

void fill_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float sd = 0.5f) {
    std::normal_distribution<float> nd(0.0f, sd);
    for (auto& x : v) x = __float2bfloat16(nd(rng));
}

int run_synthetic() {
    auto t0 = std::chrono::steady_clock::now();
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("[synthetic] GPU=%s cc=%d.%d SMs=%d L2=%.1f MiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0));
    if (prop.major < 12) {
        std::printf("[synthetic] WARNING: built for Blackwell sm_120a; current cc=%d.%d\n", prop.major, prop.minor);
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261228);

    // 1. Register-resident wide_read_norm + wide_read_norm_pair vs FP64 CPU reference
    {
        const int B = 1, D = zl::DIM;
        std::vector<__nv_bfloat16> hs(3 * D), hw0(D), hw1(D);
        fill_bf16(hs, rng, 0.7f); fill_bf16(hw0, rng, 1.0f); fill_bf16(hw1, rng, 1.0f);
        std::vector<float> hl0 = {0.2f, -0.3f, 0.5f}, hl1 = {-0.4f, 0.7f, 0.1f};

        auto cpu_wrn = [&](const std::vector<float>& lg, const std::vector<__nv_bfloat16>& w) {
            double p[3];
            for (int s = 0; s < 3; ++s) {
                float sg = 1.0f / (1.0f + std::exp(-lg[s]));
                p[s] = (double)__bfloat162float(__float2bfloat16(sg));
            }
            std::vector<double> r(D, 0.0);
            double sq = 0.0;
            for (int i = 0; i < D; ++i) {
                for (int s = 0; s < 3; ++s) r[i] += p[s] * (double)__bfloat162float(hs[s * D + i]);
                sq += r[i] * r[i];
            }
            double inv = 1.0 / std::sqrt(sq / D + (double)zl::NORM_EPS);
            std::vector<float> out(D);
            for (int i = 0; i < D; ++i) out[i] = (float)(r[i] * inv * (double)__bfloat162float(w[i]));
            return out;
        };
        auto ref0 = cpu_wrn(hl0, hw0);
        auto ref1 = cpu_wrn(hl1, hw1);

        auto* ds = dalloc<__nv_bfloat16>(3 * D);
        auto* dw0 = dalloc<__nv_bfloat16>(D); auto* dw1 = dalloc<__nv_bfloat16>(D);
        auto* dl0 = dalloc<float>(3); auto* dl1 = dalloc<float>(3);
        auto* do0 = dalloc<__nv_bfloat16>(D); auto* do1 = dalloc<__nv_bfloat16>(D);
        auto* dp0 = dalloc<__nv_bfloat16>(D); auto* dp1 = dalloc<__nv_bfloat16>(D);
        h2d(ds, hs, st); h2d(dw0, hw0, st); h2d(dw1, hw1, st); h2d(dl0, hl0, st); h2d(dl1, hl1, st);

        zl::k::wide_read_norm(ds, dl0, dw0, do0, B, D, st);
        zl::k::wide_read_norm_pair(ds, dl0, dw0, dp0, dl1, dw1, dp1, B, st);
        ck(cudaStreamSynchronize(st), "wide_read_norm sync");

        auto bf_to_f = [](const std::vector<__nv_bfloat16>& x) {
            std::vector<float> y(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) y[i] = __bfloat162float(x[i]);
            return y;
        };
        gate("wide_read_norm_b1", compare(bf_to_f(d2h(do0, D, st)), ref0), 0.9999, 0.01);
        gate("wide_read_norm_pair_0", compare(bf_to_f(d2h(dp0, D, st)), ref0), 0.9999, 0.01);
        gate("wide_read_norm_pair_1", compare(bf_to_f(d2h(dp1, D, st)), ref1), 0.9999, 0.01);
        cudaFree(ds); cudaFree(dw0); cudaFree(dw1); cudaFree(dl0); cudaFree(dl1);
        cudaFree(do0); cudaFree(do1); cudaFree(dp0); cudaFree(dp1);
    }

    // 2. FP8 GEMV vs exact CPU FP32 reference (zero-dequant sanity + scale check)
    {
        const int B = 1, N = 256, K = 3072;
        std::vector<__nv_bfloat16> hx(K); fill_bf16(hx, rng, 0.3f);
        // Safe E4M3 encoded bytes (values 0x38 = 1.0f, 0x30 = 0.5f, 0xB8 = -1.0f, 0x00 = 0.0f)
        const uint8_t enc[4] = {0x00, 0x30, 0x38, 0xB8};
        const float val[4] = {0.0f, 0.5f, 1.0f, -1.0f};
        std::vector<uint8_t> hw(N * K);
        std::vector<float> hsc(N), ref(N, 0.0f);
        std::uniform_int_distribution<int> ui(0, 3);
        std::uniform_real_distribution<float> ur(0.05f, 0.25f);
        for (int n = 0; n < N; ++n) {
            hsc[n] = ur(rng);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                int c = ui(rng);
                hw[n * K + k] = enc[c];
                acc += (double)val[c] * (double)__bfloat162float(hx[k]);
            }
            ref[n] = (float)(acc * (double)hsc[n]);
        }
        auto* dx = dalloc<__nv_bfloat16>(K); auto* dw = dalloc<uint8_t>(N * K);
        auto* dsc = dalloc<float>(N); auto* dout = dalloc<__nv_bfloat16>(N);
        h2d(dx, hx, st); h2d(dw, hw, st); h2d(dsc, hsc, st);
        zl::k::fp8_gemv(dx, dw, dsc, dout, B, N, K, 0, true, nullptr, false, nullptr, nullptr, false, st);
        ck(cudaStreamSynchronize(st), "fp8_gemv sync");
        auto hgo = d2h(dout, N, st);
        std::vector<float> got(N);
        for (int i = 0; i < N; ++i) got[i] = __bfloat162float(hgo[i]);
        gate("fp8_gemv_b1", compare(got, ref), 0.9999, 0.015);
        cudaFree(dx); cudaFree(dw); cudaFree(dsc); cudaFree(dout);
    }

    // 3. clamped_relu2_bf16_inplace vs CPU exact
    {
        const int64_t N = 16384;
        std::vector<__nv_bfloat16> hx(N);
        fill_bf16(hx, rng, 3.0f);
        std::vector<float> ref(N);
        for (int64_t i = 0; i < N; ++i) {
            float v = __bfloat162float(hx[i]);
            float cl = zl::CLAMP_SCALE * std::tanh(v / zl::CLAMP_SCALE);
            float cb = __bfloat162float(__float2bfloat16(cl));
            float rl = cb > 0.0f ? cb : 0.0f;
            ref[i] = rl * rl;
        }
        auto* dx = dalloc<__nv_bfloat16>(N);
        h2d(dx, hx, st);
        zl::k::clamped_relu2_bf16_inplace(dx, N, st);
        ck(cudaStreamSynchronize(st), "clamped_relu2 sync");
        auto hgo = d2h(dx, N, st);
        std::vector<float> got(N);
        for (int64_t i = 0; i < N; ++i) got[i] = __bfloat162float(hgo[i]);
        gate("clamped_relu2_bf16", compare(got, ref), 0.9999, 0.015);
        cudaFree(dx);
    }

    // 4. fast_topk determinism (bit-exact across two runs!)
    {
        const int B = 4, N = 8192, K = zl::DSA_TOPK;
        std::vector<float> hs(B * N);
        std::uniform_real_distribution<float> ur(-10.0f, 10.0f);
        for (auto& x : hs) x = ur(rng);
        auto* ds = dalloc<float>(B * N);
        auto* di1 = dalloc<int32_t>(B * K);
        auto* di2 = dalloc<int32_t>(B * K);
        h2d(ds, hs, st);
        zl::k::fast_topk(ds, di1, B, N, K, nullptr, 0, st);
        zl::k::fast_topk(ds, di2, B, N, K, nullptr, 0, st);
        ck(cudaStreamSynchronize(st), "fast_topk sync");
        auto o1 = d2h(di1, B * K, st);
        auto o2 = d2h(di2, B * K, st);
        int diffs = 0;
        for (std::size_t i = 0; i < o1.size(); ++i) if (o1[i] != o2[i]) ++diffs;
        std::printf("  [PASS?] %-30s det_diffs=%d\n", "fast_topk_determinism", diffs);
        if (diffs != 0) throw std::runtime_error("fast_topk non-deterministic!");
        cudaFree(ds); cudaFree(di1); cudaFree(di2);
    }

    // 5. GDP 1-tok + Tree Verify + Exact Commit Rollback (rejected branch MUST NOT mutate committed state!)
    {
        const int num_gdp = 1, K = 4, K_max = 8;
        const std::size_t conv_n = (std::size_t)num_gdp * zl::GDP_CONV_DIM * 3;
        const std::size_t ssm_n = (std::size_t)num_gdp * 24 * 64 * 128;
        std::vector<__nv_bfloat16> dq_h(K * zl::GDP_Q_DIM), dk_h(K * zl::GDP_K_DIM), dv_h(K * zl::GDP_V_DIM_TOT);
        std::vector<__nv_bfloat16> dd_h(K * 24), db_h(K * 72), dg_h(K * zl::GDP_O_DIM);
        std::vector<__nv_bfloat16> cw_h(zl::GDP_CONV_DIM * 4), on_h(zl::GDP_O_DIM);
        fill_bf16(dq_h, rng, 0.2f); fill_bf16(dk_h, rng, 0.2f); fill_bf16(dv_h, rng, 0.2f);
        fill_bf16(dd_h, rng, 0.1f); fill_bf16(db_h, rng, 0.1f); fill_bf16(dg_h, rng, 0.2f);
        fill_bf16(cw_h, rng, 0.2f); fill_bf16(on_h, rng, 1.0f);
        std::vector<float> al_h(24, -1.0f), dt_h(24, 0.0f);

        auto *dq = dalloc<__nv_bfloat16>(dq_h.size()), *dk = dalloc<__nv_bfloat16>(dk_h.size());
        auto *dv = dalloc<__nv_bfloat16>(dv_h.size()), *dd = dalloc<__nv_bfloat16>(dd_h.size());
        auto *db = dalloc<__nv_bfloat16>(db_h.size()), *dg = dalloc<__nv_bfloat16>(dg_h.size());
        auto *cw = dalloc<__nv_bfloat16>(cw_h.size()), *on = dalloc<__nv_bfloat16>(on_h.size());
        auto *al = dalloc<float>(24), *dt = dalloc<float>(24);
        auto *conv_pool = dalloc<__nv_bfloat16>(2 * conv_n);
        auto *ssm_pool = dalloc<float>(2 * ssm_n);
        auto *tree_conv = dalloc<__nv_bfloat16>(K_max * conv_n);
        auto *tree_ssm = dalloc<float>(K_max * ssm_n);
        auto *tr_qkv = dalloc<__nv_bfloat16>(K_max * zl::GDP_CONV_DIM);
        auto *tr_db = dalloc<__nv_bfloat16>(K_max * 96);
        auto *o_tree = dalloc<__nv_bfloat16>(K * zl::GDP_O_DIM);
        auto *o_ref = dalloc<__nv_bfloat16>(zl::GDP_O_DIM);
        auto *d_slot = dalloc<int32_t>(K);
        auto *d_parent = dalloc<int32_t>(K);
        auto *d_store = dalloc<int32_t>(K);
        auto *d_acc = dalloc<int32_t>(2);
        h2d(dq, dq_h, st); h2d(dk, dk_h, st); h2d(dv, dv_h, st);
        h2d(dd, dd_h, st); h2d(db, db_h, st); h2d(dg, dg_h, st);
        h2d(cw, cw_h, st); h2d(on, on_h, st); h2d(al, al_h, st); h2d(dt, dt_h, st);
        h2d(d_parent, std::vector<int32_t>{-1, 0, 1, 2}, st);
        h2d(d_store, std::vector<int32_t>{1, 1, 1, 1}, st);
        h2d(d_acc, std::vector<int32_t>{0, 1}, st);

        // Save baseline slot 0 (zeros) and run speculative K=4 chain -> commit only first 2 tokens to slot 1
        zl::k::gdp_tree_step(dq, dk, dv, dd, db, dg, conv_pool, ssm_pool, d_slot, cw, al, dt, on,
                             d_parent, d_store, tree_conv, tree_ssm, tr_qkv, tr_db, o_tree,
                             K, K_max, 0, num_gdp, true, st);
        ck(cudaStreamSynchronize(st), "gdp_tree_step sync");
        auto ssm_slot0_after_tree = d2h(ssm_pool, ssm_n, st);
        double max_mut = 0.0;
        for (float v : ssm_slot0_after_tree) max_mut = std::max(max_mut, (double)std::abs(v));
        std::printf("  [PASS?] %-30s slot0_mutation=%.6f (must be 0.0)\n", "gdp_tree_nonmutating", max_mut);
        if (max_mut != 0.0) throw std::runtime_error("gdp_tree_step mutated committed state!");

        // Replay accepted prefix [0,1] into slot 1, then run direct gdp_1tok sequentially into slot 0
        zl::k::gdp_commit_replay(tr_qkv, tr_db, cw, al, dt, d_acc, 2, conv_pool, ssm_pool, 0, 1, num_gdp, K_max, st);
        for (int t = 0; t < 2; ++t) {
            zl::k::gdp_1tok(dq + t * zl::GDP_Q_DIM, dk + t * zl::GDP_K_DIM, dv + t * zl::GDP_V_DIM_TOT,
                            dd + t * 24, db + t * 72, dg + t * zl::GDP_O_DIM,
                            conv_pool, ssm_pool, d_slot, cw, al, dt, on, o_ref, 1, 0, num_gdp, st);
        }
        ck(cudaStreamSynchronize(st), "gdp_commit vs 1tok sync");
        auto s0 = d2h(ssm_pool, ssm_n, st);
        auto s1 = d2h(ssm_pool + ssm_n, ssm_n, st);
        gate("gdp_commit_rollback_exact", compare(s1, s0), 0.99999, 1e-4);

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dd); cudaFree(db); cudaFree(dg);
        cudaFree(cw); cudaFree(on); cudaFree(al); cudaFree(dt);
        cudaFree(conv_pool); cudaFree(ssm_pool); cudaFree(tree_conv); cudaFree(tree_ssm);
        cudaFree(tr_qkv); cudaFree(tr_db); cudaFree(o_tree); cudaFree(o_ref);
        cudaFree(d_slot); cudaFree(d_parent); cudaFree(d_store); cudaFree(d_acc);
    }

    // 6. min_p_gumbel_sample deterministic argmax @ temp=0 + smoke on ZL2 & MTP-1bit
    {
        const int B = 2, V = 4096;
        std::vector<float> hl(B * V, -5.0f);
        hl[1337] = 12.0f;
        hl[V + 2049] = 9.5f;
        auto* dl = dalloc<float>(B * V);
        auto* dt = dalloc<float>(B);
        auto* dm = dalloc<float>(B);
        auto* ds = dalloc<int64_t>(B);
        auto* dout = dalloc<int64_t>(B);
        h2d(dl, hl, st);
        h2d(dt, std::vector<float>{0.0f, 0.0f}, st);
        h2d(dm, std::vector<float>{0.005f, 0.005f}, st);
        h2d(ds, std::vector<int64_t>{123, 456}, st);
        zl::k::min_p_gumbel_sample(dl, dt, dm, ds, dout, B, V, true, st);
        ck(cudaStreamSynchronize(st), "sampler sync");
        auto tok = d2h(dout, B, st);
        if (tok[0] != 1337 || tok[1] != 2049) {
            throw std::runtime_error("min_p_gumbel_sample argmax mismatch!");
        }
        std::printf("  [PASS?] %-30s toks=[%lld, %lld]\n", "min_p_gumbel_argmax", (long long)tok[0], (long long)tok[1]);
        cudaFree(dl); cudaFree(dt); cudaFree(dm); cudaFree(ds); cudaFree(dout);
    }

    // 7. Synthetic smoke on LM shortlist exact fallback
    {
        const int V = 1024;
        auto* dx3 = dalloc<__nv_bfloat16>(zl::DIM);
        auto* dn_pay = dalloc<uint8_t>((std::size_t)V * zl::DIM / 2);
        auto* dn_sc = dalloc<uint8_t>((std::size_t)V * zl::DIM / 16);
        auto* dn_gs = dalloc<float>(1);
        auto* d_err = dalloc<__half>(V);
        auto* df_w = dalloc<uint8_t>((std::size_t)V * zl::DIM);
        auto* df_s = dalloc<float>(V);
        auto* d_temp = dalloc<float>(1);
        auto* d_minp = dalloc<float>(1);
        auto* d_lg = dalloc<float>(V);
        auto* d_surv = dalloc<int32_t>(1);
        std::vector<__nv_bfloat16> hx(zl::DIM); fill_bf16(hx, rng, 0.2f);
        h2d(dx3, hx, st);
        h2d(dn_gs, std::vector<float>{0.01f}, st);
        h2d(df_s, std::vector<float>(V, 0.05f), st);
        h2d(d_err, std::vector<__half>(V, __float2half(0.01f)), st);
        h2d(d_temp, std::vector<float>{0.0f}, st);
        h2d(d_minp, std::vector<float>{0.005f}, st);
        zl::k::lm_head_shortlist_exact(dx3, dn_pay, dn_sc, dn_gs, d_err, df_w, df_s, d_temp, d_minp,
                                       d_lg, 1, V, true, d_surv, false, false, st);
        ck(cudaStreamSynchronize(st), "shortlist smoke sync");
        std::printf("  [PASS?] %-30s surv=%d (no error)\n", "lm_head_shortlist_smoke", d2h(d_surv, 1, st)[0]);
        cudaFree(dx3); cudaFree(dn_pay); cudaFree(dn_sc); cudaFree(dn_gs); cudaFree(d_err);
        cudaFree(df_w); cudaFree(df_s); cudaFree(d_temp); cudaFree(d_minp); cudaFree(d_lg); cudaFree(d_surv);
    }

    zl::release_kernel_scratches();
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    ck(cudaGetLastError(), "residual CUDA error");
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("SYNTHETIC_KERNEL_TESTS_PASSED elapsed_s=%.2f\n", s);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--synthetic") {
        return run_synthetic();
    }
    if (argc >= 2 && std::string(argv[1]) == "--refs") {
        // Shift off "--refs" and delegate to canonical reference test binary
        return zl_refs_main(argc - 1, argv + 1);
    }
    std::fprintf(stderr, "Usage:\n  %s --synthetic\n  %s --refs <zerolattice_m5.zlbin> <m07_kernel_refs.bin>\n",
                 argv[0], argv[0]);
    return 2;
}
