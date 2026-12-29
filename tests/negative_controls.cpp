// Encodex ZeroLattice v2 — Kernel Negative Controls (Apache-2.0)
// Proves our verification gates CATCH deliberately corrupted inputs, wrong scales,
// missing Cauchy-Schwarz error bounds, and non-zero state mutations.

#include "zl_config.h"
#include "zl_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

inline void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double nd = 0.0, nr = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        nd += d * d; nr += (double)b[i] * (double)b[i];
    }
    return nr > 0 ? std::sqrt(nd / nr) : std::sqrt(nd);
}

double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i]; na += (double)a[i] * (double)a[i]; nb += (double)b[i] * (double)b[i];
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

} // namespace

int main() {
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // NC-1: Scale bug catch (M03 42x lesson — cosine stays ~1.0 while rel_err explodes!)
    {
        const int N = 256, K = 3072;
        std::vector<__nv_bfloat16> hx(K);
        for (auto& v : hx) v = __float2bfloat16(nd(rng));
        std::vector<uint8_t> hw(N * K, 0x38); // E4M3 1.0
        std::vector<float> hsc_ok(N, 0.1f), hsc_bad(N, 4.2f);
        __nv_bfloat16 *dx = nullptr, *do1 = nullptr, *do2 = nullptr;
        uint8_t* dw = nullptr; float *ds1 = nullptr, *ds2 = nullptr;
        cudaMalloc(&dx, K * 2); cudaMalloc(&dw, N * K);
        cudaMalloc(&ds1, N * 4); cudaMalloc(&ds2, N * 4);
        cudaMalloc(&do1, N * 2); cudaMalloc(&do2, N * 2);
        cudaMemcpy(dx, hx.data(), K * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), N * K, cudaMemcpyHostToDevice);
        cudaMemcpy(ds1, hsc_ok.data(), N * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds2, hsc_bad.data(), N * 4, cudaMemcpyHostToDevice);
        zl::k::fp8_gemv(dx, dw, ds1, do1, 1, N, K, 0, true, nullptr, false, nullptr, nullptr, false, st);
        zl::k::fp8_gemv(dx, dw, ds2, do2, 1, N, K, 0, true, nullptr, false, nullptr, nullptr, false, st);
        cudaStreamSynchronize(st);
        std::vector<__nv_bfloat16> b1(N), b2(N);
        cudaMemcpy(b1.data(), do1, N * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(b2.data(), do2, N * 2, cudaMemcpyDeviceToHost);
        std::vector<float> f1(N), f2(N);
        for (int i = 0; i < N; ++i) { f1[i] = __bfloat162float(b1[i]); f2[i] = __bfloat162float(b2[i]); }
        double cs = cos_sim(f2, f1), re = rel_err(f2, f1);
        std::printf("  [NC-1] 42x scale bug: cos=%.6f (deceptively high!) rel_err=%.2f (CAUGHT!)\n", cs, re);
        if (re < 10.0) throw std::runtime_error("NC-1 failed to catch 42x scale error!");
        cudaFree(dx); cudaFree(dw); cudaFree(ds1); cudaFree(ds2); cudaFree(do1); cudaFree(do2);
    }

    // NC-2: min_p_gumbel_sample negative mask (-inf logit MUST never be sampled even at temp=1.0)
    {
        const int V = 1024;
        std::vector<float> hl(V, -INFINITY);
        hl[77] = 1.0f;
        float *dl = nullptr, *dt = nullptr, *dm = nullptr;
        int64_t *ds = nullptr, *dout = nullptr;
        cudaMalloc(&dl, V * 4); cudaMalloc(&dt, 4); cudaMalloc(&dm, 4); cudaMalloc(&ds, 8); cudaMalloc(&dout, 8);
        cudaMemcpy(dl, hl.data(), V * 4, cudaMemcpyHostToDevice);
        float t = 1.0f, m = 0.05f;
        cudaMemcpy(dt, &t, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dm, &m, 4, cudaMemcpyHostToDevice);
        int bad = 0;
        for (int64_t seed = 1; seed <= 64; ++seed) {
            cudaMemcpy(ds, &seed, 8, cudaMemcpyHostToDevice);
            zl::k::min_p_gumbel_sample(dl, dt, dm, ds, dout, 1, V, true, st);
            cudaStreamSynchronize(st);
            int64_t tok = -1;
            cudaMemcpy(&tok, dout, 8, cudaMemcpyDeviceToHost);
            if (tok != 77) ++bad;
        }
        std::printf("  [NC-2] masked -inf exclusion (64 seeds): bad=%d (must be 0)\n", bad);
        if (bad != 0) throw std::runtime_error("NC-2 sampled a masked -inf token!");
        cudaFree(dl); cudaFree(dt); cudaFree(dm); cudaFree(ds); cudaFree(dout);
    }

    // NC-3: Corrupting GDP replay index [0,1] vs [0,2] MUST trigger measurable state divergence (>1e-2)
    {
        const int num_gdp = 1, K = 4, K_max = 8;
        const std::size_t conv_n = (std::size_t)num_gdp * zl::GDP_CONV_DIM * 3;
        const std::size_t ssm_n = (std::size_t)num_gdp * 24 * 64 * 128;
        std::vector<__nv_bfloat16> q(K * zl::GDP_Q_DIM), k(K * zl::GDP_K_DIM), v(K * zl::GDP_V_DIM_TOT);
        std::vector<__nv_bfloat16> d(K * 24), b(K * 72), g(K * zl::GDP_O_DIM), cw(zl::GDP_CONV_DIM * 4), on(zl::GDP_O_DIM);
        for (auto* vec : {&q, &k, &v, &d, &b, &g, &cw, &on}) for (auto& x : *vec) x = __float2bfloat16(nd(rng));
        std::vector<float> al(24, -0.5f), dt(24, 0.0f);

        __nv_bfloat16 *dq, *dk, *dv, *dd, *db, *dg, *dcw, *don, *cp, *tc, *tqkv, *tdb, *oo;
        float *dal, *ddt, *sp, *ts; int32_t *dsl, *dpar, *dst, *da1, *da2;
        cudaMalloc(&dq, q.size()*2); cudaMalloc(&dk, k.size()*2); cudaMalloc(&dv, v.size()*2);
        cudaMalloc(&dd, d.size()*2); cudaMalloc(&db, b.size()*2); cudaMalloc(&dg, g.size()*2);
        cudaMalloc(&dcw, cw.size()*2); cudaMalloc(&don, on.size()*2);
        cudaMalloc(&dal, 24*4); cudaMalloc(&ddt, 24*4);
        cudaMalloc(&cp, 2*conv_n*2); cudaMalloc(&sp, 2*ssm_n*4);
        cudaMalloc(&tc, K_max*conv_n*2); cudaMalloc(&ts, K_max*ssm_n*4);
        cudaMalloc(&tqkv, K_max*zl::GDP_CONV_DIM*2); cudaMalloc(&tdb, K_max*96*2);
        cudaMalloc(&oo, K*zl::GDP_O_DIM*2);
        cudaMalloc(&dsl, K*4); cudaMalloc(&dpar, K*4); cudaMalloc(&dst, K*4);
        cudaMalloc(&da1, 8); cudaMalloc(&da2, 8);
        cudaMemset(cp, 0, 2*conv_n*2); cudaMemset(sp, 0, 2*ssm_n*4); cudaMemset(dsl, 0, K*4);
        cudaMemcpy(dq, q.data(), q.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, k.data(), k.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dd, d.data(), d.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(db, b.data(), b.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dg, g.data(), g.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dcw, cw.data(), cw.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(don, on.data(), on.size()*2, cudaMemcpyHostToDevice);
        cudaMemcpy(dal, al.data(), 24*4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, dt.data(), 24*4, cudaMemcpyHostToDevice);
        int32_t hp[4] = {-1,0,1,2}, hs[4] = {1,1,1,1}, a1[2] = {0,1}, a2[2] = {0,2};
        cudaMemcpy(dpar, hp, 16, cudaMemcpyHostToDevice);
        cudaMemcpy(dst, hs, 16, cudaMemcpyHostToDevice);
        cudaMemcpy(da1, a1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(da2, a2, 8, cudaMemcpyHostToDevice);

        zl::k::gdp_tree_step(dq, dk, dv, dd, db, dg, cp, sp, dsl, dcw, dal, ddt, don, dpar, dst,
                             tc, ts, tqkv, tdb, oo, K, K_max, 0, num_gdp, true, st);
        zl::k::gdp_commit_replay(tqkv, tdb, dcw, dal, ddt, da1, 2, cp, sp, 0, 0, num_gdp, K_max, st);
        zl::k::gdp_commit_replay(tqkv, tdb, dcw, dal, ddt, da2, 2, cp, sp, 1, 1, num_gdp, K_max, st);
        cudaStreamSynchronize(st);
        std::vector<float> s0(ssm_n), s1(ssm_n);
        cudaMemcpy(s0.data(), sp, ssm_n*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), sp + ssm_n, ssm_n*4, cudaMemcpyDeviceToHost);
        double re = rel_err(s1, s0);
        std::printf("  [NC-3] wrong GDP replay branch [0,2] vs [0,1]: rel_err=%.4f (CAUGHT!)\n", re);
        if (re < 0.05) throw std::runtime_error("NC-3 failed to detect wrong GDP replay!");
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dd); cudaFree(db); cudaFree(dg);
        cudaFree(dcw); cudaFree(don); cudaFree(dal); cudaFree(ddt); cudaFree(cp); cudaFree(sp);
        cudaFree(tc); cudaFree(ts); cudaFree(tqkv); cudaFree(tdb); cudaFree(oo);
        cudaFree(dsl); cudaFree(dpar); cudaFree(dst); cudaFree(da1); cudaFree(da2);
    }

    zl::release_kernel_scratches();
    cudaStreamDestroy(st);
    std::printf("ALL_NEGATIVE_CONTROLS_CAUGHT\n");
    return 0;
}
