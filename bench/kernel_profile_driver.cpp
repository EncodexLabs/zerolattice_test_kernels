// Encodex ZeroLattice v2 — Standalone sm_120a Kernel Roofline Micro-Driver (Apache-2.0)
// Times core kernels in isolation with >=64 warmup iterations and reports GB/s & % of GDDR7 peak.

#include "zl_config.h"
#include "zl_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {

constexpr double GDDR7_PEAK_SPEC_GBPS = 1564.9;

template <typename Fn>
double bench_ms(Fn&& fn, cudaStream_t st, int warmup = 64, int iters = 200) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaStreamSynchronize(st);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, st);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(b, st);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return (double)ms / iters;
}

void print_row(const char* name, double ms, double bytes_moved) {
    double gbps = (bytes_moved / 1e9) / (ms / 1e3);
    std::printf("  %-30s %8.4f ms  %7.1f GB/s  (%5.1f%% of %.1f GB/s)\n",
                name, ms, gbps, 100.0 * gbps / GDDR7_PEAK_SPEC_GBPS, GDDR7_PEAK_SPEC_GBPS);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("[profile] GPU=%s cc=%d.%d SMs=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    // 1. wide_read_norm_pair (B=1, D=3072)
    {
        __nv_bfloat16 *ds, *dw0, *dw1, *do0, *do1; float *dl0, *dl1;
        cudaMalloc(&ds, 3 * zl::DIM * 2); cudaMalloc(&dw0, zl::DIM * 2); cudaMalloc(&dw1, zl::DIM * 2);
        cudaMalloc(&do0, zl::DIM * 2); cudaMalloc(&do1, zl::DIM * 2);
        cudaMalloc(&dl0, 12); cudaMalloc(&dl1, 12);
        cudaMemset(ds, 0, 3 * zl::DIM * 2);
        double ms = bench_ms([&]{ zl::k::wide_read_norm_pair(ds, dl0, dw0, do0, dl1, dw1, do1, 1, st); }, st);
        print_row("wide_read_norm_pair_b1", ms, (3 + 2 + 2) * zl::DIM * 2.0);
        cudaFree(ds); cudaFree(dw0); cudaFree(dw1); cudaFree(do0); cudaFree(do1); cudaFree(dl0); cudaFree(dl1);
    }

    // 2. fp8_gemv (lm_head [262144, 3072])
    {
        const int N = zl::VOCAB_SIZE, K = zl::DIM;
        __nv_bfloat16 *dx, *dout; uint8_t* dw; float* ds;
        cudaMalloc(&dx, K * 2); cudaMalloc(&dw, (std::size_t)N * K); cudaMalloc(&ds, N * 4); cudaMalloc(&dout, N * 2);
        cudaMemset(dx, 0, K * 2); cudaMemset(dw, 0x38, (std::size_t)N * K); cudaMemset(ds, 0, N * 4);
        double ms = bench_ms([&]{ zl::k::fp8_gemv(dx, dw, ds, dout, 1, N, K, 0, true, nullptr, false, nullptr, nullptr, false, st); }, st, 16, 60);
        print_row("lm_head_fp8_gemv_b1", ms, (double)N * K + N * 6.0 + K * 2.0);
        cudaFree(dx); cudaFree(dw); cudaFree(ds); cudaFree(dout);
    }

    // 3. nvfp4_gemv (9216 x 3072, L2-warm — <96 MiB L2!)
    {
        const int N = 9216, K = zl::DIM;
        __nv_bfloat16 *dx, *dout; uint8_t *dp, *dsc; float* dgs;
        cudaMalloc(&dx, K * 2); cudaMalloc(&dp, (std::size_t)N * K / 2);
        cudaMalloc(&dsc, (std::size_t)N * K / 16); cudaMalloc(&dgs, 4); cudaMalloc(&dout, N * 2);
        cudaMemset(dx, 0, K * 2); cudaMemset(dp, 0, (std::size_t)N * K / 2);
        cudaMemset(dsc, 0, (std::size_t)N * K / 16); cudaMemset(dgs, 0, 4);
        double ms = bench_ms([&]{ zl::k::nvfp4_gemv(dx, dp, dsc, dgs, dout, 1, N, K, true, false, nullptr, nullptr, 0, nullptr, nullptr, st); }, st);
        print_row("nvfp4_gemv_9216x3072_l2warm", ms, (double)N * K * 0.5 + (double)N * K / 16.0);
        cudaFree(dx); cudaFree(dp); cudaFree(dsc); cudaFree(dgs); cudaFree(dout);
    }

    // 4. fast_topk (B=8, N=16384, K=2048)
    {
        const int B = 8, N = 16384, K = zl::DSA_TOPK;
        float* ds; int32_t* di;
        cudaMalloc(&ds, (std::size_t)B * N * 4); cudaMalloc(&di, (std::size_t)B * K * 4);
        cudaMemset(ds, 0, (std::size_t)B * N * 4);
        double ms = bench_ms([&]{ zl::k::fast_topk(ds, di, B, N, K, nullptr, 0, st); }, st);
        print_row("fast_topk_b8_n16k", ms, (double)B * N * 4.0 + (double)B * K * 4.0);
        cudaFree(ds); cudaFree(di);
    }

    zl::release_kernel_scratches();
    cudaStreamDestroy(st);
    return 0;
}
