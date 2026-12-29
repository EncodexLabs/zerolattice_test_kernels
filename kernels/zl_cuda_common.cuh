#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#define ZL_CUDA_CHECK(expr)                                                                 \
    do {                                                                                    \
        cudaError_t _zl_e = (expr);                                                         \
        if (_zl_e != cudaSuccess) {                                                         \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +       \
                                     std::to_string(__LINE__) + ": " +                      \
                                     cudaGetErrorString(_zl_e));                            \
        }                                                                                   \
    } while (0)

#define ZL_CUBLAS_CHECK(expr)                                                               \
    do {                                                                                    \
        cublasStatus_t _zl_s = (expr);                                                      \
        if (_zl_s != CUBLAS_STATUS_SUCCESS) {                                               \
            throw std::runtime_error(std::string("cublasLt error at ") + __FILE__ + ":" +   \
                                     std::to_string(__LINE__) + ": status=" +               \
                                     std::to_string(static_cast<int>(_zl_s)));              \
        }                                                                                   \
    } while (0)

#define ZL_CHECK(cond, msg)                                                                 \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            throw std::runtime_error(std::string("ZL_CHECK failed at ") + __FILE__ + ":" +  \
                                     std::to_string(__LINE__) + ": " + (msg));              \
        }                                                                                   \
    } while (0)

namespace zl {

// Thread-safe registry of lazy raw device scratch pointers so tests & shutdown free every byte cleanly.
void register_scratch_ptr(void** ptr_slot);
void release_kernel_scratches();

// Runtime dispatch toggles (owned by src/zl_runtime_helpers.cpp).
bool pdl_enabled_flag();

#ifdef __CUDACC__
namespace dev {

inline constexpr float kClampScale = 16.0f;
inline constexpr float kInvClamp = 0.0625f;
inline constexpr float kInvSqrt128 = 0.08838834764831845f;

template <bool USE_PDL = true>
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 1200
    if constexpr (USE_PDL) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
}

template <bool USE_PDL = true>
__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 1200
    if constexpr (USE_PDL) {
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
    }
#endif
}

#define ZL_LAUNCH_PDL(USE_PDL, KERNEL_TRUE, KERNEL_FALSE, GRID, BLOCK, SMEM, STREAM, ...) \
    do { \
        if (USE_PDL) { \
            zl::dev::launch_pdl((KERNEL_TRUE), (GRID), (BLOCK), (SMEM), (STREAM), true, __VA_ARGS__); \
        } else { \
            (KERNEL_FALSE)<<<(GRID), (BLOCK), (SMEM), (STREAM)>>>(__VA_ARGS__); \
        } \
    } while (0)

template <typename KernelFn, typename... Args>
inline void launch_pdl(
    KernelFn fn, dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream,
    bool use_pdl, Args... args
) {
    if (!use_pdl) {
        fn<<<grid, block, smem, stream>>>(args...);
        return;
    }
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    ZL_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float clamped_relu2_bf16(float v) {
    float cl = kClampScale * tanhf(v * kInvClamp);
    float cb = __bfloat162float(__float2bfloat16(cl));
    float rl = (cb > 0.0f) ? cb : 0.0f;
    return rl * rl;
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_l2p_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    return (s == 0) ? 5.877471754111438e-39f : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float ue8m0_up_scale(float amax) {
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_fp4x2_sc_bf16x2(uint8_t p2, float sc) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p2), __NV_E2M1);
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<uint32_t*>(&bf2);
}

// 16 KB pre-signed bf16x2 LUT: pair-index p outer, (ai * 4 | sign_bits) inner (matches moe_decode.cu EXACTLY!)
__device__ __forceinline__ void load_lut_signed16k(
    const int8_t* __restrict__ lut_i8, uint32_t s_lut[4][1024]
) {
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        int ai = idx >> 2;
        int p = idx & 3;
        __nv_bfloat162 b2 = __floats2bfloat162_rn(
            static_cast<float>(lut_i8[ai * 8 + p * 2]),
            static_cast<float>(lut_i8[ai * 8 + p * 2 + 1]));
        uint32_t u = *reinterpret_cast<uint32_t*>(&b2);
        s_lut[p][ai * 4 + 0] = u;
        s_lut[p][ai * 4 + 1] = u ^ 0x00008000u;
        s_lut[p][ai * 4 + 2] = u ^ 0x80000000u;
        s_lut[p][ai * 4 + 3] = u ^ 0x80008000u;
    }
}

__device__ __forceinline__ uint32_t lut_s16k_sh(
    uint32_t code, int p, int sh_s, const uint32_t s_lut[4][1024]
) {
    return s_lut[p][((code & 0xFFu) << 2) | ((code >> sh_s) & 3u)];
}

// Exact 7-stage Sylvester FWHT-128 across threads 0..127 (ALL 3 WAR __syncthreads() preserved per Trap #46!)
__device__ __forceinline__ void fwht128_in_cta(float& v, int tid, float s_fwht[128]) {
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, v, st);
        v = ((tid & st) == 0) ? (v + peer) : (peer - v);
    }
    s_fwht[tid] = v;
    __syncthreads();
    float p32 = s_fwht[tid ^ 32];
    float v32 = ((tid & 32) == 0) ? (v + p32) : (p32 - v);
    __syncthreads(); // Mandatory WAR barrier before overwriting s_fwht!
    s_fwht[tid] = v32;
    __syncthreads();
    float p64 = s_fwht[tid ^ 64];
    v = ((tid & 64) == 0) ? (v32 + p64) : (p64 - v32);
}

} // namespace dev
#endif // __CUDACC__
} // namespace zl
