# Kernel Design — ZeroLattice v2 Blackwell `sm_120a` CUDA/PTX Kernels

All kernels in `EncodexLabs/zerolattice_test_kernels` target **consumer Blackwell `sm_120a`** (`NVIDIA GeForce RTX 5090`, 170 SMs, 96 MiB L2, 1,564.9 GB/s peak GDDR7 spec / 1,510.54 GB/s measured factory-stock copy BW).

## Hard Architectural Constraints

1. **Zero datacenter `sm_100` instructions:** Consumer `sm_120a` lacks `tcgen05.mma` and Tensor Memory (`TMEM`). Kernels use strictly `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `cp.async.cg.shared.global`, `ld.global.cs` / `ld.global.nc.L1::no_allocate.L2::256B`, CUDA FP4/FP8 conversion intrinsics (`__nv_cvt_fp4x2_to_halfraw2` / `__nv_cvt_fp8x2_to_halfraw2`), `cublasLt`, and shared-memory LUTs.
2. **No `--use_fast_math`:** Gated DeltaProduct (GDP) recurrent state updates run in IEEE-exact FP32 so `1.0M–2.0M` token sequences remain finite (`ssm_rms ≈ 0.054–0.063`) and deterministic (`det_max_abs = 0.0`).
3. **No Programmatic Dependent Launch (`PDL` / `griddepcontrol`) on `sm_120a`:** Empirically measured **`-3.8 to -4.1 tok/s` regression** (`G048`) even when race-free. Production defaults keep `use_pdl = false`.

## Kernel Families

| File | Responsibility | Key `sm_120a` Design Choice |
| --- | --- | --- |
| `zl_decode_dense.cu` | Norms, embeddings, `FP8`/`NVFP4` GEMVs, `gdp_qkvg_db_fused`, `dsa_qkv_fp8`, `router_down_fwht`, Philox `min_p` sampler, indexer scorers | Register-resident `384`-thr `wide_read_norm` & `pair` (`-28` launches/step); `WARPS=8` vectorized `uint4` loads (`G052`); coalesced 4-warp FP8 & half-warp ZL2 fine scorers |
| `zl_lm_shortlist.cu` | Mathematically lossless 2-stage Cauchy-Schwarz `lm_head` shortlist (`[262144, 3072]`) | Stage-1 `NVFP4_g16` (`453.5 MB`) + conservative FP16 row error norm guarantees zero greedy / `min_p` divergence (`KL = 3.25e-12` FP64); `B <= 8` shortlist, FP8 fallback |
| `zl_decode_moe.cu` | `gaussvq8z_256` 2-bit & `MXFP4` VIP MoE decode + L2 pinning + `moe_reduce_norm_b1` | `B=1`: scalar 40-reg W1 + bank-free `s_h[64][33]` W2 (`G043`) + `192`-thr `float4` `moe_reduce_norm_b1`; `K>=2`: `mma.m16n8k16` + `16 KB` pre-signed `bf16x2` SMEM LUT + 4-warp `Split-K=4` W2 (`G036`/`G044`); L2 pin single active `24 MiB` SSM slot + `use_stream_l2=true` (`G027`) |
| `zl_gdp_dsa_zl2.cu` | 1-tok GDP step, `C1_VQ2_All` `2.15 bpw` rotated DSA KV append/decode, deterministic `fast_topk` | `MQA_SPLIT_K=32` (beats `64` at `B=8` `100k`, `G050`); FP16 signed `[k_min, k_max]` coarse box (`P_coarse=512`); warp prefix-sum `fast_topk` (`det=0.0`) |
| `zl_spec_verify.cu` | Chain/tree speculative verify + exact GDP/DSA commit replay | Non-mutating tree scratch buffers + `23–112 µs` exact `conv`/`ssm`/`kv` rollback on rejected drafts (`slot0_mutation = 0.0`) |
| `zl_mtp_1bit.cu` | `1.125 bpw` RHT-128 `0.495 GiB` native `MTP-3` drafter | `3.54×` shrink vs `1.75 GiB` MXFP4 with matching acceptance; CUDA-graphed 1-stage `hybrid_k4` & opt-in 2-stage `dspark` (`G054`) |
| `zl_prefill.cu` | 2-stream `MoE \|\| (Mixer + Shared)` chunked prefill (`chunk=2048`) | 2D work-queue `cp.async` double-buffered 256-thr MoE (`13.0×` vs v1), zero-SMEM dual-row GDP (`2.45×`), `mma.m16n8k16` DSA MQA, `cublasLt` `SCALAR_32F` + fused BF16 epilogue (`G045` workaround for CUDA 13.5 `OUTER_VEC_32F` `heur=15`) |

## Key Negative Results (Why Simpler Designs Won)

- **`G045`:** `cublasLt` `OUTER_VEC_32F` returns `NOT_SUPPORTED` (`heur=15`) on CUDA 13.5 `sm_120` → `SCALAR_32F` + fused epilogue (`cos=1.000000`).
- **`G048`:** `PDL` (`griddepcontrol`) costs `-3.8 to -4.1 tok/s` on `sm_120a`.
- **`G050`:** Uniform `MQA_SPLIT_K=64` doubles scratch and regresses `B=8 100k` (`+0.074 ms/step`) → keep `32`.
- **`G051`:** 3-wide MLP `uint4` prefetch blows registers (`-4.5 tok/s`).
- **`G052`:** Halving `WARPS_PER_CTA` `8 -> 4` hurts `x`-vector L1 reuse at `B=1`.
- **`G053`:** `128`-thr prefill indexers regress `32k` prefill (`-6.9%` FP8, `-2.3%` ZL2) → keep `64`-thr CTAs.

## Verification Modes

1. **`./build/test_kernels --synthetic`** — zero external weight files, `< 60 s` parity + smoke check on `sm_120a`.
2. **`./build/negative_controls`** — proves checks catch `42×` scale errors (where cosine stays `~1.0`!), `-inf` masked sampling, and wrong GDP replay branches.
3. **`./build/test_kernels --refs zerolattice_m5.zlbin m07_kernel_refs.bin`** — bit-exact parity against frozen real-tensor references (including `dsa_zl2_prefill_2560_idx`).
4. **`./build/kernel_profile_driver`** — isolated roofline timer with `>= 64` warmup iterations.
