# Kernel Design — ZeroLattice Blackwell `sm_120a` CUDA/PTX Kernels

All kernels in `EncodexLabs/zerolattice_test_kernels` (synced from `EncodexLabs/ZeroLattice` release `v1.0.0`) target **consumer Blackwell `sm_120a`** (`NVIDIA GeForce RTX 5090`, `170` SMs, `96 MiB` L2, `1,564.9 GB/s` peak GDDR7 spec / `1,510.54 GB/s` measured factory-stock copy BW at `420 W`, `mem=13801 MHz`, no `-lmc`, `nvidia-open 620.70.10`, CUDA `13.5.79`).

## Hard Architectural Constraints

1. **Zero datacenter `sm_100` instructions:** Consumer `sm_120a` lacks `tcgen05.mma` and Tensor Memory (`TMEM`) (`0` SASS hits verified). Kernels use strictly `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `cp.async.cg.shared.global`, `ld.global.cs` / `ld.global.nc.L1::no_allocate.L2::256B`, CUDA FP4/FP8 conversion intrinsics (`__nv_cvt_fp4x2_to_halfraw2` / `__nv_cvt_fp8x2_to_halfraw2`), `cublasLt`, and shared-memory LUTs.
2. **No `--use_fast_math`:** Gated DeltaProduct (GDP) recurrent state updates run in IEEE-exact FP32 so `1.0M–2.0M` token sequences remain finite (`ssm_rms ≈ 0.054–0.063`) and deterministic (`det_max_abs = 0.0`).
3. **No Programmatic Dependent Launch (`PDL` / `griddepcontrol`) on `sm_120a`:** Empirically measured **`-1.45%` regression (`G048`)** even when race-free. Production defaults keep `use_pdl = false`.

## Kernel Families

| File | Responsibility | Key `sm_120a` Design Choice |
| --- | --- | --- |
| `zl_decode_dense.cu` | Norms, embeddings, `FP8`/`NVFP4` GEMVs, `gdp_qkvg_db_fused`, `dsa_qkv_fp8`, `router_down_fwht`, Philox `min_p` sampler, indexer scorers | Register-resident `384`-thr `wide_read_norm` & `pair` (`-28` launches/step); `WARPS=8` vectorized `uint4` loads (`G052`); coalesced 4-warp FP8 & half-warp `ZL2` fine scorers |
| `zl_lm_shortlist.cu` | Mathematically lossless 2-stage Cauchy-Schwarz `lm_head` shortlist (`[262144, 3072]`) | Stage-1 `NVFP4_g16` (`453.5 MB`) + conservative FP16 row error norm guarantees zero greedy / `min_p` divergence (**`0.259 ms`**, `1.83×` vs FP8 `0.475 ms`, **`KL_FP64 = 3.25e-12`**); persistent 340-CTA / shared-`B>=4` FP8 fallback |
| `zl_decode_moe.cu` | `gaussvq8z_256` 2-bit & `MXFP4` VIP MoE decode + L2 pinning + `moe_reduce_norm_b1` | `B=1`: scalar 40-reg W1 + bank-free `s_h[64][33]` W2 (`G043`) + `192`-thr `float4` `moe_reduce_norm_b1`; `K>=2`: `mma.m16n8k16` + `16 KB` pre-signed `bf16x2` SMEM LUT + 4-warp `Split-K=4` W2 (`G036`/`G044`); L2 pin single active `24 MiB` SSM slot + `use_stream_l2=true` (`G027`); isolated 2-stream overlap `+15.2%` `B=1` / `+18.0%` `B=8` (`max_abs = 0.000000`, bundled `2.68×` jump w/ `mma.m16n8k16` + SMEM LUT) |
| `zl_gdp_dsa_zl2.cu` | 1-tok GDP step, `C1_VQ2_All` `2.15 bpw` rotated DSA KV append/decode, deterministic `fast_topk` | `MQA_SPLIT_K=32` (beats `64` at `B=8 @ 100k`, `G050`; `1,512.05 agg` GPU graph); FP16 signed `[k_min, k_max]` coarse box (`P_coarse=512`); warp prefix-sum `fast_topk` (`det=0.0`) |
| `zl_spec_verify.cu` | Chain/tree speculative verify + exact GDP/DSA commit replay | Non-mutating tree scratch buffers + `23–112 µs` exact `conv`/`ssm`/`kv` rollback on rejected drafts (`slot0_mutation = 0.0`) |
| `zl_mtp_1bit.cu` | `1.125 bpw` RHT-128 `0.495 GiB` native `MTP-3` drafter | `3.54×` shrink vs `1.75 GiB` MXFP4 with matching acceptance; CUDA-graphed 1-stage `hybrid_k4` & opt-in 2-stage `dspark` (`G054`) |
| `zl_prefill.cu` | 2-stream `MoE \|\| (Mixer + Shared)` chunked prefill (`chunk=2048`) | 2D work-queue `cp.async` double-buffered 256-thr MoE (`13.0×` vs v1 baseline), zero-SMEM dual-row GDP (`2.45×`), `mma.m16n8k16` DSA MQA, `cublasLt` `SCALAR_32F` + fused BF16 epilogue (`G045` workaround for CUDA 13.5 `OUTER_VEC_32F` `heur=15`); post-hotfix `53a841b`: **`10,069.7 tok/s`** (`T=2048`), **`8,669.2 tok/s`** (`FP8 32k`), **`8,441.7 tok/s`** (`ZL2 32k`), `det_max_abs = 0.000000` |

## Verified Factory-Stock `420 W` Baseline (`bench/baselines/rtx5090_420w.json`)

| Measurement | Value | Notes |
| --- | --- | --- |
| Raw `B=1` Decode | **`332.90 tok/s`** graph (`320.43` engine) | `3.0039 ms`; **`73.6%` shortlist-adjusted** (`1,152.0 GB/s` vs `1,564.9 GB/s` ceiling, `76.3%` copy, `64.3%` nominal); `82.6%` unshortlisted-byte equiv. |
| Raw `B=8` Decode (graph) | **`1,745.58 agg`** | Isolated 2-stream control: `+15.2%` `B=1` / `+18.0%` `B=8`, `max_abs = 0.000000` |
| `B=4 @ 16k` FP8 | **`882.01 agg`** | `4.5351 ms` |
| `B=8 @ 100k` `ZL2` (graph) | **`1,512.05 agg`** | `5.2908 ms`, `MQA_SPLIT_K=32` (`G050`) |
| Prefill `T=2048` (`2s`) | **`10,069.7 tok/s`** | `203.38 ms`, post-hotfix `53a841b` |
| Prefill `32k` (`FP8` / `ZL2`) | **`8,669.2`** / **`8,441.7 tok/s`** | `det_max_abs = 0.000000` |
| `lm_head` Shortlist (`B=1`) | **`0.259 ms`** | `1.83×` vs FP8 `0.475 ms` (`0.4749 ms` raw), `KL_FP64 = 3.25e-12` |

## Key Negative Results (Why Simpler Designs Won)

- **`G045`:** `cublasLt` `OUTER_VEC_32F` returns `NOT_SUPPORTED` (`heur=15`) on CUDA 13.5 `sm_120` → `SCALAR_32F` + fused epilogue (`cos=1.000000`).
- **`G048`:** `PDL` (`griddepcontrol`) regresses **`-1.45%`** on `sm_120a` → keep `use_pdl = false`.
- **`G050`:** Uniform `MQA_SPLIT_K=64` doubles scratch and regresses `B=8 100k` (`+0.074 ms/step`) → keep `32`.
- **`G051`:** 3-wide MLP `uint4` prefetch blows registers (`-4.5 tok/s`).
- **`G052`:** Halving `WARPS_PER_CTA` `8 -> 4` hurts `x`-vector L1 reuse at `B=1`.
- **`G053`:** `128`-thr prefill indexers regress `32k` prefill (`-6.9%` FP8, `-2.3%` ZL2) → keep `64`-thr CTAs.

## Verification Modes

1. **`./build/test_kernels --synthetic`** — zero external weight files, **`0.28 s`** parity + smoke check on RTX 5090 `sm_120a`.
2. **`./build/negative_controls`** — proves checks catch `42×` scale errors (`rel_err = 41.06`, where cosine stays `~1.0`!), `-inf` masked sampling (`0/64` bad), and wrong GDP replay branches (`rel_err = 1.1697`).
3. **`./build/test_kernels --refs zerolattice_m5.zlbin m07_kernel_refs.bin`** — bit-exact parity across `55` frozen real-tensor reference blobs (including `full40_T256` 1-stream vs 2-stream `max_abs = 0.000000` and `dsa_zl2_prefill_2560_idx`).
4. **`./build/kernel_profile_driver`** — isolated roofline timer with `>= 64` warmup iterations.
