# ZeroLattice Test Kernels — Standalone `0.28 s` Blackwell `sm_120a` Suite

Standalone **`0.28 s`** Blackwell `sm_120a` CUDA/PTX kernel test, negative-control, and `nsys`/`ncu` roofline suite for **ZeroLattice `v1.0.0`**, with zero `26.79 GiB` weight download required.
These kernels power ZeroLattice's `2.18 bpw` (`2.1773 bpw`) mixed-precision QuIP#/QTIP 8D spherical lattice vector quantization engine, shrinking `95.2B` Mistral 5 Nano from `58.10 GB` native `MXFP4` down to `26.79 GiB` (`7` pure `.safetensors` shards) and `27.44 GiB` packed runtime VRAM (`0%` CPU offload) on `1×` factory-stock `420.00 W` 32 GB RTX 5090.

[![Kernels: MITNC-1.0](https://img.shields.io/badge/Kernels-MITNC--1.0-blue)](LICENSE)
[![Tests & Bench: Apache-2.0](https://img.shields.io/badge/Tests%20%26%20Bench-Apache--2.0-green)](tests/LICENSE)
[![CUDA: sm_120a](https://img.shields.io/badge/CUDA-sm__120a-76B900)](docs/KERNEL_DESIGN.md)
[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-orange)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![arXiv:2612.47041](https://img.shields.io/badge/arXiv-2612.47041-b31b1b.svg)](https://arxiv.org/abs/2612.47041)

[**Main C++20 Engine**](https://github.com/EncodexLabs/ZeroLattice) · [**`2.18 bpw` HF Weights**](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) · [**arXiv:2612.47041**](https://arxiv.org/abs/2612.47041) · [**14-Page PDF**](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) · [**Live Demo MP4**](https://encodex.ai/media/zerolattice-5090-demo.mp4) · [**Kernel Design**](docs/KERNEL_DESIGN.md) · [**Golden Baseline JSON**](bench/baselines/rtx5090_420w.json) · [**`llms.txt`**](llms.txt)

---

## Quickstart

No model weights are required. Build and run all three verification binaries on an RTX 5090 (`sm_120a`, CUDA `13.x`):

```bash
# 1. Clone and build for consumer Blackwell sm_120a
git clone https://github.com/EncodexLabs/zerolattice_test_kernels && cd zerolattice_test_kernels
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a && cmake --build build -j

# 2. Run zero-weight synthetic parity and smoke tests (0.28 s on RTX 5090)
./build/test_kernels --synthetic

# 3. Run negative controls (verifies tests catch silent scale, mask, and rollback faults)
./build/negative_controls

# 4. Run isolated roofline microbenchmarks (>= 64 warmup iterations)
./build/kernel_profile_driver
```

Optional real-tensor reference parity and Nsight profiling:

```bash
# Bit-exact parity across 55 frozen reference blobs (incl. full40_T256 max_abs=0.0 & dsa_zl2_prefill_2560_idx)
./build/test_kernels --refs /path/to/zerolattice_m5.zlbin /path/to/m07_kernel_refs.bin

# Nsight Systems CUDA Graph trace & Nsight Compute roofline sweep
bash bench/scripts/run_nsys_graph.sh ./build/kernel_profile_driver /tmp/zl_kernels_nsys
bash bench/scripts/run_ncu_roofline.sh ./build/kernel_profile_driver
```

---

## Kernel & Target Inventory

Synced directly from [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice) (`v1.0.0`). `CMakeLists.txt` enforces strict consumer `sm_120a` invariants: `0` datacenter `tcgen05`/`TMEM` SASS instructions, no `--use_fast_math` (IEEE-exact FP32 Gated DeltaProduct recurrence), and no `PDL` (`griddepcontrol` regressed `-1.45%`, `G048`).

| File / Target | Role | Key `sm_120a` Implementation Detail |
| :--- | :--- | :--- |
| `kernels/zl_decode_dense.cu` | Norms, embeddings, `FP8`/`NVFP4` GEMVs, fused GDP/DSA QKV, Philox `min_p` sampler | `384`-thr register-resident `wide_read_norm_pair`; `WARPS=8` vectorized `uint4` loads (`G052`) |
| `kernels/zl_lm_shortlist.cu` | Lossless 2-stage Cauchy-Schwarz `lm_head` shortlist (`[262144, 3072]`) | `NVFP4_g16` + FP16 row error norms (`0.259 ms`, `1.83×` vs FP8 `0.4749 ms`, `KL_FP64 = 3.25e-12`) |
| `kernels/zl_decode_moe.cu` | `2.18 bpw` `gaussvq8z_256` 2-bit & `MXFP4` VIP MoE decode + L2 pinning | `mma.sync.aligned.m16n8k16` + `16 KB` pre-signed `bf16x2` SMEM LUT; bank-free `s_h[64][33]`; 2-stream overlap (`+15.2%` `B=1` / `+18.0%` `B=8`, `max_abs = 0.0`) |
| `kernels/zl_gdp_dsa_zl2.cu` | 1-tok GDP step, `ZL2` rotated sparse KV (`1,424 B/tok`), deterministic `fast_topk` | `MQA_SPLIT_K=32` (`G050`); FP16 `[k_min, k_max]` coarse box (`P_coarse=512`); `det=0.0` |
| `kernels/zl_spec_verify.cu` | Chain/tree speculative verify + exact GDP/DSA rollback | Non-mutating scratch + `23–112 µs` exact-`0.0` `conv`/`ssm`/`kv` replay |
| `kernels/zl_mtp_1bit.cu` | `1.125 bpw` RHT-128 `0.495 GiB` native `MTP-3` drafter | `3.54×` shrink vs `1.75 GiB` `MXFP4`; CUDA-graphed `hybrid_k4` & opt-in `dspark` |
| `kernels/zl_prefill.cu` | 2-stream `MoE \|\| (Mixer + Shared)` chunked prefill (`chunk=2048`) | `cp.async.cg` double-buffered MoE; `cublasLt` `SCALAR_32F` + fused BF16 epilogue (`G045` fix) |
| `test_kernels` (`tests/`) | CMake binary: `--synthetic` (`0.28 s`) & `--refs` (`55` blobs) | Verifies synthetic smoke & bit-exact real-tensor parity (`full40_T256` `max_abs = 0.0`) |
| `negative_controls` (`tests/`) | CMake binary: negative-control self-check | Confirms test assertions fail on `42×` scale, `-inf` mask, and wrong GDP rollback faults |
| `kernel_profile_driver` (`bench/`) | CMake binary: isolated roofline microbenchmark harness | `>= 64` warmup iterations; matches `bench/baselines/rtx5090_420w.json` |

---

## Verified RTX 5090 Microbenchmarks (`420.00 W` Stock)

Measured on `1× NVIDIA GeForce RTX 5090` (`170` SMs, `96 MiB` L2, `32 GB` GDDR7, `nvidia-open 620.70.10`, `CUDA 13.5.79`, factory-stock **`420.00 W`**, `mem=13,801 MHz`, `NO -lmc`; `1,564.9 GB/s` GDDR7 streaming ceiling, `1,510.54 GB/s` D2D copy). Baseline records live in [`bench/baselines/rtx5090_420w.json`](bench/baselines/rtx5090_420w.json).

### Isolated `kernel_profile_driver` Results

| Kernel | Latency | Throughput / Notes |
| :--- | ---: | :--- |
| **`wide_read_norm_pair` (`B=1`)** | **`0.0020 ms`** | Register-fused dual norm (`-28` launches/step) |
| **`lm_head_fp8_gemv` (`B=1`)** | **`0.4749 ms`** | `1,699.0 GB/s` (beaten by `0.259 ms` `NVFP4_g16` shortlist, `1.83×`) |
| **`nvfp4_gemv` (`9216×3072`, L2-warm)** | **`0.0084 ms`** | `1,898.2 GB/s` |
| **`fast_topk` (`B=8, N=16k`)** | **`0.0096 ms`** | Warp prefix-sum (`det = 0.0`) |

### Full-Model `420.00 W` Reference (95.2B `2.18 bpw`, `0%` Offload)

| Workload | Measured Speed | Notes |
| :--- | ---: | :--- |
| **Raw `B=1` Decode (`FP8` Graph)** | **`332.90 tok/s`** | `3.0039 ms/tok` (`320.43` engine); `1,152.0 GB/s` SL-adj (`73.6%` ceil / `76.3%` copy / `64.3%` nom; `82.6%` full-byte equiv.) |
| **Raw `B=8` Decode (`FP8` Graph)** | **`1,745.58 agg tok/s`** | Isolated 2-stream overlap: `+15.2%` `B=1` / `+18.0%` `B=8`, `max_abs = 0.000000` |
| **Prefill (`T=2048`)** | **`10,069.7 tok/s`** | `203.38 ms`; `32k FP8`: `8,669.2 tok/s`, `32k ZL2`: `8,441.7 tok/s` (`det_max_abs = 0.000000`) |
| **Concurrent `B=4 @ 16k` `FP8`** | **`882.01 agg tok/s`** | `4.5351 ms/step` (`MQA_SPLIT_K=32`, `G050`) |
| **Shared-`100k` `B=8` `ZL2` Graph** | **`1,512.05 agg tok/s`** | `5.2908 ms/step` |

---

## Negative Controls (`./build/negative_controls`)

`tests/negative_controls.cpp` injects three deliberate faults and asserts that the verification gates catch all three (`ALL_NEGATIVE_CONTROLS_CAUGHT`):

1. **`NC-1` — `42×` Quantization Scale Corruption (`rel_err = 41.06`):** Multiplies a dequantization scale by `42×` where cosine similarity stays `~1.0`, verifying that `rel_err` catches magnitude corruption that cosine-only checks miss.
2. **`NC-2` — `-inf` Masked Sampling Leak (`0/64` bad):** Masks invalid logits to `-inf` across `64` Philox draws and verifies masked tokens are never sampled.
3. **`NC-3` — Wrong Gated DeltaProduct Rollback Branch (`rel_err = 1.1697`):** Replays an incorrect draft branch through GDP recurrent state and verifies rollback checks catch state divergence immediately.

---

## For AI Agents

- **[`llms.txt`](llms.txt)** — Compact summary of `sm_120a` constraints, kernel inventory, verified `420.00 W` numbers, commands, and licenses.
- **[`bench/baselines/rtx5090_420w.json`](bench/baselines/rtx5090_420w.json)** — Machine-readable baseline (`schema: "zerolattice.kernel_baseline.v2"`) for automated regression diffing.
- **[`docs/KERNEL_DESIGN.md`](docs/KERNEL_DESIGN.md)** — Per-file `sm_120a` design notes and negative results (`G045–G053`).
- **[`CITATION.cff`](CITATION.cff)** — Structured citation metadata (`version: 1.0.0`, `arXiv:2612.47041`, `DOI: 10.5281/zenodo.25685994`).
- **Companion Repos:** Main C++20 engine at [`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice); ready-to-serve `2.18 bpw` 95.2B SafeTensors at [`EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw`](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw).

---

## License

| Path | License | Notes |
| :--- | :--- | :--- |
| **`kernels/`, `include/`, `src/`** | **`MITNC-1.0`** ([`LICENSE`](LICENSE)) | `Apache-2.0` commercial dual license via **`chafik.moucharaf@encodex.ai`** ([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)) |
| **`tests/`, `bench/`** | **Plain `Apache-2.0`** ([`tests/LICENSE`](tests/LICENSE) · [`bench/LICENSE`](bench/LICENSE)) | Test binaries, negative controls, roofline driver, Nsight scripts & JSON baselines |
| **`docs/`** | **`CC-BY-4.0`** | Kernel architecture notes & negative-result ledger |

*Prior art & upstream notice:* Built on **QuIP / QuIP# / QTIP** (RHT, Block-LDLQ, 8D vector codebooks). Tensor shapes match `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Ecosystem Open-Weight License, `2026 - Mistral`); no model weights are distributed in this repository.

---

## Citation

```bibtex
@article{moucharaf2026zerolattice,
  title         = {ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090},
  author        = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  journal       = {arXiv preprint arXiv:2612.47041},
  eprint        = {2612.47041},
  archivePrefix = {arXiv},
  year          = {2026},
  version       = {1.0.0},
  doi           = {10.5281/zenodo.25685994},
  url           = {https://arxiv.org/abs/2612.47041},
  note          = {Test kernel suite: https://github.com/EncodexLabs/zerolattice_test_kernels}
}
```
