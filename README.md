# ZeroLattice Test Kernels — Consumer Blackwell `sm_120a` CUDA/PTX

*"Benchmark 95B Hybrid MoE Kernels on RTX 5090 in 0.28 Seconds — Zero Model Weights Required."*

[![Kernels: MITNC-1.0](https://img.shields.io/badge/Kernels-MITNC--1.0-blue)](LICENSE)
[![Tests & Bench: Apache-2.0](https://img.shields.io/badge/Tests%20%26%20Bench-Apache--2.0-green)](tests/LICENSE)
[![CUDA: sm_120a](https://img.shields.io/badge/CUDA-sm__120a-76B900)](docs/KERNEL_DESIGN.md)
[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-orange)](https://github.com/EncodexLabs/ZeroLattice/releases/tag/v1.0.0)
[![arXiv:2612.23892](https://img.shields.io/badge/arXiv-2612.23892-b31b1b.svg)](https://arxiv.org/abs/2612.23892)

**[Main Engine: `EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** · **[arXiv:2612.23892](https://arxiv.org/abs/2612.23892)** · **[13-Page Paper PDF](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf)** · **[Weights on Hugging Face](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw)** · **[`llms.txt`](llms.txt)** · **[Kernel Design](docs/KERNEL_DESIGN.md)** · **[Golden Baseline JSON](bench/baselines/rtx5090_420w.json)**

Standalone, zero-server-bloat verification, adversarial negative-control, and Nsight roofline suite for the consumer **Blackwell `sm_120a` CUDA/PTX kernels** powering **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** (`v1.0.0`) — running a 95B Hybrid MoE (`gaussvq8z_256` 2-bit / `NVFP4` / `FP8`, Gated DeltaProduct + rotated `ZL2` KV cache) on a single **NVIDIA GeForce RTX 5090** (`170` SMs, `96 MiB` L2, factory stock `420 W`, zero `-lmc`). Synced directly from canonical `zerolattice_cpp/kernels/` via `scripts/sync_test_kernels_repo.sh`.

## Verified RTX 5090 Kernel & Roofline Numbers (`420 W` Factory Stock)

All numbers below are measured on **NVIDIA GeForce RTX 5090 (`sm_120a`)**, `nvidia-open 620.70.10`, CUDA `13.5.79`, factory stock `420 W` (`mem=13801 MHz`, no `-lmc`), `1,564.9 GB/s` GDDR7 spec (`1,510.54 GB/s` measured copy).

| Metric | Verified Value (RTX 5090, Stock `420 W`) | Technical Notes |
| --- | --- | --- |
| **Target Arch** | Consumer Blackwell **`sm_120a`** (`170` SMs, `96 MiB` L2) | Zero `tcgen05`/`TMEM` SASS hits; IEEE-exact FP32 (no `--use_fast_math`) |
| **Raw `B=1` / `B=8` Decode** | **`332.90 tok/s`** graph (`320.43` engine) / **`1,745.58 agg`** (`B=8`) | **`73.6%` shortlist-adjusted** (`1,152.0 GB/s` vs `1,564.9 GB/s` ceiling, `76.3%` copy, `64.3%` nominal); `82.6%` unshortlisted-byte equiv. |
| **2-Stream Overlap** | **`+15.2%` `B=1` / `+18.0%` `B=8`**, `max_abs = 0.000000` | Isolated all-else-fixed control (bundled `2.68×` jump w/ Tensor Core `mma.m16n8k16` + 16 KB pre-signed `bf16x2` SMEM LUT; `PDL` killed `-1.45%`, `G048`) |
| **Prefill (`T=2048` / `32k`)** | **`10,069.7 tok/s`** / **`8,669.2 tok/s`** (`FP8`) · **`8,441.7 tok/s`** (`ZL2`) | Post-hotfix `53a841b`, `det_max_abs = 0.000000`, 2-stream `MoE \|\| (Mixer + Shared)` |
| **`B=4 @ 16k` / `B=8 @ 100k ZL2`** | **`882.01 agg`** (`4.5351 ms`) / **`1,512.05 agg`** (`5.2908 ms`, GPU graph) | `MQA_SPLIT_K=32` (`G050`), coalesced 4-warp FP8 / half-warp `ZL2` indexers |
| **Cauchy-Schwarz `lm_head` Shortlist** | **`0.259 ms`** (`1.83×` vs FP8 `0.475 ms`), **`KL_FP64 = 3.25e-12`** | Exact `NVFP4_g16` + FP16 row error norm; persistent 340-CTA / shared-`B>=4` fallback |
| **CI Test Mode** | **`./build/test_kernels --synthetic` (`0.28 s`)** | Zero weights required + `negative_controls` (`dsa_zl2_prefill_2560_idx` in `--refs`, `55` blobs) |
| **License Split** | `MITNC-1.0` + `Apache-2.0` dual (`chafik.moucharaf@encodex.ai`) | `tests/` & `bench/` plain **`Apache-2.0`** |

## Why Engineers Star This Repo

- **Zero-weight CI in `0.28 s`:** Compile, verify, and smoke-test production `sm_120a` MoE, `NVFP4`, `FP8`, Gated DeltaProduct, and `ZL2` rotated KV kernels in under a third of a second — no model download, no HTTP server, no bloat.
- **Adversarial negative controls built in:** `negative_controls` proves the test suite actually catches silent killers: `42×` quantization scale corruption (`rel_err = 41.06`, where cosine similarity stays `~1.0`), `-inf` masked sampling leaks (`0/64` bad), and wrong Gated DeltaProduct rollback branches (`rel_err = 1.1697`).
- **Real consumer Blackwell engineering + honest negative results:** Strict `sm_120a` PTX (`mma.sync.aligned.m16n8k16`, `cp.async.cg`, bank-free SMEM LUTs, zero `tcgen05`/`TMEM`) alongside documented dead ends (`G045–G053`): why `PDL` (`-1.45%`), uniform `MQA_SPLIT_K=64`, and 3-wide MLP prefetch all *lost*.
- **Canonical `v1.0.0` sync with `Apache-2.0` harnesses:** Mirrors `zerolattice_cpp/kernels/` directly while licensing the entire `tests/` and `bench/` toolchain — including Nsight scripts and pinned `420 W` JSON baselines — under plain `Apache-2.0`.

## Quick Build & Run (No Model Weights Required)

```bash
git clone https://github.com/EncodexLabs/zerolattice_test_kernels && cd zerolattice_test_kernels
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build -j

# 1. Zero-weight parity & smoke suite (0.28 s on RTX 5090)
./build/test_kernels --synthetic

# 2. Prove verification gates catch 42x scale bugs, -inf masks & bad GDP replay
./build/negative_controls

# 3. Isolated roofline latencies & GDDR7 GB/s (>= 64 warmup iterations)
./build/kernel_profile_driver
```

### Bit-Exact Real-Tensor Parity Mode

```bash
# Verifies 55 frozen reference blobs including dsa_zl2_prefill_2560_idx
./build/test_kernels --refs /path/to/zerolattice_m5.zlbin /path/to/m07_kernel_refs.bin
```

### Nsight Systems / Nsight Compute Profiling

```bash
bash bench/scripts/run_nsys_graph.sh ./build/kernel_profile_driver /tmp/zl_kernels_nsys
bash bench/scripts/run_ncu_roofline.sh ./build/kernel_profile_driver
```

## Repo Layout

| Path | License | Contents |
| --- | --- | --- |
| `kernels/` | `MITNC-1.0` | `zl_cuda_common.cuh`, `zl_decode_dense.cu`, `zl_decode_moe.cu`, `zl_gdp_dsa_zl2.cu`, `zl_lm_shortlist.cu`, `zl_mtp_1bit.cu`, `zl_prefill.cu`, `zl_spec_verify.cu` |
| `include/` | `MITNC-1.0` | `zl_arena.h`, `zl_config.h`, `zl_kernels.h`, `zl_telemetry.h` |
| `src/` | `MITNC-1.0` | `prefill_workspace.cpp`, `telemetry.cpp`, `zlbin_loader.cpp`, `zl_runtime_helpers.cpp` |
| `tests/` | **`Apache-2.0`** | `test_kernels.cpp` (`--synthetic` & `--refs`), `test_kernels_refs.cpp`, `negative_controls.cpp`, `LICENSE` |
| `bench/` | **`Apache-2.0`** | `kernel_profile_driver.cpp`, `scripts/run_nsys_graph.sh`, `scripts/run_ncu_roofline.sh`, `baselines/rtx5090_420w.json`, `LICENSE` |
| `docs/` | Docs | [`KERNEL_DESIGN.md`](docs/KERNEL_DESIGN.md) — `sm_120a` kernel architecture & negative results (`G045–G053`) |
| `.github/` | CI | `workflows/ci.yml` — automated build & smoke checks |
| Root | Metadata | `CMakeLists.txt`, `llms.txt`, `CITATION.cff`, `LICENSE`, `COMMERCIAL_LICENSE.md` |

## Built for Discovery: SEO & AI-Agent Ready

Whether you are an engineer exploring consumer Blackwell MoE quantization (`sm_120a`, RTX 5090 CUDA/PTX, `NVFP4`, `FP8`, `gaussvq8z_256`, rotated `ZL2` KV cache, Gated DeltaProduct, Cauchy-Schwarz `lm_head` shortlist) or an autonomous coding agent indexing verified roofline data, start here:

| Resource | Format | Purpose |
| --- | --- | --- |
| [`llms.txt`](llms.txt) | Plain text / Markdown | Agent-ready summary of silicon constraints, kernel roster, verified metrics & URLs |
| [`bench/baselines/rtx5090_420w.json`](bench/baselines/rtx5090_420w.json) | JSON | Machine-readable factory-stock `420 W` RTX 5090 golden baseline & verification results |
| [`docs/KERNEL_DESIGN.md`](docs/KERNEL_DESIGN.md) | Markdown | Architectural invariants, per-file `sm_120a` design choices & negative results (`G045–G053`) |
| [`CITATION.cff`](CITATION.cff) | CFF 1.2.0 | Structured software citation metadata (`version: 1.0.0`) |
| [`arXiv:2612.23892`](https://arxiv.org/abs/2612.23892) / [`ZeroLattice_Paper.pdf`](https://github.com/EncodexLabs/ZeroLattice/blob/main/paper/ZeroLattice_Paper.pdf) | Paper (`13` pages) | Full systems paper · LaTeX source bundle: [`arxiv_zerolattice.tar.gz`](https://github.com/EncodexLabs/ZeroLattice/tree/main/paper) |
| [Hugging Face Weights](https://huggingface.co/EncodexLabs/NemoChonk-Nano-95B-A7B-Preview-ZeroLattice-2.18bpw) | Safetensors / `.zlbin` | `NemoChonk-Nano-95B-A7B-Preview` `2.18 bpw` ZeroLattice artifact |

## Prior Art & Licensing

- **Prior art:** Credits **QuIP / QuIP# / QTIP** for Randomized Hadamard Transforms, Block-LDLQ, and 8D vector codebooks. Target shapes correspond to `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Ecosystem Open-Weight License — modified MIT, attribution: `2026 - Mistral`); **no model weights are distributed in this repository**.
- **Core kernels (`kernels/`, `include/`, `src/`):** [`MIT No-Claude License (MITNC-1.0)`](LICENSE) — **`Apache-2.0` / commercial dual license** available on request via `chafik.moucharaf@encodex.ai` ([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)).
- **Verification & benchmarking (`tests/`, `bench/`):** plain [`Apache-2.0`](tests/LICENSE) (see also [`bench/LICENSE`](bench/LICENSE)).

## Citation

If you use these Blackwell `sm_120a` kernels, negative controls, or RTX 5090 roofline harnesses in your work, please cite ZeroLattice (`v1.0.0`):

```bibtex
@article{moucharaf2026zerolattice,
  title         = {ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090},
  author        = {Moucharaf, Chafik and Gupta, Ashish and Adhikari, Prayush},
  journal       = {arXiv preprint arXiv:2612.23892},
  eprint        = {2612.23892},
  archivePrefix = {arXiv},
  year          = {2026},
  version       = {1.0.0},
  doi           = {10.5281/zenodo.25685996},
  url           = {https://arxiv.org/abs/2612.23892},
  note          = {Test kernel suite: https://github.com/EncodexLabs/zerolattice_test_kernels}
}
```
