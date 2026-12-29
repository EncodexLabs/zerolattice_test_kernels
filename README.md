# ZeroLattice Test Kernels (`sm_120a` CUDA/PTX)

| Metric | Value (RTX 5090, Factory Stock `420 W`) | Notes |
| --- | --- | --- |
| **Target Arch** | Consumer Blackwell **`sm_120a`** (`170` SMs, `96 MiB` L2) | Zero `tcgen05`/`TMEM`; IEEE-exact FP32; no `PDL` (`G048`) |
| **CI Test Mode** | `./build/test_kernels --synthetic` (`0.28 s`) | Zero model weights required + `negative_controls` (`dsa_zl2_prefill_2560_idx` in `--refs`) |
| **Prefill (`T=2048` / `32k`)** | **`10,069.7 tok/s`** / **`8,669.2 tok/s`** (`FP8`) · **`8,441.7`** (`ZL2`) | Post-hotfix (`53a841b`), `det_max_abs = 0.000000`, 2-stream `MoE \|\| Mixer` |
| **Raw `B=1` / `B=8` Decode** | **`332.90 tok/s`** (`82.6%` GDDR7) / **`1,745.58 agg`** | `2-stream` overlap (`+16.9%` B=1, `2.45×` B=8, `max_abs=0.0`) |
| **`B=4 @ 16k` / `B=8 @ 100k ZL2`** | **`882.01 agg`** / **`1,512.05 agg`** (GPU graph) | `MQA_SPLIT_K=32` (`G050`), coalesced 4-warp/half-warp indexers |
| **Lossless `lm_head` Shortlist** | **`0.259 ms`**, `KL = 3.25e-12` (FP64) | Exact Cauchy-Schwarz `NVFP4_g16` + FP16 error norm |
| **License Split** | `MITNC-1.0` + `COMMERCIAL_LICENSE.md` (`Apache-2.0` dual) | `tests/` & `bench/` plain **`Apache-2.0`** |

[![Kernels: MITNC-1.0](https://img.shields.io/badge/Kernels-MITNC--1.0-blue)](LICENSE)
[![Tests & Bench: Apache-2.0](https://img.shields.io/badge/tests%2F%20%26%20bench%2F-Apache--2.0-green)](tests/LICENSE)
[![Arch: Blackwell sm_120a](https://img.shields.io/badge/CUDA-sm__120a-76B900)](docs/KERNEL_DESIGN.md)

Standalone, zero-server-bloat verification, negative-control, and roofline suite for the consumer Blackwell `sm_120a` CUDA/PTX kernels powering **[`EncodexLabs/ZeroLattice`](https://github.com/EncodexLabs/ZeroLattice)** (`v2.0.0`). Synced directly from canonical `zerolattice_cpp/kernels/` via `scripts/sync_test_kernels_repo.sh`.

> Machine-readable summary: [`llms.txt`](llms.txt) · Deep dive: [`docs/KERNEL_DESIGN.md`](docs/KERNEL_DESIGN.md) · Paper & weights: [GitHub](https://github.com/EncodexLabs/ZeroLattice) · [Hugging Face](https://huggingface.co/EncodexLabs)

## Quick Build & Run (No Model Weights Required)

```bash
git clone https://github.com/EncodexLabs/zerolattice_test_kernels && cd zerolattice_test_kernels
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build build -j
./build/test_kernels --synthetic       # < 60 s parity & smoke suite (zero weights)
./build/negative_controls              # Proves gates catch 42x scale bugs, -inf masks & bad GDP replay
./build/kernel_profile_driver          # Isolated roofline latencies & GDDR7 GB/s
```

### Bit-Exact Real-Tensor Parity Mode

```bash
./build/test_kernels --refs /path/to/zerolattice_m5.zlbin /path/to/m07_kernel_refs.bin
```

### Nsight Systems / Nsight Compute Profiling

```bash
bash bench/scripts/run_nsys_graph.sh ./build/kernel_profile_driver /tmp/zl_kernels_nsys
bash bench/scripts/run_ncu_roofline.sh ./build/kernel_profile_driver
```

## Layout

- `kernels/` — `zl_cuda_common.cuh`, `zl_decode_dense.cu`, `zl_decode_moe.cu`, `zl_gdp_dsa_zl2.cu`, `zl_lm_shortlist.cu`, `zl_mtp_1bit.cu`, `zl_prefill.cu`, `zl_spec_verify.cu`
- `include/` — `zl_arena.h`, `zl_config.h`, `zl_kernels.h`, `zl_telemetry.h`
- `src/` — `prefill_workspace.cpp`, `telemetry.cpp`, `zlbin_loader.cpp`, `zl_runtime_helpers.cpp`
- `tests/` — `test_kernels.cpp` (`--synthetic` & `--refs`), `test_kernels_refs.cpp`, `negative_controls.cpp` (**plain `Apache-2.0`**)
- `bench/` — `kernel_profile_driver.cpp`, `scripts/run_nsys_graph.sh`, `scripts/run_ncu_roofline.sh`, `baselines/rtx5090_420w.json` (**plain `Apache-2.0`**)
- `docs/KERNEL_DESIGN.md` — `sm_120a` design notes & key negative results (`G045–G053`)

## Prior Art & Licensing

- Credits **QuIP / QuIP# / QTIP** for Randomized Hadamard Transforms, Block-LDLQ, and 8D vector codebooks. Target shapes correspond to `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Ecosystem Open-Weight License — modified MIT, attribution: `2026 - Mistral`); no weights are distributed here.
- **Core kernels (`kernels/`, `include/`, `src/`):** [`MIT No-Claude License (MITNC-1.0)`](LICENSE) — **`Apache-2.0` / commercial license on request** via `chafik.moucharaf@encodex.ai` ([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)).
- **`tests/` & `bench/`:** plain [`Apache-2.0`](tests/LICENSE).
