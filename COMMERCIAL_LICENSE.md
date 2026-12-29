# Commercial & Enterprise Licensing — ZeroLattice `sm_120a` Test Kernels

The core CUDA/PTX kernels (`kernels/`, `include/`, `src/`) in **`EncodexLabs/zerolattice_test_kernels`** are published under the **MIT No-Claude License (`MITNC-1.0`)** (see [`LICENSE`](LICENSE)).

Commercial and enterprise teams — including hardware vendors, cloud providers, and inference engine maintainers — may obtain an **`Apache-2.0`** or bespoke commercial license directly from Encodex:

- **Contact:** `chafik.moucharaf@encodex.ai`
- **Website:** `https://encodex.ai/zerolattice`
- **Authors:** Chafik Moucharaf, Ashish Gupta, Prayush Adhikari — Encodex Research

## Smart License Split

| Path | License | File |
| --- | --- | --- |
| Core CUDA/PTX kernels & headers (`kernels/`, `include/`, `src/`) | `MIT No-Claude License (MITNC-1.0)` (`Apache-2.0` on request) | [`LICENSE`](LICENSE) |
| Test harness & negative controls (`tests/`) | Plain `Apache-2.0` | [`tests/LICENSE`](tests/LICENSE) |
| Benchmark driver, scripts & golden baselines (`bench/`) | Plain `Apache-2.0` | [`bench/LICENSE`](bench/LICENSE) |

## Upstream Model Notice

Target tensor shapes and numerical references correspond to **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Ecosystem Open-Weight License — modified MIT, attribution: `2026 - Mistral`). No model weights are distributed in this repository.
