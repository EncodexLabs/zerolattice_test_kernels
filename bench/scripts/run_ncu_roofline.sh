#!/usr/bin/env bash
set -euo pipefail
# Capture scoped Nsight Compute roofline metrics (requires sudo on Linux)
BIN="${1:-./build/kernel_profile_driver}"
KERNEL_REGEX="${2:-regex:fp8_gemv|nvfp4_gemv|wide_read_norm|fast_topk}"
NCU_BIN="$(command -v ncu || echo /usr/local/cuda/bin/ncu)"
sudo "${NCU_BIN}" --target-processes all -k "${KERNEL_REGEX}" --launch-skip 16 --launch-count 2 \
  --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct \
  "${BIN}"
