#!/usr/bin/env bash
set -euo pipefail
# Capture CUDA Graph node timeline for ZeroLattice sm_120a kernels
BIN="${1:-./build/kernel_profile_driver}"
OUT="${2:-/tmp/zl_kernels_nsys}"
nsys profile --cuda-graph-trace=node --stats=true -o "${OUT}" --force-overwrite=true "${BIN}"
echo "Saved Nsight Systems report to ${OUT}.nsys-rep"
