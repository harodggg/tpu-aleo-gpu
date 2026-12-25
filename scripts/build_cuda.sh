#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# First version targets RTX 4090 (sm_89) only.
nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_89 -o libgpu_kernel.so cuda/gpu_kernel.cu
echo "built libgpu_kernel.so"
