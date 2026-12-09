#!/bin/bash
# build.sh: the bridge for the NVIDIA rank (CUDA: libnccl.so.2) or the AMD rank (HIP: librccl.so.1), and its tests.
# usage: build.sh cuda [sm_86] | hip [gfx803]   (output in ./build-cuda or ./build-hip)
# CUDA needs nvcc, the Vulkan headers and libvulkan.so.1, libcuda; HIP needs hipcc and libhsa-runtime64 (ROCm).
set -euo pipefail
cd "$(dirname "$0")"
command -v nvcc >/dev/null || [ ! -x /usr/local/cuda/bin/nvcc ] || export PATH=/usr/local/cuda/bin:$PATH  # non-login shells
case "${1:-}" in
  cuda)
    ARCH=${2:-sm_86}; O=build-cuda; mkdir -p $O
    nvcc -O2 -std=c++17 -arch=$ARCH -fmad=false -Xcompiler -fPIC -shared -x cu xccl.cpp -o $O/libnccl.so.2 \
      -Xlinker -soname=libnccl.so.2 ${VULKAN_INC:+-I$VULKAN_INC} -l:libvulkan.so.1 -lcuda
    for t in xccl_test graph_test split_test abort_test; do
      nvcc -O2 -std=c++17 -arch=$ARCH -x cu tests/$t.cpp -o $O/$t -L$O -l:libnccl.so.2 -Xlinker -rpath='$ORIGIN'
    done ;;
  hip)
    ARCH=${2:-gfx803}; O=build-hip; mkdir -p $O
    hipcc --offload-arch=$ARCH -O2 -std=c++17 -ffp-contract=off -fPIC -shared -x hip xccl.cpp -o $O/librccl.so.1 \
      -Wl,-soname=librccl.so.1 -lhsa-runtime64
    for t in xccl_test graph_test split_test abort_test; do
      hipcc --offload-arch=$ARCH -O2 -std=c++17 -x hip tests/$t.cpp -o $O/$t -L$O -l:librccl.so.1 -Wl,-rpath,'$ORIGIN'
    done ;;
  *) echo "usage: $0 cuda [sm_XX] | hip [gfxXXX]"; exit 1 ;;
esac
ls -la $O
