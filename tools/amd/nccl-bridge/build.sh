#!/bin/bash
# build.sh: the bridge for the NVIDIA rank (CUDA: libnccl.so.2) or the AMD rank (HIP: librccl.so.1), and its tests.
# usage: build.sh cuda [sm_86[,sm_75,...]] | hip [gfx803[,gfx1030,...]]   (output in ./build-cuda or ./build-hip)
# CUDA needs nvcc, the Vulkan headers and libvulkan.so.1, libcuda; HIP needs hipcc and libhsa-runtime64 (ROCm).
set -euo pipefail
cd "$(dirname "$0")"
command -v nvcc >/dev/null || [ ! -x /usr/local/cuda/bin/nvcc ] || export PATH=/usr/local/cuda/bin:$PATH  # non-login shells
case "${1:-}" in
  cuda)
    # one card generation (sm_86) or several, comma-separated (sm_50,sm_61,sm_70,sm_75,sm_86: a card of each in one
    # machine; CUDA 13 builds sm_75 and up only, use CUDA 12.x for older cards)
    ARCH=${2:-sm_86}; O=build-cuda; mkdir -p $O
    GEN=(); for a in ${ARCH//,/ }; do GEN+=(-gencode "arch=compute_${a#sm_},code=${a}"); done
    nvcc -O2 -std=c++17 "${GEN[@]}" -fmad=false -Xcompiler -fPIC -shared -x cu xccl.cpp -o $O/libnccl.so.2 \
      -Xlinker -soname=libnccl.so.2 ${VULKAN_INC:+-I$VULKAN_INC} -l:libvulkan.so.1 -lcuda -ldl
    for t in xccl_test graph_test split_test abort_test group_test; do
      nvcc -O2 -std=c++17 "${GEN[@]}" -x cu tests/$t.cpp -o $O/$t -L$O -l:libnccl.so.2 -Xlinker -rpath='$ORIGIN'
    done ;;
  hip)
    ARCH=${2:-gfx803}; O=build-hip; mkdir -p $O   # one chip or several, comma-separated (gfx803,gfx1030)
    OFF=(); for a in ${ARCH//,/ }; do OFF+=(--offload-arch=$a); done
    hipcc "${OFF[@]}" -O2 -std=c++17 -ffp-contract=off -fPIC -shared -x hip xccl.cpp -o $O/librccl.so.1 \
      -Wl,-soname=librccl.so.1 -lhsa-runtime64 -ldl
    for t in xccl_test graph_test split_test abort_test group_test; do
      hipcc "${OFF[@]}" -O2 -std=c++17 -x hip tests/$t.cpp -o $O/$t -L$O -l:librccl.so.1 -Wl,-rpath,'$ORIGIN'
    done ;;
  *) echo "usage: $0 cuda [sm_XX] | hip [gfxXXX]"; exit 1 ;;
esac
ls -la $O
