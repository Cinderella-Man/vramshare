#!/bin/bash
# Builds VRAMShare's CUDA layer as a stand-in libcuda.so.1 in ./lib, and the NVML stand-in libnvidia-ml.so.1 next to it.
# Needs g++, CUDA's headers (CUDA=, default /usr/local/cuda), Vulkan's headers (VKINC=, default /usr/include: Ubuntu's
# libvulkan-dev) and NVIDIA's driver installed (its libcuda.so.1 and libnvidia-ml.so.1 are what the stand-ins pass on to).
set -eu
cd "$(dirname "$0")"
REAL=${VRAMSHARE_CUDA_REAL:-/usr/lib/x86_64-linux-gnu/libcuda.so.1}
CUDA=${CUDA:-/usr/local/cuda}
VKINC=${VKINC:-/usr/include}
bash gen_stubs.sh "$(readlink -f $REAL)" > stubs.S
mkdir -p lib
# Only the API's names are exported, as NVIDIA's libraries export only cu* / nvml* functions: the C++ standard
# library's templates are default-visibility and would otherwise be exported and bound across libraries
echo '{ global: cu*; local: *; };' > lib/cuda.map
echo '{ global: nvml*; local: *; };' > lib/nvml.map
# the driver library it is built for, by file name (libcuda.so.<version>): the layer says so when it runs on another
g++ -std=c++17 -O2 -g -fPIC -shared -fvisibility=hidden -DVS_BUILT_FOR="\"$(basename "$(readlink -f "$REAL")")\"" \
  -o lib/libcuda.so.1 vscuda.cpp stubs.S \
  -I$CUDA/include -I$VKINC -Wl,-soname,libcuda.so.1 -Wl,--version-script=lib/cuda.map -Wl,--no-undefined -ldl -l:libvulkan.so.1 -lpthread
ln -sf libcuda.so.1 lib/libcuda.so
echo "built lib/libcuda.so.1: $(nm -D --defined-only lib/libcuda.so.1 | grep -c ' T ') functions exported, $(nm -D --defined-only lib/libcuda.so.1 | grep -v -c ' T ') other symbols"
# the NVML stand-in
REALML=${VRAMSHARE_NVML_REAL:-/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1}
OWN="nvmlDeviceGetP2PStatus" bash gen_stubs.sh "$(readlink -f $REALML)" > stubs_nvml.S
g++ -std=c++17 -O2 -g -fPIC -shared -fvisibility=hidden -o lib/libnvidia-ml.so.1 vsnvml.cpp stubs_nvml.S \
  -I$CUDA/include -Wl,-soname,libnvidia-ml.so.1 -Wl,--version-script=lib/nvml.map -Wl,--no-undefined -ldl
ln -sf libnvidia-ml.so.1 lib/libnvidia-ml.so
echo "built lib/libnvidia-ml.so.1: $(nm -D --defined-only lib/libnvidia-ml.so.1 | grep -c ' T ') functions exported, $(nm -D --defined-only lib/libnvidia-ml.so.1 | grep -v -c ' T ') other symbols"
