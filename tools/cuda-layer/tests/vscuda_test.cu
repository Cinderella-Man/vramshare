// vscuda_test: VRAMShare's CUDA layer, the calls NCCL's P2P transport makes, checked word by word (run with the layer's
// lib first in LD_LIBRARY_PATH and VRAMSHARE_CUDA=2 on a machine that has CUDA P2P, or =1 where it has none).
//   1 cuDeviceCanAccessPeer / cuDeviceGetP2PAttribute as reported
//   2 cuMemCreate on E with a POSIX fd handle type (NCCL's buffers), mapped on E, E writes pattern A
//   3 one process, as NCCL with several cards per process: E's handle mapped at a new address, access for W
//     (the layer remaps it through VRAMShare); W checks A, writes B; E checks B
//   4 two processes' way: export (the layer gives its dma-buf), import on W (VRAMShare's import), map, W writes C,
//     E checks C
//   then everything released; rounds repeated, open file descriptors counted before and after
// usage: vscuda_test <E> <W> [MiB, default 64] [rounds, default 20]
#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorName(r_, &s_); \
  printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, s_ ? s_ : "?"); exit(1); } } while (0)

__global__ void writeK(uint32_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)(i * 2654435761u) ^ seed;
  __threadfence_system();
}
__global__ void checkK(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* wrong) {
  unsigned long long w = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (p[i] != ((uint32_t)(i * 2654435761u) ^ seed)) w++;
  if (w) atomicAdd(wrong, w);
}

static int open_fds() {
  int n = 0;
  if (DIR* d = opendir("/proc/self/fd")) { while (readdir(d)) n++; closedir(d); }
  return n - 2;
}
static unsigned long long check_on(int dev, CUdeviceptr p, size_t bytes, uint32_t seed) {
  cudaSetDevice(dev);
  unsigned long long* w; cudaMalloc(&w, 8); cudaMemset(w, 0, 8);
  checkK<<<320, 512>>>((const uint32_t*)p, bytes / 4, seed, w);
  unsigned long long h = ~0ull;
  if (cudaMemcpy(&h, w, 8, cudaMemcpyDeviceToHost) != cudaSuccess) printf("  kernel on %d failed: %s\n", dev, cudaGetErrorString(cudaGetLastError()));
  cudaFree(w);
  return h;
}
static void write_on(int dev, CUdeviceptr p, size_t bytes, uint32_t seed) {
  cudaSetDevice(dev);
  writeK<<<320, 512>>>((uint32_t*)p, bytes / 4, seed);
  if (cudaDeviceSynchronize() != cudaSuccess) printf("  write kernel on %d failed: %s\n", dev, cudaGetErrorString(cudaGetLastError()));
}
static CUdeviceptr reserve_map(CUmemGenericAllocationHandle h, size_t bytes, int dev) {
  CUdeviceptr va = 0;
  CK(cuMemAddressReserve(&va, bytes, 2u << 20, 0, 0));
  CK(cuMemMap(va, bytes, 0, h, 0));
  CUmemAccessDesc ad; memset(&ad, 0, sizeof ad);
  ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE; ad.location.id = dev; ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CK(cuMemSetAccess(va, bytes, &ad, 1));
  return va;
}
static void unmap_free(CUdeviceptr va, size_t bytes) { CK(cuMemUnmap(va, bytes)); CK(cuMemAddressFree(va, bytes)); }

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <E> <W> [MiB] [rounds]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int E = atoi(argv[1]), W = atoi(argv[2]);
  const size_t bytes = (argc > 3 ? strtoull(argv[3], nullptr, 0) : 64) << 20;
  const int rounds = argc > 4 ? atoi(argv[4]) : 20;
  cudaSetDevice(E); cudaFree(0); cudaSetDevice(W); cudaFree(0);
  int can = -1, acc = -1, atom = -1;
  CK(cuDeviceCanAccessPeer(&can, W, E));
  CK(cuDeviceGetP2PAttribute(&acc, CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED, W, E));
  CK(cuDeviceGetP2PAttribute(&atom, CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED, W, E));
  int rcan = -1; cudaDeviceCanAccessPeer(&rcan, W, E);
  printf("1 peer access %d -> %d: driver %d, runtime %d, access attribute %d, native atomics %d\n", W, E, can, rcan, acc, atom);
  int fd0 = -1;
  unsigned long long bad = 0;
  for (int k = 0; k < rounds; k++) {
    cudaSetDevice(E);
    CUmemAllocationProp prop; memset(&prop, 0, sizeof prop);
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id = E;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t gran = 0;
    CK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUmemGenericAllocationHandle hE = 0;
    CK(cuMemCreate(&hE, bytes, &prop, 0));
    CUmemAllocationProp got; memset(&got, 0, sizeof got);
    CK(cuMemGetAllocationPropertiesFromHandle(&got, hE));
    CUdeviceptr vE = reserve_map(hE, bytes, E);
    write_on(E, vE, bytes, 0xA0000000u + k);
    unsigned long long w2 = check_on(E, vE, bytes, 0xA0000000u + k);
    // 3: same process, E's handle at a new address with access for W
    cudaSetDevice(W);
    CUdeviceptr vP = reserve_map(hE, bytes, W);
    unsigned long long w3a = check_on(W, vP, bytes, 0xA0000000u + k);
    write_on(W, vP, bytes, 0xB0000000u + k);
    unsigned long long w3b = check_on(E, vE, bytes, 0xB0000000u + k);
    // 4: export, import on W
    int fd = -1;
    cudaSetDevice(E);
    CK(cuMemExportToShareableHandle(&fd, hE, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
    cudaSetDevice(W);
    CUmemGenericAllocationHandle hW = 0;
    CK(cuMemImportFromShareableHandle(&hW, (void*)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    close(fd);
    CUmemAllocationProp gw; memset(&gw, 0, sizeof gw);
    CK(cuMemGetAllocationPropertiesFromHandle(&gw, hW));
    CUdeviceptr vW = reserve_map(hW, bytes, W);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    writeK<<<320, 512>>>((uint32_t*)vW, bytes / 4, 0xC0000000u + k);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    unsigned long long w4 = check_on(E, vE, bytes, 0xC0000000u + k);
    if (k == 0 || k == rounds - 1)
      printf("round %d: 2 E's handle: location type %d id %d, handle types 0x%x; wrong %llu | 3 W reads %llu wrong, E reads W's "
             "writes %llu wrong | 4 import on W: location type %d, W writes %.2f GB/s, E reads %llu wrong\n", k + 1,
             (int)got.location.type, got.location.id, (unsigned)got.requestedHandleTypes, w2, w3a, w3b,
             (int)gw.location.type, bytes / (ms * 1e6), w4);
    bad += w2 + w3a + w3b + w4;
    cudaSetDevice(W);
    unmap_free(vW, bytes); CK(cuMemRelease(hW));
    unmap_free(vP, bytes);
    cudaSetDevice(E);
    unmap_free(vE, bytes); CK(cuMemRelease(hE));
    cudaEventDestroy(a); cudaEventDestroy(b);
    if (k == 0) fd0 = open_fds();
  }
  printf("RESULT %d rounds of %zu MiB: %llu wrong words; open fds after round 1 %d, at the end %d\n", rounds, bytes >> 20,
         bad, fd0, open_fds());
  return bad ? 1 : 0;
}
