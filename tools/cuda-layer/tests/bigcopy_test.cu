// bigcopy_test: large copies on one card by kind of memory (the RTX 2060's Vulkan memory slow above 64 MiB).
// cudaMalloc memory (with VRAMShare's CUDA layer and stage 2 on: Vulkan memory through CUDA's VMM, of the type the layer
// prefers, VRAMSHARE_CUDA_VK_HOSTVISIBLE) against NVIDIA's own VMM memory (cuMemCreate + map, no shareable handle: never
// the layer's). Per size: a copy kernel (float4, grid-stride) and cudaMemcpyAsync card->card, 20 each after 3 warm-ups,
// GB/s counted as bytes read + bytes written; the destination checked once.
// usage: bigcopy_test <card> <MiB> [MiB ...]
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void copyK(const float4* s, float4* d, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = s[i];
}
__global__ void fillK(float4* p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = make_float4((float)i, (float)(i + 1), (float)(i + 2), (float)(i + 3));
}
__global__ void checkK(const float4* p, size_t n, unsigned long long* w) {
  unsigned long long b = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    b += p[i].x != (float)i || p[i].w != (float)(i + 3);
  if (b) atomicAdd(w, b);
}

static void* vmm(int dev, size_t bytes) {
  CUmemAllocationProp p;
  memset(&p, 0, sizeof p);
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = dev;
  CUmemGenericAllocationHandle h;
  CUdeviceptr v = 0;
  if (cuMemCreate(&h, bytes, &p, 0) != CUDA_SUCCESS || cuMemAddressReserve(&v, bytes, 0, 0, 0) != CUDA_SUCCESS ||
      cuMemMap(v, bytes, 0, h, 0) != CUDA_SUCCESS) return nullptr;
  CUmemAccessDesc ad;
  memset(&ad, 0, sizeof ad);
  ad.location = p.location; ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  cuMemSetAccess(v, bytes, &ad, 1);
  return (void*)v;
}

static void vmm_free(void* v, size_t bytes) {
  if (!v) return;
  CUmemGenericAllocationHandle h;
  if (cuMemRetainAllocationHandle(&h, v) == CUDA_SUCCESS) { cuMemRelease(h); cuMemUnmap((CUdeviceptr)v, bytes); cuMemRelease(h); }
  cuMemAddressFree((CUdeviceptr)v, bytes);
}

static int g_bad = 0;  // copies with wrong words or an error: the exit status (queue 375 g: it was 0 on wrong data)
static void run(const char* kind, void* a, void* b, size_t bytes, cudaStream_t s) {
  if (!a || !b) { printf("  %-22s allocation failed\n", kind); return; }
  const size_t n = bytes / 16;
  fillK<<<1024, 256, 0, s>>>((float4*)a, n);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  float ms[2];
  for (int how = 0; how < 2; how++) {
    for (int i = 0; i < 23; i++) {
      if (i == 3) cudaEventRecord(e0, s);
      if (how) cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice, s);
      else copyK<<<1024, 256, 0, s>>>((const float4*)a, (float4*)b, n);
    }
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms[how], e0, e1);
  }
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  unsigned long long* w;
  unsigned long long hw = ~0ull;
  cudaMalloc(&w, 8); cudaMemsetAsync(w, 0, 8, s);
  checkK<<<1024, 256, 0, s>>>((const float4*)b, n, w);
  cudaMemcpyAsync(&hw, w, 8, cudaMemcpyDeviceToHost, s);
  cudaError_t e = cudaStreamSynchronize(s);
  cudaFree(w);
  if (hw || e) g_bad++;
  printf("  %-22s kernel %7.1f GB/s, cudaMemcpy %7.1f GB/s, %llu wrong%s%s\n", kind, 2.0 * bytes * 20 / (ms[0] * 1e6),
         2.0 * bytes * 20 / (ms[1] * 1e6), hw, e ? ": " : "", e ? cudaGetErrorString(e) : "");
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <card> <MiB> [MiB ...]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int dev = atoi(argv[1]);
  cudaSetDevice(dev); cudaFree(0);
  cudaStream_t s;
  cudaStreamCreate(&s);
  cudaDeviceProp pr;
  cudaGetDeviceProperties(&pr, dev);
  printf("card %d (%s): copies on the card, GB/s = bytes read + written\n", dev, pr.name);
  for (int k = 2; k < argc; k++) {
    const size_t bytes = strtoull(argv[k], nullptr, 0) << 20;
    printf("%s MiB:\n", argv[k]);
    void *a = nullptr, *b = nullptr;
    if (cudaMalloc(&a, bytes) != cudaSuccess || cudaMalloc(&b, bytes) != cudaSuccess) { cudaGetLastError(); a = b = nullptr; }
    run("cudaMalloc memory", a, b, bytes, s);
    if (a) cudaFree(a);
    if (b) cudaFree(b);
    void* va = vmm(dev, bytes);
    void* vb = vmm(dev, bytes);
    run("NVIDIA's VMM memory", va, vb, bytes, s);
    vmm_free(va, bytes);
    vmm_free(vb, bytes);
  }
  printf("RESULT %d copies wrong or failed\n", g_bad);
  return g_bad ? 1 : 0;
}
