// peercopy_test: copies between two cards' cudaMalloc memory, every word checked, as PyTorch makes them: through
// VRAMShare's CUDA layer with stage 2 on (cudaMalloc = Vulkan memory mapped through CUDA's VMM) and without it.
//   1 cudaMemcpyPeerAsync (PyTorch's copy between cards without peer access), both directions
//   2 cudaMemcpyAsync, kind cudaMemcpyDefault and DeviceToDevice, without peer access
//   3 after cudaDeviceEnablePeerAccess both ways (where CUDA allows it): cudaMemcpyAsync DeviceToDevice (PyTorch's copy
//     with peer access), and a kernel on W reading E's memory by its address (peer access proper)
// usage: peercopy_test <E> <W> [MiB, default 64]
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void writeK(uint32_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}
__global__ void checkK(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* wrong) {
  unsigned long long w = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (p[i] != ((uint32_t)(i * 2654435761u) ^ seed)) w++;
  if (w) atomicAdd(wrong, w);
}
static unsigned long long check(int dev, const void* p, size_t bytes, uint32_t seed) {
  cudaSetDevice(dev);
  unsigned long long* w;
  if (cudaMalloc(&w, 8) != cudaSuccess) return ~0ull;
  cudaMemset(w, 0, 8);
  checkK<<<320, 512>>>((const uint32_t*)p, bytes / 4, seed, w);
  unsigned long long h = ~0ull;
  cudaError_t e = cudaMemcpy(&h, w, 8, cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) printf("    check kernel on %d: %s\n", dev, cudaGetErrorString(e));
  cudaFree(w);
  return h;
}
static void fill(int dev, void* p, size_t bytes, uint32_t seed) {
  cudaSetDevice(dev);
  writeK<<<320, 512>>>((uint32_t*)p, bytes / 4, seed);
  cudaDeviceSynchronize();
}
static int g_bad = 0;  // wrong or failed copies: the exit status (queue 375 g: it was 0 on wrong data)
static void report(const char* what, cudaError_t e, unsigned long long wrong, float ms, size_t bytes) {
  if (e != cudaSuccess || wrong) g_bad++;
  if (e != cudaSuccess) { printf("  %-62s FAILED: %s\n", what, cudaGetErrorString(e)); cudaGetLastError(); return; }
  printf("  %-62s %s (%llu wrong), %.2f GB/s\n", what, wrong ? "WRONG" : "ok", wrong, bytes / (ms * 1e6));
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <E> <W> [MiB]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int E = atoi(argv[1]), W = atoi(argv[2]);
  const size_t bytes = (argc > 3 ? strtoull(argv[3], nullptr, 0) : 64) << 20;
  void *pe = nullptr, *pw = nullptr;
  cudaSetDevice(E); cudaMalloc(&pe, bytes);
  cudaSetDevice(W); cudaMalloc(&pw, bytes);
  int can = 0;
  cudaDeviceCanAccessPeer(&can, W, E);
  printf("cards E %d, W %d, %zu MiB; peer access reported %d\n", E, W, bytes >> 20, can);
  cudaStream_t s;
  cudaEvent_t a, b;
  cudaSetDevice(W); cudaStreamCreate(&s); cudaEventCreate(&a); cudaEventCreate(&b);
  uint32_t seed = 0x1000;
  auto run = [&](const char* what, int from, void* src, int to, void* dst, int how) {
    fill(from, src, bytes, ++seed);
    fill(to, dst, bytes, 0xdead);
    cudaSetDevice(W);
    cudaEventRecord(a, s);
    cudaError_t e = how == 0 ? cudaMemcpyPeerAsync(dst, to, src, from, bytes, s)
                  : how == 1 ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s)
                             : cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s);
    cudaEventRecord(b, s);
    if (e == cudaSuccess) e = cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    report(what, e, e == cudaSuccess ? check(to, dst, bytes, seed) : 0, ms, bytes);
  };
  printf("without peer access:\n");
  run("cudaMemcpyPeerAsync E -> W", E, pe, W, pw, 0);
  run("cudaMemcpyPeerAsync W -> E", W, pw, E, pe, 0);
  run("cudaMemcpyAsync (default kind) E -> W", E, pe, W, pw, 1);
  run("cudaMemcpyAsync (DeviceToDevice) E -> W", E, pe, W, pw, 2);
  cudaSetDevice(W);
  cudaError_t e1 = cudaDeviceEnablePeerAccess(E, 0);
  cudaSetDevice(E);
  cudaError_t e2 = cudaDeviceEnablePeerAccess(W, 0);
  cudaGetLastError();
  printf("with cudaDeviceEnablePeerAccess (W to E: %s, E to W: %s):\n", cudaGetErrorString(e1), cudaGetErrorString(e2));
  run("cudaMemcpyAsync (DeviceToDevice) E -> W", E, pe, W, pw, 2);
  run("cudaMemcpyAsync (DeviceToDevice) W -> E", W, pw, E, pe, 2);
  run("cudaMemcpyPeerAsync E -> W", E, pe, W, pw, 0);
  if (e1 != cudaSuccess) {
    printf("  %-62s skipped (no peer access)\n", "kernel on W reads E's memory by its address");
    printf("RESULT %d wrong or failed\n", g_bad);
    return g_bad ? 1 : 0;
  }
  fill(E, pe, bytes, ++seed);
  unsigned long long w = check(W, pe, bytes, seed);
  printf("  %-62s %s\n", "kernel on W reads E's memory by its address", w == 0 ? "ok" : w == ~0ull ? "FAILED" : "WRONG");
  if (w) g_bad++;
  printf("RESULT %d wrong or failed\n", g_bad);
  return g_bad ? 1 : 0;
}
