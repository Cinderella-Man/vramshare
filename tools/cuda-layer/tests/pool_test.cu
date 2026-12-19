// pool_test: unified memory and stream-ordered pools (cudaMallocAsync) between two cards, every word
// checked: what works, and how fast, without the layer and through it.
//   managed: cudaMallocManaged, E writes, W reads and writes, E checks; then cudaMemPrefetchAsync to W and W reads
//   pools: cudaMallocAsync on E and W; between them a plain cudaMemcpyAsync and cudaMemcpyPeerAsync; a pool buffer into a
//          cudaMalloc buffer on the other card; cudaMemPoolSetAccess of E's pool for W; a kernel on W reading E's pool
//          memory after it (only if allowed)
// usage: pool_test <E> <W> [MiB, default 64]
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

__global__ void fill(uint32_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = (uint32_t)i * 2654435761u ^ s;
}
__global__ void check(const uint32_t* p, size_t n, uint32_t s, unsigned long long* w) {
  unsigned long long b = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b += p[i] != ((uint32_t)i * 2654435761u ^ s);
  if (b) atomicAdd(w, b);
}
static unsigned long long verify(int dev, const void* p, size_t bytes, uint32_t s, double* ms) {
  cudaSetDevice(dev);
  unsigned long long* w; cudaMalloc(&w, 8); cudaMemset(w, 0, 8); cudaDeviceSynchronize();
  auto t = std::chrono::steady_clock::now();
  check<<<320, 512>>>((const uint32_t*)p, bytes / 4, s, w);
  unsigned long long h = ~0ull;
  cudaError_t e = cudaMemcpy(&h, w, 8, cudaMemcpyDeviceToHost);
  if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  if (e != cudaSuccess) { printf("    check on %d: %s\n", dev, cudaGetErrorString(e)); cudaGetLastError(); h = ~0ull; }
  cudaFree(w);
  return h;
}
static int g_bad = 0;  // wrong or failed results: the exit status (queue 375 g: it was 0 on wrong data)
static const char* res(unsigned long long w) {
  if (w) g_bad++;
  return w == 0 ? "right" : w == ~0ull ? "FAILED" : "WRONG";
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <E> <W> [MiB]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int E = atoi(argv[1]), W = atoi(argv[2]);
  const size_t bytes = (argc > 3 ? strtoull(argv[3], nullptr, 0) : 64) << 20, n = bytes / 4;
  int can = 0; cudaDeviceCanAccessPeer(&can, W, E);
  int cma = 0; cudaDeviceGetAttribute(&cma, cudaDevAttrConcurrentManagedAccess, W);
  printf("cards E %d, W %d, %zu MiB; peer access %d, concurrent managed access %d\n", E, W, bytes >> 20, can, cma);
  // managed memory
  {
    uint32_t* m = nullptr;
    cudaError_t e = cudaMallocManaged(&m, bytes);
    if (e != cudaSuccess) printf("managed: cudaMallocManaged %s\n", cudaGetErrorString(e));
    else {
      double ms1 = 0, ms2 = 0, ms3 = 0;
      cudaSetDevice(E); fill<<<320, 512>>>(m, n, 0x11); cudaDeviceSynchronize();
      unsigned long long w1 = verify(W, m, bytes, 0x11, &ms1);
      cudaSetDevice(W); fill<<<320, 512>>>(m, n, 0x22); cudaDeviceSynchronize();
      unsigned long long w2 = verify(E, m, bytes, 0x22, &ms2);
      cudaStream_t s; cudaSetDevice(W); cudaStreamCreate(&s);
#if CUDART_VERSION >= 13000
      cudaError_t pe = cudaMemPrefetchAsync(m, bytes, cudaMemLocation{cudaMemLocationTypeDevice, W}, 0, s);
#else
      cudaError_t pe = cudaMemPrefetchAsync(m, bytes, W, s);  // CUDA 12: a device number
#endif
      cudaStreamSynchronize(s);
      unsigned long long w3 = verify(W, m, bytes, 0x22, &ms3);
      printf("managed: E writes, W reads %s (%.1f ms); W writes, E reads %s (%.1f ms); prefetch to W %s, W reads %s (%.1f ms)\n",
             res(w1), ms1, res(w2), ms2, cudaGetErrorString(pe), res(w3), ms3);
      cudaFree(m);
    }
  }
  // pools
  uint32_t *pe, *pw, *mw;
  cudaStream_t se, sw;
  cudaSetDevice(E); cudaStreamCreate(&se);
  cudaSetDevice(W); cudaStreamCreate(&sw);
  cudaSetDevice(E); cudaError_t a1 = cudaMallocAsync((void**)&pe, bytes, se);
  cudaSetDevice(W); cudaError_t a2 = cudaMallocAsync((void**)&pw, bytes, sw); cudaMalloc(&mw, bytes);
  cudaStreamSynchronize(se); cudaStreamSynchronize(sw);
  printf("pools: cudaMallocAsync on E %s, on W %s\n", cudaGetErrorString(a1), cudaGetErrorString(a2));
  if (a1 != cudaSuccess || a2 != cudaSuccess) return 1;
  auto copy = [&](const char* what, void* dst, int dstDev, int how) {
    cudaSetDevice(E); fill<<<320, 512, 0, se>>>(pe, n, 0x33 + how); cudaStreamSynchronize(se);
    cudaSetDevice(W); cudaMemsetAsync(dst, 0, bytes, sw); cudaStreamSynchronize(sw);
    auto t = std::chrono::steady_clock::now();
    cudaError_t e = how == 0 ? cudaMemcpyAsync(dst, pe, bytes, cudaMemcpyDefault, sw)
                             : cudaMemcpyPeerAsync(dst, dstDev, pe, E, bytes, sw);
    if (e == cudaSuccess) e = cudaStreamSynchronize(sw);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    if (e != cudaSuccess) { printf("  %-60s FAILED: %s\n", what, cudaGetErrorString(e)); cudaGetLastError(); g_bad++; return; }
    unsigned long long w = verify(W, dst, bytes, 0x33 + how, nullptr);
    printf("  %-60s %s, %.2f GB/s\n", what, res(w), bytes / (ms * 1e6));
  };
  copy("pool E -> pool W, cudaMemcpyAsync (default kind)", pw, W, 0);
  copy("pool E -> pool W, cudaMemcpyPeerAsync", pw, W, 1);
  copy("pool E -> cudaMalloc on W, cudaMemcpyAsync (default kind)", mw, W, 0);
  copy("pool E -> cudaMalloc on W, cudaMemcpyPeerAsync", mw, W, 1);
  cudaMemPool_t pool;
  cudaDeviceGetDefaultMemPool(&pool, E);
  cudaMemAccessDesc ad{};
  ad.location.type = cudaMemLocationTypeDevice; ad.location.id = W; ad.flags = cudaMemAccessFlagsProtReadWrite;
  cudaError_t sa = cudaMemPoolSetAccess(pool, &ad, 1);
  printf("pools: cudaMemPoolSetAccess(E's default pool, W read/write): %s\n", cudaGetErrorString(sa));
  if (sa == cudaSuccess) {
    uint32_t* pe2; cudaSetDevice(E); cudaMallocAsync((void**)&pe2, bytes, se);
    fill<<<320, 512, 0, se>>>(pe2, n, 0x77); cudaStreamSynchronize(se);
    unsigned long long w = verify(W, pe2, bytes, 0x77, nullptr);
    printf("pools: a kernel on W reads E's pool memory by its address: %s\n", res(w));
  } else cudaGetLastError();
  printf("RESULT %d wrong or failed\n", g_bad);
  return g_bad ? 1 : 0;
}
