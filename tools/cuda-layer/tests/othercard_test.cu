// othercard_test: copies and memsets in card A's memory issued while card B is current, on the legacy and on the
// per-thread default stream, the way a program that switches cards makes them (llama.cpp writes a batch's input into
// card 0 with card 1 current). Card A's own default stream is kept busy first (a kernel spins on it), so a call that
// is not ordered with the caller's stream shows. After the caller synchronizes its own stream (card B's), every word
// must be in place, and a host buffer it handed over may be reused. The CUDA layer runs such calls with card A's
// context (CUDA refuses them on its memory otherwise) and ties them to the caller's stream (queue 375 a).
//   1 legacy stream: cudaMemsetAsync, cudaMemcpyAsync to the host, cudaStreamSynchronize(0)
//   2 the same on cudaStreamPerThread
//   3 legacy stream: cudaMemcpyAsync from a host buffer, cudaStreamSynchronize(0), the host buffer overwritten at once
//   4 the same on cudaStreamPerThread
//   5 legacy stream: as 1, then cudaDeviceSynchronize() of card B instead
//   6 the caller's earlier work: card B's stream busy, a copy from card B into card A on it, then a copy of card A's
//     memory to the host on it (must wait for the first)
// Each case also runs with card A current, as a control. Prints RESULT with the count of wrong words.
// usage: othercard_test <A> <B> [MiB, default 64]   (run with VRAMSHARE_CUDA_IPC=1 through the layer)
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      printf("FAIL %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);             \
      exit(2);                                                                             \
    }                                                                                      \
  } while (0)

__global__ void spin(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}
__global__ void writeK(uint32_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}
static uint32_t pat(size_t i, uint32_t seed) { return (uint32_t)(i * 2654435761u) ^ seed; }

static int A, B;
static size_t bytes, n;
static uint32_t *bufA, *bufB, *hsrc, *hdst;
static const long long kSpin = 600000000ll;  // about 0.35 s at the RTX 3090's clocks

static void busy(int dev, cudaStream_t s) {
  CK(cudaSetDevice(dev));
  spin<<<1, 1, 0, s>>>(kSpin);
  CK(cudaGetLastError());
}
static unsigned long long count_const(const uint32_t* h, uint32_t v) {
  unsigned long long w = 0;
  for (size_t i = 0; i < n; i++) w += h[i] != v;
  return w;
}
static unsigned long long count_pat(const uint32_t* h, uint32_t seed) {
  unsigned long long w = 0;
  for (size_t i = 0; i < n; i++) w += h[i] != pat(i, seed);
  return w;
}
// card A's memory read back with card A current (ordered after everything on card A's legacy stream)
static void read_back() {
  CK(cudaSetDevice(A));
  CK(cudaMemcpy(hdst, bufA, bytes, cudaMemcpyDeviceToHost));
}

static unsigned long long memset_then_read(int caller, cudaStream_t s, bool device_sync) {
  memset(hdst, 0, bytes);
  busy(A, s);
  CK(cudaSetDevice(caller));
  CK(cudaMemsetAsync(bufA, 0x5a, bytes, s));
  CK(cudaMemcpyAsync(hdst, bufA, bytes, cudaMemcpyDeviceToHost, s));
  if (device_sync) CK(cudaDeviceSynchronize());
  else CK(cudaStreamSynchronize(s));
  const unsigned long long w = count_const(hdst, 0x5a5a5a5au);
  CK(cudaSetDevice(A));
  CK(cudaDeviceSynchronize());
  return w;
}
static unsigned long long write_then_reuse(int caller, cudaStream_t s, uint32_t seed) {
  for (size_t i = 0; i < n; i++) hsrc[i] = pat(i, seed);
  busy(A, s);
  CK(cudaSetDevice(caller));
  CK(cudaMemcpyAsync(bufA, hsrc, bytes, cudaMemcpyHostToDevice, s));
  CK(cudaStreamSynchronize(s));
  memset(hsrc, 0, bytes);  // handed over and synchronized: the program may reuse it
  read_back();
  return count_pat(hdst, seed);
}
static unsigned long long earlier_work(int caller, uint32_t seed) {
  CK(cudaSetDevice(B));
  writeK<<<320, 512>>>(bufB, n, seed);
  CK(cudaDeviceSynchronize());
  CK(cudaSetDevice(A));
  CK(cudaMemset(bufA, 0, bytes));
  CK(cudaDeviceSynchronize());
  memset(hdst, 0, bytes);
  busy(caller, 0);
  CK(cudaSetDevice(caller));
  CK(cudaMemcpyAsync(bufA, bufB, bytes, cudaMemcpyDefault, 0));
  CK(cudaMemcpyAsync(hdst, bufA, bytes, cudaMemcpyDeviceToHost, 0));
  CK(cudaStreamSynchronize(0));
  const unsigned long long w = count_pat(hdst, seed);
  CK(cudaSetDevice(A));
  CK(cudaDeviceSynchronize());
  CK(cudaSetDevice(B));
  CK(cudaDeviceSynchronize());
  return w;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: othercard_test <A> <B> [MiB]\n");
    return 2;
  }
  A = atoi(argv[1]);
  B = atoi(argv[2]);
  bytes = (size_t)(argc > 3 ? atoi(argv[3]) : 64) << 20;
  n = bytes / 4;
  CK(cudaSetDevice(A));
  CK(cudaMalloc(&bufA, bytes));
  CK(cudaSetDevice(B));
  CK(cudaMalloc(&bufB, bytes));
  CK(cudaMallocHost(&hsrc, bytes));
  CK(cudaMallocHost(&hdst, bytes));
  printf("card A %d, card B %d, %zu MiB\n", A, B, bytes >> 20);

  unsigned long long total = 0, w;
  const int callers[2] = {B, A};
  for (int c : callers) {
    const char* who = c == A ? "control, card A current" : "card B current";
    w = memset_then_read(c, 0, false);
    printf("1 legacy: memset + copy to host, stream sync        (%s): %llu wrong\n", who, w); total += w;
    w = memset_then_read(c, cudaStreamPerThread, false);
    printf("2 per-thread: memset + copy to host, stream sync    (%s): %llu wrong\n", who, w); total += w;
    w = write_then_reuse(c, 0, 0x1234u + c);
    printf("3 legacy: copy from host, sync, host buffer reused  (%s): %llu wrong\n", who, w); total += w;
    w = write_then_reuse(c, cudaStreamPerThread, 0x5678u + c);
    printf("4 per-thread: copy from host, sync, buffer reused   (%s): %llu wrong\n", who, w); total += w;
    w = memset_then_read(c, 0, true);
    printf("5 legacy: memset + copy to host, device sync        (%s): %llu wrong\n", who, w); total += w;
    w = earlier_work(c, 0x9abcu + c);
    printf("6 legacy: B->A copy, then A to host, stream sync    (%s): %llu wrong\n", who, w); total += w;
  }
  printf("RESULT %llu wrong words\n", total);
  return total ? 1 : 0;
}
