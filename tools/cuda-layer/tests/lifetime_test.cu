// lifetime_test: when the layer lets go of memory (queue 375 b).
//   freeasync <card> <rounds> [MiB]  cudaMalloc, a kernel writes it, cudaFreeAsync on the stream, many rounds: the
//                                    card's free memory must come back (the layer's memory leaked here: NVIDIA's
//                                    driver refused to free it)
//   ipcclose <E> <W> [MiB]           a second process opens card E's cudaMalloc buffer on card W through cudaIpc, a
//                                    kernel on W writes it after a pause, and cudaIpcCloseMemHandle comes with card E
//                                    current: the close must wait for the kernel (it synchronized the current card),
//                                    and every word must arrive
//   reset <A> <B> [MiB]              cudaDeviceReset of card A after the layer has copied between the cards: the
//                                    layer's memory on A comes back, and copies afterwards are right
// Prints RESULT with the count of wrong words (or lost MiB). Run with VRAMSHARE_CUDA_IPC=1 through the layer.
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      printf("FAIL %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);             \
      fflush(stdout);                                                                      \
      exit(2);                                                                             \
    }                                                                                      \
  } while (0)

__global__ void spin(long long cycles) {
  const long long t0 = clock64();
  while (clock64() - t0 < cycles) {
  }
}
__global__ void writeK(uint32_t* p, size_t n, uint32_t seed, long long pause) {
  if (pause) {
    const long long t0 = clock64();
    while (clock64() - t0 < pause) {
    }
  }
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}
__global__ void checkK(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* wrong) {
  unsigned long long w = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (p[i] != ((uint32_t)(i * 2654435761u) ^ seed)) w++;
  if (w) atomicAdd(wrong, w);
}
static unsigned long long check(int dev, const uint32_t* p, size_t n, uint32_t seed) {
  CK(cudaSetDevice(dev));
  unsigned long long *w, h = 0;
  CK(cudaMalloc(&w, 8));
  CK(cudaMemset(w, 0, 8));
  checkK<<<320, 512>>>(p, n, seed, w);
  CK(cudaMemcpy(&h, w, 8, cudaMemcpyDeviceToHost));
  CK(cudaFree(w));
  return h;
}
static size_t free_mib(int dev) {
  size_t f = 0, t = 0;
  CK(cudaSetDevice(dev));
  CK(cudaMemGetInfo(&f, &t));
  return f >> 20;
}

static int freeasync(int dev, int rounds, size_t bytes) {
  const size_t before = free_mib(dev);
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  for (int i = 0; i < rounds; i++) {
    uint32_t* p;
    CK(cudaMalloc(&p, bytes));
    writeK<<<320, 512, 0, s>>>(p, bytes / 4, (uint32_t)i, 0);
    CK(cudaFreeAsync(p, s));
  }
  CK(cudaStreamSynchronize(s));
  const size_t after = free_mib(dev);
  const long long lost = (long long)before - (long long)after;
  printf("card %d: %d rounds of %zu MiB, cudaFreeAsync: free %zu MiB before, %zu after\n", dev, rounds, bytes >> 20, before,
         after);
  const bool bad = lost > (long long)(bytes >> 20);
  printf("RESULT %lld MiB lost%s\n", lost > 0 ? lost : 0, bad ? " (more than one allocation: leaked)" : "");
  return bad ? 1 : 0;
}

static int ipcclose(int e, int w, size_t bytes) {
  const size_t n = bytes / 4;
  int up[2], down[2];
  if (pipe(up) || pipe(down)) return 2;
  const pid_t pid = fork();  // before CUDA starts in either process
  if (pid == 0) {
    cudaIpcMemHandle_t h;
    if (read(down[0], &h, sizeof h) != (ssize_t)sizeof h) _exit(3);
    CK(cudaSetDevice(e));
    CK(cudaFree(0));  // card E's context exists in this process too
    CK(cudaSetDevice(w));
    uint32_t* p = nullptr;
    CK(cudaIpcOpenMemHandle((void**)&p, h, cudaIpcMemLazyEnablePeerAccess));
    writeK<<<320, 512>>>(p, n, 0x77u, 700000000ll);  // writes after about 0.4 s
    CK(cudaGetLastError());
    CK(cudaSetDevice(e));  // the other card current for the close
    const cudaError_t rc = cudaIpcCloseMemHandle(p);
    CK(cudaSetDevice(w));
    const cudaError_t rs = cudaDeviceSynchronize();
    printf("importer on card %d: close with card %d current: %s; card %d afterwards: %s\n", w, e, cudaGetErrorString(rc), w,
           cudaGetErrorString(rs));
    fflush(stdout);
    char ok = rs == cudaSuccess && rc == cudaSuccess;
    if (write(up[1], &ok, 1) != 1) _exit(3);
    _exit(ok ? 0 : 1);
  }
  CK(cudaSetDevice(e));
  uint32_t* buf;
  CK(cudaMalloc(&buf, bytes));
  CK(cudaMemset(buf, 0, bytes));
  CK(cudaDeviceSynchronize());
  cudaIpcMemHandle_t h;
  CK(cudaIpcGetMemHandle(&h, buf));
  if (write(down[1], &h, sizeof h) != (ssize_t)sizeof h) return 2;
  char ok = 0;
  if (read(up[0], &ok, 1) != 1) ok = 0;
  int st = 0;
  waitpid(pid, &st, 0);
  const unsigned long long wrong = check(e, buf, n, 0x77u);
  printf("exporter on card %d: %llu of %zu words not written%s\n", e, wrong, n, ok ? "" : " (the importer failed)");
  printf("RESULT %llu wrong words\n", ok ? wrong : wrong + 1);
  return ok && !wrong ? 0 : 1;
}

static int reset(int a, int b, size_t bytes) {
  const size_t n = bytes / 4;
  const size_t start = free_mib(a);
  uint32_t *pa, *pb;
  CK(cudaSetDevice(a));
  CK(cudaMalloc(&pa, bytes));
  writeK<<<320, 512>>>(pa, n, 1u, 0);
  CK(cudaDeviceSynchronize());
  CK(cudaSetDevice(b));
  CK(cudaMalloc(&pb, bytes));
  CK(cudaMemcpy(pb, pa, bytes, cudaMemcpyDefault));  // the layer's copy between the cards: its streams, its mappings
  unsigned long long wrong = check(b, pb, n, 1u);
  printf("before the reset: card %d -> card %d, %llu wrong; card %d free %zu MiB at start, %zu with the buffer\n", a, b,
         wrong, a, start, free_mib(a));
  CK(cudaSetDevice(a));
  CK(cudaDeviceReset());
  const size_t after = free_mib(a);
  printf("after cudaDeviceReset of card %d: free %zu MiB\n", a, after);
  // again on a fresh context: both directions, and a copy with the other card current
  CK(cudaSetDevice(a));
  CK(cudaMalloc(&pa, bytes));
  writeK<<<320, 512>>>(pa, n, 2u, 0);
  CK(cudaDeviceSynchronize());
  CK(cudaSetDevice(b));
  CK(cudaMemcpy(pb, pa, bytes, cudaMemcpyDefault));
  unsigned long long w1 = check(b, pb, n, 2u);
  writeK<<<320, 512>>>(pb, n, 3u, 0);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(pa, pb, bytes, cudaMemcpyDefault));
  unsigned long long w2 = check(a, pa, n, 3u);
  printf("after the reset: card %d -> card %d %llu wrong, card %d -> card %d %llu wrong\n", a, b, w1, b, a, w2);
  CK(cudaSetDevice(a));
  CK(cudaFree(pa));
  CK(cudaSetDevice(b));
  CK(cudaFree(pb));
  const long long lost = (long long)start - (long long)after;
  const bool leak = lost > (long long)(bytes >> 20) / 2;
  printf("RESULT %llu wrong words, %lld MiB of card %d not back after the reset%s\n", wrong + w1 + w2, lost > 0 ? lost : 0, a,
         leak ? " (the buffer's memory stayed taken)" : "");
  return wrong + w1 + w2 || leak ? 1 : 0;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // lines out before a crash
  if (argc < 4) {
    fprintf(stderr, "usage: lifetime_test freeasync <card> <rounds> [MiB] | ipcclose <E> <W> [MiB] | reset <A> <B> [MiB]\n");
    return 2;
  }
  const int x = atoi(argv[2]), y = atoi(argv[3]);
  const size_t mib = argc > 4 ? (size_t)atoi(argv[4]) : 0;
  if (!strcmp(argv[1], "freeasync")) return freeasync(x, y, (mib ? mib : 256) << 20);
  if (!strcmp(argv[1], "ipcclose")) return ipcclose(x, y, (mib ? mib : 64) << 20);
  if (!strcmp(argv[1], "reset")) return reset(x, y, (mib ? mib : 4096) << 20);
  fprintf(stderr, "unknown mode %s\n", argv[1]);
  return 2;
}
