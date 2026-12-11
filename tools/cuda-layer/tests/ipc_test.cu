// ipc_test: VRAMShare's CUDA layer, stage 2 (VRAMSHARE_CUDA_IPC=1): cudaMalloc memory shared through cudaIpc between
// two processes, on another card and on the same card, every word checked. Run with the layer's lib first in
// LD_LIBRARY_PATH (VRAMSHARE_CUDA=2 on a machine that has CUDA P2P, =1 where it has none).
//   exporter (card E): cudaMalloc (1 KiB and N MiB), the attributes vLLM / PyTorch read (cuMemGetAddressRange,
//     CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, device ordinal, memory type), pattern A, cudaIpcGetMemHandle
//   importer: cudaIpcOpenMemHandle on card W (another card: VRAMShare's import) and on card E (the same card); reads
//     A with a kernel; on W writes B with a kernel (timed), then vLLM's P2P check (cudaMemset 2, cudaMemcpy to the
//     host); a second open of the same handle gives the same address; cudaIpcCloseMemHandle
//   exporter checks B, cudaFree; rounds repeated; open file descriptors of both processes before and after
// usage: ipc_test <E> <W> [MiB, default 64] [rounds, default 10]
#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CR(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, \
  cudaGetErrorString(e_)); exit(1); } } while (0)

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
static unsigned long long check(const void* p, size_t bytes, uint32_t seed) {
  unsigned long long* w;
  CR(cudaMalloc(&w, 8));
  CR(cudaMemset(w, 0, 8));
  checkK<<<320, 512>>>((const uint32_t*)p, bytes / 4, seed, w);
  unsigned long long h = 0;
  CR(cudaMemcpy(&h, w, 8, cudaMemcpyDeviceToHost));
  CR(cudaFree(w));
  return h;
}
static int open_fds() {
  int n = 0;
  if (DIR* d = opendir("/proc/self/fd")) { while (readdir(d)) n++; closedir(d); }
  return n - 3;
}
static void put(int fd, const void* p, size_t n) { if (write(fd, p, n) != (ssize_t)n) { perror("write"); exit(1); } }
static void get(int fd, void* p, size_t n) {
  size_t k = 0;
  while (k < n) { ssize_t r = read(fd, (char*)p + k, n - k); if (r <= 0) { printf("FAIL pipe closed\n"); exit(1); } k += r; }
}

struct Msg { cudaIpcMemHandle_t h; size_t bytes; uint32_t seedA, seedB; };
struct Res { unsigned long long wrongW, wrongE, wrongMemset; float gbs; int sameAgain; int fds; };

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <E> <W> [MiB] [rounds]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int E = atoi(argv[1]), W = atoi(argv[2]);
  const size_t big = (argc > 3 ? strtoull(argv[3], nullptr, 0) : 64) << 20;
  const int rounds = argc > 4 ? atoi(argv[4]) : 10;
  int p2c[2], c2p[2];
  if (pipe(p2c) || pipe(c2p)) { perror("pipe"); return 1; }
  pid_t child = fork();
  if (child == 0) {  // importer
    close(p2c[1]); close(c2p[0]);
    CR(cudaSetDevice(W)); CR(cudaFree(0)); CR(cudaSetDevice(E)); CR(cudaFree(0));
    int fd0 = -1;
    for (int k = 0; k < 2 * rounds; k++) {
      Msg m;
      get(p2c[0], &m, sizeof m);
      Res r{0, 0, 0, 0, 0, 0};
      // another card
      CR(cudaSetDevice(W));
      void* q = nullptr;
      CR(cudaIpcOpenMemHandle(&q, m.h, cudaIpcMemLazyEnablePeerAccess));
      void* q2 = nullptr;
      CR(cudaIpcOpenMemHandle(&q2, m.h, cudaIpcMemLazyEnablePeerAccess));
      r.sameAgain = q2 == q;
      CR(cudaIpcCloseMemHandle(q2));
      r.wrongW = check(q, m.bytes, m.seedA);
      cudaEvent_t a, b;
      CR(cudaEventCreate(&a)); CR(cudaEventCreate(&b));
      CR(cudaEventRecord(a));
      writeK<<<320, 512>>>((uint32_t*)q, m.bytes / 4, m.seedB);
      CR(cudaEventRecord(b)); CR(cudaEventSynchronize(b));
      float ms = 0;
      CR(cudaEventElapsedTime(&ms, a, b));
      r.gbs = m.bytes / (ms * 1e6f);
      CR(cudaEventDestroy(a)); CR(cudaEventDestroy(b));
      CR(cudaDeviceSynchronize());
      // the same card
      CR(cudaSetDevice(E));
      void* qe = nullptr;
      CR(cudaIpcOpenMemHandle(&qe, m.h, cudaIpcMemLazyEnablePeerAccess));
      r.wrongE = check(qe, m.bytes, m.seedB);
      CR(cudaIpcCloseMemHandle(qe));
      // vLLM's P2P check on the other card: cudaMemset, cudaMemcpy to the host (copy engine), on the first KiB
      CR(cudaSetDevice(W));
      const size_t n = m.bytes < 1024 ? m.bytes : 1024;
      std::vector<unsigned char> host(n);
      CR(cudaMemset(q, 2, n));
      CR(cudaDeviceSynchronize());
      CR(cudaMemcpy(host.data(), q, n, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < n; i++) r.wrongMemset += host[i] != 2;
      writeK<<<320, 512>>>((uint32_t*)q, n / 4, m.seedB);  // put B back for the exporter's check
      CR(cudaDeviceSynchronize());
      CR(cudaIpcCloseMemHandle(q));
      if (k == 1) fd0 = open_fds();
      r.fds = k == 1 ? fd0 : open_fds();
      put(c2p[1], &r, sizeof r);
    }
    _exit(0);
  }
  close(p2c[0]); close(c2p[1]);
  CR(cudaSetDevice(E)); CR(cudaFree(0));
  unsigned long long bad = 0;
  int fd0 = -1, cfd0 = -1, cfd1 = -1;
  for (int k = 0; k < rounds; k++) {
    for (int s = 0; s < 2; s++) {
      const size_t bytes = s == 0 ? 1024 : big;
      void* p = nullptr;
      CR(cudaMalloc(&p, bytes));
      CUdeviceptr base = 0, start = 0;
      size_t sz = 0;
      int ord = -1;
      unsigned int mtype = 0;
      CUresult a1 = cuMemGetAddressRange(&base, &sz, (CUdeviceptr)p + bytes / 2);
      CUresult a2 = cuPointerGetAttribute(&start, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, (CUdeviceptr)p + bytes / 2);
      CUresult a3 = cuPointerGetAttribute(&ord, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, (CUdeviceptr)p);
      CUresult a4 = cuPointerGetAttribute(&mtype, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr)p);
      cudaPointerAttributes pa;
      cudaError_t a5 = cudaPointerGetAttributes(&pa, p);
      const bool attrOk = a1 == CUDA_SUCCESS && base == (CUdeviceptr)p && sz == bytes && a2 == CUDA_SUCCESS &&
                          start == (CUdeviceptr)p && a3 == CUDA_SUCCESS && ord == E && a4 == CUDA_SUCCESS &&
                          mtype == CU_MEMORYTYPE_DEVICE && a5 == cudaSuccess && pa.type == cudaMemoryTypeDevice &&
                          pa.device == E;
      if (!attrOk || (k == 0 && s == 1))
        printf("attributes of a %zu-byte cudaMalloc: address range %d (base %s, size %zu), range start %d (%s), device "
               "%d (%d), memory type %d (%u), runtime %d (type %d, device %d): %s\n", bytes, (int)a1,
               base == (CUdeviceptr)p ? "ok" : "WRONG", sz, (int)a2, start == (CUdeviceptr)p ? "ok" : "WRONG", (int)a3,
               ord, (int)a4, mtype, (int)a5, (int)pa.type, pa.device, attrOk ? "ok" : "WRONG");
      if (!attrOk) bad++;
      Msg m;
      m.bytes = bytes; m.seedA = 0xA0000000u + k * 2 + s; m.seedB = 0xB0000000u + k * 2 + s;
      writeK<<<320, 512>>>((uint32_t*)p, bytes / 4, m.seedA);
      CR(cudaDeviceSynchronize());
      CR(cudaIpcGetMemHandle(&m.h, p));
      put(p2c[1], &m, sizeof m);
      Res r;
      get(c2p[0], &r, sizeof r);
      const unsigned long long wB = check(p, bytes, m.seedB);
      if (k == 0 || k == rounds - 1)
        printf("round %d, %zu bytes: W reads A %llu wrong, writes B at %.2f GB/s; E (same card) reads B %llu wrong; vLLM's "
               "check %llu wrong; second open same address %s; exporter reads B %llu wrong\n", k + 1, bytes, r.wrongW,
               r.gbs, r.wrongE, r.wrongMemset, r.sameAgain ? "yes" : "NO", wB);
      bad += r.wrongW + r.wrongE + r.wrongMemset + wB + (r.sameAgain ? 0 : 1);
      CR(cudaFree(p));
      if (k == 0 && s == 1) { fd0 = open_fds(); cfd0 = r.fds; }
      cfd1 = r.fds;
    }
  }
  int st = 0;
  waitpid(child, &st, 0);
  printf("RESULT %d rounds of 1 KiB and %zu MiB, E %d W %d: %llu wrong; exporter fds after round 1 %d, at the end %d; "
         "importer fds after round 1 %d, at the end %d; importer exit %d\n", rounds, big >> 20, E, W, bad, fd0,
         open_fds(), cfd0, cfd1, WIFEXITED(st) ? WEXITSTATUS(st) : -1);
  return bad || !WIFEXITED(st) || WEXITSTATUS(st) ? 1 : 0;
}
