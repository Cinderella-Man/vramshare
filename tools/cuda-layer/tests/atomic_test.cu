// atomic_test: atomics on one card's memory from two cards at once. Card E's kernel works on its memory
// locally while card W's kernel works on the same words through either real CUDA peer access (--p2p: the address
// itself, after cudaDeviceEnablePeerAccess) or VRAMShare's CUDA layer (default: the memory shared through cudaIpc,
// stage 2, opened on W). Every result counted exactly; also W alone (no contention from E), and the attributes CUDA
// reports. usage: atomic_test <E> <W> [--p2p]
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

// slot layout (64-bit words): [0] add32 (two 32-bit halves used: low), [1] add64, [2] cas counter, [3] exch, [4] max,
// [5] or-bits, [6] add32 system scope, [7] add64 system scope, [8..8+N) per-thread distinct adds
enum { ADD32, ADD64, CAS, EXCH, MAXV, ORB, ADD32S, ADD64S, DISTINCT };
const int N = 4096;

__global__ void hammer(unsigned long long* m, int who, int iters) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int* a32 = (unsigned int*)&m[ADD32];
  for (int i = 0; i < iters; i++) {
    atomicAdd(a32, 1u);
    atomicAdd(&m[ADD64], 1ull);
    unsigned long long old = m[CAS], seen;
    do { seen = old; old = atomicCAS(&m[CAS], seen, seen + 1); } while (old != seen);
    atomicExch(&m[EXCH], (unsigned long long)(who * 1000000 + t));
    atomicMax(&m[MAXV], (unsigned long long)(who * 100000000ull + (unsigned long long)t * 1000 + i));
    atomicOr(&m[ORB], 1ull << ((t + who * 32) & 63));
    atomicAdd_system((unsigned int*)&m[ADD32S], 1u);
    atomicAdd_system(&m[ADD64S], 1ull);
    atomicAdd(&m[DISTINCT + (t % N)], 1ull);
  }
}

static void run(const char* what, unsigned long long* local, unsigned long long* remote, int E, int W, bool both,
                int blocks, int threads, int iters, unsigned long long* fails) {
  cudaSetDevice(E);
  CK(cudaMemset(local, 0, (DISTINCT + N) * 8));
  CK(cudaDeviceSynchronize());
  cudaStream_t se, sw;
  cudaSetDevice(E); CK(cudaStreamCreate(&se));
  cudaSetDevice(W); CK(cudaStreamCreate(&sw));
  if (both) { cudaSetDevice(E); hammer<<<blocks, threads, 0, se>>>(local, 0, iters); }
  cudaSetDevice(W); hammer<<<blocks, threads, 0, sw>>>(remote, 1, iters);
  cudaError_t e1 = cudaStreamSynchronize(sw);
  cudaSetDevice(E);
  cudaError_t e2 = cudaStreamSynchronize(se);
  if (e1 != cudaSuccess || e2 != cudaSuccess) {
    printf("  %-44s kernel FAILED: %s / %s\n", what, cudaGetErrorString(e1), cudaGetErrorString(e2));
    (*fails)++;
    return;
  }
  unsigned long long h[DISTINCT + N];
  CK(cudaMemcpy(h, local, sizeof h, cudaMemcpyDeviceToHost));
  const unsigned long long per = (unsigned long long)blocks * threads * iters, total = per * (both ? 2 : 1);
  // word w gets one add per iteration from every thread t with t % N == w, on each card that runs
  const unsigned long long T = (unsigned long long)blocks * threads;
  unsigned long long dbad = 0;
  for (int i = 0; i < N; i++) {
    const unsigned long long threadsHere = T / N + ((unsigned long long)i < T % N ? 1 : 0);
    dbad += h[DISTINCT + i] != threadsHere * iters * (both ? 2 : 1);
  }
  const unsigned long long allbits = both ? ~0ull : 0;
  unsigned long long orexp = 0;
  for (int t = 0; t < blocks * threads; t++) { orexp |= 1ull << ((t + 32) & 63); if (both) orexp |= 1ull << (t & 63); }
  const bool maxok = h[MAXV] == (both || true ? 100000000ull + (unsigned long long)(blocks * threads - 1) * 1000 + iters - 1 : 0);
  const bool exchok = (h[EXCH] / 1000000 <= 1) && (h[EXCH] % 1000000) < (unsigned long long)(blocks * threads);
  const unsigned int a32 = (unsigned int)(h[ADD32] & 0xffffffffu), a32s = (unsigned int)(h[ADD32S] & 0xffffffffu);
  bool ok = a32 == (unsigned int)total && h[ADD64] == total && h[CAS] == total && h[ADD64S] == total &&
            a32s == (unsigned int)total && maxok && exchok && h[ORB] == orexp && dbad == 0;
  (void)allbits;
  printf("  %-44s %s: add32 %u, add64 %llu, CAS %llu, add32/64 system %u / %llu (each should be %llu), max %s, exch %s, "
         "or %s, distinct words %llu wrong\n", what, ok ? "exact" : "WRONG", a32, h[ADD64], h[CAS], a32s, h[ADD64S], total,
         maxok ? "ok" : "WRONG", exchok ? "ok" : "WRONG", h[ORB] == orexp ? "ok" : "WRONG", dbad);
  if (!ok) (*fails)++;
  cudaSetDevice(E); cudaStreamDestroy(se);
  cudaSetDevice(W); cudaStreamDestroy(sw);
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <E> <W> [--p2p]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int E = atoi(argv[1]), W = atoi(argv[2]);
  const bool p2p = argc > 3 && !strcmp(argv[3], "--p2p");
  int can = -1, natW = -1, natE = -1, acc = -1;
  cudaDeviceCanAccessPeer(&can, W, E);
  cudaDeviceGetP2PAttribute(&acc, cudaDevP2PAttrAccessSupported, W, E);
  cudaDeviceGetP2PAttribute(&natW, cudaDevP2PAttrNativeAtomicSupported, W, E);
  cudaDeviceGetP2PAttribute(&natE, cudaDevP2PAttrNativeAtomicSupported, E, W);
  printf("cards E %d, W %d (%s): peer access %d, access attribute %d, native atomics %d / %d\n", E, W,
         p2p ? "real CUDA peer access" : "VRAMShare's CUDA layer, cudaIpc", can, acc, natW, natE);
  unsigned long long* local;
  cudaSetDevice(E); CK(cudaMalloc(&local, 2 << 20));
  unsigned long long* remote = nullptr;
  if (p2p) {
    cudaSetDevice(W);
    cudaError_t e = cudaDeviceEnablePeerAccess(E, 0);
    if (e != cudaSuccess) { printf("cudaDeviceEnablePeerAccess: %s\n", cudaGetErrorString(e)); return 1; }
    remote = local;
  } else {
    cudaIpcMemHandle_t h;
    cudaSetDevice(E); CK(cudaIpcGetMemHandle(&h, local));
    cudaSetDevice(W); CK(cudaIpcOpenMemHandle((void**)&remote, h, cudaIpcMemLazyEnablePeerAccess));
  }
  unsigned long long fails = 0;
  // remote atomics on one address serialize across PCIe (about a microsecond each): small counts
  run("W alone, 1 block x 32 threads x 200", local, remote, E, W, false, 1, 32, 200, &fails);
  run("W alone, 8 blocks x 128 threads x 10", local, remote, E, W, false, 8, 128, 10, &fails);
  run("E and W at once, 4 x 128 x 10 each", local, remote, E, W, true, 4, 128, 10, &fails);
  run("E and W at once, 16 x 256 x 4 each", local, remote, E, W, true, 16, 256, 4, &fails);
  printf("RESULT %s: %s\n", p2p ? "real peer access" : "through the layer", fails ? "NOT ALL EXACT" : "every atomic exact");
  return fails ? 1 : 0;
}
