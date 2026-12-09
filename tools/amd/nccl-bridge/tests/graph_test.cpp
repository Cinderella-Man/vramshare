// graph_test: the bridge's calls captured in CUDA/HIP graphs and replayed, the way vLLM runs decode.
// vLLM warms up eagerly on one stream, then captures one graph per batch size on another stream and replays whichever
// fits; the inputs change between replays (copied into the graph's static buffers), eager calls come in between.
// Here: an eager warm-up on stream A; two graphs captured on stream B, each with a compute kernel, all-reduces (fp32,
// fp16, int64), an all-gather and a send/receive group; then REPLAYS replays alternating between them with new inputs
// each time and an eager all-reduce on stream A every 10th, every output checked against host-computed values
// (small integers: exact in every type). Then the time of a replay against the same calls made eagerly.
// Build: nvcc -O2 -std=c++17 -x cu graph_test.cpp -o graph_test -L. -l:libnccl.so.2
//        hipcc -O2 -std=c++17 -x hip graph_test.cpp -o graph_test -L. -l:librccl.so.1
// usage: RANK=0|1 graph_test <id file> [replays]
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
typedef hipStream_t gpuStream_t;
typedef hipGraph_t gpuGraph_t;
typedef hipGraphExec_t gpuGraphExec_t;
#define GPU(x) hip##x
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
typedef cudaStream_t gpuStream_t;
typedef cudaGraph_t gpuGraph_t;
typedef cudaGraphExec_t gpuGraphExec_t;
#define GPU(x) cuda##x
#endif
#include "../xccl_api.h"

extern "C" {
ncclResult_t ncclGetUniqueId(ncclUniqueId*);
ncclResult_t ncclCommInitRank(ncclComm_t*, int, ncclUniqueId, int);
ncclResult_t ncclCommDestroy(ncclComm_t);
const char* ncclGetErrorString(ncclResult_t);
ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclAllGather(const void*, void*, size_t, ncclDataType_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclGroupStart();
ncclResult_t ncclGroupEnd();
ncclResult_t ncclCommGetAsyncError(ncclComm_t, ncclResult_t*);
}

#define NC(x)                                                                                        \
  do {                                                                                               \
    ncclResult_t r_ = (x);                                                                           \
    if (r_ != ncclSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, ncclGetErrorString(r_)); exit(2); } \
  } while (0)
#define GC(x)                                                                                        \
  do {                                                                                               \
    auto e_ = (x);                                                                                   \
    if (e_ != GPU(Success)) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, GPU(GetErrorString)(e_)); exit(2); } \
  } while (0)

static int g_rank = 0;

// inputs: a function of (element, replay, rank) that stays a small integer
__global__ void fill_f32(float* x, size_t n, int r, int rank, int mod) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = (float)((int)(i % mod) + r % 8 + rank);
}
__global__ void fill_f16(__half* x, size_t n, int r, int rank) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = __float2half((float)((int)(i % 5) + r % 8 + rank));
}
__global__ void fill_i32(int32_t* x, size_t n, int r, int rank) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = (int32_t)(i * 3 + r * 1000 + rank * 7);
}
__global__ void fill_i64(int64_t* x, int r, int rank) { x[0] = (int64_t)r * 10 + rank + 1; }
// a compute step inside the graph, before the collectives: they must see its result
__global__ void scale_add(float* x, size_t n, float a, float b) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] = x[i] * a + b;
}

struct Bufs {  // one graph's static buffers
  size_t n0, n1, n2, n3;
  float* ar32;      // n0, all-reduced in place after scale_add
  __half* ar16;     // n1, all-reduced in place
  int64_t* ar64;    // 1
  float* agIn;      // n2
  float* agOut;     // 2 * n2
  int32_t* sendB;   // n3
  int32_t* recvB;   // n3
};

static Bufs alloc(size_t n0, size_t n1, size_t n2, size_t n3) {
  Bufs b{n0, n1, n2, n3};
  GC(GPU(Malloc)((void**)&b.ar32, n0 * 4));
  GC(GPU(Malloc)((void**)&b.ar16, n1 * 2));
  GC(GPU(Malloc)((void**)&b.ar64, 8));
  GC(GPU(Malloc)((void**)&b.agIn, n2 * 4));
  GC(GPU(Malloc)((void**)&b.agOut, 2 * n2 * 4));
  GC(GPU(Malloc)((void**)&b.sendB, n3 * 4));
  GC(GPU(Malloc)((void**)&b.recvB, n3 * 4));
  return b;
}

static void fill(const Bufs& b, int r, gpuStream_t s) {
  fill_f32<<<64, 256, 0, s>>>(b.ar32, b.n0, r, g_rank, 7);
  fill_f16<<<16, 256, 0, s>>>(b.ar16, b.n1, r, g_rank);
  fill_i64<<<1, 1, 0, s>>>(b.ar64, r, g_rank);
  fill_f32<<<16, 256, 0, s>>>(b.agIn, b.n2, r, g_rank, 11);
  fill_i32<<<16, 256, 0, s>>>(b.sendB, b.n3, r, g_rank);
  GC(GPU(GetLastError)());
}

// the calls one decode step makes (what gets captured)
static void step(const Bufs& b, ncclComm_t comm, gpuStream_t s) {
  scale_add<<<64, 256, 0, s>>>(b.ar32, b.n0, 2.0f, 1.0f);
  NC(ncclAllReduce(b.ar32, b.ar32, b.n0, ncclFloat32, ncclSum, comm, s));
  NC(ncclAllReduce(b.ar16, b.ar16, b.n1, ncclFloat16, ncclSum, comm, s));
  NC(ncclAllGather(b.agIn, b.agOut, b.n2, ncclFloat32, comm, s));
  NC(ncclGroupStart());
  NC(ncclSend(b.sendB, b.n3, ncclInt32, 1 - g_rank, comm, s));
  NC(ncclRecv(b.recvB, b.n3, ncclInt32, 1 - g_rank, comm, s));
  NC(ncclGroupEnd());
  NC(ncclAllReduce(b.ar64, b.ar64, 1, ncclInt64, ncclSum, comm, s));
}

// host values of the inputs above
static int in32(size_t i, int r, int k, int mod) { return (int)(i % mod) + r % 8 + k; }

static long check(const Bufs& b, int r, const char* tag) {
  std::vector<float> a32(b.n0), ag(2 * b.n2);
  std::vector<__half> a16(b.n1);
  std::vector<int32_t> rv(b.n3);
  int64_t a64 = 0;
  GC(GPU(Memcpy)(a32.data(), b.ar32, b.n0 * 4, GPU(MemcpyDeviceToHost)));
  GC(GPU(Memcpy)(a16.data(), b.ar16, b.n1 * 2, GPU(MemcpyDeviceToHost)));
  GC(GPU(Memcpy)(ag.data(), b.agOut, 2 * b.n2 * 4, GPU(MemcpyDeviceToHost)));
  GC(GPU(Memcpy)(rv.data(), b.recvB, b.n3 * 4, GPU(MemcpyDeviceToHost)));
  GC(GPU(Memcpy)(&a64, b.ar64, 8, GPU(MemcpyDeviceToHost)));
  long bad = 0;
  auto report = [&](const char* what, size_t i, double got, double want) {
    if (bad++ < 5) printf("rank %d %s replay %d: %s[%zu] = %g, want %g\n", g_rank, tag, r, what, i, got, want);
  };
  for (size_t i = 0; i < b.n0; i++) {
    double want = 0;
    for (int k = 0; k < 2; k++) want += 2.0 * in32(i, r, k, 7) + 1.0;
    if (a32[i] != (float)want) report("ar32", i, a32[i], want);
  }
  for (size_t i = 0; i < b.n1; i++) {
    double want = 0;
    for (int k = 0; k < 2; k++) want += (double)((int)(i % 5) + r % 8 + k);
    if (__half2float(a16[i]) != (float)want) report("ar16", i, __half2float(a16[i]), want);
  }
  for (int k = 0; k < 2; k++)
    for (size_t i = 0; i < b.n2; i++)
      if (ag[k * b.n2 + i] != (float)in32(i, r, k, 11)) report("allgather", k * b.n2 + i, ag[k * b.n2 + i], in32(i, r, k, 11));
  const int peer = 1 - g_rank;
  for (size_t i = 0; i < b.n3; i++) {
    int32_t want = (int32_t)(i * 3 + r * 1000 + peer * 7);
    if (rv[i] != want) report("recv", i, rv[i], want);
  }
  const int64_t want64 = (int64_t)r * 10 + 1 + (int64_t)r * 10 + 2;
  if (a64 != want64) report("ar64", 0, (double)a64, (double)want64);
  return bad;
}

int main(int argc, char** argv) {
  g_rank = atoi(getenv("RANK") ? getenv("RANK") : "0");
  const int replays = argc > 2 ? atoi(argv[2]) : 300;
  ncclUniqueId id;
  if (g_rank == 0) {
    NC(ncclGetUniqueId(&id));
    std::string tmp = std::string(argv[1]) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    fwrite(&id, sizeof id, 1, f);
    fclose(f);
    rename(tmp.c_str(), argv[1]);
  } else {
    FILE* f = nullptr;
    for (int i = 0; i < 600 && !(f = fopen(argv[1], "rb")); i++) usleep(100000);
    if (!f || fread(&id, sizeof id, 1, f) != 1) { fprintf(stderr, "no id file\n"); return 2; }
    fclose(f);
    unlink(argv[1]);
  }
  ncclComm_t comm;
  NC(ncclCommInitRank(&comm, 2, id, g_rank));
  gpuStream_t A, B;
  GC(GPU(StreamCreateWithFlags)(&A, GPU(StreamNonBlocking)));
  GC(GPU(StreamCreateWithFlags)(&B, GPU(StreamNonBlocking)));
  // two "batch sizes": the large one is 1 M fp32 elements all-reduced (4 MiB), as a hidden state of a few tokens
  Bufs g1 = alloc(1 << 20, 4096, 1000, 12345), g2 = alloc(3000, 333, 7, 1);
  Bufs ew = alloc(65536, 64, 16, 16);

  // eager warm-up on stream A (vLLM's profile run), checked
  long fails = 0;
  for (int r = 0; r < 3; r++) {
    fill(ew, r, A);
    step(ew, comm, A);
    GC(GPU(StreamSynchronize)(A));
    fails += check(ew, r, "eager warm-up");
  }
  // capture both graphs on stream B; the first captured call follows eager calls on stream A
  gpuGraph_t gr[2];
  gpuGraphExec_t ex[2];
  Bufs* gb[2] = {&g1, &g2};
  for (int g = 0; g < 2; g++) {
    GC(GPU(StreamBeginCapture)(B, GPU(StreamCaptureModeGlobal)));
    step(*gb[g], comm, B);
    GC(GPU(StreamEndCapture)(B, &gr[g]));
    GC(GPU(GraphInstantiateWithFlags)(&ex[g], gr[g], 0));
  }
  printf("rank %d: two graphs captured and instantiated\n", g_rank);
  fflush(stdout);
  // replays with new inputs, alternating graphs, an eager step on stream A every 10th
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < replays; r++) {
    int g = (r % 3 == 2) ? 1 : 0;
    fill(*gb[g], r, B);
    GC(GPU(GraphLaunch)(ex[g], B));
    GC(GPU(StreamSynchronize)(B));
    fails += check(*gb[g], r, g ? "graph 2" : "graph 1");
    if (r % 10 == 9) {
      fill(ew, r, A);
      step(ew, comm, A);
      GC(GPU(StreamSynchronize)(A));
      fails += check(ew, r, "eager between replays");
    }
  }
  double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  ncclResult_t ae = ncclSuccess;
  NC(ncclCommGetAsyncError(comm, &ae));
  printf("rank %d: %d replays (+%d eager steps) checked in %.1f s, %ld wrong values, async error %d\n", g_rank, replays,
         replays / 10, tc, fails, (int)ae);
  // timing: the small graph's step replayed vs made eagerly (both ranks run the same loops)
  const int T = 2000;
  GC(GPU(DeviceSynchronize)());
  auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < T; i++) GC(GPU(GraphLaunch)(ex[1], B));
  GC(GPU(StreamSynchronize)(B));
  double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / T;
  auto t2 = std::chrono::steady_clock::now();
  for (int i = 0; i < T; i++) step(g2, comm, B);
  GC(GPU(StreamSynchronize)(B));
  double te = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / T;
  printf("rank %d: small step (1 kernel + 4 collectives + a send/receive) %.1f us replayed, %.1f us eager\n", g_rank,
         tg * 1e6, te * 1e6);
  for (int g = 0; g < 2; g++) {
    GC(GPU(GraphExecDestroy)(ex[g]));
    GC(GPU(GraphDestroy)(gr[g]));
  }
  NC(ncclCommDestroy(comm));
  printf("rank %d: %s\n", g_rank, fails == 0 && ae == ncclSuccess ? "PASS" : "FAIL");
  return fails == 0 && ae == ncclSuccess ? 0 : 1;
}
