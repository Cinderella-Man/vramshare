// split_test: ncclCommSplit and one-rank communicators in the bridge.
// Same color with the keys reversed (the new ranks swap: checked through an all-gather's block order), the parent and
// the child used in turn; different colors (a one-rank communicator each: all-reduce, all-gather, reduce-scatter with a
// premul sum of 0.5); NCCL_SPLIT_NOCOLOR on one side; ncclCommInitRank with one rank.
// Build: nvcc -O2 -std=c++17 -x cu split_test.cpp -o split_test -L. -l:libnccl.so.2 (hipcc -x hip ... -l:librccl.so.1)
// usage: RANK=0|1 split_test <id file>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
typedef hipStream_t gpuStream_t;
#define GPU(x) hip##x
#elif defined(SYCL_LANGUAGE_VERSION)  // the Intel build (icpx -fsycl): sycl_gpu.h answers the CUDA calls
#include "../sycl_gpu.h"
typedef syclStream_t gpuStream_t;
#define GPU(x) sycl##x
#else
#include <cuda_runtime.h>
typedef cudaStream_t gpuStream_t;
#define GPU(x) cuda##x
#endif
#include "../xccl_api.h"

extern "C" {
ncclResult_t ncclGetUniqueId(ncclUniqueId*);
ncclResult_t ncclCommInitRank(ncclComm_t*, int, ncclUniqueId, int);
ncclResult_t ncclCommDestroy(ncclComm_t);
ncclResult_t ncclCommCount(const ncclComm_t, int*);
ncclResult_t ncclCommUserRank(const ncclComm_t, int*);
ncclResult_t ncclCommSplit(ncclComm_t, int, int, ncclComm_t*, ncclConfig_t*);
const char* ncclGetErrorString(ncclResult_t);
ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclAllGather(const void*, void*, size_t, ncclDataType_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclReduceScatter(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t*, void*, ncclDataType_t, ncclScalarResidence_t, ncclComm_t);
ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclGroupStart();
ncclResult_t ncclGroupEnd();
}
#ifndef NCCL_SPLIT_NOCOLOR
#define NCCL_SPLIT_NOCOLOR -1
#endif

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

static int g_rank, g_fails;
static void expect(bool ok, const char* what) {
  printf("rank %d: %-60s %s\n", g_rank, what, ok ? "ok" : "FAIL");
  g_fails += !ok;
}

static const size_t N = 1000;
static float *dA, *dB;
static void put(const std::vector<float>& h) { GC(GPU(Memcpy)(dA, h.data(), h.size() * 4, GPU(MemcpyHostToDevice))); }
static std::vector<float> get(float* d, size_t n) {
  std::vector<float> h(n);
  GC(GPU(Memcpy)(h.data(), d, n * 4, GPU(MemcpyDeviceToHost)));
  return h;
}

// all-reduce and all-gather on a 2-rank communicator whose own rank is `me`; inputs depend on the parent rank
static void check_pair(ncclComm_t c, int me, const char* tag) {
  std::vector<float> h(N);
  for (size_t i = 0; i < N; i++) h[i] = (float)(i % 13) + 100 * g_rank;
  put(h);
  NC(ncclAllReduce(dA, dB, N, ncclFloat32, ncclSum, c, nullptr));
  GC(GPU(DeviceSynchronize)());
  auto r = get(dB, N);
  bool ok = true;
  for (size_t i = 0; i < N; i++) ok &= r[i] == 2.0f * (i % 13) + 100;
  std::string s = std::string(tag) + ": all-reduce";
  expect(ok, s.c_str());
  NC(ncclAllGather(dA, dB, N, ncclFloat32, c, nullptr));
  GC(GPU(DeviceSynchronize)());
  r = get(dB, 2 * N);
  // block b holds the data of the rank whose new rank is b; parent rank p has new rank (p == me's parent ? me : 1 - me)
  ok = true;
  for (int b = 0; b < 2; b++) {
    int parent = (b == me) ? g_rank : 1 - g_rank;
    for (size_t i = 0; i < N; i++) ok &= r[b * N + i] == (float)(i % 13) + 100 * parent;
  }
  s = std::string(tag) + ": all-gather blocks in the new rank order";
  expect(ok, s.c_str());
}

static void check_single(ncclComm_t c, const char* tag) {
  int n = 0, r = -1;
  NC(ncclCommCount(c, &n));
  NC(ncclCommUserRank(c, &r));
  std::string s = std::string(tag) + ": 1 rank, rank 0";
  expect(n == 1 && r == 0, s.c_str());
  std::vector<float> h(N);
  for (size_t i = 0; i < N; i++) h[i] = (float)(i % 7) + 1;
  put(h);
  NC(ncclAllReduce(dA, dB, N, ncclFloat32, ncclSum, c, nullptr));
  GC(GPU(DeviceSynchronize)());
  auto o = get(dB, N);
  bool ok = true;
  for (size_t i = 0; i < N; i++) ok &= o[i] == h[i];
  s = std::string(tag) + ": all-reduce = the input";
  expect(ok, s.c_str());
  NC(ncclAllGather(dA, dB, N, ncclFloat32, c, nullptr));
  GC(GPU(DeviceSynchronize)());
  o = get(dB, N);
  ok = true;
  for (size_t i = 0; i < N; i++) ok &= o[i] == h[i];
  s = std::string(tag) + ": all-gather = the input";
  expect(ok, s.c_str());
  float half = 0.5f;
  ncclRedOp_t op;
  NC(ncclRedOpCreatePreMulSum(&op, &half, ncclFloat32, ncclScalarHostImmediate, c));
  NC(ncclReduceScatter(dA, dB, N, ncclFloat32, op, c, nullptr));
  GC(GPU(DeviceSynchronize)());
  o = get(dB, N);
  ok = true;
  for (size_t i = 0; i < N; i++) ok &= o[i] == h[i] * 0.5f;
  s = std::string(tag) + ": reduce-scatter premul 0.5 = half the input";
  expect(ok, s.c_str());
}

// a send and a receive in one group on different streams, each stream with work before and after that depends on it
__global__ void add_one(float* x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] += 1;
}
#if defined(SYCL_LANGUAGE_VERSION)
static void add_one_on(gpuStream_t st, float* x, size_t n) { xsy::qor(st)->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] += 1; }); }
#else
static void add_one_on(gpuStream_t st, float* x, size_t n) { add_one<<<4, 256, 0, st>>>(x, n); }
#endif
static void check_two_streams(ncclComm_t c) {
  gpuStream_t ss, rs;
  GC(GPU(StreamCreateWithFlags)(&ss, GPU(StreamNonBlocking)));
  GC(GPU(StreamCreateWithFlags)(&rs, GPU(StreamNonBlocking)));
  bool ok = true;
  for (int round = 0; round < 20; round++) {
    std::vector<float> h(N);
    for (size_t i = 0; i < N; i++) h[i] = (float)(i % 17) + 1000 * g_rank + round;
    put(h);  // dA = this rank's values
    GC(GPU(Memset)(dB, 0, N * 4));
    GC(GPU(DeviceSynchronize)());
    add_one_on(ss, dA, N);   // the send must see this (+1)
    NC(ncclGroupStart());
    NC(ncclSend(dA, N, ncclFloat32, 1 - g_rank, c, ss));
    NC(ncclRecv(dB, N, ncclFloat32, 1 - g_rank, c, rs));
    NC(ncclGroupEnd());
    add_one_on(rs, dB, N);   // must run after the receive (+1 on the peer's values)
    GC(GPU(StreamSynchronize)(rs));
    GC(GPU(StreamSynchronize)(ss));
    auto r = get(dB, N);
    for (size_t i = 0; i < N; i++) ok &= r[i] == (float)(i % 17) + 1000 * (1 - g_rank) + round + 2;
  }
  expect(ok, "send and receive of one group on two streams (20 rounds, work before and after)");
  GC(GPU(StreamDestroy)(ss));
  GC(GPU(StreamDestroy)(rs));
}

int main(int argc, char** argv) {
  g_rank = atoi(getenv("RANK") ? getenv("RANK") : "0");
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
  GC(GPU(Malloc)((void**)&dA, 2 * N * 4));
  GC(GPU(Malloc)((void**)&dB, 2 * N * 4));
  ncclComm_t parent;
  NC(ncclCommInitRank(&parent, 2, id, g_rank));
  check_pair(parent, g_rank, "parent");
  check_two_streams(parent);
  // same color, keys reversed: the new ranks swap
  ncclComm_t child = nullptr;
  NC(ncclCommSplit(parent, 7, 1 - g_rank, &child, nullptr));
  int cr = -1, cn = 0;
  NC(ncclCommUserRank(child, &cr));
  NC(ncclCommCount(child, &cn));
  expect(child && cn == 2 && cr == 1 - g_rank, "split, same color, keys reversed: 2 ranks, rank swapped");
  for (int round = 0; round < 3; round++) {  // parent and child in turn
    check_pair(child, 1 - g_rank, "child");
    check_pair(parent, g_rank, "parent again");
  }
  // different colors: one rank each
  ncclComm_t solo = nullptr;
  NC(ncclCommSplit(parent, 10 + g_rank, 0, &solo, nullptr));
  expect(solo != nullptr, "split, different colors: a communicator each");
  check_single(solo, "split solo");
  // NOCOLOR on rank 1, a color on rank 0: rank 0 alone, rank 1 none
  ncclComm_t nc = nullptr;
  NC(ncclCommSplit(parent, g_rank == 1 ? NCCL_SPLIT_NOCOLOR : 3, 0, &nc, nullptr));
  expect(g_rank == 1 ? nc == nullptr : nc != nullptr, "split with NCCL_SPLIT_NOCOLOR on rank 1");
  if (nc) check_single(nc, "split rank 0 alone");
  // ncclCommInitRank with one rank
  ncclUniqueId id1;
  NC(ncclGetUniqueId(&id1));
  ncclComm_t one;
  NC(ncclCommInitRank(&one, 1, id1, 0));
  check_single(one, "init with 1 rank");
  check_pair(child, 1 - g_rank, "child after all that");
  NC(ncclCommDestroy(one));
  if (nc) NC(ncclCommDestroy(nc));
  NC(ncclCommDestroy(solo));
  NC(ncclCommDestroy(child));
  check_pair(parent, g_rank, "parent after the child's destroy");
  NC(ncclCommDestroy(parent));
  printf("rank %d: %s\n", g_rank, g_fails ? "FAIL" : "PASS");
  return g_fails ? 1 : 0;
}
