// xccl_test: correctness and speed of the NCCL API across one CUDA rank and one HIP rank.
// The same source for both: nvcc -x cu ... -L. -l:libnccl.so.2 ; hipcc -x hip ... -L. -l:librccl.so.1
// usage: RANK=0|1 xccl_test <id file> [quick]
//   Rank 0 writes the unique id to <id file>, rank 1 waits for it. Every check compares with values computed on the
//   host (inputs are small integers, so every type's result is exact), then the two ranks compare a hash of every
//   output through the library itself (an all-gather), so "same bits on both cards" is checked too.
#include <unistd.h>

#include <chrono>
#include <cmath>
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
#define GPU(x) hip##x
#elif defined(SYCL_LANGUAGE_VERSION)  // the Intel build (icpx -fsycl): sycl_gpu.h answers the CUDA calls
#include "../sycl_gpu.h"
typedef syclStream_t gpuStream_t;
#define GPU(x) sycl##x
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
typedef cudaStream_t gpuStream_t;
#define GPU(x) cuda##x
#endif
#include "../xccl_api.h"

extern "C" {
ncclResult_t ncclGetVersion(int*);
ncclResult_t ncclGetUniqueId(ncclUniqueId*);
ncclResult_t ncclCommInitRank(ncclComm_t*, int, ncclUniqueId, int);
ncclResult_t ncclCommDestroy(ncclComm_t);
const char* ncclGetErrorString(ncclResult_t);
ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclBroadcast(const void*, void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclAllGather(const void*, void*, size_t, ncclDataType_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclReduceScatter(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclGroupStart();
ncclResult_t ncclGroupEnd();
ncclResult_t ncclAllToAll(const void*, void*, size_t, ncclDataType_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t*, void*, ncclDataType_t, ncclScalarResidence_t, ncclComm_t);
ncclResult_t ncclRedOpDestroy(ncclRedOp_t, ncclComm_t);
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

static int g_rank;
static ncclComm_t g_comm;
static gpuStream_t g_st;
static int g_fails = 0, g_checks = 0;

// host-side element conversion for the types under test
static size_t tsize(ncclDataType_t t) {
  switch (t) { case ncclInt8: case ncclUint8: return 1; case ncclFloat16: case ncclBfloat16: return 2;
    case ncclInt32: case ncclUint32: case ncclFloat32: return 4; default: return 8; }
}
static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __half h; memcpy(&h, &u, 2); return __half2float(h); }
static void put(ncclDataType_t t, void* b, size_t i, double v) {
  switch (t) {
    case ncclInt8: ((int8_t*)b)[i] = (int8_t)v; break;
    case ncclUint8: ((uint8_t*)b)[i] = (uint8_t)v; break;
    case ncclInt32: ((int32_t*)b)[i] = (int32_t)v; break;
    case ncclUint32: ((uint32_t*)b)[i] = (uint32_t)v; break;
    case ncclInt64: ((int64_t*)b)[i] = (int64_t)v; break;
    case ncclUint64: ((uint64_t*)b)[i] = (uint64_t)v; break;
    case ncclFloat16: ((uint16_t*)b)[i] = f2h((float)v); break;
    case ncclFloat32: ((float*)b)[i] = (float)v; break;
    case ncclFloat64: ((double*)b)[i] = v; break;
    case ncclBfloat16: { float f = (float)v; uint32_t u; memcpy(&u, &f, 4); ((uint16_t*)b)[i] = (uint16_t)(u >> 16); break; }
    default: break;
  }
}
static double get(ncclDataType_t t, const void* b, size_t i) {
  switch (t) {
    case ncclInt8: return ((const int8_t*)b)[i];
    case ncclUint8: return ((const uint8_t*)b)[i];
    case ncclInt32: return ((const int32_t*)b)[i];
    case ncclUint32: return ((const uint32_t*)b)[i];
    case ncclInt64: return (double)((const int64_t*)b)[i];
    case ncclUint64: return (double)((const uint64_t*)b)[i];
    case ncclFloat16: return h2f(((const uint16_t*)b)[i]);
    case ncclFloat32: return ((const float*)b)[i];
    case ncclFloat64: return ((const double*)b)[i];
    case ncclBfloat16: { uint32_t u = (uint32_t)((const uint16_t*)b)[i] << 16; float f; memcpy(&f, &u, 4); return f; }
    default: return 0;
  }
}
static bool is_unsigned(ncclDataType_t t) { return t == ncclUint8 || t == ncclUint32 || t == ncclUint64; }
// rank r's input element i: small integers (unsigned types: 0..12), exact in every type and after any op
static double val(ncclDataType_t t, int r, size_t i, uint32_t seed) {
  int v = (int)((i * 7 + r * 3 + seed * 5) % 13);
  return is_unsigned(t) ? v : v - 6;
}
static double opv(int op, double a, double b) {
  switch (op) { case ncclSum: return a + b; case ncclProd: return a * b; case ncclMax: return a > b ? a : b;
    case ncclMin: return a < b ? a : b; default: return (a + b) / 2; }
}
static uint64_t fnv(const void* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)p)[i]) * 1099511628211ull;
  return h;
}

struct Buf {
  void* d = nullptr;
  std::vector<unsigned char> h;
  size_t bytes = 0;
  explicit Buf(size_t b) : h(b), bytes(b) { GC(GPU(Malloc)(&d, b ? b : 1)); }
  ~Buf() { (void)GPU(Free)(d); }
  void up() {  // a pageable copy may return before its DMA lands; our stream doesn't wait for it
    GC(GPU(Memcpy)(d, h.data(), bytes, GPU(MemcpyHostToDevice)));
    GC(GPU(DeviceSynchronize)());
  }
  void down() { GC(GPU(StreamSynchronize)(g_st)); GC(GPU(Memcpy)(h.data(), d, bytes, GPU(MemcpyDeviceToHost))); }
};

// compares a hash of `b` with the other rank's (same bits on both cards); only for results both ranks hold
static bool same_on_both(const Buf& b) {
  uint64_t mine = fnv(b.h.data(), b.bytes);
  uint64_t *dsend, *drecv, both[2];
  GC(GPU(Malloc)((void**)&dsend, 8));
  GC(GPU(Malloc)((void**)&drecv, 16));
  GC(GPU(Memcpy)(dsend, &mine, 8, GPU(MemcpyHostToDevice)));
  GC(GPU(DeviceSynchronize)());
  NC(ncclAllGather(dsend, drecv, 8, ncclUint8, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  GC(GPU(Memcpy)(both, drecv, 16, GPU(MemcpyDeviceToHost)));
  (void)GPU(Free)(dsend);
  (void)GPU(Free)(drecv);
  return both[0] == both[1];
}

static void report(const char* what, ncclDataType_t t, int op, size_t n, size_t wrong, bool same) {
  g_checks++;
  bool ok = !wrong && same;
  if (!ok) g_fails++;
  if (!ok || getenv("XTEST_VERBOSE"))
    printf("[rank %d] %-14s type %d op %d count %9zu: %zu wrong%s  %s\n", g_rank, what, t, op, n, wrong,
           same ? "" : ", DIFFERENT on the two cards", ok ? "ok" : "FAIL");
}

static void check_allreduce(ncclDataType_t t, int op, size_t n, uint32_t seed, bool inplace, bool premul) {
  size_t ts = tsize(t);
  Buf in(n * ts), out(n * ts);
  for (size_t i = 0; i < n; i++) put(t, in.h.data(), i, val(t, g_rank, i, seed));
  in.up();
  ncclRedOp_t rop = (ncclRedOp_t)op;
  double scale[2] = {0.5, 2.0};  // premul: rank 0 multiplies by 0.5, rank 1 by 2
  if (premul) {
    unsigned char sc[8];
    put(t, sc, 0, scale[g_rank]);
    NC(ncclRedOpCreatePreMulSum(&rop, sc, t, ncclScalarHostImmediate, g_comm));
  }
  NC(ncclAllReduce(in.d, inplace ? in.d : out.d, n, t, rop, g_comm, g_st));
  if (premul) NC(ncclRedOpDestroy(rop, g_comm));
  Buf& res = inplace ? in : out;
  res.down();
  size_t wrong = 0;
  for (size_t i = 0; i < n; i++) {
    double a = val(t, 0, i, seed), b = val(t, 1, i, seed);
    double e = premul ? a * scale[0] + b * scale[1] : opv(op, a, b);
    if (op == ncclAvg && !premul && (t != ncclFloat16 && t != ncclBfloat16 && t != ncclFloat32 && t != ncclFloat64))
      e = (double)(int64_t)((a + b) / 2);  // integer division, as NCCL does
    if (op == ncclAvg && !premul && is_unsigned(t)) e = std::floor((a + b) / 2);
    if (get(t, res.h.data(), i) != e) wrong++;
  }
  report(premul ? "allreduce*pre" : inplace ? "allreduce(ip)" : "allreduce", t, op, n, wrong, same_on_both(res));
}

static void check_moves(ncclDataType_t t, size_t n, uint32_t seed) {
  size_t ts = tsize(t);
  int peer = 1 - g_rank;
  {  // broadcast from each root
    for (int root = 0; root < 2; root++) {
      Buf in(n * ts), out(n * ts);
      for (size_t i = 0; i < n; i++) put(t, in.h.data(), i, val(t, g_rank, i, seed + root));
      in.up();
      NC(ncclBroadcast(in.d, out.d, n, t, root, g_comm, g_st));
      out.down();
      size_t wrong = 0;
      for (size_t i = 0; i < n; i++) wrong += get(t, out.h.data(), i) != val(t, root, i, seed + root);
      report(root ? "broadcast r1" : "broadcast r0", t, -1, n, wrong, same_on_both(out));
    }
  }
  {  // all-gather
    Buf in(n * ts), out(2 * n * ts);
    for (size_t i = 0; i < n; i++) put(t, in.h.data(), i, val(t, g_rank, i, seed));
    in.up();
    NC(ncclAllGather(in.d, out.d, n, t, g_comm, g_st));
    out.down();
    size_t wrong = 0;
    for (int r = 0; r < 2; r++)
      for (size_t i = 0; i < n; i++) wrong += get(t, out.h.data(), r * n + i) != val(t, r, i, seed);
    report("allgather", t, -1, n, wrong, same_on_both(out));
  }
  {  // send/receive both ways in one group, and all-to-all
    Buf in(n * ts), out(n * ts);
    for (size_t i = 0; i < n; i++) put(t, in.h.data(), i, val(t, g_rank, i, seed + 7));
    in.up();
    NC(ncclGroupStart());
    if (g_rank == 0) { NC(ncclSend(in.d, n, t, peer, g_comm, g_st)); NC(ncclRecv(out.d, n, t, peer, g_comm, g_st)); }
    else { NC(ncclRecv(out.d, n, t, peer, g_comm, g_st)); NC(ncclSend(in.d, n, t, peer, g_comm, g_st)); }
    NC(ncclGroupEnd());
    out.down();
    size_t wrong = 0;
    for (size_t i = 0; i < n; i++) wrong += get(t, out.h.data(), i) != val(t, peer, i, seed + 7);
    report("sendrecv", t, -1, n, wrong, true);
    Buf a2(2 * n * ts), o2(2 * n * ts);
    for (int b = 0; b < 2; b++)
      for (size_t i = 0; i < n; i++) put(t, a2.h.data(), b * n + i, val(t, g_rank * 2 + b, i, seed));
    a2.up();
    NC(ncclAllToAll(a2.d, o2.d, n, t, g_comm, g_st));
    o2.down();
    wrong = 0;
    for (int src = 0; src < 2; src++)
      for (size_t i = 0; i < n; i++) wrong += get(t, o2.h.data(), src * n + i) != val(t, src * 2 + g_rank, i, seed);
    report("alltoall", t, -1, n, wrong, true);
  }
}

static void check_reduce_scatter(ncclDataType_t t, int op, size_t n, uint32_t seed) {
  size_t ts = tsize(t);
  Buf in(2 * n * ts), out(n * ts);
  for (size_t i = 0; i < 2 * n; i++) put(t, in.h.data(), i, val(t, g_rank, i, seed));
  in.up();
  NC(ncclReduceScatter(in.d, out.d, n, t, (ncclRedOp_t)op, g_comm, g_st));
  out.down();
  size_t wrong = 0, shown = 0;
  for (size_t i = 0; i < n; i++) {
    size_t gi = g_rank * n + i;
    const double got = get(t, out.h.data(), i), want = opv(op, val(t, 0, gi, seed), val(t, 1, gi, seed));
    if (got != want && shown < 4 && (i < 4 || shown < 2 || i + 4 > n)) {  // what it holds instead: whose data, if any
      shown++;
      printf("[rank %d]   element %zu: got %.17g, want %.17g (mine %.17g, peer's %.17g)\n", g_rank, i, got, want,
             val(t, g_rank, gi, seed), val(t, 1 - g_rank, gi, seed));
    }
    wrong += got != want;
  }
  report("reducescatter", t, op, n, wrong, true);
  Buf r0(n * ts);  // reduce to root 1
  NC(ncclReduce(in.d, r0.d, n, t, (ncclRedOp_t)op, 1, g_comm, g_st));
  r0.down();
  wrong = 0;
  if (g_rank == 1)
    for (size_t i = 0; i < n; i++) wrong += get(t, r0.h.data(), i) != opv(op, val(t, 0, i, seed), val(t, 1, i, seed));
  report("reduce r1", t, op, n, wrong, true);
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F>
static double timed(int iters, F f) {
  for (int i = 0; i < 3; i++) f();
  GC(GPU(StreamSynchronize)(g_st));
  double t0 = now();
  for (int i = 0; i < iters; i++) f();
  GC(GPU(StreamSynchronize)(g_st));
  return (now() - t0) / iters;
}

int main(int argc, char** argv) {
  g_rank = atoi(getenv("RANK") ? getenv("RANK") : "0");
  bool quick = argc > 2 && strcmp(argv[2], "quick") == 0;
  GC(GPU(SetDevice)(0));
  GC(GPU(StreamCreateWithFlags)(&g_st, GPU(StreamNonBlocking)));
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
    if (!f || fread(&id, sizeof id, 1, f) != 1) { fprintf(stderr, "no id\n"); return 2; }
    fclose(f);
  }
  NC(ncclCommInitRank(&g_comm, 2, id, g_rank));
  if (g_rank == 1) unlink(argv[1]);
  printf("[rank %d] communicator up\n", g_rank);
  fflush(stdout);

  const ncclDataType_t types[] = {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat16, ncclFloat32, ncclFloat64, ncclBfloat16};
  const size_t sizes[] = {1, 3, 1000, 65537, 1u << 20, 3000001};
  double t0 = now();
  for (auto t : types)
    for (size_t n : sizes) {
      if (quick && n > 65537) continue;
      if (tsize(t) == 8 && n > (1u << 20)) continue;
      for (int op = 0; op < 5; op++) check_allreduce(t, op, n, (uint32_t)(n + op), false, false);
      check_allreduce(t, ncclSum, n, 11, true, false);
      if (t == ncclFloat16 || t == ncclFloat32 || t == ncclFloat64 || t == ncclBfloat16) check_allreduce(t, ncclSum, n, 12, false, true);
      check_moves(t, n, 3);
      for (int op = 0; op < 4; op++) check_reduce_scatter(t, op, n, (uint32_t)op);
    }
  ncclResult_t ae;
  NC(ncclCommGetAsyncError(g_comm, &ae));
  printf("[rank %d] correctness: %d checks, %d failed, async error %d, %.1f s\n", g_rank, g_checks, g_fails, ae, now() - t0);
  fflush(stdout);

  // speed: all-reduce fp32 and the moves, bytes per call -> time and bandwidth (algbw = bytes / time). The all-reduce
  // is in place (as PyTorch's); XTEST_OUT_OF_PLACE=1: into another buffer (as vLLM's)
  const bool oop = getenv("XTEST_OUT_OF_PLACE") && atoi(getenv("XTEST_OUT_OF_PLACE"));
  if (!quick) {
    printf("[rank %d] all-reduce %s\n", g_rank, oop ? "out of place" : "in place");
    printf("[rank %d] %12s %12s %12s %12s %12s %12s\n", g_rank, "bytes", "allreduce us", "GB/s", "allgather us", "sendrecv us", "GB/s(sr)");
    for (size_t b = 4; b <= (256u << 20); b *= 4) {
      size_t n = b / 4;
      Buf a(b), o(2 * b);
      int it = b <= (1 << 20) ? 200 : b <= (16 << 20) ? 20 : 5;
      double tar = timed(it, [&] { NC(ncclAllReduce(a.d, oop ? o.d : a.d, n, ncclFloat32, ncclSum, g_comm, g_st)); });
      double tag = timed(it, [&] { NC(ncclAllGather(a.d, o.d, n, ncclFloat32, g_comm, g_st)); });
      double tsr = timed(it, [&] {
        NC(ncclGroupStart());
        NC(ncclSend(a.d, n, ncclFloat32, 1 - g_rank, g_comm, g_st));
        NC(ncclRecv(o.d, n, ncclFloat32, 1 - g_rank, g_comm, g_st));
        NC(ncclGroupEnd());
      });
      printf("[rank %d] %12zu %12.1f %12.3f %12.1f %12.1f %12.3f\n", g_rank, b, tar * 1e6, b / tar / 1e9, tag * 1e6, tsr * 1e6, b / tsr / 1e9);
      fflush(stdout);
    }
  }
  NC(ncclCommDestroy(g_comm));
  printf("[rank %d] %s\n", g_rank, g_fails ? "FAIL" : "ALL OK");
  return g_fails ? 1 : 0;
}
