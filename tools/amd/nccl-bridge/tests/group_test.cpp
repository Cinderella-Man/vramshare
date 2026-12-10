// group_test: the NCCL API over any number of ranks, one process per card, NVIDIA and AMD mixed (the bridge's multi.h).
// The same source for both: nvcc -x cu ... -L. -l:libnccl.so.2 ; hipcc -x hip ... -L. -l:librccl.so.1
// usage: RANK=r WORLD_SIZE=n group_test <id file> [quick]
//   Rank 0 writes the unique id to <id file>, the others wait for it. Every result is compared with values computed
//   on the host (small integers, so every type's sum is exact), on every rank. Then the time of an fp32 all-reduce.
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
typedef hipStream_t gpuStream_t;
typedef hipDeviceProp_t gpuProp;
#define GPU(x) hip##x
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
typedef cudaStream_t gpuStream_t;
typedef cudaDeviceProp gpuProp;
#define GPU(x) cuda##x
#endif
#include "../xccl_api.h"

extern "C" {
ncclResult_t ncclGetUniqueId(ncclUniqueId*);
ncclResult_t ncclCommInitRank(ncclComm_t*, int, ncclUniqueId, int);
ncclResult_t ncclCommDestroy(ncclComm_t);
ncclResult_t ncclCommAbort(ncclComm_t);
ncclResult_t ncclCommSplit(ncclComm_t, int, int, ncclComm_t*, ncclConfig_t*);
ncclResult_t ncclCommCount(const ncclComm_t, int*);
ncclResult_t ncclCommUserRank(const ncclComm_t, int*);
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
ncclResult_t ncclAllToAllv(const void*, const size_t[], const size_t[], void*, const size_t[], const size_t[], ncclDataType_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclGather(const void*, void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t*, void*, ncclDataType_t, ncclScalarResidence_t, ncclComm_t);
ncclResult_t ncclRedOpDestroy(ncclRedOp_t, ncclComm_t);
}

#define NC(x)                                                                                        \
  do {                                                                                               \
    ncclResult_t r_ = (x);                                                                           \
    if (r_ != ncclSuccess) { fprintf(stderr, "[rank %d] %s:%d %s: %s\n", g_rank, __FILE__, __LINE__, #x, ncclGetErrorString(r_)); exit(2); } \
  } while (0)
#define GC(x)                                                                                        \
  do {                                                                                               \
    auto e_ = (x);                                                                                   \
    if (e_ != GPU(Success)) { fprintf(stderr, "[rank %d] %s:%d %s: %s\n", g_rank, __FILE__, __LINE__, #x, GPU(GetErrorString)(e_)); exit(2); } \
  } while (0)

static int g_rank = 0, g_n = 1;
static ncclComm_t g_comm;
extern "C" int xccl_host_group(ncclComm_t) __attribute__((weak));  // the bridge's (absent in a vendor's library)
static gpuStream_t g_st;
static long g_checks = 0, g_failed = 0;

// host side of each type: stored as raw bytes, values as double
static size_t tsize(ncclDataType_t t) {
  switch (t) {
    case ncclInt8: case ncclUint8: return 1;
    case ncclFloat16: case ncclBfloat16: return 2;
    case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
    default: return 8;
  }
}
static void put(std::vector<char>& b, size_t i, ncclDataType_t t, double v) {
  char* p = b.data() + i * tsize(t);
  switch (t) {
    case ncclInt8: { int8_t x = (int8_t)v; memcpy(p, &x, 1); break; }
    case ncclUint8: { uint8_t x = (uint8_t)v; memcpy(p, &x, 1); break; }
    case ncclInt32: { int32_t x = (int32_t)v; memcpy(p, &x, 4); break; }
    case ncclUint32: { uint32_t x = (uint32_t)v; memcpy(p, &x, 4); break; }
    case ncclInt64: { int64_t x = (int64_t)v; memcpy(p, &x, 8); break; }
    case ncclUint64: { uint64_t x = (uint64_t)v; memcpy(p, &x, 8); break; }
    case ncclFloat32: { float x = (float)v; memcpy(p, &x, 4); break; }
    case ncclFloat64: memcpy(p, &v, 8); break;
    case ncclFloat16: { __half x = __float2half((float)v); memcpy(p, &x, 2); break; }
    case ncclBfloat16: { float f = (float)v; uint32_t u; memcpy(&u, &f, 4); uint16_t h = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); memcpy(p, &h, 2); break; }
    default: break;
  }
}
static double get(const std::vector<char>& b, size_t i, ncclDataType_t t) {
  const char* p = b.data() + i * tsize(t);
  switch (t) {
    case ncclInt8: { int8_t x; memcpy(&x, p, 1); return x; }
    case ncclUint8: { uint8_t x; memcpy(&x, p, 1); return x; }
    case ncclInt32: { int32_t x; memcpy(&x, p, 4); return x; }
    case ncclUint32: { uint32_t x; memcpy(&x, p, 4); return x; }
    case ncclInt64: { int64_t x; memcpy(&x, p, 8); return (double)x; }
    case ncclUint64: { uint64_t x; memcpy(&x, p, 8); return (double)x; }
    case ncclFloat32: { float x; memcpy(&x, p, 4); return x; }
    case ncclFloat64: { double x; memcpy(&x, p, 8); return x; }
    case ncclFloat16: { __half x; memcpy(&x, p, 2); return __half2float(x); }
    case ncclBfloat16: { uint16_t h; memcpy(&h, p, 2); uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
    default: return 0;
  }
}
static const char* tname(ncclDataType_t t) {
  switch (t) {
    case ncclInt8: return "int8"; case ncclUint8: return "uint8"; case ncclInt32: return "int32"; case ncclUint32: return "uint32";
    case ncclInt64: return "int64"; case ncclUint64: return "uint64"; case ncclFloat16: return "fp16"; case ncclFloat32: return "fp32";
    case ncclFloat64: return "fp64"; case ncclBfloat16: return "bf16"; default: return "?";
  }
}
// small integers: every sum over the ranks stays exact in every type (bf16: 8 bits)
static double val(int r, size_t i, ncclDataType_t t) {
  if (t == ncclBfloat16 || t == ncclInt8 || t == ncclUint8) return (double)((i * 7 + r * 3) % 9);
  return (double)((i * 13 + r * 29) % 61);
}

struct Buf {
  void* d = nullptr;
  size_t bytes = 0;
  explicit Buf(size_t b) : bytes(b) { GC(GPU(Malloc)(&d, b ? b : 1)); }
  ~Buf() { (void)GPU(Free)(d); }
  void up(const std::vector<char>& h) { GC(GPU(Memcpy)(d, h.data(), bytes, GPU(MemcpyHostToDevice))); }
  std::vector<char> down() { std::vector<char> h(bytes); GC(GPU(Memcpy)(h.data(), d, bytes, GPU(MemcpyDeviceToHost))); return h; }
};

static void report(const char* what, size_t wrong, size_t total) {
  g_checks++;
  if (wrong) g_failed++;
  if (wrong || getenv("GT_VERBOSE")) printf("[rank %d] %-58s %s (%zu of %zu wrong)\n", g_rank, what, wrong ? "FAIL" : "ok", wrong, total);
}
static size_t compare(const std::vector<char>& got, ncclDataType_t t, size_t n, const std::function<double(size_t)>& want, double tol = 0) {
  size_t wrong = 0;
  for (size_t i = 0; i < n; i++) {
    double g = get(got, i, t), w = want(i);
    if (tol ? fabs(g - w) > tol * std::max(1.0, fabs(w)) : g != w) {
      if (wrong < 3 && getenv("GT_VERBOSE")) printf("[rank %d]   [%zu] got %g want %g\n", g_rank, i, g, w);
      wrong++;
    }
  }
  return wrong;
}

static void t_allreduce(ncclDataType_t t, ncclRedOp_t op, size_t n, bool inPlace) {
  std::vector<char> h(n * tsize(t));
  auto in = [&](int r, size_t i) { return op == ncclProd ? 1.0 + ((i + r) % 2) : val(r, i, t); };
  for (size_t i = 0; i < n; i++) put(h, i, t, in(g_rank, i));
  Buf s(h.size()), d(h.size());
  s.up(h);
  NC(ncclAllReduce(s.d, inPlace ? s.d : d.d, n, t, op, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  auto got = (inPlace ? s : d).down();
  const char* on[] = {"sum", "prod", "max", "min", "avg"};
  size_t w = compare(got, t, n, [&](size_t i) {
    double a = in(0, i);
    for (int r = 1; r < g_n; r++) {
      double v = in(r, i);
      if (op == ncclSum || op == ncclAvg) a += v; else if (op == ncclProd) a *= v; else if (op == ncclMax) a = std::max(a, v); else a = std::min(a, v);
    }
    return op == ncclAvg ? a / g_n : a;
  }, op == ncclAvg ? (t == ncclFloat16 || t == ncclBfloat16 ? 1e-2 : 1e-6) : 0);
  char what[128];
  snprintf(what, sizeof what, "all-reduce %s %s %zu %s", on[op], tname(t), n, inPlace ? "in place" : "out of place");
  report(what, w, n);
}

static void t_premul(size_t n) {
  float scale = 0.5f;
  ncclRedOp_t op;
  NC(ncclRedOpCreatePreMulSum(&op, &scale, ncclFloat32, ncclScalarHostImmediate, g_comm));
  std::vector<char> h(n * 4);
  for (size_t i = 0; i < n; i++) put(h, i, ncclFloat32, val(g_rank, i, ncclFloat32));
  Buf s(h.size()), d(h.size());
  s.up(h);
  NC(ncclAllReduce(s.d, d.d, n, ncclFloat32, op, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  NC(ncclRedOpDestroy(op, g_comm));
  size_t w = compare(d.down(), ncclFloat32, n, [&](size_t i) { double a = 0; for (int r = 0; r < g_n; r++) a += 0.5 * val(r, i, ncclFloat32); return a; });
  char what[96];
  snprintf(what, sizeof what, "all-reduce premul-sum(0.5) fp32 %zu", n);
  report(what, w, n);
}

static void t_broadcast(ncclDataType_t t, size_t n, int root) {
  std::vector<char> h(n * tsize(t), 0);
  if (g_rank == root) for (size_t i = 0; i < n; i++) put(h, i, t, val(root, i, t));
  Buf s(h.size()), d(h.size());
  s.up(h);
  std::vector<char> z(h.size(), 0);
  d.up(z);
  NC(ncclBroadcast(s.d, d.d, n, t, root, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  size_t w = compare(d.down(), t, n, [&](size_t i) { return val(root, i, t); });
  char what[96];
  snprintf(what, sizeof what, "broadcast %s %zu from rank %d", tname(t), n, root);
  report(what, w, n);
}

static void t_reduce(size_t n, int root) {
  std::vector<char> h(n * 4);
  for (size_t i = 0; i < n; i++) put(h, i, ncclFloat32, val(g_rank, i, ncclFloat32));
  Buf s(h.size()), d(h.size());
  s.up(h);
  NC(ncclReduce(s.d, d.d, n, ncclFloat32, ncclSum, root, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  if (g_rank != root) return;
  size_t w = compare(d.down(), ncclFloat32, n, [&](size_t i) { double a = 0; for (int r = 0; r < g_n; r++) a += val(r, i, ncclFloat32); return a; });
  char what[96];
  snprintf(what, sizeof what, "reduce sum fp32 %zu to rank %d", n, root);
  report(what, w, n);
}

static void t_allgather(ncclDataType_t t, size_t n, bool inPlace) {
  const size_t ts = tsize(t);
  std::vector<char> h(n * ts);
  for (size_t i = 0; i < n; i++) put(h, i, t, val(g_rank, i, t));
  Buf s(h.size()), d(h.size() * g_n);
  const void* src = s.d;
  if (inPlace) {  // the send buffer is this rank's block of the output
    std::vector<char> all(h.size() * g_n, 0);
    memcpy(all.data() + g_rank * h.size(), h.data(), h.size());
    d.up(all);
    src = (char*)d.d + g_rank * h.size();
  } else {
    s.up(h);
  }
  NC(ncclAllGather(src, d.d, n, t, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  size_t w = compare(d.down(), t, n * g_n, [&](size_t i) { return val((int)(i / n), i % n, t); });
  char what[96];
  snprintf(what, sizeof what, "all-gather %s %zu a rank %s", tname(t), n, inPlace ? "in place" : "out of place");
  report(what, w, n * g_n);
}

static void t_reducescatter(ncclDataType_t t, size_t n) {
  std::vector<char> h(n * g_n * tsize(t));
  for (size_t i = 0; i < n * g_n; i++) put(h, i, t, val(g_rank, i, t));
  Buf s(h.size()), d(n * tsize(t));
  s.up(h);
  NC(ncclReduceScatter(s.d, d.d, n, t, ncclSum, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  size_t w = compare(d.down(), t, n, [&](size_t i) { double a = 0; for (int r = 0; r < g_n; r++) a += val(r, g_rank * n + i, t); return a; });
  char what[96];
  snprintf(what, sizeof what, "reduce-scatter sum %s %zu a rank", tname(t), n);
  report(what, w, n);
}

static void t_reducescatter_op(size_t n, bool avg) {  // FSDP's: an average, or a premul sum of 0.5, fp32
  std::vector<char> h(n * g_n * 4);
  for (size_t i = 0; i < n * g_n; i++) put(h, i, ncclFloat32, val(g_rank, i, ncclFloat32));
  Buf s(h.size()), d(n * 4);
  s.up(h);
  ncclRedOp_t op = ncclAvg;
  float half = 0.5f;
  if (!avg) NC(ncclRedOpCreatePreMulSum(&op, &half, ncclFloat32, ncclScalarHostImmediate, g_comm));
  NC(ncclReduceScatter(s.d, d.d, n, ncclFloat32, op, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  if (!avg) NC(ncclRedOpDestroy(op, g_comm));
  size_t w = compare(d.down(), ncclFloat32, n, [&](size_t i) {
    double a = 0;
    for (int r = 0; r < g_n; r++) a += val(r, g_rank * n + i, ncclFloat32);
    return avg ? a / g_n : a * 0.5;
  }, avg ? 1e-6 : 0);
  char what[96];
  snprintf(what, sizeof what, "reduce-scatter %s fp32 %zu a rank", avg ? "avg" : "premul-sum(0.5)", n);
  report(what, w, n);
}

static void t_ring(size_t n, int shift) {  // every rank sends to rank + shift, receives from rank - shift, in one group
  const int to = (g_rank + shift) % g_n, from = (g_rank - shift + g_n) % g_n;
  std::vector<char> h(n * 4);
  for (size_t i = 0; i < n; i++) put(h, i, ncclFloat32, val(g_rank, i, ncclFloat32));
  Buf s(h.size()), d(h.size());
  s.up(h);
  NC(ncclGroupStart());
  NC(ncclSend(s.d, n, ncclFloat32, to, g_comm, g_st));
  NC(ncclRecv(d.d, n, ncclFloat32, from, g_comm, g_st));
  NC(ncclGroupEnd());
  GC(GPU(StreamSynchronize)(g_st));
  size_t w = compare(d.down(), ncclFloat32, n, [&](size_t i) { return val(from, i, ncclFloat32); });
  char what[96];
  snprintf(what, sizeof what, "send/receive fp32 %zu, rank + %d", n, shift);
  report(what, w, n);
}

static void t_alltoall(size_t n) {
  std::vector<char> h(n * g_n * 4);
  for (int p = 0; p < g_n; p++) for (size_t i = 0; i < n; i++) put(h, p * n + i, ncclFloat32, val(g_rank, i, ncclFloat32) + 100 * p);
  Buf s(h.size()), d(h.size());
  s.up(h);
  NC(ncclAllToAll(s.d, d.d, n, ncclFloat32, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  size_t w = compare(d.down(), ncclFloat32, n * g_n, [&](size_t i) { int from = (int)(i / n); return val(from, i % n, ncclFloat32) + 100 * g_rank; });
  char what[96];
  snprintf(what, sizeof what, "all-to-all fp32 %zu a pair", n);
  report(what, w, n * g_n);
}

static void t_alltoallv() {  // rank r sends (r + p + 1) * 10 elements to rank p
  std::vector<size_t> sc(g_n), sd(g_n), rc(g_n), rd(g_n);
  size_t so = 0, ro = 0;
  for (int p = 0; p < g_n; p++) {
    sc[p] = (g_rank + p + 1) * 10; sd[p] = so; so += sc[p];
    rc[p] = (p + g_rank + 1) * 10; rd[p] = ro; ro += rc[p];
  }
  std::vector<char> h(so * 4);
  for (int p = 0; p < g_n; p++) for (size_t i = 0; i < sc[p]; i++) put(h, sd[p] + i, ncclFloat32, 1000 * g_rank + 10 * p + (i % 10));
  Buf s(h.size()), d(ro * 4);
  s.up(h);
  NC(ncclAllToAllv(s.d, sc.data(), sd.data(), d.d, rc.data(), rd.data(), ncclFloat32, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  auto got = d.down();
  size_t w = 0;
  for (int p = 0; p < g_n; p++) for (size_t i = 0; i < rc[p]; i++) w += get(got, rd[p] + i, ncclFloat32) != 1000 * p + 10 * g_rank + (double)(i % 10);
  report("all-to-all-v fp32, uneven counts", w, ro);
}

static void t_gather(size_t n, int root) {
  std::vector<char> h(n * 4);
  for (size_t i = 0; i < n; i++) put(h, i, ncclFloat32, val(g_rank, i, ncclFloat32));
  Buf s(h.size()), d(h.size() * g_n);
  s.up(h);
  NC(ncclGather(s.d, d.d, n, ncclFloat32, root, g_comm, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  if (g_rank != root) return;
  size_t w = compare(d.down(), ncclFloat32, n * g_n, [&](size_t i) { return val((int)(i / n), i % n, ncclFloat32); });
  char what[96];
  snprintf(what, sizeof what, "gather fp32 %zu a rank to rank %d", n, root);
  report(what, w, n * g_n);
}

// all-reduces captured in a graph (vLLM's decode), replayed with new inputs: a small one (the leaders' way) and a large
// one (slices, overlapped on the library's own streams, forked and joined inside the capture)
static void t_graph() {
  const size_t ns = 1000, nl = (4u << 20) + 7;
  Buf a(ns * 4), b(nl * 4);
  gpuStream_t cs;
  GC(GPU(StreamCreateWithFlags)(&cs, GPU(StreamNonBlocking)));
  // a warm-up outside the capture (the library's streams and buffers are made here)
  NC(ncclAllReduce(a.d, a.d, ns, ncclFloat32, ncclSum, g_comm, cs));
  NC(ncclAllReduce(b.d, b.d, nl, ncclFloat32, ncclSum, g_comm, cs));
  GC(GPU(StreamSynchronize)(cs));
  GPU(Graph_t) g;
  GPU(GraphExec_t) ge;
  GC(GPU(StreamBeginCapture)(cs, GPU(StreamCaptureModeRelaxed)));
  NC(ncclAllReduce(a.d, a.d, ns, ncclFloat32, ncclSum, g_comm, cs));
  NC(ncclAllReduce(b.d, b.d, nl, ncclFloat32, ncclSum, g_comm, cs));
  GC(GPU(StreamEndCapture)(cs, &g));
#if defined(__HIPCC__)
  GC(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
#else
  GC(cudaGraphInstantiate(&ge, g, 0));
#endif
  size_t wrong = 0, total = 0;
  for (int rep = 0; rep < 5; rep++) {
    std::vector<char> ha(ns * 4), hb(nl * 4);
    for (size_t i = 0; i < ns; i++) put(ha, i, ncclFloat32, val(g_rank, i + rep, ncclFloat32));
    for (size_t i = 0; i < nl; i++) put(hb, i, ncclFloat32, val(g_rank, i + 3 * rep, ncclFloat32));
    a.up(ha);
    b.up(hb);
    GC(GPU(GraphLaunch)(ge, cs));
    GC(GPU(StreamSynchronize)(cs));
    wrong += compare(a.down(), ncclFloat32, ns, [&](size_t i) { double x = 0; for (int r = 0; r < g_n; r++) x += val(r, i + rep, ncclFloat32); return x; });
    wrong += compare(b.down(), ncclFloat32, nl, [&](size_t i) { double x = 0; for (int r = 0; r < g_n; r++) x += val(r, i + 3 * rep, ncclFloat32); return x; });
    total += ns + nl;
  }
  GC(GPU(GraphExecDestroy)(ge));
  GC(GPU(GraphDestroy)(g));
  GC(GPU(StreamDestroy)(cs));
  report("all-reduces in a captured graph (1000 and 4 M + 7 floats), 5 replays", wrong, total);
}

static void t_split() {  // two colors: even and odd ranks; reversed keys
  ncclComm_t sub = nullptr;
  NC(ncclCommSplit(g_comm, g_rank % 2, -g_rank, &sub, nullptr));
  int sn = 0, sr = 0;
  NC(ncclCommCount(sub, &sn));
  NC(ncclCommUserRank(sub, &sr));
  std::vector<int> members;
  for (int r = g_n - 1; r >= 0; r--) if (r % 2 == g_rank % 2) members.push_back(r);
  size_t n = 4096;
  std::vector<char> h(n * 4);
  for (size_t i = 0; i < n; i++) put(h, i, ncclFloat32, val(g_rank, i, ncclFloat32));
  Buf s(h.size());
  s.up(h);
  NC(ncclAllReduce(s.d, s.d, n, ncclFloat32, ncclSum, sub, g_st));
  GC(GPU(StreamSynchronize)(g_st));
  size_t w = compare(s.down(), ncclFloat32, n, [&](size_t i) { double a = 0; for (int r : members) a += val(r, i, ncclFloat32); return a; });
  w += sn != (int)members.size() || members[sr] != g_rank;
  char what[96];
  snprintf(what, sizeof what, "split by rank %% 2 (%d ranks, new rank %d), all-reduce", sn, sr);
  report(what, w, n);
  NC(ncclCommDestroy(sub));
}

int main(int argc, char** argv) {
  g_rank = atoi(getenv("RANK") ? getenv("RANK") : "0");
  g_n = atoi(getenv("WORLD_SIZE") ? getenv("WORLD_SIZE") : "2");
  if (argc < 2) { fprintf(stderr, "usage: RANK=r WORLD_SIZE=n %s <id file> [quick]\n", argv[0]); return 2; }
  const bool quick = argc > 2 && strcmp(argv[2], "quick") == 0;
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
    for (int i = 0; i < 1200 && !(f = fopen(argv[1], "rb")); i++) usleep(100000);
    if (!f || fread(&id, sizeof id, 1, f) != 1) { fprintf(stderr, "no id in %s\n", argv[1]); return 2; }
    fclose(f);
  }
  GC(GPU(StreamCreate)(&g_st));
  auto t0 = std::chrono::steady_clock::now();
  NC(ncclCommInitRank(&g_comm, g_n, id, g_rank));
  const double initS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  gpuProp prop;
  int dev = 0;
  GC(GPU(GetDevice)(&dev));
  GC(GPU(GetDeviceProperties)(&prop, dev));
  printf("[rank %d] %s, communicator of %d ranks up in %.2f s\n", g_rank, prop.name, g_n, initS);
  fflush(stdout);

  if (getenv("GT_DIE")) {  // a crash: that rank exits at once; the others' calls must fail within seconds, not hang
    const int d = atoi(getenv("GT_DIE"));
    if (g_rank == d) { usleep(500000); printf("[rank %d] exiting without destroying the communicator\n", g_rank); fflush(stdout); _exit(9); }
    Buf z(16 << 20);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; i++) {
      ncclResult_t r = ncclAllReduce(z.d, z.d, 4 << 20, ncclFloat32, ncclSum, g_comm, g_st);
      GPU(Error_t) e = GPU(StreamSynchronize)(g_st);
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (r != ncclSuccess || e != GPU(Success)) {
        printf("[rank %d] after rank %d's exit: the call failed after %.1f s (%s)\n", g_rank, d, sec,
               r != ncclSuccess ? ncclGetErrorString(r) : GPU(GetErrorString)(e));
        return 3;
      }
    }
    printf("[rank %d] after rank %d's exit: 2000 calls without an error (it was not noticed)\n", g_rank, d);
    return 4;
  }
  std::vector<size_t> sizes = quick ? std::vector<size_t>{1, 1000, 65536} : std::vector<size_t>{1, 1000, 262144, (4u << 20) + 3};
  for (ncclDataType_t t : {ncclFloat32, ncclFloat16, ncclBfloat16, ncclInt32, ncclInt64, ncclFloat64, ncclInt8})
    for (size_t n : sizes) {
      t_allreduce(t, ncclSum, n, false);
      t_allreduce(t, ncclSum, n, true);
    }
  for (ncclRedOp_t op : {ncclMax, ncclMin, ncclProd, ncclAvg})
    for (size_t n : sizes) t_allreduce(ncclFloat32, op, n, true);
  t_allreduce(ncclBfloat16, ncclAvg, 65536, true);
  t_premul(100000);
  for (int root = 0; root < g_n; root++) {
    t_broadcast(ncclFloat32, 1000, root);
    t_broadcast(ncclUint8, 3 << 20, root);
    t_reduce(100000, root);
    t_gather(1000, root);
  }
  for (size_t n : sizes) {
    t_allgather(ncclFloat32, n, false);
    t_allgather(ncclFloat32, n, true);
    t_reducescatter(ncclFloat32, n);
  }
  t_allgather(ncclInt8, 12345, false);
  t_reducescatter(ncclBfloat16, 4096);
  for (size_t n : {(size_t)4096, (size_t)(3u << 20) + 5}) { t_reducescatter_op(n, true); t_reducescatter_op(n, false); }
  t_allgather(ncclBfloat16, (3u << 20) + 7, true);
  for (int shift = 1; shift < g_n; shift++) { t_ring(1, shift); t_ring(1 << 20, shift); }
  t_alltoall(1000);
  t_alltoall(1 << 18);
  t_alltoallv();
  // no graph capture where a class talks through system RAM (the bridge says so), or with GT_NOGRAPH
  const bool hostg = xccl_host_group && xccl_host_group(g_comm);
  if (hostg || getenv("GT_NOGRAPH")) printf("[rank %d] graph capture: skipped (%s)\n", g_rank, hostg ? "a class talks through system RAM" : "GT_NOGRAPH");
  else t_graph();
  if (hostg) {  // a type the host group can't combine is refused on every rank (no rank left at a barrier); then it still works
    Buf z(8);
    const ncclResult_t r = ncclAllReduce(z.d, z.d, 1, ncclFloat8e4m3, ncclSum, g_comm, g_st);
    report("fp8 all-reduce refused (a class through system RAM)", r == ncclSuccess ? 1 : 0, 1);
    t_allreduce(ncclFloat32, ncclSum, 1000, true);
  }
  t_split();

  printf("[rank %d] correctness: %ld checks, %ld failed\n", g_rank, g_checks, g_failed);
  fflush(stdout);

  // time: fp32 all-reduce, out of place
  printf("[rank %d] %12s %14s %10s\n", g_rank, "bytes", "allreduce us", "GB/s");
  for (size_t bytes : quick ? std::vector<size_t>{1 << 20, 16 << 20} : std::vector<size_t>{4, 65536, 1 << 20, 16 << 20, 64 << 20}) {
    size_t n = bytes / 4;
    Buf s(bytes), d(bytes);
    for (int i = 0; i < 3; i++) NC(ncclAllReduce(s.d, d.d, n, ncclFloat32, ncclSum, g_comm, g_st));
    GC(GPU(StreamSynchronize)(g_st));
    const int it = bytes >= (16 << 20) ? 10 : 50;
    auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < it; i++) NC(ncclAllReduce(s.d, d.d, n, ncclFloat32, ncclSum, g_comm, g_st));
    GC(GPU(StreamSynchronize)(g_st));
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / it;
    printf("[rank %d] %12zu %14.1f %10.2f\n", g_rank, bytes, us, bytes / us / 1e3);
  }
  if (getenv("GT_ABORT")) {  // PyTorch's watchdog path: abort after calls, then a late call must fail, not crash
    NC(ncclCommAbort(g_comm));
    Buf z(4096);
    ncclResult_t r = ncclAllReduce(z.d, z.d, 1024, ncclFloat32, ncclSum, g_comm, g_st);
    report("a call after ncclCommAbort fails cleanly", r == ncclSuccess, 1);
    printf("[rank %d] after abort: %s\n", g_rank, ncclGetErrorString(r));
  } else {
    NC(ncclCommDestroy(g_comm));
  }
  printf("[rank %d] %s\n", g_rank, g_failed ? "FAILED" : "ALL OK");
  return g_failed ? 1 : 0;
}
