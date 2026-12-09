// one_process.cpp: both vendors in ONE process. Loads this library's CUDA build (libnccl.so.2) and its ROCm build
// (librccl.so.1) side by side, each with RTLD_LOCAL | RTLD_DEEPBIND so their ncclXxx symbols stay apart, plus the CUDA
// and HIP runtimes; thread 0 is rank 0 on the NVIDIA card, thread 1 rank 1 on the AMD card, one communicator.
// All-reduce (float sum, in place) at several sizes, every element checked on both cards, then the time per call.
// For a program that drives both cards itself; PyTorch and vLLM still run one process per card.
//
// Build: g++ -O2 -std=c++17 one_process.cpp -o one_process -ldl -lpthread
// Run:   ./one_process build-cuda/libnccl.so.2 build-hip/librccl.so.1 <ROCm lib folder>/libamdhip64.so
//        (with that folder in LD_LIBRARY_PATH; XCCL_TRANSPORT as for any other program)
#include <dlfcn.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

struct UniqueId { char internal[128]; };
typedef int (*GetUniqueId_t)(UniqueId*);
typedef int (*CommInitRank_t)(void**, int, UniqueId, int);
typedef int (*AllReduce_t)(const void*, void*, size_t, int, int, void*, void*);
typedef int (*CommDestroy_t)(void*);
typedef const char* (*GetErrorString_t)(int);
// the runtimes: the same five calls on both sides (cuda* / hip*)
typedef int (*SetDevice_t)(int);
typedef int (*Malloc_t)(void**, size_t);
typedef int (*Memcpy_t)(void*, const void*, size_t, int);  // kind: 1 host->device, 2 device->host (both APIs)
typedef int (*StreamCreate_t)(void**);
typedef int (*StreamSync_t)(void*);
typedef int (*Free_t)(void*);

struct Side {
  const char* name;
  void *lib = nullptr, *rt = nullptr;
  GetUniqueId_t getId; CommInitRank_t init; AllReduce_t allreduce; CommDestroy_t destroy; GetErrorString_t err;
  SetDevice_t setDevice; Malloc_t malloc_; Memcpy_t memcpy_; StreamCreate_t streamCreate; StreamSync_t streamSync;
  Free_t free_;
};

static void* sym(void* h, const char* s) {
  void* p = dlsym(h, s);
  if (!p) { fprintf(stderr, "missing %s: %s\n", s, dlerror()); exit(2); }
  return p;
}

static void load(Side& s, const char* bridge, void* rt, const char* pre) {
  s.lib = dlopen(bridge, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  if (!s.lib) { fprintf(stderr, "dlopen %s: %s\n", bridge, dlerror()); exit(2); }
  s.getId = (GetUniqueId_t)sym(s.lib, "ncclGetUniqueId");
  s.init = (CommInitRank_t)sym(s.lib, "ncclCommInitRank");
  s.allreduce = (AllReduce_t)sym(s.lib, "ncclAllReduce");
  s.destroy = (CommDestroy_t)sym(s.lib, "ncclCommDestroy");
  s.err = (GetErrorString_t)sym(s.lib, "ncclGetErrorString");
  s.rt = rt;
  auto f = [&](const char* n) { return sym(rt, (std::string(pre) + n).c_str()); };
  s.setDevice = (SetDevice_t)f("SetDevice"); s.malloc_ = (Malloc_t)f("Malloc"); s.memcpy_ = (Memcpy_t)f("Memcpy");
  s.streamCreate = (StreamCreate_t)f("StreamCreate"); s.streamSync = (StreamSync_t)f("StreamSynchronize");
  s.free_ = (Free_t)f("Free");
}

static std::atomic<int> failures{0};

static void rank(Side& s, int r, UniqueId id) {
  if (s.setDevice(0)) { fprintf(stderr, "[%s] SetDevice failed\n", s.name); failures++; return; }
  void* stream = nullptr;
  s.streamCreate(&stream);
  void* comm = nullptr;
  int e = s.init(&comm, 2, id, r);
  if (e) { fprintf(stderr, "[%s] ncclCommInitRank: %s\n", s.name, s.err(e)); failures++; return; }
  printf("[%s] rank %d: communicator up\n", s.name, r);
  for (size_t n : {size_t(1), size_t(1000), size_t(1) << 18, size_t(1) << 22, size_t(16) << 20}) {
    std::vector<float> h(n), back(n);
    for (size_t i = 0; i < n; i++) h[i] = float((i % 1000) * (r + 1)) + 0.5f * r;  // rank 0: i%1000, rank 1: 2*(i%1000)+0.5
    void* d = nullptr;
    if (s.malloc_(&d, n * 4)) { fprintf(stderr, "[%s] Malloc failed\n", s.name); failures++; return; }
    s.memcpy_(d, h.data(), n * 4, 1);
    e = s.allreduce(d, d, n, 7 /* ncclFloat32 */, 0 /* ncclSum */, comm, stream);
    s.streamSync(stream);
    s.memcpy_(back.data(), d, n * 4, 2);
    size_t wrong = 0;
    for (size_t i = 0; i < n; i++) wrong += back[i] != float(3 * (i % 1000)) + 0.5f;
    // time: 20 calls
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 20 && !e; k++) e = s.allreduce(d, d, n, 7, 0, comm, stream);
    s.streamSync(stream);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
    printf("[%s] rank %d: all-reduce %9zu floats: %s, %zu wrong, %.1f us per call\n", s.name, r, n,
           e ? s.err(e) : "ok", wrong, us);
    if (e || wrong) failures++;
    s.free_(d);
  }
  s.destroy(comm);
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s <libnccl.so.2> <librccl.so.1> <libamdhip64.so>\n", argv[0]); return 2; }
  void* cudart = dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
  void* hiprt = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
  if (!cudart || !hiprt) { fprintf(stderr, "runtimes: %s\n", dlerror()); return 2; }
  Side nv{"nvidia"}, amd{"amd"};
  load(nv, argv[1], cudart, "cuda");
  load(amd, argv[2], hiprt, "hip");
  printf("one process (pid %d): %s and %s loaded side by side\n", (int)getpid(), argv[1], argv[2]);
  UniqueId id;
  if (int e = nv.getId(&id)) { fprintf(stderr, "ncclGetUniqueId: %s\n", nv.err(e)); return 1; }
  std::thread t0(rank, std::ref(nv), 0, id), t1(rank, std::ref(amd), 1, id);
  t0.join(); t1.join();
  printf("%s\n", failures ? "FAIL" : "ALL OK: both vendors in one process");
  return failures ? 1 : 0;
}
