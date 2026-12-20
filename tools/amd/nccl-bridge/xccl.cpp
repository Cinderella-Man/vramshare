// xccl: an NCCL-API library for one NVIDIA card + one AMD card in one machine (README.md beside this file).
// One source, built twice: with nvcc as libnccl.so.2 for the NVIDIA rank (CUDA PyTorch, vLLM), with hipcc as
// librccl.so.1 for the AMD rank (ROCm PyTorch). Unchanged programs load it through LD_PRELOAD / VLLM_NCCL_SO_PATH.
// A third build, with icpx -fsycl as libxccl.so, puts an Intel card where the AMD card is (sycl_gpu.h maps the CUDA
// calls and kernel vocabulary to SYCL; Level Zero imports the lanes). PyTorch's XPU build has no NCCL backend, so its
// programs reach it through examples/vramshare_pg.py. Two ranks only (multi_none.h).
//
// Two ranks, one per vendor. Data moves in two one-way lanes, each NC channels x NS slots of SLOT bytes plus a ready
// and an ack counter per channel; one kernel per call, on the caller's stream, NC blocks, each block its own channel.
// Where the lanes live (both allocated by the NVIDIA rank, the AMD rank maps them through KFD directly, kfd_direct.h):
//   NVIDIA -> AMD: host memory (a memfd; cudaHostRegister / KFD userptr). On gfx803 a running HIP kernel can't see
//                  writes into its own VRAM (its L2 keeps stale lines), so the AMD card's VRAM can't be the lane.
//   AMD -> NVIDIA: the NVIDIA card's VRAM, a Vulkan dma-buf (VRAMShare's nvidia-drm), which the AMD card writes into
//                  across PCIe (XCCL_TRANSPORT=auto, the default, falls back to host memory when it can't be had).
// Bit-identical results on both ranks: each rank reduces its own operand with the peer's, a op b == b op a, and a
// pre-multiplied operand is scaled once, by its owner, before it is used or sent. Built without FMA contraction.
//
// Build (CUDA): nvcc -O2 -std=c++17 -arch=sm_86 -fmad=false -Xcompiler -fPIC -shared xccl.cpp -x cu
//               -o libnccl.so.2 -Xlinker -soname=libnccl.so.2 -lvulkan -lcuda   (vramshare_cuda.h beside it)
// Build (HIP):  hipcc --offload-arch=gfx803 -O2 -std=c++17 -ffp-contract=off -fPIC -shared -x hip xccl.cpp
//               -o librccl.so.1 -Wl,-soname=librccl.so.1 -lhsa-runtime64
// Settings (the same on both ranks; rank 0's win): XCCL_TRANSPORT=auto|vram|host|vram2 (auto, the default: vram, or
// host lanes when either side can't share memory that way; vram2, test mode: both lanes in the receiving card's VRAM),
// XCCL_CHANNELS (default: the smaller card's compute units / 4, 4-32), XCCL_SLOT_KB (1024), XCCL_VRAM_CHUNK_KB (128:
// on the vram route a call from 1 MiB goes in two chunks a channel, at most this; 0: one a channel up to the slot),
// XCCL_TIMEOUT seconds (300), XCCL_DEBUG=1 (one line per call), XCCL_VERSION (the NCCL version to report),
// XCCL_MIN_CHUNK_KB (64 above 8 channels, else 4: a call goes over as many channels as give each at least this much).
// XCCL_N2A=host|auto|vram (read on the NVIDIA rank): where the NVIDIA -> AMD lane lives: system RAM (host, the
// default), the NVIDIA card's VRAM, which the NVIDIA card writes locally and the AMD card reads across PCIe through
// VRAMShare (vram), or auto: system RAM, and with an AMD peer, the NVIDIA card on a CPU root port and both slots at
// 16 GT/s or more a second lane in the NVIDIA card's VRAM for calls whose NVIDIA -> AMD part is XCCL_N2A_VRAM_KB
// (1024) or more (0: one lane).
// XCCL_CE=1 on either rank (0 on either: off; CUDA and HIP): calls of XCCL_CE_MIN_KB (4096) or more move their chunks
// with both cards' copy engines instead of the transfer kernel, so they leave the compute units to the program's
// kernels beside them (launch_ce); not for calls in graphs. XCCL_CE_HERE=0 (or the other side's vendor): this side's
// part with the kernel; XCCL_CE_ENGINES=s,r (AMD: the SDMA engines), XCCL_CE_CHECK=1 (AMD: protocol check),
// XCCL_CE_FLUSH=0 (NVIDIA: receive waits without the flush).
// Test mode: XCCL_ROLE=peer on the second rank of a CUDA build makes a second NVIDIA card play the AMD rank's part
// (rank 0's VRAM lane mapped through VRAMShare, or host lanes), so the protocol runs on two NVIDIA cards. Build flags for comparisons: -DXCCL_NOVEC (copy loops
// element by element), -DXCCL_TEST_OLD_ORDERING (the stream ordering that broke graph capture).
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <mutex>
#include <string>
#include <chrono>
#include <climits>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define XCCL_HIP 1
#define XCCL_CUDA 0
#define XCCL_SYCL 0
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include "kfd_direct.h"
typedef hipStream_t gpuStream_t;
#define GPU(x) hip##x
#define GPU_VENDOR "amd"
#define XCCL_DEFAULT_VERSION 23007
#elif defined(SYCL_LANGUAGE_VERSION)
#define XCCL_SYCL 1
#define XCCL_CUDA 0
#define XCCL_HIP 0
#include <linux/udmabuf.h>
#include <sys/ioctl.h>

#include "sycl_gpu.h"
typedef syclStream_t gpuStream_t;
#define GPU(x) sycl##x
#define GPU_VENDOR "intel"
#define XCCL_DEFAULT_VERSION 22903
#else
#define XCCL_CUDA 1
#define XCCL_HIP 0
#define XCCL_SYCL 0
#include <cuda.h>  // stream memory operations (the copy engines, XCCL_CE)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vulkan/vulkan.h>

#include "../vramshare_cuda.h"  // VRAMShare's helper (tools/amd/), for XCCL_ROLE=peer's VRAM lane
typedef cudaStream_t gpuStream_t;
#define GPU(x) cuda##x
#define GPU_VENDOR "nvidia"
#define XCCL_DEFAULT_VERSION 22903
#endif

#include "xccl_api.h"

#define XAPI extern "C" __attribute__((visibility("default")))

// ---------------------------------------------------------------- logging, errors
static int g_debug = -1;
static bool dbg() {
  if (g_debug < 0) g_debug = getenv("XCCL_DEBUG") ? atoi(getenv("XCCL_DEBUG")) : 0;
  return g_debug > 0;
}
static void logf(const char* fmt, ...) {
  char b[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof b, fmt, ap);
  va_end(ap);
  fprintf(stderr, "[xccl %s pid %d] %s\n", GPU_VENDOR, getpid(), b);
}
static thread_local char g_lastErr[256];
static ncclResult_t fail(ncclResult_t r, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(g_lastErr, sizeof g_lastErr, fmt, ap);
  va_end(ap);
  logf("error: %s", g_lastErr);
  return r;
}
#define GCHECK(x)                                                                            \
  do {                                                                                       \
    auto e_ = (x);                                                                           \
    if (e_ != GPU(Success)) return fail(ncclUnhandledCudaError, "%s: %s", #x, GPU(GetErrorString)(e_)); \
  } while (0)

// ---------------------------------------------------------------- the lanes
struct Lane {          // one direction; the same layout on both ranks
  char* base;          // this GPU's pointer to it
  uint64_t dataBytes;  // NC * NS * SLOT
  char* ce = nullptr;  // XCCL_CE: the lane as this card's copy engines and stream waits address it (null: they can't)
};
static constexpr int kNS = 2;
// Each flag in its own 256 bytes: the sender writes `ready`, the receiver writes `ack`, never in one cache line.
// After the flags, a second area of the same size: with vram2 on an AMD peer the NVIDIA -> AMD lane's acknowledgements
// live there, in the NVIDIA card's lane (ncclComm::ackAt).
__host__ __device__ inline uint64_t* lane_ready(char* base, uint64_t dataBytes, int c) { return (uint64_t*)(base + dataBytes + (uint64_t)c * 512); }
__host__ __device__ inline uint64_t* lane_ack(char* base, uint64_t dataBytes, int c) { return (uint64_t*)(base + dataBytes + (uint64_t)c * 512 + 256); }
static uint64_t lane_bytes(int nc, uint64_t slot) {  // rounded to 2 MiB: ROCr reserves VA in whole pages
  uint64_t b = (uint64_t)nc * kNS * slot + 2 * (uint64_t)nc * 512 + 4096;
  return (b + (2ull << 20) - 1) & ~((2ull << 20) - 1);
}

// ---------------------------------------------------------------- device side
#if XCCL_CUDA
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
// Maxwell and Pascal (sm_50-62) have no ld.acquire / st.release: a volatile access and a system-wide fence after the
// load, before the store, as NCCL did for them
__device__ inline uint64_t ld_acq(uint64_t* p) {
  uint64_t v = *(volatile uint64_t*)p;
  __threadfence_system();
  return v;
}
__device__ inline void st_rel(uint64_t* p, uint64_t v) {
  __threadfence_system();
  *(volatile uint64_t*)p = v;
}
#else
__device__ inline uint64_t ld_acq(uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline void st_rel(uint64_t* p, uint64_t v) { asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
#endif
__device__ inline uint64_t now_ticks() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
template <class T> __device__ inline T ld_peer(const T* p) {  // not cached: the peer rewrites slots
  T r;
  if (sizeof(T) == 1) { unsigned char v = __ldcv((const unsigned char*)p); memcpy(&r, &v, 1); }
  else if (sizeof(T) == 2) { unsigned short v = __ldcv((const unsigned short*)p); memcpy(&r, &v, 2); }
  else if (sizeof(T) == 4) { unsigned int v = __ldcv((const unsigned int*)p); memcpy(&r, &v, 4); }
  else { unsigned long long v = __ldcv((const unsigned long long*)p); memcpy(&r, &v, 8); }
  return r;
}
#elif XCCL_HIP
__device__ inline uint64_t ld_acq(uint64_t* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ inline void st_rel(uint64_t* p, uint64_t v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ inline uint64_t now_ticks() { return wall_clock64(); }
template <class T> __device__ inline T ld_peer(const T* p) { return *p; }
#else
// SYCL: what the other card writes (flags, slots) is read with loads that skip the card's caches (xsy::ld_uc): on an
// Arc B580 an atomic acquire load at system scope kept reading a stale cached value of host memory for seconds while
// the CPU had changed it (sycl_gpu.h). Stores go out as system-scope atomics and plain stores before a system fence.
// No portable device clock: now_ticks() is 0 and the kernel's own timeout never fires; the watcher thread sets the
// abort flag instead when a call waits longer than XCCL_TIMEOUT.
typedef sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space> XAtomic64;
__device__ inline uint64_t ld_acq(uint64_t* p) {
  const uint64_t v = xsy::ld_uc(p);
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
  return v;
}
__device__ inline void st_rel(uint64_t* p, uint64_t v) { XAtomic64(*p).store(v, sycl::memory_order::release); }
__device__ inline uint64_t now_ticks() { return 0; }
template <class T> __device__ inline T ld_peer(const T* p) {  // not cached: the peer rewrites slots
  T r;
  if constexpr (sizeof(T) == 1) { uint8_t v = xsy::ld_uc((const uint8_t*)p); memcpy(&r, &v, 1); }
  else if constexpr (sizeof(T) == 2) { uint16_t v = xsy::ld_uc((const uint16_t*)p); memcpy(&r, &v, 2); }
  else if constexpr (sizeof(T) == 4) { uint32_t v = xsy::ld_uc((const uint32_t*)p); memcpy(&r, &v, 4); }
  else { uint64_t v = xsy::ld_uc((const uint64_t*)p); memcpy(&r, &v, 8); }
  return r;
}
#endif
// The abort flag (host memory the program's thread sets) and the stopped mark (device memory other blocks set): read
// afresh at every look, as volatile loads on CUDA and HIP, as relaxed atomics on SYCL.
#if XCCL_SYCL
__device__ inline int ld_flag(volatile int* f) { return (int)xsy::ld_uc((const uint32_t*)f); }  // the host sets it
__device__ inline uint64_t ld_vol(uint64_t* p) {
  return sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*p).load();
}
#else
__device__ inline int ld_flag(volatile int* f) { return *f; }
__device__ inline uint64_t ld_vol(uint64_t* p) { return *(volatile uint64_t*)p; }
#endif

// element types: arithmetic in float for the 16-bit floats, with explicit round-to-nearest-even both ways
struct bf16 { uint16_t v; };
template <class T> struct Arith { typedef T A; __device__ static A to(T x) { return x; } __device__ static T from(A a) { return a; } };
template <> struct Arith<__half> {
  typedef float A;
  __device__ static float to(__half x) { return __half2float(x); }
  __device__ static __half from(float a) { return __float2half_rn(a); }
};
template <> struct Arith<bf16> {
  typedef float A;
  __device__ static float to(bf16 x) { return __uint_as_float((uint32_t)x.v << 16); }
  __device__ static bf16 from(float a) {
    uint32_t u = __float_as_uint(a);
    bf16 r;
    if ((u & 0x7fffffff) > 0x7f800000) r.v = 0x7fc0;
    else r.v = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    return r;
  }
};

enum OpKind { OP_SUM = 0, OP_PROD = 1, OP_MAX = 2, OP_MIN = 3 };
template <class A> __device__ inline A combine(A a, A b, int op) {
  switch (op) {
    case OP_SUM: return a + b;
    case OP_PROD: return a * b;
    case OP_MAX: return (a != a) ? a : (b != b) ? b : (a > b ? a : b);
    default: return (a != a) ? a : (b != b) ? b : (a < b ? a : b);
  }
}

// ---- the copy loops. 16-byte packs, four in flight per thread, where every pointer allows it; element by element
// otherwise and for the tail. A pack's elements go through the same arithmetic as single ones, so both paths (and
// both ranks) give the same bits. XCCL_NOVEC=1 at build time: element by element only (the code before 2026-12-08).
#if XCCL_CUDA
__device__ inline uint4 ldv_peer(const void* p) { return __ldcv((const uint4*)p); }  // not cached: the peer rewrites slots
#elif XCCL_SYCL
__device__ inline uint4 ldv_peer(const void* p) {  // not cached (two 8-byte loads: the hint takes plain integers)
  const uint64_t* q = (const uint64_t*)p;
  const uint64_t a = xsy::ld_uc(q), b = xsy::ld_uc(q + 1);
  uint4 r;
  memcpy(&r, &a, 8);
  memcpy((char*)&r + 8, &b, 8);
  return r;
}
#else
__device__ inline uint4 ldv_peer(const void* p) { return *(const uint4*)p; }
#endif
// Stores into the peer's lane: plain stores. SYCL built with -DXCCL_SYCL_PEER_STORE_UC: Intel's uncached write hint
// instead (tried 2026-12-17 against the B580's late slot writes; it was not the cause, the barrier's scope was).
#if XCCL_SYCL && defined(XCCL_SYCL_PEER_STORE_UC)
__device__ inline void stv_peer(uint4* p, uint4 v) {
  uint64_t a, b;
  memcpy(&a, &v, 8);
  memcpy(&b, (const char*)&v + 8, 8);
  xsy::st_uc((uint64_t*)p, a);
  xsy::st_uc((uint64_t*)p + 1, b);
}
template <class T> __device__ inline void st_peer(T* p, T v) {
  if constexpr (sizeof(T) == 1) { uint8_t w; memcpy(&w, &v, 1); xsy::st_uc((uint8_t*)p, w); }
  else if constexpr (sizeof(T) == 2) { uint16_t w; memcpy(&w, &v, 2); xsy::st_uc((uint16_t*)p, w); }
  else if constexpr (sizeof(T) == 4) { uint32_t w; memcpy(&w, &v, 4); xsy::st_uc((uint32_t*)p, w); }
  else { uint64_t w; memcpy(&w, &v, 8); xsy::st_uc((uint64_t*)p, w); }
}
#else
__device__ inline void stv_peer(uint4* p, uint4 v) { *p = v; }
template <class T> __device__ inline void st_peer(T* p, T v) { *p = v; }
#endif
__device__ inline bool aligned16(const void* a, const void* b, const void* c = nullptr) {
  return ((((uintptr_t)a) | ((uintptr_t)b) | ((uintptr_t)c)) & 15) == 0;
}

template <class T>
__device__ inline uint4 scale_pack(uint4 u, typename Arith<T>::A s) {
  constexpr int V = 16 / sizeof(T);
  T e[V];
  memcpy(e, &u, 16);
#pragma unroll
  for (int k = 0; k < V; k++) e[k] = Arith<T>::from(Arith<T>::to(e[k]) * s);
  memcpy(&u, e, 16);
  return u;
}

// outgoing: n elements of src (this GPU's memory) into a slot (the peer's lane), scaled first when hasScale
template <class T>
__device__ inline void send_chunk(T* slot, const T* src, uint64_t n, int hasScale, typename Arith<T>::A s) {
  constexpr int V = 16 / sizeof(T);
  uint64_t done = 0;
#ifndef XCCL_NOVEC
  if (aligned16(slot, src)) {
    const uint64_t nv = n / V, bd = blockDim.x;
    const uint4* s4 = (const uint4*)src;
    uint4* d4 = (uint4*)slot;
    uint64_t i = threadIdx.x;
    for (; i + 3 * bd < nv; i += 4 * bd) {
      uint4 a0 = s4[i], a1 = s4[i + bd], a2 = s4[i + 2 * bd], a3 = s4[i + 3 * bd];
      if (hasScale) { a0 = scale_pack<T>(a0, s); a1 = scale_pack<T>(a1, s); a2 = scale_pack<T>(a2, s); a3 = scale_pack<T>(a3, s); }
      stv_peer(d4 + i, a0); stv_peer(d4 + i + bd, a1); stv_peer(d4 + i + 2 * bd, a2); stv_peer(d4 + i + 3 * bd, a3);
    }
    for (; i < nv; i += bd) stv_peer(d4 + i, hasScale ? scale_pack<T>(s4[i], s) : s4[i]);
    done = nv * V;
  }
#endif
  if (hasScale) {
    for (uint64_t i = done + threadIdx.x; i < n; i += blockDim.x) st_peer(slot + i, Arith<T>::from(Arith<T>::to(src[i]) * s));
  } else {
    for (uint64_t i = done + threadIdx.x; i < n; i += blockDim.x) st_peer(slot + i, src[i]);
  }
}

template <class T>
__device__ inline T recv_one(T peer, const T* loc, uint64_t i, int hasScale, typename Arith<T>::A s, int op, int avg) {
  typedef typename Arith<T>::A A;
  A mine = Arith<T>::to(loc[i]);
  if (hasScale) mine = Arith<T>::to(Arith<T>::from(mine * s));  // rounded as the peer received it
  A r = combine<A>(mine, Arith<T>::to(peer), op);
  if (avg) r = r / (A)2;
  return Arith<T>::from(r);
}

template <class T>
__device__ inline uint4 recv_pack(uint4 pu, const T* loc, uint64_t i, int hasScale, typename Arith<T>::A s, int op, int avg) {
  constexpr int V = 16 / sizeof(T);
  T pe[V], re[V];
  memcpy(pe, &pu, 16);
#pragma unroll
  for (int k = 0; k < V; k++) re[k] = recv_one<T>(pe[k], loc, i * V + k, hasScale, s, op, avg);
  memcpy(&pu, re, 16);
  return pu;
}

// incoming: n elements from a slot (this GPU's lane) into dst, combined with loc when it is given
template <class T>
__device__ inline void recv_chunk(T* dst, const T* slot, const T* loc, uint64_t n, int hasScale, typename Arith<T>::A s,
                                  int op, int avg) {
  constexpr int V = 16 / sizeof(T);
  uint64_t done = 0;
#ifndef XCCL_NOVEC
  if (aligned16(dst, slot, loc)) {
    const uint64_t nv = n / V, bd = blockDim.x;
    const uint4* s4 = (const uint4*)slot;
    uint4* d4 = (uint4*)dst;
    uint64_t i = threadIdx.x;
    for (; i + 3 * bd < nv; i += 4 * bd) {
      uint4 a0 = ldv_peer(s4 + i), a1 = ldv_peer(s4 + i + bd), a2 = ldv_peer(s4 + i + 2 * bd), a3 = ldv_peer(s4 + i + 3 * bd);
      if (loc) {
        a0 = recv_pack<T>(a0, loc, i, hasScale, s, op, avg);
        a1 = recv_pack<T>(a1, loc, i + bd, hasScale, s, op, avg);
        a2 = recv_pack<T>(a2, loc, i + 2 * bd, hasScale, s, op, avg);
        a3 = recv_pack<T>(a3, loc, i + 3 * bd, hasScale, s, op, avg);
      }
      d4[i] = a0; d4[i + bd] = a1; d4[i + 2 * bd] = a2; d4[i + 3 * bd] = a3;
    }
    for (; i < nv; i += bd) {
      uint4 a = ldv_peer(s4 + i);
      d4[i] = loc ? recv_pack<T>(a, loc, i, hasScale, s, op, avg) : a;
    }
    done = nv * V;
  }
#endif
  if (loc) {
    for (uint64_t i = done + threadIdx.x; i < n; i += blockDim.x) dst[i] = recv_one<T>(ld_peer(&slot[i]), loc, i, hasScale, s, op, avg);
  } else {
    for (uint64_t i = done + threadIdx.x; i < n; i += blockDim.x) dst[i] = ld_peer(&slot[i]);
  }
}

#if !XCCL_SYCL
// ---------------------------------------------------------------- the copy engines (XCCL_CE)
// A reduction's last step after the copy engines brought the peer's data into a scratch buffer: dst = loc combined
// with it, recv_chunk's arithmetic, so both cards' results stay bit-identical whichever way each side moved its data.
template <class T>
__global__ void ce_reduce_kernel(T* dst, const T* loc, const T* peer, size_t n, int op, int avg) {
  const typename Arith<T>::A s0 = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = recv_one<T>(peer[i], loc, i, 0, s0, op, avg);
}
// The device's counters after a call the copy engines moved (the next call may be the kernel's, which reads them)
struct CeCounters { uint64_t v[128]; int n, sOff, rOff; };
__global__ void ce_counters_kernel(uint64_t* ctr, CeCounters s) {
  const int i = threadIdx.x;
  if (i < s.n) { ctr[s.sOff + i] = s.v[i]; ctr[s.rOff + i] = s.v[64 + i]; }
}
// CUDA loads a kernel at its first launch (lazy loading, the default since CUDA 12.2), and a load may wait for the
// whole context: the first copy-engine call whose peer never came would hold up the load of its own reduction, and the
// load the CUDA calls that release it (ce_release; seen as rank 0 of abort_test hanging, 2026-12-20). Loaded at setup.
static void ce_preload() {
  GPU(FuncAttributes) a;
  for (const void* f : {(const void*)ce_counters_kernel, (const void*)ce_reduce_kernel<int8_t>,
                        (const void*)ce_reduce_kernel<uint8_t>, (const void*)ce_reduce_kernel<int32_t>,
                        (const void*)ce_reduce_kernel<uint32_t>, (const void*)ce_reduce_kernel<int64_t>,
                        (const void*)ce_reduce_kernel<uint64_t>, (const void*)ce_reduce_kernel<__half>,
                        (const void*)ce_reduce_kernel<float>, (const void*)ce_reduce_kernel<double>,
                        (const void*)ce_reduce_kernel<bf16>})
    (void)GPU(FuncGetAttributes)(&a, f);
  (void)GPU(GetLastError)();
}
#if XCCL_CUDA
// flush: the data a peer wrote into this card's memory before the flag is visible to the copies after the wait
// (CU_STREAM_WAIT_VALUE_FLUSH, where the card can: CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES)
static bool ce_wait(gpuStream_t s, const void* p, uint64_t v, bool flush = false) {
  return cuStreamWaitValue64((CUstream)s, (CUdeviceptr)p, v, CU_STREAM_WAIT_VALUE_GEQ | (flush ? CU_STREAM_WAIT_VALUE_FLUSH : 0)) == CUDA_SUCCESS;
}
static bool ce_write(gpuStream_t s, const void* p, uint64_t v) {
  return cuStreamWriteValue64((CUstream)s, (CUdeviceptr)p, v, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS;
}
// in errHost's 8 KiB, after the flags and the kernel's diagnosis (64 + 4 words for each of up to 128 blocks): the last
// copy-engine call that started, the last that ended
static constexpr size_t kCeMarks = 4608;
static bool ce_supported(int dev) {
  CUdevice d;
  int v = 0;
  return cuDeviceGet(&d, dev) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, d) == CUDA_SUCCESS && v;
}
#else
// HIP: ROCr's SDMA copies (hsa_amd_memory_async_copy_on_engine, forced onto the copy engines) take the lanes' KFD
// addresses; each waits for its own signal in a ring of kCeRing (gate) and counts another down when it ends (done).
// ce_waiter, one wave on the call's stream, opens a send's gate once the peer acknowledged the slot's previous chunk
// and a receive's once the peer's chunk is in the slot, and raises the ready / acknowledgement flag once the copy is
// done, then sets both signals back to 1 for the ring's next round. A one-wave kernel spinning on a stream held up
// none of 8 other streams, the blocking ones or the null stream (RX 6800 XT, 2026-12-20). Writing the flags from the
// waiter, not with an 8-byte SDMA copy after each chunk, saves the copy engine about 7 us a chunk (1 MiB chains: 13.0
// against 11.9 GB/s).
static constexpr uint64_t kCeRing = 4096;
struct CeWait {
  char* sBase;
  char* rBase;
  uint64_t dataBytes;
  uint64_t* sAckAt;
  uint64_t* rAckAt;
  uint64_t nOut, nIn;     // the copies queued: sends, receives
  int64_t** gate;         // the ring's signal values (device array of addresses)
  int64_t** done;
  uint64_t gS, gR;        // the call's first ring entries for its sends and for its receives
  uint64_t timeout;       // now_ticks() units without progress
  int* errFlag;
  uint64_t* diag;
  volatile int* abortFlag;
  uint64_t* counters;     // the stopped mark: counters[2 * nc]
  uint64_t* seqDone;      // host-coherent: this call's number once the waiter ends
  uint64_t seq;
  uint64_t* chk;          // XCCL_CE_CHECK=1: [0] protocol slips seen, [1..4] the first (kind, channel, step, value)
  int nc;
  int drain;              // the host could not queue every copy: open the queued ones, wait for them, raise no flag
  uint64_t sStep[64], rStep[64];  // each channel's step counters before this call
};
__device__ inline uint64_t* ce_sig(int64_t** v, uint64_t i) { return (uint64_t*)v[i & (kCeRing - 1)]; }
// XCCL_CE_CHECK: a flag value the protocol rules out (the peer can be at most kNS steps ahead of our acknowledgement,
// and can't acknowledge a chunk we haven't flagged)
__device__ inline void ce_slip(uint64_t* chk, uint64_t kind, uint64_t ch, uint64_t step, uint64_t v) {
  if (!chk) return;
  if (__hip_atomic_fetch_add(chk, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
    chk[1] = kind; chk[2] = ch; chk[3] = step; chk[4] = v;
  }
}
__global__ void __launch_bounds__(64) ce_waiter(CeWait w) {
  if (threadIdx.x != 0) return;
  const int nc = w.nc;
  uint64_t sg = 0, sd = 0, rg = 0, rd = 0;  // gates opened and flags raised, for the sends and the receives
  // a stopped communicator (an earlier call timed out or lost its peer): its counters are stale, the copies run empty
  bool stop = w.drain || ld_vol(w.counters + 2 * nc) != 0, report = false, abortSeen = false;
  uint64_t t0 = now_ticks();
  while (!stop && (sd < w.nOut || rd < w.nIn)) {
    bool prog = false;
    if (sg < w.nOut) {
      const uint64_t ch = sg % nc, step = w.sStep[ch] + sg / nc;
      uint64_t* ack = w.sAckAt ? w.sAckAt + 64 * ch : lane_ack(w.sBase, w.dataBytes, (int)ch);
      const uint64_t a = ld_acq(ack);
      if (step < (uint64_t)kNS || a >= step + 1 - kNS) {
        if (a > step) ce_slip(w.chk, 1, ch, step, a);  // acknowledged before we flagged it
        st_rel(ce_sig(w.gate, w.gS + sg), 0);
        sg++;
        prog = true;
      }
    }
    if (sd < sg && ld_acq(ce_sig(w.done, w.gS + sd)) == 0) {
      const uint64_t ch = sd % nc, step = w.sStep[ch] + sd / nc;
      if (w.chk) {
        const uint64_t a = ld_acq(w.sAckAt ? w.sAckAt + 64 * ch : lane_ack(w.sBase, w.dataBytes, (int)ch));
        if (a > step) ce_slip(w.chk, 2, ch, step, a);
      }
      __threadfence_system();
      st_rel(lane_ready(w.sBase, w.dataBytes, (int)ch), step + 1);
      st_rel(ce_sig(w.done, w.gS + sd), 1);
      st_rel(ce_sig(w.gate, w.gS + sd), 1);
      sd++;
      prog = true;
    }
    if (rg < w.nIn) {
      const uint64_t ch = rg % nc, step = w.rStep[ch] + rg / nc;
      const uint64_t r = ld_acq(lane_ready(w.rBase, w.dataBytes, (int)ch));
      if (r >= step + 1) {
        if (r > step + kNS) ce_slip(w.chk, 3, ch, step, r);  // the peer wrote this slot again before we read it
        st_rel(ce_sig(w.gate, w.gR + rg), 0);
        rg++;
        prog = true;
      }
    }
    if (rd < rg && ld_acq(ce_sig(w.done, w.gR + rd)) == 0) {
      const uint64_t ch = rd % nc, step = w.rStep[ch] + rd / nc;
      if (w.chk) {
        const uint64_t r = ld_acq(lane_ready(w.rBase, w.dataBytes, (int)ch));
        if (r > step + kNS) ce_slip(w.chk, 4, ch, step, r);  // ... while we read it
      }
      st_rel(w.rAckAt ? w.rAckAt + 64 * ch : lane_ack(w.rBase, w.dataBytes, (int)ch), step + 1);
      st_rel(ce_sig(w.done, w.gR + rd), 1);
      st_rel(ce_sig(w.gate, w.gR + rd), 1);
      rd++;
      prog = true;
    }
    if (prog) {
      t0 = now_ticks();
      continue;
    }
    // Nothing moved. An abort (or the peer gone) stops a gate that waits for the peer, after one more look (a peer
    // that finished and left wrote its flags before the abort flag went up); copies still running end by themselves.
    // A timeout counts from the last progress.
    const bool waitsPeer = sg < w.nOut || rg < w.nIn;
    if (waitsPeer && (ld_flag(w.abortFlag) || now_ticks() - t0 > w.timeout)) {
      if (!abortSeen) {
        abortSeen = true;
        continue;
      }
      stop = report = true;
      break;
    }
    __builtin_amdgcn_s_sleep(2);
  }
  if (stop) {
    if (report) {  // where it waited, as the kernel says it (report_stop); later calls of the communicator stop
      const bool s = sg < w.nOut;
      const uint64_t i = s ? sg : rg, ch = i % nc, step = (s ? w.sStep[ch] : w.rStep[ch]) + i / nc;
      uint64_t* f = s ? (w.sAckAt ? w.sAckAt + 64 * ch : lane_ack(w.sBase, w.dataBytes, (int)ch))
                      : lane_ready(w.rBase, w.dataBytes, (int)ch);
      w.diag[0] = s ? 1 : 2;
      w.diag[1] = ch;
      w.diag[2] = s ? step + 1 - kNS : step + 1;
      w.diag[3] = ld_acq(f);
      __threadfence_system();
      *w.errFlag = 1;
      w.counters[2 * nc] = 1;
    }
    // every gate left opens and every queued copy runs to its end (into lanes that stay mapped, or this call's own
    // buffers: the call failed), so the engines' queues move on; then the signals go back to 1
    for (; sd < w.nOut; sd++) {
      if (sd >= sg) st_rel(ce_sig(w.gate, w.gS + sd), 0);
      while (ld_acq(ce_sig(w.done, w.gS + sd)) != 0) __builtin_amdgcn_s_sleep(2);
      st_rel(ce_sig(w.done, w.gS + sd), 1);
      st_rel(ce_sig(w.gate, w.gS + sd), 1);
    }
    for (; rd < w.nIn; rd++) {
      if (rd >= rg) st_rel(ce_sig(w.gate, w.gR + rd), 0);
      while (ld_acq(ce_sig(w.done, w.gR + rd)) != 0) __builtin_amdgcn_s_sleep(2);
      st_rel(ce_sig(w.done, w.gR + rd), 1);
      st_rel(ce_sig(w.gate, w.gR + rd), 1);
    }
  }
  __threadfence_system();
  st_rel(w.seqDone, w.seq);
}
#endif
#endif

struct Params {
  // outgoing: `outCount` elements from `outSrc`, scaled by `scale` first when hasScale
  const void* outSrc;
  size_t outCount;
  // incoming: `inCount` elements into `inDst`; with `inLocal` they are combined with it (op), else copied
  void* inDst;
  const void* inLocal;
  size_t inCount;
  // local copy done by the same kernel (allgather's own block, ...): `lcBytes` from `lcSrc` to `lcDst`
  const void* lcSrc;
  void* lcDst;
  size_t lcBytes;
  int op;          // OP_*
  int hasScale;    // premul: the local operand and the outgoing data multiplied by `scale` (host value)
#if XCCL_SYCL
  // No double in the kernel's arguments: a card without fp64 (an Intel card may lack it) refuses any kernel whose types
  // include one. The scale as the kernel's arithmetic type needs it: float, int64, or a double's bits for fp64 data.
  struct HostDouble {
    uint64_t bits;
    HostDouble& operator=(double d) { memcpy(&bits, &d, 8); return *this; }
    operator double() const { double d; memcpy(&d, &bits, 8); return d; }
  } scale;
  float scaleF;
  int64_t scaleI;
#else
  double scale;
  const double* scaleDev;  // premul with a device-resident scalar (read by thread 0 of each block)
#endif
  int avg;         // divide the combined result by 2
  // lanes
  char* sendBase;
  char* recvBase;
  uint64_t dataBytes;
  uint64_t slotBytes;
  int nc;
  uint64_t chunkElems;  // elements per chunk for this call (<= a slot), the same on both ranks
  uint64_t* counters;  // [6*nc + 1]: chunks sent / received per channel so far (this GPU's memory), a stopped mark,
                       // then per channel the chunks its sending block has read in an in-place call (waitSend); then
                       // the same three for the second NVIDIA -> AMD lane (sent, received, read; launch_body)
  int sendCtr, recvCtr, progCtr;  // where this call's send / receive / waitSend counters start in counters[]
  int split;           // 1: 2*nc blocks, the first nc send and the others receive, so both directions of the link run
                       // at once; 0: nc blocks, each alternating its send and its receive (XCCL_SPLIT=0)
  uint64_t* sAckAt;    // non-null: the acknowledgements of our sends are here (64 words a channel), not in the lane
  uint64_t* rAckAt;    // non-null: we acknowledge our receives here, not in the lane
  int waitSend;        // with split, an in-place call (the output is the input: DDP's all-reduce): the receiving block
                       // writes a chunk only after the sending block has read it. Without this the receiving block can
                       // run ahead and overwrite data not yet sent (the two cards' results then differ).
  uint64_t timeout;    // in now_ticks() units
  int* errFlag;        // host-mapped: 1 = timeout
  uint64_t* diag;      // host-mapped, 4 words a block: where a stopped block waited (report_stop prints it)
  volatile int* abortFlag;
};

// The premul scale in the kernel's arithmetic type (SYCL: from the fields above, no fp64 unless the data is fp64)
#if XCCL_SYCL
template <class A> __device__ inline A kscale(const Params& p) {
  if constexpr (std::is_same<A, double>::value) {
    double d;
    memcpy(&d, &p.scale.bits, 8);
    return d;
  } else if constexpr (std::is_floating_point<A>::value) {
    return (A)p.scaleF;
  } else {
    return (A)p.scaleI;
  }
}
// Block-shared variables: CUDA's __shared__; on SYCL slots of the work-group's local memory, handed in by the launch
#define XSM_PARAM , uint64_t* xsm
#define XSHARED(type, name, slot) type& name = *(type*)(xsm + (slot))
#else
#define XSM_PARAM
#define XSHARED(type, name, slot) __shared__ type name
#endif

// Launched with 256 threads always: telling the compiler lets it use more registers (HIP's default bound of 1024
// threads caps a kernel at 64 VGPRs on gfx803, and the byte kernels spilled to scratch).
template <class T>
__global__ void __launch_bounds__(256) xfer_kernel(Params p XSM_PARAM) {
  typedef typename Arith<T>::A A;
  const int nc = p.nc;
  // With split, block c sends channel c and block nc + c receives it: a block that sends never waits for incoming data,
  // so the card writes to the peer and reads from it at the same time (a PCIe link carries both directions at full
  // speed). Without it, each block alternates, and the link carries one direction at a time.
  const bool sends = !p.split || (int)blockIdx.x < nc, recvs = !p.split || (int)blockIdx.x >= nc;
  const int c = p.split && (int)blockIdx.x >= nc ? (int)blockIdx.x - nc : (int)blockIdx.x;
  const uint64_t chunk = p.chunkElems;
#if XCCL_SYCL
  typedef A ScT;
#else
  typedef double ScT;
#endif
  XSHARED(int, stop, 0);
  XSHARED(ScT, sc, 1);
  if (threadIdx.x == 0) {
    // An earlier transfer of this communicator stopped (timeout, or the peer gone): its counters are stale, so a call
    // queued behind it, or replayed from a graph, does nothing rather than reuse step numbers the peer has seen.
    stop = ld_vol(p.counters + 2 * nc) != 0;  // the stopped mark (device memory: no PCIe read per call)
#if XCCL_SYCL
    sc = stop ? (ScT)0 : kscale<A>(p);
#else
    sc = stop ? 0 : p.scaleDev ? *p.scaleDev : p.scale;
#endif
  }
  __syncthreads();
  if (stop) return;
  // the local copy, spread over all blocks
  if (p.lcBytes) {
    const uint64_t words = p.lcBytes / 4, tail = p.lcBytes % 4;
    const uint32_t* s4 = (const uint32_t*)p.lcSrc;
    uint32_t* d4 = (uint32_t*)p.lcDst;
    bool aligned = (((uintptr_t)p.lcSrc | (uintptr_t)p.lcDst) & 3) == 0;
    if (aligned) {
      for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < words; i += (uint64_t)gridDim.x * blockDim.x) d4[i] = s4[i];
      if (blockIdx.x == 0)  // the last 1-3 bytes (a loop, for any block size)
        for (uint64_t t = threadIdx.x; t < tail; t += blockDim.x) ((char*)p.lcDst)[words * 4 + t] = ((const char*)p.lcSrc)[words * 4 + t];
    } else {
      for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < p.lcBytes; i += (uint64_t)gridDim.x * blockDim.x)
        ((char*)p.lcDst)[i] = ((const char*)p.lcSrc)[i];
    }
  }
  const uint64_t nOut = (p.outCount + chunk - 1) / chunk, nIn = (p.inCount + chunk - 1) / chunk;
  const uint64_t myOut = sends && c < (int64_t)nOut ? (nOut - c + nc - 1) / nc : 0;
  const uint64_t myIn = recvs && c < (int64_t)nIn ? (nIn - c + nc - 1) / nc : 0;
  const uint64_t nOutC = c < (int64_t)nOut ? (nOut - c + nc - 1) / nc : 0;  // the chunks channel c sends in this call
  // With waitSend only the receiving block writes the send counter, at its end (after block c has read every chunk), so
  // both blocks read the same sendBase here.
  const uint64_t sendBase = p.counters[p.sendCtr + c], recvBase = p.counters[p.recvCtr + c];
  uint64_t* sentProg = p.counters + p.progCtr + c;
  uint64_t* sReady = lane_ready(p.sendBase, p.dataBytes, c);
  uint64_t* sAck = p.sAckAt ? p.sAckAt + 64 * c : lane_ack(p.sendBase, p.dataBytes, c);
  uint64_t* rReady = lane_ready(p.recvBase, p.dataBytes, c);
  uint64_t* rAck = p.rAckAt ? p.rAckAt + 64 * c : lane_ack(p.recvBase, p.dataBytes, c);
  const A s = (A)sc;
  const uint64_t iters = myOut > myIn ? myOut : myIn;
  for (uint64_t j = 0; j < iters; j++) {
    const uint64_t k = (uint64_t)c + j * nc;  // global chunk index
    if (j < myOut) {
      const uint64_t step = sendBase + j;
      if (threadIdx.x == 0 && step >= (uint64_t)kNS) {
        uint64_t t0 = now_ticks();
        while (ld_acq(sAck) < step + 1 - kNS) {
          if (ld_flag(p.abortFlag) || now_ticks() - t0 > p.timeout) {
            if (ld_acq(sAck) >= step + 1 - kNS) break;  // it arrived meanwhile (a peer that finished and left)
            uint64_t* d = p.diag + 4 * (blockIdx.x < 120 ? blockIdx.x : 119);  // 4 KiB: 120 blocks
            d[0] = 1; d[1] = c; d[2] = step + 1 - kNS; d[3] = ld_acq(sAck);
            __threadfence_system();
            stop = 1; *p.errFlag = 1; p.counters[2 * nc] = 1; break;
          }
        }
      }
      __syncthreads();
      if (stop) return;
      T* slot = (T*)(p.sendBase + ((uint64_t)c * kNS + step % kNS) * p.slotBytes);
      const T* src = (const T*)p.outSrc + k * chunk;
      const uint64_t n = (k + 1) * chunk <= p.outCount ? chunk : p.outCount - k * chunk;
      send_chunk<T>(slot, src, n, p.hasScale, s);
#if XCCL_HIP || XCCL_SYCL
      // Every thread's slot stores reach the other device before the flag: on gfx803 the barrier makes the other
      // waves' stores complete only if the compiler puts a vmcnt wait before it (CUDA's fences are cumulative). SYCL's
      // work-group barrier orders memory at work-group scope only, so each work-item fences at system scope itself.
      __threadfence_system();
#endif
#if XCCL_SYCL
      // The barrier before the flag fences at system scope: with the default (work-group) scope the B580 and the CPU
      // test device let work-item 0 raise the flag while other work-items' slot writes were not yet visible to the
      // other card (2026-12-17: the last part of a 1 MiB call missing; right with one work-item a block).
      __syncthreads_system();
#else
      __syncthreads();
#endif
      if (threadIdx.x == 0) {
        __threadfence_system();
        st_rel(sReady, step + 1);
        if (p.waitSend) st_rel(sentProg, step + 1);  // every thread has read its part of the chunk (the barrier above)
      }
    }
    if (j < myIn) {
      const uint64_t step = recvBase + j;
      if (threadIdx.x == 0) {
        uint64_t t0 = now_ticks();
        while (ld_acq(rReady) < step + 1) {
          if (ld_flag(p.abortFlag) || now_ticks() - t0 > p.timeout) {
            if (ld_acq(rReady) >= step + 1) break;  // it arrived meanwhile (a peer that finished and left)
            uint64_t* d = p.diag + 4 * (blockIdx.x < 120 ? blockIdx.x : 119);  // 4 KiB: 120 blocks
            d[0] = 2; d[1] = c; d[2] = step + 1; d[3] = ld_acq(rReady);
            __threadfence_system();
            stop = 1; *p.errFlag = 1; p.counters[2 * nc] = 1; break;
          }
        }
        // in place: this chunk of the output is the input, so wait until this channel's sending block has read it
        // (block c, launched before this one: it runs). It stops when that block stopped (the stopped mark).
        const uint64_t want = sendBase + j + 1;
        while (p.waitSend && !stop && ld_acq(sentProg) < want) {
          if (ld_vol(p.counters + 2 * nc) || ld_flag(p.abortFlag) || now_ticks() - t0 > p.timeout) {
            if (ld_acq(sentProg) >= want) break;
            uint64_t* d = p.diag + 4 * (blockIdx.x < 120 ? blockIdx.x : 119);  // 4 KiB: 120 blocks
            d[0] = 3; d[1] = c; d[2] = want; d[3] = ld_acq(sentProg);
            __threadfence_system();
            stop = 1; *p.errFlag = 1; p.counters[2 * nc] = 1; break;
          }
        }
      }
      __syncthreads();
      if (stop) return;
      __threadfence_system();
      const T* slot = (const T*)(p.recvBase + ((uint64_t)c * kNS + step % kNS) * p.slotBytes);
      T* dst = (T*)p.inDst + k * chunk;
      const uint64_t n = (k + 1) * chunk <= p.inCount ? chunk : p.inCount - k * chunk;
      const T* loc = p.inLocal ? (const T*)p.inLocal + k * chunk : nullptr;
      recv_chunk<T>(dst, slot, loc, n, p.hasScale, s, p.op, p.avg);
      __syncthreads();
      if (threadIdx.x == 0) st_rel(rAck, step + 1);
    }
  }
  if (threadIdx.x == 0) {
    if (sends && !p.waitSend) p.counters[p.sendCtr + c] = sendBase + myOut;
    if (recvs) p.counters[p.recvCtr + c] = recvBase + myIn;
    if (recvs && p.waitSend) p.counters[p.sendCtr + c] = sendBase + nOutC;  // block c has read all of them (the last wait above)
  }
}

#if XCCL_HIP
// vram2's start-up check on the AMD side: does a running kernel of this card see another device's write into this
// memory? It reads *p first (so a caching card holds the old value), says it runs (state[1]), then polls until it reads
// `magic` or `ticks` pass: state[0] = 1 seen, 0 not. state is host-coherent memory.
__global__ void probe_kernel(uint64_t* p, uint64_t magic, uint64_t ticks, volatile int* state) {
  uint64_t v = ld_acq(p);
  state[1] = 1;
  __threadfence_system();
  const uint64_t t0 = now_ticks();
  while (v != magic && now_ticks() - t0 < ticks) v = ld_acq(p);
  state[0] = v == magic ? 1 : 0;
  __threadfence_system();
}
#endif

// ---------------------------------------------------------------- bootstrap
struct IdBody {
  char magic[8];  // "XCCL0001"
  uint64_t nonce;
};

static int sock_listen(const std::string& name) {
  int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  memcpy(a.sun_path + 1, name.data(), name.size());  // abstract namespace (needs the same network namespace)
  socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + name.size();
  if (bind(s, (sockaddr*)&a, len) < 0 || listen(s, 1) < 0) { close(s); return -1; }
  return s;
}
// A deadline for socket waits: 0 = none. Init sets one for its thread (XCCL_INIT_TIMEOUT); later waits have none.
typedef std::chrono::steady_clock::time_point Deadline;
static thread_local Deadline t_deadline{};
// During an N-rank start (multi.h): an eventfd that becomes readable when another rank dies; every start-up wait of this
// thread then stops (ECANCELED) instead of running to its deadline. -1: none.
static thread_local int t_initWake = -1;
static bool past(const Deadline& d) { return d != Deadline{} && std::chrono::steady_clock::now() >= d; }
static bool init_cancelled() {
  if (t_initWake < 0) return false;
  pollfd f{t_initWake, POLLIN, 0};
  return poll(&f, 1, 0) > 0 && (f.revents & POLLIN);
}
// Waits until `fd` is readable: true; false at the deadline (errno ETIMEDOUT) or when `wakeFd` (our own teardown) is
// readable (errno ECANCELED). A signal restarts the wait, not the deadline.
static bool wait_readable(int fd, const Deadline& d, int wakeFd = -1) {
  if (wakeFd < 0) wakeFd = t_initWake;  // an N-rank start: a rank's death stops the wait
  for (;;) {
    int ms = -1;
    if (d != Deadline{}) {
      auto left = std::chrono::duration_cast<std::chrono::milliseconds>(d - std::chrono::steady_clock::now()).count();
      if (left <= 0) { errno = ETIMEDOUT; return false; }
      ms = (int)std::min<long long>(left, 1 << 30);  // poll's int; a longer limit loops
    }
    pollfd f[2] = {{fd, POLLIN, 0}, {wakeFd, POLLIN, 0}};
    int r = poll(f, wakeFd >= 0 ? 2 : 1, ms);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) return false;
    if (wakeFd >= 0 && f[1].revents) { errno = ECANCELED; return false; }
    if (r > 0) return true;
  }
}
static int sock_connect(const std::string& name, const Deadline& d) {
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  memcpy(a.sun_path + 1, name.data(), name.size());
  socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + name.size();
  for (;;) {
    int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (connect(s, (sockaddr*)&a, len) == 0) return s;
    close(s);
    if (past(d)) { errno = ETIMEDOUT; return -1; }
    if (init_cancelled()) { errno = ECANCELED; return -1; }
    usleep(50000);
  }
}
static bool msg_send(int s, int fd, const char* fmt, ...) {
  char buf[256];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (n < 0) n = 0;
  if (n > (int)sizeof buf - 1) n = sizeof buf - 1;  // vsnprintf returns the length it wanted
  iovec iov{buf, (size_t)n + 1};
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  char ctl[CMSG_SPACE(sizeof(int))] = {};
  if (fd >= 0) {
    m.msg_control = ctl;
    m.msg_controllen = sizeof ctl;
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof fd);
  }
  ssize_t r;
  do r = sendmsg(s, &m, MSG_NOSIGNAL); while (r < 0 && errno == EINTR);
  return r >= 0;
}
static bool msg_recv(int s, std::string& out, int* fd = nullptr, int wakeFd = -1) {
  if (!wait_readable(s, t_deadline, wakeFd)) return false;  // init's deadline; `wakeFd`: our own teardown
  char buf[257] = {};
  iovec iov{buf, 256};
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  char ctl[CMSG_SPACE(sizeof(int))] = {};
  m.msg_control = ctl;
  m.msg_controllen = sizeof ctl;
  ssize_t n;
  do n = recvmsg(s, &m, MSG_CMSG_CLOEXEC); while (n < 0 && errno == EINTR);
  if (n <= 0) return false;
  int got = -1;
  for (cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c))
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) memcpy(&got, CMSG_DATA(c), sizeof got);
  if (fd) *fd = got;
  else if (got >= 0) close(got);
  out = buf;
  return true;
}

// This thread's synchronizing calls (init, teardown) don't count as unsafe for other threads' graph captures in
// global mode (a device synchronize there would invalidate them), as PyTorch's caching allocator does for cudaFree.
struct RelaxedCapture {
  GPU(StreamCaptureMode) prev = GPU(StreamCaptureModeRelaxed);
  RelaxedCapture() { (void)GPU(ThreadExchangeStreamCaptureMode)(&prev); }
  ~RelaxedCapture() { (void)GPU(ThreadExchangeStreamCaptureMode)(&prev); }
};

// ---------------------------------------------------------------- the communicator
struct Multi;  // multi.h: three or more ranks, or two of one vendor
#if XCCL_CUDA
// A VRAM lane of the NVIDIA card's own: Vulkan memory exported as a dma-buf for the peer and imported by CUDA
// (vram_lane). dmabuf: a dma-buf fd of it that we keep, to tell when the peer has let go of the lane (g_kept).
struct VramLane {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  cudaExternalMemory_t em = nullptr;
  void* ptr = nullptr;  // CUDA's mapping (cudaExternalMemoryGetMappedBuffer)
  uint64_t bytes = 0;
  int dev = -1;
  int dmabuf = -1;
  long dmabufRefs = 0;  // the dma-buf's references (fdinfo's count) with only `dmabuf` holding it
  bool touched = false;  // copy-engine calls used it (stream memory operations): CUDA keeps its memory (g_kept)
};
#endif
struct ncclComm {
  int rank = 0, nranks = 2, dev = 0;
  Multi* multi = nullptr;
  uint64_t nonce = 0;  // from the unique id: the same on both ranks (orders communicators within a group)
  int sock = -1;
  int nc = 8;
  uint64_t slot = 1 << 20;
  uint64_t minChunk = 4096;  // bytes; a call is spread over as many channels as give each at least this much
  // On the vram route: a call's chunks aim at two a channel and are at most this many bytes, so the receiving card
  // reduces one chunk while the next crosses (launch_t). 0: one chunk a channel up to the slot, as on host and vram2
  // and with a peer built before this rule (it doesn't send the hello's 8th field).
  uint64_t vramChunk = 0;
  uint64_t chunkCap = 0;  // after the lanes: vramChunk when the route is vram, else 0
  std::string transport;
  std::string n2aKind = "host";  // where the NVIDIA -> AMD lane lives: host, vram (the NVIDIA card's), vram2's
  // vram2 with an AMD peer: the NVIDIA -> AMD lane's acknowledgements live in the NVIDIA card's lane (its second flag
  // area), so every flag is polled by the card whose memory holds it and written across PCIe by the other. In the AMD
  // card's own VRAM the NVIDIA card never saw the AMD card's acknowledgement change while a kernel ran (2026-12-09,
  // RTX 3080 + RX 470: the AMD side had acknowledged 2 chunks, the 3080 read 0, then stalled), though the AMD card saw
  // the 3080's writes there. sAckAt on the NVIDIA rank (its own VRAM), rAckAt on the AMD rank (the imported lane).
  uint64_t* sAckAt = nullptr;
  uint64_t* rAckAt = nullptr;
  Lane send{}, recv{};
  // The second NVIDIA -> AMD lane (XCCL_N2A=auto): in the NVIDIA card's VRAM, read by the AMD card across PCIe, for
  // the calls whose NVIDIA -> AMD part is n2aVramMin bytes or more (send2 on the NVIDIA rank, recv2 on the AMD rank);
  // smaller ones keep the lane in system RAM. 0: one lane.
  Lane send2{}, recv2{};
  uint64_t n2aVramMin = 0;
  // XCCL_CE=1, the copy engines: a call of ceMin bytes or more moves its chunks with the card's DMA engines
  // (launch_ce) on the same flags and slots as the transfer kernel's, so the peer runs either. The kernel's blocks
  // stay on the card while they wait for the link: beside 4 matmuls they took the matmuls 15-61 % longer on an RTX 3090
  // (4-18 blocks, even blocks that only wait), and an RX 6800 XT's compute units 33-52 % with their own PCIe traffic;
  // copy-engine copies 0-9 % (2026-12-20). CUDA: stream waits and writes on the flags, copies on two streams. HIP: its
  // stream waits and copies take only HIP's own memory (not the KFD mappings of the lanes), and the RX 6800 XT has no
  // AQL barrier-value packet, so ROCr's SDMA copies wait for per-chunk signals that a one-wave kernel on the call's
  // stream (ce_waiter) releases as the flags allow, and that kernel raises the flags as the copies end.
  bool ceWant = false, ceOn = false, ceBroken = false;
  bool ceChunks = false;  // both ranks agreed (hello): calls of ceMin bytes or more get whole-slot chunks on every route
  uint64_t ceMin = 0;
  gpuStream_t ceS = nullptr, ceR = nullptr;  // CUDA: the sends and the receives each on its own stream
  GPU(Event_t) ceFork = nullptr, ceSDone = nullptr, ceRDone = nullptr;
  void* ceTmp = nullptr;  // a reduction's incoming data, combined with the local data by ce_reduce_kernel
  size_t ceTmpBytes = 0;
  std::vector<uint64_t> hostCtr;  // the counters as the host knows them: every call adds its chunks (ce_count)
#if XCCL_CUDA
  gpuStream_t ceRel = nullptr;  // releases the stream waits of a stopped call (ce_release)
  bool ceFlush = false;         // receive waits flush the peer's writes (ce_wait)
  uint64_t ceIssued = 0;        // copy-engine calls issued; each writes its number at its start and end (ceMarks)
  uint64_t ceWatchSeq = 0;      // the watcher's timeout: the call it saw started and not done, since when
  std::chrono::steady_clock::time_point ceWatchSince{};
#elif XCCL_HIP
  hsa_agent_t ceAgent{0};
  uint32_t ceEngS = 0, ceEngR = 0;            // ROCr SDMA engine ids (hsa_amd_sdma_engine_id_t) for sends and receives
  std::vector<hsa_signal_t> ceGate, ceDone;   // the ring of per-chunk signals (kCeRing each)
  int64_t** ceGateV = nullptr;                // their values' addresses, device memory (for ce_waiter)
  int64_t** ceDoneV = nullptr;
  uint64_t ceHead = 0;                        // the ring's next entry, counted from the start (never wraps)
  std::vector<std::pair<uint64_t, uint64_t>> ceUse;  // calls in flight: (call number, first entry)
  uint64_t ceIssued = 0;                      // copy-engine calls issued
  uint64_t* ceSeqDone = nullptr;              // host-coherent: the last call whose waiter ended
  uint64_t* ceChk = nullptr;                  // XCCL_CE_CHECK=1: host-coherent, CeWait::chk
  uint64_t ceChkSeen = 0;
#endif
  uint64_t* counters = nullptr;  // device
  int* errHost = nullptr;        // host-mapped
  int* errDev = nullptr;
  int* abortHost = nullptr;
  int* abortDev = nullptr;
  uint64_t timeout = 0;
  // cleanup
  std::vector<std::pair<void*, size_t>> maps;  // host mmaps
#if XCCL_CUDA
  std::vector<void*> registered;
  VkDevice vkDev = VK_NULL_HANDLE;
  std::vector<VramLane> vramLanes;  // our VRAM lanes (vram_lane): freed, or kept for the next communicator, on destroy
  std::vector<vramshare::Import> vsImports;  // XCCL_ROLE=peer: rank 0's VRAM lane mapped through VRAMShare
#elif XCCL_HIP
  std::vector<kfdd::Mapping> kfdMaps;  // the lanes mapped through KFD, released on destroy
  std::vector<void*> ownLanes;         // vram2: our own VRAM exported as the NVIDIA -> AMD lane (hipFree on destroy)
#else
  std::vector<void*> zeImports;  // the lanes imported through Level Zero (zeMemFree on destroy)
  std::vector<void*> ownLanes;   // vram2: our own VRAM exported as the NVIDIA -> Intel lane (zeMemFree on destroy)
  // The watcher's timeout (the kernel has no clock here): since when this communicator's calls have been running
  // without a break, and how long one may wait (XCCL_TIMEOUT; 0: no limit).
  std::chrono::steady_clock::time_point busySince{};
  uint64_t tmoNs = 0;
#endif
  ncclResult_t asyncErr = ncclSuccess;
  // calls run in the order they were issued, whatever stream each is on (as NCCL does): a call on another stream
  // than the previous one waits for an event recorded on that stream at the switch
  std::mutex launchMu;
  GPU(Event_t) last = nullptr;  // recorded right after each launch, on that launch's stream
  bool haveLast = false;
  gpuStream_t lastStream = nullptr;    // compared by value only: the program may have destroyed it since
  unsigned long long lastStreamId = 0; // its stream id (never reused, unlike a destroyed stream's handle)
  bool lastStreamIdOk = false;
  unsigned long long lastCapture = 0;  // the graph capture lastStream was in at that launch (0: none)
  bool everCaptured = false;           // a call was captured into a graph: its replays aren't tracked by `last`
  // the peer's process: a thread waits for the bootstrap socket to close (it closes when the peer exits or destroys
  // the communicator) and then stops waiting kernels at once instead of after XCCL_TIMEOUT
  std::thread watcher;
  int wakeFd = -1;
  std::atomic<bool> peerGone{false};
  std::atomic<bool> stopLogged{false};  // a stopped transfer was reported (once per communicator)
  pid_t pid = getpid();  // the process that made the socket (a forked child must not shut it down for the parent)
};

// A stopped transfer (timeout, or the peer gone), reported once: by the watcher as it happens, or by
// ncclCommGetAsyncError when the program asks first.
static void report_stop(ncclComm* c) {
  if (!c->errHost || !__atomic_load_n(c->errHost, __ATOMIC_ACQUIRE) || c->stopLogged.exchange(true)) return;
  logf(c->peerGone ? "a transfer was stopped: the peer is gone"
                   : "a transfer timed out waiting for the peer (XCCL_TIMEOUT): the communicator fails from its next call");
  // where each stopped block waited (the kernel writes it before the flag)
  const volatile uint64_t* d = (const volatile uint64_t*)((char*)c->errHost + 64);
  static const char* what[] = {"", "sending: the peer's acknowledgement", "receiving: the peer's data",
                               "receiving in place: this card's sending block", ""};
  int shown = 0, more = 0;
  for (int b = 0; b < 2 * c->nc && b < 120; b++) {
    if (d[4 * b] < 1 || d[4 * b] > 4) continue;
    if (shown++ >= 4) { more++; continue; }
    if (d[4 * b] == 4)  // the watcher, for a copy-engine call (CUDA's stream waits can't say where)
      logf("  copy-engine call %llu waited for the peer (the last call that ended: %llu)", (unsigned long long)d[4 * b + 2],
           (unsigned long long)d[4 * b + 3]);
    else
      logf("  block %d, channel %llu, %s: waited for %llu, read %llu", b, (unsigned long long)d[4 * b + 1],
           what[d[4 * b]], (unsigned long long)d[4 * b + 2], (unsigned long long)d[4 * b + 3]);
  }
  if (more) logf("  and %d more blocks", more);
}

#if XCCL_SYCL
// The kernel can't tell time in this build: once a second the watcher looks whether this communicator's calls have run
// without a break for longer than XCCL_TIMEOUT and, if so, stops them through the abort flag (2: a timeout, not an
// abort). The stopped kernel sets the error flag and says where it waited; report_stop prints that.
static void sycl_watch_timeout(ncclComm* c) {
  if (!c->tmoNs || __atomic_load_n(c->abortHost, __ATOMIC_ACQUIRE)) return;
  std::lock_guard<std::mutex> g(c->launchMu);
  if (!c->haveLast || syclEventQuery(c->last) == syclSuccess) return;
  if (std::chrono::steady_clock::now() - c->busySince < std::chrono::nanoseconds(c->tmoNs)) return;
  __atomic_store_n(c->abortHost, 2, __ATOMIC_RELEASE);
}
#endif

struct PremulOp {
  double scale;
  const void* devScalar;  // ncclScalarDevice: a pointer to one element of the type
  ncclDataType_t type;
  bool used;
};
static std::mutex g_opMu;
static std::vector<PremulOp> g_premul;

static uint64_t env_u64(const char* n, uint64_t d) { return getenv(n) ? strtoull(getenv(n), nullptr, 10) : d; }

// This rank's GPU's PCI address ("0000:2b:00.0", lower case), or "-" when the runtime can't say.
static std::string my_pci_bus(int dev) {
  char bus[64] = {0};
  if (GPU(DeviceGetPCIBusId)(bus, sizeof bus, dev) != GPU(Success)) return "-";
  for (char* q = bus; *q; q++) *q = (char)tolower((unsigned char)*q);
  return bus[0] ? std::string(bus) : std::string("-");
}

// The PCI devices from the root port down to `bus` ("0000:00:01.2", "0000:02:00.0", ..., the device itself), read from
// its sysfs path; empty when sysfs doesn't know it.
static std::vector<std::string> pci_chain(const std::string& bus) {
  std::vector<std::string> v;
  char real[4096];
  if (bus == "-" || !realpath(("/sys/bus/pci/devices/" + bus).c_str(), real)) return v;
  char* save = nullptr;
  for (char* t = strtok_r(real, "/", &save); t; t = strtok_r(nullptr, "/", &save)) {
    unsigned a, b, d, f;
    if (strlen(t) == 12 && sscanf(t, "%4x:%2x:%2x.%1x", &a, &b, &d, &f) == 4) v.push_back(t);
  }
  return v;
}

// The link speed of a PCI device's upstream link in GT/s ("16.0 GT/s PCIe" -> 16), 0 when sysfs doesn't say.
static double pci_link_gts(const std::string& bus) {
  FILE* f = fopen(("/sys/bus/pci/devices/" + bus + "/current_link_speed").c_str(), "r");
  if (!f) return 0;
  char b[64] = {0};
  const bool ok = fgets(b, sizeof b, f) != nullptr;
  fclose(f);
  return ok ? strtod(b, nullptr) : 0;
}

// The fastest a card's slot can run in GT/s: the lower of the root port's and the card's (its first device below the
// root port: a Radeon's own switch port, or the GPU) highest speed, which unlike the current speed doesn't drop while
// the card idles. 0 when sysfs doesn't say.
static double slot_max_gts(const std::vector<std::string>& chain) {
  if (chain.size() < 2) return 0;
  double m[2] = {0, 0};
  for (int i = 0; i < 2; i++) {
    FILE* f = fopen(("/sys/bus/pci/devices/" + chain[i] + "/max_link_speed").c_str(), "r");
    if (!f) return 0;
    char b[64] = {0};
    if (fgets(b, sizeof b, f)) m[i] = strtod(b, nullptr);
    fclose(f);
  }
  return std::min(m[0], m[1]);
}

// auto's first choice, on the NVIDIA rank. The VRAMShare lane is the AMD card writing straight into the NVIDIA card's
// memory; the host lane is the AMD card writing system RAM and the NVIDIA card reading it from there. With the NVIDIA
// card behind a chipset or PCIe switch that the AMD card is not under, the direct writes cross into that chipset. Behind
// a B550 chipset (PCIe 3.0 to the CPU; an RTX 3080, a Radeon RX 470 on CPU lanes) they were the slower path: 1.95
// against 2.8 GB/s one way, all-reduce 1.61 against 1.72. Behind an X570 chipset (PCIe 4.0 to the CPU; an RTX 3090, a
// Radeon RX 6800 XT on CPU lanes, 2026-12-19) the faster: all-reduce 5.4-6.0 against 3.6-4.1 GB/s, DDP likewise. So
// behind a chipset or switch, the VRAMShare lane when that chipset's link to the CPU runs at 16 GT/s or more (the two
// machines also differ in the AMD card, PCIe 3.0 against 4.0: not told apart yet). With the NVIDIA card on a CPU root
// port, or both cards under one switch, VRAMShare's lane stays first; so it does when the layout can't be read.
static bool auto_prefers_vram(const std::string& nvBus, const std::string& amdBus, std::string& why) {
  if (!nvBus.empty() && nvBus != "-" && nvBus == amdBus) {  // two ranks on one card (tests): VRAMShare can't import a card's own memory
    why = "both ranks are on the same card (" + nvBus + ")";
    return false;
  }
  const std::vector<std::string> nv = pci_chain(nvBus), amd = pci_chain(amdBus);
  if (nv.size() < 2) { why = "the NVIDIA card's place in the PCI tree is unknown"; return true; }
  if (nv.size() == 2) { why = "the NVIDIA card sits on a CPU root port"; return true; }
  size_t common = 0;
  while (common < nv.size() && common < amd.size() && nv[common] == amd[common]) common++;
  if (common >= 2) { why = "both cards are under the same PCIe switch"; return true; }
  why = "the NVIDIA card (" + nvBus + ") is behind a chipset or PCIe switch the AMD card (" + amdBus + ") is not under";
  const double up = pci_link_gts(nv[0]);  // the root port's link: the chipset's (or switch's) link to the CPU
  char gts[48];
  snprintf(gts, sizeof gts, up > 0 ? ", linked to the CPU at %.1f GT/s" : ", its link to the CPU unknown", up);
  why += gts;
  return up >= 16;
}

#if XCCL_CUDA
// ---- the NVIDIA side's allocations: host memfd lanes and a Vulkan VRAM lane
struct VkCtx {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  PFN_vkGetMemoryFdKHR getFd = nullptr;
  VkPhysicalDeviceMemoryProperties mp{};
};
static VkCtx* vk_for_cuda_device(int cudaDev, std::string& err) {
  static std::mutex mu;
  static VkCtx ctx;
  std::lock_guard<std::mutex> g(mu);
  if (ctx.dev) return &ctx;
  char bus[32];
  cudaDeviceGetPCIBusId(bus, sizeof bus, cudaDev);
  unsigned dom = 0, b = 0, d = 0, f = 0;
  sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f);
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  if (vkCreateInstance(&ici, nullptr, &ctx.inst) != VK_SUCCESS) { err = "vkCreateInstance"; return nullptr; }
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(ctx.inst, &n, nullptr);
  std::vector<VkPhysicalDevice> all(n);
  vkEnumeratePhysicalDevices(ctx.inst, &n, all.data());
  for (auto pd : all) {
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &pci;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    if (p2.properties.vendorID == 0x10de && pci.pciDomain == dom && pci.pciBus == b && pci.pciDevice == d) ctx.pd = pd;
  }
  if (!ctx.pd) { err = std::string("no Vulkan device at ") + bus; return nullptr; }
  float prio = 1;
  VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  q.queueCount = 1;
  q.pQueuePriorities = &prio;
  const char* ext[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &q;
  dci.enabledExtensionCount = 2;
  dci.ppEnabledExtensionNames = ext;
  if (vkCreateDevice(ctx.pd, &dci, nullptr, &ctx.dev) != VK_SUCCESS) {
    err = "vkCreateDevice with VK_EXT_external_memory_dma_buf (VRAMShare's nvidia-drm loaded?)";
    return nullptr;
  }
  ctx.getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(ctx.dev, "vkGetMemoryFdKHR");
  vkGetPhysicalDeviceMemoryProperties(ctx.pd, &ctx.mp);
  return &ctx;
}

// VRAMShare's nvidia-drm (peer_vidmem_dmabuf=Y) is what lets another device map this card's memory. Without it the
// Vulkan export still succeeds, the AMD rank's IMPORT_DMABUF fails (ENOMEM), and the exported buffer stays referenced
// in the kernel after both processes exit, which pins the stock nvidia-drm until the next boot (seen on
// Linux 7.0: six 18 MiB buffers left, no process holding them). So the lane is refused before the export.
static bool vramshare_loaded() {
  FILE* f = fopen("/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf", "r");
  if (!f) return false;
  const int ch = fgetc(f);
  fclose(f);
  return ch == 'Y' || ch == '1';
}

// A dma-buf's references, as /proc/self/fdinfo counts them: each fd of it, in any process, and each import holding it
// (an AMD or Intel card's mapping of it); -1 if unknown.
static long dmabuf_refs(int fd) {
  char p[64], line[128];
  snprintf(p, sizeof p, "/proc/self/fdinfo/%d", fd);
  FILE* f = fopen(p, "r");
  if (!f) return -1;
  long n = -1;
  while (fgets(line, sizeof line, f))
    if (strncmp(line, "count:", 6) == 0) n = strtol(line + 6, nullptr, 10);
  fclose(f);
  return n;
}

// VRAM lanes kept for later communicators. CUDA keeps memory that a stream memory operation touched (cuStreamWaitValue64
// / cuStreamWriteValue64: what the copy engines wait on and raise flags with) until the process exits, though that
// memory was imported and is freed (cudaFree, cudaDestroyExternalMemory, vkFreeMemory): the card's free memory never
// comes back. Copies and kernels on the same memory don't do this, and memory reused (mapped or imported again) doesn't
// add up (CUDA 13.5, driver 620.73.04, an RTX 3090, 2026-12-20). So a job that made a communicator, aborted it and made
// another lost a lane each time (18 MiB with 9 channels). A lane our copy-engine calls used is therefore kept rather
// than freed (freeing it frees nothing), and the next communicator on this card that needs a lane of that size takes
// it once no other process holds it: its dma-buf has only our reference left, so the peer that mapped it has let it go
// and can't write into it any more.
static std::mutex g_keptMu;
static std::vector<VramLane>* g_kept = new std::vector<VramLane>;  // never destroyed: it goes with the process

// The NVIDIA card's VRAM, exported as a dma-buf (*dmabuf, for the AMD rank) and mapped for CUDA (returned).
static char* vram_lane(ncclComm* c, uint64_t bytes, int* dmabuf, std::string& err) {
  *dmabuf = -1;
  if (getenv("XCCL_TEST_NO_VRAM")) { err = "XCCL_TEST_NO_VRAM set"; return nullptr; }  // test: VRAMShare missing
  if (!vramshare_loaded()) { err = "VRAMShare's nvidia-drm is not loaded (no peer_vidmem_dmabuf=Y)"; return nullptr; }
  VkCtx* vk = vk_for_cuda_device(c->dev, err);
  if (!vk) return nullptr;
  c->vkDev = vk->dev;
  {  // a kept lane of this size, if its last peer has let go of it
    std::lock_guard<std::mutex> g(g_keptMu);
    for (size_t i = 0; i < g_kept->size(); i++) {
      const VramLane k = (*g_kept)[i];
      if (k.dev != c->dev || k.bytes != bytes) continue;
      const long refs = dmabuf_refs(k.dmabuf);
      if (refs < 0 || refs > k.dmabufRefs) continue;  // still mapped by a peer (or one that hasn't cleaned up yet)
      g_kept->erase(g_kept->begin() + (long)i);
      c->vramLanes.push_back(k);  // ours again: kept or freed with this communicator
      if (cudaMemset(k.ptr, 0, bytes) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) { err = "cudaMemset"; return nullptr; }
      *dmabuf = fcntl(k.dmabuf, F_DUPFD_CLOEXEC, 0);  // the same dma-buf, for the new peer
      if (*dmabuf < 0) { err = std::string("dup of the lane's dma-buf: ") + strerror(errno); return nullptr; }
      if (dbg()) logf("a VRAM lane of %llu bytes from an earlier communicator, reused (%zu more kept)", (unsigned long long)bytes, g_kept->size());
      return (char*)k.ptr;
    }
  }
  // a new one; what is made goes into vramLanes at once, so the communicator frees it whatever fails after
  c->vramLanes.push_back(VramLane{});
  VramLane& l = c->vramLanes.back();
  l.dev = c->dev;
  l.bytes = bytes;
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext = &ext;
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (vkCreateBuffer(vk->dev, &bci, nullptr, &l.buf) != VK_SUCCESS) { l.buf = VK_NULL_HANDLE; err = "vkCreateBuffer"; return nullptr; }
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(vk->dev, l.buf, &req);
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; i < vk->mp.memoryTypeCount; i++) {
    VkMemoryPropertyFlags f = vk->mp.memoryTypes[i].propertyFlags;
    if ((req.memoryTypeBits & (1u << i)) && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { type = i; break; }
  }
  if (type == UINT32_MAX) { err = "no device-local Vulkan memory type"; return nullptr; }
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = ext.handleTypes;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &exp;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  if (vkAllocateMemory(vk->dev, &mai, nullptr, &l.mem) != VK_SUCCESS) { l.mem = VK_NULL_HANDLE; err = "vkAllocateMemory (exportable)"; return nullptr; }
  vkBindBufferMemory(vk->dev, l.buf, l.mem, 0);
  VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gfi.memory = l.mem;
  gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  if (vk->getFd(vk->dev, &gfi, dmabuf) != VK_SUCCESS) { *dmabuf = -1; err = "vkGetMemoryFdKHR(dma-buf): VRAMShare's nvidia-drm not loaded?"; return nullptr; }
  auto bad = [&](const char* e) {  // the dma-buf fd made above is closed; the memory goes with the communicator
    err = e;
    close(*dmabuf);
    *dmabuf = -1;
    return (char*)nullptr;
  };
  // our own reference to the dma-buf, and the count it has with only that one left (the caller closes *dmabuf once
  // it is sent); without a count to read the lane is never reused (lane_release frees it)
  l.dmabuf = fcntl(*dmabuf, F_DUPFD_CLOEXEC, 0);
  const long refs = l.dmabuf >= 0 ? dmabuf_refs(l.dmabuf) : -1;
  l.dmabufRefs = refs > 1 ? refs - 1 : 0;
  int ofd = -1;
  gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  if (vk->getFd(vk->dev, &gfi, &ofd) != VK_SUCCESS) return bad("vkGetMemoryFdKHR(opaque)");
  cudaExternalMemoryHandleDesc hd{};
  hd.type = cudaExternalMemoryHandleTypeOpaqueFd;
  hd.handle.fd = ofd;
  hd.size = req.size;
  if (cudaImportExternalMemory(&l.em, &hd) != cudaSuccess) { l.em = nullptr; close(ofd); return bad("cudaImportExternalMemory"); }  // CUDA owns it only on success
  cudaExternalMemoryBufferDesc bd{};
  bd.size = bytes;
  if (cudaExternalMemoryGetMappedBuffer(&l.ptr, l.em, &bd) != cudaSuccess) { l.ptr = nullptr; return bad("cudaExternalMemoryGetMappedBuffer"); }
  if (cudaMemset(l.ptr, 0, bytes) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return bad("cudaMemset");
  return (char*)l.ptr;
}

// A VRAM lane at the end of its communicator: kept for a later one (above) if copy-engine calls used it, this
// communicator's or an earlier one's (stream memory operations on its memory: CUDA keeps that memory anyway), freed
// if not.
static void lane_release(ncclComm* c, VramLane& l) {
  if (c->ceIssued)
    for (const Lane* x : {&c->send, &c->recv, &c->send2, &c->recv2})
      if (x->ce && x->base == (char*)l.ptr) l.touched = true;
  if (l.touched && l.ptr && l.dmabuf >= 0 && l.dmabufRefs > 0) {
    std::lock_guard<std::mutex> g(g_keptMu);
    g_kept->push_back(l);
    if (dbg()) logf("a VRAM lane of %llu bytes the copy engines used, kept for the next communicator (%zu kept)", (unsigned long long)l.bytes, g_kept->size());
    l = VramLane{};
    return;
  }
  if (l.ptr) cudaFree(l.ptr);  // before the external memory is destroyed, as CUDA wants
  if (l.em) cudaDestroyExternalMemory(l.em);
  if (l.buf) vkDestroyBuffer(c->vkDev, l.buf, nullptr);
  if (l.mem) vkFreeMemory(c->vkDev, l.mem, nullptr);
  if (l.dmabuf >= 0) close(l.dmabuf);
  l = VramLane{};
}

static char* host_lane(ncclComm* c, uint64_t bytes, int* memfd, std::string& err) {
  auto bad = [&](const char* e) {  // the memfd is closed; a mapping made so far is freed with the communicator
    err = e;
    if (*memfd >= 0) close(*memfd);
    *memfd = -1;
    return (char*)nullptr;
  };
  // Sealed at its size: an Intel peer makes a dma-buf of it through udmabuf, which takes only a memfd that can't shrink.
  *memfd = memfd_create("xccl-lane", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  if (*memfd < 0 || ftruncate(*memfd, bytes) != 0) return bad("memfd");
  if (fcntl(*memfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW) != 0) return bad("memfd seal");
  void* hp = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, *memfd, 0);
  if (hp == MAP_FAILED) return bad("mmap");
  memset(hp, 0, bytes);
  c->maps.push_back({hp, bytes});
  if (cudaHostRegister(hp, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) return bad("cudaHostRegister");
  c->registered.push_back(hp);
  void* d = nullptr;
  if (cudaHostGetDevicePointer(&d, hp, 0) != cudaSuccess) return bad("cudaHostGetDevicePointer");
  return (char*)d;
}
// ---- XCCL_ROLE=peer (test mode): a second NVIDIA card stands in for the AMD rank and maps what rank 0 sends.
// Rank 0's VRAM lane (another card's device memory) through VRAMShare's import, as the NCCL fork's direct mode does
// (needs VRAMShare's nvidia-drm with peer_vidmem_dmabuf=1): the peer then writes into rank 0's VRAM across PCIe, as
// the AMD card does through KFD.
static char* map_lane(ncclComm* c, const std::string& kind, int fd, uint64_t bytes, std::string& err) {
  if (kind == "vram" && getenv("XCCL_TEST_MAP_FAIL")) { err = "XCCL_TEST_MAP_FAIL set"; return nullptr; }  // test
  if (kind == "vram") {
    cudaFree(nullptr);  // the primary context current, for the driver API
    vramshare::Import im;
    std::string e = vramshare::import(c->dev, fd, im);
    if (!e.empty()) { err = "VRAMShare import: " + e; return nullptr; }
    c->vsImports.push_back(im);
    if (im.size < bytes) { err = "dma-buf smaller than the lane"; return nullptr; }
    return (char*)im.ptr;
  }
  void* cpu = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
  if (cpu == MAP_FAILED) { err = "mmap"; return nullptr; }
  c->maps.push_back({cpu, bytes});
  if (cudaHostRegister(cpu, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) { err = "cudaHostRegister"; return nullptr; }
  c->registered.push_back(cpu);
  void* d = nullptr;
  if (cudaHostGetDevicePointer(&d, cpu, 0) != cudaSuccess) { err = "cudaHostGetDevicePointer"; return nullptr; }
  return (char*)d;
}
#elif XCCL_SYCL
// ---- the Intel side maps what the NVIDIA side sends, through Level Zero: a dma-buf imported as device memory
// (sycl_gpu.h). The NVIDIA card's VRAM lane is one already (VRAMShare's export; xe imports it with peer2peer, so the
// Intel card reads and writes the NVIDIA card's memory across PCIe). A host lane (a memfd) becomes one through
// /dev/udmabuf first. With XCCL_SYCL_DEVICE=cpu (test mode) the kernels run on the processor and use the host
// lane's own mapping; a VRAM lane is refused there (the NVIDIA side then offers host lanes).
static int udmabuf_of(int memfd, uint64_t bytes, std::string& err) {
  if (!(fcntl(memfd, F_GET_SEALS) & F_SEAL_SHRINK) && fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK) != 0) {
    err = "the host lane's memfd isn't sealed against shrinking (the NVIDIA side's build is from before 2026-12-17)";
    return -1;
  }
  const int u = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
  if (u < 0) {
    err = std::string("/dev/udmabuf: ") + strerror(errno) + " (the user needs read and write access to it: on Ubuntu the group kvm)";
    return -1;
  }
  udmabuf_create cr{};
  cr.memfd = (uint32_t)memfd;
  cr.flags = UDMABUF_FLAGS_CLOEXEC;
  cr.offset = 0;
  cr.size = bytes;
  const int fd = ioctl(u, UDMABUF_CREATE, &cr);
  const int e = errno;
  close(u);
  if (fd < 0) {
    err = std::string("udmabuf of the host lane: ") + strerror(e) +
          (e == EINVAL ? " (larger than udmabuf's size_limit_mb, 64 MiB by default? fewer XCCL_CHANNELS or a smaller XCCL_SLOT_KB)" : "");
    return -1;
  }
  return fd;
}
static char* map_lane(ncclComm* c, const std::string& kind, int fd, uint64_t bytes, std::string& err) {
  if (kind != "host" && getenv("XCCL_TEST_MAP_FAIL")) { err = "XCCL_TEST_MAP_FAIL set"; return nullptr; }  // test
  if (xsy::cpu_device()) {
    if (kind != "host") { err = "the CPU test device can't map another card's VRAM"; return nullptr; }
    void* cpu = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (cpu == MAP_FAILED) { err = "mmap"; return nullptr; }
    c->maps.push_back({cpu, bytes});
    return (char*)cpu;
  }
  int own = -1;
  if (kind == "host" && (own = udmabuf_of(fd, bytes, err)) < 0) return nullptr;
  void* p = xsy::import_dmabuf(c->dev, own >= 0 ? own : fd, bytes, err);
  if (own >= 0) close(own);  // the import holds the buffer
  if (!p) return nullptr;
  c->zeImports.push_back(p);
  return (char*)p;
}
#else
// ---- the AMD side maps what the NVIDIA side sends
// An RX 6000 or newer (gfx10 and up) keeps its writes into another card's memory in its L2 cache unless
// amdgpu_nv_peer maps such imports uncached: they then reach the NVIDIA card in the cache's own order, some after the
// flag that says they are there (wrong results), and its reads can return what the cache held before. So a lane in
// the NVIDIA card's VRAM only with that mapping on for this card's generation (the module's uncached_hooks); else the
// reason, and in auto the lane owner offers host-memory lanes. gfx8 (RX 400/500) has no cache type per page, and runs
// card to card without the module; gfx9 is not covered by the module and left as it was.
static std::string uncached_missing(int dev) {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return "hipGetDeviceProperties failed";
  const std::string arch(prop.gcnArchName, strcspn(prop.gcnArchName, ":"));  // gfx1030 (from gfx1030:sramecc-:xnack-)
  size_t n = 3;
  while (arch.rfind("gfx", 0) == 0 && n < arch.size() && isxdigit((unsigned char)arch[n])) n++;
  const int major = n > 5 ? atoi(arch.substr(3, n - 5).c_str()) : 0;  // the last two digits are minor and stepping
  if (major < 10) return "";
  const int bit = major == 10 ? 1 : major == 11 ? 2 : major == 12 ? 4 : 0;
  if (access("/sys/module/amdgpu_nv_peer", F_OK) != 0)
    return "amdgpu_nv_peer is not loaded: this " + arch + " card's writes into NVIDIA VRAM would arrive out of order";
  int hooks = -1;
  if (FILE* f = fopen("/sys/module/amdgpu_nv_peer/parameters/uncached_hooks", "r")) {
    if (fscanf(f, "%d", &hooks) != 1) hooks = -1;
    fclose(f);
  }
  if (hooks < 0)
    return "the loaded amdgpu_nv_peer is older than this library and doesn't say whether it maps NVIDIA VRAM uncached: "
           "rebuild it (make in tools/amd) and load it again";
  if (!(hooks & bit))
    return "amdgpu_nv_peer maps NVIDIA VRAM uncached on no " + arch + " card (built without pahole, or on a kernel "
           "whose page-table function it doesn't know: its load message says which)";
  return "";
}
static char* map_lane(ncclComm* c, const std::string& kind, int fd, uint64_t bytes, std::string& err) {
  if (kind != "host" && getenv("XCCL_TEST_MAP_FAIL")) { err = "XCCL_TEST_MAP_FAIL set"; return nullptr; }  // test
  if (kind != "host") {
    err = uncached_missing(c->dev);
    if (!err.empty()) return nullptr;
  }
  if (kind == "host") {
    void* cpu = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (cpu == MAP_FAILED) { err = "mmap"; return nullptr; }
    c->maps.push_back({cpu, bytes});
    kfdd::Mapping m;
    char* p = (char*)kfdd::userptr(cpu, bytes, err, &m);
    c->kfdMaps.push_back(m);
    return p;
  }
  size_t sz = 0;
  kfdd::Mapping m;
  char* p = (char*)kfdd::import(fd, &sz, err, &m);
  c->kfdMaps.push_back(m);
  if (p && sz < bytes) { err = "dma-buf smaller than the lane"; return nullptr; }
  return p;
}
#endif

#if !XCCL_SYCL
// XCCL_CE: a lane as the copy engines address it: the kernel's own address. CUDA: host lanes registered with CUDA,
// VRAM lanes CUDA's own or imported; HIP: KFD's mappings, which ROCr's SDMA copies take (HIP's own copies don't).
static char* ce_of(ncclComm* c, char* base) {
  (void)c;
  return base;
}
#if XCCL_HIP
// XCCL_CE on the AMD side: ROCr's agent for this card, two copy engines, the ring of signals, the waiter's stream.
// "" when ready, else why not.
struct CeFind {
  uint32_t bdf, dom;
  hsa_agent_t a;
};
static hsa_status_t ce_find_agent(hsa_agent_t a, void* v) {
  CeFind* f = (CeFind*)v;
  hsa_device_type_t t;
  uint32_t bdf = 0, dom = 0;
  if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS || t != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
  if (hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
  if (hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &dom) != HSA_STATUS_SUCCESS) dom = 0;
  if (bdf == f->bdf && dom == f->dom && !f->a.handle) f->a = a;
  return HSA_STATUS_SUCCESS;
}
static std::string ce_rocr_init(ncclComm* c) {
  int bus = 0, devn = 0, dom = 0;
  if (hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, c->dev) != hipSuccess ||
      hipDeviceGetAttribute(&devn, hipDeviceAttributePciDeviceId, c->dev) != hipSuccess)
    return "HIP can't say the card's PCI address";
  if (hipDeviceGetAttribute(&dom, hipDeviceAttributePciDomainId, c->dev) != hipSuccess) dom = 0;
  CeFind f{(uint32_t)(bus << 8 | devn << 3), (uint32_t)dom, {0}};
  hsa_iterate_agents(ce_find_agent, &f);
  if (!f.a.handle) return "ROCr has no agent at this card's PCI address";
  c->ceAgent = f.a;
  // Engine 0 carries HIP's own copies (a waiting chain there held hipMemcpy until it timed out; engines 1-3 left it
  // alone, RX 6800 XT, 2026-12-20): the two highest others, sends on the first. XCCL_CE_ENGINES=s,r: others (0-31).
  uint32_t mask = 0;
  if (hsa_amd_memory_copy_engine_status(f.a, f.a, &mask) != HSA_STATUS_SUCCESS) return "ROCr can't list this card's copy engines";
  uint32_t e[2] = {0, 0};
  int n = 0;
  for (int b = 31; b >= 1 && n < 2; b--)
    if (mask & (1u << b)) e[n++] = 1u << b;
  if (const char* ov = getenv("XCCL_CE_ENGINES")) {
    int a = -1, b = -1;
    if (sscanf(ov, "%d,%d", &a, &b) == 2 && a >= 0 && a < 32 && b >= 0 && b < 32) { e[0] = 1u << a; e[1] = 1u << b; n = 2; }
  }
  if (!n) return "no copy engine apart from the one HIP's own copies use";
  c->ceEngS = e[0];
  c->ceEngR = n > 1 ? e[1] : e[0];
  c->ceGate.resize(kCeRing);
  c->ceDone.resize(kCeRing);
  std::vector<int64_t*> gv(kCeRing), dv(kCeRing);
  for (uint64_t i = 0; i < kCeRing; i++) {
    // GPU-only: no interrupt when they change (1 MiB chains 11.9 against 11.1 GB/s). A signal's value is 8 bytes into
    // the amd_signal_t its handle points at (hsa_amd_signal_value_pointer refused these with 0x1001, ROCm 7).
    if (hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &c->ceGate[i]) != HSA_STATUS_SUCCESS ||
        hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &c->ceDone[i]) != HSA_STATUS_SUCCESS) {
      c->ceGate.resize(i);
      c->ceDone.resize(i);
      return "ROCr could not make the copy engines' signals";
    }
    gv[i] = (int64_t*)(c->ceGate[i].handle + 8);
    dv[i] = (int64_t*)(c->ceDone[i].handle + 8);
  }
  if (hipMalloc((void**)&c->ceGateV, kCeRing * sizeof(void*)) != hipSuccess ||
      hipMalloc((void**)&c->ceDoneV, kCeRing * sizeof(void*)) != hipSuccess ||
      hipMemcpy(c->ceGateV, gv.data(), kCeRing * sizeof(void*), hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(c->ceDoneV, dv.data(), kCeRing * sizeof(void*), hipMemcpyHostToDevice) != hipSuccess ||
      hipHostMalloc((void**)&c->ceSeqDone, 64, hipHostMallocCoherent) != hipSuccess) {
    (void)hipGetLastError();
    return "HIP could not set up the waiter";
  }
  *c->ceSeqDone = 0;
  if (getenv("XCCL_CE_CHECK") && atoi(getenv("XCCL_CE_CHECK"))) {
    if (hipHostMalloc((void**)&c->ceChk, 64, hipHostMallocCoherent) != hipSuccess) return "HIP could not set up XCCL_CE_CHECK";
    memset(c->ceChk, 0, 64);
  }
  return "";
}
// The host opens the gates of queued copies itself and waits for them (the waiter could not be launched)
static void ce_host_drain(ncclComm* c, uint64_t g, uint64_t n) {
  for (uint64_t i = 0; i < n; i++) hsa_signal_store_screlease(c->ceGate[(g + i) & (kCeRing - 1)], 0);
  for (uint64_t i = 0; i < n; i++) {
    hsa_signal_t d = c->ceDone[(g + i) & (kCeRing - 1)];
    while (hsa_signal_wait_scacquire(d, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) >= 1) {}
    hsa_signal_store_screlease(d, 1);
    hsa_signal_store_screlease(c->ceGate[(g + i) & (kCeRing - 1)], 1);
  }
}
#endif
#if XCCL_CUDA
// A stream wait has no timeout and no abort: a copy-engine call whose peer stopped (exited, aborted, or never called)
// would wait for good. To stop it, every flag this side's copy-engine streams wait on (the acknowledgements of its
// sends, the ready flags of its receives: flags only the peer writes and only this side reads) is written past any step
// from another stream, again until the streams are through (a late write of the peer's could lower one); their copies
// then run on whatever the slots hold (the call failed) and the stopped mark stops kernel calls queued behind.
static void ce_release(ncclComm* c) {
  if (!c->ceOn || !c->ceRel || !c->ceIssued) return;
  const uint64_t big = 1ull << 62;
  (void)ce_write(c->ceRel, c->counters + 2 * c->nc, 1);
  auto all = [&] {
    for (const Lane* l : {&c->send, &c->send2}) {
      if (!l->ce) continue;
      for (int ch = 0; ch < c->nc; ch++) {
        (void)ce_write(c->ceRel, lane_ack(l->ce, l->dataBytes, ch), big);
        if (c->sAckAt) (void)ce_write(c->ceRel, c->sAckAt + 64 * ch, big);
      }
    }
    for (const Lane* l : {&c->recv, &c->recv2})
      if (l->ce)
        for (int ch = 0; ch < c->nc; ch++) (void)ce_write(c->ceRel, lane_ready(l->ce, l->dataBytes, ch), big);
  };
  for (int i = 0; i < 5000; i++) {  // 5 s at most: the copies left take milliseconds once nothing waits
    if (i % 100 == 0) all();          // again every 0.1 s, not every ms: writes the stream can't run yet pile up
    if (cudaEventQuery(c->ceSDone) != cudaErrorNotReady && cudaEventQuery(c->ceRDone) != cudaErrorNotReady) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  (void)cudaGetLastError();
}
// The watcher, once a second: a copy-engine call that started (its stream reached it) and has not ended for
// XCCL_TIMEOUT stops as a kernel would: the error flag, where it waited (report_stop), released waits.
static void ce_watch(ncclComm* c) {
  if (!c->ceOn || c->timeout == UINT64_MAX) return;
  const volatile uint64_t* m = (const volatile uint64_t*)((char*)c->errHost + kCeMarks);
  const uint64_t started = m[0], ended = m[1];
  const auto now = std::chrono::steady_clock::now();
  if (ended >= started) { c->ceWatchSeq = 0; return; }
  if (c->ceWatchSeq != started) { c->ceWatchSeq = started; c->ceWatchSince = now; return; }
  if ((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(now - c->ceWatchSince).count() < c->timeout) return;
  if (__atomic_load_n(c->errHost, __ATOMIC_ACQUIRE)) return;  // stopped already
  volatile uint64_t* d = (volatile uint64_t*)((char*)c->errHost + 64);
  d[0] = 4; d[1] = 0; d[2] = started; d[3] = ended;
  __atomic_store_n(c->errHost, 1, __ATOMIC_RELEASE);
  ce_release(c);
}
#endif
#endif

// A communicator of one rank (PyTorch makes them for a size-1 dimension of a device mesh, and ncclCommSplit gives one to
// a rank whose color nobody else has): no peer, no lanes; each call does only its local part (launch_single).
static ncclResult_t comm_init_single(ncclComm_t* out) {
  auto* c = new ncclComm();
  c->rank = 0;
  c->nranks = 1;
  GCHECK(GPU(GetDevice)(&c->dev));
  logf("communicator of 1 rank (local copies only)");
  *out = c;
  return ncclSuccess;
}

static void comm_free(ncclComm* c, bool abort);
static void sweep_aborted();
static ncclResult_t comm_setup(ncclComm* c, ncclComm_t* out, const IdBody& body, int rank);

static ncclResult_t multi_init(ncclComm_t* out, int nranks, const IdBody& body, int rank);
static ncclResult_t multi_same_vendor(ncclComm* c, ncclComm_t* out, int rank, const char* vendor);

static ncclResult_t comm_init(ncclComm_t* out, int nranks, const ncclUniqueId& id, int rank) {
  if (nranks == 1 && rank == 0) return comm_init_single(out);
  if (nranks < 1) return fail(ncclInvalidArgument, "%d ranks", nranks);
  IdBody body;
  memcpy(&body, id.internal, sizeof body);
  if (memcmp(body.magic, "XCCL0001", 8) != 0) return fail(ncclInvalidArgument, "unique id not from xccl (another NCCL on the other rank?)");
  if (nranks > 2) return multi_init(out, nranks, body, rank);  // multi.h
  if (rank < 0 || rank > 1) return fail(ncclInvalidArgument, "rank %d", rank);
  auto* c = new ncclComm();
  c->rank = rank;
  c->nonce = body.nonce;
  ncclResult_t r = comm_setup(c, out, body, rank);
  if (r != ncclSuccess) comm_free(c, true);  // closes the socket: the peer sees the end instead of waiting for good
  return r;
}

static ncclResult_t comm_setup(ncclComm* c, ncclComm_t* out, const IdBody& body, int rank) {
  RelaxedCapture relaxed;
  sweep_aborted();
  GCHECK(GPU(GetDevice)(&c->dev));
  char name[64];
  snprintf(name, sizeof name, "xccl-%016llx", (unsigned long long)body.nonce);
  // XCCL_TIMEOUT: how long a transfer waits for the peer; XCCL_INIT_TIMEOUT: how long init waits for the peer to turn
  // up and to answer (PyTorch creates communicators lazily, so one rank may arrive minutes after the other). 0: no limit.
  const uint64_t tmoS = std::min<uint64_t>(env_u64("XCCL_TIMEOUT", 300), 100000000ull);  // up to ~3 years
  const uint64_t initS = std::min<uint64_t>(env_u64("XCCL_INIT_TIMEOUT", 1800), 100000000ull);
  // every wait of this init (connecting, each message) ends at one deadline, a signal or not
  struct DeadlineScope {
    explicit DeadlineScope(uint64_t s) {
      t_deadline = s ? std::chrono::steady_clock::now() + std::chrono::seconds(s) : Deadline{};
    }
    ~DeadlineScope() { t_deadline = Deadline{}; }
  } deadlineScope(initS);
  if (rank == 0) {
    int l = sock_listen(name);
    if (l < 0) return fail(ncclSystemError, "listen on @%s: %s", name, strerror(errno));
    if (wait_readable(l, t_deadline)) c->sock = accept4(l, nullptr, nullptr, SOCK_CLOEXEC);
    close(l);
  } else {
    c->sock = sock_connect(name, t_deadline);
  }
  if (c->sock < 0) return fail(ncclSystemError, "bootstrap socket @%s: %s", name, strerror(errno));
  // auto (the default): the VRAMShare lane, and host lanes if either card can't share its memory that way (no
  // VRAMShare nvidia-drm, no amdgpu_nv_peer); an explicit XCCL_TRANSPORT fails instead of falling back
  const char* tr = getenv("XCCL_TRANSPORT") ? getenv("XCCL_TRANSPORT") : "auto";
  // The NVIDIA rank allocates the lanes and the AMD rank maps them. XCCL_ROLE=peer (test mode, CUDA build): this
  // NVIDIA card plays the AMD rank's part, so the protocol can be tested on two NVIDIA cards.
  const bool peerRole = XCCL_HIP || XCCL_SYCL || (getenv("XCCL_ROLE") && strcmp(getenv("XCCL_ROLE"), "peer") == 0);
  const char* myVendor = XCCL_HIP || XCCL_SYCL ? GPU_VENDOR : peerRole ? "nvidia-peer" : GPU_VENDOR;
  // Channels: XCCL_CHANNELS when set (rank 0's first); otherwise each card suggests a quarter of its compute units
  // (4-32) and the smaller suggestion wins, so a small card's units aren't all spinning during a call (RX 470: 32 CUs,
  // 8 channels; two RTX 3090s: 20). XCCL_MIN_CHUNK_KB likewise, defaulting to 64 KiB above 8 channels, 4 below.
  int sms = 0;
#if XCCL_CUDA
  (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, c->dev);
#elif XCCL_HIP
  (void)hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, c->dev);
#else
  sms = xsy_cores(c->dev);  // Xe cores (an Arc B580: 20, so 5 channels), or the CPU test device's threads
#endif
  const int myNcSet = (int)env_u64("XCCL_CHANNELS", 0), myNcSuggest = std::max(4, std::min(32, sms / 4));
  const unsigned long long myMinSet = env_u64("XCCL_MIN_CHUNK_KB", 0);
  const std::string myBus = my_pci_bus(c->dev);
  const unsigned long long myVramChunk = env_u64("XCCL_VRAM_CHUNK_KB", 128);
  // 9th field: 1, this build knows the second NVIDIA -> AMD lane (an older one sends 8 fields and reads 8)
  // 10th and 11th fields: XCCL_CE (0 off, 1 on, 2 unset) and XCCL_CE_MIN_KB (builds before 2026-12-20 neither send nor
  // read them: sscanf stops at their format's end)
  const char* ceEnv = getenv("XCCL_CE");
  const int myCeWish = !ceEnv || !*ceEnv ? 2 : atoi(ceEnv) != 0 ? 1 : 0;
  const unsigned long long myCeKB = env_u64("XCCL_CE_MIN_KB", 4096);
  if (!msg_send(c->sock, -1, "HELLO %s %d %d %llu %s %llu %s %llu 1 %d %llu", myVendor, myNcSet, myNcSuggest,
                (unsigned long long)env_u64("XCCL_SLOT_KB", 1024), tr, myMinSet, myBus.c_str(), myVramChunk, myCeWish,
                myCeKB))
    return fail(ncclSystemError, "bootstrap send");
  std::string hello;
  if (!msg_recv(c->sock, hello)) return fail(ncclSystemError, "bootstrap: peer gone");
  char pv[16], ptr[16];
  int pncSet = 0, pncSuggest = 8;
  unsigned long long pslot, pminSet = 0, pvramChunk = 0, pn2b = 0, pceKB = 0;
  int pceWish = 2;
  char pbus[64] = "-";  // the peer's PCI address (a build from before 2026-12-09 doesn't send it: 6 fields)
  // 8th field: the peer's XCCL_VRAM_CHUNK_KB (a build from before 2026-12-20 neither sends it nor reads it)
  const int nf = sscanf(hello.c_str(), "HELLO %15s %d %d %llu %15s %llu %63s %llu %llu %d %llu", pv, &pncSet, &pncSuggest,
                        &pslot, ptr, &pminSet, pbus, &pvramChunk, &pn2b, &pceWish, &pceKB);
  if (nf < 6 || nf > 11) return fail(ncclInternalError, "bad hello '%s' (the same xccl on both ranks?)", hello.c_str());
  // both builds know the second NVIDIA -> AMD lane: the NVIDIA rank then always says whether it offers one
  const bool n2bKnown = nf >= 9 && pn2b == 1;
  if (strcmp(pv, myVendor) == 0) return multi_same_vendor(c, out, rank, myVendor);  // both NVIDIA or both AMD: multi.h
  if (peerRole && strcmp(pv, "nvidia") != 0) return fail(ncclInvalidUsage, "the peer is a %s card: one rank must be the NVIDIA card that owns the lanes", pv);
  // rank 0's settings
  const int ncSet0 = rank == 0 ? myNcSet : pncSet, ncSet1 = rank == 0 ? pncSet : myNcSet;
  c->nc = ncSet0 ? ncSet0 : ncSet1 ? ncSet1 : std::min(myNcSuggest, pncSuggest);
  c->slot = (rank == 0 ? env_u64("XCCL_SLOT_KB", 1024) : pslot) << 10;
  c->transport = rank == 0 ? tr : ptr;
  const unsigned long long minSet0 = rank == 0 ? myMinSet : pminSet, minSet1 = rank == 0 ? pminSet : myMinSet;
  c->minChunk = (minSet0 ? minSet0 : minSet1 ? minSet1 : (c->nc > 8 ? 64 : 4)) << 10;
  if (c->minChunk < 256) c->minChunk = 256;  // 0 would make a call's chunk 0 elements: a division by zero in the kernel
  // both sides chunk alike: the new rule only when both know it (an older peer chunks the old way), at rank 0's size
  c->vramChunk = nf >= 8 ? (rank == 0 ? myVramChunk : pvramChunk) << 10 : 0;
  if (c->vramChunk && c->vramChunk < c->minChunk) c->vramChunk = c->minChunk;
  if (c->nc < 1 || c->nc > 64 || c->slot < 4096) return fail(ncclInvalidArgument, "XCCL_CHANNELS %d / XCCL_SLOT_KB %llu", c->nc, (unsigned long long)(c->slot >> 10));
  const uint64_t laneBytes = lane_bytes(c->nc, c->slot);
  const uint64_t dataBytes = (uint64_t)c->nc * kNS * c->slot;
  std::string err;
#if !XCCL_SYCL
  // The copy engines: XCCL_CE=1 on either rank turns them on for both (a launcher may pass settings to one side only),
  // XCCL_CE=0 on either keeps both off; the size from the rank that asked (rank 0 when both did). Both then give calls
  // of that size or more whole-slot chunks on every route (launch_t), so either side may move its part with the
  // copy engines or with the kernel. With an older peer (no 10th field) only this side's XCCL_CE counts.
  if (nf >= 11) {
    const int w0 = rank == 0 ? myCeWish : pceWish, w1 = rank == 0 ? pceWish : myCeWish;
    const unsigned long long kb0 = rank == 0 ? myCeKB : pceKB, kb1 = rank == 0 ? pceKB : myCeKB;
    c->ceWant = w0 != 0 && w1 != 0 && (w0 == 1 || w1 == 1);
    c->ceMin = (w0 == 1 ? kb0 : kb1) << 10;
    c->ceChunks = c->ceWant;
    // XCCL_CE_HERE=0 (or the other side's vendor, amd / nvidia / intel): the chunks as agreed, this side's part with
    // the kernel (to tell which side's engines pay; a vendor name works through launchers that pass both sides alike)
    if (const char* h = getenv("XCCL_CE_HERE"))
      if (*h && strcmp(h, "1") && strcmp(h, GPU_VENDOR)) c->ceWant = false;
  } else {
    c->ceWant = myCeWish == 1;
    c->ceMin = myCeKB << 10;
  }
#endif
  if (!peerRole) {
#if XCCL_CUDA
  // lane A2N (we receive): our VRAM, or host memory. Lane N2A (we send): host memory; with vram2 the peer's VRAM,
  // which the peer exports and we map through VRAMShare (each card then reads only its own VRAM and writes the other's)
  const bool fallback = c->transport == "auto";
  std::string want = fallback ? "vram" : c->transport;
  if (fallback) {
    std::string why;
    if (!auto_prefers_vram(myBus, pbus, why)) {
      want = "host";
      logf("%s: host-memory lanes, the faster path in that layout (XCCL_TRANSPORT=vram for VRAMShare's)", why.c_str());
    } else if (dbg()) {
      logf("auto: %s: the VRAMShare lane first", why.c_str());
    }
  }
  // XCCL_N2A=vram: the NVIDIA -> AMD lane in our own VRAM too (VRAMShare's export). We write it locally and the AMD card
  // reads it across PCIe, so neither direction touches system RAM. An AMD card that can't see another card's writes
  // into its own VRAM while a kernel runs (RX 400/500) can still read ours. Explicit: no fallback when it fails.
  // host (the default): the lane in system RAM only. auto: system RAM, plus the VRAM lane for large calls (below).
  const char* n2aEnv = getenv("XCCL_N2A") ? getenv("XCCL_N2A") : "host";
  if (strcmp(n2aEnv, "auto") != 0 && strcmp(n2aEnv, "host") != 0 && strcmp(n2aEnv, "vram") != 0)
    return fail(ncclInvalidArgument, "XCCL_N2A=%s (auto, host or vram)", n2aEnv);
  const bool n2aVram = strcmp(n2aEnv, "vram") == 0, n2aAuto = strcmp(n2aEnv, "auto") == 0;
  char *n2a = nullptr, *a2n = nullptr;
  for (int attempt = 0;; attempt++) {
  int fdN2A = -1, fdA2N = -1;
  const bool vram2 = want == "vram2", vram = want == "vram" || vram2;
  if (vram2 && n2aVram) return fail(ncclInvalidArgument, "XCCL_N2A=vram with XCCL_TRANSPORT=vram2 (that lane is the peer's VRAM)");
  n2a = nullptr;
  auto closeFds = [&] {
    if (fdN2A >= 0) close(fdN2A);
    if (fdA2N >= 0) close(fdA2N);
    fdN2A = fdA2N = -1;
  };
  if (!vram2) {
    n2a = n2aVram ? vram_lane(c, laneBytes, &fdN2A, err) : host_lane(c, laneBytes, &fdN2A, err);
    if (!n2a) {
      closeFds();
      return fail(ncclSystemError, "N->A lane (%s): %s", n2aVram ? "vram" : "host", err.c_str());
    }
  }
  a2n = vram ? vram_lane(c, laneBytes, &fdA2N, err) : host_lane(c, laneBytes, &fdA2N, err);
  if (!a2n && vram && fallback) {
    logf("the VRAMShare lane isn't available here (%s): host-memory lanes instead", err.c_str());
    closeFds();
    want = "host";
    continue;
  }
  if (!a2n) {
    closeFds();
    return fail(ncclSystemError, "A->N lane (%s): %s", want.c_str(), err.c_str());
  }
  if (!vram2) msg_send(c->sock, fdN2A, "LANE n2a %s %llu", n2aVram ? "vram" : "host", (unsigned long long)laneBytes);
  msg_send(c->sock, fdA2N, "LANE a2n %s %llu", vram ? "vram" : "host", (unsigned long long)laneBytes);
  closeFds();
  if (vram2) {  // the peer's VRAM lane comes back
    std::string m;
    int fd = -1;
    unsigned long long pb = 0;
    if (!msg_recv(c->sock, m, &fd) || fd < 0 || sscanf(m.c_str(), "LANE n2a vram %llu", &pb) != 1) {
      if (fd >= 0) close(fd);
      return fail(ncclSystemError, "vram2: no VRAM lane from the peer (%s)", m.c_str());
    }
    cudaFree(nullptr);
    vramshare::Import im;
    std::string e = vramshare::import(c->dev, fd, im);
    close(fd);
    if (!e.empty()) return fail(ncclSystemError, "vram2: mapping the peer's VRAM lane: %s", e.c_str());
    c->vsImports.push_back(im);
    if (im.size < laneBytes) return fail(ncclSystemError, "vram2: the peer's lane is smaller than ours");
    n2a = (char*)im.ptr;
  }
  std::string r;
  if (!msg_recv(c->sock, r)) return fail(ncclSystemError, "bootstrap: peer gone while mapping the lanes");
  unsigned long long poff = 0, pmagic = 0;
  if (vram2 && sscanf(r.c_str(), "PROBE %llu %llx", &poff, &pmagic) == 2) {
    // the peer checks that its kernels see our writes into its VRAM: we write the value it names where it says
    if (poff + 8 > laneBytes || cudaMemcpy(n2a + poff, &pmagic, 8, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
      return fail(ncclSystemError, "vram2: writing the peer's check value failed");
    msg_send(c->sock, -1, "PROBED");
    if (!msg_recv(c->sock, r)) return fail(ncclSystemError, "bootstrap: peer gone while checking the lanes");
  }
  if (r.rfind("MAPPED ok", 0) == 0) break;
  if (fallback && want != "host" && attempt == 0 && !n2aVram) {
    logf("the peer could not map the VRAMShare lane (%s): host-memory lanes instead", r.c_str());
    msg_send(c->sock, -1, "RETRY host");
    want = "host";
    continue;
  }
  msg_send(c->sock, -1, "ABORT");
  return fail(ncclSystemError, "the AMD rank could not map the lanes: %s", r.c_str());
  }
  c->transport = want;
  c->n2aKind = want == "vram2" ? "vram2" : n2aVram ? "vram" : "host";
  // the acknowledgements in our own VRAM for an AMD or Intel peer, as that peer's rAckAt (Intel: as for AMD, so each
  // flag is polled by the card whose memory holds it; the other way round not tried on Intel)
  if (want == "vram2" && (strcmp(pv, "amd") == 0 || strcmp(pv, "intel") == 0))
    c->sAckAt = (uint64_t*)(a2n + dataBytes + (uint64_t)c->nc * 512);
  c->send = {n2a, dataBytes};
  c->recv = {a2n, dataBytes};
  // The second NVIDIA -> AMD lane (XCCL_N2A=auto). On an RTX 3090 + RX 6800 XT, both on CPU root ports (2026-12-20),
  // the NVIDIA -> AMD lane in this card's VRAM, read by the AMD card, was faster than in system RAM for calls of 1 MiB and more
  // (all-reduce 16 MiB 11.7 against 10.6 GB/s, 256 MiB 12.5 against 11.1; reduce-scatter and all-gather alike) and
  // about 2 % slower below (4 B 14.4 against 13.5 us). Not the default: a call running beside the cards' own kernels
  // (FSDP2 overlaps its all-gathers and reduce-scatters with compute) was 1-5 % slower on it, though faster alone, so
  // DDP's steps were 6 % shorter with both lanes and FSDP2's 0.4-4.6 % longer. With the 3090 behind the X570 chipset it was slower (DDP 11-12 % longer), and with an
  // RX 470 (PCIe 3.0) next to an RTX 3080, both on CPU lanes of a B550 board, the VRAM lane alone was too (64 MiB 1.6
  // against 1.9 GB/s): so only with this card on a CPU root port and both cards' slots at 16 GT/s or more (the RX 470
  // also differs in its chip: not told apart yet). Not measured with an Intel card (with an Arc B580 the VRAM lane
  // alone was the slower one). XCCL_N2A_VRAM_KB: from how many KiB (0: one lane).
  if (n2bKnown && want == "vram" && !n2aVram) {
    const uint64_t vramKb = env_u64("XCCL_N2A_VRAM_KB", 1024);
    const std::vector<std::string> nvChain = pci_chain(myBus), amdChain = pci_chain(pbus);
    const double nvGts = slot_max_gts(nvChain), amdGts = slot_max_gts(amdChain);
    const bool cpuPort = nvChain.size() == 2 && nvGts >= 16 && amdGts >= 16;
    char* n2b = nullptr;
    int fd = -1;
    std::string why;
    if (!n2aAuto) why = "XCCL_N2A=host";
    else if (!vramKb) why = "XCCL_N2A_VRAM_KB=0";
    else if (strcmp(pv, "amd") != 0) why = std::string("the peer is a ") + pv + " card";
    else if (nvChain.size() != 2) why = "this card is not on a CPU root port";
    else if (!cpuPort) why = "a slot below 16 GT/s (this card's " + std::to_string((int)nvGts) + ", the AMD card's " +
                             std::to_string((int)amdGts) + ")";
    else if (!(n2b = vram_lane(c, laneBytes, &fd, err))) why = "its VRAM lane: " + err;
    if (n2b) {
      msg_send(c->sock, fd, "LANE n2b vram %llu %llu", (unsigned long long)laneBytes, (unsigned long long)vramKb);
      close(fd);
      std::string r;
      if (!msg_recv(c->sock, r)) return fail(ncclSystemError, "bootstrap: peer gone while mapping the second lane");
      if (r == "N2B ok") {
        c->send2 = {n2b, dataBytes};
        c->n2aVramMin = vramKb << 10;
      } else {
        why = "the peer could not map it (" + r + ")";
      }
    } else {
      msg_send(c->sock, -1, "N2B none");
    }
    if (!c->n2aVramMin && (dbg() || (n2aAuto && vramKb && strcmp(pv, "amd") == 0 && cpuPort)))
      logf("one NVIDIA -> AMD lane, in system RAM: %s", why.c_str());
  }
#endif
  } else {
  char* lanes[2] = {nullptr, nullptr};
  const bool vram2 = c->transport == "vram2";
  std::string a2nKind = "host";
  for (int round = 0;; round++) {
    // every lane of this round first (so a retry starts on a clean socket), then map them
    struct Offer { std::string which, kind; unsigned long long bytes; int fd; };
    std::vector<Offer> offers;
    for (int i = 0; i < (vram2 && round == 0 ? 1 : 2); i++) {
      std::string m;
      int fd = -1;
      if (!msg_recv(c->sock, m, &fd) || fd < 0) {
        for (auto& o : offers) close(o.fd);
        return fail(ncclSystemError, "bootstrap: no lane from the NVIDIA rank");
      }
      char which[8] = "", kind[8] = "";
      unsigned long long bytes = 0;
      sscanf(m.c_str(), "LANE %7s %7s %llu", which, kind, &bytes);
      offers.push_back({which, kind, bytes, fd});
    }
    std::string ferr;
    for (auto& o : offers) {
      char* p = ferr.empty() ? map_lane(c, o.kind, o.fd, o.bytes, err) : nullptr;
      close(o.fd);
      if (!p && ferr.empty()) ferr = "the " + o.which + " lane (" + o.kind + "): " + err;
      if (p) lanes[o.which == "n2a" ? 0 : 1] = p;
      if (o.which == "a2n") a2nKind = o.kind;
      if (o.which == "n2a") c->n2aKind = o.kind;
    }
    if (ferr.empty()) break;
    msg_send(c->sock, -1, "MAPPED fail %s", ferr.c_str());
    std::string next;
    if (!msg_recv(c->sock, next) || next.rfind("RETRY", 0) != 0) return fail(ncclSystemError, "mapping %s", ferr.c_str());
    logf("could not map %s: the lane owner offers host-memory lanes instead", ferr.c_str());
  }
  if (!vram2) c->transport = a2nKind;
  if (vram2) c->n2aKind = "vram2";
  if (vram2) {  // our own VRAM as the lane we receive on, for the lane owner to map
#if XCCL_CUDA
    int fd = -1;
    lanes[0] = vram_lane(c, laneBytes, &fd, err);
    if (!lanes[0]) {
      msg_send(c->sock, -1, "MAPPED fail %s", err.c_str());
      return fail(ncclSystemError, "vram2: our VRAM lane: %s", err.c_str());
    }
    msg_send(c->sock, fd, "LANE n2a vram %llu", (unsigned long long)laneBytes);
    close(fd);
#elif XCCL_SYCL
    // Our own VRAM as the NVIDIA -> Intel lane: the NVIDIA card writes into it across PCIe (VRAMShare's import of our
    // dma-buf; xe hands its VRAM to NVIDIA's import only with xe_nv_peer loaded, and refuses it otherwise), and our
    // kernels read it locally, uncached as every lane here. As on AMD, a check first: our kernel watches the lane's
    // first word while the NVIDIA card writes it, and the lane is used only if the kernel sees the write.
    auto refuse = [&](const std::string& why) {
      msg_send(c->sock, -1, "MAPPED fail %s", why.c_str());
      return fail(ncclInvalidUsage, "XCCL_TRANSPORT=vram2: %s", why.c_str());
    };
    if (access("/sys/module/xe_nv_peer", F_OK) != 0)
      return refuse("xe_nv_peer is not loaded (xe refuses the NVIDIA card's import of its memory)");
    int fd = -1;
    void* own = xsy::export_vram(c->dev, laneBytes, &fd, err);
    if (!own) return refuse("exporting the lane: " + err);
    c->ownLanes.push_back(own);
    if (syclMemset(own, 0, laneBytes) != syclSuccess || syclDeviceSynchronize() != syclSuccess) {
      close(fd);
      return refuse("clearing the lane failed");
    }
    lanes[0] = (char*)own;
    msg_send(c->sock, fd, "LANE n2a vram %llu", (unsigned long long)laneBytes);
    close(fd);
    // the check: st[1] = 1 once the kernel runs, st[0] = 1 if it saw the value, 0 if not. This kernel can't tell time
    // and a load of local memory is ~0.1 us, so it polls until we say stop (st[2], two seconds after the NVIDIA card
    // wrote; a cap of 2^31 loads in case we never do)
    uint32_t* st = nullptr;
    if (syclHostAlloc((void**)&st, 64) != syclSuccess) return refuse("host memory for the lane check");
    st[0] = 0xffffffffu;
    st[1] = 0;
    st[2] = 0;
    const uint64_t magic = 0x5843434c50524f42ull ^ c->nonce;  // "XCCLPROB" and this communicator's id
    syclStream_t ps = nullptr;
    bool ran = syclStreamCreateWithFlags(&ps, 0) == syclSuccess;
    if (ran) {
      uint64_t* lane = (uint64_t*)own;
      ps->single_task([=]() {
        // the uncached load, then a fence: without it the compiler may read once and spin on that value (this loop has
        // no other effect), which looked like the card not seeing the write (2026-12-17/18)
        auto rd = [&]() -> uint64_t {
          const uint64_t x = xsy::ld_uc(lane);
          sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
          return x;
        };
        uint64_t v = rd();
        const uint64_t first = v;
        xsy::st_uc(st + 1, 1u);
        sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
        uint32_t k = 0;
        for (; v != magic && k < 0x80000000u; k++) {
          v = rd();
          if ((k & 255) == 0 && xsy::ld_uc(st + 2) != 0) break;
        }
        xsy::st_uc(st + 3, k);  // for the diagnosis: loads, the first and the last value read
        xsy::st_uc((uint64_t*)(st + 4), first);
        xsy::st_uc((uint64_t*)(st + 6), v);
        xsy::st_uc(st, v == magic ? 1u : 0u);
        sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
      });
    }
    for (int i = 0; ran && i < 5000 && __atomic_load_n(&st[1], __ATOMIC_ACQUIRE) == 0; i++) usleep(1000);
    ran = ran && __atomic_load_n(&st[1], __ATOMIC_ACQUIRE) == 1;
    std::string ans;
    if (ran) {
      msg_send(c->sock, -1, "PROBE 0 %llx", (unsigned long long)magic);
      if (!msg_recv(c->sock, ans) || ans != "PROBED") ran = false;
    }
    for (int i = 0; i < 2000 && __atomic_load_n(&st[0], __ATOMIC_ACQUIRE) == 0xffffffffu; i++) usleep(1000);
    __atomic_store_n(&st[2], 1u, __ATOMIC_RELEASE);  // stop polling
    if (ps) {
      (void)syclStreamSynchronize(ps);
      (void)syclStreamDestroy(ps);
    }
    const uint32_t seen = __atomic_load_n(&st[0], __ATOMIC_ACQUIRE);
    char diag[160];
    snprintf(diag, sizeof diag, "%u loads, first %016llx, last %016llx, wanted %016llx", st[3],
             (unsigned long long)*(uint64_t*)(st + 4), (unsigned long long)*(uint64_t*)(st + 6), (unsigned long long)magic);
    if (dbg()) logf("vram2 check: %s", diag);
    (void)syclFreeHost(st);
    if (!ran) return refuse("the lane check did not run");
    if (seen != 1) {
      uint64_t back = 0;  // did the write land? (a copy after the kernel ended, so not the running kernel's view)
      (void)syclMemcpy(&back, own, 8, 0);
      return refuse(std::string("a running kernel on this Intel card never saw the NVIDIA card's write into its VRAM") +
                    (back == magic ? " (a copy after it ended reads the value: the write landed; " : " (the write is not there either; ") + diag + ")");
    }
    if (syclMemset(own, 0, 64) != syclSuccess || syclDeviceSynchronize() != syclSuccess) return refuse("clearing the lane failed");
    if (dbg()) logf("vram2: our kernels see the NVIDIA card's writes into our VRAM: the lane is ours (%s)", diag);
#else
    // Our own VRAM as the NVIDIA -> AMD lane: the NVIDIA card writes into it across PCIe (VRAMShare's import of our
    // dma-buf; amdgpu_nv_peer makes amdgpu hand over VRAM instead of moving the buffer to system RAM), and our kernels
    // read it locally. That needs a running kernel to see another card's writes into this card's VRAM, which a
    // caching card doesn't: an RX 400/500 (gfx8) has no cache type per page, and stock ROCm keeps even fine-grained
    // VRAM cached there (the patch set's gfx8-coherent-vram-aperture fixes that; HSA_DISABLE_CACHE=1 does too, for
    // every allocation). So after the lane is mapped, a check: our kernel watches the lane's first word while the NVIDIA
    // card writes it, and the lane is used only if the kernel sees the write.
    auto refuse = [&](const std::string& why) {
      msg_send(c->sock, -1, "MAPPED fail %s", why.c_str());
      return fail(ncclInvalidUsage, "XCCL_TRANSPORT=vram2: %s", why.c_str());
    };
    if (access("/sys/module/amdgpu_nv_peer", F_OK) != 0)
      return refuse("amdgpu_nv_peer is not loaded (amdgpu would hand the NVIDIA card system RAM instead of VRAM)");
    void* own = nullptr;
    // uncached: on gfx8 with the patched ROCm this lands in the uncached aperture (fine-grained does not: ROCm's
    // fine-grained VRAM never reaches the thunk as fine-grained there); on gfx9+ it sets the page's cache type
    if (hipExtMallocWithFlags(&own, laneBytes, hipDeviceMallocUncached) != hipSuccess)
      return refuse("hipExtMallocWithFlags of the lane failed");
    c->ownLanes.push_back(own);
    if (hipMemset(own, 0, laneBytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess)
      return refuse("clearing the lane failed");
    int fd = -1;
    uint64_t off = 0;
    if (hsa_amd_portable_export_dmabuf(own, laneBytes, &fd, &off) != HSA_STATUS_SUCCESS || off != 0) {
      if (fd >= 0) close(fd);
      return refuse("exporting the lane as a dma-buf failed");
    }
    lanes[0] = (char*)own;
    msg_send(c->sock, fd, "LANE n2a vram %llu", (unsigned long long)laneBytes);
    close(fd);
    // the check (probe_kernel)
    int* st = nullptr;
    if (hipHostMalloc((void**)&st, 64, hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess)
      return refuse("host memory for the lane check");
    st[0] = -1;
    st[1] = 0;
    hipStream_t ps = nullptr;
    int khz = 0;
    (void)hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, c->dev);
    if (khz <= 0) khz = 25000;
    const uint64_t magic = 0x5843434c50524f42ull ^ c->nonce;  // "XCCLPROB" and this communicator's id
    bool ran = hipStreamCreateWithFlags(&ps, hipStreamNonBlocking) == hipSuccess;
    if (ran) {
      probe_kernel<<<1, 1, 0, ps>>>((uint64_t*)own, magic, 2000ull * khz, st);  // two seconds
      ran = hipGetLastError() == hipSuccess;
    }
    for (int i = 0; ran && i < 5000 && __atomic_load_n(&st[1], __ATOMIC_ACQUIRE) == 0; i++) usleep(1000);
    ran = ran && __atomic_load_n(&st[1], __ATOMIC_ACQUIRE) == 1;
    std::string ans;
    if (ran) {
      msg_send(c->sock, -1, "PROBE 0 %llx", (unsigned long long)magic);
      if (!msg_recv(c->sock, ans) || ans != "PROBED") ran = false;
    }
    if (ps) {
      (void)hipStreamSynchronize(ps);
      (void)hipStreamDestroy(ps);
    }
    const int seen = __atomic_load_n(&st[0], __ATOMIC_ACQUIRE);
    (void)hipHostFree(st);
    if (!ran) return refuse("the lane check did not run");
    if (seen != 1) {
      hipDeviceProp_t prop{};
      (void)hipGetDeviceProperties(&prop, c->dev);
      return refuse(std::string("a running kernel on this ") + prop.gcnArchName + " card never saw the NVIDIA card's write "
                    "into its VRAM (an RX 400/500 needs ROCm with the gfx8-coherent-vram-aperture patch, or "
                    "HSA_DISABLE_CACHE=1)");
    }
    if (hipMemset(own, 0, 64) != hipSuccess || hipDeviceSynchronize() != hipSuccess) return refuse("clearing the lane failed");
    if (dbg()) logf("vram2: our kernels see the NVIDIA card's writes into our VRAM: the lane is ours");
#endif
  }
  msg_send(c->sock, -1, "MAPPED ok");
  c->recv = {lanes[0], dataBytes};  // N2A: we receive
  c->send = {lanes[1], dataBytes};  // A2N: we send
  // the second NVIDIA -> AMD lane (the lane owner's XCCL_N2A=auto): offered, or "N2B none"
  if (n2bKnown && c->transport == "vram" && c->n2aKind == "host") {
    std::string m;
    int fd = -1;
    if (!msg_recv(c->sock, m, &fd)) return fail(ncclSystemError, "bootstrap: peer gone before the second lane");
    unsigned long long bytes = 0, kb = 0;
    if (fd >= 0 && sscanf(m.c_str(), "LANE n2b vram %llu %llu", &bytes, &kb) == 2 && kb) {
      char* p = bytes >= laneBytes ? map_lane(c, "vram", fd, bytes, err) : nullptr;
      close(fd);
      if (p) {
        c->recv2 = {p, dataBytes};
        c->n2aVramMin = kb << 10;
        msg_send(c->sock, -1, "N2B ok");
      } else {
        msg_send(c->sock, -1, "N2B fail %s", bytes < laneBytes ? "the lane is too small" : err.c_str());
        logf("could not map the second NVIDIA -> AMD lane (%s): one lane, in system RAM",
             bytes < laneBytes ? "the lane is too small" : err.c_str());
      }
    } else {
      if (fd >= 0) close(fd);
      if (m != "N2B none") msg_send(c->sock, -1, "N2B fail unexpected '%s'", m.c_str());
    }
  }
#if XCCL_HIP || XCCL_SYCL
  if (vram2) c->rAckAt = (uint64_t*)(lanes[1] + dataBytes + (uint64_t)c->nc * 512);  // the NVIDIA card's lane: sAckAt
#endif
  }
#if XCCL_CUDA
  GCHECK(cudaHostAlloc((void**)&c->errHost, 8192, cudaHostAllocMapped));  // flags, report_stop's diagnosis, ceMarks
  GCHECK(cudaHostGetDevicePointer((void**)&c->errDev, c->errHost, 0));
  c->abortHost = c->errHost + 1;
  c->abortDev = c->errDev + 1;
  c->timeout = tmoS ? tmoS * 1000000000ull : UINT64_MAX;
#elif XCCL_SYCL
  GCHECK(syclHostAlloc((void**)&c->errHost, 8192));  // flags, diagnosis (USM host memory: the kernel and we see it)
  c->errDev = c->errHost;
  c->abortHost = c->errHost + 1;
  c->abortDev = c->errDev + 1;
  c->timeout = UINT64_MAX;                  // the kernel can't tell time here: the watcher stops a call that waits too long
  c->tmoNs = tmoS * 1000000000ull;          // 0: no limit
#else
  GCHECK(hipHostMalloc((void**)&c->errHost, 8192, hipHostMallocCoherent | hipHostMallocMapped));  // flags, diagnosis
  c->errDev = c->errHost;
  c->abortHost = c->errHost + 1;
  c->abortDev = c->errDev + 1;
  int khz = 0;
  GCHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, c->dev));
  if (khz <= 0) {  // a timeout of 0 ticks would fail every wait at once
    logf("the GPU reports a wall-clock rate of %d kHz: taking 25000 (an RX 470's)", khz);
    khz = 25000;
  }
  c->timeout = tmoS ? tmoS * (uint64_t)khz * 1000ull : UINT64_MAX;
#endif
  *c->errHost = 0;
  *c->abortHost = 0;
  memset((char*)c->errHost + 64, 0, 4096 - 64);
  // sent, received, the stopped mark, waitSend's; then sent, received, waitSend's for the second NVIDIA -> AMD lane
  GCHECK(GPU(Malloc)((void**)&c->counters, (6 * c->nc + 1) * sizeof(uint64_t)));
  GCHECK(GPU(Memset)(c->counters, 0, (6 * c->nc + 1) * sizeof(uint64_t)));
#if !XCCL_SYCL
  if (c->ceWant) {
    for (Lane* l : {&c->send, &c->recv, &c->send2, &c->recv2}) l->ce = l->base ? ce_of(c, l->base) : nullptr;
#if XCCL_CUDA
    if (!ce_supported(c->dev)) {
      logf("XCCL_CE: this card has no 64-bit stream waits: the transfer kernel only");
    } else {
      GCHECK(GPU(StreamCreateWithFlags)(&c->ceS, GPU(StreamNonBlocking)));
      GCHECK(GPU(StreamCreateWithFlags)(&c->ceR, GPU(StreamNonBlocking)));
      GCHECK(GPU(StreamCreateWithFlags)(&c->ceRel, GPU(StreamNonBlocking)));
      {
        CUdevice d;
        int v = 0;
        const char* f = getenv("XCCL_CE_FLUSH");
        c->ceFlush = (!f || atoi(f)) && cuDeviceGet(&d, c->dev) == CUDA_SUCCESS &&
                     cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, d) == CUDA_SUCCESS && v;
        if (dbg()) logf("XCCL_CE: receive waits %s the peer's writes", c->ceFlush ? "flush" : "can't flush");
      }
      GCHECK(GPU(EventCreateWithFlags)(&c->ceFork, GPU(EventDisableTiming)));
      GCHECK(GPU(EventCreateWithFlags)(&c->ceSDone, GPU(EventDisableTiming)));
      GCHECK(GPU(EventCreateWithFlags)(&c->ceRDone, GPU(EventDisableTiming)));
      c->hostCtr.assign(6 * c->nc + 1, 0);
      ce_preload();
      c->ceOn = true;
    }
#else
    const std::string why = ce_rocr_init(c);
    if (!why.empty()) {
      logf("XCCL_CE: %s: the transfer kernel only", why.c_str());
    } else {
      c->hostCtr.assign(6 * c->nc + 1, 0);
      ce_preload();
      { GPU(FuncAttributes) a; (void)GPU(FuncGetAttributes)(&a, (const void*)ce_waiter); }
      c->ceOn = true;
    }
#endif
  }
#endif
  GCHECK(GPU(DeviceSynchronize)());
  std::string ready;
  msg_send(c->sock, -1, "READY");
  if (!msg_recv(c->sock, ready) || ready != "READY") return fail(ncclSystemError, "bootstrap: peer not ready");
  // later messages (ncclCommSplit's) wait as long as the peer takes, as NCCL's do: a peer that exits ends the wait,
  // and so does our own abort (the wake eventfd)
  // vram, smaller chunks than the slot: on an RTX 3090 + RX 6800 XT (2026-12-19) in-place all-reduces of 4-16 MiB ran
  // 33-49 % faster with 128 KiB than with one 1 MiB chunk a channel, and DDP's steps 10 % shorter. Through system RAM
  // the large chunks stay faster (256 MiB: 4.0 against 3.7 GB/s behind a chipset), and vram2 (the 3090 writing into the
  // RX 6800 XT's memory one way) gained nothing (1-4 MiB 3-4 % slower), so those keep them. So does a pair with an Intel
  // card: not measured there, and its kernel fences at system scope after every chunk.
  const bool intel = strcmp(pv, "intel") == 0 || strcmp(myVendor, "intel") == 0;
  c->chunkCap = c->transport == "vram" && c->vramChunk && !intel ? std::min(c->slot, c->vramChunk) : 0;
  const std::string chunks = c->chunkCap ? ", chunks of up to " + std::to_string(c->chunkCap >> 10) + " KiB" : "";
  const std::string n2bLine = "through host memory, calls from " + std::to_string(c->n2aVramMin >> 10) +
                              " KiB out of the NVIDIA card's VRAM, read by the AMD card";
  std::string ceLine = c->ceOn ? ", copy engines for calls from " + std::to_string(c->ceMin >> 10) + " KiB" : "";
#if XCCL_HIP
  if (c->ceOn)
    ceLine += " (SDMA " + std::to_string(__builtin_ctz(c->ceEngS)) + " sends, " + std::to_string(__builtin_ctz(c->ceEngR)) + " receives)";
#endif
  logf("communicator rank %d of 2 with a %s card: %d channels x %d slots x %llu KiB%s, transport %s (AMD->NVIDIA %s; "
       "NVIDIA->AMD %s)%s",
       rank, pv, c->nc, kNS, (unsigned long long)(c->slot >> 10), chunks.c_str(), c->transport.c_str(),
       c->transport == "vram2" || c->transport == "vram" ? "into the NVIDIA card's VRAM" : "through host memory",
       c->n2aKind == "vram2" ? "into the receiving card's VRAM"
       : c->n2aKind == "vram" ? "out of the NVIDIA card's VRAM, read by the AMD card"
       : c->n2aVramMin ? n2bLine.c_str() : "through host memory", ceLine.c_str());
  // POLLRDHUP only: data on the socket (ncclCommSplit's messages) must not wake it or be read by it
  c->wakeFd = eventfd(0, EFD_CLOEXEC);
  if (c->wakeFd >= 0 && !getenv("XCCL_NO_WATCHER")) {
    c->watcher = std::thread([c] {
      pollfd f[2] = {{c->sock, POLLRDHUP, 0}, {c->wakeFd, POLLIN, 0}};
      // Wakes once a second to report a transfer that timed out (XCCL_TIMEOUT) when it happens: the call returned long
      // before, and not every program asks for the communicator's async error (vLLM's PyNccl doesn't; 2026-12-09 a
      // gather without its peer timed out and vLLM went on silently). An abort sets abortHost: not a timeout.
      for (;;) {
        const int r = poll(f, 2, 1000);
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) {
#if XCCL_SYCL
          sycl_watch_timeout(c);
#elif XCCL_CUDA
          ce_watch(c);
#endif
          if (__atomic_load_n(c->abortHost, __ATOMIC_ACQUIRE) != 1) report_stop(c);  // 2: the watcher's timeout (SYCL)
          continue;
        }
        break;
      }
      if (f[1].revents) return;  // our own destroy
      if (!(f[0].revents & (POLLRDHUP | POLLHUP | POLLERR))) return;
      // Any kernel still waiting on the peer stops (one that finds its data arrived after all goes on: a peer that
      // finished and left first is a normal end) and reports it. Later calls: launch fails those that send and lets a
      // receive run on the data already in the lanes, failing it if that wasn't all.
      c->peerGone = true;
      __atomic_store_n(c->abortHost, 1, __ATOMIC_RELEASE);
      if (dbg()) logf("the peer closed its connection (process exited or communicator destroyed)");
#if XCCL_CUDA
      // A copy-engine call still running: a peer that finished first wrote everything, and the copies left take
      // milliseconds; one still waiting after 2 s waits for data that won't come (stream waits can't tell): it stops.
      if (c->ceOn && c->ceIssued) {
        const volatile uint64_t* m = (const volatile uint64_t*)((char*)c->errHost + kCeMarks);
        for (int i = 0; i < 200 && m[1] < c->ceIssued && !__atomic_load_n(c->errHost, __ATOMIC_ACQUIRE); i++)
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (m[1] < m[0] && !__atomic_load_n(c->errHost, __ATOMIC_ACQUIRE)) {
          volatile uint64_t* d = (volatile uint64_t*)((char*)c->errHost + 64);
          d[0] = 4; d[1] = 0; d[2] = m[0]; d[3] = m[1];
          __atomic_store_n(c->errHost, 1, __ATOMIC_RELEASE);
          ce_release(c);
        }
      }
#endif
    });
  }
  *out = c;
  return ncclSuccess;
}

// ---------------------------------------------------------------- launching
static size_t type_size(ncclDataType_t t) {
  switch (t) {
    case ncclInt8: case ncclUint8: case ncclFloat8e4m3: case ncclFloat8e5m2: return 1;
    case ncclFloat16: case ncclBfloat16: return 2;
    case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
    case ncclInt64: case ncclUint64: case ncclFloat64: return 8;
    default: return 0;
  }
}

struct Xfer {
  const void* outSrc = nullptr;
  size_t outCount = 0;
  void* inDst = nullptr;
  const void* inLocal = nullptr;
  size_t inCount = 0;
  const void* lcSrc = nullptr;
  void* lcDst = nullptr;
  size_t lcBytes = 0;
  ncclDataType_t type = ncclUint8;
  ncclRedOp_t op = ncclSum;
};

// The graph capture a stream is part of (0: none). The 3-argument form is in CUDA 12, CUDA 13 (defaults) and HIP.
static unsigned long long capture_of(gpuStream_t s) {
  GPU(StreamCaptureStatus) cs = GPU(StreamCaptureStatusNone);
  unsigned long long id = 0;
  if (GPU(StreamGetCaptureInfo)(s, &cs, &id) != GPU(Success)) { (void)GPU(GetLastError)(); return 0; }
  return cs == GPU(StreamCaptureStatusActive) ? id : 0;
}

// A call's place in the communicator's order (the caller holds launchMu): before its work, after the previous call
// when that was on another stream (see launch_t); after its work, the event that marks it done.
struct Order {
  unsigned long long cap = 0, sid = 0;
  bool sidOk = false;
};
static ncclResult_t order_before(ncclComm* c, gpuStream_t st, Order& o);
static ncclResult_t order_after(ncclComm* c, gpuStream_t st, const Order& o);

#if !XCCL_SYCL
// The host's copy of the counters: every call adds the chunks each channel moves, the kernel's calls too (out: the
// values for ce_counters_kernel)
static void ce_count(ncclComm* c, const Params& p, CeCounters* out = nullptr) {
  const uint64_t nc = c->nc, nOut = (p.outCount + p.chunkElems - 1) / p.chunkElems;
  const uint64_t nIn = (p.inCount + p.chunkElems - 1) / p.chunkElems;
  uint64_t* H = c->hostCtr.data();
  for (uint64_t ch = 0; ch < nc; ch++) {
    H[p.sendCtr + ch] += ch < nOut ? (nOut - ch + nc - 1) / nc : 0;
    H[p.recvCtr + ch] += ch < nIn ? (nIn - ch + nc - 1) / nc : 0;
    if (out) { out->v[ch] = H[p.sendCtr + ch]; out->v[64 + ch] = H[p.recvCtr + ch]; }
  }
  if (out) { out->n = (int)nc; out->sOff = p.sendCtr; out->rOff = p.recvCtr; }
}

// Why a call goes to the transfer kernel rather than the copy engines (nullptr: it can use them). A graph replays its
// calls without the host, whose counters would fall behind: once a communicator has a call in a graph, the kernel only.
template <class T>
static const char* ce_refuse(ncclComm* c, const Params& p, const Order& o, uint64_t bytes, const char*& sCe, const char*& rCe) {
  if (o.cap || c->everCaptured) return "a graph";
  if (bytes < c->ceMin) return "below XCCL_CE_MIN_KB";
  if (c->peerGone) return "the peer is gone";  // the kernel tells data that came from data that never will (launch)
  if (p.hasScale) return "a premul scale";
  const Lane& sl = c->send2.base && p.sendBase == c->send2.base ? c->send2 : c->send;
  const Lane& rl = c->recv2.base && p.recvBase == c->recv2.base ? c->recv2 : c->recv;
  sCe = sl.ce;
  rCe = rl.ce;
  if ((p.outCount && !sCe) || (p.inCount && !rCe)) return "a lane the copy engines can't reach";
#if XCCL_HIP
  const uint64_t nOut = (p.outCount + p.chunkElems - 1) / p.chunkElems, nIn = (p.inCount + p.chunkElems - 1) / p.chunkElems;
  if (nOut + nIn > kCeRing / 2) return "more chunks than the copy engines' ring holds";
#endif
  const uint64_t ob = p.outCount * sizeof(T), ib = p.inCount * sizeof(T);
  const uintptr_t o0 = (uintptr_t)p.outSrc, i0 = (uintptr_t)p.inDst;
  if (!p.inLocal && ob && ib && o0 < i0 + ib && i0 < o0 + ob) return "output overlapping the input";
  return nullptr;
}

// A call moved by the copy engines: chunk k on channel k % nc, step counter + k / nc, slot step % kNS, exactly as the
// kernel moves it. The sends on ceS: wait until the peer acknowledged the slot's previous chunk, copy, raise the
// flag; the receives on ceR: wait for the flag, copy, acknowledge. A reduction receives into ceTmp and combines after
// both streams joined, so an in-place call reads all its input before any of it is overwritten.
template <class T>
static ncclResult_t launch_ce(ncclComm* c, const Params& p, const char* sCe, const char* rCe, gpuStream_t st) {
  const uint64_t es = sizeof(T), cb = p.chunkElems * es, nc = c->nc;
  const uint64_t nOut = (p.outCount + p.chunkElems - 1) / p.chunkElems, nIn = (p.inCount + p.chunkElems - 1) / p.chunkElems;
  const uint64_t inB = p.inCount * es;
  const bool reduce = p.inLocal != nullptr;
  if (reduce && c->ceTmpBytes < inB) {  // grown, never shrunk; the previous call's reduction is done with it first
    GCHECK(GPU(StreamSynchronize)(st));
#if XCCL_CUDA
    GCHECK(GPU(StreamSynchronize)(c->ceR));
#endif
    if (c->ceTmp) GCHECK(GPU(Free)(c->ceTmp));
    c->ceTmp = nullptr;
    c->ceTmpBytes = 0;
    GCHECK(GPU(Malloc)(&c->ceTmp, inB));
    c->ceTmpBytes = inB;
  }
  const uint64_t* H = c->hostCtr.data();
  char* dst = reduce ? (char*)c->ceTmp : (char*)p.inDst;
#if XCCL_CUDA
  auto bad = [&](const char* what) { return fail(ncclUnhandledCudaError, "copy engines: %s failed", what); };
  // the call's number at its start and its end (in errHost's page), for the watcher's timeout (ce_watch)
  const uint64_t seq = ++c->ceIssued;
  uint64_t* marks = (uint64_t*)((char*)c->errDev + kCeMarks);
  if (dbg() && g_debug > 2)
    logf("copy-engine call %llu: steps send %llu.. receive %llu.. (channel 0), %llu sends, %llu receives of %llu B",
         (unsigned long long)seq, (unsigned long long)H[p.sendCtr], (unsigned long long)H[p.recvCtr],
         (unsigned long long)nOut, (unsigned long long)nIn, (unsigned long long)cb);
  if (!ce_write(st, marks, seq)) return bad("a stream write");
  GCHECK(GPU(EventRecord)(c->ceFork, st));
  GCHECK(GPU(StreamWaitEvent)(c->ceS, c->ceFork, 0));
  GCHECK(GPU(StreamWaitEvent)(c->ceR, c->ceFork, 0));
  if (p.lcBytes) GCHECK(GPU(MemcpyAsync)(p.lcDst, p.lcSrc, p.lcBytes, GPU(MemcpyDeviceToDevice), st));
  // Issued chunk by chunk, each chunk's send before its receive. On separate hardware queues the two streams run side
  // by side anyway; where they share one (ROCm spreads its streams over 4 queues), the queue runs them in this order,
  // and every wait in it then needs only what comes before it, on either card, whatever the peer runs (copy engines or
  // the kernel, split or alternating, in place or not). All sends first deadlocked against the kernel in place (it
  // acknowledges a chunk only after sending its own, which waits for our receives): a 64 MiB all-reduce (2026-12-20).
  for (uint64_t k = 0; k < std::max(nOut, nIn); k++) {
    const uint64_t ch = k % nc;
    if (k < nOut) {
      const uint64_t step = H[p.sendCtr + ch] + k / nc, n = std::min<uint64_t>(p.chunkElems, p.outCount - k * p.chunkElems);
      const uint64_t* ack = p.sAckAt ? p.sAckAt + 64 * ch : lane_ack((char*)sCe, p.dataBytes, (int)ch);
      if (step >= (uint64_t)kNS && !ce_wait(c->ceS, ack, step + 1 - kNS)) return bad("a stream wait");
      GCHECK(GPU(MemcpyAsync)((char*)sCe + (ch * kNS + step % kNS) * p.slotBytes, (const char*)p.outSrc + k * cb, n * es,
                              GPU(MemcpyDefault), c->ceS));
      if (!ce_write(c->ceS, lane_ready((char*)sCe, p.dataBytes, (int)ch), step + 1)) return bad("a stream write");
    }
    if (k < nIn) {
      const uint64_t step = H[p.recvCtr + ch] + k / nc, n = std::min<uint64_t>(p.chunkElems, p.inCount - k * p.chunkElems);
      const uint64_t* ack = p.rAckAt ? p.rAckAt + 64 * ch : lane_ack((char*)rCe, p.dataBytes, (int)ch);
      if (!ce_wait(c->ceR, lane_ready((char*)rCe, p.dataBytes, (int)ch), step + 1, c->ceFlush)) return bad("a stream wait");
      GCHECK(GPU(MemcpyAsync)(dst + k * cb, rCe + (ch * kNS + step % kNS) * p.slotBytes, n * es, GPU(MemcpyDefault), c->ceR));
      if (!ce_write(c->ceR, ack, step + 1)) return bad("a stream write");
    }
  }
  GCHECK(GPU(EventRecord)(c->ceSDone, c->ceS));
  GCHECK(GPU(EventRecord)(c->ceRDone, c->ceR));
  GCHECK(GPU(StreamWaitEvent)(st, c->ceSDone, 0));
  GCHECK(GPU(StreamWaitEvent)(st, c->ceRDone, 0));
  if (!ce_write(st, marks + 1, seq)) return bad("a stream write");
#else
  // The ring entries this call takes: the call that last had them must be over (its waiter set them back to 1)
  const uint64_t need = nOut + nIn;
  while (!c->ceUse.empty()) {
    const auto u = c->ceUse.front();
    if (__atomic_load_n(c->ceSeqDone, __ATOMIC_ACQUIRE) >= u.first) {
      c->ceUse.erase(c->ceUse.begin());
      continue;
    }
    if (u.second + kCeRing >= c->ceHead + need) break;
    std::this_thread::sleep_for(std::chrono::microseconds(20));  // its waiter ends at the latest by its timeout
  }
  const uint64_t gS = c->ceHead, gR = gS + nOut, seq = ++c->ceIssued;
  c->ceHead += need;
  c->ceUse.push_back({seq, gS});
  CeWait w{};
  w.sBase = (char*)sCe;
  w.rBase = (char*)rCe;
  w.dataBytes = p.dataBytes;
  w.sAckAt = p.sAckAt;
  w.rAckAt = p.rAckAt;
  w.gate = c->ceGateV;
  w.done = c->ceDoneV;
  w.gS = gS;
  w.gR = gR;
  w.timeout = p.timeout;
  w.errFlag = p.errFlag;
  w.diag = p.diag;
  w.abortFlag = p.abortFlag;
  w.counters = p.counters;
  w.seqDone = c->ceSeqDone;
  w.seq = seq;
  w.chk = c->ceChk;
  if (c->ceChk) {
    const uint64_t n = __atomic_load_n(c->ceChk, __ATOMIC_ACQUIRE);
    if (n != c->ceChkSeen) {
      static const char* kind[] = {"", "send: acknowledged before flagged (gate)", "send: acknowledged before flagged (done)",
                                   "receive: slot written again before read (gate)", "receive: slot written again while read"};
      logf("XCCL_CE_CHECK: %llu slips so far; the first: %s, channel %llu, step %llu, flag %llu", (unsigned long long)n,
           kind[c->ceChk[1] < 5 ? c->ceChk[1] : 0], (unsigned long long)c->ceChk[2], (unsigned long long)c->ceChk[3],
           (unsigned long long)c->ceChk[4]);
      c->ceChkSeen = n;
    }
  }
  w.nc = (int)nc;
  for (uint64_t ch = 0; ch < nc; ch++) {
    w.sStep[ch] = H[p.sendCtr + ch];
    w.rStep[ch] = H[p.recvCtr + ch];
  }
  if (dbg() && g_debug > 2)
    logf("copy-engine call %llu: steps send %llu.. receive %llu.. (channel 0), %llu sends, %llu receives of %llu B",
         (unsigned long long)seq, (unsigned long long)w.sStep[0], (unsigned long long)w.rStep[0],
         (unsigned long long)nOut, (unsigned long long)nIn, (unsigned long long)cb);
  // The copies, queued chunk by chunk, each chunk's send before its receive (the order that can't deadlock when both
  // go to one engine; with two, each engine's queue has one direction). Each waits for its gate.
  hsa_status_t qr = HSA_STATUS_SUCCESS;
  for (uint64_t k = 0; k < std::max(nOut, nIn) && qr == HSA_STATUS_SUCCESS; k++) {
    const uint64_t ch = k % nc;
    if (k < nOut) {
      const uint64_t step = H[p.sendCtr + ch] + k / nc, n = std::min<uint64_t>(p.chunkElems, p.outCount - k * p.chunkElems);
      const uint64_t g = (gS + k) & (kCeRing - 1);
      qr = hsa_amd_memory_async_copy_on_engine((char*)sCe + (ch * kNS + step % kNS) * p.slotBytes, c->ceAgent,
                                               (const char*)p.outSrc + k * cb, c->ceAgent, n * es, 1, &c->ceGate[g],
                                               c->ceDone[g], (hsa_amd_sdma_engine_id_t)c->ceEngS, true);
      if (qr != HSA_STATUS_SUCCESS) break;
      w.nOut++;
    }
    if (k < nIn) {
      const uint64_t step = H[p.recvCtr + ch] + k / nc, n = std::min<uint64_t>(p.chunkElems, p.inCount - k * p.chunkElems);
      const uint64_t g = (gR + k) & (kCeRing - 1);
      qr = hsa_amd_memory_async_copy_on_engine(dst + k * cb, c->ceAgent, rCe + (ch * kNS + step % kNS) * p.slotBytes,
                                               c->ceAgent, n * es, 1, &c->ceGate[g], c->ceDone[g],
                                               (hsa_amd_sdma_engine_id_t)c->ceEngR, true);
      if (qr != HSA_STATUS_SUCCESS) break;
      w.nIn++;
    }
  }
  w.drain = qr != HSA_STATUS_SUCCESS;
  // On the call's own stream, not a stream of its own joined by events: HIP's wait for an event recorded on another
  // stream let the next kernel start before such a waiter had ended 3 times in 1,200 (ROCm 7, RX 6800 XT,
  // 2026-12-20; the bridge's reductions then read a scratch buffer the copies hadn't filled yet). The call's stream
  // (the program's NCCL stream) has nothing else to run meanwhile.
  ce_waiter<<<1, 64, 0, st>>>(w);
  if (GPU(GetLastError)() != GPU(Success)) {  // nothing opens the gates: the host does, and waits for the copies
    ce_host_drain(c, gS, w.nOut);
    ce_host_drain(c, gR, w.nIn);
    __atomic_store_n(c->ceSeqDone, seq, __ATOMIC_RELEASE);
    return fail(ncclUnhandledCudaError, "copy engines: launching the waiter failed");
  }
  if (p.lcBytes) GCHECK(GPU(MemcpyAsync)(p.lcDst, p.lcSrc, p.lcBytes, GPU(MemcpyDeviceToDevice), st));
  if (qr != HSA_STATUS_SUCCESS) return fail(ncclUnhandledCudaError, "copy engines: ROCr refused a copy (status 0x%x)", (unsigned)qr);
#endif
  if (reduce && p.inCount) {
    const unsigned blocks = (unsigned)std::min<uint64_t>((p.inCount + 255) / 256, 1024);
    ce_reduce_kernel<T><<<blocks, 256, 0, st>>>((T*)p.inDst, (const T*)p.inLocal, (const T*)c->ceTmp, p.inCount, p.op, p.avg);
    GCHECK(GPU(GetLastError)());
  }
  CeCounters cs{};
  ce_count(c, p, &cs);
  ce_counters_kernel<<<1, 64, 0, st>>>(p.counters, cs);
  GCHECK(GPU(GetLastError)());
  return ncclSuccess;
}
#endif

template <class T>
static ncclResult_t launch_t(ncclComm* c, Params& p, gpuStream_t st) {
  std::lock_guard<std::mutex> g(c->launchMu);
  Order o;
  ncclResult_t r = order_before(c, st, o);
  if (r != ncclSuccess) return r;
  // spread each call over every channel: chunk = its larger direction / channels, 4 KiB to a slot, both ranks alike;
  // vram (chunkCap): from 1 MiB / (2 x channels), at most chunkCap, so a channel has two or more chunks in flight
  // (smaller calls as before: they are spread over the channels, not pipelined)
  uint64_t bytes = (p.outCount > p.inCount ? p.outCount : p.inCount) * sizeof(T);
  // copy-engine sized calls (both ranks agreed in the hello): whole-slot chunks, as on the other routes; each chunk costs
  // a copy engine a few microseconds (ROCr's SDMA copies, 2026-12-20: 128 KiB chains 4.3 GB/s against 13 for 1 MiB)
  const uint64_t cap = c->chunkCap && !(c->ceChunks && bytes >= c->ceMin) ? c->chunkCap : 0;
  const uint64_t per = cap && bytes >= (1ull << 20) ? 2ull * c->nc : (uint64_t)c->nc;
  uint64_t cb = (bytes + per - 1) / per;
  cb = (cb + 255) & ~255ull;
  if (cb < c->minChunk) cb = c->minChunk;  // a smaller call on fewer channels (XCCL_MIN_CHUNK_KB)
  if (cb > c->slot) cb = c->slot;
  if (cap && cb > cap) cb = cap;
  p.chunkElems = cb / sizeof(T);
  // In place, a receiving block waits for its sending block's chunk, so the two directions overlap only across chunks:
  // with one chunk a channel the wait made 1-8 MiB all-reduces up to 9 % slower than the alternating schedule (RTX 3080
  // + RX 470, 8 channels); from two a channel it kept the gain (16 MiB 7 % faster, DDP's steps 5 % shorter).
  if (p.waitSend && (bytes + cb - 1) / cb < 2 * (uint64_t)c->nc) p.split = p.waitSend = 0;
#if XCCL_SYCL
  {
    sycl::queue* q = xsy::qor(st);
    if (!q) return fail(ncclUnhandledCudaError, "no SYCL device");
    const size_t blocks = p.split ? 2 * c->nc : c->nc;
    p.scaleF = (float)(double)p.scale;
    p.scaleI = (int64_t)(double)p.scale;
    const Params kp = p;
    // 256 work-items a block, as CUDA's 256 threads, on the CPU test device too: its work-items once raised a slot's
    // flag before the rest of the slot was written (2026-12-17, 32 of 1000 words), the same missing system-scope fence
    // as on the B580 (the barrier before the flag, above); since that fix 1,106 checks pass at 256 there (2026-12-18).
    // XCCL_SYCL_WG: another size (tests).
    static const size_t wg = getenv("XCCL_SYCL_WG") ? (size_t)atoi(getenv("XCCL_SYCL_WG")) : 256;
    try {
      q->submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> sm(sycl::range<1>(4), h);  // the block's shared slots (XSHARED)
        h.parallel_for(sycl::nd_range<1>(blocks * wg, wg), [=](sycl::nd_item<1>) {
          xfer_kernel<T>(kp, sm.get_multi_ptr<sycl::access::decorated::no>().get());
        });
      });
    } catch (const sycl::exception& e) {
      return fail(ncclUnhandledCudaError, "launching the transfer kernel: %s", e.what());
    }
  }
#else
  const char *sCe = nullptr, *rCe = nullptr;
  const char* noCe = c->ceOn ? ce_refuse<T>(c, p, o, bytes, sCe, rCe) : "off";
  if (!noCe) {
    r = launch_ce<T>(c, p, sCe, rCe, st);
    if (r != ncclSuccess) {  // some of the call may be queued: the counters can't be trusted any more
      c->ceBroken = true;
      c->asyncErr = r;
      return r;
    }
  } else {
    xfer_kernel<T><<<p.split ? 2 * c->nc : c->nc, 256, 0, st>>>(p);
    GCHECK(GPU(GetLastError)());
    if (c->ceOn) ce_count(c, p);
  }
  if (g_debug > 1 && c->ceOn) logf("%s%s", noCe ? "transfer kernel: " : "copy engines", noCe ? noCe : "");
#endif
  return order_after(c, st, o);
}

static ncclResult_t order_before(ncclComm* c, gpuStream_t st, Order& o) {
  if (!c->last) GCHECK(GPU(EventCreateWithFlags)(&c->last, GPU(EventDisableTiming)));
#if XCCL_SYCL
  // the watcher's timeout counts from the moment the communicator's calls started running without a break
  if (!c->haveLast || syclEventQuery(c->last) == syclSuccess) c->busySince = std::chrono::steady_clock::now();
#endif
  // A call on another stream than the previous one waits for the previous call (same stream: already ordered). The
  // event is recorded right after every launch, on its own stream, so this never touches the previous stream, which
  // the program may have destroyed since (recording it at the switch instead crashed in the driver then). Only within
  // one world: an event recorded outside a graph capture can't be waited on inside it (it would break a capture made
  // on another stream than the eager calls before it), nor one recorded inside a capture from outside it. Across that
  // boundary the program orders its streams itself, as it must with NCCL.
  // "Another stream" is decided by the stream's id, never reused, as well as its handle: a stream destroyed with work
  // pending can hand its handle to a new stream. Where the id can't be had, every call waits. (An earlier version
  // started the per-launch event only at the first switch and synchronized the device there: that could deadlock
  // against another communicator's waiting kernel and broke other threads' graph captures. The event's cost on gfx803
  // is to be measured.)
  o.cap = capture_of(st);
  if (o.cap) c->everCaptured = true;
  // The stream id outside captures only: CUDA 13.0's driver (580) refuses cudaStreamGetId on a capturing stream and
  // the refusal invalidates the capture (615 allows it). Inside a capture every call then waits for the previous
  // one's event, recorded in the same capture: a graph edge, nothing at replay.
  o.sidOk = false;
  if (!o.cap) {
    o.sidOk = GPU(StreamGetId)(st, &o.sid) == GPU(Success);
    if (!o.sidOk) (void)GPU(GetLastError)();
  }
  const bool sw = c->haveLast && (st != c->lastStream || !o.sidOk || !c->lastStreamIdOk || o.sid != c->lastStreamId);
#ifdef XCCL_TEST_OLD_ORDERING  // the ordering before the capture fix (2026-12-08), to show what it broke
  if (sw) GCHECK(GPU(StreamWaitEvent)(st, c->last, 0));
#else
  if (sw && o.cap == c->lastCapture) GCHECK(GPU(StreamWaitEvent)(st, c->last, 0));
#endif
  return ncclSuccess;
}

static ncclResult_t order_after(ncclComm* c, gpuStream_t st, const Order& o) {
  GCHECK(GPU(EventRecord)(c->last, st));
  c->haveLast = true;
  c->lastStream = st;
  c->lastStreamId = o.sid;
  c->lastStreamIdOk = o.sidOk;
  c->lastCapture = o.cap;
  return ncclSuccess;
}

template <class T>
__global__ void scale_copy_kernel(T* dst, const T* src, size_t n, double scale) {
  typedef typename Arith<T>::A A;
  const A s = (A)scale;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = Arith<T>::from(Arith<T>::to(src[i]) * s);
}
template <class T>
static ncclResult_t scale_copy(void* dst, const void* src, size_t n, double scale, gpuStream_t st) {
#if XCCL_SYCL
  typedef typename Arith<T>::A A;
  const A s = (A)scale;  // converted here: no fp64 in the kernel unless T is
  T* d = (T*)dst;
  const T* x = (const T*)src;
  sycl::queue* q = xsy::qor(st);
  if (!q) return fail(ncclUnhandledCudaError, "no SYCL device");
  try {
    q->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { d[i] = Arith<T>::from(Arith<T>::to(x[i]) * s); });
  } catch (const sycl::exception& e) {
    return fail(ncclUnhandledCudaError, "scale copy: %s", e.what());
  }
#else
  scale_copy_kernel<T><<<(unsigned)std::min<size_t>((n + 255) / 256, 1024), 256, 0, st>>>((T*)dst, (const T*)src, n, scale);
  GCHECK(GPU(GetLastError)());
#endif
  return ncclSuccess;
}

// One rank: the own block's copy (all-gather, broadcast, all-to-all, gather) and the own operand into the output
// (all-reduce, reduce, reduce-scatter: x op nothing = x; avg over one rank = x; a premul sum scales it).
static ncclResult_t launch_single_body(const Xfer& x, gpuStream_t st);
static ncclResult_t launch_single(ncclComm* c, const Xfer& x, gpuStream_t st) {
  std::lock_guard<std::mutex> g(c->launchMu);
  Order o;
  ncclResult_t r = order_before(c, st, o);
  if (r == ncclSuccess) r = launch_single_body(x, st);
  if (r == ncclSuccess) r = order_after(c, st, o);
  return r;
}
static ncclResult_t launch_single_body(const Xfer& x, gpuStream_t st) {
  const size_t ts = type_size(x.type);
  if (!ts) return fail(ncclInvalidArgument, "data type %d", x.type);
  if (x.lcBytes && x.lcSrc != x.lcDst) GCHECK(GPU(MemcpyAsync)(x.lcDst, x.lcSrc, x.lcBytes, GPU(MemcpyDeviceToDevice), st));
  if (!x.inLocal || !x.inCount) return ncclSuccess;
  double scale = 1;
  if (x.op >= ncclNumOps) {
    std::lock_guard<std::mutex> g(g_opMu);
    size_t i = x.op - ncclNumOps;
    if (i >= g_premul.size() || !g_premul[i].used) return fail(ncclInvalidArgument, "unknown reduction op %d", x.op);
    if (g_premul[i].devScalar) return fail(ncclInvalidUsage, "a device-resident premul scalar on a one-rank communicator (not supported yet)");
    scale = g_premul[i].scale;
  }
  if (scale == 1) {
    if (x.inDst != x.inLocal) GCHECK(GPU(MemcpyAsync)(x.inDst, x.inLocal, x.inCount * ts, GPU(MemcpyDeviceToDevice), st));
    return ncclSuccess;
  }
  switch (x.type) {
    case ncclFloat16: return scale_copy<__half>(x.inDst, x.inLocal, x.inCount, scale, st);
    case ncclBfloat16: return scale_copy<bf16>(x.inDst, x.inLocal, x.inCount, scale, st);
    case ncclFloat32: return scale_copy<float>(x.inDst, x.inLocal, x.inCount, scale, st);
    case ncclFloat64: return scale_copy<double>(x.inDst, x.inLocal, x.inCount, scale, st);
    default: return fail(ncclInvalidArgument, "a premul sum on data type %d", x.type);
  }
}

static ncclResult_t launch_body(ncclComm* c, const Xfer& x, gpuStream_t st);
static ncclResult_t launch(ncclComm* c, const Xfer& x, gpuStream_t st) {
  if (c->asyncErr != ncclSuccess) return c->asyncErr;
  if (c->nranks == 1) return launch_single(c, x, st);
  if (!c->peerGone) return launch_body(c, x, st);
  // The peer has left. What it sent before it left is in the lanes (they stay mapped), so a call that only receives may
  // still find all its data there, as with NCCL: rank 0's last send to rank 1 done, rank 0 exits, rank 1's matching
  // receive comes later (xccl_test's last reduce failed so on rank 1 2 times in 5, 2026-12-20). A call that sends can't
  // be right (nobody reads it; an all-reduce needs the peer's half too), nor one captured into a graph (its replays
  // would wait for data that never comes): those fail here, as before, and so does the communicator from now on
  // (ncclCommGetAsyncError says so: PyTorch's watchdog asks it).
  if (x.outCount || capture_of(st)) {
    c->asyncErr = ncclRemoteError;
    return fail(ncclRemoteError, "the peer closed its connection (process exited or communicator destroyed)");
  }
  // A receive runs, and waits here for its kernel, which completes on the data in the lanes or stops at once at its
  // first wait (the abort flag is up): the program must hear of a stop from this call, since not every program asks for
  // the async error (vLLM's PyNccl doesn't) and the watcher, done once the peer left, no longer reports stops.
  ncclResult_t r = launch_body(c, x, st);
  if (r != ncclSuccess) return r;
  if (GPU(EventSynchronize)(c->last) != GPU(Success)) {
    (void)GPU(GetLastError)();
    c->asyncErr = ncclUnhandledCudaError;
    return fail(ncclUnhandledCudaError, "waiting for a receive after the peer left");
  }
  if (c->errHost && __atomic_load_n(c->errHost, __ATOMIC_ACQUIRE)) {
    c->asyncErr = ncclRemoteError;
    report_stop(c);
    return fail(ncclRemoteError, "the peer closed its connection before it sent all of this call's data");
  }
  return ncclSuccess;
}
static ncclResult_t launch_body(ncclComm* c, const Xfer& x, gpuStream_t st) {
  if (c->ceBroken) return fail(ncclInternalError, "the copy engines failed in an earlier call: the communicator can't be used any more");
  if (c->errHost && __atomic_load_n(c->errHost, __ATOMIC_ACQUIRE)) {  // a transfer stopped: its counters are stale
    c->asyncErr = ncclRemoteError;
    return fail(ncclRemoteError, "an earlier transfer timed out or was stopped: the communicator can't be used any more");
  }
  Params p{};
  p.outSrc = x.outSrc;
  p.outCount = x.outCount;
  p.inDst = x.inDst;
  p.inLocal = x.inLocal;
  p.inCount = x.inCount;
  p.lcSrc = x.lcSrc;
  p.lcDst = x.lcDst;
  p.lcBytes = x.lcSrc == x.lcDst ? 0 : x.lcBytes;
  p.sendBase = c->send.base;
  p.recvBase = c->recv.base;
  p.sAckAt = c->sAckAt;
  p.rAckAt = c->rAckAt;
  p.dataBytes = c->send.dataBytes;
  p.slotBytes = c->slot;
  p.nc = c->nc;
  p.counters = c->counters;
  p.sendCtr = 0;
  p.recvCtr = c->nc;
  p.progCtr = 2 * c->nc + 1;
  if (c->n2aVramMin) {
    // the second NVIDIA -> AMD lane for this call's NVIDIA -> AMD part when it is large enough: the NVIDIA rank sends it
    // (send2), the AMD rank receives it (recv2), and both see the same bytes, so both pick the same lane
    const uint64_t es = type_size(x.type);
    if (c->send2.base && x.outCount * es >= c->n2aVramMin) {
      p.sendBase = c->send2.base;
      p.sendCtr = 3 * c->nc + 1;
      p.progCtr = 5 * c->nc + 1;
    }
    if (c->recv2.base && x.inCount * es >= c->n2aVramMin) {
      p.recvBase = c->recv2.base;
      p.recvCtr = 4 * c->nc + 1;
    }
  }
  // Each side's own choice (the lanes, slots and flags are the same either way). Split from XCCL_SPLIT_MIN_KB (default
  // 1024) up: on an RTX 3080 behind a chipset x4 link it made 4-16 MiB all-reduces 8-12 % faster and 32-128 KiB ones
  // slower (the receiving blocks poll the link while the sending ones write). XCCL_SPLIT=0: never. An in-place call splits
  // with waitSend, from two chunks a channel (launch_t); one whose output overlaps its input otherwise does not split.
  static const int splitOn = getenv("XCCL_SPLIT") ? atoi(getenv("XCCL_SPLIT")) != 0 : 1;
  static const uint64_t splitMin = env_u64("XCCL_SPLIT_MIN_KB", 1024) << 10;
  {
    const uint64_t es = type_size(x.type), ob = x.outCount * es, ib = x.inCount * es;
    const uintptr_t o0 = (uintptr_t)x.outSrc, i0 = (uintptr_t)x.inDst;
    const bool overlap = ob && ib && o0 < i0 + ib && i0 < o0 + ob, inPlace = overlap && o0 == i0 && ob == ib;
    p.split = splitOn && (ob > ib ? ob : ib) >= splitMin && (!overlap || inPlace);
    p.waitSend = p.split && inPlace;
#if XCCL_SYCL
    // The CPU test device runs the work-groups on however many threads it has, not necessarily all at once: with split
    // in place, a receiving block waits for its sending block, which may be queued behind it on the same thread. So
    // one alternating block a channel there (each side chooses for itself).
    if (xsy::cpu_device()) p.split = p.waitSend = 0;
#endif
  }
  p.timeout = c->timeout;
  p.errFlag = c->errDev;
  p.diag = (uint64_t*)((char*)c->errDev + 64);
  p.abortFlag = c->abortDev;
  p.scale = 1;
  int op = x.op;
  if (op == ncclAvg) { op = ncclSum; p.avg = 1; }
  if (op >= ncclNumOps) {
    std::lock_guard<std::mutex> g(g_opMu);
    size_t i = op - ncclNumOps;
    if (i >= g_premul.size() || !g_premul[i].used) return fail(ncclInvalidArgument, "unknown reduction op %d", op);
    p.hasScale = 1;
    p.scale = g_premul[i].scale;
#if !XCCL_SYCL
    p.scaleDev = nullptr;
#endif
    if (g_premul[i].devScalar) {
      if (capture_of(st)) return fail(ncclInvalidUsage, "a device-resident premul scalar inside a graph capture (not supported yet)");
      // read the device scalar once here (prototype: a synchronous copy; NCCL reads it on the device)
      double v = 0;
      size_t ts = type_size(g_premul[i].type);
      unsigned char raw[8] = {};
      GCHECK(GPU(MemcpyAsync)(raw, g_premul[i].devScalar, ts, GPU(MemcpyDeviceToHost), st));
      GCHECK(GPU(StreamSynchronize)(st));
      switch (g_premul[i].type) {
        case ncclFloat32: { float f; memcpy(&f, raw, 4); v = f; break; }
        case ncclFloat64: memcpy(&v, raw, 8); break;
        case ncclFloat16: { __half h; memcpy(&h, raw, 2); v = __half2float(h); break; }
        case ncclBfloat16: { uint32_t u = (uint32_t)(raw[0] | raw[1] << 8) << 16; float f; memcpy(&f, &u, 4); v = f; break; }
        default: return fail(ncclInvalidArgument, "premul scalar type %d", g_premul[i].type);
      }
      p.scale = v;
    }
    op = ncclSum;
  }
  p.op = op;
  const bool reduce = x.inLocal != nullptr;
  if (g_debug > 1)
    logf("xfer type %d op %d out %zu in %zu%s local copy %zu B scale %g avg %d", x.type, x.op, x.outCount, x.inCount,
         reduce ? " (reduce)" : "", p.lcBytes, (double)p.scale, p.avg);
  if (!reduce && !p.hasScale) {  // pure moves: any type as bytes, or 4-byte words when every size allows it
    size_t ts = type_size(x.type);
    if (!ts) return fail(ncclInvalidArgument, "data type %d", x.type);
    size_t ob = x.outCount * ts, ib = x.inCount * ts;
    bool w4 = (ob % 4 == 0) && (ib % 4 == 0) && ((((uintptr_t)x.outSrc) | ((uintptr_t)x.inDst)) & 3) == 0;
    p.outCount = w4 ? ob / 4 : ob;
    p.inCount = w4 ? ib / 4 : ib;
    return w4 ? launch_t<uint32_t>(c, p, st) : launch_t<uint8_t>(c, p, st);
  }
  switch (x.type) {
    case ncclInt8: return launch_t<int8_t>(c, p, st);
    case ncclUint8: return launch_t<uint8_t>(c, p, st);
    case ncclInt32: return launch_t<int32_t>(c, p, st);
    case ncclUint32: return launch_t<uint32_t>(c, p, st);
    case ncclInt64: return launch_t<int64_t>(c, p, st);
    case ncclUint64: return launch_t<uint64_t>(c, p, st);
    case ncclFloat16: return launch_t<__half>(c, p, st);
    case ncclFloat32: return launch_t<float>(c, p, st);
    case ncclFloat64: return launch_t<double>(c, p, st);
    case ncclBfloat16: return launch_t<bf16>(c, p, st);
    default: return fail(ncclInvalidArgument, "reductions on data type %d are not supported", x.type);
  }
}

// ---------------------------------------------------------------- groups
struct Pending {
  ncclComm* comm;
  gpuStream_t stream;
  int kind;  // 0 collective (x complete), 1 send, 2 recv, 3 send to itself, 4 receive from itself
  Xfer x;
};
static thread_local int g_groupDepth = 0;
static thread_local std::vector<Pending> g_pending;

static ncclResult_t submit(ncclComm* c, int kind, const Xfer& x, gpuStream_t st, const char* api = "") {
  if (!c) return fail(ncclInvalidArgument, "null communicator");
  if (dbg()) logf("%s type %d op %d out %zu in %zu%s", api, x.type, x.op, x.outCount, x.inCount, g_groupDepth > 0 ? " (in a group)" : "");
  if (g_groupDepth > 0) {
    g_pending.push_back({c, st, kind, x});
    return ncclSuccess;
  }
  if (kind >= 3) return fail(ncclInvalidUsage, "%s to or from its own rank outside a group (it would wait for itself)", api);
  return launch(c, x, st);
}

static ncclResult_t flush_ops(std::vector<Pending>& ops);
static ncclResult_t flush_group() {
  std::vector<Pending> ops;
  ops.swap(g_pending);
  return flush_ops(ops);
}
static ncclResult_t flush_ops(std::vector<Pending>& ops) {
  // collectives in order; per communicator, the i-th send and the i-th receive in one kernel. Across communicators
  // by their unique id's nonce, the same on both ranks: NCCL lets ranks list a group's calls in any order
  std::stable_sort(ops.begin(), ops.end(), [](const Pending& a, const Pending& b) { return a.comm->nonce < b.comm->nonce; });
  for (auto& o : ops)
    if (o.kind == 0) {
      ncclResult_t r = launch(o.comm, o.x, o.stream);
      if (r != ncclSuccess) return r;
    }
  // sends to and receives from its own rank (PyTorch's uneven all-to-all and scatter include them): the i-th of each,
  // per communicator, is a local copy on the receive's stream
  {
    std::vector<ncclComm*> sc;
    for (auto& o : ops)
      if (o.kind >= 3 && std::find(sc.begin(), sc.end(), o.comm) == sc.end()) sc.push_back(o.comm);
    for (auto* c : sc) {
      std::vector<Pending*> s, r;
      for (auto& o : ops)
        if (o.comm == c) {
          if (o.kind == 3) s.push_back(&o);
          if (o.kind == 4) r.push_back(&o);
        }
      if (s.size() != r.size()) return fail(ncclInvalidUsage, "%zu sends to its own rank against %zu receives in one group", s.size(), r.size());
      for (size_t i = 0; i < s.size(); i++) {
        size_t sb = s[i]->x.outCount * type_size(s[i]->x.type), rb = r[i]->x.inCount * type_size(r[i]->x.type);
        if (sb != rb) return fail(ncclInvalidUsage, "a send to its own rank of %zu bytes against a receive of %zu", sb, rb);
        if (s[i]->stream != r[i]->stream) return fail(ncclInvalidUsage, "a send to and a receive from its own rank on different streams (not supported yet)");
        if (sb && s[i]->x.outSrc != r[i]->x.inDst) {  // a call of the communicator like any other (its order, its event)
          std::lock_guard<std::mutex> g(c->launchMu);
          Order od;
          ncclResult_t rr = order_before(c, r[i]->stream, od);
          if (rr != ncclSuccess) return rr;
          GCHECK(GPU(MemcpyAsync)(r[i]->x.inDst, s[i]->x.outSrc, sb, GPU(MemcpyDeviceToDevice), r[i]->stream));
          rr = order_after(c, r[i]->stream, od);
          if (rr != ncclSuccess) return rr;
        }
      }
    }
  }
  std::vector<ncclComm*> comms;
  for (auto& o : ops)
    if ((o.kind == 1 || o.kind == 2) && std::find(comms.begin(), comms.end(), o.comm) == comms.end()) comms.push_back(o.comm);
  for (auto* c : comms) {
    std::vector<Pending*> s, r;
    for (auto& o : ops)
      if (o.comm == c) {
        if (o.kind == 1) s.push_back(&o);
        if (o.kind == 2) r.push_back(&o);
      }
    for (size_t i = 0; i < std::max(s.size(), r.size()); i++) {
      Xfer x;
      gpuStream_t st = nullptr, rst = nullptr;  // rst: the receive's stream when it isn't the send's
      if (i < s.size()) { x.outSrc = s[i]->x.outSrc; x.outCount = s[i]->x.outCount; x.type = s[i]->x.type; st = s[i]->stream; }
      if (i < r.size()) {
        x.inDst = r[i]->x.inDst;
        x.inCount = r[i]->x.inCount;
        if (i >= s.size()) { x.type = r[i]->x.type; st = r[i]->stream; }
        else if (type_size(r[i]->x.type) != type_size(x.type)) {  // as bytes
          x.outCount *= type_size(x.type);
          x.inCount *= type_size(r[i]->x.type);
          x.type = ncclUint8;
        }
        if (i < s.size() && r[i]->stream != st) rst = r[i]->stream;
      }
      if (!rst) {
        ncclResult_t rr = launch(c, x, st);
        if (rr != ncclSuccess) return rr;
        continue;
      }
      // a send and a receive on different streams: one kernel on the send's stream, after what the receive's stream
      // has so far, and the receive's stream goes on after it (both streams in the same capture, or neither)
      if (capture_of(st) != capture_of(rst)) return fail(ncclInvalidUsage, "a send and a receive in one group on streams of different graph captures");
      GPU(Event_t) e1, e2;
      GCHECK(GPU(EventCreateWithFlags)(&e1, GPU(EventDisableTiming)));
      GCHECK(GPU(EventCreateWithFlags)(&e2, GPU(EventDisableTiming)));
      GCHECK(GPU(EventRecord)(e1, rst));
      GCHECK(GPU(StreamWaitEvent)(st, e1, 0));
      ncclResult_t rr = launch(c, x, st);
      if (rr == ncclSuccess) {
        GCHECK(GPU(EventRecord)(e2, st));
        GCHECK(GPU(StreamWaitEvent)(rst, e2, 0));
      }
      (void)GPU(EventDestroy)(e1);
      (void)GPU(EventDestroy)(e2);
      if (rr != ncclSuccess) return rr;
    }
  }
  return ncclSuccess;
}

XAPI ncclResult_t ncclGetUniqueId(ncclUniqueId* id);
#if XCCL_SYCL
#include "multi_none.h"
#else
#include "multi.h"
#endif

// ---------------------------------------------------------------- the API
XAPI ncclResult_t ncclGetVersion(int* v) {
  if (dbg()) logf("ncclGetVersion");
  *v = (int)env_u64("XCCL_VERSION", XCCL_DEFAULT_VERSION);
  return ncclSuccess;
}
XAPI ncclResult_t pncclGetVersion(int* v) { return ncclGetVersion(v); }

XAPI ncclResult_t ncclGetUniqueId(ncclUniqueId* id) {
  if (dbg()) logf("ncclGetUniqueId");
  memset(id, 0, sizeof *id);
  IdBody b;
  memcpy(b.magic, "XCCL0001", 8);
  int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
  if (fd < 0 || read(fd, &b.nonce, sizeof b.nonce) != sizeof b.nonce) return fail(ncclSystemError, "urandom");
  close(fd);
  memcpy(id->internal, &b, sizeof b);
  return ncclSuccess;
}

XAPI ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId id, int rank) {
  if (dbg()) logf("ncclCommInitRank nranks %d rank %d", nranks, rank);
  return comm_init(comm, nranks, id, rank);
}
XAPI ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId id, int rank, ncclConfig_t*) {
  if (dbg()) logf("ncclCommInitRankConfig nranks %d rank %d", nranks, rank);
  return comm_init(comm, nranks, id, rank);
}
XAPI ncclResult_t ncclCommInitRankScalable(ncclComm_t* comm, int nranks, int rank, int nId, ncclUniqueId* ids, ncclConfig_t*) {
  if (nId < 1) return fail(ncclInvalidArgument, "no unique id");
  return comm_init(comm, nranks, ids[0], rank);
}
XAPI ncclResult_t ncclCommInitAll(ncclComm_t*, int, const int*) { return fail(ncclInvalidUsage, "ncclCommInitAll: one process per card only"); }

// Waits until this communicator's calls are done: the event after its last call (calls run in issue order, so that is
// all of them); a communicator whose calls were captured into graphs waits for the whole device, since replays aren't
// tracked. Not another communicator's stuck call (PyTorch's watchdog aborts one while another waits for its peer).
static GPU(Error_t) wait_own_work(ncclComm* c) {
  bool captured, have;
  {
    std::lock_guard<std::mutex> g(c->launchMu);  // a launch on another thread finishes its record first
    captured = c->everCaptured;
    have = c->last && c->haveLast;
  }
  if (captured) return c->nranks == 1 ? GPU(Success) : GPU(DeviceSynchronize)();  // one rank: no memory of ours in use
  if (have) return GPU(EventSynchronize)(c->last);
  return GPU(Success);
}

// Communicators aborted after they ran calls: kept, never freed. Freeing device and pinned memory (cudaFree,
// hipFree, cudaFreeHost, ...) waits for the whole device, so an abort would wait for another communicator's call that
// waits for its peer (PyTorch's watchdog aborts one communicator while another hangs) or for graph replays; and a
// stopped kernel may still read the flags. They are freed at the next communicator's init (sweep_aborted), or go
// with the process.
static std::mutex g_abortedMu;
static std::vector<ncclComm*> g_aborted;
static void release_resources(ncclComm* c);

// Destroy (abort = false) lets outstanding calls finish, as NCCL does, with the watcher still running, so a peer that
// dies meanwhile still stops the wait; after a transfer already stopped, the rest stop at once. Abort (and a failed
// init) stops them first. On the communicator's own device (PyTorch's watchdog thread calls abort with another device
// current), in relaxed capture mode (another thread may be capturing a graph).
static void comm_free(ncclComm* c, bool abort) {
  if (!c) return;
  if (c->multi) {  // its pairs and its group free themselves; an aborted one that ran calls stays (multi_release)
    const bool keep = abort && c->multi->ran;
    multi_release(c, abort);
    if (!keep) delete c;
    return;
  }
  RelaxedCapture relaxed;
  int prevDev = -1;
  if (GPU(GetDevice)(&prevDev) == GPU(Success) && prevDev != c->dev) (void)GPU(SetDevice)(c->dev);
  if (c->abortHost && (abort || (c->errHost && __atomic_load_n(c->errHost, __ATOMIC_ACQUIRE))))
    __atomic_store_n(c->abortHost, 1, __ATOMIC_RELEASE);
#if XCCL_CUDA
  if (abort && c->nranks == 2) {  // copy-engine calls don't see the abort flag
    {
      std::lock_guard<std::mutex> g(c->launchMu);
      if (c->errHost && !__atomic_load_n(c->errHost, __ATOMIC_ACQUIRE) && c->ceIssued) {
        const volatile uint64_t* m = (const volatile uint64_t*)((char*)c->errHost + kCeMarks);
        if (m[1] < c->ceIssued) __atomic_store_n(c->errHost, 1, __ATOMIC_RELEASE);  // calls stopped: not complete
      }
    }
    ce_release(c);
  }
#endif
  bool ran;
  {
    std::lock_guard<std::mutex> g(c->launchMu);
    ran = c->haveLast;
  }
  const bool keep = abort && ran && c->nranks == 2;  // see g_aborted (a one-rank communicator holds no device memory)
  if (keep) {
    // the calls stop at the abort flag; wait for them only where that is this communicator's own work
    bool captured;
    {
      std::lock_guard<std::mutex> g(c->launchMu);
      captured = c->everCaptured;
    }
    if (!captured) (void)GPU(EventSynchronize)(c->last);
  } else {
    (void)wait_own_work(c);
  }
  (void)GPU(GetLastError)();
  if (c->wakeFd >= 0) {  // stops the watcher and any ncclCommSplit waiting on the peer
    uint64_t one = 1;
    if (write(c->wakeFd, &one, sizeof one) != sizeof one) {}
  }
  if (c->watcher.joinable()) c->watcher.join();
  if (c->abortHost) *c->abortHost = 1;
  if (c->sock >= 0) {
    if (c->pid == getpid()) shutdown(c->sock, SHUT_RDWR);  // a receive blocked on it returns; the peer sees the end
    close(c->sock);
    c->sock = -1;
  }
  if (keep) {
    // the wake eventfd stays open too: a split still returning from its wait may poll it
    if (prevDev >= 0 && prevDev != c->dev) (void)GPU(SetDevice)(prevDev);
    std::lock_guard<std::mutex> g(g_abortedMu);
    g_aborted.push_back(c);
    return;
  }
  release_resources(c);
  if (prevDev >= 0 && prevDev != c->dev) (void)GPU(SetDevice)(prevDev);
  delete c;
}

// Everything a communicator holds (its calls are done; the caller made its device current).
static void release_resources(ncclComm* c) {
  if (c->wakeFd >= 0) close(c->wakeFd);
#if !XCCL_SYCL
  if (c->ceS) (void)GPU(StreamDestroy)(c->ceS);
  if (c->ceR) (void)GPU(StreamDestroy)(c->ceR);
  for (GPU(Event_t) e : {c->ceFork, c->ceSDone, c->ceRDone})
    if (e) (void)GPU(EventDestroy)(e);
  if (c->ceTmp) (void)GPU(Free)(c->ceTmp);
#endif
#if XCCL_CUDA
  if (c->ceRel) (void)GPU(StreamDestroy)(c->ceRel);
#elif XCCL_HIP
  if (c->ceGateV) (void)GPU(Free)(c->ceGateV);
  if (c->ceDoneV) (void)GPU(Free)(c->ceDoneV);
  if (c->ceSeqDone) (void)hipHostFree(c->ceSeqDone);
  if (c->ceChk) {
    if (c->ceChk[0] != c->ceChkSeen) logf("XCCL_CE_CHECK: %llu slips in all", (unsigned long long)c->ceChk[0]);
    (void)hipHostFree(c->ceChk);
  }
  for (hsa_signal_t g : c->ceGate) hsa_signal_destroy(g);
  for (hsa_signal_t d : c->ceDone) hsa_signal_destroy(d);
#endif
  if (c->counters) (void)GPU(Free)(c->counters);
  if (c->last) (void)GPU(EventDestroy)(c->last);
#if XCCL_CUDA
  for (void* p : c->registered) cudaHostUnregister(p);
  for (auto& l : c->vramLanes) lane_release(c, l);
  for (auto& im : c->vsImports) vramshare::release(im);
  if (c->errHost) cudaFreeHost(c->errHost);
#elif XCCL_HIP
  if (c->errHost) (void)hipHostFree(c->errHost);
  for (auto& m : c->kfdMaps) kfdd::release(m);  // after the device sync above: no kernel uses the lanes any more
  for (void* p : c->ownLanes) (void)hipFree(p);
#else
  if (c->errHost) (void)syclFreeHost(c->errHost);
  for (void* p : c->zeImports) xsy::free_import(c->dev, p);  // its calls are done: no kernel uses the lanes any more
  for (void* p : c->ownLanes) xsy::free_import(c->dev, p);   // vram2: our exported lane
#endif
  for (auto& m : c->maps) munmap(m.first, m.second);
}

// Communicators kept by an abort are freed when the next communicator is set up: init synchronizes the device
// anyway, so a job that creates and aborts communicators in a loop holds at most one generation of them.
static void sweep_aborted() {
  std::vector<ncclComm*> old;
  {
    std::lock_guard<std::mutex> g(g_abortedMu);
    old.swap(g_aborted);
  }
  for (auto* c : old) {
    int prevDev = -1;
    if (GPU(GetDevice)(&prevDev) == GPU(Success) && prevDev != c->dev) (void)GPU(SetDevice)(c->dev);
#if XCCL_SYCL
    if (c->last) (void)GPU(EventSynchronize)(c->last);  // its calls (on the program's queues: no device-wide wait here)
#else
    (void)GPU(DeviceSynchronize)();  // its calls, graph replays included, are over before its memory goes
#endif
    (void)GPU(GetLastError)();
    release_resources(c);
    if (prevDev >= 0 && prevDev != c->dev) (void)GPU(SetDevice)(prevDev);
    delete c;
  }
}
XAPI ncclResult_t ncclCommDestroy(ncclComm_t c) {
  if (dbg()) logf("ncclCommDestroy");
  comm_free(c, false);
  return ncclSuccess;
}
XAPI ncclResult_t ncclCommFinalize(ncclComm_t c) {  // outstanding calls complete (destroy then frees)
  if (dbg()) logf("ncclCommFinalize");
  if (!c) return ncclSuccess;
  RelaxedCapture relaxed;
  int prevDev = -1;
  if (GPU(GetDevice)(&prevDev) == GPU(Success) && prevDev != c->dev) (void)GPU(SetDevice)(c->dev);
  GPU(Error_t) e = wait_own_work(c);
  if (prevDev >= 0 && prevDev != c->dev) (void)GPU(SetDevice)(prevDev);
  return e == GPU(Success) ? ncclSuccess : fail(ncclUnhandledCudaError, "ncclCommFinalize: %s", GPU(GetErrorString)(e));
}
XAPI ncclResult_t ncclCommAbort(ncclComm_t c) {
  if (dbg()) logf("ncclCommAbort");
  comm_free(c, true);
  return ncclSuccess;
}
XAPI ncclResult_t ncclCommCount(const ncclComm_t c, int* n) {
  if (dbg()) logf("ncclCommCount"); *n = c->nranks; return ncclSuccess; }
XAPI ncclResult_t ncclCommCuDevice(const ncclComm_t c, int* d) {
  if (dbg()) logf("ncclCommCuDevice"); *d = c->dev; return ncclSuccess; }
XAPI ncclResult_t ncclCommUserRank(const ncclComm_t c, int* r) {
  if (dbg()) logf("ncclCommUserRank"); *r = c->rank; return ncclSuccess; }
XAPI ncclResult_t ncclCommGetAsyncError(ncclComm_t c, ncclResult_t* e) {
  if (c && c->multi) return m_async_error(c, e);
  if (c && c->errHost && __atomic_load_n(c->errHost, __ATOMIC_ACQUIRE)) {
    report_stop(c);
    c->asyncErr = ncclRemoteError;
  }
  *e = c ? c->asyncErr : ncclInvalidArgument;
  return ncclSuccess;
}
XAPI const char* ncclGetErrorString(ncclResult_t r) {
  static const char* s[] = {"no error", "unhandled cuda/hip error", "unhandled system error", "internal error",
                            "invalid argument", "invalid usage", "remote process exited or there was a network error",
                            "operation in progress"};
  return (r >= 0 && r < 8) ? s[r] : "unknown result code";
}
XAPI const char* ncclGetLastError(ncclComm_t) { return g_lastErr; }

XAPI ncclResult_t ncclGroupStart() {
  if (dbg()) logf("ncclGroupStart"); g_groupDepth++; return ncclSuccess; }
XAPI ncclResult_t ncclGroupEnd() {
  if (dbg()) logf("ncclGroupEnd");
  if (g_groupDepth <= 0) return fail(ncclInvalidUsage, "ncclGroupEnd without ncclGroupStart");
  if (--g_groupDepth > 0) return ncclSuccess;
  ncclResult_t r = flush_group();
  std::vector<MOp> mo;
  mo.swap(g_mpending);
  if (r == ncclSuccess && !mo.empty()) r = m_flush(mo);  // N-rank communicators' sends and receives (multi.h)
  return r;
}
XAPI ncclResult_t ncclGroupSimulateEnd(void*) {
  if (g_groupDepth > 0) g_groupDepth--;
  g_pending.clear();
  g_mpending.clear();
  return ncclSuccess;
}

XAPI ncclResult_t ncclAllReduce(const void* send, void* recv, size_t count, ncclDataType_t t, ncclRedOp_t op, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) return m_allreduce(c->multi, send, recv, count, t, op, st);
  Xfer x;
  x.outSrc = send; x.outCount = count; x.inDst = recv; x.inLocal = send; x.inCount = count; x.type = t; x.op = op;
  return submit(c, 0, x, st, "ncclAllReduce");
}
XAPI ncclResult_t ncclBroadcast(const void* send, void* recv, size_t count, ncclDataType_t t, int root, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) return m_broadcast(c->multi, send, recv, count, t, root, st);
  Xfer x;
  x.type = t;
  if (c->rank == root) { x.outSrc = send; x.outCount = count; x.lcSrc = send; x.lcDst = recv; x.lcBytes = count * type_size(t); }
  else { x.inDst = recv; x.inCount = count; }
  return submit(c, 0, x, st, "ncclBroadcast");
}
XAPI ncclResult_t ncclBcast(void* buf, size_t count, ncclDataType_t t, int root, ncclComm_t c, gpuStream_t st) {
  return ncclBroadcast(buf, buf, count, t, root, c, st);
}
XAPI ncclResult_t ncclReduce(const void* send, void* recv, size_t count, ncclDataType_t t, ncclRedOp_t op, int root, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) return m_reduce(c->multi, send, recv, count, t, op, root, st);
  Xfer x;
  x.type = t; x.op = op;
  if (c->rank == root) { x.inDst = recv; x.inLocal = send; x.inCount = count; }
  else { x.outSrc = send; x.outCount = count; }
  return submit(c, 0, x, st, "ncclReduce");
}
XAPI ncclResult_t ncclAllGather(const void* send, void* recv, size_t count, ncclDataType_t t, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) return m_allgather(c->multi, send, recv, count, t, st);
  Xfer x;
  size_t ts = type_size(t);
  int peer = 1 - c->rank;
  x.type = t;
  x.outSrc = send; x.outCount = count;
  x.inDst = (char*)recv + peer * count * ts; x.inCount = count;
  x.lcSrc = send; x.lcDst = (char*)recv + c->rank * count * ts; x.lcBytes = count * ts;
  return submit(c, 0, x, st, "ncclAllGather");
}
XAPI ncclResult_t ncclReduceScatter(const void* send, void* recv, size_t count, ncclDataType_t t, ncclRedOp_t op, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) return m_reducescatter(c->multi, send, recv, count, t, op, st);
  Xfer x;
  size_t ts = type_size(t);
  int peer = 1 - c->rank;
  x.type = t; x.op = op;
  x.outSrc = (const char*)send + peer * count * ts; x.outCount = count;
  x.inDst = recv; x.inLocal = (const char*)send + c->rank * count * ts; x.inCount = count;
  return submit(c, 0, x, st, "ncclReduceScatter");
}
XAPI ncclResult_t ncclSend(const void* buf, size_t count, ncclDataType_t t, int peer, ncclComm_t c, gpuStream_t st) {
  if (!c) return fail(ncclInvalidArgument, "null communicator");
  if (c->multi) return m_p2p(c, 1, peer, buf, nullptr, count, t, st);
  if (peer != c->rank && (c->nranks == 1 || peer != 1 - c->rank)) return fail(ncclInvalidArgument, "send to peer %d", peer);
  Xfer x;
  x.type = t; x.outSrc = buf; x.outCount = count;
  return submit(c, peer == c->rank ? 3 : 1, x, st, "ncclSend");
}
XAPI ncclResult_t ncclRecv(void* buf, size_t count, ncclDataType_t t, int peer, ncclComm_t c, gpuStream_t st) {
  if (!c) return fail(ncclInvalidArgument, "null communicator");
  if (c->multi) return m_p2p(c, 2, peer, nullptr, buf, count, t, st);
  if (peer != c->rank && (c->nranks == 1 || peer != 1 - c->rank)) return fail(ncclInvalidArgument, "receive from peer %d", peer);
  Xfer x;
  x.type = t; x.inDst = buf; x.inCount = count;
  return submit(c, peer == c->rank ? 4 : 2, x, st, "ncclRecv");
}
XAPI ncclResult_t ncclAllToAll(const void* send, void* recv, size_t count, ncclDataType_t t, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) {
    std::vector<size_t> n(c->nranks, count), d(c->nranks);
    for (int r = 0; r < c->nranks; r++) d[r] = (size_t)r * count;
    return m_alltoallv(c, send, n.data(), d.data(), recv, n.data(), d.data(), t, st);
  }
  Xfer x;
  size_t ts = type_size(t);
  int peer = 1 - c->rank;
  x.type = t;
  x.outSrc = (const char*)send + peer * count * ts; x.outCount = count;
  x.inDst = (char*)recv + peer * count * ts; x.inCount = count;
  x.lcSrc = (const char*)send + c->rank * count * ts; x.lcDst = (char*)recv + c->rank * count * ts; x.lcBytes = count * ts;
  return submit(c, 0, x, st, "ncclAllToAll");
}
XAPI ncclResult_t ncclAlltoAll(const void* send, void* recv, size_t count, ncclDataType_t t, ncclComm_t c, gpuStream_t st) {
  return ncclAllToAll(send, recv, count, t, c, st);
}
XAPI ncclResult_t ncclAllToAllv(const void* send, const size_t sendcounts[], const size_t sdispls[], void* recv,
                                const size_t recvcounts[], const size_t rdispls[], ncclDataType_t t, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) return m_alltoallv(c, send, sendcounts, sdispls, recv, recvcounts, rdispls, t, st);
  Xfer x;
  size_t ts = type_size(t);
  int r = c->rank, peer = 1 - r;
  x.type = t;
  if (c->nranks == 1) {  // only its own block: the count arrays have one entry
    x.lcSrc = (const char*)send + sdispls[0] * ts; x.lcDst = (char*)recv + rdispls[0] * ts; x.lcBytes = sendcounts[0] * ts;
    return submit(c, 0, x, st, "ncclAllToAllv");
  }
  x.outSrc = (const char*)send + sdispls[peer] * ts; x.outCount = sendcounts[peer];
  x.inDst = (char*)recv + rdispls[peer] * ts; x.inCount = recvcounts[peer];
  x.lcSrc = (const char*)send + sdispls[r] * ts; x.lcDst = (char*)recv + rdispls[r] * ts; x.lcBytes = sendcounts[r] * ts;
  return submit(c, 0, x, st, "ncclAllToAllv");
}
// RCCL in ROCm 10.2 also names it ncclAlltoAllv (as ncclAlltoAll); PyTorch 2.15's ROCm build calls that one for an
// uneven all_to_all_single.
XAPI ncclResult_t ncclAlltoAllv(const void* send, const size_t sendcounts[], const size_t sdispls[], void* recv,
                                const size_t recvcounts[], const size_t rdispls[], ncclDataType_t t, ncclComm_t c, gpuStream_t st) {
  return ncclAllToAllv(send, sendcounts, sdispls, recv, recvcounts, rdispls, t, c, st);
}
XAPI ncclResult_t ncclGather(const void* send, void* recv, size_t count, ncclDataType_t t, int root, ncclComm_t c, gpuStream_t st) {
  if (c && c->multi) return m_gather(c, send, recv, count, t, root, st);
  Xfer x;
  size_t ts = type_size(t);
  x.type = t;
  if (c->rank == root) {
    x.inDst = (char*)recv + (1 - root) * count * ts; x.inCount = count;
    x.lcSrc = send; x.lcDst = (char*)recv + root * count * ts; x.lcBytes = count * ts;
  } else {
    x.outSrc = send; x.outCount = count;
  }
  return submit(c, 0, x, st, "ncclGather");
}

XAPI ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t* op, void* scalar, ncclDataType_t t, ncclScalarResidence_t res, ncclComm_t) {
  if (dbg()) {
    const unsigned char* b = (const unsigned char*)scalar;
    if (res == ncclScalarHostImmediate) logf("ncclRedOpCreatePreMulSum type %d host scalar bytes %02x %02x %02x %02x", t, b[0], b[1], b[2], b[3]);
    else logf("ncclRedOpCreatePreMulSum type %d device scalar %p", t, scalar);
  }
  PremulOp o{};
  o.type = t;
  o.used = true;
  if (res == ncclScalarHostImmediate) {
    switch (t) {
      case ncclFloat32: o.scale = *(float*)scalar; break;
      case ncclFloat64: o.scale = *(double*)scalar; break;
      case ncclFloat16: o.scale = __half2float(*(__half*)scalar); break;
      case ncclBfloat16: { uint32_t u = (uint32_t)(*(uint16_t*)scalar) << 16; float f; memcpy(&f, &u, 4); o.scale = f; break; }
      case ncclInt32: o.scale = *(int32_t*)scalar; break;
      case ncclInt64: o.scale = (double)*(int64_t*)scalar; break;
      default: return fail(ncclInvalidArgument, "premul scalar type %d", t);
    }
  } else {
    o.devScalar = scalar;
  }
  std::lock_guard<std::mutex> g(g_opMu);
  for (size_t i = 0; i < g_premul.size(); i++)
    if (!g_premul[i].used) { g_premul[i] = o; *op = (ncclRedOp_t)(ncclNumOps + i); return ncclSuccess; }
  g_premul.push_back(o);
  *op = (ncclRedOp_t)(ncclNumOps + g_premul.size() - 1);
  return ncclSuccess;
}
XAPI ncclResult_t ncclRedOpDestroy(ncclRedOp_t op, ncclComm_t) {
  std::lock_guard<std::mutex> g(g_opMu);
  size_t i = op - ncclNumOps;
  if (op >= ncclNumOps && i < g_premul.size()) g_premul[i].used = false;
  return ncclSuccess;
}

XAPI ncclResult_t ncclMemAlloc(void** p, size_t n) {
  if (dbg()) logf("ncclMemAlloc");
  GCHECK(GPU(Malloc)(p, n));
  return ncclSuccess;
}
XAPI ncclResult_t ncclMemFree(void* p) {
  GCHECK(GPU(Free)(p));
  return ncclSuccess;
}
XAPI ncclResult_t ncclCommRegister(const ncclComm_t, void*, size_t, void** h) {
  if (dbg()) logf("ncclCommRegister"); *h = (void*)1; return ncclSuccess; }
XAPI ncclResult_t ncclCommDeregister(const ncclComm_t, void*) { return ncclSuccess; }
// Collective over the parent's ranks. Both ranks tell each other (color, key) over the parent's bootstrap socket; the
// same color makes a new 2-rank communicator (ranks ordered by key, then by the parent's rank; the new rank 0 makes the
// unique id and sends it), different colors a one-rank communicator each; NCCL_SPLIT_NOCOLOR gets none.
XAPI ncclResult_t ncclCommSplit(ncclComm_t c, int color, int key, ncclComm_t* nc, ncclConfig_t*) {
  if (dbg()) logf("ncclCommSplit color %d key %d", color, key);
  if (!c || !nc) return fail(ncclInvalidArgument, "ncclCommSplit: null argument");
  *nc = nullptr;
  if (c->multi) return m_split(c, color, key, nc);
  if (c->nranks == 1) return color == NCCL_SPLIT_NOCOLOR ? ncclSuccess : comm_init_single(nc);
  std::string m;
  if (!msg_send(c->sock, -1, "SPLIT %d %d", color, key) || !msg_recv(c->sock, m, nullptr, c->wakeFd)) return fail(ncclSystemError, "ncclCommSplit: peer gone or communicator aborted");
  int pc = 0, pk = 0;
  if (sscanf(m.c_str(), "SPLIT %d %d", &pc, &pk) != 2) return fail(ncclInternalError, "ncclCommSplit: bad message '%s'", m.c_str());
  if (color == NCCL_SPLIT_NOCOLOR) return ncclSuccess;
  if (pc != color) return comm_init_single(nc);
  const int newRank = (key < pk || (key == pk && c->rank < 1 - c->rank)) ? 0 : 1;
  ncclUniqueId id;
  if (newRank == 0) {
    ncclResult_t r = ncclGetUniqueId(&id);
    if (r != ncclSuccess) return r;
    IdBody b;
    memcpy(&b, id.internal, sizeof b);
    if (!msg_send(c->sock, -1, "SPLITID %016llx", (unsigned long long)b.nonce)) return fail(ncclSystemError, "ncclCommSplit: peer gone");
  } else {
    if (!msg_recv(c->sock, m, nullptr, c->wakeFd)) return fail(ncclSystemError, "ncclCommSplit: peer gone or communicator aborted");
    unsigned long long nonce = 0;
    if (sscanf(m.c_str(), "SPLITID %llx", &nonce) != 1) return fail(ncclInternalError, "ncclCommSplit: bad id '%s'", m.c_str());
    memset(&id, 0, sizeof id);
    IdBody b;
    memcpy(b.magic, "XCCL0001", 8);
    b.nonce = nonce;
    memcpy(id.internal, &b, sizeof b);
  }
  return comm_init(nc, 2, id, newRank);
}


#if XCCL_SYCL
// The Intel build's device and context: the program hands over a queue of its own (PyTorch's XPU stream:
// torch.xpu.current_stream().sycl_queue) before the first communicator; communicators made on this thread then use
// that queue's device and context. The device's index, or -1 when the queue's device isn't one of ours.
XAPI int xcclSyclUseQueue(void* q) { return xsy::use_queue((sycl::queue*)q); }
XAPI int xcclSyclSetDevice(int d) { return syclSetDevice(d) == syclSuccess ? 0 : -1; }
#endif

// RCCL's C++ entry point for PyTorch's flight recorder (ROCm PyTorch binds it when the library loads)
__attribute__((visibility("default"))) ncclResult_t ncclCommDump(ncclComm_t, std::unordered_map<std::string, std::string>& m) {
  m["xccl"] = "prototype";
  return ncclSuccess;
}

// Suspend releases a communicator's GPU memory and resume restores it (NCCL 2.29.7). vLLM 0.35 calls them in sleep
// mode whenever the symbol exists; the bridge keeps its lanes, which is what a suspend that frees nothing means.
XAPI ncclResult_t ncclCommSuspend(ncclComm_t, int) {
  if (dbg()) logf("ncclCommSuspend (lanes kept)");
  return ncclSuccess;
}
XAPI ncclResult_t ncclCommResume(ncclComm_t) {
  if (dbg()) logf("ncclCommResume");
  return ncclSuccess;
}

// The rest of what PyTorch and vLLM link against: present, and refusing.
#define XUNSUP(name) \
  XAPI ncclResult_t name() { return fail(ncclInvalidUsage, #name " is not supported by xccl"); }
XUNSUP(ncclCommWindowRegister)
XUNSUP(ncclCommWindowDeregister)
XUNSUP(ncclWinGetUserPtr)
XUNSUP(ncclPutSignal)
XUNSUP(ncclSignal)
XUNSUP(ncclWaitSignal)
XUNSUP(ncclCommShrink)
XUNSUP(ncclCommGrow)
XUNSUP(ncclCommRevoke)
XUNSUP(ncclCommMemStats)
XUNSUP(ncclDevCommCreate)
XUNSUP(ncclDevCommDestroy)
XUNSUP(ncclGetLsaMultimemDevicePointer)
XUNSUP(ncclGetPeerDevicePointer)
XUNSUP(ncclCommGetUniqueId)
