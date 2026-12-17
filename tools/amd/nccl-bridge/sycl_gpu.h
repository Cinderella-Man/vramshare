// sycl_gpu.h: the bridge (xccl.cpp) and its tests built for an Intel card with SYCL (icpx -fsycl), from the same source
// as the CUDA and HIP builds. Two halves:
//   device code: CUDA's kernel vocabulary (threadIdx, blockIdx, blockDim, gridDim, __syncthreads, __threadfence_system,
//                __half) mapped to SYCL's, through SYCL's free-function queries, so the kernels compile unchanged;
//   host code:   the cuda* runtime calls they make, as sycl* functions (GPU(x) = sycl##x): streams are in-order
//                sycl::queue pointers (PyTorch's XPU streams are), events are barriers, memory is USM.
// Devices: the Level Zero GPUs in the order PyTorch's XPU build counts them, each with its platform's default context
// (the one PyTorch's allocations live in). XCCL_SYCL_DEVICE=cpu: the CPU device instead (Intel's OpenCL CPU runtime),
// a test mode that runs the kernels on the processor. xcclSyclUseQueue (xccl.cpp) takes the device and context from a
// queue the program hands over (vramshare_pg.py hands over PyTorch's).
#pragma once
#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/intel/experimental/cache_control_properties.hpp>)
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#define XSY_CACHE_CONTROLS 1
#else
#define XSY_CACHE_CONTROLS 0
#endif
#if __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define XSY_LEVEL_ZERO 1
#else
#define XSY_LEVEL_ZERO 0
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// ---------------------------------------------------------------- device side
#define __global__
#define __device__
#define __host__
#define __launch_bounds__(n)

namespace xsy {
inline sycl::nd_item<1> item() { return sycl::ext::oneapi::this_work_item::get_nd_item<1>(); }
struct Idx { unsigned x; };
}  // namespace xsy
#define threadIdx (xsy::Idx{(unsigned)xsy::item().get_local_id(0)})
#define blockIdx (xsy::Idx{(unsigned)xsy::item().get_group(0)})
#define blockDim (xsy::Idx{(unsigned)xsy::item().get_local_range(0)})
#define gridDim (xsy::Idx{(unsigned)xsy::item().get_group_range(0)})
#define __syncthreads() sycl::group_barrier(xsy::item().get_group())
// A barrier whose fence covers the whole system: what every work-item wrote before it is visible to other devices
// before any work-item goes on (the default fence scope is the work-group only). Before a flag another card reads.
#define __syncthreads_system() sycl::group_barrier(xsy::item().get_group(), sycl::memory_scope::system)
#define __threadfence_system() sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system)

struct alignas(16) uint4 { unsigned x, y, z, w; };

// A load that skips the card's caches (L1 and L3), for memory another device writes while a kernel runs. On an Arc
// B580 (xe, compute-runtime 26.05, oneAPI 2026.2) none of these saw a CPU's write into host memory during a kernel,
// in 2,000,000 tries over 3.5 s: a system-scope atomic acquire load, a volatile load, an atomic fetch_add or
// compare-exchange, a load followed by a system-scope acquire fence, nor the driver's ForceAllResourcesUncached.
// The uncached read hint of sycl_ext_intel_cache_controls did, about 1.7 us a load (2026-12-17, a lent B580 + P100
// machine, notes b580_poll.cpp). Where the extension is missing, a volatile load.
namespace xsy {
#if XSY_CACHE_CONTROLS
namespace uc_sx = sycl::ext::oneapi::experimental;
namespace uc_ix = sycl::ext::intel::experimental;
// Uncached in L2 too: a running kernel polling this card's own VRAM (vram2's lane, written by the NVIDIA card across
// PCIe) never saw the write with L1 and L3 alone (the line stays in L2; a copy after the kernel read it), and saw it
// at once with L2 added (2026-12-17, B580 + P100 with xe_nv_peer; a system-scope atomic load saw it too).
typedef decltype(uc_sx::properties(uc_ix::read_hint<uc_ix::cache_control<uc_ix::cache_mode::uncached, uc_sx::cache_level::L1,
                                                                         uc_sx::cache_level::L2, uc_sx::cache_level::L3>>)) UcProps;
template <class W> inline W ld_uc(const W* p) {  // W: an unsigned integer of 1, 2, 4 or 8 bytes
  uc_sx::annotated_ptr<W, UcProps> a(const_cast<W*>(p));
  return a[0];
}
template <class W> inline void st_uc(W* p, W v) {  // the same for stores: uncached in L1 and L3
  typedef decltype(uc_sx::properties(uc_ix::write_hint<uc_ix::cache_control<uc_ix::cache_mode::uncached,
                                                                           uc_sx::cache_level::L1, uc_sx::cache_level::L3>>)) WProps;
  uc_sx::annotated_ptr<W, WProps> a(p);
  a[0] = v;
}
#else
template <class W> inline W ld_uc(const W* p) { return *(const volatile W*)p; }
template <class W> inline void st_uc(W* p, W v) { *(volatile W*)p = v; }
#endif
}  // namespace xsy

typedef sycl::half __half;
inline float __half2float(__half h) { return static_cast<float>(h); }
inline __half __float2half_rn(float f) { return __half(f); }  // round to nearest even, as CUDA's
inline __half __float2half(float f) { return __half(f); }
inline float __uint_as_float(uint32_t u) { return sycl::bit_cast<float>(u); }
inline uint32_t __float_as_uint(float f) { return sycl::bit_cast<uint32_t>(f); }

// ---------------------------------------------------------------- host side: the runtime calls
typedef int syclError_t;
enum : int {
  syclSuccess = 0,
  syclErrorInvalidValue = 1,
  syclErrorMemoryAllocation = 2,
  syclErrorNotReady = 3,
  syclErrorNotSupported = 4,
  syclErrorRuntime = 5,
};
typedef sycl::queue* syclStream_t;
struct syclEventS {
  sycl::event ev;
  bool set = false;
};
typedef syclEventS* syclEvent_t;
enum syclMemcpyKind : int { syclMemcpyHostToHost, syclMemcpyHostToDevice, syclMemcpyDeviceToHost, syclMemcpyDeviceToDevice, syclMemcpyDefault };
enum : int { syclStreamDefault = 0, syclStreamNonBlocking = 1, syclEventDefault = 0, syclEventDisableTiming = 2 };
// graph capture: none in this build (every stream reports "not capturing")
typedef int syclStreamCaptureMode;
enum : int { syclStreamCaptureModeGlobal = 0, syclStreamCaptureModeThreadLocal = 1, syclStreamCaptureModeRelaxed = 2 };
typedef int syclStreamCaptureStatus;
enum : int { syclStreamCaptureStatusNone = 0, syclStreamCaptureStatusActive = 1 };
struct syclDeviceProp {
  char name[256];
  int multiProcessorCount;
  size_t totalGlobalMem;
};

namespace xsy {
struct Dev {
  sycl::device dev;
  sycl::context ctx;
  sycl::queue* q = nullptr;  // in order, for the runtime's own copies and fills
};
inline std::mutex& mu() {
  static std::mutex m;
  return m;
}
inline bool& cpu_flag() {
  static bool f = false;
  return f;
}
inline sycl::context default_context(const sycl::platform& p) {
#ifdef SYCL_KHR_DEFAULT_CONTEXT
  return p.khr_get_default_context();
#else
  return p.ext_oneapi_get_default_context();
#endif
}
// The devices, found once: the Level Zero GPUs (PyTorch's XPU order), or with XCCL_SYCL_DEVICE=cpu the CPU device.
inline std::vector<Dev>& devs() {
  static std::vector<Dev>* v = [] {
    auto* r = new std::vector<Dev>();
    const char* want = getenv("XCCL_SYCL_DEVICE");
    try {
      if (want && strcmp(want, "cpu") == 0) {
        sycl::device d{sycl::cpu_selector_v};
        r->push_back({d, default_context(d.get_platform())});
        cpu_flag() = true;
      } else {
        for (const auto& p : sycl::platform::get_platforms()) {
          if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
          for (const auto& d : p.get_devices(sycl::info::device_type::gpu)) r->push_back({d, default_context(p)});
          if (!r->empty()) break;  // one platform, as PyTorch
        }
      }
    } catch (const sycl::exception& e) {
      fprintf(stderr, "[xccl intel] no SYCL device: %s\n", e.what());
    }
    for (auto& d : *r) d.q = new sycl::queue(d.ctx, d.dev, sycl::property::queue::in_order{});
    return r;
  }();
  return *v;
}
inline bool cpu_device() {
  (void)devs();
  return cpu_flag();
}
inline int& cur() {
  static thread_local int c = 0;
  return c;
}
inline syclError_t& last() {
  static thread_local syclError_t e = syclSuccess;
  return e;
}
inline std::string& last_msg() {
  static thread_local std::string m;
  return m;
}
inline syclError_t err(syclError_t e, const char* what) {
  last() = e;
  last_msg() = what;
  return e;
}
inline Dev* dev(int i = -1) {
  auto& v = devs();
  if (i < 0) i = cur();
  return i >= 0 && i < (int)v.size() ? &v[i] : nullptr;
}
// The program's queue tells which device and context to use (PyTorch's XPU queue: its device, its context).
inline int use_queue(sycl::queue* q) {
  if (!q) return -1;
  std::lock_guard<std::mutex> g(mu());
  auto& v = devs();
  const sycl::device d = q->get_device();
  for (size_t i = 0; i < v.size(); i++)
    if (v[i].dev == d) {
      if (v[i].ctx != q->get_context()) {
        v[i].ctx = q->get_context();
        delete v[i].q;
        v[i].q = new sycl::queue(v[i].ctx, v[i].dev, sycl::property::queue::in_order{});
      }
      cur() = (int)i;
      return (int)i;
    }
  return -1;
}
// streams made through syclStreamCreate, for syclDeviceSynchronize
inline std::vector<sycl::queue*>& made() {
  static std::vector<sycl::queue*> v;
  return v;
}
}  // namespace xsy

// a SYCL call that may throw: syclSuccess, or the error with its message kept for syclGetErrorString
#define XSY_TRY(...)                                          \
  try {                                                       \
    __VA_ARGS__;                                              \
  } catch (const sycl::exception& e_) {                       \
    return xsy::err(syclErrorRuntime, e_.what());             \
  }                                                           \
  return syclSuccess

namespace xsy {
// stream 0 (a C program's default stream): the device's own queue
inline sycl::queue* qor(sycl::queue* q) {
  if (q) return q;
  Dev* d = dev();
  return d ? d->q : nullptr;
}
}  // namespace xsy

inline syclError_t syclGetLastError() {
  syclError_t e = xsy::last();
  xsy::last() = syclSuccess;
  return e;
}
inline const char* syclGetErrorString(syclError_t e) {
  if (e == syclSuccess) return "no error";
  if (!xsy::last_msg().empty()) return xsy::last_msg().c_str();
  switch (e) {
    case syclErrorInvalidValue: return "invalid value";
    case syclErrorMemoryAllocation: return "out of memory";
    case syclErrorNotReady: return "not ready";
    case syclErrorNotSupported: return "not supported";
    default: return "SYCL runtime error";
  }
}
inline syclError_t syclGetDeviceCount(int* n) {
  *n = (int)xsy::devs().size();
  return syclSuccess;
}
inline syclError_t syclGetDevice(int* d) {
  if (xsy::devs().empty()) return xsy::err(syclErrorRuntime, "no SYCL device");
  *d = xsy::cur();
  return syclSuccess;
}
inline syclError_t syclSetDevice(int d) {
  if (d < 0 || d >= (int)xsy::devs().size()) return xsy::err(syclErrorInvalidValue, "no such device");
  xsy::cur() = d;
  return syclSuccess;
}
inline syclError_t syclMalloc(void** p, size_t n) {
  auto* d = xsy::dev();
  if (!d) return xsy::err(syclErrorRuntime, "no SYCL device");
  try {
    *p = sycl::malloc_device(n ? n : 1, d->dev, d->ctx);
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
  return *p ? syclSuccess : xsy::err(syclErrorMemoryAllocation, "malloc_device: out of memory");
}
inline syclError_t syclFree(void* p) {
  auto* d = xsy::dev();
  if (!d || !p) return syclSuccess;
  XSY_TRY(sycl::free(p, d->ctx));
}
// host memory the device reads and writes (USM host: coherent with the CPU)
inline syclError_t syclHostAlloc(void** p, size_t n, unsigned = 0) {
  auto* d = xsy::dev();
  if (!d) return xsy::err(syclErrorRuntime, "no SYCL device");
  try {
    *p = sycl::malloc_host(n ? n : 1, d->ctx);
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
  return *p ? syclSuccess : xsy::err(syclErrorMemoryAllocation, "malloc_host: out of memory");
}
inline syclError_t syclFreeHost(void* p) { return syclFree(p); }
inline syclError_t syclMemset(void* p, int v, size_t n) {
  auto* d = xsy::dev();
  if (!d) return xsy::err(syclErrorRuntime, "no SYCL device");
  XSY_TRY(d->q->memset(p, v, n).wait());
}
inline syclError_t syclMemcpy(void* dst, const void* src, size_t n, int) {
  auto* d = xsy::dev();
  if (!d) return xsy::err(syclErrorRuntime, "no SYCL device");
  XSY_TRY(d->q->memcpy(dst, src, n).wait());
}
inline syclError_t syclMemcpyAsync(void* dst, const void* src, size_t n, int, syclStream_t q) {
  q = xsy::qor(q);
  if (!q) return xsy::err(syclErrorRuntime, "no SYCL device");
  XSY_TRY(q->memcpy(dst, src, n));
}
inline syclError_t syclStreamCreateWithFlags(syclStream_t* q, unsigned) {
  auto* d = xsy::dev();
  if (!d) return xsy::err(syclErrorRuntime, "no SYCL device");
  try {
    *q = new sycl::queue(d->ctx, d->dev, sycl::property::queue::in_order{});
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
  std::lock_guard<std::mutex> g(xsy::mu());
  xsy::made().push_back(*q);
  return syclSuccess;
}
inline syclError_t syclStreamCreate(syclStream_t* q) { return syclStreamCreateWithFlags(q, 0); }
inline syclError_t syclStreamDestroy(syclStream_t q) {
  {
    std::lock_guard<std::mutex> g(xsy::mu());
    auto& v = xsy::made();
    v.erase(std::remove(v.begin(), v.end(), q), v.end());
  }
  try {
    q->wait();
  } catch (const sycl::exception&) {
  }
  delete q;
  return syclSuccess;
}
inline syclError_t syclStreamSynchronize(syclStream_t q) {
  q = xsy::qor(q);
  if (!q) return xsy::err(syclErrorRuntime, "no SYCL device");
  XSY_TRY(q->wait_and_throw());
}
inline syclError_t syclStreamQuery(syclStream_t q) {
  q = xsy::qor(q);
  if (!q) return xsy::err(syclErrorRuntime, "no SYCL device");
  try {
    return q->ext_oneapi_empty() ? syclSuccess : syclErrorNotReady;
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
}
// every stream this runtime made on the current device, and its own queue (a program's own queues are its to wait for)
inline syclError_t syclDeviceSynchronize() {
  auto* d = xsy::dev();
  if (!d) return xsy::err(syclErrorRuntime, "no SYCL device");
  std::vector<sycl::queue*> qs;
  {
    std::lock_guard<std::mutex> g(xsy::mu());
    qs = xsy::made();
  }
  try {
    for (auto* q : qs)
      if (q->get_device() == d->dev) q->wait_and_throw();
    d->q->wait_and_throw();
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
  return syclSuccess;
}
inline syclError_t syclEventCreateWithFlags(syclEvent_t* e, unsigned) {
  *e = new syclEventS();
  return syclSuccess;
}
inline syclError_t syclEventCreate(syclEvent_t* e) { return syclEventCreateWithFlags(e, 0); }
inline syclError_t syclEventDestroy(syclEvent_t e) {
  delete e;
  return syclSuccess;
}
// the event completes when everything queued on q so far is done (q is in order)
inline syclError_t syclEventRecord(syclEvent_t e, syclStream_t q) {
  q = xsy::qor(q);
  if (!q) return xsy::err(syclErrorRuntime, "no SYCL device");
  XSY_TRY(e->ev = q->ext_oneapi_submit_barrier(); e->set = true);
}
inline syclError_t syclStreamWaitEvent(syclStream_t q, syclEvent_t e, unsigned) {
  if (!e->set) return syclSuccess;
  q = xsy::qor(q);
  if (!q) return xsy::err(syclErrorRuntime, "no SYCL device");
  XSY_TRY(q->ext_oneapi_submit_barrier({e->ev}));
}
inline syclError_t syclEventSynchronize(syclEvent_t e) {
  if (!e->set) return syclSuccess;
  XSY_TRY(e->ev.wait_and_throw());
}
inline syclError_t syclEventQuery(syclEvent_t e) {
  if (!e->set) return syclSuccess;
  try {
    return e->ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete
               ? syclSuccess
               : syclErrorNotReady;
  } catch (const sycl::exception& x) {
    return xsy::err(syclErrorRuntime, x.what());
  }
}
inline syclError_t syclStreamGetCaptureInfo(syclStream_t, syclStreamCaptureStatus* s, unsigned long long* id) {
  *s = syclStreamCaptureStatusNone;
  if (id) *id = 0;
  return syclSuccess;
}
inline syclError_t syclThreadExchangeStreamCaptureMode(syclStreamCaptureMode*) { return syclSuccess; }
// no stream ids: callers treat every call as possibly on another stream (one barrier per call)
inline syclError_t syclStreamGetId(syclStream_t, unsigned long long*) { return syclErrorNotSupported; }
inline syclError_t syclDeviceGetPCIBusId(char* bus, int len, int i) {
  auto* d = xsy::dev(i);
  if (!d || len < 13) return syclErrorInvalidValue;
  try {
    if (!d->dev.has(sycl::aspect::ext_intel_pci_address)) return syclErrorNotSupported;
    std::string a = d->dev.get_info<sycl::ext::intel::info::device::pci_address>();
    snprintf(bus, len, "%s", a.c_str());
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
  return syclSuccess;
}
// The card's Xe cores where the runtime says (slices x sub-slices), else its compute units / 8; the CPU device's
// threads. The bridge suggests a quarter of this as its channel count, as it does with SMs and CUs.
inline int xsy_cores(int i) {
  auto* d = xsy::dev(i);
  if (!d) return 0;
  try {
    if (d->dev.is_gpu() && d->dev.has(sycl::aspect::ext_intel_gpu_slices) && d->dev.has(sycl::aspect::ext_intel_gpu_subslices_per_slice))
      return (int)(d->dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                   d->dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
    const int cu = (int)d->dev.get_info<sycl::info::device::max_compute_units>();
    return d->dev.is_gpu() ? cu / 8 : cu;
  } catch (const sycl::exception&) {
    return 0;
  }
}
inline syclError_t syclGetDeviceProperties(syclDeviceProp* p, int i) {
  auto* d = xsy::dev(i);
  if (!d) return xsy::err(syclErrorInvalidValue, "no such device");
  memset(p, 0, sizeof *p);
  try {
    snprintf(p->name, sizeof p->name, "%s", d->dev.get_info<sycl::info::device::name>().c_str());
    p->totalGlobalMem = d->dev.get_info<sycl::info::device::global_mem_size>();
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
  p->multiProcessorCount = xsy_cores(i);
  return syclSuccess;
}
// free memory only where the runtime reports it (Level Zero with ZES_ENABLE_SYSMAN=1); otherwise the total
inline syclError_t syclMemGetInfo(size_t* fre, size_t* total) {
  auto* d = xsy::dev();
  if (!d) return xsy::err(syclErrorRuntime, "no SYCL device");
  try {
    *total = d->dev.get_info<sycl::info::device::global_mem_size>();
    *fre = d->dev.has(sycl::aspect::ext_intel_free_memory) ? d->dev.get_info<sycl::ext::intel::info::device::free_memory>() : *total;
  } catch (const sycl::exception& e) {
    return xsy::err(syclErrorRuntime, e.what());
  }
  return syclSuccess;
}

// ---------------------------------------------------------------- importing another device's memory (Level Zero)
namespace xsy {
// A dma-buf as device memory of device i, for kernels: zeMemAllocDevice with an import descriptor, uncached unless
// XCCL_SYCL_CACHED=1 (the bridge's lanes are written by the other card and polled). Freed with free_import.
inline void* import_dmabuf(int i, int fd, size_t bytes, std::string& err) {
#if XSY_LEVEL_ZERO
  Dev* d = dev(i);
  if (!d) { err = "no SYCL device"; return nullptr; }
  if (d->dev.get_backend() != sycl::backend::ext_oneapi_level_zero) { err = "not a Level Zero device"; return nullptr; }
  ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(d->ctx);
  ze_device_handle_t zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(d->dev);
  ze_external_memory_import_fd_t imp{};
  imp.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
  imp.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
  imp.fd = fd;
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  desc.pNext = &imp;
  desc.flags = getenv("XCCL_SYCL_CACHED") && atoi(getenv("XCCL_SYCL_CACHED")) ? 0 : ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED;
  void* p = nullptr;
  const ze_result_t r = zeMemAllocDevice(zc, &desc, bytes, 0, zd, &p);
  if (r != ZE_RESULT_SUCCESS || !p) {
    char b[96];
    snprintf(b, sizeof b, "zeMemAllocDevice importing the dma-buf: 0x%x", (unsigned)r);
    err = b;
    return nullptr;
  }
  return p;
#else
  (void)i; (void)fd; (void)bytes;
  err = "built without Level Zero";
  return nullptr;
#endif
}
// Device memory of device i exported as a dma-buf, for the NVIDIA card to map (vram2's lane: it writes there, our
// kernels poll it): zeMemAllocDevice with an export descriptor, uncached bias. *fd is the caller's. Freed with
// free_import. The NVIDIA card gets the memory itself only with xe_nv_peer loaded (otherwise xe refuses its import).
inline void* export_vram(int i, size_t bytes, int* fd, std::string& err) {
  *fd = -1;
#if XSY_LEVEL_ZERO
  Dev* d = dev(i);
  if (!d) { err = "no SYCL device"; return nullptr; }
  if (d->dev.get_backend() != sycl::backend::ext_oneapi_level_zero) { err = "not a Level Zero device"; return nullptr; }
  ze_context_handle_t zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(d->ctx);
  ze_device_handle_t zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(d->dev);
  ze_external_memory_export_desc_t ex{};
  ex.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
  ex.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  desc.pNext = &ex;
  desc.flags = ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED;
  void* p = nullptr;
  ze_result_t r = zeMemAllocDevice(zc, &desc, bytes, 65536, zd, &p);
  if (r != ZE_RESULT_SUCCESS || !p) {
    char b[96];
    snprintf(b, sizeof b, "zeMemAllocDevice with a dma-buf export: 0x%x", (unsigned)r);
    err = b;
    return nullptr;
  }
  ze_external_memory_export_fd_t efd{};
  efd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
  efd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
  efd.fd = -1;
  ze_memory_allocation_properties_t mp{};
  mp.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
  mp.pNext = &efd;
  r = zeMemGetAllocProperties(zc, p, &mp, nullptr);
  if (r != ZE_RESULT_SUCCESS || efd.fd < 0) {
    (void)zeMemFree(zc, p);
    char b[96];
    snprintf(b, sizeof b, "zeMemGetAllocProperties exporting the dma-buf: 0x%x", (unsigned)r);
    err = b;
    return nullptr;
  }
  *fd = efd.fd;
  return p;
#else
  (void)i; (void)bytes;
  err = "built without Level Zero";
  return nullptr;
#endif
}
inline void free_import(int i, void* p) {
#if XSY_LEVEL_ZERO
  Dev* d = dev(i);
  if (d && p) (void)zeMemFree(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(d->ctx), p);
#else
  (void)i; (void)p;
#endif
}
}  // namespace xsy
