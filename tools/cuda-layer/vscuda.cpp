// vscuda.cpp: VRAMShare's CUDA layer (docs/cuda-layer.md for readers, tools/cuda-layer/README.md for builders).
//
// Built as a stand-in libcuda.so.1, found before NVIDIA's through LD_LIBRARY_PATH. Every libcuda function is a jump to
// NVIDIA's own (stubs.S, generated from its symbol list); NVIDIA's library is loaded by path with RTLD_DEEPBIND, so
// its internal calls never come back here. A few calls are this layer's own, and cuGetProcAddress hands out these
// for their names (CUDA's runtime and NCCL reach the driver through it):
//
//   cuDeviceCanAccessPeer, cuDeviceGetP2PAttribute  a pair the layer carries reports peer access
//   cuCtxEnablePeerAccess / DisablePeerAccess       succeed for such a pair without touching the driver
//   cuMemCreate (video memory, a shareable handle)   Vulkan memory on that card (exportable as a dma-buf), handed to
//                                                    CUDA's VMM as an imported handle: local video memory at full speed
//   cuMemExportToShareableHandle (POSIX fd)          that allocation's dma-buf
//   cuMemImportFromShareableHandle (a dma-buf fd)    VRAMShare's import on the calling card: the other card's memory
//                                                    as an object CUDA maps like host memory, used at P2P speed
//   cuMemSetAccess (another card, a card's own       the address range remapped to such an import (NCCL in one
//     allocation mapped in this process)             process maps its peer's handle and asks access for its card);
//                                                    asked for the owner and such a card at once: the owner's
//                                                    access only (llama.cpp's memory pool)
//   cuMemMap / Unmap / Retain / Release, properties  bookkeeping, so nothing is freed while CUDA still uses it
//
// Stage 2, with VRAMSHARE_CUDA_IPC=1 (CUDA's older sharing: cudaIpc handles of cudaMalloc memory, as vLLM's custom
// all-reduce and PyTorch's tensors between processes use):
//
//   cuMemAlloc (cudaMalloc) on a card the layer      Vulkan memory, mapped through CUDA's VMM at an address of the
//     carries                                        layer's (rounded up to 2 MiB), kept in the same bookkeeping as
//                                                    cuMemCreate's (so NCCL can share it too)
//   cuPointerGetAttribute(s)                         "cudaIpc-capable" for those addresses (NVIDIA says no: VMM memory)
//   cuMemFree, cuMemGetAddressRange                  for those addresses (the range: the size asked for; to NCCL the
//                                                    mapped size, which its registration of user buffers reserves)
//   cuIpcGetMemHandle                                a handle naming this process and the allocation, with a random
//                                                    secret of the allocation's; the first one starts a Unix socket
//                                                    (abstract name vramshare-cuda-<pid>-<tag>, same user only) that
//                                                    hands that allocation's fds to an opener with its secret
//   cuIpcOpenMemHandle                               the fds from the exporting process: on the same card its opaque
//                                                    fd (local video memory), on another card its dma-buf through
//                                                    VRAMShare's import; mapped at a new address (opened once per
//                                                    card, counted)
//   cuIpcCloseMemHandle                              unmapped and released, once the opening card's work is done
//   cuMemFreeAsync                                   of its cudaMalloc memory: freed once the stream gets there
//   cuDevicePrimaryCtxReset (cudaDeviceReset)        the card's cudaMalloc memory freed, its openings closed, the
//                                                    layer's streams, events and mappings of the card let go
//   cuMemcpy / cuMemcpyAsync / cuMemcpyDtoD(Async)   (and their per-thread-stream twins) between two cards, one side
//                                                    the layer's memory: CUDA copies VMM memory between cards only
//                                                    with access for the other card, so the copy goes through
//                                                    cuMemcpyPeer(Async), which the driver stages (granting the other
//                                                    card access to Vulkan memory gives a mapping its copy engine
//                                                    faults on: Xid 31 FAULT_UNSUPPORTED_APERTURE)
//
// Stage 3 (on with stage 2; VRAMSHARE_CUDA_PEERCOPY=0 off): a copy between cards with one side the layer's memory goes
// through VRAMShare's mappings instead of the driver's staging through system RAM: one copy on one card's copy engine,
// pushed into the destination allocation's mapping on the source card (writes across PCIe), or, when the program's
// stream belongs to the destination card and both cards sit on their own CPU root ports, pulled through the source
// allocation's mapping there; with a card behind a PCIe switch or chipset, pushed after an event hand-off instead (reads
// through the B550 chipset ran at 1.1-2.8 GB/s against 3.0-3.3 for writes, and two cards reading each other through it
// at once reset that board; VRAMSHARE_CUDA_PULL=0: never pull, =2: pull on any pair). The mappings are made on first use
// and kept until cuMemFree. Also for
// cuMemcpyPeer(Async) itself (PyTorch's copy between cards without peer access). A copy being captured into a CUDA
// graph goes this way only when it needs no hand-off between cards. 2D, 3D, 3D peer and batched copies between cards
// too: shifted into the mappings, or (2D / 3D) the driver's staged 3D peer copy when no mapping can be made.
//
//   peer access for every other caller               none for a pair with a card whose cudaMalloc the layer backs
//                                                    (CUDA's peer access does not reach VMM memory: PyTorch's kernels
//                                                    that read the other card's memory by address would fault)
//
// Not possible here: one address valid on two cards (UVA peer access in one process): one address maps one
// allocation, and the owner keeps its local mapping.
//
// Who is told: only NCCL by default. The first four calls above (peer access reported and "enabled", shareable memory
// made Vulkan memory) apply to calls coming from a library whose file name contains "nccl" (NCCL links CUDA's runtime
// statically, so its runtime calls come from there too); every other caller gets NVIDIA's own answers. A program told
// "peer access" may read another card's memory by its address, which the layer cannot give: PyTorch's copy_ into a
// non-contiguous tensor on another card is such a kernel (an illegal access through the layer, 2026-12-03).
//
// Settings: VRAMSHARE_CUDA=0 off (every call NVIDIA's), 1 (default) only pairs without CUDA P2P (and not two cards on
// two older Intel CPU sockets, where host memory is faster), 2 every pair (tests on a machine that has CUDA P2P);
// VRAMSHARE_CUDA_FOR=nccl (default) the callers that see the layer's pairs, by a part of
// their library's file name, or "all" (a program that shares memory only through CUDA's VMM calls, as vscuda_test);
// VRAMSHARE_CUDA_IPC=1 stage 2 (cudaMalloc memory as Vulkan memory, cudaIpc across cards; default off);
// VRAMSHARE_CUDA_DEBUG=1 one line per action on stderr; VRAMSHARE_CUDA_REAL the path of NVIDIA's libcuda (default
// /usr/lib/x86_64-linux-gnu/libcuda.so.1). Needs VRAMShare's nvidia-drm (peer_vidmem_dmabuf=1) and the render group,
// as VRAMShare does.
#include <cuda.h>
#include <vulkan/vulkan.h>

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/random.h>
#include <errno.h>
#include <stddef.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <deque>
#include <thread>
#include <pthread.h>
#include <tuple>
#include <vector>

#undef cuGetProcAddress
#undef cuDevicePrimaryCtxReset  // cuda.h names it the _v2; both are exported

#define VS_EXPORT extern "C" __attribute__((visibility("default"), noinline))

// ---------------------------------------------------------------------------------------------------------------
// NVIDIA's libcuda and the stubs (stubs.S)
extern "C" {
extern __attribute__((visibility("hidden"))) const char* const vs_stub_names[];
extern __attribute__((visibility("hidden"))) void* vs_stub_slots[];
extern __attribute__((visibility("hidden"))) const unsigned vs_stub_count;
}

namespace {

void* g_real = nullptr;
int g_mode = 1;
bool g_debug = false;
// A plain pointer, not a std::string: vs_init (a constructor) sets it, and a std::string global's own initialization
// would run after vs_init and put "nccl" back (g++ 15: VRAMSHARE_CUDA_FOR=all was ignored).
const char* g_for = "nccl";
bool g_ipc = false;
bool g_copyhook = true;  // VRAMSHARE_CUDA_COPYHOOK=0: copies between cards not redirected (tests only)
// Vulkan memory that is not compressed. NVIDIA gives memory allocated with no resource attached a compressed kind on
// Ampere and Turing, and its driver then takes 6-12 us instead of ~2-3 for every small copy into or out of it, copy
// kernels over 1 GiB run at half speed (the RTX 2060 above 128 MiB at an eighth), and vLLM lost 1-2.7 % with stage 2
// (on the RTX 3090 and on the RTX 2060). A dedicated allocation (the memory made for its buffer) is not
// compressed on either driver: 1.8 / 2.6 us, 823 GB/s at 1 GiB (RTX 3090). So every allocation is dedicated
// (VRAMSHARE_CUDA_VK_DEDICATED=0: only when Vulkan requires it, the old way). Vulkan's CPU-visible device-local type is not
// compressed either (VRAMSHARE_CUDA_VK_HOSTVISIBLE=1 takes it first, falling back when it is full), but NVIDIA's closed
// 580 never offers it for exportable memory.
bool g_vk_hostvisible = false;
int g_vk_dedicated = 1;      // dedicated allocations (above); VRAMSHARE_CUDA_VK_DEDICATED=0: only when required
unsigned g_vk_usage = 0;      // tests: VRAMSHARE_CUDA_VK_USAGE=<VkBufferUsageFlags>, 0: the default set
// Allocations above this are built from pieces of at most this size (VRAMShare's export maps a dma-buf as one
// scatterlist entry, whose length is 32-bit, so it refuses 4 GiB and more). VRAMSHARE_CUDA_PIECE_MIB (tests: small pieces; under 4096).
size_t g_piece = 2ull << 30;
bool g_pool = false;  // cudaMallocAsync from the default pool served from the layer's memory (VRAMSHARE_CUDA_POOL=1 on);
                      // off: NVIDIA's pool, its copies between cards through the bounce (queue 318: as fast, no churn)
bool g_peercopy = true;  // stage 3 (with stage 2): VRAMSHARE_CUDA_PEERCOPY=0 stages copies between cards as stage 2 did
bool g_bounce = true;    // copies between cards with no side the layer's memory, through a layer buffer: VRAMSHARE_CUDA_BOUNCE=0 off
size_t g_bounce_slot = 32ull << 20;  // tests: VRAMSHARE_CUDA_BOUNCE_MIB (the size of each of the bounce buffer's slots)
int g_bounce_slots = 4;              // tests: VRAMSHARE_CUDA_BOUNCE_SLOTS (2-16)
bool g_copyprio = true;  // the layer's copy streams at the highest priority (VRAMSHARE_CUDA_COPYPRIO=0: normal)
bool g_cecopy = false;   // tests: VRAMSHARE_CUDA_CECOPY=1, the bounce's asynchronous copy on the destination card through a copy engine
int g_pull = 1;  // pulls: 1 only between cards on their own CPU root ports, 0 never (push after a hand-off), 2 any pair
std::recursive_mutex g_mu;

void dbg(const char* fmt, ...) {
  if (!g_debug) return;
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  fprintf(stderr, "[vscuda %d] %s\n", (int)getpid(), buf);
}

[[noreturn]] void die(const char* what) {
  fprintf(stderr, "[vscuda] fatal: %s\n", what);
  abort();
}

#define REAL_DECL(name) decltype(&::name) r_##name = nullptr
REAL_DECL(cuDeviceCanAccessPeer);
REAL_DECL(cuDeviceGetP2PAttribute);
REAL_DECL(cuCtxEnablePeerAccess);
REAL_DECL(cuCtxDisablePeerAccess);
REAL_DECL(cuMemCreate);
REAL_DECL(cuMemRelease);
REAL_DECL(cuMemRetainAllocationHandle);
REAL_DECL(cuMemExportToShareableHandle);
REAL_DECL(cuMemImportFromShareableHandle);
REAL_DECL(cuMemMap);
REAL_DECL(cuMemUnmap);
REAL_DECL(cuMemSetAccess);
REAL_DECL(cuMemGetAllocationPropertiesFromHandle);
REAL_DECL(cuCtxGetDevice);
REAL_DECL(cuCtxPushCurrent);
REAL_DECL(cuCtxPopCurrent);
REAL_DECL(cuDeviceGetUuid);
REAL_DECL(cuDeviceGetPCIBusId);
CUresult (*r_primRetain)(CUcontext*, CUdevice) = nullptr;
CUresult (*r_primRelease)(CUdevice) = nullptr;
REAL_DECL(cuMemAlloc_v2);
REAL_DECL(cuMemFree_v2);
REAL_DECL(cuMemGetAddressRange_v2);
REAL_DECL(cuIpcGetMemHandle);
REAL_DECL(cuIpcOpenMemHandle_v2);
REAL_DECL(cuIpcCloseMemHandle);
REAL_DECL(cuMemAddressReserve);
REAL_DECL(cuMemAddressFree);
REAL_DECL(cuMemGetAllocationGranularity);
REAL_DECL(cuCtxSynchronize);
REAL_DECL(cuDevicePrimaryCtxRetain);
REAL_DECL(cuPointerGetAttribute);
typedef CUresult (*CopyFn)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (*CopyAsyncFn)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*PeerFn)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t);
typedef CUresult (*PeerAsyncFn)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream);
CopyFn r_dtod = nullptr, r_dtod_ptds = nullptr, r_cpy = nullptr, r_cpy_ptds = nullptr;
CopyAsyncFn r_dtodA = nullptr, r_dtodA_ptsz = nullptr, r_cpyA = nullptr, r_cpyA_ptsz = nullptr;
PeerFn r_peer = nullptr, r_peer_ptds = nullptr;
PeerAsyncFn r_peerA = nullptr, r_peerA_ptsz = nullptr;
void* r_ipcOpenV1 = nullptr;
// host <-> card copies and memsets: run with the owning card's context when they touch the layer's memory
typedef CUresult (*HtoDFn)(CUdeviceptr, const void*, size_t);
typedef CUresult (*HtoDAsyncFn)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*DtoHFn)(void*, CUdeviceptr, size_t);
typedef CUresult (*DtoHAsyncFn)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*SetD8Fn)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*SetD16Fn)(CUdeviceptr, unsigned short, size_t);
typedef CUresult (*SetD32Fn)(CUdeviceptr, unsigned int, size_t);
typedef CUresult (*SetD8AsyncFn)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (*SetD16AsyncFn)(CUdeviceptr, unsigned short, size_t, CUstream);
typedef CUresult (*SetD32AsyncFn)(CUdeviceptr, unsigned int, size_t, CUstream);
HtoDFn r_htod = nullptr, r_htod_ptds = nullptr;
HtoDAsyncFn r_htodA = nullptr, r_htodA_ptsz = nullptr;
DtoHFn r_dtoh = nullptr, r_dtoh_ptds = nullptr;
DtoHAsyncFn r_dtohA = nullptr, r_dtohA_ptsz = nullptr;
SetD8Fn r_setd8 = nullptr, r_setd8_ptds = nullptr;
SetD16Fn r_setd16 = nullptr, r_setd16_ptds = nullptr;
SetD32Fn r_setd32 = nullptr, r_setd32_ptds = nullptr;
SetD8AsyncFn r_setd8A = nullptr, r_setd8A_ptsz = nullptr;
SetD16AsyncFn r_setd16A = nullptr, r_setd16A_ptsz = nullptr;
SetD32AsyncFn r_setd32A = nullptr, r_setd32A_ptsz = nullptr;
// 2D / 3D / batched copies
typedef CUresult (*Copy2DFn)(const CUDA_MEMCPY2D*);
typedef CUresult (*Copy2DAsyncFn)(const CUDA_MEMCPY2D*, CUstream);
typedef CUresult (*Copy3DFn)(const CUDA_MEMCPY3D*);
typedef CUresult (*Copy3DAsyncFn)(const CUDA_MEMCPY3D*, CUstream);
typedef CUresult (*Copy3DPeerFn)(const CUDA_MEMCPY3D_PEER*);
typedef CUresult (*Copy3DPeerAsyncFn)(const CUDA_MEMCPY3D_PEER*, CUstream);
typedef CUresult (*BatchV2Fn)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t, CUmemcpyAttributes*, size_t*, size_t, CUstream);
typedef CUresult (*BatchV1Fn)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t, CUmemcpyAttributes*, size_t*, size_t, size_t*,
                              CUstream);
typedef CUresult (*Batch3DV2Fn)(size_t, CUDA_MEMCPY3D_BATCH_OP*, unsigned long long, CUstream);
typedef CUresult (*Batch3DV1Fn)(size_t, CUDA_MEMCPY3D_BATCH_OP*, size_t*, unsigned long long, CUstream);
Copy2DFn r_2d = nullptr, r_2d_ptds = nullptr, r_2du = nullptr, r_2du_ptds = nullptr;
Copy2DAsyncFn r_2dA = nullptr, r_2dA_ptsz = nullptr;
Copy3DFn r_3d = nullptr, r_3d_ptds = nullptr;
Copy3DAsyncFn r_3dA = nullptr, r_3dA_ptsz = nullptr;
Copy3DPeerFn r_3dp = nullptr, r_3dp_ptds = nullptr;
Copy3DPeerAsyncFn r_3dpA = nullptr, r_3dpA_ptsz = nullptr;
BatchV2Fn r_batch2 = nullptr, r_batch2_ptsz = nullptr;
BatchV1Fn r_batch1 = nullptr, r_batch1_ptsz = nullptr;
Batch3DV2Fn r_b3d2 = nullptr, r_b3d2_ptsz = nullptr;
Batch3DV1Fn r_b3d1 = nullptr, r_b3d1_ptsz = nullptr;
CUresult (*r_streamGetCtx)(CUstream, CUcontext*) = nullptr;
// stream-ordered allocations
typedef CUresult (*AllocAsyncFn)(CUdeviceptr*, size_t, CUstream);
typedef CUresult (*FreeAsyncFn)(CUdeviceptr, CUstream);
typedef CUresult (*AllocPoolFn)(CUdeviceptr*, size_t, CUmemoryPool, CUstream);
AllocAsyncFn r_allocA = nullptr, r_allocA_ptsz = nullptr;
FreeAsyncFn r_freeA = nullptr, r_freeA_ptsz = nullptr;
AllocPoolFn r_allocP = nullptr, r_allocP_ptsz = nullptr;
CUresult (*r_poolSetAccess)(CUmemoryPool, const CUmemAccessDesc*, size_t) = nullptr;
CUresult (*r_poolTrimTo)(CUmemoryPool, size_t) = nullptr;
CUresult (*r_poolGetAccess)(CUmemAccess_flags*, CUmemoryPool, CUmemLocation*) = nullptr;
CUresult (*r_devDefaultPool)(CUmemoryPool*, CUdevice) = nullptr;
CUresult (*r_devMemPool)(CUmemoryPool*, CUdevice) = nullptr;
CUresult (*r_eventQuery)(CUevent) = nullptr;
CUresult (*r_eventSync)(CUevent) = nullptr;
CUresult (*r_ptrAttrs)(unsigned int, CUpointer_attribute*, void**, CUdeviceptr) = nullptr;
CUresult (*r_streamGetDevice)(CUstream, CUdevice*) = nullptr;  // CUDA 12.8 and newer drivers
CUresult (*r_isCapturing)(CUstream, CUstreamCaptureStatus*) = nullptr;
CUresult (*r_streamCreate)(CUstream*, unsigned int) = nullptr;
CUresult (*r_streamCreatePrio)(CUstream*, unsigned int, int) = nullptr;
CUresult (*r_ctxPrioRange)(int*, int*) = nullptr;
#if CUDA_VERSION >= 13000
CUresult (*r_memcpyBatch)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t, CUmemcpyAttributes*, size_t*, size_t, CUstream) = nullptr;
#endif
CUresult (*r_streamSync)(CUstream) = nullptr;
CUresult (*r_eventCreate)(CUevent*, unsigned int) = nullptr;
CUresult (*r_eventRecord)(CUevent, CUstream) = nullptr;
CUresult (*r_eventDestroy)(CUevent) = nullptr;
CUresult (*r_streamDestroy)(CUstream) = nullptr;
CUresult (*r_primReset)(CUdevice) = nullptr;    // cuDevicePrimaryCtxReset_v2
CUresult (*r_primResetV1)(CUdevice) = nullptr;  // cuDevicePrimaryCtxReset
CUresult (*r_streamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;  // cuIpcOpenMemHandle's first version (same arguments): CUDA's runtime asks for it too
typedef CUresult (*GetProcV2)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
typedef CUresult (*GetProcV1)(const char*, void**, int, cuuint64_t);
GetProcV2 r_getProcV2 = nullptr;
GetProcV1 r_getProcV1 = nullptr;

void* real_sym(const char* n) {
  void* p = dlsym(g_real, n);
  if (!p) {
    fprintf(stderr, "[vscuda] NVIDIA's libcuda has no %s\n", n);
  }
  return p;
}

__attribute__((constructor)) void vs_init() {
  const char* m = getenv("VRAMSHARE_CUDA");
  g_mode = m && *m ? atoi(m) : 1;
  const char* fo = getenv("VRAMSHARE_CUDA_FOR");
  if (fo && *fo) g_for = fo;  // the environment string lives as long as the process
  const char* ipc = getenv("VRAMSHARE_CUDA_IPC");
  g_ipc = ipc && atoi(ipc) != 0;
  const char* hv = getenv("VRAMSHARE_CUDA_VK_HOSTVISIBLE");
  g_vk_hostvisible = hv && atoi(hv) != 0;
  const char* vd = getenv("VRAMSHARE_CUDA_VK_DEDICATED");
  if (vd && *vd && atoi(vd) == 0) g_vk_dedicated = -1;
  const char* vu = getenv("VRAMSHARE_CUDA_VK_USAGE");
  if (vu && *vu) g_vk_usage = (unsigned)strtoul(vu, nullptr, 0);
  const char* pm = getenv("VRAMSHARE_CUDA_PIECE_MIB");
  if (pm && atoll(pm) > 0 && atoll(pm) < 4096) g_piece = (size_t)atoll(pm) << 20;  // under 4 GiB: see g_piece
  const char* po = getenv("VRAMSHARE_CUDA_POOL");
  g_pool = po && *po && atoi(po) != 0;
  const char* pc = getenv("VRAMSHARE_CUDA_PEERCOPY");
  g_peercopy = !(pc && *pc && atoi(pc) == 0);
  const char* bo = getenv("VRAMSHARE_CUDA_BOUNCE");
  g_bounce = !(bo && *bo && atoi(bo) == 0);
  const char* bm = getenv("VRAMSHARE_CUDA_BOUNCE_MIB");
  if (bm && atoi(bm) >= 1 && atoi(bm) <= 1024) g_bounce_slot = (size_t)atoi(bm) << 20;
  const char* bs = getenv("VRAMSHARE_CUDA_BOUNCE_SLOTS");
  if (bs && atoi(bs) >= 2 && atoi(bs) <= 16) g_bounce_slots = atoi(bs);
  const char* cp = getenv("VRAMSHARE_CUDA_COPYPRIO");
  g_copyprio = !(cp && *cp && atoi(cp) == 0);
  const char* ce = getenv("VRAMSHARE_CUDA_CECOPY");
  g_cecopy = ce && *ce && atoi(ce) != 0;
  const char* pl = getenv("VRAMSHARE_CUDA_PULL");
  if (pl && *pl) g_pull = atoi(pl);
  const char* ch = getenv("VRAMSHARE_CUDA_COPYHOOK");
  g_copyhook = g_ipc && !(ch && *ch && atoi(ch) == 0);
  const char* d = getenv("VRAMSHARE_CUDA_DEBUG");
  g_debug = d && atoi(d) != 0;
  const char* path = getenv("VRAMSHARE_CUDA_REAL");
  if (!path || !*path) path = "/usr/lib/x86_64-linux-gnu/libcuda.so.1";
  g_real = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  if (!g_real) {
    fprintf(stderr, "[vscuda] cannot load NVIDIA's libcuda %s: %s\n", path, dlerror());
    die("no libcuda");
  }
  unsigned missing = 0;
  for (unsigned i = 0; i < vs_stub_count; i++) {
    vs_stub_slots[i] = dlsym(g_real, vs_stub_names[i]);
    if (!vs_stub_slots[i]) { vs_stub_slots[i] = (void*)&abort; missing++; }  // not in this driver: calling it aborts
  }
#ifdef VS_BUILT_FOR
  {  // built for another driver: its list of functions is the old driver's. One line, so the reader knows to rebuild.
    char rp[PATH_MAX];
    const char* now = realpath(path, rp) ? strrchr(rp, '/') + 1 : nullptr;
    if ((now && strcmp(now, VS_BUILT_FOR) != 0) || missing)
      fprintf(stderr, "[vscuda] built for %s, running on %s (%u of its functions missing): build it again "
              "(tools/cuda-layer/build.sh)\n", VS_BUILT_FOR, now ? now : path, missing);
  }
#endif
  // REAL_GET resolves the symbol cuda.h maps the name to (cuDeviceGetUuid -> cuDeviceGetUuid_v2, as its declared
  // type): a plain #name stringifies before macro expansion and gave the first versions
#define REAL_STR2(x) #x
#define REAL_STR(x) REAL_STR2(x)
#define REAL_GET(name) r_##name = (decltype(r_##name))real_sym(REAL_STR(name))
#define OPT_GET(var, T, name) var = (T)dlsym(g_real, name)
  REAL_GET(cuDeviceCanAccessPeer);
  REAL_GET(cuDeviceGetP2PAttribute);
  REAL_GET(cuCtxEnablePeerAccess);
  REAL_GET(cuCtxDisablePeerAccess);
  REAL_GET(cuMemCreate);
  REAL_GET(cuMemRelease);
  REAL_GET(cuMemRetainAllocationHandle);
  REAL_GET(cuMemExportToShareableHandle);
  REAL_GET(cuMemImportFromShareableHandle);
  REAL_GET(cuMemMap);
  REAL_GET(cuMemUnmap);
  REAL_GET(cuMemSetAccess);
  REAL_GET(cuMemGetAllocationPropertiesFromHandle);
  REAL_GET(cuCtxGetDevice);
  // cuda.h maps these names to their _v2 functions; the first versions (CUDA 3) refuse to push a context that is current
  // in another thread ("invalid context", 201: a hand-off from a third card's stream)
  r_cuCtxPushCurrent = (decltype(r_cuCtxPushCurrent))real_sym("cuCtxPushCurrent_v2");
  r_cuCtxPopCurrent = (decltype(r_cuCtxPopCurrent))real_sym("cuCtxPopCurrent_v2");
  REAL_GET(cuDeviceGetUuid);
  REAL_GET(cuDeviceGetPCIBusId);
  r_primRetain = (CUresult(*)(CUcontext*, CUdevice))real_sym("cuDevicePrimaryCtxRetain");
  r_primRelease = (CUresult(*)(CUdevice))real_sym("cuDevicePrimaryCtxRelease_v2");
  REAL_GET(cuMemAlloc_v2);
  REAL_GET(cuMemFree_v2);
  REAL_GET(cuMemGetAddressRange_v2);
  REAL_GET(cuIpcGetMemHandle);
  REAL_GET(cuIpcOpenMemHandle_v2);
  REAL_GET(cuIpcCloseMemHandle);
  REAL_GET(cuMemAddressReserve);
  REAL_GET(cuMemAddressFree);
  REAL_GET(cuMemGetAllocationGranularity);
  REAL_GET(cuCtxSynchronize);
  REAL_GET(cuDevicePrimaryCtxRetain);
  REAL_GET(cuPointerGetAttribute);
  r_dtod = (CopyFn)real_sym("cuMemcpyDtoD_v2");
  r_dtod_ptds = (CopyFn)real_sym("cuMemcpyDtoD_v2_ptds");
  r_cpy = (CopyFn)real_sym("cuMemcpy");
  r_cpy_ptds = (CopyFn)real_sym("cuMemcpy_ptds");
  r_dtodA = (CopyAsyncFn)real_sym("cuMemcpyDtoDAsync_v2");
  r_dtodA_ptsz = (CopyAsyncFn)real_sym("cuMemcpyDtoDAsync_v2_ptsz");
  r_cpyA = (CopyAsyncFn)real_sym("cuMemcpyAsync");
  r_cpyA_ptsz = (CopyAsyncFn)real_sym("cuMemcpyAsync_ptsz");
  r_peer = (PeerFn)real_sym("cuMemcpyPeer");
  r_peer_ptds = (PeerFn)real_sym("cuMemcpyPeer_ptds");
  r_peerA = (PeerAsyncFn)real_sym("cuMemcpyPeerAsync");
  r_peerA_ptsz = (PeerAsyncFn)real_sym("cuMemcpyPeerAsync_ptsz");
  r_ipcOpenV1 = dlsym(g_real, "cuIpcOpenMemHandle");
  OPT_GET(r_htod, HtoDFn, "cuMemcpyHtoD_v2");
  OPT_GET(r_htod_ptds, HtoDFn, "cuMemcpyHtoD_v2_ptds");
  OPT_GET(r_htodA, HtoDAsyncFn, "cuMemcpyHtoDAsync_v2");
  OPT_GET(r_htodA_ptsz, HtoDAsyncFn, "cuMemcpyHtoDAsync_v2_ptsz");
  OPT_GET(r_dtoh, DtoHFn, "cuMemcpyDtoH_v2");
  OPT_GET(r_dtoh_ptds, DtoHFn, "cuMemcpyDtoH_v2_ptds");
  OPT_GET(r_dtohA, DtoHAsyncFn, "cuMemcpyDtoHAsync_v2");
  OPT_GET(r_dtohA_ptsz, DtoHAsyncFn, "cuMemcpyDtoHAsync_v2_ptsz");
  OPT_GET(r_setd8, SetD8Fn, "cuMemsetD8_v2");
  OPT_GET(r_setd8_ptds, SetD8Fn, "cuMemsetD8_v2_ptds");
  OPT_GET(r_setd16, SetD16Fn, "cuMemsetD16_v2");
  OPT_GET(r_setd16_ptds, SetD16Fn, "cuMemsetD16_v2_ptds");
  OPT_GET(r_setd32, SetD32Fn, "cuMemsetD32_v2");
  OPT_GET(r_setd32_ptds, SetD32Fn, "cuMemsetD32_v2_ptds");
  OPT_GET(r_setd8A, SetD8AsyncFn, "cuMemsetD8Async");
  OPT_GET(r_setd8A_ptsz, SetD8AsyncFn, "cuMemsetD8Async_ptsz");
  OPT_GET(r_setd16A, SetD16AsyncFn, "cuMemsetD16Async");
  OPT_GET(r_setd16A_ptsz, SetD16AsyncFn, "cuMemsetD16Async_ptsz");
  OPT_GET(r_setd32A, SetD32AsyncFn, "cuMemsetD32Async");
  OPT_GET(r_setd32A_ptsz, SetD32AsyncFn, "cuMemsetD32Async_ptsz");
  OPT_GET(r_2d, Copy2DFn, "cuMemcpy2D_v2");
  OPT_GET(r_2d_ptds, Copy2DFn, "cuMemcpy2D_v2_ptds");
  OPT_GET(r_2du, Copy2DFn, "cuMemcpy2DUnaligned_v2");
  OPT_GET(r_2du_ptds, Copy2DFn, "cuMemcpy2DUnaligned_v2_ptds");
  OPT_GET(r_2dA, Copy2DAsyncFn, "cuMemcpy2DAsync_v2");
  OPT_GET(r_2dA_ptsz, Copy2DAsyncFn, "cuMemcpy2DAsync_v2_ptsz");
  OPT_GET(r_3d, Copy3DFn, "cuMemcpy3D_v2");
  OPT_GET(r_3d_ptds, Copy3DFn, "cuMemcpy3D_v2_ptds");
  OPT_GET(r_3dA, Copy3DAsyncFn, "cuMemcpy3DAsync_v2");
  OPT_GET(r_3dA_ptsz, Copy3DAsyncFn, "cuMemcpy3DAsync_v2_ptsz");
  OPT_GET(r_3dp, Copy3DPeerFn, "cuMemcpy3DPeer");
  OPT_GET(r_3dp_ptds, Copy3DPeerFn, "cuMemcpy3DPeer_ptds");
  OPT_GET(r_3dpA, Copy3DPeerAsyncFn, "cuMemcpy3DPeerAsync");
  OPT_GET(r_3dpA_ptsz, Copy3DPeerAsyncFn, "cuMemcpy3DPeerAsync_ptsz");
  OPT_GET(r_batch2, BatchV2Fn, "cuMemcpyBatchAsync_v2");
  OPT_GET(r_batch2_ptsz, BatchV2Fn, "cuMemcpyBatchAsync_v2_ptsz");
  OPT_GET(r_batch1, BatchV1Fn, "cuMemcpyBatchAsync");
  OPT_GET(r_batch1_ptsz, BatchV1Fn, "cuMemcpyBatchAsync_ptsz");
  OPT_GET(r_b3d2, Batch3DV2Fn, "cuMemcpy3DBatchAsync_v2");
  OPT_GET(r_b3d2_ptsz, Batch3DV2Fn, "cuMemcpy3DBatchAsync_v2_ptsz");
  OPT_GET(r_b3d1, Batch3DV1Fn, "cuMemcpy3DBatchAsync");
  OPT_GET(r_b3d1_ptsz, Batch3DV1Fn, "cuMemcpy3DBatchAsync_ptsz");
  r_streamGetCtx = (CUresult(*)(CUstream, CUcontext*))real_sym("cuStreamGetCtx");
  OPT_GET(r_allocA, AllocAsyncFn, "cuMemAllocAsync");
  OPT_GET(r_allocA_ptsz, AllocAsyncFn, "cuMemAllocAsync_ptsz");
  OPT_GET(r_freeA, FreeAsyncFn, "cuMemFreeAsync");
  OPT_GET(r_freeA_ptsz, FreeAsyncFn, "cuMemFreeAsync_ptsz");
  OPT_GET(r_allocP, AllocPoolFn, "cuMemAllocFromPoolAsync");
  OPT_GET(r_allocP_ptsz, AllocPoolFn, "cuMemAllocFromPoolAsync_ptsz");
  OPT_GET(r_poolSetAccess, decltype(r_poolSetAccess), "cuMemPoolSetAccess");
  OPT_GET(r_poolTrimTo, decltype(r_poolTrimTo), "cuMemPoolTrimTo");
  OPT_GET(r_poolGetAccess, decltype(r_poolGetAccess), "cuMemPoolGetAccess");
  OPT_GET(r_devDefaultPool, decltype(r_devDefaultPool), "cuDeviceGetDefaultMemPool");
  OPT_GET(r_devMemPool, decltype(r_devMemPool), "cuDeviceGetMemPool");
  OPT_GET(r_eventQuery, decltype(r_eventQuery), "cuEventQuery");
  OPT_GET(r_eventSync, decltype(r_eventSync), "cuEventSynchronize");
  OPT_GET(r_ptrAttrs, decltype(r_ptrAttrs), "cuPointerGetAttributes");
  r_streamGetDevice = (CUresult(*)(CUstream, CUdevice*))dlsym(g_real, "cuStreamGetDevice");
  r_isCapturing = (CUresult(*)(CUstream, CUstreamCaptureStatus*))real_sym("cuStreamIsCapturing");
  r_streamCreate = (CUresult(*)(CUstream*, unsigned int))real_sym("cuStreamCreate");
  r_streamCreatePrio = (CUresult(*)(CUstream*, unsigned int, int))real_sym("cuStreamCreateWithPriority");
  r_ctxPrioRange = (CUresult(*)(int*, int*))real_sym("cuCtxGetStreamPriorityRange");
#if CUDA_VERSION >= 13000
  r_memcpyBatch = (CUresult(*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t, CUmemcpyAttributes*, size_t*, size_t, CUstream))
      real_sym("cuMemcpyBatchAsync_v2");
#endif
  r_streamSync = (CUresult(*)(CUstream))real_sym("cuStreamSynchronize");
  r_eventCreate = (CUresult(*)(CUevent*, unsigned int))real_sym("cuEventCreate");
  r_eventRecord = (CUresult(*)(CUevent, CUstream))real_sym("cuEventRecord");
  r_eventDestroy = (CUresult(*)(CUevent))real_sym("cuEventDestroy_v2");
  r_streamDestroy = (CUresult(*)(CUstream))real_sym("cuStreamDestroy_v2");
  r_primReset = (CUresult(*)(CUdevice))real_sym("cuDevicePrimaryCtxReset_v2");
  r_primResetV1 = (CUresult(*)(CUdevice))real_sym("cuDevicePrimaryCtxReset");
  r_streamWaitEvent = (CUresult(*)(CUstream, CUevent, unsigned int))real_sym("cuStreamWaitEvent");
  r_getProcV2 = (GetProcV2)real_sym("cuGetProcAddress_v2");
  r_getProcV1 = (GetProcV1)real_sym("cuGetProcAddress");
  // NCCL also asks NVML whether P2P is allowed between two cards; on cards CUDA will not pair NVML says no. With the
  // layer carrying such pairs, NCCL must not veto them: its own switch for that (a user's value wins).
  if (g_mode != 0) setenv("NCCL_IGNORE_DISABLED_P2P", "2", 0);
  dbg("loaded: NVIDIA's libcuda %s, %u functions passed through, mode %d, for %s%s", path, vs_stub_count, g_mode,
      g_for, g_ipc ? ", cudaMalloc / cudaIpc too" : "");
}

// ---------------------------------------------------------------------------------------------------------------
// Which pairs the layer carries

// The option's file is root-only in every nvidia-drm built with VRAMShare's change so far (mode 0400): for any other
// user fopen fails with EACCES, and until 2026-12-15 the layer took that for "off" and carried no pair (found on a
// reader's machine, as a normal user; our test machines run as root). The file exists only in VRAMShare's nvidia-drm,
// so a root-only one counts as on; were the option off there, the first import fails and says so.
bool vramshare_ready() {
  static int ready = -1;
  if (ready < 0) {
    char v = 'N';
    FILE* f = fopen("/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf", "r");
    if (f) {
      if (fread(&v, 1, 1, f) != 1) v = 'N';
      fclose(f);
    } else if (errno == EACCES) {
      v = 'Y';
      dbg("VRAMShare's nvidia-drm option is there, its value root-only: taken as on");
    }
    ready = (v == 'Y' || v == '1');
    if (!ready) dbg("VRAMShare's nvidia-drm option is not on: the layer carries no pair");
  }
  return ready;
}

// The first pair the layer carries: NCCL, with several cards in one process, writes straight into another card's user
// buffer by its address ("P2P/direct"): one address on two cards, which the layer cannot give (an illegal access at
// 4 MiB in the first test, 2026-12-03). NCCL's own switch turns that off (read at connection setup, after NCCL asked
// cuDeviceCanAccessPeer); a user's value wins.
void first_pair() {
  static bool done = false;
  if (done) return;
  done = true;
  setenv("NCCL_P2P_DIRECT_DISABLE", "1", 0);
  dbg("NCCL_P2P_DIRECT_DISABLE=%s (one address on two cards is not available)", getenv("NCCL_P2P_DIRECT_DISABLE"));
}

// Is the caller (a return address in one of the layer's own calls) one the layer's pairs are for? The answer per
// library is kept (a few dozen libraries in a process at most).
bool for_caller(const void* ra) {
  if (!strcmp(g_for, "all")) return true;
  Dl_info i;
  if (!ra || !dladdr(ra, &i) || !i.dli_fname) return false;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  static std::map<const void*, bool> seen;
  auto it = seen.find(i.dli_fbase);
  if (it != seen.end()) return it->second;
  const char* b = strrchr(i.dli_fname, '/');
  bool yes = strstr(b ? b + 1 : i.dli_fname, g_for) != nullptr;
  seen[i.dli_fbase] = yes;
  dbg("calls from %s: %s", i.dli_fname, yes ? "the layer's pairs" : "NVIDIA's answers");
  return yes;
}
#define FOR_CALLER for_caller(__builtin_return_address(0))

// Two cards on two older Intel CPU sockets: under root ports of two Intel I/O hubs of the X58/5520 IOH and the Sandy
// Bridge-EP to Broadwell-EP/EX generations (dual-socket X79 / X99 boards), whose peer traffic between the hubs is slower
// than host memory (VRAMShare across two X99 sockets: writes 0.30 GB/s, reads 0.95, host memory 11.4; VRAMShare issue
// 2). NVIDIA's driver refuses CUDA P2P there for that reason (TNS), with the same root ports and
// test as here (and the NCCL fork's pair check since rc-.4). The default mode carries no such pair; VRAMSHARE_CUDA=2
// (every pair) still does.
struct RootPort { bool known = false; unsigned domain = 0, bus = 0, slot = 0, fn = 0, vendor = 0, device = 0; };
// VRAMSHARE_CUDA_TEST_SYSFS=<dir>: <dir>/<bus id> instead of /sys/bus/pci/devices/<bus id> here (a made-up two-socket
// layout around a machine's real cards, for testing without such a machine), as the NCCL fork's NCCL_VRAMSHARE_TEST_SYSFS.
static RootPort root_port(CUdevice d) {
  RootPort r;
  char bus[32] = {0}, link[PATH_MAX], path[PATH_MAX];
  const char* ts = getenv("VRAMSHARE_CUDA_TEST_SYSFS");
  const std::string devs = ts && *ts ? std::string(ts) + "/" : std::string("/sys/bus/pci/devices/");
  if (r_cuDeviceGetPCIBusId(bus, sizeof bus, d) != CUDA_SUCCESS) return r;
  for (char* q = bus; *q; q++) *q = (char)tolower(*q);
  snprintf(link, sizeof link, "%s%s", devs.c_str(), bus);
  if (!realpath(link, path)) return r;
  char* save = nullptr;
  for (char* t = strtok_r(path, "/", &save); t; t = strtok_r(nullptr, "/", &save)) {
    unsigned a, b, c, f;
    char x;
    if (sscanf(t, "%x:%x:%x.%x%c", &a, &b, &c, &f, &x) != 4) continue;
    if (!strcmp(t, bus)) return r;  // the card on the root bus itself: no root port
    auto hex = [&](const char* name, unsigned* v) {
      char fn[PATH_MAX];
      snprintf(fn, sizeof fn, "%s%s/%s", devs.c_str(), t, name);
      FILE* fp = fopen(fn, "r");
      bool ok = fp && fscanf(fp, "%x", v) == 1;
      if (fp) fclose(fp);
      return ok;
    };
    if (!hex("vendor", &r.vendor) || !hex("device", &r.device)) return r;
    r.domain = a; r.bus = b; r.slot = c; r.fn = f; r.known = true;
    return r;
  }
  return r;
}
static bool intel_ioh_port(const RootPort& r) {
  const unsigned d = r.device;
  return r.known && r.vendor == 0x8086 &&
         ((d >= 0x3408 && d <= 0x3411) || d == 0x3420 || d == 0x3421 || (d >= 0x3c02 && d <= 0x3c0b) ||
          (d >= 0x0e02 && d <= 0x0e0b) || (d >= 0x2f01 && d <= 0x2f0b) || (d >= 0x6f01 && d <= 0x6f0b));
}
static bool across_intel_ioh(CUdevice a, CUdevice b) {
  static std::map<std::pair<int, int>, bool> cache;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  auto key = std::make_pair((int)std::min(a, b), (int)std::max(a, b));
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  RootPort ra = root_port(a), rb = root_port(b);
  bool across = intel_ioh_port(ra) && intel_ioh_port(rb) && (ra.domain != rb.domain || ra.bus != rb.bus);
  cache[key] = across;
  if (across)
    dbg("cards %d and %d sit on two Intel CPU sockets (root ports [8086:%04x] on bus %02x, [8086:%04x] on bus %02x): "
        "slower than host memory between them, the layer leaves the pair to NVIDIA (VRAMSHARE_CUDA=2 takes it)",
        (int)a, (int)b, ra.device, ra.bus, rb.device, rb.bus);
  return across;
}

// Two cards on two root ports of an Intel client CPU (Core, and the Xeon E3, E and W-1x00 on the same dies, Sandy Bridge
// on): such a CPU passes writes between its root ports but not reads (NVIDIA/open-gpu-kernel-modules#1253). On a Core
// i9-10900KF with an RTX 3060 and an RTX 3090 on its root ports 00:01.0 and 00:01.1 (2026-12-15) VRAMShare's writes
// across were right at 6.58 GB/s both ways, and every word read across was wrong, with no kernel line. The CPU list is
// the P2P guide's patched driver's (_p2pIsIntelClientCpu), the NCCL fork's and which-setup.py's. Cards below one PCIe
// switch share a root port and read fine. On a write-only pair the layer never pulls (the source card pushes each copy),
// keeps NCCL off P2P reads (NCCL_P2P_READ_ENABLE=0: NCCL's P2P transport only writes over PCIe otherwise), and opens a
// cudaIpc buffer of one card on the other only for NCCL: anyone else's kernel would read through it (vLLM's own
// all-reduce does), so they get NVIDIA's answer without P2P. VRAMSHARE_CUDA_WRITE_ONLY=1 treats every pair so (for
// tests on a machine that reads), 0 never.
static const std::string& intel_client_cpu() {
  static const std::string s = [] {
    static const int models[] = {0x2a, 0x3a, 0x3c, 0x45, 0x46, 0x3d, 0x47, 0x4e, 0x5e, 0x8e, 0x9e, 0xa5,
                                 0xa6, 0x66, 0x7d, 0x7e, 0xa7, 0x8c, 0x8d, 0x8a, 0x97, 0x9a, 0xb7, 0xba,
                                 0xbf, 0xd7, 0xac, 0xaa, 0xc5, 0xc6, 0xb5, 0xbd, 0xcc, 0xd5};
    FILE* fp = fopen("/proc/cpuinfo", "r");
    if (!fp) return std::string();
    char line[512], vendor[64] = "";
    int family = -1, model = -1;
    while (fgets(line, sizeof line, fp)) {
      if (line[0] == '\n') break;  // the first processor's block only
      char* colon = strchr(line, ':');
      if (!colon) continue;
      char* end = colon;
      while (end > line && isspace((unsigned char)end[-1])) end--;
      *end = 0;
      char* v = colon + 1;
      while (isspace((unsigned char)*v)) v++;
      v[strcspn(v, "\n")] = 0;
      if (!strcmp(line, "vendor_id")) snprintf(vendor, sizeof vendor, "%s", v);
      else if (!strcmp(line, "cpu family")) family = atoi(v);
      else if (!strcmp(line, "model")) model = atoi(v);
    }
    fclose(fp);
    bool client = false;
    if (family == 18) client = model == 0x01 || model == 0x03;  // Nova Lake, Nova Lake-L
    else if (family == 6) for (int m : models) client = client || m == model;
    char buf[64] = "";
    if (!strcmp(vendor, "GenuineIntel") && client) snprintf(buf, sizeof buf, "family %d, model 0x%02x", family, model);
    return std::string(buf);
  }();
  return s;
}
static bool write_only_pair(CUdevice a, CUdevice b) {
  if (a == b) return false;
  const char* e = getenv("VRAMSHARE_CUDA_WRITE_ONLY");
  if (e && *e && strcmp(e, "auto")) return atoi(e) != 0;
  if (intel_client_cpu().empty()) return false;
  static std::map<std::pair<int, int>, bool> cache;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  auto key = std::make_pair((int)std::min(a, b), (int)std::max(a, b));
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  RootPort ra = root_port(a), rb = root_port(b);
  bool wo = ra.known && rb.known && ra.vendor == 0x8086 && rb.vendor == 0x8086 &&
            (ra.domain != rb.domain || ra.bus != rb.bus || ra.slot != rb.slot || ra.fn != rb.fn);
  cache[key] = wo;
  if (wo)
    dbg("cards %d and %d sit on two root ports of an Intel client CPU (%s; %02x:%02x.%x and %02x:%02x.%x), which pass "
        "writes between them but not reads: the layer only pushes there, NCCL_P2P_READ_ENABLE=0, and only NCCL opens "
        "the other card's cudaIpc buffers", (int)a, (int)b, intel_client_cpu().c_str(), ra.bus, ra.slot, ra.fn, rb.bus,
        rb.slot, rb.fn);
  return wo;
}
// The first write-only pair the layer carries: NCCL's P2P transport reads the other card's memory when told to
// (NCCL_P2P_READ_ENABLE=1, or NVLink); on these cards every word would be wrong, without an error. Set over a user's
// value, with a line on the error output when one is overridden.
static void write_only_first() {
  static bool done = false;
  if (done) return;
  done = true;
  const char* old = getenv("NCCL_P2P_READ_ENABLE");
  if (old && strcmp(old, "0"))
    fprintf(stderr, "[vscuda] NCCL_P2P_READ_ENABLE=%s overridden to 0: this CPU does not pass reads between its root "
            "ports (an Intel client CPU, %s), and NCCL would read wrong data\n", old, intel_client_cpu().c_str());
  setenv("NCCL_P2P_READ_ENABLE", "0", 1);
}

std::string render_node(CUdevice cudev);
// Can this process reach card `d` through its render node (VRAMShare's import goes through it)? Without it every import
// fails at NCCL's connection setup, after the layer told NCCL the pair works: NCCL stopped with an error where it
// would have used shared memory (queue 375 d). The usual cause: the user is not in the render group. Asked once per
// card, without a CUDA context; one line on the error output.
static bool render_ok(CUdevice d) {
  static std::map<int, bool> cache;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  auto it = cache.find(d);
  if (it != cache.end()) return it->second;
  const std::string node = render_node(d);
  int fd = node.empty() ? -1 : open(node.c_str(), O_RDWR | O_CLOEXEC);
  const int err = errno;
  if (fd >= 0) close(fd);
  cache[d] = fd >= 0;
  if (fd < 0) {
    if (node.empty())
      fprintf(stderr, "[vscuda] card %d has no render node (is nvidia-drm loaded?): the layer carries no pair with it\n", (int)d);
    else
      fprintf(stderr, "[vscuda] card %d's render node %s cannot be opened (%s): the layer carries no pair with it%s\n",
              (int)d, node.c_str(), strerror(err),
              err == EACCES ? "; join the render group (sudo usermod -aG render $USER, then log in again)" : "");
  }
  return fd >= 0;
}

bool via_layer(CUdevice a, CUdevice b) {
  if (g_mode == 0 || a == b || !vramshare_ready()) return false;
  int can = 0;
  if (g_mode < 2 && (r_cuDeviceCanAccessPeer(&can, a, b) != CUDA_SUCCESS || can != 0)) return false;
  if (g_mode < 2 && across_intel_ioh(a, b)) return false;
  if (!render_ok(a) || !render_ok(b)) return false;
  first_pair();
  if (write_only_pair(a, b)) write_only_first();
  return true;
}

int device_count_hint() {
  static int n = -1;
  if (n < 0) {
    CUresult (*cnt)(int*) = (CUresult(*)(int*))dlsym(g_real, "cuDeviceGetCount");
    if (!cnt || cnt(&n) != CUDA_SUCCESS) n = 0;
  }
  return n;
}

// Does any pair involving `dev` go through the layer (then its shareable allocations must be Vulkan memory)?
bool dev_needs_layer(CUdevice dev) {
  if (g_mode == 0 || !vramshare_ready()) return false;
  if (g_mode >= 2) return true;
  int n = device_count_hint();
  for (int p = 0; p < n; p++)
    if (p != dev && via_layer(dev, p)) return true;
  return false;
}

// With stage 2, a pair with a card whose cudaMalloc memory the layer backs: no peer access for callers other than NCCL.
bool s2_pair(CUdevice a, CUdevice b) {
  return g_ipc && a != b && (dev_needs_layer(a) || dev_needs_layer(b));
}

CUdevice current_device() {
  CUdevice d = -1;
  if (r_cuCtxGetDevice(&d) != CUDA_SUCCESS) return -1;
  return d;
}

// Every import into CUDA runs with the owning card's context current: an RM object of one card imported by another
// card's CUDA fails and wedges NVIDIA's closed 580 (a kernel thread spinning on the RM lock until a reboot). When the calling thread's context is another card's (or none), the card's
// primary context is pushed for the call.
struct OnDevice {
  CUdevice dev;
  CUcontext pushed = nullptr;
  bool ok = true;
  explicit OnDevice(CUdevice d) : dev(d) {
    if (current_device() == d) return;
    CUcontext c = nullptr;
    CUresult r = r_primRetain && r_primRelease ? r_primRetain(&c, d) : CUDA_ERROR_NOT_FOUND;
    if (r != CUDA_SUCCESS) { dbg("card %d's primary context: %d", (int)d, (int)r); ok = false; return; }
    if ((r = r_cuCtxPushCurrent(c)) != CUDA_SUCCESS) { dbg("push of card %d's context: %d", (int)d, (int)r); r_primRelease(d); ok = false; return; }
    pushed = c;
    dbg("card %d's context pushed (the thread's was another card's or none)", (int)d);
  }
  ~OnDevice() {
    if (!pushed) return;
    CUcontext x;
    r_cuCtxPopCurrent(&x);
    r_primRelease(dev);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// Vulkan: one device per card, exportable video memory

struct VkCard {
  bool tried = false, ok = false;
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  PFN_vkGetMemoryFdKHR getFd = nullptr;
  VkPhysicalDeviceMemoryProperties mp{};
};
std::map<int, VkCard> g_cards;
VkInstance g_inst = VK_NULL_HANDLE;

// Descriptors opened while the layer starts Vulkan get close-on-exec: Vulkan's loader starts every installed driver, not
// only NVIDIA's, and Mesa's software driver (lavapipe) opens /dev/udmabuf and a memfd ("lp_dma_buf") without it, which
// every program this process started then inherited (tests/forkfd.cu).
struct CloexecNew {
  std::vector<int> before;
  static std::vector<int> fds() {
    std::vector<int> v;
    DIR* d = opendir("/proc/self/fd");
    for (dirent* e; d && (e = readdir(d));)
      if (e->d_name[0] != '.') v.push_back(atoi(e->d_name));
    if (d) closedir(d);
    std::sort(v.begin(), v.end());
    return v;
  }
  CloexecNew() : before(fds()) {}
  ~CloexecNew() {
    for (int fd : fds()) {
      if (std::binary_search(before.begin(), before.end(), fd)) continue;
      int fl = fcntl(fd, F_GETFD);
      if (fl >= 0 && !(fl & FD_CLOEXEC) && fcntl(fd, F_SETFD, fl | FD_CLOEXEC) == 0) dbg("Vulkan start-up: descriptor %d made close-on-exec", fd);
    }
  }
};

VkInstance vk_instance() {
  if (g_inst) return g_inst;
  CloexecNew cx;
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.pApplicationName = "vramshare-cuda";
  ai.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &ai;
  if (vkCreateInstance(&ci, nullptr, &g_inst) != VK_SUCCESS) g_inst = VK_NULL_HANDLE;
  uint32_t n = 0;
  if (g_inst) vkEnumeratePhysicalDevices(g_inst, &n, nullptr);  // the drivers open their devices here
  return g_inst;
}

VkCard* vk_card(CUdevice cudev) {
  VkCard& c = g_cards[cudev];
  if (c.tried) return c.ok ? &c : nullptr;
  c.tried = true;
  c.inst = vk_instance();
  if (!c.inst) { dbg("Vulkan: no instance"); return nullptr; }
  CUuuid u;
  if (r_cuDeviceGetUuid(&u, cudev) != CUDA_SUCCESS) return nullptr;
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(c.inst, &n, nullptr);
  std::vector<VkPhysicalDevice> all(n);
  vkEnumeratePhysicalDevices(c.inst, &n, all.data());
  for (auto pd : all) {
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &id;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    if (memcmp(id.deviceUUID, u.bytes, 16) == 0) c.pd = pd;
  }
  if (!c.pd) { dbg("Vulkan: no device with CUDA device %d's UUID", (int)cudev); return nullptr; }
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nq, nullptr);
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = 0;
  qi.queueCount = 1;
  qi.pQueuePriorities = &prio;
  const char* ext[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME};
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  di.enabledExtensionCount = 2;
  di.ppEnabledExtensionNames = ext;
  CloexecNew cx;
  if (vkCreateDevice(c.pd, &di, nullptr, &c.dev) != VK_SUCCESS) { dbg("Vulkan: vkCreateDevice failed on CUDA device %d", (int)cudev); return nullptr; }
  c.getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(c.dev, "vkGetMemoryFdKHR");
  vkGetPhysicalDeviceMemoryProperties(c.pd, &c.mp);
  c.ok = c.getFd != nullptr;
  VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
  VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  pp.pNext = &m3;
  vkGetPhysicalDeviceProperties2(c.pd, &pp);
  dbg("Vulkan device for CUDA device %d: %s (at most %u allocations of at most %llu MiB each)", (int)cudev,
      c.ok ? "ready" : "no vkGetMemoryFdKHR", pp.properties.limits.maxMemoryAllocationCount,
      (unsigned long long)(m3.maxMemoryAllocationSize >> 20));
  return c.ok ? &c : nullptr;
}

struct VkAlloc {
  VkCard* card = nullptr;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
};

// `size` bytes of video memory on `cudev`, exportable as a dma-buf and an opaque fd; *opaque and *dmabuf the caller's
// (dmabuf may be null: one can be had later from vk_fd).
bool vk_alloc(CUdevice cudev, size_t size, VkAlloc& out, int* opaque, int* dmabuf) {
  out = VkAlloc{};
  int dmabufNone = -1;
  if (!dmabuf) dmabuf = &dmabufNone;
  *opaque = *dmabuf = -1;
  VkCard* c = vk_card(cudev);
  if (!c) return false;
  const VkExternalMemoryHandleTypeFlags types =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  eb.handleTypes = types;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.pNext = &eb;
  bi.size = size;
  bi.usage = g_vk_usage ? g_vk_usage
                       : VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vkCreateBuffer(c->dev, &bi, nullptr, &out.buf) != VK_SUCCESS) return false;
  VkMemoryDedicatedRequirements dr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
  VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
  req2.pNext = &dr;
  VkBufferMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
  ri.buffer = out.buf;
  vkGetBufferMemoryRequirements2(c->dev, &ri, &req2);
  // device-local types in order: the preferred kind (CPU-visible or not) first, then the other
  std::vector<uint32_t> order;
  for (int pass = 0; pass < 2; pass++)
    for (uint32_t i = 0; i < c->mp.memoryTypeCount; i++) {
      VkMemoryPropertyFlags f = c->mp.memoryTypes[i].propertyFlags;
      if (!(req2.memoryRequirements.memoryTypeBits & (1u << i)) || !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
      if ((!!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == g_vk_hostvisible) == (pass == 0)) order.push_back(i);
    }
  if (order.empty()) { vkDestroyBuffer(c->dev, out.buf, nullptr); return false; }
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.buffer = out.buf;
  VkExportMemoryAllocateInfo ex{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  ex.handleTypes = types;
  const bool dedicated = g_vk_dedicated < 0 ? (bool)dr.requiresDedicatedAllocation : g_vk_dedicated == 1;
  ex.pNext = dedicated ? &ded : nullptr;
  static bool told = false;
  if (!told) {
    told = true;
    dbg("Vulkan: exportable buffer on CUDA device %d: dedicated allocation required %d, preferred %d; allocating %s, "
        "usage 0x%x, memory types 0x%x", (int)cudev, (int)dr.requiresDedicatedAllocation,
        (int)dr.prefersDedicatedAllocation, dedicated ? "dedicated" : "not dedicated", (unsigned)bi.usage,
        req2.memoryRequirements.memoryTypeBits);
  }
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &ex;
  mai.allocationSize = req2.memoryRequirements.size;
  bool got = false;
  for (size_t k = 0; k < order.size() && !got; k++) {
    mai.memoryTypeIndex = order[k];
    got = vkAllocateMemory(c->dev, &mai, nullptr, &out.mem) == VK_SUCCESS;
    if (got && k > 0)
      dbg("Vulkan: %llu bytes on CUDA device %d from memory type %u (the preferred kind was full)",
          (unsigned long long)mai.allocationSize, (int)cudev, order[k]);
  }
  if (!got) { vkDestroyBuffer(c->dev, out.buf, nullptr); return false; }
  vkBindBufferMemory(c->dev, out.buf, out.mem, 0);
  out.card = c;
  out.size = mai.allocationSize;
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = out.mem;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  if (c->getFd(c->dev, &gi, opaque) != VK_SUCCESS) *opaque = -1;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  if (dmabuf != &dmabufNone && c->getFd(c->dev, &gi, dmabuf) != VK_SUCCESS) *dmabuf = -1;
  if (*opaque < 0 || (dmabuf != &dmabufNone && *dmabuf < 0)) {
    if (*opaque >= 0) close(*opaque);
    if (*dmabuf >= 0) close(*dmabuf);
    vkFreeMemory(c->dev, out.mem, nullptr);
    vkDestroyBuffer(c->dev, out.buf, nullptr);
    out = VkAlloc{};
    return false;
  }
  return true;
}

// A new fd of an allocation (the caller's): VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT or _OPAQUE_FD_BIT.
int vk_fd(const VkAlloc& a, VkExternalMemoryHandleTypeFlagBits type) {
  if (!a.card) return -1;
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = a.mem;
  gi.handleType = type;
  int fd = -1;
  if (a.card->getFd(a.card->dev, &gi, &fd) != VK_SUCCESS) return -1;
  return fd;
}

void vk_free(VkAlloc& a) {
  if (!a.card) return;
  vkFreeMemory(a.card->dev, a.mem, nullptr);
  vkDestroyBuffer(a.card->dev, a.buf, nullptr);
  a = VkAlloc{};
}

// ---------------------------------------------------------------------------------------------------------------
// VRAMShare's import: another card's dma-buf on `cudev`'s render node, out as an RM object CUDA's VMM imports

struct PrimeHandle { uint32_t handle, flags; int32_t fd; };
struct GemClose { uint32_t handle, pad; };
struct ExportDmabufMemory { uint32_t handle, pad; uint64_t nvkms_params_ptr, nvkms_params_size; };
struct NvKmsExportMemory { int memFd; };
#define VS_IOCTL_PRIME_FD_TO_HANDLE _IOWR('d', 0x2e, PrimeHandle)
#define VS_IOCTL_GEM_CLOSE _IOW('d', 0x09, GemClose)
#define VS_IOCTL_NV_EXPORT_DMABUF_MEMORY _IOWR('d', 0x40 + 0x0d, ExportDmabufMemory)

std::string render_node(CUdevice cudev) {
  static std::map<int, std::string> cache;
  auto it = cache.find(cudev);
  if (it != cache.end()) return it->second;
  char bus[32] = {0};
  std::string found;
  if (r_cuDeviceGetPCIBusId(bus, sizeof bus, cudev) == CUDA_SUCCESS) {
    for (char* p = bus; *p; p++) *p = (char)tolower(*p);
    if (DIR* d = opendir("/sys/class/drm")) {
      while (dirent* e = readdir(d)) {
        if (strncmp(e->d_name, "renderD", 7)) continue;
        char link[PATH_MAX], real[PATH_MAX];
        snprintf(link, sizeof link, "/sys/class/drm/%s/device", e->d_name);
        if (!realpath(link, real)) continue;
        const char* base = strrchr(real, '/');
        if (base && !strcmp(base + 1, bus)) found = std::string("/dev/dri/") + e->d_name;
      }
      closedir(d);
    }
  }
  cache[cudev] = found;
  return found;
}

struct PeerImport {
  int renderFd = -1;
  uint32_t gem = 0;
};

// Imports `dmabuf` for `cudev`: *h is a CUDA VMM handle to it; *pi keeps the render fd and the GEM handle.
CUresult vs_import(int dmabuf, CUdevice cudev, CUmemGenericAllocationHandle* h, PeerImport* pi) {
  *pi = PeerImport{};
  std::string node = render_node(cudev);
  if (node.empty()) { dbg("no render node for CUDA device %d", (int)cudev); return CUDA_ERROR_NOT_SUPPORTED; }
  pi->renderFd = open(node.c_str(), O_RDWR | O_CLOEXEC);
  if (pi->renderFd < 0) { dbg("open %s failed", node.c_str()); return CUDA_ERROR_NOT_SUPPORTED; }
  PrimeHandle ph{0, 0, dmabuf};
  if (ioctl(pi->renderFd, VS_IOCTL_PRIME_FD_TO_HANDLE, &ph) < 0) {
    dbg("PRIME_FD_TO_HANDLE on %s failed (VRAMShare's nvidia-drm?)", node.c_str());
    close(pi->renderFd); *pi = PeerImport{};
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  pi->gem = ph.handle;
  int xfd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
  NvKmsExportMemory kp{xfd};
  ExportDmabufMemory ep{ph.handle, 0, (uint64_t)(uintptr_t)&kp, sizeof kp};
  CUresult r = CUDA_ERROR_NOT_SUPPORTED;
  if (xfd < 0) dbg("open /dev/nvidiactl failed (%d)", errno);
  else if (ioctl(pi->renderFd, VS_IOCTL_NV_EXPORT_DMABUF_MEMORY, &ep) != 0)
    dbg("NV_EXPORT_DMABUF_MEMORY on %s failed (%d)", node.c_str(), errno);
  else {
    OnDevice on(cudev);  // the object is cudev's (made on its render node): only cudev's CUDA may import it
    if (on.ok) r = r_cuMemImportFromShareableHandle(h, (void*)(uintptr_t)xfd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    if (r != CUDA_SUCCESS)
      dbg("import of a dma-buf for card %d: %s%d (the thread's card %d)", (int)cudev, on.ok ? "CUDA's import " : "no context, ",
          (int)r, (int)current_device());
  }
  if (xfd >= 0) close(xfd);
  if (r != CUDA_SUCCESS) {
    GemClose gc{pi->gem, 0};
    ioctl(pi->renderFd, VS_IOCTL_GEM_CLOSE, &gc);
    close(pi->renderFd);
    *pi = PeerImport{};
  }
  return r;
}

void vs_import_release(PeerImport& pi) {
  if (pi.renderFd < 0) return;
  GemClose gc{pi.gem, 0};
  ioctl(pi.renderFd, VS_IOCTL_GEM_CLOSE, &gc);
  close(pi.renderFd);
  pi = PeerImport{};
}

bool is_dmabuf(int fd) {
  char p[64], l[256];
  snprintf(p, sizeof p, "/proc/self/fd/%d", fd);
  ssize_t n = readlink(p, l, sizeof l - 1);
  if (n <= 0) return false;
  l[n] = 0;
  return !strncmp(l, "/dmabuf:", 8) || !strncmp(l, "anon_inode:dmabuf", 17);
}

// ---------------------------------------------------------------------------------------------------------------
// Bookkeeping

struct Entry {
  int kind = 0;        // 1: a card's own Vulkan-backed allocation; 2: VRAMShare import of another card's
  CUdevice dev = -1;   // owner (1) or importer (2)
  size_t size = 0;
  int refs = 0;        // CUDA handle references (create / import / retain minus release)
  int maps = 0;        // mappings of this handle
  VkAlloc vk;          // kind 1
  int dmabuf = -1;     // kind 1
  PeerImport imp;      // kind 2
};
std::map<CUmemGenericAllocationHandle, Entry> g_ent;

struct Mapping {
  size_t size = 0;
  CUmemGenericAllocationHandle h = 0;  // the handle mapped now (after a remap: the import's)
  CUmemGenericAllocationHandle orig = 0;  // the handle the program mapped, when remapped
};
std::map<CUdeviceptr, Mapping> g_maps;

void maybe_free(CUmemGenericAllocationHandle h) {
  auto it = g_ent.find(h);
  if (it == g_ent.end() || it->second.refs > 0 || it->second.maps > 0) return;
  Entry& e = it->second;
  if (e.kind == 1) {
    if (e.dmabuf >= 0) close(e.dmabuf);
    vk_free(e.vk);
    dbg("freed card %d's allocation 0x%llx (%zu bytes)", (int)e.dev, (unsigned long long)h, e.size);
  } else {
    vs_import_release(e.imp);
    dbg("released card %d's import 0x%llx", (int)e.dev, (unsigned long long)h);
  }
  g_ent.erase(it);
}

// Remaps the mapping at `va` (a card's own allocation) to a VRAMShare import on card `w`.
CUresult remap_for(CUdeviceptr va, Mapping& m, CUdevice w) {
  auto it = g_ent.find(m.h);
  if (it == g_ent.end() || it->second.kind != 1) return CUDA_SUCCESS;
  Entry& own = it->second;
  CUmemGenericAllocationHandle hw = 0;
  PeerImport pi;
  int db = own.dmabuf >= 0 ? own.dmabuf : vk_fd(own.vk, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
  CUresult r = vs_import(db, w, &hw, &pi);
  if (db != own.dmabuf && db >= 0) close(db);
  if (r != CUDA_SUCCESS) return r;
  r = r_cuMemUnmap(va, m.size);
  if (r == CUDA_SUCCESS) r = r_cuMemMap(va, m.size, 0, hw, 0);
  if (r != CUDA_SUCCESS) {
    dbg("remap of 0x%llx for card %d failed (%d)", (unsigned long long)va, (int)w, (int)r);
    r_cuMemRelease(hw);
    vs_import_release(pi);
    return r;
  }
  Entry& e = g_ent[hw];
  e.kind = 2; e.dev = w; e.size = m.size; e.refs = 1; e.maps = 1; e.imp = pi;  // the layer's own reference
  own.maps--;
  m.orig = m.h;
  m.h = hw;
  dbg("remapped 0x%llx (+%zu, card %d's allocation) for card %d through VRAMShare", (unsigned long long)va, m.size,
      (int)own.dev, (int)w);
  maybe_free(m.orig);
  return CUDA_SUCCESS;
}

// The card whose video memory is mapped at `ptr` (-1: host memory, an import, or nothing mapped there).
CUdevice owner_of(CUdeviceptr ptr) {
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = g_maps.find(ptr);
    if (it != g_maps.end()) {
      auto e = g_ent.find(it->second.h);
      if (e != g_ent.end()) return e->second.kind == 1 ? e->second.dev : -1;
    }
  }
  CUmemGenericAllocationHandle h = 0;
  if (r_cuMemRetainAllocationHandle(&h, (void*)ptr) != CUDA_SUCCESS) return -1;
  CUmemAllocationProp p;
  memset(&p, 0, sizeof p);
  CUresult r = r_cuMemGetAllocationPropertiesFromHandle(&p, h);
  r_cuMemRelease(h);
  return r == CUDA_SUCCESS && p.location.type == CU_MEM_LOCATION_TYPE_DEVICE ? p.location.id : -1;
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 2: cudaMalloc memory as Vulkan memory; cudaIpc handles carried by the layer

// A piece of an address range: a handle mapped at an offset.
struct Span {
  size_t off = 0, size = 0;
  CUmemGenericAllocationHandle h = 0;
};
const size_t kMaxPieces = 120;  // fds per IPC answer: two per piece, under SCM_MAX_FD (253)

struct Malloc {
  CUdevice dev = -1;
  size_t size = 0, asize = 0;  // asked for; mapped (rounded up to the granularity)
  CUmemGenericAllocationHandle h = 0;  // the first piece's
  uint64_t id = 0;
  uint64_t secret = 0;   // in its cudaIpc handles: the fd server answers only a request that carries it
  uint64_t granted = 0;  // cards with access (bit per device): its own
  std::vector<Span> pieces;  // one Vulkan allocation each, back to back
};
std::map<CUdeviceptr, Malloc> g_malloc;  // by base address
std::map<uint64_t, CUdeviceptr> g_malloc_id;
uint64_t g_next_id = 1;

struct IpcOpen {
  pid_t pid = 0;
  uint64_t tag = 0;
  uint64_t id = 0;
  CUdevice dev = -1;
  size_t asize = 0;
  int refs = 0;
  std::vector<Span> spans;         // the pieces, imported
  std::vector<PeerImport> imps;    // another card's memory (else the same card's, through its opaque fd: unused)
  uint64_t granted = 0;
};
std::map<CUdeviceptr, IpcOpen> g_ipc_open;

// The layer's handle inside CUipcMemHandle's 64 bytes.
// The exporting process is named by its pid and a random tag: in containers with their own pid namespaces but one network
// namespace (docker --network host) two processes can have the same pid and share the abstract socket namespace; with
// the pid alone the second one's fd server could not start ("OS call failed"),
// and an importer could take another container's process for its own or reach the wrong one.
// The socket's name is no secret (any process in the network namespace reads it in /proc/net/unix, and the ids count
// up), so the handle also carries the allocation's random secret, which only the owner and those it gave the handle to
// know: without it the fd server answers nothing (queue 375 e: any process of the same user, a container on the host's
// network included, could fetch every shared allocation). "VRAMSHR4": the handle and the request with the secret.
struct IpcHandle {
  char magic[8];  // "VRAMSHR4"
  uint32_t pid, pad;
  uint64_t id, asize;
  uint8_t uuid[16];  // the owner card
  uint64_t tag;      // the exporting process's fd server
  uint64_t secret;   // the allocation's (Malloc::secret)
};
static_assert(sizeof(IpcHandle) <= CU_IPC_HANDLE_SIZE, "IpcHandle");
const char kIpcMagic[8] = {'V', 'R', 'A', 'M', 'S', 'H', 'R', '4'};
uint64_t random64() {
  uint64_t x = 0;
  for (int i = 0; i < 4 && !x; i++)
    if (getrandom(&x, sizeof x, 0) != (ssize_t)sizeof x) x = 0;
  if (!x) {
    FILE* f = fopen("/dev/urandom", "rb");
    if (f) {
      if (fread(&x, sizeof x, 1, f) != 1) x = 0;
      fclose(f);
    }
  }
  if (!x) {  // no source of randomness at all: the clock, the pid and an address (better than none)
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    x = ((uint64_t)t.tv_nsec << 32) ^ (uint64_t)t.tv_sec ^ ((uint64_t)getpid() << 48) ^ (uint64_t)(uintptr_t)&t;
    if (!x) x = 1;
  }
  return x;
}

size_t granularity(CUdevice dev) {
  static std::map<int, size_t> cache;
  auto it = cache.find(dev);
  if (it != cache.end()) return it->second;
  CUmemAllocationProp p;
  memset(&p, 0, sizeof p);
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = dev;
  size_t g = 0;
  if (r_cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !g) g = 2u << 20;
  cache[dev] = g;
  return g;
}

// Pieces mapped back to back at a new address of `total` bytes, read / write for `dev`.
CUresult map_spans(const std::vector<Span>& sp, size_t total, CUdevice dev, CUdeviceptr* va) {
  CUresult r = r_cuMemAddressReserve(va, total, granularity(dev), 0, 0);
  if (r != CUDA_SUCCESS) return r;
  size_t k = 0;
  for (; k < sp.size(); k++)
    if ((r = r_cuMemMap(*va + sp[k].off, sp[k].size, 0, sp[k].h, 0)) != CUDA_SUCCESS) break;
  if (r == CUDA_SUCCESS) {
    CUmemAccessDesc ad;
    memset(&ad, 0, sizeof ad);
    ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad.location.id = dev;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = r_cuMemSetAccess(*va, total, &ad, 1);
  }
  if (r != CUDA_SUCCESS) {
    for (size_t j = 0; j < k; j++) r_cuMemUnmap(*va + sp[j].off, sp[j].size);
    r_cuMemAddressFree(*va, total);
    *va = 0;
  }
  return r;
}
void unmap_spans(CUdeviceptr va, const std::vector<Span>& sp, size_t total) {
  for (const Span& x : sp) r_cuMemUnmap(va + x.off, x.size);
  r_cuMemAddressFree(va, total);
}

// The allocation (base, record) that contains `p`, in g_malloc.
std::map<CUdeviceptr, Malloc>::iterator malloc_at(CUdeviceptr p) {
  auto it = g_malloc.upper_bound(p);
  if (it == g_malloc.begin()) return g_malloc.end();
  --it;
  return p < it->first + it->second.size ? it : g_malloc.end();
}

// Is `p` in the layer's stage 2 memory (an allocation or an opened handle)? Its card and the cards with access.
bool layer_mem(CUdeviceptr p, CUdevice* dev, uint64_t* granted) {
  auto it = malloc_at(p);
  if (it != g_malloc.end()) { *dev = it->second.dev; *granted = it->second.granted; return true; }
  auto o = g_ipc_open.upper_bound(p);
  if (o != g_ipc_open.begin() && p < (--o)->first + o->second.asize) { *dev = o->second.dev; *granted = o->second.granted; return true; }
  return false;
}

int ptr_device(CUdeviceptr p) {
  unsigned int t = 0;
  int ord = -1;
  if (r_cuPointerGetAttribute(&t, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p) != CUDA_SUCCESS || t != CU_MEMORYTYPE_DEVICE) return -1;
  if (r_cuPointerGetAttribute(&ord, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, p) != CUDA_SUCCESS) return -1;
  return ord;
}

std::map<int, CUcontext> g_primary;  // forgotten when the card is reset (release_card)
CUcontext primary_ctx(CUdevice dev) {
  auto it = g_primary.find(dev);
  if (it != g_primary.end()) return it->second;
  CUcontext c = nullptr;
  if (r_cuDevicePrimaryCtxRetain(&c, dev) != CUDA_SUCCESS) c = nullptr;  // kept for the process's life
  g_primary[dev] = c;
  return c;
}

// NVIDIA's own pool memory (cudaMallocAsync from an explicit pool, or with the layer's pool off) between two cards: CUDA
// refuses a plain copy unless the pool gave the other card access (without the layer too), while its
// peer copy works (staged). One cuPointerGetAttributes per pointer.
bool pool_needs_peer(CUdeviceptr dst, CUdeviceptr src, CUcontext* dc, CUcontext* sc) {
  if (!r_ptrAttrs || !r_poolGetAccess) return false;
  CUpointer_attribute at[3] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                               CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE};
  unsigned int td = 0, ts = 0;
  int od = -1, os = -1;
  CUmemoryPool pd = nullptr, ps = nullptr;
  void* vd[3] = {&td, &od, &pd};
  void* vs[3] = {&ts, &os, &ps};
  if (r_ptrAttrs(3, at, vd, dst) != CUDA_SUCCESS || td != CU_MEMORYTYPE_DEVICE) return false;
  if (r_ptrAttrs(3, at, vs, src) != CUDA_SUCCESS || ts != CU_MEMORYTYPE_DEVICE) return false;
  if (od < 0 || os < 0 || od == os || (!pd && !ps)) return false;
  auto access = [&](CUmemoryPool p, int other) {
    CUmemAccess_flags f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    CUmemLocation l;
    memset(&l, 0, sizeof l);
    l.type = CU_MEM_LOCATION_TYPE_DEVICE;
    l.id = other;
    return r_poolGetAccess(&f, p, &l) == CUDA_SUCCESS && f == CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  };
  if ((!pd || access(pd, os)) && (!ps || access(ps, od))) return false;  // the pools let the copy go straight
  *dc = primary_ctx(od);
  *sc = primary_ctx(os);
  return *dc && *sc;
}

// A copy between two cards where one side is the layer's memory and the other card has no access to it: CUDA refuses it
// as a plain copy ("invalid argument"); cuMemcpyPeer does it (staged by the driver). Fills the two cards' contexts.
bool needs_peer_copy(CUdeviceptr dst, CUdeviceptr src, CUcontext* dc, CUcontext* sc) {
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  CUdevice ld = -1, ls = -1;
  uint64_t gd = 0, gs = 0;
  const bool dl = layer_mem(dst, &ld, &gd), sl = layer_mem(src, &ls, &gs);
  if (!dl && !sl) return pool_needs_peer(dst, src, dc, sc);
  if (!dl) ld = ptr_device(dst);
  if (!sl) ls = ptr_device(src);
  if (ld < 0 || ls < 0 || ld == ls) return false;
  if ((!sl || (gs >> ld & 1)) && (!dl || (gd >> ls & 1))) return false;
  *dc = primary_ctx(ld);
  *sc = primary_ctx(ls);
  static std::map<std::pair<int, int>, bool> told;
  if (!told[{ls, ld}]) {
    told[{ls, ld}] = true;
    dbg("copy card %d -> card %d without access: through cuMemcpyPeer", (int)ls, (int)ld);
  }
  return *dc && *sc;
}

// Stage 3's mappings: an allocation of one card mapped on another for copies (allocation id, card) -> mapping.
struct PeerMap {
  CUdeviceptr va = 0;
  size_t size = 0;
  std::vector<Span> spans;
  std::vector<PeerImport> imps;
};
std::map<std::pair<uint64_t, int>, PeerMap> g_peermaps;
// Mappings that failed, not tried again until the allocation goes: a GTX 10 card shares only a 256 MB window, so its
// larger allocations never map on another card, and each attempt costs an import and a kernel error line (queue 294:
// 80 attempts in one llama.cpp prompt pass).
std::map<std::pair<uint64_t, int>, bool> g_peermap_failed;

// Waits for all of a card's work (its primary context pushed when another one is current).
void sync_card(CUdevice dev) {
  OnDevice on(dev);
  if (on.ok) r_cuCtxSynchronize();
}

// Allocation `id`'s mappings on other cards, released (cuMemFree; g_mu held).
void release_peermaps(uint64_t id) {
  for (auto f = g_peermap_failed.begin(); f != g_peermap_failed.end();) f = f->first.first == id ? g_peermap_failed.erase(f) : std::next(f);
  for (auto it = g_peermaps.begin(); it != g_peermaps.end();) {
    if (it->first.first != id) { ++it; continue; }
    PeerMap pm = it->second;
    sync_card(it->first.second);  // its copies are done
    unmap_spans(pm.va, pm.spans, pm.size);
    for (const Span& x : pm.spans) r_cuMemRelease(x.h);
    for (PeerImport& pi : pm.imps) vs_import_release(pi);
    dbg("allocation %llu's mapping on card %d released", (unsigned long long)it->first.first, it->first.second);
    it = g_peermaps.erase(it);
  }
}

// The address of allocation `m` (at `base`) on card `dev`, mapped through VRAMShare on first use (g_mu held); 0: cannot.
CUdeviceptr peer_map(const Malloc& m, CUdevice dev) {
  auto key = std::make_pair(m.id, (int)dev);
  auto it = g_peermaps.find(key);
  if (it != g_peermaps.end()) return it->second.va;
  if (g_peermap_failed.count(key)) return 0;
  PeerMap pm;
  pm.size = m.asize;
  CUresult r = CUDA_SUCCESS;
  for (const Span& piece : m.pieces) {
    auto e = g_ent.find(piece.h);
    int db = e == g_ent.end() ? -1 : vk_fd(e->second.vk, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
    CUmemGenericAllocationHandle h = 0;
    PeerImport pi;
    r = db < 0 ? CUDA_ERROR_NOT_SUPPORTED : vs_import(db, dev, &h, &pi);
    if (db >= 0) close(db);
    if (r != CUDA_SUCCESS) break;
    pm.spans.push_back(Span{piece.off, piece.size, h});
    pm.imps.push_back(pi);
  }
  if (r == CUDA_SUCCESS) r = map_spans(pm.spans, pm.size, dev, &pm.va);
  if (r != CUDA_SUCCESS) {
    for (const Span& x : pm.spans) r_cuMemRelease(x.h);
    for (PeerImport& pi : pm.imps) vs_import_release(pi);
    dbg("copies: card %d's allocation %llu cannot be mapped on card %d (%d); not tried again", (int)m.dev,
        (unsigned long long)m.id, (int)dev, (int)r);
    g_peermap_failed[key] = true;
    return 0;
  }
  g_peermaps[key] = pm;
  dbg("copies: card %d's allocation %llu (%zu bytes) mapped on card %d at 0x%llx", (int)m.dev, (unsigned long long)m.id,
      m.asize, (int)dev, (unsigned long long)pm.va);
  return pm.va;
}

// An allocation's pieces by id: per piece an opaque fd and a dma-buf (in `fds`, two each) and its size (g_mu held).
bool fds_of(uint64_t id, uint64_t secret, std::vector<int>& fds, std::vector<uint64_t>& sizes, uint64_t* asize) {
  auto b = g_malloc_id.find(id);
  if (b == g_malloc_id.end()) return false;
  const Malloc& m = g_malloc[b->second];
  if (!m.secret || m.secret != secret) {
    dbg("allocation %llu asked for without its handle's secret: refused", (unsigned long long)id);
    return false;
  }
  if (m.pieces.size() > kMaxPieces) {
    dbg("allocation %llu has %zu pieces, more than one answer carries", (unsigned long long)id, m.pieces.size());
    return false;
  }
  for (const Span& piece : m.pieces) {
    auto e = g_ent.find(piece.h);
    int o = e == g_ent.end() ? -1 : vk_fd(e->second.vk, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
    int d = e == g_ent.end() ? -1 : vk_fd(e->second.vk, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
    fds.push_back(o);
    fds.push_back(d);
    sizes.push_back(piece.size);
    if (o < 0 || d < 0) {
      for (int f : fds) if (f >= 0) close(f);
      fds.clear();
      sizes.clear();
      return false;
    }
  }
  *asize = m.asize;
  return true;
}

// The fd server: one per process, started by the first cuIpcGetMemHandle. A request is an allocation's id and secret;
// the answer its size and two fds (opaque, dma-buf). Only processes of the same user are answered.
// A child forked from this process inherits the listening socket but not the thread that serves it: the child closes
// it (pthread_atfork), else once this process exits the child keeps the name, openers connect and wait forever. An
// opener waits at most kFetchTimeout for an answer (queue 375 e).
struct FdRequest { uint64_t id, secret; };
struct FdReply { int32_t ok, n; uint64_t asize; uint64_t sizes[kMaxPieces]; };
pid_t g_server_pid = 0;
uint64_t g_server_tag = 0;  // this process's fd server (0: none started), in its name and in its handles
int g_server_fd = -1;       // its listening socket
const int kFetchTimeout = 30;  // seconds
void server_after_fork() {
  if (g_server_fd >= 0) close(g_server_fd);
  g_server_fd = -1;
}

socklen_t server_name(pid_t pid, uint64_t tag, sockaddr_un* a) {
  memset(a, 0, sizeof *a);
  a->sun_family = AF_UNIX;
  int n = snprintf(a->sun_path + 1, sizeof a->sun_path - 1, "vramshare-cuda-%d-%016llx", (int)pid, (unsigned long long)tag);
  return (socklen_t)(offsetof(sockaddr_un, sun_path) + 1 + n);
}

void serve(int ls) {
  for (;;) {
    int c = accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
    if (c < 0) {
      if (errno == EINTR || errno == ECONNABORTED) continue;
      dbg("fd server: accept failed (%d), stopped", errno);
      return;
    }
    ucred cr;
    socklen_t cl = sizeof cr;
    FdRequest rq;
    if (getsockopt(c, SOL_SOCKET, SO_PEERCRED, &cr, &cl) == 0 && cr.uid == getuid() &&
        recv(c, &rq, sizeof rq, 0) == (ssize_t)sizeof rq) {
      FdReply rp;
      memset(&rp, 0, sizeof rp);
      std::vector<int> fds;
      std::vector<uint64_t> sizes;
      {
        std::lock_guard<std::recursive_mutex> lk(g_mu);
        rp.ok = fds_of(rq.id, rq.secret, fds, sizes, &rp.asize);
      }
      rp.n = (int32_t)sizes.size();
      for (size_t k = 0; k < sizes.size(); k++) rp.sizes[k] = sizes[k];
      iovec io{&rp, sizeof rp};
      alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 2 * kMaxPieces)];
      msghdr mh;
      memset(&mh, 0, sizeof mh);
      mh.msg_iov = &io;
      mh.msg_iovlen = 1;
      if (rp.ok) {
        mh.msg_control = cbuf;
        mh.msg_controllen = CMSG_SPACE(sizeof(int) * fds.size());
        cmsghdr* cm = CMSG_FIRSTHDR(&mh);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type = SCM_RIGHTS;
        cm->cmsg_len = CMSG_LEN(sizeof(int) * fds.size());
        memcpy(CMSG_DATA(cm), fds.data(), sizeof(int) * fds.size());
      }
      sendmsg(c, &mh, MSG_NOSIGNAL);
      for (int f : fds) if (f >= 0) close(f);
      dbg("fd server: allocation %llu for pid %d: %s", (unsigned long long)rq.id, (int)cr.pid, rp.ok ? "sent" : "unknown");
    }
    close(c);
  }
}

bool ensure_server() {
  if (g_server_pid == getpid()) return true;
  uint64_t tag = 0;
  if (getrandom(&tag, sizeof tag, 0) != (ssize_t)sizeof tag || !tag)
    tag = ((uint64_t)time(nullptr) << 32) ^ ((uint64_t)getpid() << 16) ^ (uint64_t)(uintptr_t)&tag;
  int ls = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  sockaddr_un a;
  socklen_t len = server_name(getpid(), tag, &a);
  if (ls < 0 || bind(ls, (sockaddr*)&a, len) < 0 || listen(ls, 64) < 0) {
    dbg("fd server: socket failed (%d)", errno);
    if (ls >= 0) close(ls);
    return false;
  }
  static bool atfork = false;
  if (!atfork) atfork = pthread_atfork(nullptr, nullptr, server_after_fork) == 0;
  std::thread(serve, ls).detach();
  g_server_pid = getpid();
  g_server_tag = tag;
  g_server_fd = ls;
  dbg("fd server started");
  return true;
}

// Asks process `pid` for allocation `id`'s pieces (g_mu NOT held: two processes may ask each other at once).
bool fetch_fds(pid_t pid, uint64_t tag, uint64_t id, uint64_t secret, std::vector<int>& fds, std::vector<uint64_t>& sizes,
               uint64_t* asize) {
  int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (s < 0) return false;
  timeval tv{kFetchTimeout, 0};
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);  // also bounds connect() to a full backlog
  sockaddr_un a;
  socklen_t len = server_name(pid, tag, &a);
  FdRequest rq{id, secret};
  FdReply rp;
  memset(&rp, 0, sizeof rp);
  bool ok = false;
  if (connect(s, (sockaddr*)&a, len) == 0 && send(s, &rq, sizeof rq, MSG_NOSIGNAL) == (ssize_t)sizeof rq) {
    iovec io{&rp, sizeof rp};
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 2 * kMaxPieces)];
    msghdr mh;
    memset(&mh, 0, sizeof mh);
    mh.msg_iov = &io;
    mh.msg_iovlen = 1;
    mh.msg_control = cbuf;
    mh.msg_controllen = sizeof cbuf;
    ssize_t got = recvmsg(s, &mh, MSG_CMSG_CLOEXEC);
    if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
      dbg("cuIpcOpenMemHandle: pid %d gave no answer in %d s", (int)pid, kFetchTimeout);
    cmsghdr* cm = got == (ssize_t)sizeof rp ? CMSG_FIRSTHDR(&mh) : nullptr;
    const size_t want = rp.ok && rp.n > 0 && (size_t)rp.n <= kMaxPieces ? 2 * (size_t)rp.n : 0;
    if (cm && want && !(mh.msg_flags & MSG_CTRUNC) && cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
        cm->cmsg_len == CMSG_LEN(sizeof(int) * want)) {
      fds.resize(want);
      memcpy(fds.data(), CMSG_DATA(cm), sizeof(int) * want);
      sizes.assign(rp.sizes, rp.sizes + rp.n);
      *asize = rp.asize;
      ok = true;
    } else if (cm && cm->cmsg_type == SCM_RIGHTS) {  // a malformed answer: drop what came
      const size_t n = (cm->cmsg_len - CMSG_LEN(0)) / sizeof(int);
      for (size_t k = 0; k < n; k++) close(((int*)CMSG_DATA(cm))[k]);
    }
  }
  close(s);
  return ok;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// The layer's own calls

VS_EXPORT CUresult cuDeviceCanAccessPeer(int* canAccessPeer, CUdevice dev, CUdevice peerDev) {
  CUresult r = r_cuDeviceCanAccessPeer(canAccessPeer, dev, peerDev);
  if (r != CUDA_SUCCESS) return r;
  if (FOR_CALLER) {
    if (via_layer(dev, peerDev)) {
      if (!*canAccessPeer) dbg("peer access %d -> %d through VRAMShare", (int)dev, (int)peerDev);
      *canAccessPeer = 1;
    }
  } else if (*canAccessPeer && s2_pair(dev, peerDev)) {
    *canAccessPeer = 0;
  }
  return r;
}

VS_EXPORT CUresult cuDeviceGetP2PAttribute(int* value, CUdevice_P2PAttribute attrib, CUdevice src, CUdevice dst) {
  CUresult r = r_cuDeviceGetP2PAttribute(value, attrib, src, dst);
  if (!FOR_CALLER) {
    if (r == CUDA_SUCCESS && s2_pair(src, dst) &&
        (attrib == CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED || attrib == CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED ||
         attrib == CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED))
      *value = 0;
    return r;
  }
  if (!via_layer(src, dst)) return r;
  switch (attrib) {
    case CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED: *value = 1; break;
    case CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED: *value = 0; break;
    case CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED: *value = 0; break;
    default: if (r != CUDA_SUCCESS) *value = 0; break;
  }
  return CUDA_SUCCESS;
}

// A context's card: cuCtxGetDevice_v2 (CUDA 12.8 and newer drivers) asks without making it current. The older way,
// pushing the context, failed for the peer context CUDA's runtime passes to cudaDeviceEnablePeerAccess after a few
// copies (the enable then went to NVIDIA unchecked).
static CUdevice ctx_device(CUcontext c) {
  static CUresult (*getDev2)(CUdevice*, CUcontext) = (CUresult(*)(CUdevice*, CUcontext))dlsym(g_real, "cuCtxGetDevice_v2");
  CUdevice d = -1;
  if (getDev2) {
    CUresult r = getDev2(&d, c);
    if (r == CUDA_SUCCESS) return d;
    dbg("cuCtxGetDevice_v2(%p): %d", (void*)c, (int)r);
  }
  CUresult r = r_cuCtxPushCurrent(c);
  if (r != CUDA_SUCCESS) {
    dbg("cuCtxPushCurrent(%p): %d", (void*)c, (int)r);
    return -1;
  }
  r_cuCtxGetDevice(&d);
  CUcontext x;
  r_cuCtxPopCurrent(&x);
  return d;
}

VS_EXPORT CUresult cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags) {
  CUdevice me = current_device(), peer = ctx_device(peerContext);
  dbg("cuCtxEnablePeerAccess: current card %d, peer context %p = card %d, caller %s, stage 2 pair %d", (int)me,
      (void*)peerContext, (int)peer, for_caller(__builtin_return_address(0)) ? "NCCL" : "other",
      me >= 0 && peer >= 0 ? (int)s2_pair(me, peer) : -1);
  if (!FOR_CALLER) {
    // the peer's card unknown: refused when this card's cudaMalloc memory is the layer's (CUDA's peer access would not
    // reach it, and a kernel that relied on it would fault)
    if (me >= 0 && (peer >= 0 ? s2_pair(me, peer) : g_ipc && dev_needs_layer(me))) return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
    return r_cuCtxEnablePeerAccess(peerContext, Flags);
  }
  if (me >= 0 && peer >= 0 && via_layer(me, peer)) {
    dbg("cuCtxEnablePeerAccess %d -> %d: carried by the layer (peer pointers through CUDA's sharing calls; one address "
        "on two cards is not available)", (int)me, (int)peer);
    return CUDA_SUCCESS;
  }
  return r_cuCtxEnablePeerAccess(peerContext, Flags);
}

VS_EXPORT CUresult cuCtxDisablePeerAccess(CUcontext peerContext) {
  CUdevice me = current_device(), peer = ctx_device(peerContext);
  if (!FOR_CALLER) {
    if (me >= 0 && (peer >= 0 ? s2_pair(me, peer) : g_ipc && dev_needs_layer(me))) return CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;
    return r_cuCtxDisablePeerAccess(peerContext);
  }
  if (me >= 0 && peer >= 0 && via_layer(me, peer)) return CUDA_SUCCESS;
  return r_cuCtxDisablePeerAccess(peerContext);
}

VS_EXPORT CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop,
                               unsigned long long flags) {
  if (prop && prop->location.type == CU_MEM_LOCATION_TYPE_DEVICE &&
      (prop->requestedHandleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) &&
      prop->type == CU_MEM_ALLOCATION_TYPE_PINNED && FOR_CALLER && dev_needs_layer(prop->location.id)) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    VkAlloc va;
    int opaque = -1, dmabuf = -1;
    if (vk_alloc(prop->location.id, size, va, &opaque, &dmabuf)) {
      CUresult r = CUDA_ERROR_NOT_SUPPORTED;
      {
        OnDevice on(prop->location.id);  // the card's own Vulkan memory, into the card's own CUDA only
        if (on.ok) r = r_cuMemImportFromShareableHandle(handle, (void*)(uintptr_t)opaque, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
      }
      close(opaque);
      if (r == CUDA_SUCCESS) {
        Entry& e = g_ent[*handle];
        e = Entry{};
        e.kind = 1; e.dev = prop->location.id; e.size = size; e.refs = 1; e.vk = va; e.dmabuf = dmabuf;
        dbg("cuMemCreate %zu bytes on card %d: Vulkan memory, handle 0x%llx", size, (int)e.dev, (unsigned long long)*handle);
        return CUDA_SUCCESS;
      }
      dbg("cuMemCreate: CUDA would not import the Vulkan memory (%d): NVIDIA's allocation instead", (int)r);
      close(dmabuf);
      vk_free(va);
    } else {
      dbg("cuMemCreate: no Vulkan memory on card %d: NVIDIA's allocation instead", (int)prop->location.id);
    }
  }
  return r_cuMemCreate(handle, size, prop, flags);
}

VS_EXPORT CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle* handle, void* addr) {
  {
    // An allocation built from pieces has no one handle for its range: refused, as NVIDIA refuses cudaMalloc memory (a
    // caller such as NCCL's buffer registration would otherwise map one piece's handle over the whole range).
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = malloc_at((CUdeviceptr)addr);
    if (it != g_malloc.end() && it->second.pieces.size() > 1) return CUDA_ERROR_INVALID_VALUE;
  }
  CUresult r = r_cuMemRetainAllocationHandle(handle, addr);
  if (r == CUDA_SUCCESS) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = g_ent.find(*handle);
    if (it != g_ent.end()) it->second.refs++;
  }
  return r;
}

VS_EXPORT CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
  CUresult r = r_cuMemRelease(handle);
  if (r == CUDA_SUCCESS) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = g_ent.find(handle);
    if (it != g_ent.end()) {
      it->second.refs--;
      maybe_free(handle);
    }
  }
  return r;
}

VS_EXPORT CUresult cuMemExportToShareableHandle(void* shareableHandle, CUmemGenericAllocationHandle handle,
                                                CUmemAllocationHandleType handleType, unsigned long long flags) {
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = g_ent.find(handle);
    if (it != g_ent.end() && it->second.kind == 1 && handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      int fd = it->second.dmabuf >= 0 ? fcntl(it->second.dmabuf, F_DUPFD_CLOEXEC, 0)
                                       : vk_fd(it->second.vk, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
      if (fd < 0) return CUDA_ERROR_OUT_OF_MEMORY;
      *(int*)shareableHandle = fd;
      dbg("export of card %d's allocation 0x%llx: its dma-buf (fd %d)", (int)it->second.dev, (unsigned long long)handle, fd);
      return CUDA_SUCCESS;
    }
    // NVIDIA's own allocation (Vulkan memory was not available) on a card whose pairs the layer carries, exported by a
    // caller the layer told "peer access": it would hand NVIDIA's fd to a process on another card, whose import wedges
    // the closed 580 (E5). Refused instead. Other callers (not told) get NVIDIA's export, as without the layer.
    CUmemAllocationProp p;
    memset(&p, 0, sizeof p);
    if (g_mode != 0 && handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && (it == g_ent.end() || it->second.kind != 1) &&
        FOR_CALLER &&
        r_cuMemGetAllocationPropertiesFromHandle(&p, handle) == CUDA_SUCCESS && p.location.type == CU_MEM_LOCATION_TYPE_DEVICE &&
        dev_needs_layer(p.location.id)) {
      dbg("export of 0x%llx refused: NVIDIA's own allocation on card %d (another card's import of it is not safe)",
          (unsigned long long)handle, (int)p.location.id);
      return CUDA_ERROR_NOT_SUPPORTED;
    }
  }
  return r_cuMemExportToShareableHandle(shareableHandle, handle, handleType, flags);
}

VS_EXPORT CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* handle, void* osHandle,
                                                  CUmemAllocationHandleType shHandleType) {
  if (shHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && g_mode != 0) {
    int fd = (int)(uintptr_t)osHandle;
    if (is_dmabuf(fd)) {
      std::lock_guard<std::recursive_mutex> lk(g_mu);
      CUdevice w = current_device();
      PeerImport pi;
      CUresult r = vs_import(fd, w, handle, &pi);
      if (r != CUDA_SUCCESS) return r;
      Entry& e = g_ent[*handle];
      e = Entry{};
      e.kind = 2; e.dev = w; e.size = (size_t)lseek(fd, 0, SEEK_END); e.refs = 1; e.imp = pi;
      lseek(fd, 0, SEEK_SET);
      dbg("import of a dma-buf on card %d through VRAMShare: handle 0x%llx (%zu bytes)", (int)w,
          (unsigned long long)*handle, e.size);
      return CUDA_SUCCESS;
    }
  }
  return r_cuMemImportFromShareableHandle(handle, osHandle, shHandleType);
}

VS_EXPORT CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                            unsigned long long flags) {
  CUresult r = r_cuMemMap(ptr, size, offset, handle, flags);
  if (r == CUDA_SUCCESS) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = g_ent.find(handle);
    if (it != g_ent.end()) {
      it->second.maps++;
      Mapping& m = g_maps[ptr];
      m = Mapping{};
      m.size = size; m.h = handle;
    }
  }
  return r;
}

VS_EXPORT CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  CUresult r = r_cuMemUnmap(ptr, size);
  if (r != CUDA_SUCCESS) return r;
  for (auto it = g_maps.lower_bound(ptr); it != g_maps.end() && it->first < ptr + size;) {
    CUmemGenericAllocationHandle h = it->second.h;
    bool remapped = it->second.orig != 0;
    it = g_maps.erase(it);
    auto e = g_ent.find(h);
    if (e != g_ent.end()) {
      e->second.maps--;
      if (remapped) {  // the layer's own reference on its import
        r_cuMemRelease(h);
        e->second.refs--;
      }
      maybe_free(h);
    }
  }
  return r;
}

VS_EXPORT CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    for (auto it = g_maps.lower_bound(ptr); it != g_maps.end() && it->first < ptr + size; ++it) {
      auto e = g_ent.find(it->second.h);
      if (e == g_ent.end() || e->second.kind != 1) continue;
      CUdevice owner = e->second.dev, other = -1;
      bool ownerAsked = false;
      for (size_t k = 0; k < count; k++) {
        if (desc[k].location.type != CU_MEM_LOCATION_TYPE_DEVICE) continue;
        if (desc[k].location.id == owner) ownerAsked = true;
        else if (via_layer(desc[k].location.id, owner)) other = desc[k].location.id;
      }
      if (other < 0) continue;
      if (ownerAsked) continue;  // one address for the owner and a peer: below
      CUresult r = remap_for(it->first, it->second, other);
      if (r != CUDA_SUCCESS) return r;
    }
  }
  // One address on two cards (piece 4) is not available: a card's own memory asked for itself and for a card whose
  // pair the layer carries keeps the owner's access, and the peer's is left out (NVIDIA's driver would refuse the whole
  // call). llama.cpp built with NCCL asks this for its memory pool on every card that reports peer access (NVIDIA's
  // closed 580: "invalid device ordinal" at the pool's first allocation, with the layer's pairs then told to every
  // caller); a kernel of the peer that dereferenced such an address would fault, never read wrong data. Only for the
  // callers the layer's pairs are for (VRAMSHARE_CUDA_FOR): any other caller was told NVIDIA's answer, so a request of
  // its for two cards is for real CUDA P2P (VRAMSHARE_CUDA=2 on a machine that has it) and goes to NVIDIA untouched.
  if (g_mode != 0 && count > 1 && FOR_CALLER) {
    CUdevice owner = owner_of(ptr);
    if (owner >= 0) {
      bool ownerAsked = false;
      std::vector<CUmemAccessDesc> kept;
      for (size_t k = 0; k < count; k++) {
        bool dev = desc[k].location.type == CU_MEM_LOCATION_TYPE_DEVICE;
        if (dev && desc[k].location.id == owner) ownerAsked = true;
        if (dev && desc[k].location.id != owner && via_layer(desc[k].location.id, owner)) {
          dbg("cuMemSetAccess: card %d's memory at 0x%llx (+%zu) asked for card %d too: one address on two cards is not "
              "available, card %d's access left out", (int)owner, (unsigned long long)ptr, size, desc[k].location.id,
              desc[k].location.id);
          continue;
        }
        kept.push_back(desc[k]);
      }
      if (ownerAsked && kept.size() < count) return r_cuMemSetAccess(ptr, size, kept.data(), kept.size());
    }
  }
  return r_cuMemSetAccess(ptr, size, desc, count);
}

VS_EXPORT CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp* prop, CUmemGenericAllocationHandle handle) {
  CUresult r = r_cuMemGetAllocationPropertiesFromHandle(prop, handle);
  if (r == CUDA_SUCCESS) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = g_ent.find(handle);
    if (it != g_ent.end() && it->second.kind == 1)
      prop->requestedHandleTypes = (CUmemAllocationHandleType)(prop->requestedHandleTypes | CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  }
  return r;
}

static CUdevice stream_device(CUstream s);
static bool capturing(CUstream s);

// Stage 2's allocation: `bytesize` of Vulkan memory on `dev`, from pieces, mapped at *dptr (g_mu held).
static CUresult s2_alloc(CUdevice dev, size_t bytesize, CUdeviceptr* dptr) {
  OnDevice on(dev);  // the card's own Vulkan memory, into the card's own CUDA only
  if (!on.ok) return CUDA_ERROR_INVALID_CONTEXT;
      size_t g = granularity(dev), asize = (bytesize + g - 1) / g * g;
      const size_t piece = g_piece / g * g > g ? g_piece / g * g : g;
      std::vector<Span> sp;
      std::vector<VkAlloc> vks;
      CUresult r = CUDA_SUCCESS;
      for (size_t off = 0; off < asize; off += piece) {
        const size_t sz = asize - off < piece ? asize - off : piece;
        VkAlloc vk;
        int opaque = -1;
        if (!vk_alloc(dev, sz, vk, &opaque, nullptr)) {
          dbg("cuMemAlloc: no Vulkan memory on card %d (%zu bytes): NVIDIA's allocation instead", (int)dev, sz);
          r = CUDA_ERROR_OUT_OF_MEMORY;
          break;
        }
        CUmemGenericAllocationHandle h = 0;
        r = r_cuMemImportFromShareableHandle(&h, (void*)(uintptr_t)opaque, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        close(opaque);
        if (r != CUDA_SUCCESS) {
          dbg("cuMemAlloc: CUDA would not take the Vulkan memory (%d): NVIDIA's allocation instead", (int)r);
          vk_free(vk);
          break;
        }
        sp.push_back(Span{off, sz, h});
        vks.push_back(vk);
      }
      CUdeviceptr va = 0;
      if (r == CUDA_SUCCESS) r = map_spans(sp, asize, dev, &va);
      if (r == CUDA_SUCCESS) {
        for (size_t k = 0; k < sp.size(); k++) {
          Entry& e = g_ent[sp[k].h];
          e = Entry{};
          e.kind = 1; e.dev = dev; e.size = sp[k].size; e.refs = 1; e.maps = 1; e.vk = vks[k];  // the layer's reference, mapping
          Mapping& mp = g_maps[va + sp[k].off];
          mp = Mapping{};
          mp.size = sp[k].size; mp.h = sp[k].h;
        }
        Malloc& m = g_malloc[va];
        m.dev = dev; m.size = bytesize; m.asize = asize; m.h = sp[0].h; m.id = g_next_id++;
        m.granted = 1ull << dev;
        m.pieces = sp;
        g_malloc_id[m.id] = va;
        *dptr = va;
        dbg("cuMemAlloc %zu bytes on card %d: Vulkan memory at 0x%llx (%zu mapped, %zu piece%s), allocation %llu", bytesize,
            (int)dev, (unsigned long long)va, asize, sp.size(), sp.size() == 1 ? "" : "s", (unsigned long long)m.id);
        return CUDA_SUCCESS;
      }
      for (size_t k = 0; k < sp.size(); k++) {
        r_cuMemRelease(sp[k].h);
        vk_free(vks[k]);
      }
  return r != CUDA_SUCCESS ? r : CUDA_ERROR_OUT_OF_MEMORY;
}

// Frees stage 2's allocation at its base `dptr` (g_mu held); false: not one.
static bool s2_free(CUdeviceptr dptr) {
  auto it = g_malloc.find(dptr);
  if (it == g_malloc.end()) return false;
  Malloc m = it->second;
  release_peermaps(m.id);  // stage 3's mappings of it on other cards
  sync_card(m.dev);        // cudaFree waits for the device
  g_malloc.erase(it);
  g_malloc_id.erase(m.id);
  unmap_spans(dptr, m.pieces, m.asize);
  for (const Span& x : m.pieces) {
    g_maps.erase(dptr + x.off);
    r_cuMemRelease(x.h);
    auto e = g_ent.find(x.h);
    if (e != g_ent.end()) {
      e->second.maps--;
      e->second.refs--;
      maybe_free(x.h);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Stream-ordered allocations: cudaMallocAsync from a card's default (or current) pool served from the
// layer's memory when stage 2 is on: blocks out of chunks of stage 2 memory (32 MiB, or the request), so copies between
// cards reach them (stage 3) and a plain copy between cards works. A block over 32 MiB gets a chunk of its own, reused
// only by a block at least 7/8 its size, and small blocks share the 32 MiB chunks only: a freed large block is a free
// chunk, which a trim (cuMemPoolTrimTo, or Vulkan out of room) gives back. Without that, small blocks settled in the
// rest of large chunks and kept gigabytes out of reach (queue 317: SeedVR2 out of memory with 22 GB in the pool).
// A freed block waits for an event on its stream before it is handed out again; when Vulkan has no room, finished frees
// are taken back and empty chunks given back, once.
// During graph capture, and for explicit pools, NVIDIA's own (its pool access between cards needs real P2P).
// Off by default since queue 318 (VRAMSHARE_CUDA_POOL=1 turns it on): NVIDIA's pool with the bounce for its copies
// between cards was as fast in SeedVR2's copies and kept its VAE at full speed, which this pool slowed by 45 %.
struct PoolState {
  std::vector<CUdeviceptr> chunks;
  std::map<CUdeviceptr, std::map<size_t, size_t>> freel;  // chunk base -> offset -> size
  struct Pending { CUdeviceptr p; size_t size; CUevent ev; int evdev; };
  std::deque<Pending> pending;
};
static std::map<int, PoolState> g_pools;
static std::map<CUdeviceptr, std::pair<size_t, int>> g_pool_live;  // block -> its size, card
static std::map<int, std::vector<CUevent>> g_spare_events;          // per card of the stream that freed
static const size_t kPoolAlign = 512, kPoolChunk = 32ull << 20;

static void pool_put(PoolState& ps, CUdeviceptr p, size_t size) {
  auto c = g_malloc.upper_bound(p);
  --c;
  auto& fl = ps.freel[c->first];
  auto it = fl.emplace(p - c->first, size).first;
  auto nx = std::next(it);
  if (nx != fl.end() && it->first + it->second == nx->first) { it->second += nx->second; fl.erase(nx); }
  if (it != fl.begin()) {
    auto pv = std::prev(it);
    if (pv->first + pv->second == it->first) { pv->second += it->second; fl.erase(it); }
  }
}
static void pool_reclaim(PoolState& ps, bool wait) {
  for (auto it = ps.pending.begin(); it != ps.pending.end();) {
    CUresult q = r_eventQuery(it->ev);
    if (q == CUDA_ERROR_NOT_READY && wait) q = r_eventSync(it->ev);
    if (q == CUDA_ERROR_NOT_READY) { ++it; continue; }
    pool_put(ps, it->p, it->size);
    g_spare_events[it->evdev].push_back(it->ev);
    it = ps.pending.erase(it);
  }
}
static bool pool_take(PoolState& ps, size_t size, CUdeviceptr* p) {
  CUdeviceptr bc = 0;
  size_t bo = 0, bs = SIZE_MAX;
  const bool big = size > kPoolChunk;
  for (auto& c : ps.freel) {
    const size_t cs = g_malloc[c.first].size;
    if (big) {  // a whole free chunk of its own, at most 1/8 larger than the block
      if (c.second.size() != 1 || c.second.begin()->first != 0 || c.second.begin()->second != cs) continue;
      if (cs < size || cs - size > size / 8) continue;
    } else if (cs != kPoolChunk) {
      continue;  // small blocks only in the shared 32 MiB chunks
    }
    for (auto& f : c.second)
      if (f.second >= size && f.second < bs) { bc = c.first; bo = f.first; bs = f.second; }
  }
  if (!bc) return false;
  auto& fl = ps.freel[bc];
  fl.erase(bo);
  if (bs > size) fl[bo + size] = bs - size;
  *p = bc + bo;
  return true;
}
// Gives back chunks with nothing handed out, keeping at least `keep` bytes of chunks.
static void pool_trim(PoolState& ps, size_t keep) {
  size_t held = 0;
  for (CUdeviceptr c : ps.chunks) held += g_malloc[c].size;
  for (auto it = ps.chunks.begin(); it != ps.chunks.end() && held > keep;) {
    const size_t cs = g_malloc[*it].size;
    auto& fl = ps.freel[*it];
    if (fl.size() == 1 && fl.begin()->first == 0 && fl.begin()->second == cs) {
      ps.freel.erase(*it);
      s2_free(*it);
      held -= cs;
      it = ps.chunks.erase(it);
    } else {
      ++it;
    }
  }
}
static CUresult pool_alloc(CUdevice dev, size_t bytes, CUdeviceptr* dptr) {
  PoolState& ps = g_pools[dev];
  const size_t need = (bytes + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
  pool_reclaim(ps, false);
  if (!pool_take(ps, need, dptr)) {
    const size_t cs = need > kPoolChunk ? need : kPoolChunk;
    CUdeviceptr c = 0;
    CUresult r = s2_alloc(dev, cs, &c);
    if (r != CUDA_SUCCESS) {  // room: finished frees back, empty chunks given back, once more
      sync_card(dev);
      pool_reclaim(ps, true);
      pool_trim(ps, 0);
      r = s2_alloc(dev, cs, &c);
    }
    if (r != CUDA_SUCCESS) return r;
    ps.chunks.push_back(c);
    ps.freel[c][0] = cs;
    if (!pool_take(ps, need, dptr)) return CUDA_ERROR_OUT_OF_MEMORY;
  }
  g_pool_live[*dptr] = std::make_pair(need, (int)dev);
  return CUDA_SUCCESS;
}
// The live block that contains `p`.
static std::map<CUdeviceptr, std::pair<size_t, int>>::iterator pool_block_at(CUdeviceptr p) {
  auto it = g_pool_live.upper_bound(p);
  if (it == g_pool_live.begin()) return g_pool_live.end();
  --it;
  return p < it->first + it->second.first ? it : g_pool_live.end();
}
static bool pool_for(CUstream s, CUdevice* dev) {
  if (!g_ipc || !g_pool || !r_eventQuery) return false;
  const CUdevice d = stream_device(s);
  if (d < 0 || !dev_needs_layer(d) || capturing(s)) return false;
  *dev = d;
  return true;
}
static bool is_default_pool(CUmemoryPool p, CUdevice d) {
  CUmemoryPool a = nullptr, b = nullptr;
  return (r_devDefaultPool && r_devDefaultPool(&a, d) == CUDA_SUCCESS && a == p) ||
         (r_devMemPool && r_devMemPool(&b, d) == CUDA_SUCCESS && b == p);
}
static CUresult pool_free_async(CUdeviceptr p, CUstream s) {
  auto it = g_pool_live.find(p);
  const size_t size = it->second.first;
  const int dev = it->second.second;
  const CUdevice xd = stream_device(s);
  OnDevice on(xd >= 0 ? xd : dev);
  if (!on.ok) return CUDA_ERROR_INVALID_CONTEXT;
  const int evdev = xd >= 0 ? xd : dev;
  CUevent ev = nullptr;
  auto& spare = g_spare_events[evdev];
  if (!spare.empty()) { ev = spare.back(); spare.pop_back(); }
  else if (r_eventCreate(&ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) return CUDA_ERROR_OUT_OF_MEMORY;
  CUresult r = r_eventRecord(ev, s);
  if (r != CUDA_SUCCESS) { spare.push_back(ev); return r; }
  g_pool_live.erase(it);
  g_pools[dev].pending.push_back(PoolState::Pending{p, size, ev, evdev});
  return CUDA_SUCCESS;
}

VS_EXPORT CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize) {
  if (g_ipc && dptr && bytesize) {
    CUdevice dev = current_device();
    if (dev >= 0 && dev_needs_layer(dev)) {
      std::lock_guard<std::recursive_mutex> lk(g_mu);
      if (s2_alloc(dev, bytesize, dptr) == CUDA_SUCCESS) return CUDA_SUCCESS;
    }
  }
  return r_cuMemAlloc_v2(dptr, bytesize);
}

VS_EXPORT CUresult cuMemFree_v2(CUdeviceptr dptr) {
  if (dptr) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto pb = g_pool_live.find(dptr);
    if (pb != g_pool_live.end()) {  // cudaFree of cudaMallocAsync memory: back to its pool once the card is done
      const int dev = pb->second.second;
      sync_card(dev);
      pool_put(g_pools[dev], dptr, pb->second.first);
      g_pool_live.erase(pb);
      return CUDA_SUCCESS;
    }
    if (s2_free(dptr)) return CUDA_SUCCESS;
  }
  return r_cuMemFree_v2(dptr);
}

VS_EXPORT CUresult cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize, CUstream s) {
  CUdevice d;
  if (dptr && bytesize && pool_for(s, &d)) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (pool_alloc(d, bytesize, dptr) == CUDA_SUCCESS) return CUDA_SUCCESS;
  }
  return r_allocA(dptr, bytesize, s);
}
VS_EXPORT CUresult cuMemAllocAsync_ptsz(CUdeviceptr* dptr, size_t bytesize, CUstream s) {
  CUdevice d;
  if (dptr && bytesize && pool_for(s ? s : CU_STREAM_PER_THREAD, &d)) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (pool_alloc(d, bytesize, dptr) == CUDA_SUCCESS) return CUDA_SUCCESS;
  }
  return r_allocA_ptsz(dptr, bytesize, s);
}
VS_EXPORT CUresult cuMemAllocFromPoolAsync(CUdeviceptr* dptr, size_t bytesize, CUmemoryPool pool, CUstream s) {
  CUdevice d;
  if (dptr && bytesize && pool_for(s, &d) && is_default_pool(pool, d)) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (pool_alloc(d, bytesize, dptr) == CUDA_SUCCESS) return CUDA_SUCCESS;
  }
  return r_allocP(dptr, bytesize, pool, s);
}
VS_EXPORT CUresult cuMemAllocFromPoolAsync_ptsz(CUdeviceptr* dptr, size_t bytesize, CUmemoryPool pool, CUstream s) {
  CUdevice d;
  if (dptr && bytesize && pool_for(s ? s : CU_STREAM_PER_THREAD, &d) && is_default_pool(pool, d)) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (pool_alloc(d, bytesize, dptr) == CUDA_SUCCESS) return CUDA_SUCCESS;
  }
  return r_allocP_ptsz(dptr, bytesize, pool, s);
}
// cudaFreeAsync of the layer's cudaMalloc memory (CUDA takes cudaMalloc memory there too): NVIDIA's driver does not know
// the layer's mapping and refused it, so it stayed allocated (queue 375 b). Freed once the stream gets there: the
// stream is synchronized first (not while it is being captured: a free node needs a graph's own allocation).
static bool s2_free_async(CUdeviceptr p, CUstream s, CUresult* r) {
  if (!g_malloc.count(p) || capturing(s)) return false;
  *r = r_streamSync ? r_streamSync(s) : CUDA_ERROR_NOT_SUPPORTED;
  if (*r == CUDA_SUCCESS) *r = s2_free(p) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
  return true;
}
VS_EXPORT CUresult cuMemFreeAsync(CUdeviceptr p, CUstream s) {
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (g_pool_live.count(p)) return pool_free_async(p, s);
    CUresult r;
    if (s2_free_async(p, s, &r)) return r;
  }
  return r_freeA(p, s);
}
VS_EXPORT CUresult cuMemFreeAsync_ptsz(CUdeviceptr p, CUstream s) {
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (g_pool_live.count(p)) return pool_free_async(p, s ? s : CU_STREAM_PER_THREAD);
    CUresult r;
    if (s2_free_async(p, s ? s : CU_STREAM_PER_THREAD, &r)) return r;
  }
  return r_freeA_ptsz(p, s);
}
// A card's default pool served by the layer: access for another card would be one address on two cards (refused, as
// without real P2P); trimming gives back the layer's empty chunks too.
VS_EXPORT CUresult cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc* desc, size_t count) {
  if (g_ipc && g_pool && desc) {
    for (int d = 0; d < device_count_hint(); d++) {
      if (!dev_needs_layer(d) || !is_default_pool(pool, d)) continue;
      for (size_t k = 0; k < count; k++)
        if (desc[k].location.type == CU_MEM_LOCATION_TYPE_DEVICE && desc[k].location.id != d &&
            desc[k].flags != CU_MEM_ACCESS_FLAGS_PROT_NONE) {
          dbg("cuMemPoolSetAccess: card %d's pool for card %d refused (one address on two cards is not available; copies "
              "and sharing between them work)", d, desc[k].location.id);
          return CUDA_ERROR_NOT_SUPPORTED;
        }
    }
  }
  return r_poolSetAccess(pool, desc, count);
}
VS_EXPORT CUresult cuMemPoolTrimTo(CUmemoryPool pool, size_t keep) {
  if (g_ipc && g_pool) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    for (auto& ps : g_pools)
      if (is_default_pool(pool, ps.first)) {
        pool_reclaim(ps.second, true);  // frees still in flight too: a trim follows a synchronize or a failed allocation
        pool_trim(ps.second, keep);
      }
  }
  return r_poolTrimTo(pool, keep);
}

// The layer's stage 2 memory is VMM memory under the hood, so NVIDIA answers "not cudaIpc-capable" for it, while the
// layer's own cuIpcGetMemHandle shares it. A caller that asks before sharing (UCX's cuda_ipc, under NIXL and vLLM's KV
// transfer) would then not share it at all. For the layer's allocations the answer is "capable". The attribute is "a
// boolean" of unstated width: NVIDIA's call writes its zero first, and only the first byte is set (1 at any width).
static bool vs_ipc_capable(CUdeviceptr p) {
  if (!g_ipc) return false;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  return malloc_at(p) != g_malloc.end();
}
VS_EXPORT CUresult cuPointerGetAttribute(void* data, CUpointer_attribute a, CUdeviceptr p) {
  CUresult r = r_cuPointerGetAttribute(data, a, p);
  if (r == CUDA_SUCCESS && data && a == CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE && vs_ipc_capable(p)) {
    *(unsigned char*)data = 1;
    dbg("cuPointerGetAttribute(IS_LEGACY_CUDA_IPC_CAPABLE, 0x%llx): 1, the layer's memory", (unsigned long long)p);
  }
  return r;
}
VS_EXPORT CUresult cuPointerGetAttributes(unsigned int n, CUpointer_attribute* a, void** data, CUdeviceptr p) {
  if (!r_ptrAttrs) return CUDA_ERROR_NOT_SUPPORTED;
  CUresult r = r_ptrAttrs(n, a, data, p);
  if (r != CUDA_SUCCESS || !a || !data) return r;
  for (unsigned int i = 0; i < n; i++)
    if (a[i] == CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE && data[i] && vs_ipc_capable(p)) {
      *(unsigned char*)data[i] = 1;
      dbg("cuPointerGetAttributes(IS_LEGACY_CUDA_IPC_CAPABLE, 0x%llx): 1, the layer's memory", (unsigned long long)p);
    }
  return r;
}

VS_EXPORT CUresult cuMemGetAddressRange_v2(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto pb = pool_block_at(dptr);
    if (pb != g_pool_live.end()) {
      if (pbase) *pbase = pb->first;
      if (psize) *psize = pb->second.first;
      return CUDA_SUCCESS;
    }
    auto it = malloc_at(dptr);
    if (it != g_malloc.end()) {
      // The size asked for, as NVIDIA reports cudaMalloc memory; but the mapped size (a multiple of the granularity, as
      // NVIDIA reports VMM memory) to callers the layer's pairs are for. NCCL finds this memory is VMM (its allocation
      // handle can be retained), so with CUDA graphs and a process per rank it registers the user buffer by reserving
      // and mapping this range in the peer's proxy: with an unaligned size (ncclmp: 64 MiB + 4 KiB) the reserve fails
      // ("invalid argument", p2p.cc), NCCL keeps both fds of every failed try, and at 1024 open files it hangs.
      if (pbase) *pbase = it->first;
      if (psize) *psize = FOR_CALLER ? it->second.asize : it->second.size;
      return CUDA_SUCCESS;
    }
    auto o = g_ipc_open.upper_bound(dptr);
    if (o != g_ipc_open.begin() && dptr < (--o)->first + o->second.asize) {
      if (pbase) *pbase = o->first;
      if (psize) *psize = o->second.asize;
      return CUDA_SUCCESS;
    }
  }
  return r_cuMemGetAddressRange_v2(pbase, psize, dptr);
}

VS_EXPORT CUresult cuIpcGetMemHandle(CUipcMemHandle* pHandle, CUdeviceptr dptr) {
  if (pHandle) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (pool_block_at(dptr) != g_pool_live.end()) return CUDA_ERROR_INVALID_VALUE;  // as NVIDIA for cudaMallocAsync memory
    auto it = malloc_at(dptr);
    if (it != g_malloc.end()) {
      if (!ensure_server()) return CUDA_ERROR_OPERATING_SYSTEM;
      IpcHandle ih;
      memset(&ih, 0, sizeof ih);
      memcpy(ih.magic, kIpcMagic, sizeof ih.magic);
      ih.pid = (uint32_t)getpid();
      ih.tag = g_server_tag;
      ih.id = it->second.id;
      if (!it->second.secret) it->second.secret = random64();
      ih.secret = it->second.secret;
      ih.asize = it->second.asize;
      CUuuid u;
      if (r_cuDeviceGetUuid(&u, it->second.dev) == CUDA_SUCCESS) memcpy(ih.uuid, u.bytes, 16);
      memset(pHandle, 0, sizeof *pHandle);
      memcpy(pHandle->reserved, &ih, sizeof ih);
      dbg("cuIpcGetMemHandle of card %d's allocation %llu", (int)it->second.dev, (unsigned long long)ih.id);
      return CUDA_SUCCESS;
    }
  }
  return r_cuIpcGetMemHandle(pHandle, dptr);
}

VS_EXPORT CUresult cuIpcOpenMemHandle_v2(CUdeviceptr* pdptr, CUipcMemHandle handle, unsigned int Flags) {
  IpcHandle ih;
  memcpy(&ih, handle.reserved, sizeof ih);
  if (!pdptr || memcmp(ih.magic, kIpcMagic, sizeof ih.magic)) return r_cuIpcOpenMemHandle_v2(pdptr, handle, Flags);
  CUdevice w = current_device();
  if (w < 0) return CUDA_ERROR_INVALID_CONTEXT;
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    for (auto& o : g_ipc_open)
      if (o.second.pid == (pid_t)ih.pid && o.second.tag == ih.tag && o.second.id == ih.id && o.second.dev == w) {
        o.second.refs++;
        *pdptr = o.first;
        return CUDA_SUCCESS;
      }
  }
  std::vector<int> fds;
  std::vector<uint64_t> sizes;
  uint64_t asize = 0;
  bool got;
  if ((pid_t)ih.pid == getpid() && g_server_pid == getpid() && ih.tag == g_server_tag) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    got = fds_of(ih.id, ih.secret, fds, sizes, &asize);
  } else {
    got = fetch_fds((pid_t)ih.pid, ih.tag, ih.id, ih.secret, fds, sizes, &asize);  // without g_mu
  }
  if (!got) {
    dbg("cuIpcOpenMemHandle: pid %u has no allocation %llu (exited or freed)", ih.pid, (unsigned long long)ih.id);
    return CUDA_ERROR_INVALID_HANDLE;
  }
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  CUuuid u;
  bool same = r_cuDeviceGetUuid(&u, w) == CUDA_SUCCESS && !memcmp(u.bytes, ih.uuid, 16);
  if (!same && g_mode < 2) {  // the owner on another older Intel CPU socket: refused, as NVIDIA refuses it (across_intel_ioh)
    int n = device_count_hint();
    for (int d = 0; d < n; d++) {
      CUuuid ud;
      if (r_cuDeviceGetUuid(&ud, d) == CUDA_SUCCESS && !memcmp(ud.bytes, ih.uuid, 16) && across_intel_ioh(d, w)) {
        for (int fd : fds) close(fd);
        dbg("cuIpcOpenMemHandle: card %d's memory on card %d, two Intel CPU sockets: refused (VRAMSHARE_CUDA=2 takes it)", d, (int)w);
        return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
      }
    }
  }
  if (!same && !FOR_CALLER) {  // a write-only pair (write_only_pair): only NCCL, which only writes across, gets the mapping
    int n = device_count_hint();
    for (int d = 0; d < n; d++) {
      CUuuid ud;
      if (r_cuDeviceGetUuid(&ud, d) == CUDA_SUCCESS && !memcmp(ud.bytes, ih.uuid, 16) && write_only_pair(d, w)) {
        for (int fd : fds) close(fd);
        dbg("cuIpcOpenMemHandle: card %d's memory on card %d, a write-only pair (Intel client CPU): refused for this "
            "caller, whose kernels could read through it", d, (int)w);
        return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
      }
    }
  }
  IpcOpen o;
  o.pid = (pid_t)ih.pid; o.tag = ih.tag; o.id = ih.id; o.dev = w; o.asize = asize; o.refs = 1;
  CUresult r = CUDA_SUCCESS;
  size_t off = 0;
  for (size_t k = 0; k < sizes.size(); k++) {
    CUmemGenericAllocationHandle h = 0;
    PeerImport pi;
    if (same) {
      OnDevice on(w);
      r = on.ok ? r_cuMemImportFromShareableHandle(&h, (void*)(uintptr_t)fds[2 * k], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
                : CUDA_ERROR_INVALID_CONTEXT;
    } else {
      r = vs_import(fds[2 * k + 1], w, &h, &pi);
    }
    if (r != CUDA_SUCCESS) break;
    o.spans.push_back(Span{off, (size_t)sizes[k], h});
    o.imps.push_back(pi);
    off += sizes[k];
  }
  for (int f : fds) if (f >= 0) close(f);
  CUdeviceptr va = 0;
  if (r != CUDA_SUCCESS) dbg("cuIpcOpenMemHandle: import on card %d failed (%d)", (int)w, (int)r);
  else r = map_spans(o.spans, asize, w, &va);
  if (r != CUDA_SUCCESS) {
    for (const Span& x : o.spans) r_cuMemRelease(x.h);
    for (PeerImport& pi : o.imps) vs_import_release(pi);
    return r;
  }
  o.granted = 1ull << w;
  g_ipc_open[va] = o;
  *pdptr = va;
  dbg("cuIpcOpenMemHandle: pid %u's allocation %llu on card %d at 0x%llx (%s)", ih.pid, (unsigned long long)ih.id, (int)w,
      (unsigned long long)va, same ? "same card" : "through VRAMShare");
  return CUDA_SUCCESS;
}

VS_EXPORT CUresult cuIpcCloseMemHandle(CUdeviceptr dptr) {
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    auto it = g_ipc_open.find(dptr);
    if (it != g_ipc_open.end()) {
      if (--it->second.refs > 0) return CUDA_SUCCESS;
      IpcOpen o = it->second;
      g_ipc_open.erase(it);
      // the card that opened it runs the work that uses the mapping, whichever card is current now (queue 375 b: the
      // current card was synchronized, and a kernel still running on the importing card lost its mapping)
      sync_card(o.dev);
      const CUdevice cur = current_device();
      if (cur >= 0 && cur != o.dev) r_cuCtxSynchronize();
      unmap_spans(dptr, o.spans, o.asize);
      for (const Span& x : o.spans) r_cuMemRelease(x.h);
      for (PeerImport& pi : o.imps) vs_import_release(pi);
      dbg("cuIpcCloseMemHandle 0x%llx", (unsigned long long)dptr);
      return CUDA_SUCCESS;
    }
  }
  return r_cuIpcCloseMemHandle(dptr);
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 3: copies between cards through VRAMShare's mappings

static bool capturing(CUstream s) {
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  if (!r_isCapturing || r_isCapturing(s, &st) != CUDA_SUCCESS) return true;  // unsure: leave it to the driver
  return st != CU_STREAM_CAPTURE_STATUS_NONE;
}

// The card a stream belongs to (the current one for the legacy and per-thread streams).
// The stream's context first: NVIDIA's closed 580 answers cuStreamGetDevice on a stream being captured with
// CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED and invalidates the capture (cuStreamGetCtx and cuStreamIsCapturing are fine;
// 615 allows all three). So stage 3's copies captured into a graph failed there.
static CUdevice stream_device(CUstream s) {
  if (s == nullptr || s == CU_STREAM_LEGACY || s == CU_STREAM_PER_THREAD) return current_device();
  CUcontext c = nullptr;
  if (r_streamGetCtx && r_streamGetCtx(s, &c) == CUDA_SUCCESS && c) {
    const CUdevice d = ctx_device(c);
    if (d >= 0) return d;
  }
  CUdevice d = -1;
  if (r_streamGetDevice && !capturing(s) && r_streamGetDevice(s, &d) == CUDA_SUCCESS) return d;
  return current_device();
}

// A card on its own CPU root port: its PCI path in sysfs is the root port and the card, with no PCIe switch or chipset
// between (a test machine: the V100 and the RTX 3090 on the split CPU slot have two levels, the RTX 2060 behind the B550
// chipset four). Cached.
static bool direct_port(CUdevice d) {
  static std::map<int, bool> cache;
  auto it = cache.find(d);
  if (it != cache.end()) return it->second;
  char bus[32] = {0}, link[96], path[PATH_MAX];
  int levels = 0;
  if (r_cuDeviceGetPCIBusId(bus, sizeof bus, d) == CUDA_SUCCESS) {
    for (char* q = bus; *q; q++) *q = (char)tolower(*q);
    snprintf(link, sizeof link, "/sys/bus/pci/devices/%s", bus);
    if (realpath(link, path)) {
      char* save = nullptr;
      for (char* t = strtok_r(path, "/", &save); t; t = strtok_r(nullptr, "/", &save)) {
        unsigned a, b, c, f;
        char x;
        if (sscanf(t, "%x:%x:%x.%x%c", &a, &b, &c, &f, &x) == 4) levels++;
      }
    }
  }
  const bool direct = levels > 0 && levels <= 2;
  cache[d] = direct;
  dbg("card %d (%s): %d PCI levels, %s", (int)d, bus, levels,
      direct ? "on its own CPU root port" : "behind a PCIe switch or chipset (or unknown): its pairs push, never pull");
  return direct;
}

// May the destination card read the source card's memory for a copy (a pull)?
static bool may_pull(CUdevice sd, CUdevice dd) {
  if (g_pull == 0) return false;
  if (write_only_pair(sd, dd)) return false;  // an Intel client CPU: reads across come back wrong, even with PULL=2
  if (g_pull == 2) return true;
  const bool a = direct_port(sd), b = direct_port(dd);  // both asked: each card's line once
  return a && b;
}

// The layer's own stream and two events on a card (g_mu held while they are used).
struct CardStream {
  CUstream s = nullptr;
  CUevent in = nullptr, out = nullptr;
};
static std::map<int, CardStream> g_card_streams;
static CardStream* card_stream(CUdevice d) {
  CardStream& c = g_card_streams[d];
  if (!c.s) {
    primary_ctx(d);  // the layer's hold on the card's context: a program's last cuDevicePrimaryCtxRelease leaves it
    OnDevice on(d);
    // the highest priority: when a copy runs as a kernel on a card that computes (the bounce's second copy), it goes
    // before the program's kernels instead of after them (queue 319: a block's copies under matmuls 54 ms, not 244)
    int least = 0, greatest = 0;
    const bool prio = g_copyprio && r_streamCreatePrio && r_ctxPrioRange && on.ok &&
                      r_ctxPrioRange(&least, &greatest) == CUDA_SUCCESS;
    if (!on.ok || (prio ? r_streamCreatePrio(&c.s, CU_STREAM_NON_BLOCKING, greatest)
                        : r_streamCreate(&c.s, CU_STREAM_NON_BLOCKING)) != CUDA_SUCCESS ||
        r_eventCreate(&c.in, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
        r_eventCreate(&c.out, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
      c = CardStream{};
      return nullptr;
    }
  }
  return &c;
}

// How a copy between two cards runs through VRAMShare's mappings: which card's engine (exec), on which stream, and what
// to add to the program's destination / source pointers there (the other card's allocation mapped on exec).
struct PeerPlan {
  CUdevice sd = -1, dd = -1, xd = -1, exec = -1;
  bool push = false;
  CUstream eff = nullptr;
  CUdeviceptr dstShift = 0, srcShift = 0;  // modular: mapping base - allocation base
};

// A copy touching [dlo, dhi) on one card and [slo, shi) on another, one side the layer's memory (g_mu held). False: not
// through VRAMShare (no layer memory, one card, past an allocation, a hand-off while capturing, no mapping).
static bool plan_peer(CUdeviceptr dlo, CUdeviceptr dhi, CUdeviceptr slo, CUdeviceptr shi, CUstream stream, bool async,
                      bool ptsz, PeerPlan* p) {
  if (!g_ipc || !g_peercopy || dhi <= dlo || shi <= slo) return false;
  auto di = malloc_at(dlo), si = malloc_at(slo);
  const bool dl = di != g_malloc.end(), sl = si != g_malloc.end();
  if (!dl && !sl) return false;
  p->dd = dl ? di->second.dev : ptr_device(dlo);
  p->sd = sl ? si->second.dev : ptr_device(slo);
  if (p->dd < 0 || p->sd < 0 || p->dd == p->sd) return false;
  // two cards on two older Intel CPU sockets: NVIDIA's copy through host memory is the faster one (across_intel_ioh)
  if (g_mode < 2 && across_intel_ioh(p->sd, p->dd)) return false;
  if (dl && dhi > di->first + di->second.size) return false;  // runs past the allocation: the driver's business
  if (sl && shi > si->first + si->second.size) return false;
  p->eff = ptsz && stream == nullptr ? CU_STREAM_PER_THREAD : stream;
  p->xd = async ? stream_device(p->eff) : -1;
  if (async && p->xd < 0) return false;
  if (async && p->xd == p->sd && dl) p->push = true;
  else if (async && p->xd == p->dd && sl && may_pull(p->sd, p->dd)) p->push = false;
  else if (async && capturing(p->eff)) return false;  // a hand-off between cards cannot be captured
  else p->push = dl;
  p->exec = p->push ? p->sd : p->dd;
  // When the chosen side's allocation cannot be mapped on the other card (a GTX 10 card shares only a 256 MB window),
  // the other direction: the destination reads, or the source writes (a GTX 1070 Ti read an RTX 3060 at 2.9 GB/s).
  if (p->push) {
    CUdeviceptr b = peer_map(di->second, p->sd);
    if (b) {
      p->dstShift = b - di->first;
    } else if (sl && !(async && p->xd != p->dd && capturing(p->eff)) && (b = peer_map(si->second, p->dd))) {
      p->push = false;
      p->exec = p->dd;
      p->srcShift = b - si->first;
    } else {
      return false;
    }
  } else {
    CUdeviceptr b = peer_map(si->second, p->dd);
    if (b) {
      p->srcShift = b - si->first;
    } else if (dl && !(async && p->xd != p->sd && capturing(p->eff)) && (b = peer_map(di->second, p->sd))) {
      p->push = true;
      p->exec = p->sd;
      p->dstShift = b - di->first;
    } else {
      return false;
    }
  }
  static std::map<std::tuple<int, int, int>, bool> told;
  if (g_debug && !told[std::make_tuple((int)p->sd, (int)p->dd, (int)p->push)]) {
    told[std::make_tuple((int)p->sd, (int)p->dd, (int)p->push)] = true;
    dbg("copies card %d -> card %d: %s on card %d through VRAMShare%s", (int)p->sd, (int)p->dd,
        p->push ? "pushed" : "pulled", (int)p->exec, async && p->xd != p->exec ? " (after a hand-off from the program's stream)" : "");
  }
  return true;
}

// Runs a planned copy: `issue(stream)` makes the copy (with the shifted pointers) on exec's stream. Async: on the
// program's stream when it is exec's, else on the layer's stream on exec with events before and after; sync: ordered
// against all work of both cards and the current one, as cudaMemcpyPeer is, and done on return (g_mu held).
// An error return means no copy was queued: the callers then make it the driver's way. Once the copy is queued, a
// failure to order the program's stream after it is made good by waiting for the copy here (queue 375 b: the error
// went back, and the driver's copy ran beside the queued one, which nothing waited for).
template <class F>
static CUresult run_peer(const PeerPlan& p, bool async, F issue) {
  CUresult r;
  if (async && p.xd == p.exec) {
    OnDevice on(p.exec);
    if (!on.ok) return CUDA_ERROR_INVALID_CONTEXT;
    if ((r = issue(p.eff)) != CUDA_SUCCESS)
      dbg("copy card %d -> card %d on card %d's stream%s: %d", (int)p.sd, (int)p.dd, (int)p.exec,
          capturing(p.eff) ? " (being captured)" : "", (int)r);
    return r;
  }
  CardStream* cs = card_stream(p.exec);
  if (!cs) return CUDA_ERROR_NOT_SUPPORTED;
  if (async) {
    CardStream* xs = card_stream(p.xd);
    if (!xs) return CUDA_ERROR_NOT_SUPPORTED;
    {
      OnDevice on(p.xd);
      if (!on.ok) return CUDA_ERROR_INVALID_CONTEXT;
      if ((r = r_eventRecord(xs->in, p.eff)) != CUDA_SUCCESS) {
        dbg("hand-off: event on card %d's stream %p failed (%d)", (int)p.xd, (void*)p.eff, (int)r);
        return r;
      }
    }
    {
      OnDevice on(p.exec);
      if (!on.ok) return CUDA_ERROR_INVALID_CONTEXT;
      if ((r = r_streamWaitEvent(cs->s, xs->in, 0)) != CUDA_SUCCESS || (r = issue(cs->s)) != CUDA_SUCCESS) {
        dbg("hand-off: the copy on card %d failed (%d)", (int)p.exec, (int)r);
        return r;
      }
      if ((r = r_eventRecord(cs->out, cs->s)) != CUDA_SUCCESS) {  // queued, but nothing to wait on: wait here
        dbg("hand-off: event after the copy on card %d failed (%d): waited for the copy", (int)p.exec, (int)r);
        return r_streamSync(cs->s) == CUDA_SUCCESS ? CUDA_SUCCESS : r;
      }
    }
    bool waited = false;
    {
      OnDevice back(p.xd);
      waited = back.ok && (r = r_streamWaitEvent(p.eff, cs->out, 0)) == CUDA_SUCCESS;
    }
    if (!waited) {
      dbg("hand-off: card %d's stream waiting for the copy failed (%d): waited for the copy", (int)p.xd, (int)r);
      return r_eventSync && r_eventSync(cs->out) == CUDA_SUCCESS ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
    }
    return CUDA_SUCCESS;
  }
  CUdevice cur = current_device();
  if (cur >= 0 && cur != p.sd && cur != p.dd) sync_card(cur);
  sync_card(p.sd);
  sync_card(p.dd);
  OnDevice on(p.exec);
  if (!on.ok) return CUDA_ERROR_INVALID_CONTEXT;
  if ((r = issue(cs->s)) != CUDA_SUCCESS) return r;
  return r_streamSync(cs->s);
}

// The bounce (queue 318): a copy between two cards with neither side the layer's memory (NVIDIA's own: cudaMallocAsync
// from NVIDIA's pool, or anything the layer did not allocate), which the driver would stage through system RAM. The
// source card's engine pushes each chunk through VRAMShare into a buffer of the layer's on the destination card, whose
// engine copies it on into the destination: one more copy on the destination card (hundreds of GB/s) for the hop between
// the cards at VRAMShare's speed. The buffer has 4 slots of 32 MiB (128 MiB on the destination card per direction),
// used in turn across copies, so a copy of many tensors one after another (a model's block) does not wait for the
// destination's copy of the last tensor before pushing the next. Through the bounce SeedVR2's prefetched blocks still
// came 15 % later than over real P2P (queue 319; 2, 4 and 8 slots alike); with PyTorch's native allocator the copies
// go straight into the layer's memory and match real P2P.
struct Bounce {
  CUdeviceptr local = 0, mapped = 0;    // the buffer on the destination card; it mapped on the source card
  std::vector<CUevent> filled, freed;   // per slot: filled recorded on the source card, freed on the destination card
  int next = 0;                         // the slot the next chunk takes
  bool ok = false;
};
static const size_t kBounceMin = 32ull << 10;  // smaller copies: the driver's staging is a few microseconds quicker
// A copy within one card on `st`. CUDA runs those as a kernel, which waits for the program's kernels on that card (a
// long attention kernel holds every SM): asked to overlap with computation (cuMemcpyBatchAsync's flag, CUDA 13), the
// driver uses a copy engine instead (queue 319). Off by default (VRAMSHARE_CUDA_CECOPY=1): SeedVR2's prefetched blocks
// came 3 % sooner with it, but PyTorch's blocking copies also arrive here as asynchronous ones, and the copy engine
// copies 3-25 % slower on a card that waits for the copy. Only for asynchronous copies (`overlap`); the plain copy
// where the driver has no such call.
static CUresult local_copy(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st, bool overlap) {
#if CUDA_VERSION >= 13000
  static bool off = false;
  if (overlap && g_cecopy && r_memcpyBatch && !off) {
    CUmemcpyAttributes a;
    memset(&a, 0, sizeof a);
    a.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    a.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
    size_t idx = 0;
    CUresult r = r_memcpyBatch(&d, &s, &n, 1, &a, &idx, 1, st);
    if (r == CUDA_SUCCESS) return r;
    off = true;
    dbg("cuMemcpyBatchAsync refused (%d): the bounce's copies on the destination card as plain copies", (int)r);
  }
#endif
  return r_dtodA(d, s, n, st);
}
static std::map<std::pair<int, int>, Bounce> g_bounces;
static Bounce* bounce_for(CUdevice sd, CUdevice dd) {  // made on first use, kept until a card is reset (g_mu held)
  const auto key = std::make_pair((int)sd, (int)dd);
  auto it = g_bounces.find(key);
  if (it != g_bounces.end()) return it->second.ok ? &it->second : nullptr;
  Bounce& b = g_bounces[key];  // a failed set-up stays failed: the driver's staging for this pair
  CardStream* ds = card_stream(dd);
  if (!ds || s2_alloc(dd, (size_t)g_bounce_slots * g_bounce_slot, &b.local) != CUDA_SUCCESS) return nullptr;
  b.filled.assign(g_bounce_slots, nullptr);
  b.freed.assign(g_bounce_slots, nullptr);
  auto mi = g_malloc.find(b.local);
  b.mapped = mi != g_malloc.end() ? peer_map(mi->second, sd) : 0;
  if (!b.mapped) return nullptr;
  {
    OnDevice on(sd);
    if (!on.ok) return nullptr;
    for (CUevent& e : b.filled)
      if (r_eventCreate(&e, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) return nullptr;
  }
  {
    OnDevice on(dd);
    if (!on.ok) return nullptr;
    for (CUevent& e : b.freed)
      if (r_eventCreate(&e, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS || r_eventRecord(e, ds->s) != CUDA_SUCCESS) return nullptr;
  }
  b.ok = true;
  dbg("copies card %d -> card %d with no side the layer's memory: through a %zu MiB buffer on card %d (the bounce)",
      (int)sd, (int)dd, ((size_t)g_bounce_slots * g_bounce_slot) >> 20, (int)dd);
  return &b;
}
// The bounce for n bytes (g_mu held). False: not done, nothing queued (the caller stages it through the driver); true:
// done, or failed with *res (work queued before a failure is waited for, so a staged retry cannot race it).
static bool bounce_copy(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream stream, bool async, bool ptsz, CUresult* res) {
  if (!g_ipc || !g_peercopy || !g_bounce || n < kBounceMin) return false;
  CUdevice t;
  uint64_t g;
  if (layer_mem(dst, &t, &g) || layer_mem(src, &t, &g)) return false;  // plan_peer's case, or past an allocation
  const CUdevice dd = ptr_device(dst), sd = ptr_device(src);
  if (dd < 0 || sd < 0 || dd == sd || !s2_pair(sd, dd)) return false;
  if (g_mode < 2 && across_intel_ioh(sd, dd)) return false;  // system RAM is the faster route there
  const CUstream eff = ptsz && stream == nullptr ? CU_STREAM_PER_THREAD : stream;
  CUdevice xd = -1;
  if (async && ((xd = stream_device(eff)) < 0 || capturing(eff))) return false;
  Bounce* b = bounce_for(sd, dd);
  CardStream* ss = card_stream(sd);
  CardStream* ds = card_stream(dd);
  CardStream* xs = async ? card_stream(xd) : nullptr;
  if (!b || !ss || !ds || (async && !xs)) return false;
  CUresult r = CUDA_SUCCESS;
  if (async) {  // the program's stream first: its earlier work done before the copy starts
    {
      OnDevice on(xd);
      if (!on.ok || r_eventRecord(xs->in, eff) != CUDA_SUCCESS) return false;
    }
    OnDevice on(sd);
    if (!on.ok || r_streamWaitEvent(ss->s, xs->in, 0) != CUDA_SUCCESS) return false;
  } else {      // as cudaMemcpyPeer: after all work of both cards and the current one
    CUdevice cur = current_device();
    if (cur >= 0 && cur != sd && cur != dd) sync_card(cur);
    sync_card(sd);
    sync_card(dd);
  }
  for (size_t off = 0, i = 0; off < n && r == CUDA_SUCCESS; off += g_bounce_slot, i++) {
    const size_t len = n - off < g_bounce_slot ? n - off : g_bounce_slot;
    const int k = b->next;
    b->next = (b->next + 1) % (int)b->filled.size();
    {
      OnDevice on(sd);  // the slot once the destination card has copied it out, then the push into it
      if (!on.ok) { r = CUDA_ERROR_INVALID_CONTEXT; break; }
      if ((r = r_streamWaitEvent(ss->s, b->freed[k], 0)) != CUDA_SUCCESS ||
          (r = r_dtodA(b->mapped + k * g_bounce_slot, src + off, len, ss->s)) != CUDA_SUCCESS ||
          (r = r_eventRecord(b->filled[k], ss->s)) != CUDA_SUCCESS)
        break;
    }
    OnDevice on(dd);  // once the slot is filled, on into the destination
    if (!on.ok) { r = CUDA_ERROR_INVALID_CONTEXT; break; }
    if ((r = r_streamWaitEvent(ds->s, b->filled[k], 0)) != CUDA_SUCCESS ||
        (r = local_copy(dst + off, b->local + k * g_bounce_slot, len, ds->s, async)) != CUDA_SUCCESS ||
        (r = r_eventRecord(b->freed[k], ds->s)) != CUDA_SUCCESS)
      break;
  }
  if (r == CUDA_SUCCESS) {
    OnDevice on(dd);
    if (!on.ok) r = CUDA_ERROR_INVALID_CONTEXT;
    else if (async) r = r_eventRecord(ds->out, ds->s);
    else r = r_streamSync(ds->s);
  }
  if (r == CUDA_SUCCESS && async) {
    OnDevice on(xd);
    r = on.ok ? r_streamWaitEvent(eff, ds->out, 0) : CUDA_ERROR_INVALID_CONTEXT;
  }
  if (r != CUDA_SUCCESS) {
    dbg("bounce card %d -> card %d failed (%d): waiting for both cards, then the driver's staging", (int)sd, (int)dd, (int)r);
    sync_card(sd);
    sync_card(dd);
    return false;
  }
  *res = r;
  return true;
}

// cudaDeviceReset of card d (cuDevicePrimaryCtxReset): CUDA destroys the card's context with everything made in it,
// but the layer's memory is Vulkan's and outlives it, and the layer kept streams, events and mappings of the old
// context: the next copy between the cards ran on a destroyed stream (a crash in NVIDIA's library), and the card's
// cudaMalloc memory stayed taken (queue 375 b). Before the reset, as CUDA does with its own: the card's cudaMalloc and
// cudaMallocAsync memory freed, its cudaIpc openings closed, the other cards' memory unmapped from it, its bounce
// buffers, stream and events let go. The program's own VMM allocations (cuMemCreate) stay as the program left them.
// (g_mu held)
static bool holds_card(CUdevice d) {
  for (auto& m : g_malloc) if (m.second.dev == d) return true;
  for (auto& m : g_peermaps) if (m.first.second == d) return true;
  for (auto& o : g_ipc_open) if (o.second.dev == d) return true;
  for (auto& b : g_bounces) if (b.first.first == d || b.first.second == d) return true;
  for (auto& ps : g_pools) for (auto& q : ps.second.pending) if (ps.first == d || q.evdev == d) return true;
  return g_card_streams.count(d) || g_spare_events.count(d);
}
static void release_card(CUdevice d) {
  g_peermap_failed.clear();  // a fresh context may map what the old one could not
  if (!holds_card(d)) {      // nothing of the card's: no context made just to wait on it
    g_primary.erase(d);
    return;
  }
  sync_card(d);
  for (auto& ps : g_pools) pool_reclaim(ps.second, true);  // events of d's streams, in any card's pool, done with
  g_pools.erase(d);
  for (auto it = g_pool_live.begin(); it != g_pool_live.end();) it = it->second.second == d ? g_pool_live.erase(it) : std::next(it);
  int bounces = 0, mallocs = 0, maps = 0, opens = 0;
  {
    OnDevice on(d);
    auto sp = g_spare_events.find(d);
    if (sp != g_spare_events.end()) {
      if (on.ok) for (CUevent e : sp->second) r_eventDestroy(e);
      g_spare_events.erase(sp);
    }
  }
  for (auto it = g_bounces.begin(); it != g_bounces.end();) {
    const CUdevice sd = it->first.first, dd = it->first.second;
    if (sd != d && dd != d) { ++it; continue; }
    Bounce& b = it->second;
    {
      OnDevice on(sd);
      if (on.ok) for (CUevent e : b.filled) if (e) r_eventDestroy(e);
    }
    {
      OnDevice on(dd);
      if (on.ok) for (CUevent e : b.freed) if (e) r_eventDestroy(e);
    }
    if (b.local && dd != d) s2_free(b.local);  // d's own memory goes below
    bounces++;
    it = g_bounces.erase(it);
  }
  std::vector<CUdeviceptr> mine;
  for (auto& m : g_malloc) if (m.second.dev == d) mine.push_back(m.first);
  for (CUdeviceptr b : mine) mallocs += s2_free(b) ? 1 : 0;
  for (auto it = g_peermaps.begin(); it != g_peermaps.end();) {
    if (it->first.second != d) { ++it; continue; }
    PeerMap pm = it->second;
    unmap_spans(pm.va, pm.spans, pm.size);
    for (const Span& x : pm.spans) r_cuMemRelease(x.h);
    for (PeerImport& pi : pm.imps) vs_import_release(pi);
    maps++;
    it = g_peermaps.erase(it);
  }
  for (auto it = g_ipc_open.begin(); it != g_ipc_open.end();) {
    if (it->second.dev != d) { ++it; continue; }
    IpcOpen o = it->second;
    unmap_spans(it->first, o.spans, o.asize);
    for (const Span& x : o.spans) r_cuMemRelease(x.h);
    for (PeerImport& pi : o.imps) vs_import_release(pi);
    opens++;
    it = g_ipc_open.erase(it);
  }
  auto cs = g_card_streams.find(d);
  if (cs != g_card_streams.end()) {
    OnDevice on(d);
    if (on.ok && cs->second.s) {
      r_eventDestroy(cs->second.in);
      r_eventDestroy(cs->second.out);
      r_streamDestroy(cs->second.s);
    }
    g_card_streams.erase(cs);
  }
  g_primary.erase(d);  // CUDA keeps the layer's hold on the context; a new one is made for the next use
  dbg("card %d reset: %d cudaMalloc allocations freed, %d mappings of other cards' memory, %d cudaIpc openings, "
      "%d bounce buffers let go", (int)d, mallocs, maps, opens, bounces);
}
VS_EXPORT CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
  if (!r_primReset) return CUDA_ERROR_NOT_SUPPORTED;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  release_card(dev);
  return r_primReset(dev);
}
VS_EXPORT CUresult cuDevicePrimaryCtxReset(CUdevice dev) {
  if (!r_primResetV1) return CUDA_ERROR_NOT_SUPPORTED;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  release_card(dev);
  return r_primResetV1(dev);
}

// n bytes from src to dst on two different cards, one of them the layer's memory, through VRAMShare's mappings: on
// `stream` for an async copy (ptsz: a 0 stream is the per-thread one), complete on return for a sync one. False: not
// done (the caller stages it through the driver).
static bool peer_copy(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream stream, bool async, bool ptsz) {
  if (!g_ipc || !g_peercopy || n == 0) return false;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  PeerPlan p;
  if (!plan_peer(dst, dst + n, src, src + n, stream, async, ptsz, &p)) {
    CUresult br;
    return bounce_copy(dst, src, n, stream, async, ptsz, &br) && br == CUDA_SUCCESS;  // neither side the layer's
  }
  const CUdeviceptr to = dst + p.dstShift, from = src + p.srcShift;
  return run_peer(p, async, [&](CUstream s) { return r_dtodA(to, from, n, s); }) == CUDA_SUCCESS;
}

// A copy or memset touching the layer's memory of card d while another card's context (or none) is current: CUDA
// refuses that on the layer's VMM memory ("invalid argument") where it lets NVIDIA's own cudaMalloc memory through, even
// on card d's own stream (queue 294: llama.cpp writes a batch's input into card 0 from host memory while card 1 was the
// last one set, and aborted). d >= 0 when its context should be current for the call, -1 when nothing changes: no
// layer memory, d already current, two cards' memory (the copies between cards below), or a stream of another card.
// On the legacy or per-thread stream (named, or the one a synchronous call uses), card d's context makes the call run on
// card d's stream of that kind, not the caller's: `order` then ties it to the caller's stream both ways, so that a
// program that waits on its own stream or card sees it done, and it sees the caller's earlier work (queue 375 a: it
// read stale data). Not while that stream is being captured into a graph: there the call stays as it was.
struct OwnerCall {
  CUdevice d = -1;
  bool order = false;
  CUstream cs = nullptr;  // the caller's stream: nullptr (legacy), CU_STREAM_LEGACY or CU_STREAM_PER_THREAD
};
static OwnerCall owner_to_push(CUdeviceptr a, CUdeviceptr b, CUstream s, bool async, bool ptsz) {
  OwnerCall o;
  if (!g_ipc) return o;
  CUdevice da = -1, db = -1;
  uint64_t g = 0;
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (!a || !layer_mem(a, &da, &g)) da = -1;
    if (!b || !layer_mem(b, &db, &g)) db = -1;
  }
  const CUdevice d = da >= 0 ? da : db;
  const CUdevice cur = current_device();
  if (d < 0 || (da >= 0 && db >= 0 && da != db) || cur == d) return o;
  const CUstream eff = async ? (ptsz && s == nullptr ? CU_STREAM_PER_THREAD : s) : (ptsz ? CU_STREAM_PER_THREAD : nullptr);
  const bool implicit = eff == nullptr || eff == CU_STREAM_LEGACY || eff == CU_STREAM_PER_THREAD;
  if (!implicit && stream_device(eff) != d) return o;
  o.d = d;
  if (implicit && cur >= 0 && !(eff != nullptr && eff != CU_STREAM_LEGACY && capturing(eff))) {
    o.order = true;
    o.cs = eff;
  }
  static bool told = false;
  if (!told) {
    told = true;
    dbg("a copy or memset in card %d's memory with card %d current: run with card %d's context (CUDA refuses it on the "
        "layer's memory otherwise)%s", (int)d, (int)cur, (int)d, o.order ? ", ordered with the caller's stream" : "");
  }
  return o;
}
// An event recorded on stream s of the current context, or nullptr.
static CUevent mark(CUstream s) {
  CUevent e = nullptr;
  if (!r_eventCreate || !r_eventRecord || r_eventCreate(&e, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) return nullptr;
  if (r_eventRecord(e, s) != CUDA_SUCCESS) {
    if (r_eventDestroy) r_eventDestroy(e);
    return nullptr;
  }
  return e;
}
static void unmark(CUevent e) {
  if (e && r_eventDestroy) r_eventDestroy(e);
}
// `call` with card d's context current when owner_to_push said so, ordered with the caller's stream when it said so.
// Where an event cannot be made, the stream is synchronized instead.
template <class F>
static CUresult owner_call(const OwnerCall& o, F call) {
  if (o.d < 0) return call();
  CUevent before = nullptr, after = nullptr;
  if (o.order && !(before = mark(o.cs)) && r_streamSync) r_streamSync(o.cs);  // the caller's context
  CUresult r;
  {
    OnDevice on(o.d);
    if (!on.ok) {
      unmark(before);
      return call();  // as without the layer: CUDA decides
    }
    if (before && r_streamWaitEvent) r_streamWaitEvent(o.cs, before, 0);
    r = call();
    if (r == CUDA_SUCCESS && o.order && !(after = mark(o.cs)) && r_streamSync) r = r_streamSync(o.cs);  // card d's
  }
  if (after && r_streamWaitEvent) r_streamWaitEvent(o.cs, after, 0);  // the caller's context again
  unmark(before);
  unmark(after);
  return r;
}
// A missing driver function: not supported.
#define OWNER_CALL(fn, oc, ...)                                          \
  do {                                                                   \
    if (!(fn)) return CUDA_ERROR_NOT_SUPPORTED;                          \
    return owner_call((oc), [&]() { return (fn)(__VA_ARGS__); });        \
  } while (0)

VS_EXPORT CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void* src, size_t n) {
  OWNER_CALL(r_htod, owner_to_push(dst, 0, nullptr, false, false), dst, src, n);
}
VS_EXPORT CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr dst, const void* src, size_t n) {
  OWNER_CALL(r_htod_ptds, owner_to_push(dst, 0, nullptr, false, true), dst, src, n);
}
VS_EXPORT CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void* src, size_t n, CUstream s) {
  OWNER_CALL(r_htodA, owner_to_push(dst, 0, s, true, false), dst, src, n, s);
}
VS_EXPORT CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr dst, const void* src, size_t n, CUstream s) {
  OWNER_CALL(r_htodA_ptsz, owner_to_push(dst, 0, s, true, true), dst, src, n, s);
}
VS_EXPORT CUresult cuMemcpyDtoH_v2(void* dst, CUdeviceptr src, size_t n) {
  OWNER_CALL(r_dtoh, owner_to_push(src, 0, nullptr, false, false), dst, src, n);
}
VS_EXPORT CUresult cuMemcpyDtoH_v2_ptds(void* dst, CUdeviceptr src, size_t n) {
  OWNER_CALL(r_dtoh_ptds, owner_to_push(src, 0, nullptr, false, true), dst, src, n);
}
VS_EXPORT CUresult cuMemcpyDtoHAsync_v2(void* dst, CUdeviceptr src, size_t n, CUstream s) {
  OWNER_CALL(r_dtohA, owner_to_push(src, 0, s, true, false), dst, src, n, s);
}
VS_EXPORT CUresult cuMemcpyDtoHAsync_v2_ptsz(void* dst, CUdeviceptr src, size_t n, CUstream s) {
  OWNER_CALL(r_dtohA_ptsz, owner_to_push(src, 0, s, true, true), dst, src, n, s);
}
VS_EXPORT CUresult cuMemsetD8_v2(CUdeviceptr d, unsigned char v, size_t n) {
  OWNER_CALL(r_setd8, owner_to_push(d, 0, nullptr, false, false), d, v, n);
}
VS_EXPORT CUresult cuMemsetD8_v2_ptds(CUdeviceptr d, unsigned char v, size_t n) {
  OWNER_CALL(r_setd8_ptds, owner_to_push(d, 0, nullptr, false, true), d, v, n);
}
VS_EXPORT CUresult cuMemsetD16_v2(CUdeviceptr d, unsigned short v, size_t n) {
  OWNER_CALL(r_setd16, owner_to_push(d, 0, nullptr, false, false), d, v, n);
}
VS_EXPORT CUresult cuMemsetD16_v2_ptds(CUdeviceptr d, unsigned short v, size_t n) {
  OWNER_CALL(r_setd16_ptds, owner_to_push(d, 0, nullptr, false, true), d, v, n);
}
VS_EXPORT CUresult cuMemsetD32_v2(CUdeviceptr d, unsigned int v, size_t n) {
  OWNER_CALL(r_setd32, owner_to_push(d, 0, nullptr, false, false), d, v, n);
}
VS_EXPORT CUresult cuMemsetD32_v2_ptds(CUdeviceptr d, unsigned int v, size_t n) {
  OWNER_CALL(r_setd32_ptds, owner_to_push(d, 0, nullptr, false, true), d, v, n);
}
VS_EXPORT CUresult cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, CUstream s) {
  OWNER_CALL(r_setd8A, owner_to_push(d, 0, s, true, false), d, v, n, s);
}
VS_EXPORT CUresult cuMemsetD8Async_ptsz(CUdeviceptr d, unsigned char v, size_t n, CUstream s) {
  OWNER_CALL(r_setd8A_ptsz, owner_to_push(d, 0, s, true, true), d, v, n, s);
}
VS_EXPORT CUresult cuMemsetD16Async(CUdeviceptr d, unsigned short v, size_t n, CUstream s) {
  OWNER_CALL(r_setd16A, owner_to_push(d, 0, s, true, false), d, v, n, s);
}
VS_EXPORT CUresult cuMemsetD16Async_ptsz(CUdeviceptr d, unsigned short v, size_t n, CUstream s) {
  OWNER_CALL(r_setd16A_ptsz, owner_to_push(d, 0, s, true, true), d, v, n, s);
}
VS_EXPORT CUresult cuMemsetD32Async(CUdeviceptr d, unsigned int v, size_t n, CUstream s) {
  OWNER_CALL(r_setd32A, owner_to_push(d, 0, s, true, false), d, v, n, s);
}
VS_EXPORT CUresult cuMemsetD32Async_ptsz(CUdeviceptr d, unsigned int v, size_t n, CUstream s) {
  OWNER_CALL(r_setd32A_ptsz, owner_to_push(d, 0, s, true, true), d, v, n, s);
}

// Copies between cards with the layer's memory on one side: stage 3, else the driver's staged peer copy (stage 2).
VS_EXPORT CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, nullptr, false, false) ? CUDA_SUCCESS : r_peer(dst, dc, src, sc, n);
  OWNER_CALL(r_dtod, owner_to_push(dst, src, nullptr, false, false), dst, src, n);
}
VS_EXPORT CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, nullptr, false, true) ? CUDA_SUCCESS : r_peer_ptds(dst, dc, src, sc, n);
  OWNER_CALL(r_dtod_ptds, owner_to_push(dst, src, nullptr, false, true), dst, src, n);
}
VS_EXPORT CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, nullptr, false, false) ? CUDA_SUCCESS : r_peer(dst, dc, src, sc, n);
  OWNER_CALL(r_cpy, owner_to_push(dst, src, nullptr, false, false), dst, src, n);
}
VS_EXPORT CUresult cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, nullptr, false, true) ? CUDA_SUCCESS : r_peer_ptds(dst, dc, src, sc, n);
  OWNER_CALL(r_cpy_ptds, owner_to_push(dst, src, nullptr, false, true), dst, src, n);
}
VS_EXPORT CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, s, true, false) ? CUDA_SUCCESS : r_peerA(dst, dc, src, sc, n, s);
  OWNER_CALL(r_dtodA, owner_to_push(dst, src, s, true, false), dst, src, n, s);
}
VS_EXPORT CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, s, true, true) ? CUDA_SUCCESS : r_peerA_ptsz(dst, dc, src, sc, n, s);
  OWNER_CALL(r_dtodA_ptsz, owner_to_push(dst, src, s, true, true), dst, src, n, s);
}
VS_EXPORT CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, s, true, false) ? CUDA_SUCCESS : r_peerA(dst, dc, src, sc, n, s);
  OWNER_CALL(r_cpyA, owner_to_push(dst, src, s, true, false), dst, src, n, s);
}
VS_EXPORT CUresult cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  CUcontext dc, sc;
  if (g_copyhook && needs_peer_copy(dst, src, &dc, &sc))
    return peer_copy(dst, src, n, s, true, true) ? CUDA_SUCCESS : r_peerA_ptsz(dst, dc, src, sc, n, s);
  OWNER_CALL(r_cpyA_ptsz, owner_to_push(dst, src, s, true, true), dst, src, n, s);
}
// CUDA's peer copy itself (cudaMemcpyPeer(Async): PyTorch's copy between cards without peer access)
VS_EXPORT CUresult cuMemcpyPeer(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc, size_t n) {
  if (g_copyhook && peer_copy(dst, src, n, nullptr, false, false)) return CUDA_SUCCESS;
  return r_peer(dst, dc, src, sc, n);
}
VS_EXPORT CUresult cuMemcpyPeer_ptds(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc, size_t n) {
  if (g_copyhook && peer_copy(dst, src, n, nullptr, false, true)) return CUDA_SUCCESS;
  return r_peer_ptds(dst, dc, src, sc, n);
}
VS_EXPORT CUresult cuMemcpyPeerAsync(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc, size_t n, CUstream s) {
  if (g_copyhook && peer_copy(dst, src, n, s, true, false)) return CUDA_SUCCESS;
  return r_peerA(dst, dc, src, sc, n, s);
}
VS_EXPORT CUresult cuMemcpyPeerAsync_ptsz(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc, size_t n,
                                          CUstream s) {
  if (g_copyhook && peer_copy(dst, src, n, s, true, true)) return CUDA_SUCCESS;
  return r_peerA_ptsz(dst, dc, src, sc, n, s);
}

// ---------------------------------------------------------------------------------------------------------------
// 2D / 3D / batched copies between cards: through stage 3's mappings; where that cannot be, a 2D / 3D copy
// goes to the driver's 3D peer copy (staged), which takes VMM memory between cards as cuMemcpyPeer does.

static bool dev_type(CUmemorytype t) { return t == CU_MEMORYTYPE_DEVICE || t == CU_MEMORYTYPE_UNIFIED; }
// The bytes a pitched copy touches: [*lo, *hi).
static void span3(CUdeviceptr base, size_t x, size_t y, size_t z, size_t pitch, size_t height, size_t w, size_t h,
                  size_t d, CUdeviceptr* lo, CUdeviceptr* hi) {
  if (d > 1 && height == 0) height = h;
  *lo = base + (z * height + y) * pitch + x;
  *hi = *lo + ((d ? d - 1 : 0) * height + (h ? h - 1 : 0)) * pitch + w;
}
// Is this a copy between two cards with the layer's memory on one side (the driver refuses those as plain copies)?
static bool cross_layer(CUdeviceptr dst, CUdeviceptr src, CUcontext* dc, CUcontext* sc) {
  return g_copyhook && needs_peer_copy(dst, src, dc, sc);
}

// One 3D description for 2D, 3D and 3D peer copies between device pointers.
static CUresult copy3d_common(CUDA_MEMCPY3D t, CUstream stream, bool async, bool ptsz, bool* handled) {
  *handled = false;
  if (!g_copyhook || !dev_type(t.srcMemoryType) || !dev_type(t.dstMemoryType) || !t.WidthInBytes || !t.Height) return CUDA_SUCCESS;
  if (t.Depth == 0) t.Depth = 1;
  CUdeviceptr dlo, dhi, slo, shi;
  span3(t.dstDevice, t.dstXInBytes, t.dstY, t.dstZ, t.dstPitch, t.dstHeight, t.WidthInBytes, t.Height, t.Depth, &dlo, &dhi);
  span3(t.srcDevice, t.srcXInBytes, t.srcY, t.srcZ, t.srcPitch, t.srcHeight, t.WidthInBytes, t.Height, t.Depth, &slo, &shi);
  CUcontext dc = nullptr, sc = nullptr;
  if (!cross_layer(dlo, slo, &dc, &sc)) return CUDA_SUCCESS;  // not ours: the caller passes it on
  *handled = true;
  {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    PeerPlan p;
    if (plan_peer(dlo, dhi, slo, shi, stream, async, ptsz, &p)) {
      CUDA_MEMCPY3D x = t;
      x.dstDevice += p.dstShift;
      x.srcDevice += p.srcShift;
      x.dstMemoryType = x.srcMemoryType = CU_MEMORYTYPE_DEVICE;
      if (x.dstHeight == 0) x.dstHeight = x.Height;
      if (x.srcHeight == 0) x.srcHeight = x.Height;
      CUresult r = run_peer(p, async, [&](CUstream st) { return r_3dA(&x, st); });
      if (r == CUDA_SUCCESS) return r;
      dbg("3D copy through VRAMShare failed (%d): staged by the driver", (int)r);
    }
  }
  CUDA_MEMCPY3D_PEER q;
  memset(&q, 0, sizeof q);
  q.srcXInBytes = t.srcXInBytes; q.srcY = t.srcY; q.srcZ = t.srcZ; q.srcLOD = t.srcLOD;
  q.srcMemoryType = CU_MEMORYTYPE_DEVICE; q.srcDevice = t.srcDevice; q.srcContext = sc;
  q.srcPitch = t.srcPitch; q.srcHeight = t.srcHeight ? t.srcHeight : t.Height;
  q.dstXInBytes = t.dstXInBytes; q.dstY = t.dstY; q.dstZ = t.dstZ; q.dstLOD = t.dstLOD;
  q.dstMemoryType = CU_MEMORYTYPE_DEVICE; q.dstDevice = t.dstDevice; q.dstContext = dc;
  q.dstPitch = t.dstPitch; q.dstHeight = t.dstHeight ? t.dstHeight : t.Height;
  q.WidthInBytes = t.WidthInBytes; q.Height = t.Height; q.Depth = t.Depth;
  if (async) return ptsz ? r_3dpA_ptsz(&q, stream) : r_3dpA(&q, stream);
  return ptsz ? r_3dp_ptds(&q) : r_3dp(&q);
}
static CUDA_MEMCPY3D from2d(const CUDA_MEMCPY2D* c) {
  CUDA_MEMCPY3D t;
  memset(&t, 0, sizeof t);
  t.srcXInBytes = c->srcXInBytes; t.srcY = c->srcY; t.srcMemoryType = c->srcMemoryType; t.srcHost = c->srcHost;
  t.srcDevice = c->srcDevice; t.srcArray = c->srcArray; t.srcPitch = c->srcPitch;
  t.dstXInBytes = c->dstXInBytes; t.dstY = c->dstY; t.dstMemoryType = c->dstMemoryType; t.dstHost = c->dstHost;
  t.dstDevice = c->dstDevice; t.dstArray = c->dstArray; t.dstPitch = c->dstPitch;
  t.WidthInBytes = c->WidthInBytes; t.Height = c->Height; t.Depth = 1;
  return t;
}
static CUDA_MEMCPY3D from3dpeer(const CUDA_MEMCPY3D_PEER* c) {
  CUDA_MEMCPY3D t;
  memset(&t, 0, sizeof t);
  t.srcXInBytes = c->srcXInBytes; t.srcY = c->srcY; t.srcZ = c->srcZ; t.srcLOD = c->srcLOD;
  t.srcMemoryType = c->srcMemoryType; t.srcHost = c->srcHost; t.srcDevice = c->srcDevice; t.srcArray = c->srcArray;
  t.srcPitch = c->srcPitch; t.srcHeight = c->srcHeight;
  t.dstXInBytes = c->dstXInBytes; t.dstY = c->dstY; t.dstZ = c->dstZ; t.dstLOD = c->dstLOD;
  t.dstMemoryType = c->dstMemoryType; t.dstHost = c->dstHost; t.dstDevice = c->dstDevice; t.dstArray = c->dstArray;
  t.dstPitch = c->dstPitch; t.dstHeight = c->dstHeight;
  t.WidthInBytes = c->WidthInBytes; t.Height = c->Height; t.Depth = c->Depth;
  return t;
}

static CUresult copy2d(const CUDA_MEMCPY2D* c, CUstream s, bool async, bool ptsz, bool* h) {
  *h = false;
  return c ? copy3d_common(from2d(c), s, async, ptsz, h) : CUDA_SUCCESS;
}
VS_EXPORT CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D* c) {
  bool h; CUresult r = copy2d(c, nullptr, false, false, &h); return h ? r : r_2d(c);
}
VS_EXPORT CUresult cuMemcpy2D_v2_ptds(const CUDA_MEMCPY2D* c) {
  bool h; CUresult r = copy2d(c, nullptr, false, true, &h); return h ? r : r_2d_ptds(c);
}
VS_EXPORT CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* c) {
  bool h; CUresult r = copy2d(c, nullptr, false, false, &h); return h ? r : r_2du(c);
}
VS_EXPORT CUresult cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D* c) {
  bool h; CUresult r = copy2d(c, nullptr, false, true, &h); return h ? r : r_2du_ptds(c);
}
VS_EXPORT CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* c, CUstream s) {
  bool h; CUresult r = copy2d(c, s, true, false, &h); return h ? r : r_2dA(c, s);
}
VS_EXPORT CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D* c, CUstream s) {
  bool h; CUresult r = copy2d(c, s, true, true, &h); return h ? r : r_2dA_ptsz(c, s);
}

VS_EXPORT CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D* c) {
  bool h = false;
  if (c) { CUresult r = copy3d_common(*c, nullptr, false, false, &h); if (h) return r; }
  return r_3d(c);
}
VS_EXPORT CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D* c) {
  bool h = false;
  if (c) { CUresult r = copy3d_common(*c, nullptr, false, true, &h); if (h) return r; }
  return r_3d_ptds(c);
}
VS_EXPORT CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* c, CUstream s) {
  bool h = false;
  if (c) { CUresult r = copy3d_common(*c, s, true, false, &h); if (h) return r; }
  return r_3dA(c, s);
}
VS_EXPORT CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D* c, CUstream s) {
  bool h = false;
  if (c) { CUresult r = copy3d_common(*c, s, true, true, &h); if (h) return r; }
  return r_3dA_ptsz(c, s);
}
// 3D peer copies: through the mappings when possible, else NVIDIA's (it stages them itself)
static CUresult peer3d(const CUDA_MEMCPY3D_PEER* c, CUstream s, bool async, bool ptsz, bool* handled) {
  *handled = false;
  if (!c || !g_copyhook || !dev_type(c->srcMemoryType) || !dev_type(c->dstMemoryType) || !c->WidthInBytes || !c->Height)
    return CUDA_SUCCESS;
  CUDA_MEMCPY3D t = from3dpeer(c);
  if (t.Depth == 0) t.Depth = 1;
  CUdeviceptr dlo, dhi, slo, shi;
  span3(t.dstDevice, t.dstXInBytes, t.dstY, t.dstZ, t.dstPitch, t.dstHeight, t.WidthInBytes, t.Height, t.Depth, &dlo, &dhi);
  span3(t.srcDevice, t.srcXInBytes, t.srcY, t.srcZ, t.srcPitch, t.srcHeight, t.WidthInBytes, t.Height, t.Depth, &slo, &shi);
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  PeerPlan p;
  if (!plan_peer(dlo, dhi, slo, shi, s, async, ptsz, &p)) return CUDA_SUCCESS;
  t.dstDevice += p.dstShift;
  t.srcDevice += p.srcShift;
  t.dstMemoryType = t.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  if (t.dstHeight == 0) t.dstHeight = t.Height;
  if (t.srcHeight == 0) t.srcHeight = t.Height;
  CUresult r = run_peer(p, async, [&](CUstream st) { return r_3dA(&t, st); });
  if (r == CUDA_SUCCESS) *handled = true;
  return r;
}
VS_EXPORT CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER* c) {
  bool h; CUresult r = peer3d(c, nullptr, false, false, &h); return h ? r : r_3dp(c);
}
VS_EXPORT CUresult cuMemcpy3DPeer_ptds(const CUDA_MEMCPY3D_PEER* c) {
  bool h; CUresult r = peer3d(c, nullptr, false, true, &h); return h ? r : r_3dp_ptds(c);
}
VS_EXPORT CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER* c, CUstream s) {
  bool h; CUresult r = peer3d(c, s, true, false, &h); return h ? r : r_3dpA(c, s);
}
VS_EXPORT CUresult cuMemcpy3DPeerAsync_ptsz(const CUDA_MEMCPY3D_PEER* c, CUstream s) {
  bool h; CUresult r = peer3d(c, s, true, true, &h); return h ? r : r_3dpA_ptsz(c, s);
}

// Batched copies: an item between cards with the layer's memory on one side is shifted in place when it can run on the
// stream's own card; else it is made on its own before the batch (a batch's copies are not ordered among themselves).
// The batch passed on keeps the other items, with the attribute ranges renumbered. *map: new index -> old index.
static CUresult batch_prepare(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count, size_t* attrsIdxs,
                              size_t numAttrs, CUstream stream, bool ptsz, std::vector<CUdeviceptr>& d,
                              std::vector<CUdeviceptr>& sv, std::vector<size_t>& n, std::vector<size_t>& idx,
                              std::vector<size_t>& map, bool* changed) {
  *changed = false;
  if (!g_copyhook || !dsts || !srcs || !sizes) return CUDA_SUCCESS;
  std::vector<char> keep(count, 1);
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  for (size_t i = 0; i < count; i++) {
    CUcontext dc, sc;
    if (!sizes[i] || !needs_peer_copy(dsts[i], srcs[i], &dc, &sc)) continue;
    PeerPlan p;
    if (!plan_peer(dsts[i], dsts[i] + sizes[i], srcs[i], srcs[i] + sizes[i], stream, true, ptsz, &p)) {
      CUresult r = (ptsz ? r_peerA_ptsz : r_peerA)(dsts[i], dc, srcs[i], sc, sizes[i], stream);  // staged
      if (r != CUDA_SUCCESS) return r;
      keep[i] = 0;
      *changed = true;
      continue;
    }
    if (p.xd == p.exec) {  // stays in the batch, shifted
      if (!*changed) { d.assign(dsts, dsts + count); sv.assign(srcs, srcs + count); }
      *changed = true;
      d[i] = dsts[i] + p.dstShift;
      sv[i] = srcs[i] + p.srcShift;
      continue;
    }
    const CUdeviceptr to = dsts[i] + p.dstShift, from = srcs[i] + p.srcShift;
    const size_t len = sizes[i];
    CUresult r = run_peer(p, true, [&](CUstream st) { return r_dtodA(to, from, len, st); });
    if (r != CUDA_SUCCESS) {
      dbg("batch item %zu: card %d -> %d on card %d after a hand-off from card %d failed (%d)", i, (int)p.sd, (int)p.dd,
          (int)p.exec, (int)p.xd, (int)r);
      return r;
    }
    keep[i] = 0;
    *changed = true;
  }
  if (!*changed) return CUDA_SUCCESS;
  if (d.empty()) { d.assign(dsts, dsts + count); sv.assign(srcs, srcs + count); }
  std::vector<CUdeviceptr> d2, s2;
  std::vector<size_t> before(count + 1, 0);
  for (size_t i = 0; i < count; i++) {
    before[i + 1] = before[i] + keep[i];
    if (keep[i]) { d2.push_back(d[i]); s2.push_back(sv[i]); n.push_back(sizes[i]); map.push_back(i); }
  }
  d.swap(d2);
  sv.swap(s2);
  for (size_t k = 0; k < numAttrs && attrsIdxs; k++) idx.push_back(before[attrsIdxs[k] < count ? attrsIdxs[k] : count]);
  return CUDA_SUCCESS;
}
static CUresult batch_v2(BatchV2Fn real, CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                         CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs, CUstream s, bool ptsz) {
  std::vector<CUdeviceptr> d, sv;
  std::vector<size_t> n, idx, map;
  bool changed = false;
  CUresult r = batch_prepare(dsts, srcs, sizes, count, attrsIdxs, numAttrs, s, ptsz, d, sv, n, idx, map, &changed);
  if (r != CUDA_SUCCESS) {
    dbg("batch of %zu: preparing failed (%d)", count, (int)r);
    return r;
  }
  if (!changed) return real(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, s);
  if (d.empty()) {
    dbg("batch of %zu: every copy made through VRAMShare", count);
    return CUDA_SUCCESS;
  }
  r = real(d.data(), sv.data(), n.data(), d.size(), attrs, idx.empty() ? attrsIdxs : idx.data(), numAttrs, s);
  dbg("batch of %zu: %zu passed on to NVIDIA (%d)", count, d.size(), (int)r);
  return r;
}
static CUresult batch_v1(BatchV1Fn real, CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                         CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs, size_t* failIdx, CUstream s,
                         bool ptsz) {
  std::vector<CUdeviceptr> d, sv;
  std::vector<size_t> n, idx, map;
  bool changed = false;
  CUresult r = batch_prepare(dsts, srcs, sizes, count, attrsIdxs, numAttrs, s, ptsz, d, sv, n, idx, map, &changed);
  if (r != CUDA_SUCCESS) return r;
  if (!changed) return real(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, s);
  if (d.empty()) { if (failIdx) *failIdx = SIZE_MAX; return CUDA_SUCCESS; }
  size_t f = SIZE_MAX;
  r = real(d.data(), sv.data(), n.data(), d.size(), attrs, idx.empty() ? attrsIdxs : idx.data(), numAttrs, &f, s);
  if (failIdx) *failIdx = f < map.size() ? map[f] : f;
  return r;
}
VS_EXPORT CUresult cuMemcpyBatchAsync_v2(CUdeviceptr* d, CUdeviceptr* sr, size_t* n, size_t c, CUmemcpyAttributes* a,
                                         size_t* ai, size_t na, CUstream s) {
  return batch_v2(r_batch2, d, sr, n, c, a, ai, na, s, false);
}
VS_EXPORT CUresult cuMemcpyBatchAsync_v2_ptsz(CUdeviceptr* d, CUdeviceptr* sr, size_t* n, size_t c, CUmemcpyAttributes* a,
                                              size_t* ai, size_t na, CUstream s) {
  return batch_v2(r_batch2_ptsz, d, sr, n, c, a, ai, na, s, true);
}
// The first versions (CUDA 12.8-12.9, with failIdx) under their own names (cuda.h maps the plain names to _v2).
extern "C" __attribute__((visibility("default"), noinline)) CUresult vs_batch1(
    CUdeviceptr* d, CUdeviceptr* sr, size_t* n, size_t c, CUmemcpyAttributes* a, size_t* ai, size_t na, size_t* f,
    CUstream s) __asm__("cuMemcpyBatchAsync");
CUresult vs_batch1(CUdeviceptr* d, CUdeviceptr* sr, size_t* n, size_t c, CUmemcpyAttributes* a, size_t* ai, size_t na,
                   size_t* f, CUstream s) {
  return batch_v1(r_batch1, d, sr, n, c, a, ai, na, f, s, false);
}
extern "C" __attribute__((visibility("default"), noinline)) CUresult vs_batch1_ptsz(
    CUdeviceptr* d, CUdeviceptr* sr, size_t* n, size_t c, CUmemcpyAttributes* a, size_t* ai, size_t na, size_t* f,
    CUstream s) __asm__("cuMemcpyBatchAsync_ptsz");
CUresult vs_batch1_ptsz(CUdeviceptr* d, CUdeviceptr* sr, size_t* n, size_t c, CUmemcpyAttributes* a, size_t* ai,
                        size_t na, size_t* f, CUstream s) {
  return batch_v1(r_batch1_ptsz, d, sr, n, c, a, ai, na, f, s, true);
}

// 3D batches: pointer-to-pointer items between cards as above (rowLength / layerHeight in bytes; 0: the extent's)
static CUresult b3d_prepare(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* ops, CUstream stream, bool ptsz,
                            std::vector<CUDA_MEMCPY3D_BATCH_OP>& kept, std::vector<size_t>& map, bool* changed) {
  *changed = false;
  if (!g_copyhook || !ops) return CUDA_SUCCESS;
  std::lock_guard<std::recursive_mutex> lk(g_mu);
  std::vector<CUDA_MEMCPY3D_BATCH_OP> v(ops, ops + numOps);
  std::vector<char> keep(numOps, 1);
  for (size_t i = 0; i < numOps; i++) {
    CUDA_MEMCPY3D_BATCH_OP& o = v[i];
    if (o.src.type != CU_MEMCPY_OPERAND_TYPE_POINTER || o.dst.type != CU_MEMCPY_OPERAND_TYPE_POINTER) continue;
    const size_t w = o.extent.width, h = o.extent.height ? o.extent.height : 1, dep = o.extent.depth ? o.extent.depth : 1;
    const size_t sp = o.src.op.ptr.rowLength ? o.src.op.ptr.rowLength : w, dp = o.dst.op.ptr.rowLength ? o.dst.op.ptr.rowLength : w;
    const size_t sh = o.src.op.ptr.layerHeight ? o.src.op.ptr.layerHeight : h, dh = o.dst.op.ptr.layerHeight ? o.dst.op.ptr.layerHeight : h;
    CUdeviceptr dlo, dhi, slo, shi;
    span3(o.dst.op.ptr.ptr, 0, 0, 0, dp, dh, w, h, dep, &dlo, &dhi);
    span3(o.src.op.ptr.ptr, 0, 0, 0, sp, sh, w, h, dep, &slo, &shi);
    CUcontext dc, sc;
    if (!w || !needs_peer_copy(dlo, slo, &dc, &sc)) continue;
    PeerPlan p;
    if (!plan_peer(dlo, dhi, slo, shi, stream, true, ptsz, &p)) {  // the driver's staged 3D peer copy, on its own
      CUDA_MEMCPY3D_PEER q;
      memset(&q, 0, sizeof q);
      q.srcMemoryType = q.dstMemoryType = CU_MEMORYTYPE_DEVICE;
      q.srcDevice = o.src.op.ptr.ptr; q.srcContext = sc; q.srcPitch = sp; q.srcHeight = sh;
      q.dstDevice = o.dst.op.ptr.ptr; q.dstContext = dc; q.dstPitch = dp; q.dstHeight = dh;
      q.WidthInBytes = w; q.Height = h; q.Depth = dep;
      CUresult r = ptsz ? r_3dpA_ptsz(&q, stream) : r_3dpA(&q, stream);
      if (r != CUDA_SUCCESS) return r;
      keep[i] = 0;
      *changed = true;
      continue;
    }
    if (p.xd == p.exec) {
      o.dst.op.ptr.ptr += p.dstShift;
      o.src.op.ptr.ptr += p.srcShift;
      *changed = true;
      continue;
    }
    CUDA_MEMCPY3D t;
    memset(&t, 0, sizeof t);
    t.srcMemoryType = t.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    t.srcDevice = o.src.op.ptr.ptr + p.srcShift; t.srcPitch = sp; t.srcHeight = sh;
    t.dstDevice = o.dst.op.ptr.ptr + p.dstShift; t.dstPitch = dp; t.dstHeight = dh;
    t.WidthInBytes = w; t.Height = h; t.Depth = dep;
    CUresult r = run_peer(p, true, [&](CUstream st) { return r_3dA(&t, st); });
    if (r != CUDA_SUCCESS) return r;
    keep[i] = 0;
    *changed = true;
  }
  if (!*changed) return CUDA_SUCCESS;
  for (size_t i = 0; i < numOps; i++)
    if (keep[i]) { kept.push_back(v[i]); map.push_back(i); }
  return CUDA_SUCCESS;
}
VS_EXPORT CUresult cuMemcpy3DBatchAsync_v2(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* ops, unsigned long long flags, CUstream s) {
  std::vector<CUDA_MEMCPY3D_BATCH_OP> k; std::vector<size_t> m; bool ch = false;
  CUresult r = b3d_prepare(numOps, ops, s, false, k, m, &ch);
  if (r != CUDA_SUCCESS) return r;
  if (!ch) return r_b3d2(numOps, ops, flags, s);
  return k.empty() ? CUDA_SUCCESS : r_b3d2(k.size(), k.data(), flags, s);
}
VS_EXPORT CUresult cuMemcpy3DBatchAsync_v2_ptsz(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* ops, unsigned long long flags, CUstream s) {
  std::vector<CUDA_MEMCPY3D_BATCH_OP> k; std::vector<size_t> m; bool ch = false;
  CUresult r = b3d_prepare(numOps, ops, s, true, k, m, &ch);
  if (r != CUDA_SUCCESS) return r;
  if (!ch) return r_b3d2_ptsz(numOps, ops, flags, s);
  return k.empty() ? CUDA_SUCCESS : r_b3d2_ptsz(k.size(), k.data(), flags, s);
}
extern "C" __attribute__((visibility("default"), noinline)) CUresult vs_b3d1(
    size_t numOps, CUDA_MEMCPY3D_BATCH_OP* ops, size_t* f, unsigned long long flags, CUstream s) __asm__("cuMemcpy3DBatchAsync");
CUresult vs_b3d1(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* ops, size_t* f, unsigned long long flags, CUstream s) {
  std::vector<CUDA_MEMCPY3D_BATCH_OP> k; std::vector<size_t> m; bool ch = false;
  CUresult r = b3d_prepare(numOps, ops, s, false, k, m, &ch);
  if (r != CUDA_SUCCESS) return r;
  if (!ch) return r_b3d1(numOps, ops, f, flags, s);
  if (k.empty()) { if (f) *f = SIZE_MAX; return CUDA_SUCCESS; }
  size_t x = SIZE_MAX;
  r = r_b3d1(k.size(), k.data(), &x, flags, s);
  if (f) *f = x < m.size() ? m[x] : x;
  return r;
}
extern "C" __attribute__((visibility("default"), noinline)) CUresult vs_b3d1_ptsz(
    size_t numOps, CUDA_MEMCPY3D_BATCH_OP* ops, size_t* f, unsigned long long flags, CUstream s) __asm__("cuMemcpy3DBatchAsync_ptsz");
CUresult vs_b3d1_ptsz(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* ops, size_t* f, unsigned long long flags, CUstream s) {
  std::vector<CUDA_MEMCPY3D_BATCH_OP> k; std::vector<size_t> m; bool ch = false;
  CUresult r = b3d_prepare(numOps, ops, s, true, k, m, &ch);
  if (r != CUDA_SUCCESS) return r;
  if (!ch) return r_b3d1_ptsz(numOps, ops, f, flags, s);
  if (k.empty()) { if (f) *f = SIZE_MAX; return CUDA_SUCCESS; }
  size_t x = SIZE_MAX;
  r = r_b3d1_ptsz(k.size(), k.data(), &x, flags, s);
  if (f) *f = x < m.size() ? m[x] : x;
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
// cuGetProcAddress: the layer's calls for their names, NVIDIA's for every other

namespace {
// A returned function is replaced only when it is the very version the layer wraps (another version of the same name,
// should a driver add one, passes through untouched).
struct Hook { void* real; void* fn; };
void* hook_for(void* realFn);
}  // namespace

VS_EXPORT CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags,
                                       CUdriverProcAddressQueryResult* symbolStatus) {
  CUresult r = r_getProcV2(symbol, pfn, cudaVersion, flags, symbolStatus);
  if (r == CUDA_SUCCESS && pfn && *pfn) {
    void* h = hook_for(*pfn);
    if (g_debug && symbol && (strstr(symbol, "Peer") || strstr(symbol, "Ipc") || strstr(symbol, "MemAlloc")))
      dbg("cuGetProcAddress_v2(%s, %d, 0x%llx): %p, %s", symbol, cudaVersion, (unsigned long long)flags, *pfn,
          h ? "the layer's" : "NVIDIA's");
    if (h) *pfn = h;
  }
  return r;
}

VS_EXPORT CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags) {
  CUresult r = r_getProcV1(symbol, pfn, cudaVersion, flags);
  if (r == CUDA_SUCCESS && pfn && *pfn) {
    void* h = hook_for(*pfn);
    if (g_debug && symbol && (strstr(symbol, "Peer") || strstr(symbol, "Ipc") || strstr(symbol, "MemAlloc")))
      dbg("cuGetProcAddress(%s, %d, 0x%llx): %p, %s", symbol, cudaVersion, (unsigned long long)flags, *pfn,
          h ? "the layer's" : "NVIDIA's");
    if (h) *pfn = h;
  }
  return r;
}

namespace {
void* hook_for(void* realFn) {
  const Hook hooks[] = {
    {(void*)r_getProcV2, (void*)&cuGetProcAddress_v2},
    {(void*)r_getProcV1, (void*)&cuGetProcAddress},
    {(void*)r_cuDeviceCanAccessPeer, (void*)&cuDeviceCanAccessPeer},
    {(void*)r_cuDeviceGetP2PAttribute, (void*)&cuDeviceGetP2PAttribute},
    {(void*)r_cuCtxEnablePeerAccess, (void*)&cuCtxEnablePeerAccess},
    {(void*)r_cuCtxDisablePeerAccess, (void*)&cuCtxDisablePeerAccess},
    {(void*)r_cuMemCreate, (void*)&cuMemCreate},
    {(void*)r_cuMemRetainAllocationHandle, (void*)&cuMemRetainAllocationHandle},
    {(void*)r_cuMemRelease, (void*)&cuMemRelease},
    {(void*)r_cuMemExportToShareableHandle, (void*)&cuMemExportToShareableHandle},
    {(void*)r_cuMemImportFromShareableHandle, (void*)&cuMemImportFromShareableHandle},
    {(void*)r_cuMemMap, (void*)&cuMemMap},
    {(void*)r_cuMemUnmap, (void*)&cuMemUnmap},
    {(void*)r_cuMemSetAccess, (void*)&cuMemSetAccess},
    {(void*)r_cuMemGetAllocationPropertiesFromHandle, (void*)&cuMemGetAllocationPropertiesFromHandle},
    {(void*)r_cuMemAlloc_v2, (void*)&cuMemAlloc_v2},
    {(void*)r_cuMemFree_v2, (void*)&cuMemFree_v2},
    {(void*)r_cuMemGetAddressRange_v2, (void*)&cuMemGetAddressRange_v2},
    {(void*)r_cuPointerGetAttribute, (void*)&cuPointerGetAttribute},
    {(void*)r_ptrAttrs, (void*)&cuPointerGetAttributes},
    {(void*)r_cuIpcGetMemHandle, (void*)&cuIpcGetMemHandle},
    {(void*)r_cuIpcOpenMemHandle_v2, (void*)&cuIpcOpenMemHandle_v2},
    {r_ipcOpenV1, (void*)&cuIpcOpenMemHandle_v2},
    {(void*)r_cuIpcCloseMemHandle, (void*)&cuIpcCloseMemHandle},
    {(void*)r_primReset, (void*)&cuDevicePrimaryCtxReset_v2},
    {(void*)r_primResetV1, (void*)&cuDevicePrimaryCtxReset},
    {(void*)r_dtod, (void*)&cuMemcpyDtoD_v2},
    {(void*)r_dtod_ptds, (void*)&cuMemcpyDtoD_v2_ptds},
    {(void*)r_cpy, (void*)&cuMemcpy},
    {(void*)r_cpy_ptds, (void*)&cuMemcpy_ptds},
    {(void*)r_dtodA, (void*)&cuMemcpyDtoDAsync_v2},
    {(void*)r_dtodA_ptsz, (void*)&cuMemcpyDtoDAsync_v2_ptsz},
    {(void*)r_cpyA, (void*)&cuMemcpyAsync},
    {(void*)r_cpyA_ptsz, (void*)&cuMemcpyAsync_ptsz},
    {(void*)r_htod, (void*)&cuMemcpyHtoD_v2},
    {(void*)r_htod_ptds, (void*)&cuMemcpyHtoD_v2_ptds},
    {(void*)r_htodA, (void*)&cuMemcpyHtoDAsync_v2},
    {(void*)r_htodA_ptsz, (void*)&cuMemcpyHtoDAsync_v2_ptsz},
    {(void*)r_dtoh, (void*)&cuMemcpyDtoH_v2},
    {(void*)r_dtoh_ptds, (void*)&cuMemcpyDtoH_v2_ptds},
    {(void*)r_dtohA, (void*)&cuMemcpyDtoHAsync_v2},
    {(void*)r_dtohA_ptsz, (void*)&cuMemcpyDtoHAsync_v2_ptsz},
    {(void*)r_setd8, (void*)&cuMemsetD8_v2},
    {(void*)r_setd8_ptds, (void*)&cuMemsetD8_v2_ptds},
    {(void*)r_setd16, (void*)&cuMemsetD16_v2},
    {(void*)r_setd16_ptds, (void*)&cuMemsetD16_v2_ptds},
    {(void*)r_setd32, (void*)&cuMemsetD32_v2},
    {(void*)r_setd32_ptds, (void*)&cuMemsetD32_v2_ptds},
    {(void*)r_setd8A, (void*)&cuMemsetD8Async},
    {(void*)r_setd8A_ptsz, (void*)&cuMemsetD8Async_ptsz},
    {(void*)r_setd16A, (void*)&cuMemsetD16Async},
    {(void*)r_setd16A_ptsz, (void*)&cuMemsetD16Async_ptsz},
    {(void*)r_setd32A, (void*)&cuMemsetD32Async},
    {(void*)r_setd32A_ptsz, (void*)&cuMemsetD32Async_ptsz},
    {(void*)r_allocA, (void*)&cuMemAllocAsync},
    {(void*)r_allocA_ptsz, (void*)&cuMemAllocAsync_ptsz},
    {(void*)r_allocP, (void*)&cuMemAllocFromPoolAsync},
    {(void*)r_allocP_ptsz, (void*)&cuMemAllocFromPoolAsync_ptsz},
    {(void*)r_freeA, (void*)&cuMemFreeAsync},
    {(void*)r_freeA_ptsz, (void*)&cuMemFreeAsync_ptsz},
    {(void*)r_poolSetAccess, (void*)&cuMemPoolSetAccess},
    {(void*)r_poolTrimTo, (void*)&cuMemPoolTrimTo},
    {(void*)r_peer, (void*)&cuMemcpyPeer},
    {(void*)r_peer_ptds, (void*)&cuMemcpyPeer_ptds},
    {(void*)r_peerA, (void*)&cuMemcpyPeerAsync},
    {(void*)r_peerA_ptsz, (void*)&cuMemcpyPeerAsync_ptsz},
    {(void*)r_2d, (void*)&cuMemcpy2D_v2},
    {(void*)r_2d_ptds, (void*)&cuMemcpy2D_v2_ptds},
    {(void*)r_2du, (void*)&cuMemcpy2DUnaligned_v2},
    {(void*)r_2du_ptds, (void*)&cuMemcpy2DUnaligned_v2_ptds},
    {(void*)r_2dA, (void*)&cuMemcpy2DAsync_v2},
    {(void*)r_2dA_ptsz, (void*)&cuMemcpy2DAsync_v2_ptsz},
    {(void*)r_3d, (void*)&cuMemcpy3D_v2},
    {(void*)r_3d_ptds, (void*)&cuMemcpy3D_v2_ptds},
    {(void*)r_3dA, (void*)&cuMemcpy3DAsync_v2},
    {(void*)r_3dA_ptsz, (void*)&cuMemcpy3DAsync_v2_ptsz},
    {(void*)r_3dp, (void*)&cuMemcpy3DPeer},
    {(void*)r_3dp_ptds, (void*)&cuMemcpy3DPeer_ptds},
    {(void*)r_3dpA, (void*)&cuMemcpy3DPeerAsync},
    {(void*)r_3dpA_ptsz, (void*)&cuMemcpy3DPeerAsync_ptsz},
    {(void*)r_batch2, (void*)&cuMemcpyBatchAsync_v2},
    {(void*)r_batch2_ptsz, (void*)&cuMemcpyBatchAsync_v2_ptsz},
    {(void*)r_batch1, (void*)&vs_batch1},
    {(void*)r_batch1_ptsz, (void*)&vs_batch1_ptsz},
    {(void*)r_b3d2, (void*)&cuMemcpy3DBatchAsync_v2},
    {(void*)r_b3d2_ptsz, (void*)&cuMemcpy3DBatchAsync_v2_ptsz},
    {(void*)r_b3d1, (void*)&vs_b3d1},
    {(void*)r_b3d1_ptsz, (void*)&vs_b3d1_ptsz},
  };
  for (const Hook& h : hooks)
    if (h.real && h.real == realFn) return h.fn;
  return nullptr;
}
}  // namespace
