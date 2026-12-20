// vramshare_park: an AMD card's video memory as CUDA memory on an NVIDIA card, for a program that parks data there
// (a model's weights it copies in when it needs them) instead of in system RAM. The AMD card's memory is allocated
// through Vulkan (RADV) in pieces, exported as dma-bufs and imported by the NVIDIA card's CUDA (vramshare_cuda.h's
// route: nvidia-drm imports the dma-buf, CUDA maps it). The NVIDIA card's copy engines then read and write it across
// PCIe. Needs amdgpu_nv_peer loaded (docs/amd.md), or amdgpu hands the import system RAM instead. An Intel Arc card
// works the same way through its Vulkan driver (ANV), with xe_nv_peer loaded (docs/arc.md); "the AMD card" below means
// either.
//
// A C interface, for ctypes (vramshare_park.py):
//   vsp_init(cuda_ordinal, vk_index)  the NVIDIA card (CUDA ordinal) and the AMD card (its index among Vulkan's AMD
//                                     and Intel Arc devices, 0 the first); 0 or -1 (vsp_error says why)
//   vsp_alloc(bytes)                  a CUDA device pointer on the NVIDIA card into the AMD card's memory, 0 if none
//                                     left; 256-byte aligned; kept until vsp_free, vsp_reset or vsp_shutdown
//   vsp_free(ptr)                     gives one vsp_alloc buffer back (0, or -1 for a pointer it did not hand out): later
//                                     allocations reuse its room; the pieces themselves stay until vsp_reset. Nothing
//                                     may still read or write it (wait for the copies first)
//   vsp_copy(dst, src, bytes, stream) a copy on the NVIDIA card's `stream` that asks CUDA for a copy engine (CUDA 13),
//                                     so it runs beside the program's kernels instead of waiting for them
//   vsp_reset()                       gives back every piece (the pointers vsp_alloc returned are invalid after it)
//   vsp_push_init(slot_mib)           the AMD card writes instead of the NVIDIA card reading (below); 0 or -1
//   vsp_fetch(n, dst, src, size, s)   n copies from parked memory into the NVIDIA card's dst pointers, pushed by the
//                                     AMD card; returns once the last one is queued on the NVIDIA card's stream s
//   vsp_fetch_async(n, dst, src, size, s)  the same without waiting: the copies out of the landing slots are queued
//                                     on s at once, each behind a wait on a counter in pinned system memory, and a
//                                     thread of the library runs the AMD card's copies and writes the counter from
//                                     the CPU. -1 where stream memory operations are missing (then vsp_fetch)
//   vsp_reserve(bytes)                makes pieces in a thread of its own until `bytes` are reserved (or the card is
//                                     full), so later vsp_alloc calls find room instead of making a piece each; 0
//   vsp_reserving()                   1 while that thread runs
//
// The other way round, for a program that runs on the AMD card (ROCm PyTorch) and parks data in an NVIDIA card's
// memory; after vsp_init (CUDA on the NVIDIA card, Vulkan on the AMD card):
//   vsp_rev_init(hip_lib, slot_mib)   a landing buffer of 3 slots in the AMD card's video memory (CUDA writes into it
//                                     through nvidia-drm, HIP reads it through its own import) and HIP's functions,
//                                     from the libamdhip64 the program loaded; 0 or -1
//   vsp_rev_alloc(bytes), vsp_rev_free(ptr), vsp_rev_live(), vsp_rev_vram_free()   the NVIDIA card's memory
//   vsp_rev_fetch(n, dst, src, size, s, wait)  dst (AMD card) <- src (NVIDIA card), in order with the HIP stream s.
//                                     wait 0: queued at once behind waits on a counter; a thread of the library copies
//                                     each chunk into a landing slot (the NVIDIA card writes into the AMD card) and
//                                     moves the counter. wait 1: the call writes each slot itself, then queues its
//                                     copy out. -1: VRAMSHARE_PARK_SYNC=1 waits, else not
//   vsp_rev_store(n, dst, src, size, s)  dst (NVIDIA card) <- src (AMD card, after the work queued on s): waits
//   vsp_rev_shutdown()                undoes vsp_rev_init (every vsp_rev_alloc buffer freed first); vsp_shutdown then
//                                     lets the NVIDIA card go (its CUDA context)
//   vsp_reserved() (bytes in pieces), vsp_live() (bytes handed out), vsp_card(), vsp_error(), vsp_shutdown()
//   vsp_vram_free()                   room left in the parking card's video memory: amdgpu's counters for an AMD card,
//                                     else Vulkan's memory budget; ~0 if unknown
// Pieces: 1 GiB (VRAMSHARE_PARK_PIECE_MIB, under 4096: NVIDIA's driver imports only dma-bufs under 4 GiB); a larger
// request gets a piece of its own. Only video memory: when an AMD card's video memory is full, amdgpu puts a new
// buffer in system RAM instead (GTT) without an error, so each piece is checked against amdgpu's counters before and
// after it is made, and refused if it would not be, or is not, in video memory (an RX 6800 XT took 15 of its 16 GiB;
// the 16th piece and every later one went to system RAM until this check). VRAMSHARE_PARK_ALLOW_SYSTEM_RAM=1 turns
// the check off.
//
// Push: an NVIDIA card reads another card's memory slowly where reads cross a chipset (an RTX 3060 read an RX 6800 XT
// behind the chipset at 0.6-1.0 GiB/s, while writes into it ran at 2.8). With vsp_push_init the AMD card's own copy
// queue writes each chunk into a landing buffer on the NVIDIA card (two slots; NVIDIA Vulkan memory, imported by the
// AMD card as a dma-buf and by CUDA), and the NVIDIA card copies it on locally. Needs VRAMShare's nvidia-drm with
// peer_vidmem_dmabuf=1 (NVIDIA's memory exported to the AMD card).
//
// Build: g++ -O2 -std=c++17 -fPIC -shared vramshare_park.cpp -o libvramshare_park.so -I$CUDA/include -lcuda -lvulkan
#include <cuda.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include <atomic>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct PrimeHandle { uint32_t handle, flags; int32_t fd; };
struct GemClose { uint32_t handle, pad; };
struct ExportDmabufMemory { uint32_t handle, pad; uint64_t nvkms_params_ptr, nvkms_params_size; };
struct NvKmsExportMemory { int memFd; };
#define VSP_IOCTL_PRIME_FD_TO_HANDLE _IOWR('d', 0x2e, PrimeHandle)
#define VSP_IOCTL_GEM_CLOSE _IOW('d', 0x09, GemClose)
#define VSP_IOCTL_NV_EXPORT_DMABUF_MEMORY _IOWR('d', 0x40 + 0x0d, ExportDmabufMemory)

struct Piece {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  int renderFd = -1;
  uint32_t gem = 0;
  CUexternalMemory ext = nullptr;
  CUdeviceptr ptr = 0;
  size_t size = 0, used = 0;          // used: the end of the highest buffer handed out
  std::map<size_t, size_t> holes;     // freed room below `used`: offset -> bytes, merged with their neighbours
};

// The locks and queues the library's own threads wait on live for the whole process (never destroyed): at exit a
// detached thread may still wait on them, and destroying a condition variable with a waiter blocks exit for ever.
std::mutex& g_mu = *new std::mutex;
std::string g_err, g_name;
CUdevice g_dev = -1;
CUcontext g_ctx = nullptr;
VkInstance g_inst = VK_NULL_HANDLE;
VkPhysicalDevice g_pd = VK_NULL_HANDLE;
bool g_budget = false;  // VK_EXT_memory_budget on the parking card (vsp_vram_free)
std::string g_sysfs;    // the parking card's /sys/bus/pci/devices/... when it has amdgpu's mem_info_vram_* files
bool g_allowRam = false;  // VRAMSHARE_PARK_ALLOW_SYSTEM_RAM=1: no check that a piece is in video memory
std::mutex& g_pieceMu = *new std::mutex;  // one piece made at a time (the video memory counters are read around each)
std::condition_variable& g_cv = *new std::condition_variable;  // a piece was added, or the reserve thread stopped
std::atomic<bool> g_resStop{false}, g_resRunning{false};  // the reserve thread (detached: nothing to join at exit)
size_t g_resTarget = 0;
VkDevice g_vk = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_mp{};
PFN_vkGetMemoryFdKHR g_getFd = nullptr;
std::deque<Piece>& g_pieces = *new std::deque<Piece>;  // a deque: adding a piece keeps the Piece* that vsp_fetch holds valid
std::map<unsigned long long, size_t>& g_live = *new std::map<unsigned long long, size_t>;  // pointer -> bytes, of every buffer handed out
size_t g_piece = 1ull << 30;
std::string g_node;
// push: the NVIDIA card's Vulkan device and the landing buffer, seen by CUDA (landing) and the AMD card (amdLanding)
VkPhysicalDevice g_nvpd = VK_NULL_HANDLE;
VkDevice g_nv = VK_NULL_HANDLE;
VkBuffer g_nvBuf = VK_NULL_HANDLE, g_amdBuf = VK_NULL_HANDLE;
VkDeviceMemory g_nvMem = VK_NULL_HANDLE, g_amdMem = VK_NULL_HANDLE;
CUexternalMemory g_landExt = nullptr;
CUdeviceptr g_landing = 0;
size_t g_slot = 64ull << 20;
uint32_t g_nslots = 2;  // landing slots of the push (VRAMSHARE_PARK_SLOTS, 2-8: the async fetch can run further ahead)
CUevent g_slotEv[2] = {};
VkQueue g_q = VK_NULL_HANDLE;
VkCommandPool g_pool = VK_NULL_HANDLE;
VkCommandBuffer g_cb = VK_NULL_HANDLE;
VkFence g_fence = VK_NULL_HANDLE;
bool g_push = false;
std::mutex& g_fetchMu = *new std::mutex;
// async push (vsp_fetch_async). The caller's thread queues on its own stream, for each chunk of up to one landing
// slot: a wait until a counter in pinned system memory reaches the chunk's number, the copy out of the slot, an event.
// The worker thread runs the AMD card's copies into the slots (each once the slot's previous chunk was copied out:
// its event) and writes the counter from the CPU. So every command on the NVIDIA card is queued by the caller, in its
// program order, and nothing on the GPU waits for GPU work queued later. (A first version had the worker queue the
// copies on a stream of its own and the caller's stream wait for a flag that stream wrote. In ComfyUI, a process with
// many streams, the driver puts streams on shared hardware channels, which run commands in the order they were queued:
// a copy the worker queued late sat behind the caller's wait for a later chunk, and both waited for ever.)
struct Chunk { Piece* piece; size_t off, n; uint32_t seq; };
std::deque<Chunk>& g_chunks = *new std::deque<Chunk>;
std::mutex& g_jobMu = *new std::mutex;
std::condition_variable& g_jobCv = *new std::condition_variable;
bool g_async = false, g_asyncStop = false, g_asyncRunning = false, g_asyncTried = false, g_asyncBroken = false;
uint32_t g_cIssued = 0, g_cDone = 0;  // chunks queued by callers; chunks whose AMD copy is done (counter written)
volatile uint32_t* g_counter = nullptr;  // pinned system memory, mapped for the card (cuStreamWaitValue32 reads it)
CUdeviceptr g_counterDev = 0;
const uint32_t kRing = 256, kAhead = 128;  // chunk events, reused every kRing chunks; at most kAhead chunks queued ahead
CUevent g_chunkEv[kRing] = {};
std::string g_asyncErr;
#if CUDA_VERSION >= 13000
CUresult (*g_batch)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t, CUmemcpyAttributes*, size_t*, size_t, CUstream) = nullptr;
#endif

int fail(const std::string& e) { g_err = e; return -1; }

struct Push {  // the NVIDIA card's primary context current for the call
  bool ok = false;
  Push() { ok = g_ctx && cuCtxPushCurrent(g_ctx) == CUDA_SUCCESS; }
  ~Push() { CUcontext c; if (ok) cuCtxPopCurrent(&c); }
};

std::string render_node(CUdevice dev) {
  char bus[32] = {0};
  if (cuDeviceGetPCIBusId(bus, sizeof bus, dev) != CUDA_SUCCESS) return "";
  for (char* p = bus; *p; p++) *p = (char)tolower(*p);
  DIR* d = opendir("/sys/class/drm");
  if (!d) return "";
  std::string found;
  while (dirent* e = readdir(d)) {
    if (strncmp(e->d_name, "renderD", 7)) continue;
    char link[PATH_MAX], real[PATH_MAX];
    snprintf(link, sizeof link, "/sys/class/drm/%s/device", e->d_name);
    if (!realpath(link, real)) continue;
    const char* base = strrchr(real, '/');
    if (base && !strcmp(base + 1, bus)) found = std::string("/dev/dri/") + e->d_name;
  }
  closedir(d);
  return found;
}

// One of the parking card's amdgpu counters (bytes), ~0 if it has none.
size_t sysfs_bytes(const char* name) {
  if (g_sysfs.empty()) return ~(size_t)0;
  FILE* f = fopen((g_sysfs + "/" + name).c_str(), "r");
  if (!f) return ~(size_t)0;
  unsigned long long v = 0;
  const bool ok = fscanf(f, "%llu", &v) == 1;
  fclose(f);
  return ok ? (size_t)v : ~(size_t)0;
}

size_t budget_free() {
  if (!g_pd || !g_budget) return ~(size_t)0;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  p2.pNext = &b;
  vkGetPhysicalDeviceMemoryProperties2(g_pd, &p2);
  int heap = -1;
  for (uint32_t i = 0; i < p2.memoryProperties.memoryHeapCount; i++)
    if ((p2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
        (heap < 0 || p2.memoryProperties.memoryHeaps[i].size > p2.memoryProperties.memoryHeaps[heap].size))
      heap = (int)i;
  if (heap < 0) return ~(size_t)0;
  return b.heapBudget[heap] > b.heapUsage[heap] ? (size_t)(b.heapBudget[heap] - b.heapUsage[heap]) : 0;
}

// Room left in the parking card's video memory: amdgpu's counters, else Vulkan's budget, else ~0 (unknown).
size_t vram_room() {
  const size_t total = sysfs_bytes("mem_info_vram_total"), used = sysfs_bytes("mem_info_vram_used");
  if (total != ~(size_t)0 && used != ~(size_t)0) return total > used ? total - used : 0;
  return budget_free();
}

void release(Piece& p) {
  {
    Push on;
    if (p.ptr) cuMemFree(p.ptr);
    if (p.ext) cuDestroyExternalMemory(p.ext);
  }
  if (p.gem) { GemClose gc{p.gem, 0}; ioctl(p.renderFd, VSP_IOCTL_GEM_CLOSE, &gc); }
  if (p.renderFd >= 0) close(p.renderFd);
  if (p.mem) vkFreeMemory(g_vk, p.mem, nullptr);
  if (p.buf) vkDestroyBuffer(g_vk, p.buf, nullptr);
  p = Piece{};
}

// A new piece of `size` bytes of the AMD card's video memory, mapped into the NVIDIA card's CUDA.
bool new_piece(size_t size, Piece& p, std::string& err) {
  p = Piece{};
  VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.pNext = &eb;
  bi.size = size;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (vkCreateBuffer(g_vk, &bi, nullptr, &p.buf) != VK_SUCCESS) { err = "vkCreateBuffer"; return false; }
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g_vk, p.buf, &req);
  // device-local memory the CPU cannot map first (the card's whole memory), then any device-local
  uint32_t type = UINT32_MAX;
  for (int pass = 0; pass < 2 && type == UINT32_MAX; pass++)
    for (uint32_t i = 0; i < g_mp.memoryTypeCount; i++) {
      VkMemoryPropertyFlags f = g_mp.memoryTypes[i].propertyFlags;
      if (!(req.memoryTypeBits & (1u << i)) || !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
      if (pass == 0 && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
      type = i;
      break;
    }
  if (type == UINT32_MAX) { err = "no device-local memory type"; release(p); return false; }
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.buffer = p.buf;
  VkExportMemoryAllocateInfo ex{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  ex.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  ex.pNext = &ded;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &ex;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  // Video memory only: refused when amdgpu's counters (or Vulkan's budget) say it does not fit, and freed again when
  // the counters show it went to system RAM after all (amdgpu does that silently when video memory is full).
  const size_t room = g_allowRam ? ~(size_t)0 : vram_room();
  if (room != ~(size_t)0 && room < req.size) {
    err = "the AMD card's video memory is full (" + std::to_string(room >> 20) + " MiB left)";
    release(p);
    return false;
  }
  const size_t usedBefore = g_allowRam ? ~(size_t)0 : sysfs_bytes("mem_info_vram_used");
  if (vkAllocateMemory(g_vk, &mai, nullptr, &p.mem) != VK_SUCCESS) { err = "the AMD card has no room for another piece"; release(p); return false; }
  if (usedBefore != ~(size_t)0) {
    const size_t usedAfter = sysfs_bytes("mem_info_vram_used");
    if (usedAfter == ~(size_t)0 || usedAfter < usedBefore + req.size / 2) {
      err = "the AMD card's video memory is full (amdgpu put the piece in system RAM)";
      release(p);
      return false;
    }
  }
  vkBindBufferMemory(g_vk, p.buf, p.mem, 0);
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = p.mem;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int dmabuf = -1;
  if (g_getFd(g_vk, &gi, &dmabuf) != VK_SUCCESS || dmabuf < 0) { err = "vkGetMemoryFdKHR"; release(p); return false; }
  p.size = (size_t)lseek(dmabuf, 0, SEEK_END);
  if (p.size >= (4ull << 30)) { close(dmabuf); err = "a piece of 4 GiB or more (NVIDIA imports only smaller dma-bufs)"; release(p); return false; }
  p.renderFd = open(g_node.c_str(), O_RDWR | O_CLOEXEC);
  PrimeHandle ph{0, 0, dmabuf};
  if (p.renderFd < 0 || ioctl(p.renderFd, VSP_IOCTL_PRIME_FD_TO_HANDLE, &ph) < 0) {
    close(dmabuf);
    err = "the NVIDIA card's nvidia-drm did not import the dma-buf (" + g_node + ": " + strerror(errno) + ")";
    release(p);
    return false;
  }
  close(dmabuf);
  p.gem = ph.handle;
  int xfd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
  NvKmsExportMemory kp{xfd};
  ExportDmabufMemory ep{ph.handle, 0, (uint64_t)(uintptr_t)&kp, sizeof kp};
  if (xfd < 0 || ioctl(p.renderFd, VSP_IOCTL_NV_EXPORT_DMABUF_MEMORY, &ep) < 0) {
    if (xfd >= 0) close(xfd);
    err = std::string("NVIDIA_GEM_EXPORT_DMABUF_MEMORY: ") + strerror(errno);
    release(p);
    return false;
  }
  Push on;
  CUDA_EXTERNAL_MEMORY_HANDLE_DESC d;
  memset(&d, 0, sizeof d);
  d.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
  d.handle.fd = xfd;  // CUDA's on success
  d.size = p.size;
  CUresult r = on.ok ? cuImportExternalMemory(&p.ext, &d) : CUDA_ERROR_INVALID_CONTEXT;
  if (r != CUDA_SUCCESS) { close(xfd); err = "cuImportExternalMemory " + std::to_string((int)r); release(p); return false; }
  CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd;
  memset(&bd, 0, sizeof bd);
  bd.size = p.size;
  r = cuExternalMemoryGetMappedBuffer(&p.ptr, p.ext, &bd);
  if (r != CUDA_SUCCESS) { err = "cuExternalMemoryGetMappedBuffer " + std::to_string((int)r); release(p); return false; }
  return true;
}


// The landing buffer: `bytes` of the NVIDIA card's memory through its Vulkan driver, exported as an opaque fd (for its
// CUDA) and a dma-buf (for the AMD card).
bool push_setup(size_t bytes) {
  CUuuid u;
  if (cuDeviceGetUuid(&u, g_dev) != CUDA_SUCCESS) { g_err = "cuDeviceGetUuid"; return false; }
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(g_inst, &n, nullptr);
  std::vector<VkPhysicalDevice> all(n);
  vkEnumeratePhysicalDevices(g_inst, &n, all.data());
  for (auto pd : all) {
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &id;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    if (!memcmp(id.deviceUUID, u.bytes, 16)) g_nvpd = pd;
  }
  if (!g_nvpd) { g_err = "no Vulkan device for the NVIDIA card"; return false; }
  float prio = 1;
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
  if (vkCreateDevice(g_nvpd, &di, nullptr, &g_nv) != VK_SUCCESS) { g_err = "vkCreateDevice on the NVIDIA card"; return false; }
  auto nvGetFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g_nv, "vkGetMemoryFdKHR");
  VkPhysicalDeviceMemoryProperties nmp;
  vkGetPhysicalDeviceMemoryProperties(g_nvpd, &nmp);
  const VkExternalMemoryHandleTypeFlags types =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  eb.handleTypes = types;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.pNext = &eb;
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (vkCreateBuffer(g_nv, &bi, nullptr, &g_nvBuf) != VK_SUCCESS) { g_err = "vkCreateBuffer (NVIDIA)"; return false; }
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g_nv, g_nvBuf, &req);
  uint32_t type = UINT32_MAX;
  for (int pass = 0; pass < 2 && type == UINT32_MAX; pass++)
    for (uint32_t i = 0; i < nmp.memoryTypeCount; i++) {
      VkMemoryPropertyFlags f = nmp.memoryTypes[i].propertyFlags;
      if (!(req.memoryTypeBits & (1u << i)) || !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
      if (pass == 0 && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
      type = i;
      break;
    }
  if (type == UINT32_MAX) { g_err = "no device-local memory type on the NVIDIA card"; return false; }
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.buffer = g_nvBuf;
  VkExportMemoryAllocateInfo ex{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  ex.handleTypes = types;
  ex.pNext = &ded;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &ex;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  if (vkAllocateMemory(g_nv, &mai, nullptr, &g_nvMem) != VK_SUCCESS) { g_err = "vkAllocateMemory (NVIDIA landing)"; return false; }
  vkBindBufferMemory(g_nv, g_nvBuf, g_nvMem, 0);
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = g_nvMem;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  int opaque = -1, dmabuf = -1;
  if (nvGetFd(g_nv, &gi, &opaque) != VK_SUCCESS) { g_err = "opaque fd of the landing buffer"; return false; }
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  if (nvGetFd(g_nv, &gi, &dmabuf) != VK_SUCCESS) {
    close(opaque);
    g_err = "dma-buf of the landing buffer (VRAMShare's nvidia-drm with peer_vidmem_dmabuf=1 loaded?)";
    return false;
  }
  {  // CUDA's view
    Push on;
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC d;
    memset(&d, 0, sizeof d);
    d.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    d.handle.fd = opaque;
    d.size = req.size;
    d.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
    CUresult r = on.ok ? cuImportExternalMemory(&g_landExt, &d) : CUDA_ERROR_INVALID_CONTEXT;
    if (r != CUDA_SUCCESS) { close(opaque); close(dmabuf); g_err = "CUDA import of the landing buffer " + std::to_string((int)r); return false; }
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd;
    memset(&bd, 0, sizeof bd);
    bd.size = bytes;
    if (cuExternalMemoryGetMappedBuffer(&g_landing, g_landExt, &bd) != CUDA_SUCCESS) { close(dmabuf); g_err = "map of the landing buffer"; return false; }
    for (CUevent& e : g_slotEv)
      if (cuEventCreate(&e, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) { close(dmabuf); g_err = "cuEventCreate"; return false; }
  }
  // the AMD card's view
  auto getProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(g_vk, "vkGetMemoryFdPropertiesKHR");
  VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
  if (!getProps || getProps(g_vk, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf, &fp) != VK_SUCCESS) {
    close(dmabuf); g_err = "the AMD card does not take the landing buffer's dma-buf"; return false;
  }
  VkExternalMemoryBufferCreateInfo aeb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  aeb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo abi = bi;
  abi.pNext = &aeb;
  if (vkCreateBuffer(g_vk, &abi, nullptr, &g_amdBuf) != VK_SUCCESS) { close(dmabuf); g_err = "vkCreateBuffer (AMD view)"; return false; }
  VkMemoryRequirements areq;
  vkGetBufferMemoryRequirements(g_vk, g_amdBuf, &areq);
  uint32_t atype = UINT32_MAX;
  for (uint32_t i = 0; i < g_mp.memoryTypeCount; i++)
    if ((fp.memoryTypeBits & areq.memoryTypeBits) & (1u << i)) { atype = i; break; }
  if (atype == UINT32_MAX) { close(dmabuf); g_err = "no AMD memory type for the landing buffer"; return false; }
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  imp.fd = dmabuf;  // the AMD driver's on success
  VkMemoryAllocateInfo ami{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ami.pNext = &imp;
  ami.allocationSize = areq.size > req.size ? areq.size : req.size;
  ami.memoryTypeIndex = atype;
  if (vkAllocateMemory(g_vk, &ami, nullptr, &g_amdMem) != VK_SUCCESS) { close(dmabuf); g_err = "the AMD card's import of the landing buffer"; return false; }
  vkBindBufferMemory(g_vk, g_amdBuf, g_amdMem, 0);
  vkGetDeviceQueue(g_vk, 0, 0, &g_q);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = 0;
  if (vkCreateCommandPool(g_vk, &pci, nullptr, &g_pool) != VK_SUCCESS) { g_err = "vkCreateCommandPool"; return false; }
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = g_pool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(g_vk, &cai, &g_cb) != VK_SUCCESS) { g_err = "vkAllocateCommandBuffers"; return false; }
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (vkCreateFence(g_vk, &fci, nullptr, &g_fence) != VK_SUCCESS) { g_err = "vkCreateFence"; return false; }
  return true;
}

// `want` bytes of a piece: the first freed hole that fits, else the room above `used`; 0 if neither.
CUdeviceptr take(Piece& p, size_t want) {
  for (auto it = p.holes.begin(); it != p.holes.end(); ++it)
    if (it->second >= want) {
      const size_t off = it->first, len = it->second;
      p.holes.erase(it);
      if (len > want) p.holes[off + want] = len - want;
      return p.ptr + off;
    }
  if (p.size - p.used >= want) {
    CUdeviceptr r = p.ptr + p.used;
    p.used += want;
    return r;
  }
  return 0;
}

// The parked piece holding `src` and the offset in it.
Piece* piece_of(CUdeviceptr src, size_t n, size_t* off) {
  for (auto& p : g_pieces)
    if (src >= p.ptr && src + n <= p.ptr + p.size) { *off = (size_t)(src - p.ptr); return &p; }
  return nullptr;
}

// The AMD card copies [src, src + n) of a piece into landing slot k, and the call returns when it is there.
bool amd_copy(Piece* p, size_t off, size_t n, int k) {
  vkResetCommandBuffer(g_cb, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(g_cb, &bi);
  VkBufferCopy r{off, (VkDeviceSize)k * g_slot, n};
  vkCmdCopyBuffer(g_cb, p->buf, g_amdBuf, 1, &r);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};  // the writes done and visible before the fence signals
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
  vkCmdPipelineBarrier(g_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  vkEndCommandBuffer(g_cb);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &g_cb;
  if (vkQueueSubmit(g_q, 1, &si, g_fence) != VK_SUCCESS) return false;
  VkResult w = vkWaitForFences(g_vk, 1, &g_fence, VK_TRUE, 10ull * 1000000000ull);
  vkResetFences(g_vk, 1, &g_fence);
  return w == VK_SUCCESS;
}

}  // namespace

extern "C" {

int vsp_init(int cuda_ordinal, int vk_index) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_vk) return 0;
  const char* pm = getenv("VRAMSHARE_PARK_PIECE_MIB");
  if (pm && atoi(pm) >= 64 && atoi(pm) < 4096) g_piece = (size_t)atoi(pm) << 20;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&g_dev, cuda_ordinal) != CUDA_SUCCESS) return fail("no CUDA device " + std::to_string(cuda_ordinal));
  if (cuDevicePrimaryCtxRetain(&g_ctx, g_dev) != CUDA_SUCCESS) return fail("no primary context on the NVIDIA card");
  g_node = render_node(g_dev);
  if (g_node.empty()) return fail("no render node for the NVIDIA card (nvidia-drm loaded?)");
#if CUDA_VERSION >= 13000
  cuGetProcAddress("cuMemcpyBatchAsync", (void**)&g_batch, 13000, CU_GET_PROC_ADDRESS_DEFAULT, nullptr);
#endif
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.pApplicationName = "vramshare-park";
  ai.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &ai;
  if (vkCreateInstance(&ci, nullptr, &g_inst) != VK_SUCCESS) return fail("no Vulkan instance");
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(g_inst, &n, nullptr);
  std::vector<VkPhysicalDevice> all(n);
  vkEnumeratePhysicalDevices(g_inst, &n, all.data());
  int seen = 0;
  for (auto pd : all) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    // An AMD card, or an Intel Arc card (a discrete one: an Intel iGPU's memory is system RAM). Intel needs
    // xe_nv_peer loaded (docs/arc.md), or xe hands the NVIDIA card's import system RAM.
    const bool amd = p.vendorID == 0x1002 && p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
    const bool intel = p.vendorID == 0x8086 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    if (!amd && !intel) continue;
    if (seen++ == (vk_index < 0 ? 0 : vk_index)) { g_pd = pd; g_name = p.deviceName; break; }
  }
  if (!g_pd) return fail("no AMD or Intel Arc Vulkan device " + std::to_string(vk_index < 0 ? 0 : vk_index));
  {  // its amdgpu counters, found by its PCI address
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &pci;
    vkGetPhysicalDeviceProperties2(g_pd, &p2);
    char path[128];
    snprintf(path, sizeof path, "/sys/bus/pci/devices/%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice,
             pci.pciFunction);
    g_sysfs = path;
    if (access((g_sysfs + "/mem_info_vram_used").c_str(), R_OK) != 0) g_sysfs.clear();
  }
  const char* ar = getenv("VRAMSHARE_PARK_ALLOW_SYSTEM_RAM");
  g_allowRam = ar && *ar == '1';
  vkGetPhysicalDeviceMemoryProperties(g_pd, &g_mp);
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &nq, nullptr);
  float prio = 1;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = 0;
  qi.queueCount = 1;
  qi.pQueuePriorities = &prio;
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(g_pd, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(g_pd, nullptr, &ne, exts.data());
  for (auto& e : exts) if (!strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) g_budget = true;
  const char* ext[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
                       VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  di.enabledExtensionCount = g_budget ? 3 : 2;
  di.ppEnabledExtensionNames = ext;
  if (vkCreateDevice(g_pd, &di, nullptr, &g_vk) != VK_SUCCESS) return fail("vkCreateDevice on " + g_name);
  g_getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g_vk, "vkGetMemoryFdKHR");
  if (!g_getFd) return fail("no vkGetMemoryFdKHR on " + g_name);
  return 0;
}

}  // extern "C"

namespace {

// Stops the reserve thread and waits until it has (g_mu not held).
void stop_reserve() {
  std::unique_lock<std::mutex> lk(g_mu);
  g_resStop = true;
  g_cv.wait(lk, [] { return !g_resRunning; });
  g_resStop = false;
}

size_t reserved_locked() {
  size_t t = 0;
  for (auto& p : g_pieces) t += p.size;
  return t;
}

void reserve_loop() {
  for (;;) {
    {
      std::lock_guard<std::mutex> lk(g_mu);
      if (g_resStop || reserved_locked() >= g_resTarget) break;
    }
    Piece p;
    std::string err;
    bool ok;
    {
      std::lock_guard<std::mutex> pk(g_pieceMu);
      ok = new_piece(g_piece, p, err);
    }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!ok) { g_err = err; break; }  // the card is full (or a piece failed): what is reserved stays
    g_pieces.push_back(p);
    g_cv.notify_all();
  }
  std::lock_guard<std::mutex> lk(g_mu);
  g_resRunning = false;
  g_cv.notify_all();
}

// cuEventSynchronize on the worker thread; with VRAMSHARE_PARK_DEBUG=1 it says once, after 10 s, what it waits for.
bool wait_ev(CUevent e, uint32_t seq) {
  static const bool debug = getenv("VRAMSHARE_PARK_DEBUG") && getenv("VRAMSHARE_PARK_DEBUG")[0] == '1';
  if (!debug) return cuEventSynchronize(e) == CUDA_SUCCESS;
  auto t0 = std::chrono::steady_clock::now();
  bool told = false;
  for (;;) {
    CUresult r = cuEventQuery(e);
    if (r == CUDA_SUCCESS) return true;
    if (r != CUDA_ERROR_NOT_READY) return false;
    if (!told && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
      told = true;
      uint32_t issued, done;
      { std::lock_guard<std::mutex> lk(g_jobMu); issued = g_cIssued; done = g_cDone; }
      fprintf(stderr, "[vramshare_park] the worker waits >10 s for landing slot %u to be copied out (chunk %u; chunks "
              "queued %u, done %u)\n", seq % g_nslots, seq, issued, done);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

void worker_loop() {
  cuCtxSetCurrent(g_ctx);
  std::unique_lock<std::mutex> lk(g_jobMu);
  for (;;) {
    g_jobCv.wait(lk, [] { return g_asyncStop || !g_chunks.empty(); });
    if (g_chunks.empty()) break;  // stopping, nothing left
    const Chunk c = g_chunks.front();
    g_chunks.pop_front();
    const bool broken = g_asyncBroken;
    lk.unlock();
    bool ok = !broken;
    if (ok) {
      std::lock_guard<std::mutex> fk(g_fetchMu);  // the AMD card's queue and fence (shared with vsp_fetch)
      // The slot read out: by its previous chunk, and by vsp_fetch's last use of it (slots 0 and 1; a waiting fetch
      // may have run between two of these).
      const uint32_t prev = c.seq - g_nslots;
      const int slot = (int)(c.seq % g_nslots);
      ok = (c.seq < 2 + g_nslots || wait_ev(g_chunkEv[prev % kRing], c.seq)) &&
           (slot > 1 || wait_ev(g_slotEv[slot], c.seq)) && amd_copy(c.piece, c.off, c.n, slot);
    }
    // The counter goes on even after an error, so no stream waits for ever (that chunk is then wrong; every later
    // vsp_fetch_async call fails, and the caller learns of it at once).
    __atomic_store_n(g_counter, c.seq, __ATOMIC_RELEASE);
    lk.lock();
    if (!ok && !broken) {
      g_asyncBroken = true;
      g_asyncErr = "the AMD card's copy into the landing buffer failed";
    }
    g_cDone = c.seq;
    g_jobCv.notify_all();
  }
  g_asyncRunning = false;
  g_jobCv.notify_all();
}

// The counter (pinned system memory) and the chunk events, and a check that a stream waits on the counter until the
// CPU writes it (stream memory operations on host memory).
bool async_setup() {
  Push on;
  if (!on.ok) return false;
  void* h = nullptr;
  if (cuMemHostAlloc(&h, 4096, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP) != CUDA_SUCCESS) return false;
  g_counter = (volatile uint32_t*)h;
  *g_counter = 0;
  if (cuMemHostGetDevicePointer(&g_counterDev, h, 0) != CUDA_SUCCESS) return false;
  for (CUevent& e : g_chunkEv)
    if (cuEventCreate(&e, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) return false;
  CUstream s;
  if (cuStreamCreate(&s, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) return false;
  if (cuStreamWaitValue32(s, g_counterDev, 1, CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS) { cuStreamDestroy(s); return false; }
  bool early = cuStreamQuery(s) == CUDA_SUCCESS;  // must still wait
  __atomic_store_n(g_counter, 1u, __ATOMIC_RELEASE);
  bool seen = false;
  for (int i = 0; i < 2000 && !seen; i++) {
    seen = cuStreamQuery(s) == CUDA_SUCCESS;
    if (!seen) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (!seen) return false;  // the card never saw the CPU's write: the stream stays blocked (left alone)
  cuStreamDestroy(s);
  if (early) return false;
  g_cIssued = g_cDone = 1;  // the check used 1; chunks count from 2
  g_asyncRunning = true;
  std::thread(worker_loop).detach();
  return true;
}

// Waits until the worker has done the AMD card's copy of every chunk handed to it (g_jobMu not held).
void drain_async() {
  std::unique_lock<std::mutex> lk(g_jobMu);
  g_jobCv.wait(lk, [] { return !g_asyncRunning || g_cDone == g_cIssued; });
}

}  // namespace

extern "C" {

unsigned long long vsp_alloc(unsigned long long bytes) {
  if (!g_vk || bytes == 0) return 0;
  const size_t want = ((size_t)bytes + 255) & ~(size_t)255;
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(g_mu);
      for (auto& p : g_pieces)  // room in a piece already made, freed buffers included
        if (CUdeviceptr r = take(p, want)) { g_live[r] = want; return (unsigned long long)r; }
      if (g_resRunning && want <= g_piece) {  // the reserve thread is making pieces: wait for its next one
        const size_t n = g_pieces.size();
        g_cv.wait(lk, [&] { return g_pieces.size() != n || !g_resRunning; });
        continue;
      }
    }
    Piece p;
    std::string err;
    bool ok;
    {
      std::lock_guard<std::mutex> pk(g_pieceMu);
      ok = new_piece(want > g_piece ? want : g_piece, p, err);  // a larger request gets a piece of its own
    }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!ok) { g_err = err; return 0; }
    p.used = want;
    g_pieces.push_back(p);
    g_live[p.ptr] = want;
    g_cv.notify_all();
    return (unsigned long long)p.ptr;
  }
}

int vsp_reserve(unsigned long long bytes) {
  if (!g_vk) return fail("vsp_init first");
  std::lock_guard<std::mutex> lk(g_mu);
  g_resTarget = (size_t)bytes;
  if (g_resRunning) return 0;  // the running thread reads the new target
  g_resRunning = true;
  std::thread(reserve_loop).detach();
  return 0;
}

int vsp_reserving(void) { return g_resRunning ? 1 : 0; }

int vsp_free(unsigned long long ptr) {
  drain_async();  // a chunk handed to the worker may still be read from it by the AMD card
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_live.find(ptr);
  if (it == g_live.end()) return fail("vsp_free: not a pointer vsp_alloc handed out");
  const size_t n = it->second;
  g_live.erase(it);
  size_t off = 0;
  Piece* p = piece_of((CUdeviceptr)ptr, n, &off);
  if (!p) return fail("vsp_free: its piece is gone");
  auto h = p->holes.emplace(off, n).first;
  auto nx = std::next(h);
  if (nx != p->holes.end() && h->first + h->second == nx->first) { h->second += nx->second; p->holes.erase(nx); }
  if (h != p->holes.begin()) {
    auto pv = std::prev(h);
    if (pv->first + pv->second == h->first) { pv->second += h->second; p->holes.erase(h); h = pv; }
  }
  if (h->first + h->second == p->used) { p->used = h->first; p->holes.erase(h); }  // the top of the piece is free again
  return 0;
}

unsigned long long vsp_live(void) {
  std::lock_guard<std::mutex> lk(g_mu);
  size_t t = 0;
  for (auto& kv : g_live) t += kv.second;
  return t;
}

int vsp_copy(unsigned long long dst, unsigned long long src, unsigned long long bytes, unsigned long long stream) {
  CUdeviceptr d = (CUdeviceptr)dst, s = (CUdeviceptr)src;
  size_t n = (size_t)bytes;
  Push on;
  if (!on.ok) return (int)CUDA_ERROR_INVALID_CONTEXT;
#if CUDA_VERSION >= 13000
  if (g_batch) {
    CUmemcpyAttributes a;
    memset(&a, 0, sizeof a);
    a.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    a.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;
    size_t idx = 0;
    if (g_batch(&d, &s, &n, 1, &a, &idx, 1, (CUstream)stream) == CUDA_SUCCESS) return 0;
  }
#endif
  return (int)cuMemcpyAsync(d, s, n, (CUstream)stream);
}

void vsp_reset(void) {
  stop_reserve();
  drain_async();
  std::lock_guard<std::mutex> lk(g_mu);
  for (auto& p : g_pieces) release(p);
  g_pieces.clear();
  g_live.clear();
}

int vsp_push_init(int slot_mib) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_push) return 0;
  if (!g_vk) return fail("vsp_init first");
  if (slot_mib >= 4 && slot_mib <= 1024) g_slot = (size_t)slot_mib << 20;
  const char* sm = getenv("VRAMSHARE_PARK_SLOT_MIB");
  if (sm && atoi(sm) >= 4 && atoi(sm) <= 1024) g_slot = (size_t)atoi(sm) << 20;
  const char* ns = getenv("VRAMSHARE_PARK_SLOTS");
  if (ns && atoi(ns) >= 2 && atoi(ns) <= 8) g_nslots = (uint32_t)atoi(ns);
  if (!push_setup(g_nslots * g_slot)) return -1;
  g_push = true;
  return 0;
}

int vsp_fetch(int n, const unsigned long long* dst, const unsigned long long* src, const unsigned long long* size,
              unsigned long long stream) {
  if (!g_push) return fail("push not set up");
  drain_async();  // the async fetch's chunks: their AMD copies done, and (below) the last two copied out
  std::lock_guard<std::mutex> lk(g_fetchMu);  // one fetch at a time: the landing slots and the AMD queue are shared
  Push on;
  if (!on.ok) return fail("no CUDA context");
  if (g_async) {
    uint32_t last;
    { std::lock_guard<std::mutex> jk(g_jobMu); last = g_cIssued; }
    for (uint32_t c = last + 1 - g_nslots; c <= last; c++)
      if (c >= 2 && c <= last && cuEventSynchronize(g_chunkEv[c % kRing]) != CUDA_SUCCESS) return fail("cuEventSynchronize");
  }
  int k = 0;
  for (int i = 0; i < n; i++) {
    size_t off = 0;
    Piece* p;
    {
      std::lock_guard<std::mutex> lk2(g_mu);
      p = piece_of((CUdeviceptr)src[i], (size_t)size[i], &off);
    }
    if (!p) return fail("a source outside the parked memory");
    for (size_t done = 0; done < size[i]; done += g_slot, k ^= 1) {
      const size_t len = size[i] - done < g_slot ? size[i] - done : g_slot;
      if (cuEventSynchronize(g_slotEv[k]) != CUDA_SUCCESS) return fail("cuEventSynchronize");  // slot k read out
      if (!amd_copy(p, off + done, len, k)) return fail("the AMD card's copy into the landing buffer");
      if (cuMemcpyAsync((CUdeviceptr)dst[i] + done, g_landing + (CUdeviceptr)k * g_slot, len, (CUstream)stream) != CUDA_SUCCESS ||
          cuEventRecord(g_slotEv[k], (CUstream)stream) != CUDA_SUCCESS)
        return fail("the NVIDIA card's copy out of the landing buffer");
    }
  }
  return 0;
}

int vsp_fetch_async(int n, const unsigned long long* dst, const unsigned long long* src,
                    const unsigned long long* size, unsigned long long stream) {
  if (!g_push) return fail("push not set up");
  {
    std::lock_guard<std::mutex> lk(g_jobMu);
    if (!g_asyncTried) {
      g_asyncTried = true;
      g_async = async_setup();
      if (!g_async) g_asyncErr = "no stream memory operations on host memory with this card or driver";
    }
    if (!g_async || g_asyncBroken) return fail("async fetch: " + g_asyncErr);
  }
  struct Out { CUdeviceptr dst; size_t n; };
  std::vector<Chunk> cs;
  std::vector<Out> outs;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    for (int i = 0; i < n; i++) {
      size_t off = 0;
      Piece* p = piece_of((CUdeviceptr)src[i], (size_t)size[i], &off);
      if (!p) return fail("a source outside the parked memory");
      for (size_t done = 0; done < size[i]; done += g_slot) {
        const size_t len = size[i] - done < g_slot ? size[i] - done : g_slot;
        cs.push_back({p, off + done, len, 0});
        outs.push_back({(CUdeviceptr)dst[i] + done, len});
      }
    }
  }
  Push on;
  if (!on.ok) return fail("no CUDA context");
  const CUstream s = (CUstream)stream;
  std::unique_lock<std::mutex> lk(g_jobMu);
  for (size_t i = 0; i < cs.size(); i++) {
    g_jobCv.wait(lk, [] { return !g_asyncRunning || g_cIssued - g_cDone < kAhead; });
    if (!g_asyncRunning) return fail("async fetch: the worker stopped");
    const uint32_t seq = g_cIssued + 1;
    if (cuStreamWaitValue32(s, g_counterDev, seq, CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS)
      return fail("async fetch: could not queue the wait on the stream");
    const bool queued =
        cuMemcpyAsync(outs[i].dst, g_landing + (CUdeviceptr)(seq % g_nslots) * g_slot, outs[i].n, s) == CUDA_SUCCESS &&
        cuEventRecord(g_chunkEv[seq % kRing], s) == CUDA_SUCCESS;
    cs[i].seq = seq;
    g_cIssued = seq;
    g_chunks.push_back(cs[i]);  // the wait is queued: the worker must pass it, whatever else failed
    g_jobCv.notify_all();
    if (!queued) {
      g_asyncBroken = true;
      g_asyncErr = "could not queue the copy out of the landing buffer";
      return fail("async fetch: " + g_asyncErr);
    }
  }
  return 0;
}

unsigned long long vsp_reserved(void) {
  std::lock_guard<std::mutex> lk(g_mu);
  return reserved_locked();
}

// Room left in the parking card's video memory: amdgpu's counters for an AMD card (every process's use counted), else
// Vulkan's memory budget (VK_EXT_memory_budget; an Intel Arc card); ~0 when neither can say.
unsigned long long vsp_vram_free(void) {
  if (!g_pd) return ~0ULL;
  const size_t r = vram_room();
  return r == ~(size_t)0 ? ~0ULL : (unsigned long long)r;
}

const char* vsp_card(void) { return g_name.c_str(); }
const char* vsp_error(void) { return g_err.c_str(); }

// ---- the other way round: the NVIDIA card's memory for a program on the AMD card (ROCm) -------------------------

}  // extern "C"

namespace {

struct Hip {  // the few HIP calls, from the libamdhip64 the program loaded (no HIP headers needed to build)
  int (*streamWaitValue32)(void*, void*, uint32_t, unsigned, uint32_t);
  int (*memcpyAsync)(void*, const void*, size_t, int, void*);
  int (*eventCreateWithFlags)(void**, unsigned);
  int (*eventRecord)(void*, void*);
  int (*eventSynchronize)(void*);
  int (*streamSynchronize)(void*);
  int (*streamCreateWithFlags)(void**, unsigned);
  int (*streamQuery)(void*);
  int (*streamDestroy)(void*);
  int (*hostMalloc)(void**, size_t, unsigned);
  int (*hostGetDevicePointer)(void**, void*, unsigned);
  int (*importExternalMemory)(void**, const void*);
  int (*externalMemoryGetMappedBuffer)(void**, void*, const void*);
  int (*eventDestroy)(void*);                 // these three only for vsp_rev_shutdown (looked up, not required)
  int (*free)(void*);
  int (*destroyExternalMemory)(void*);
} g_hip;
const int kHipD2D = 3, kHipGte = 0;
bool g_rev = false, g_revRunning = false, g_revBroken = false;
bool g_revStop = false, g_revWorkerAlive = false;  // vsp_rev_shutdown: the worker leaves once its queue is empty
void* g_rlandHipExt = nullptr;  // HIP's import of the landing buffer
int g_rlandHipFd = -1;          // its dma-buf, which HIP keeps open even after hipDestroyExternalMemory
ino_t g_rlandHipIno = 0;
dev_t g_rlandHipDev = 0;
bool g_revSync = false;         // VRAMSHARE_PARK_SYNC=1: the caller's thread does each chunk (no wait queued on its stream)
Piece g_rland;                  // 3 slots of the AMD card's video memory: CUDA sees g_rland.ptr, HIP g_rlandHip
char* g_rlandHip = nullptr;
volatile uint32_t* g_rcounter = nullptr;  // HIP host memory: the CPU writes it, the AMD card's streams wait on it
void* g_rcounterDev = nullptr;
void* g_rEv[kRing] = {};
uint32_t g_rIssued = 0, g_rDone = 0;
struct RChunk { CUdeviceptr src; size_t n; uint32_t seq; };
std::deque<RChunk>& g_rChunks = *new std::deque<RChunk>;
std::mutex& g_rMu = *new std::mutex;
std::mutex& g_rStoreMu = *new std::mutex;
std::condition_variable& g_rCv = *new std::condition_variable;
CUstream g_rStream = nullptr, g_rStoreStream = nullptr, g_rSyncStream = nullptr;
std::map<CUdeviceptr, size_t>& g_rLive = *new std::map<CUdeviceptr, size_t>;
size_t g_rLiveBytes = 0;
std::string g_revErr;

// The worker: for each chunk, once the AMD card copied the slot's previous chunk out (its HIP event), the NVIDIA card
// writes the chunk into the slot (a CUDA copy on the library's own stream: no other CUDA work runs in this program),
// then the counter moves on and the AMD card's stream copies the slot out.
void rev_worker() {
  cuCtxSetCurrent(g_ctx);
  std::unique_lock<std::mutex> lk(g_rMu);
  for (;;) {
    g_rCv.wait(lk, [] { return !g_rChunks.empty() || g_revStop; });
    if (g_rChunks.empty()) {  // vsp_rev_shutdown
      g_revWorkerAlive = false;
      g_rCv.notify_all();
      return;
    }
    const RChunk c = g_rChunks.front();
    g_rChunks.pop_front();
    const bool broken = g_revBroken;
    lk.unlock();
    const uint32_t prev = c.seq - 2;
    bool ok = !broken && (prev < 2 || g_hip.eventSynchronize(g_rEv[prev % kRing]) == 0) &&
              cuMemcpyAsync(g_rland.ptr + (CUdeviceptr)(c.seq & 1) * g_slot, c.src, c.n, g_rStream) == CUDA_SUCCESS &&
              cuStreamSynchronize(g_rStream) == CUDA_SUCCESS;
    __atomic_store_n(g_rcounter, c.seq, __ATOMIC_RELEASE);
    lk.lock();
    if (!ok && !broken) {
      g_revBroken = true;
      g_revErr = "the NVIDIA card's copy into the landing buffer failed";
    }
    g_rDone = c.seq;
    g_rCv.notify_all();
  }
}

void rev_drain() {
  std::unique_lock<std::mutex> lk(g_rMu);
  g_rCv.wait(lk, [] { return !g_revRunning || g_rDone == g_rIssued; });
}

template <class F> bool sym(void* h, const char* name, F& f) {
  f = (F)dlsym(h, name);
  return f != nullptr;
}

}  // namespace

extern "C" {

int vsp_rev_init(const char* hip_lib, int slot_mib) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_rev) return 0;
  if (!g_vk) return fail("vsp_init first");
  void* h = dlopen(hip_lib, RTLD_NOW | RTLD_NOLOAD);
  if (!h) h = dlopen(hip_lib, RTLD_NOW);
  if (!h) return fail(std::string("no HIP library: ") + dlerror());
  if (!sym(h, "hipStreamWaitValue32", g_hip.streamWaitValue32) || !sym(h, "hipMemcpyAsync", g_hip.memcpyAsync) ||
      !sym(h, "hipEventCreateWithFlags", g_hip.eventCreateWithFlags) || !sym(h, "hipEventRecord", g_hip.eventRecord) ||
      !sym(h, "hipEventSynchronize", g_hip.eventSynchronize) ||
      !sym(h, "hipStreamSynchronize", g_hip.streamSynchronize) ||
      !sym(h, "hipStreamCreateWithFlags", g_hip.streamCreateWithFlags) || !sym(h, "hipStreamQuery", g_hip.streamQuery) ||
      !sym(h, "hipStreamDestroy", g_hip.streamDestroy) || !sym(h, "hipHostMalloc", g_hip.hostMalloc) ||
      !sym(h, "hipHostGetDevicePointer", g_hip.hostGetDevicePointer) ||
      !sym(h, "hipImportExternalMemory", g_hip.importExternalMemory) ||
      !sym(h, "hipExternalMemoryGetMappedBuffer", g_hip.externalMemoryGetMappedBuffer))
    return fail("the HIP library lacks a function this needs");
  if (slot_mib >= 4 && slot_mib <= 512) g_slot = (size_t)slot_mib << 20;
  // The landing buffer: a piece of the AMD card's video memory (imported into CUDA as every piece is) ...
  std::string err;
  {
    std::lock_guard<std::mutex> pk(g_pieceMu);
    if (!new_piece(3 * g_slot, g_rland, err)) return fail("the landing buffer: " + err);
  }
  // ... and into HIP, from a second dma-buf of the same memory.
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = g_rland.mem;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd = -1;
  if (g_getFd(g_vk, &gi, &fd) != VK_SUCCESS || fd < 0) return fail("vkGetMemoryFdKHR for HIP");
  CUDA_EXTERNAL_MEMORY_HANDLE_DESC hd;  // hipExternalMemoryHandleDesc has the same layout
  memset(&hd, 0, sizeof hd);
  hd.type = (CUexternalMemoryHandleType)1;  // hipExternalMemoryHandleTypeOpaqueFd: amdgpu's export is a dma-buf
  hd.handle.fd = fd;
  hd.size = g_rland.size;
  void* hext = nullptr;
  struct stat fst;
  g_rlandHipIno = fstat(fd, &fst) == 0 ? fst.st_ino : 0;
  g_rlandHipDev = g_rlandHipIno ? fst.st_dev : 0;
  if (g_hip.importExternalMemory(&hext, &hd) != 0) { close(fd); return fail("hipImportExternalMemory of the landing buffer"); }
  g_rlandHipExt = hext;
  g_rlandHipFd = fd;
  sym(h, "hipEventDestroy", g_hip.eventDestroy);
  sym(h, "hipFree", g_hip.free);
  sym(h, "hipDestroyExternalMemory", g_hip.destroyExternalMemory);
  CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd;  // hipExternalMemoryBufferDesc likewise
  memset(&bd, 0, sizeof bd);
  bd.size = g_rland.size;
  void* hp = nullptr;
  if (g_hip.externalMemoryGetMappedBuffer(&hp, hext, &bd) != 0) return fail("hipExternalMemoryGetMappedBuffer");
  g_rlandHip = (char*)hp;
  void* hc = nullptr;
  if (g_hip.hostMalloc(&hc, 4096, 0x40000002u /* mapped | coherent */) != 0) return fail("hipHostMalloc");
  g_rcounter = (volatile uint32_t*)hc;
  *g_rcounter = 0;
  if (g_hip.hostGetDevicePointer(&g_rcounterDev, hc, 0) != 0) return fail("hipHostGetDevicePointer");
  for (void*& e : g_rEv)
    if (g_hip.eventCreateWithFlags(&e, 2 /* hipEventDisableTiming */) != 0) return fail("hipEventCreateWithFlags");
  {
    Push on;
    if (!on.ok || cuStreamCreate(&g_rStream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuStreamCreate(&g_rStoreStream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuStreamCreate(&g_rSyncStream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
      return fail("cuStreamCreate");
  }
  // A HIP stream waits on the counter until the CPU writes it.
  void* s = nullptr;
  if (g_hip.streamCreateWithFlags(&s, 1 /* non-blocking */) != 0) return fail("hipStreamCreateWithFlags");
  if (g_hip.streamWaitValue32(s, g_rcounterDev, 1, kHipGte, 0xffffffffu) != 0) return fail("hipStreamWaitValue32");
  const bool early = g_hip.streamQuery(s) == 0;
  __atomic_store_n(g_rcounter, 1u, __ATOMIC_RELEASE);
  bool seen = false;
  for (int i = 0; i < 2000 && !seen; i++) {
    seen = g_hip.streamQuery(s) == 0;
    if (!seen) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (!seen) return fail("the AMD card's stream never saw the CPU's write to the counter");
  g_hip.streamDestroy(s);
  if (early) return fail("the AMD card's stream did not wait on the counter");
  g_rIssued = g_rDone = 1;
  const char* sy = getenv("VRAMSHARE_PARK_SYNC");
  g_revSync = sy && *sy == '1';
  g_rev = g_revRunning = true;
  g_revStop = false;
  g_revWorkerAlive = true;
  std::thread(rev_worker).detach();
  return 0;
}

// Undoes vsp_rev_init, for a program that decides not to use the NVIDIA card after all: waits for the chunks handed out,
// stops the worker, and frees the landing buffer (HIP's and CUDA's imports and the AMD card's memory), the CUDA streams
// and the HIP events. Every buffer of vsp_rev_alloc must be freed first. The counter's 4 KiB of host memory stay (a
// stream may still be about to read its last value). vsp_shutdown afterwards lets the rest go, the CUDA context included.
int vsp_rev_shutdown(void) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_rev) return 0;
  {
    std::lock_guard<std::mutex> rl(g_rMu);
    if (g_rLiveBytes) return fail("vsp_rev_shutdown: " + std::to_string(g_rLiveBytes) + " bytes still allocated");
  }
  rev_drain();
  {
    std::unique_lock<std::mutex> rl(g_rMu);
    g_revStop = true;
    g_rCv.notify_all();
    g_rCv.wait(rl, [] { return !g_revWorkerAlive; });
    g_revRunning = false;
  }
  {
    Push on;
    for (CUstream* st : {&g_rStream, &g_rStoreStream, &g_rSyncStream}) {
      if (*st) {
        cuStreamSynchronize(*st);
        cuStreamDestroy(*st);
      }
      *st = nullptr;
    }
  }
  for (void*& e : g_rEv) {
    if (e && g_hip.eventSynchronize(e) == 0 && g_hip.eventDestroy) g_hip.eventDestroy(e);
    e = nullptr;
  }
  if (g_rlandHip && g_hip.free) g_hip.free(g_rlandHip);
  g_rlandHip = nullptr;
  if (g_rlandHipExt && g_hip.destroyExternalMemory) g_hip.destroyExternalMemory(g_rlandHipExt);
  g_rlandHipExt = nullptr;
  // HIP does not close the dma-buf it imported (ROCm 7: it was still open afterwards, holding the 192 MiB); closed here
  // when the descriptor is still that dma-buf.
  struct stat fst;
  if (g_rlandHipFd >= 0 && g_rlandHipIno && fstat(g_rlandHipFd, &fst) == 0 && fst.st_ino == g_rlandHipIno &&
      fst.st_dev == g_rlandHipDev)
    close(g_rlandHipFd);
  g_rlandHipFd = -1;
  {
    std::lock_guard<std::mutex> pk(g_pieceMu);
    release(g_rland);
  }
  g_revBroken = false;
  g_revErr.clear();
  g_rev = false;
  return 0;
}

unsigned long long vsp_rev_alloc(unsigned long long bytes) {
  Push on;
  CUdeviceptr p = 0;
  if (!on.ok) { fail("no CUDA context"); return 0; }
  CUresult r = cuMemAlloc(&p, (size_t)bytes);
  if (r != CUDA_SUCCESS) { fail("the NVIDIA card has no room for " + std::to_string(bytes) + " bytes (" + std::to_string((int)r) + ")"); return 0; }
  std::lock_guard<std::mutex> lk(g_rMu);
  g_rLive[p] = (size_t)bytes;
  g_rLiveBytes += (size_t)bytes;
  return (unsigned long long)p;
}

int vsp_rev_free(unsigned long long ptr) {
  rev_drain();  // a chunk handed to the worker may still be read from it
  size_t n;
  {
    std::lock_guard<std::mutex> lk(g_rMu);
    auto it = g_rLive.find((CUdeviceptr)ptr);
    if (it == g_rLive.end()) return fail("vsp_rev_free: not a pointer vsp_rev_alloc handed out");
    n = it->second;
    g_rLive.erase(it);
    g_rLiveBytes -= n;
  }
  Push on;
  return cuMemFree((CUdeviceptr)ptr) == CUDA_SUCCESS ? 0 : fail("cuMemFree");
}

unsigned long long vsp_rev_live(void) {
  std::lock_guard<std::mutex> lk(g_rMu);
  return g_rLiveBytes;
}

unsigned long long vsp_rev_vram_free(void) {
  Push on;
  size_t f = 0, t = 0;
  if (!on.ok || cuMemGetInfo(&f, &t) != CUDA_SUCCESS) return ~0ULL;
  return f;
}

int vsp_rev_fetch(int n, const unsigned long long* dst, const unsigned long long* src, const unsigned long long* size,
                  unsigned long long stream, int wait) {
  if (!g_rev) return fail("vsp_rev_init first");
  void* s = (void*)stream;
  std::unique_lock<std::mutex> lk(g_rMu);
  if (g_revBroken) return fail("fetch: " + g_revErr);
  if (wait < 0 ? g_revSync : wait != 0) {
    // Waiting: each chunk, once the slot's last copy out is done, the NVIDIA card writes it (the call waits), then the
    // copy out is queued on the stream. The thread's chunks first (they write the slots too).
    g_rCv.wait(lk, [] { return g_rDone == g_rIssued; });
    Push on;
    if (!on.ok) return fail("no CUDA context");
    for (int i = 0; i < n; i++)
      for (size_t done = 0; done < size[i]; done += g_slot) {
        const size_t len = size[i] - done < g_slot ? size[i] - done : g_slot;
        const uint32_t seq = g_rIssued + 1;
        if (seq - 2 >= 2 && g_hip.eventSynchronize(g_rEv[(seq - 2) % kRing]) != 0) return fail("fetch: hipEventSynchronize");
        if (cuMemcpyAsync(g_rland.ptr + (CUdeviceptr)(seq & 1) * g_slot, (CUdeviceptr)(src[i] + done), len,
                          g_rSyncStream) != CUDA_SUCCESS || cuStreamSynchronize(g_rSyncStream) != CUDA_SUCCESS)
          return fail("fetch: the NVIDIA card's copy into the landing buffer");
        if (g_hip.memcpyAsync((void*)(dst[i] + done), g_rlandHip + (size_t)(seq & 1) * g_slot, len, kHipD2D, s) != 0 ||
            g_hip.eventRecord(g_rEv[seq % kRing], s) != 0)
          return fail("fetch: could not queue the copy out of the landing buffer");
        g_rIssued = g_rDone = seq;
      }
    return 0;
  }
  for (int i = 0; i < n; i++)
    for (size_t done = 0; done < size[i]; done += g_slot) {
      const size_t len = size[i] - done < g_slot ? size[i] - done : g_slot;
      g_rCv.wait(lk, [] { return g_rIssued - g_rDone < kAhead; });
      const uint32_t seq = g_rIssued + 1;
      if (g_hip.streamWaitValue32(s, g_rcounterDev, seq, kHipGte, 0xffffffffu) != 0)
        return fail("fetch: could not queue the wait on the stream");
      const bool queued =
          g_hip.memcpyAsync((void*)(dst[i] + done), g_rlandHip + (size_t)(seq & 1) * g_slot, len, kHipD2D, s) == 0 &&
          g_hip.eventRecord(g_rEv[seq % kRing], s) == 0;
      g_rIssued = seq;
      g_rChunks.push_back({(CUdeviceptr)(src[i] + done), len, seq});  // the wait is queued: the worker passes it
      g_rCv.notify_all();
      if (!queued) {
        g_revBroken = true;
        g_revErr = "could not queue the copy out of the landing buffer";
        return fail("fetch: " + g_revErr);
      }
    }
  return 0;
}

int vsp_rev_store(int n, const unsigned long long* dst, const unsigned long long* src, const unsigned long long* size,
                  unsigned long long stream) {
  if (!g_rev) return fail("vsp_rev_init first");
  void* s = (void*)stream;
  std::lock_guard<std::mutex> sk(g_rStoreMu);  // the third slot
  Push on;
  if (!on.ok) return fail("no CUDA context");
  char* slotHip = g_rlandHip + 2 * g_slot;
  const CUdeviceptr slot = g_rland.ptr + 2 * g_slot;
  for (int i = 0; i < n; i++)
    for (size_t done = 0; done < size[i]; done += g_slot) {
      const size_t len = size[i] - done < g_slot ? size[i] - done : g_slot;
      if (g_hip.memcpyAsync(slotHip, (const void*)(src[i] + done), len, kHipD2D, s) != 0 ||
          g_hip.streamSynchronize(s) != 0)
        return fail("store: the AMD card's copy into the landing buffer");
      if (cuMemcpyAsync((CUdeviceptr)(dst[i] + done), slot, len, g_rStoreStream) != CUDA_SUCCESS ||
          cuStreamSynchronize(g_rStoreStream) != CUDA_SUCCESS)
        return fail("store: the NVIDIA card's copy out of the landing buffer");
    }
  return 0;
}

const char* vsp_rev_card(void) {
  static char name[256];
  name[0] = 0;
  cuDeviceGetName(name, sizeof name, g_dev);
  return name;
}

void vsp_shutdown(void) {
  stop_reserve();
  drain_async();
  {
    std::unique_lock<std::mutex> lk(g_jobMu);
    g_asyncStop = true;
    g_jobCv.notify_all();
    g_jobCv.wait(lk, [] { return !g_asyncRunning; });
  }
  // The counter and the chunk events stay: a stream may still be about to read the counter's last value.
  std::lock_guard<std::mutex> lk(g_mu);
  for (auto& p : g_pieces) release(p);
  g_pieces.clear();
  g_live.clear();
  if (g_push || g_nv) {
    {
      Push on;
      for (CUevent& e : g_slotEv) if (e) cuEventDestroy(e);
      if (g_landing) cuMemFree(g_landing);
      if (g_landExt) cuDestroyExternalMemory(g_landExt);
    }
    if (g_fence) vkDestroyFence(g_vk, g_fence, nullptr);
    if (g_pool) vkDestroyCommandPool(g_vk, g_pool, nullptr);
    if (g_amdBuf) vkDestroyBuffer(g_vk, g_amdBuf, nullptr);
    if (g_amdMem) vkFreeMemory(g_vk, g_amdMem, nullptr);
    if (g_nvBuf) vkDestroyBuffer(g_nv, g_nvBuf, nullptr);
    if (g_nvMem) vkFreeMemory(g_nv, g_nvMem, nullptr);
    if (g_nv) vkDestroyDevice(g_nv, nullptr);
    g_push = false;
    g_nv = VK_NULL_HANDLE;
  }
  if (g_vk) vkDestroyDevice(g_vk, nullptr);
  if (g_inst) vkDestroyInstance(g_inst, nullptr);
  g_vk = VK_NULL_HANDLE;
  g_inst = VK_NULL_HANDLE;
  g_pd = VK_NULL_HANDLE;  // from the instance just destroyed: a later vsp_init looks again
  if (g_ctx) cuDevicePrimaryCtxRelease(g_dev);
  g_ctx = nullptr;
}

}  // extern "C"
