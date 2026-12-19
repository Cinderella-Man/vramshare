// Cross-vendor memory sharing through a dma-buf: p2p_dmabuf.cpp for any two Vulkan GPUs (NVIDIA, AMD, ...), or a
// system-RAM dma-buf from udmabuf as the exporter. A exports memory, B imports it, B's copy engine writes into it and
// reads it back, every word is checked on A's side.
//
// For an exporter that can move its buffer (amdgpu), the import may make it leave VRAM: amdgpu hands VRAM only to
// importers that say they can take memory without struct pages (peer2peer), and moves the buffer to system RAM (GTT)
// for the others. So A's fill speed is measured before and after B's import, and amdgpu's own view of the buffer
// (debugfs amdgpu_gem_info) is printed after it.
//
// Build: g++ -O2 -std=c++17 xv_dmabuf.cpp -o xv_dmabuf -lvulkan   (docs/amd.md; the NVIDIA-only version: p2p_dmabuf.cpp)
// usage: xv_dmabuf <A> <B> [MiB]   A, B: indices from the list printed first (GPUs in PCI bus order, any vendor);
//                                   A = u: a udmabuf (system RAM, memfd) as the exporter
// Any size: memory is shared in pieces of PIECE_MIB (default 2048, at most 4094), one dma-buf each, because NVIDIA's
// driver imports only dma-bufs under 4 GiB; B's copies cover every piece, and every word of every piece is checked.
// Copies go in submissions of at most 256 MiB (amdgpu resets a GPU job that runs longer than 10 s).
// Run as root for the debugfs lines.
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <string>
#include <tuple>
#include <vector>

#define VK(x)                                                                              \
  do {                                                                                     \
    VkResult r_ = (x);                                                                     \
    if (r_ != VK_SUCCESS) {                                                                \
      fprintf(stderr, "%s:%d %s failed: VkResult %d\n", __FILE__, __LINE__, #x, (int)r_);  \
      exit(2);                                                                             \
    }                                                                                      \
  } while (0)

struct Gpu {
  VkPhysicalDevice pd{};
  VkDevice dev{};
  VkQueue q{};
  uint32_t qf = 0;
  VkCommandPool pool{};
  float tsPeriod = 1;
  uint32_t vendor = 0;
  bool want_compute = false;
  std::string name;
  VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkGetMemoryFdKHR getFd{};
  PFN_vkGetMemoryFdPropertiesKHR getFdProps{};
};

static const char* kExt[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};

static const char* vendor_name(uint32_t v) {
  return v == 0x10de ? "NVIDIA" : v == 0x1002 ? "AMD" : v == 0x8086 ? "Intel" : "other";
}

static void open_gpu(Gpu& g) {
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &g.pci;
  vkGetPhysicalDeviceProperties2(g.pd, &p2);
  g.name = p2.properties.deviceName;
  g.tsPeriod = p2.properties.limits.timestampPeriod;
  vkGetPhysicalDeviceMemoryProperties(g.pd, &g.mp);
  uint32_t n = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &n, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(n);
  vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &n, qfs.data());
  // QUEUE=compute: a compute queue without graphics (async compute), for the GPU that copies (B)
  bool want_compute = g.want_compute;
  g.qf = UINT32_MAX;
  for (uint32_t i = 0; i < n; i++) {
    if (want_compute && (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
    if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) && qfs[i].timestampValidBits) {
      g.qf = i;
      break;
    }
  }
  if (g.qf == UINT32_MAX) { fprintf(stderr, "no usable queue family on %s\n", g.name.c_str()); exit(2); }
  float prio = 1;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = g.qf;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = 2;
  dci.ppEnabledExtensionNames = kExt;
  VK(vkCreateDevice(g.pd, &dci, nullptr, &g.dev));
  vkGetDeviceQueue(g.dev, g.qf, 0, &g.q);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = g.qf;
  VK(vkCreateCommandPool(g.dev, &pci, nullptr, &g.pool));
  g.getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g.dev, "vkGetMemoryFdKHR");
  g.getFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(g.dev, "vkGetMemoryFdPropertiesKHR");
}

static std::string flags_str(VkMemoryPropertyFlags f) {
  std::string s;
  if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) s += "DEVICE_LOCAL ";
  if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) s += "HOST_VISIBLE ";
  if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) s += "HOST_COHERENT ";
  if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) s += "HOST_CACHED ";
  return s.empty() ? "none" : s;
}

static uint32_t pick_type(const Gpu& g, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
  for (uint32_t i = 0; i < g.mp.memoryTypeCount; i++) {
    auto f = g.mp.memoryTypes[i].propertyFlags;
    if ((bits & (1u << i)) && (f & want) == want && !(f & avoid)) return i;
  }
  return UINT32_MAX;
}

struct Buf {
  VkBuffer b{};
  VkDeviceMemory m{};
  uint32_t type = 0;
};

static VkBuffer make_buffer(Gpu& g, VkDeviceSize size, bool external) {
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext = external ? &ext : nullptr;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer b;
  VK(vkCreateBuffer(g.dev, &bci, nullptr, &b));
  return b;
}

static Buf alloc_buffer(Gpu& g, VkDeviceSize size, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid,
                        bool exportable) {
  Buf r;
  r.b = make_buffer(g, size, exportable);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g.dev, r.b, &req);
  r.type = pick_type(g, req.memoryTypeBits, want, avoid);
  if (r.type == UINT32_MAX) r.type = pick_type(g, req.memoryTypeBits, want, 0);
  if (r.type == UINT32_MAX) { fprintf(stderr, "no memory type with %s on %s\n", flags_str(want).c_str(), g.name.c_str()); exit(2); }
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = exportable ? &exp : nullptr;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = r.type;
  VK(vkAllocateMemory(g.dev, &mai, nullptr, &r.m));
  VK(vkBindBufferMemory(g.dev, r.b, r.m, 0));
  return r;
}

static VkCommandBuffer begin(Gpu& g) {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = g.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cb;
  VK(vkAllocateCommandBuffers(g.dev, &ai, &cb));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(cb, &bi));
  return cb;
}

static void finish(Gpu& g, VkCommandBuffer cb) {
  VK(vkEndCommandBuffer(cb));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence f;
  VK(vkCreateFence(g.dev, &fci, nullptr, &f));
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  VK(vkQueueSubmit(g.q, 1, &si, f));
  VK(vkWaitForFences(g.dev, 1, &f, VK_TRUE, UINT64_MAX));
  vkDestroyFence(g.dev, f, nullptr);
  vkFreeCommandBuffers(g.dev, g.pool, 1, &cb);
}

static void barrier(VkCommandBuffer cb) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
}

template <class F>
static double timed(Gpu& g, int reps, F op) {
  VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qp.queryCount = 2;
  VkQueryPool pool;
  VK(vkCreateQueryPool(g.dev, &qp, nullptr, &pool));
  VkCommandBuffer cb = begin(g);
  vkCmdResetQueryPool(cb, pool, 0, 2);
  op(cb);  // warm-up
  barrier(cb);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
  for (int r = 0; r < reps; r++) {
    op(cb);
    barrier(cb);
  }
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 1);
  finish(g, cb);
  uint64_t ts[2];
  VK(vkGetQueryPoolResults(g.dev, pool, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  vkDestroyQueryPool(g.dev, pool, nullptr);
  return (ts[1] - ts[0]) * (double)g.tsPeriod * 1e-9 / reps;
}

static uint32_t pattern(uint64_t i, uint32_t seed) { return (uint32_t)(i * 2654435761u) ^ seed; }

static const VkDeviceSize kChunk = 256ull << 20;      // staging for upload and check: host memory stays small
static const VkDeviceSize kImportMax = 4ull << 30;    // NVIDIA's driver imports only dma-bufs under 4 GiB

static Buf staging(Gpu& g, VkDeviceSize bytes, bool readback = false) {
  const VkMemoryPropertyFlags vc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  // For reading back: CPU-cached memory where a type has it (reading GiBs from uncached memory takes minutes).
  if (readback) {
    VkBuffer t = make_buffer(g, bytes, false);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g.dev, t, &req);
    vkDestroyBuffer(g.dev, t, nullptr);
    if (pick_type(g, req.memoryTypeBits, vc | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0) != UINT32_MAX)
      return alloc_buffer(g, bytes, vc | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0, false);
  }
  return alloc_buffer(g, bytes, vc, 0, false);
}

static void free_buf(Gpu& g, Buf& b) {
  vkDestroyBuffer(g.dev, b.b, nullptr);
  vkFreeMemory(g.dev, b.m, nullptr);
}

// The pattern at word word0 + i, written into dst through a staging buffer of at most kChunk.
static void upload(Gpu& g, Buf& dst, VkDeviceSize bytes, uint32_t seed, uint64_t word0 = 0) {
  VkDeviceSize cs = std::min(bytes, kChunk);
  Buf st = staging(g, cs);
  uint32_t* p;
  VK(vkMapMemory(g.dev, st.m, 0, cs, 0, (void**)&p));
  for (VkDeviceSize off = 0; off < bytes; off += cs) {
    VkDeviceSize n = std::min(cs, bytes - off);
    for (uint64_t i = 0; i < n / 4; i++) p[i] = pattern(word0 + off / 4 + i, seed);
    VkCommandBuffer cb = begin(g);
    VkBufferCopy c{0, off, n};
    vkCmdCopyBuffer(cb, st.b, dst.b, 1, &c);
    finish(g, cb);
  }
  vkUnmapMemory(g.dev, st.m);
  free_buf(g, st);
}

// Where the wrong words are tells what lost them. Words that go wrong a whole 64-byte line at a time, on line
// boundaries, are CPU cache lines: system RAM reached by a GPU that does not snoop the CPU's caches while stale lines
// sit there. Words fed in in increasing offset order; the first WRONG_LINES lines (default 32) are listed.
struct Wrong {
  struct Line {
    uint64_t off;
    int words;
    uint32_t got, want;
  };
  uint64_t words = 0, lines = 0, whole = 0, pages = 0;
  uint64_t cur = UINT64_MAX, page = UINT64_MAX;
  int n = 0;
  std::vector<Line> shown;
  void add(uint64_t byte, uint32_t got, uint32_t want) {
    words++;
    if ((byte >> 12) != page) { page = byte >> 12; pages++; }
    if ((byte & ~63ull) != cur) {
      close();
      cur = byte & ~63ull;
      lines++;
      static const size_t show = getenv("WRONG_LINES") ? atol(getenv("WRONG_LINES")) : 32;
      if (shown.size() < show) shown.push_back({cur, 0, got, want});
    }
    n++;
  }
  void close() {
    if (cur == UINT64_MAX) return;
    whole += n == 16;
    if (!shown.empty() && shown.back().off == cur) shown.back().words = n;
    n = 0;
  }
  void report(const char* what) {
    close();
    cur = UINT64_MAX;
    if (!words) return;
    printf("%s: %llu wrong words in %llu 64-byte lines (%llu of them wrong in all 16 words), %llu pages of 4 KiB\n", what,
           (unsigned long long)words, (unsigned long long)lines, (unsigned long long)whole, (unsigned long long)pages);
    for (auto& l : shown)
      printf("  at byte 0x%010llx: %2d of 16 words wrong, the first read 0x%08x, expected 0x%08x\n",
             (unsigned long long)l.off, l.words, l.got, l.want);
    if (lines > shown.size()) printf("  ... %llu more lines (WRONG_LINES=n lists more)\n", (unsigned long long)(lines - shown.size()));
  }
};

static uint64_t check(Gpu& g, Buf& src, VkDeviceSize bytes, uint32_t seed, uint64_t word0 = 0, Wrong* w = nullptr) {
  VkDeviceSize cs = std::min(bytes, kChunk);
  Buf st = staging(g, cs, true);
  uint32_t* p;
  VK(vkMapMemory(g.dev, st.m, 0, cs, 0, (void**)&p));
  uint64_t bad = 0;
  for (VkDeviceSize off = 0; off < bytes; off += cs) {
    VkDeviceSize n = std::min(cs, bytes - off);
    VkCommandBuffer cb = begin(g);
    VkBufferCopy c{off, 0, n};
    vkCmdCopyBuffer(cb, src.b, st.b, 1, &c);
    finish(g, cb);
    for (uint64_t i = 0; i < n / 4; i++) {
      uint32_t want = pattern(word0 + off / 4 + i, seed);
      if (p[i] == want) continue;
      bad++;
      if (w) w->add((word0 + off / 4 + i) * 4, p[i], want);
    }
  }
  vkUnmapMemory(g.dev, st.m);
  free_buf(g, st);
  return bad;
}

// The dma-buf's entry in debugfs: exporter name and every attached device.
static void show_dmabuf(VkDeviceSize bytes, const char* when) {
  std::ifstream f("/sys/kernel/debug/dma_buf/bufinfo");
  if (!f) { printf("[%s] dma-buf: debugfs not readable (run as root)\n", when); return; }
  char want[32];
  snprintf(want, sizeof want, "%08llu", (unsigned long long)bytes);
  std::string line;
  bool in = false;
  while (std::getline(f, line)) {
    if (!in && line.rfind(want, 0) == 0) { in = true; printf("[%s] dma-buf: %s\n", when, line.c_str()); continue; }
    if (in) {
      printf("[%s] dma-buf: %s\n", when, line.c_str());
      if (line.find("Total") != std::string::npos) return;
    }
  }
  if (!in) printf("[%s] dma-buf: no %s-byte buffer listed\n", when, want);
}

// amdgpu's own view: where each buffer of this size lives (VRAM / GTT), pinned, exported, imported.
static void show_amdgpu(VkDeviceSize bytes, const char* when) {
  glob_t g{};
  if (glob("/sys/kernel/debug/dri/*/amdgpu_gem_info", 0, nullptr, &g) != 0) return;
  std::string want = " " + std::to_string(bytes) + " byte";
  for (size_t i = 0; i < g.gl_pathc; i++) {
    std::ifstream f(g.gl_pathv[i]);
    std::string line;
    while (std::getline(f, line))
      if (line.find(want) != std::string::npos) printf("[%s] amdgpu_gem_info: %s\n", when, line.c_str());
  }
  globfree(&g);
  glob_t m{};
  if (glob("/sys/class/drm/card*/device/mem_info_vram_used", 0, nullptr, &m) == 0) {
    for (size_t i = 0; i < m.gl_pathc; i++) {
      std::string p = m.gl_pathv[i], gtt = p.substr(0, p.rfind('/')) + "/mem_info_gtt_used";
      std::ifstream v(p), t(gtt);
      unsigned long long vu = 0, tu = 0;
      v >> vu;
      t >> tu;
      printf("[%s] amdgpu %s: VRAM used %llu MiB, GTT used %llu MiB\n", when, p.c_str(), vu >> 20, tu >> 20);
    }
    globfree(&m);
  }
}

// One piece of the shared memory: its place in the whole, A's buffer (a GPU exporter), the dma-buf, B's import of it
// and B's own buffer of the same size.
struct Piece {
  VkDeviceSize off = 0, size = 0;
  Buf a, bi, bl;
  int fd = -1;
};

static std::vector<Piece> split(VkDeviceSize bytes, VkDeviceSize piece) {
  std::vector<Piece> ps;
  for (VkDeviceSize off = 0; off < bytes; off += piece) {
    Piece p;
    p.off = off;
    p.size = std::min(piece, bytes - off);
    ps.push_back(p);
  }
  return ps;
}

// The exporter: a GPU's device-local memory, or system RAM through udmabuf (one memfd, a udmabuf per piece).
struct Exporter {
  Gpu* gpu = nullptr;  // null: udmabuf
  int memfd = -1;
  uint32_t* host = nullptr;
  VkDeviceSize bytes = 0;

  bool open_host(const char* name) {
    memfd = memfd_create(name, MFD_ALLOW_SEALING);
    if (memfd < 0 || ftruncate(memfd, bytes) != 0 || fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK) != 0) {
      perror("memfd");
      return false;
    }
    // Populated now: the kernel zeroes every page here, and no later flush_host faults pages in as it goes.
    host = (uint32_t*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, memfd, 0);
    if (host == MAP_FAILED) { perror("mmap"); return false; }
    return true;
  }
  int export_fd(Piece& p) {
    if (gpu) {
      VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
      gfi.memory = p.a.m;
      gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      int fd = -1;
      VK(gpu->getFd(gpu->dev, &gfi, &fd));
      return fd;
    }
    int dev = open("/dev/udmabuf", O_RDWR);
    if (dev < 0) { perror("/dev/udmabuf"); exit(2); }
    struct udmabuf_create c{};
    c.memfd = memfd;
    c.flags = UDMABUF_FLAGS_CLOEXEC;
    c.offset = p.off;
    c.size = p.size;
    int fd = ioctl(dev, UDMABUF_CREATE, &c);
    if (fd < 0) {
      perror("UDMABUF_CREATE (a piece over udmabuf's size_limit_mb, 64 by default? PIECE_MIB=64 stays under it)");
      exit(2);
    }
    close(dev);
    return fd;
  }
  // The importing GPU may reach system RAM without snooping the CPU caches (NVIDIA's memory type 0 for a foreign
  // dma-buf does, NVIDIA/open-gpu-kernel-modules#1670): write CPU data back before such a GPU reads or writes, and
  // drop stale lines before anything that snoops (the CPU, an AMD card) reads what it wrote. Right before the GPU's
  // turn, on pages already mapped: a flush that faults the pages in as it goes, or one followed by more work (making
  // the udmabufs, imports, uploads), can leave clean copies of zeroed lines in the caches, and a snooping reader is
  // then answered from them instead of from RAM, 64 bytes at a time.
  void flush_host() {
    for (uint64_t off = 0; off < bytes; off += 64) __builtin_ia32_clflush((char*)host + off);
    __builtin_ia32_mfence();
  }
  void write_pattern(std::vector<Piece>& ps, uint32_t seed) {
    if (gpu) {
      for (auto& p : ps) upload(*gpu, p.a, p.size, seed, p.off / 4);
      return;
    }
    for (uint64_t i = 0; i < bytes / 4; i++) host[i] = pattern(i, seed);
    flush_host();
  }
  uint64_t count_wrong(std::vector<Piece>& ps, uint32_t seed, Wrong* w) {
    uint64_t bad = 0;
    if (gpu) {
      for (auto& p : ps) bad += check(*gpu, p.a, p.size, seed, p.off / 4, w);
      return bad;
    }
    flush_host();
    for (uint64_t i = 0; i < bytes / 4; i++) {
      uint32_t want = pattern(i, seed);
      if (host[i] == want) continue;
      bad++;
      w->add(i * 4, host[i], want);
    }
    return bad;
  }
  double fill_gbs(std::vector<Piece>& ps, int reps) {
    if (!gpu) return 0;
    double s = timed(*gpu, reps, [&](VkCommandBuffer cb) {
      for (auto& p : ps) vkCmdFillBuffer(cb, p.a.b, 0, p.size, 0);
    });
    return bytes / s / 1e9;
  }
};

// Imports a dma-buf fd (taken over on success) of `bytes` into `g` as a transfer buffer. false (with a FAIL line) if
// the driver refuses it; never asks for one of 4 GiB or more.
static bool import_dmabuf(Gpu& g, int fd, VkDeviceSize bytes, Buf& out, bool verbose) {
  if (bytes >= kImportMax) {
    fprintf(stderr, "refusing to import %llu bytes as one dma-buf: pieces stay under 4 GiB\n", (unsigned long long)bytes);
    exit(2);
  }
  VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
  VkResult pr = g.getFdProps(g.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp);
  if (pr != VK_SUCCESS) {
    printf("%s: vkGetMemoryFdPropertiesKHR failed: VkResult %d\nFAIL\n", g.name.c_str(), (int)pr);
    return false;
  }
  out.b = make_buffer(g, bytes, true);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g.dev, out.b, &req);
  uint32_t bits = req.memoryTypeBits & fdp.memoryTypeBits;
  if (verbose) {
    printf("%s: import allowed in memory types 0x%x (buffer 0x%x, dma-buf 0x%x)\n", g.name.c_str(), bits,
           req.memoryTypeBits, fdp.memoryTypeBits);
    for (uint32_t i = 0; i < g.mp.memoryTypeCount; i++)
      if (bits & (1u << i))
        printf("%s:   type %u: %s heap %u\n", g.name.c_str(), i, flags_str(g.mp.memoryTypes[i].propertyFlags).c_str(),
               g.mp.memoryTypes[i].heapIndex);
  }
  if (!bits) { printf("%s cannot import the dma-buf: no common memory type\nFAIL\n", g.name.c_str()); return false; }
  out.type = getenv("IMPORT_TYPE") ? atoi(getenv("IMPORT_TYPE")) : __builtin_ctz(bits);
  if (verbose)
    printf("%s: importing into memory type %u (%s)\n", g.name.c_str(), out.type,
           flags_str(g.mp.memoryTypes[out.type].propertyFlags).c_str());
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  imp.fd = fd;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &imp;
  mai.allocationSize = std::max<VkDeviceSize>(req.size, bytes);
  mai.memoryTypeIndex = out.type;
  VkResult ir = vkAllocateMemory(g.dev, &mai, nullptr, &out.m);
  if (ir != VK_SUCCESS) {
    printf("%s cannot import the dma-buf: VkResult %d\nFAIL\n", g.name.c_str(), (int)ir);
    return false;
  }
  VK(vkBindBufferMemory(g.dev, out.b, out.m, 0));
  return true;
}

// One submission copies at most this much. amdgpu resets a GPU job that runs longer than 10 s (its lockup_timeout),
// and between two cards a copy can crawl (a slot behind the chipset, an idle card's link at Gen1): 256 MiB stays well
// inside the limit even at 1 GB/s.
static const VkDeviceSize kSubmit = 256ull << 20;

struct Copy {
  VkBuffer src, dst;
  VkDeviceSize size;
};

static std::vector<Copy> copies(std::vector<Piece>& ps, Buf Piece::*from, Buf Piece::*to) {
  std::vector<Copy> cs;
  for (auto& p : ps) cs.push_back({(p.*from).b, (p.*to).b, p.size});
  return cs;
}

// GPU seconds per repetition for copying every region, in submissions of at most kSubmit bytes, each between two
// timestamps; one repetition first as a warm-up, not counted.
static double timed_copies(Gpu& g, int reps, const std::vector<Copy>& cs) {
  VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qp.queryCount = 2;
  VkQueryPool pool;
  VK(vkCreateQueryPool(g.dev, &qp, nullptr, &pool));
  double total = 0;
  for (int r = -1; r < reps; r++)
    for (auto& c : cs)
      for (VkDeviceSize off = 0; off < c.size; off += kSubmit) {
        VkBufferCopy bc{off, off, std::min(kSubmit, c.size - off)};
        VkCommandBuffer cb = begin(g);
        vkCmdResetQueryPool(cb, pool, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
        vkCmdCopyBuffer(cb, c.src, c.dst, 1, &bc);
        barrier(cb);  // RADV can write the timestamp before a CP DMA copy is done without it
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 1);
        finish(g, cb);
        uint64_t ts[2];
        VK(vkGetQueryPoolResults(g.dev, pool, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        if (r >= 0) total += (ts[1] - ts[0]) * (double)g.tsPeriod * 1e-9;
      }
  vkDestroyQueryPool(g.dev, pool, nullptr);
  return total / reps;
}

// The route without sharing: S copies its VRAM into system RAM (udmabufs both GPUs import, one per piece), D copies it
// into its own VRAM. Each hop timed on its own GPU; D checks every word.
static int staged(Gpu& S, Gpu& D, VkDeviceSize bytes, VkDeviceSize piece, int reps) {
  Exporter host;
  host.bytes = bytes;
  if (!host.open_host("xv_staged")) return 2;
  // per piece: a = S's VRAM, bi = S's import of the system-RAM piece, bl = D's VRAM; D's import kept apart
  std::vector<Piece> ps = split(bytes, piece);
  std::vector<Buf> hd(ps.size());
  for (size_t i = 0; i < ps.size(); i++) {
    Piece& p = ps[i];
    int fd = host.export_fd(p);
    if (!import_dmabuf(S, dup(fd), p.size, p.bi, i == 0) || !import_dmabuf(D, dup(fd), p.size, hd[i], i == 0)) return 1;
    close(fd);
    p.a = alloc_buffer(S, p.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
    p.bl = alloc_buffer(D, p.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
    upload(S, p.a, p.size, 0x7a11c0de, p.off / 4);
  }
  printf("system RAM: %llu MiB in %zu piece(s), imported by %s and %s\n", (unsigned long long)(bytes >> 20), ps.size(),
         S.name.c_str(), D.name.c_str());
  host.flush_host();  // right before S's writes, which do not snoop (flush_host says why)
  double t1 = timed_copies(S, reps, copies(ps, &Piece::a, &Piece::bi));
  host.flush_host();  // and before D's reads, which do: no copy of a line older than S's writes is left to answer them
  std::vector<Copy> hop2;
  for (size_t i = 0; i < ps.size(); i++) hop2.push_back({hd[i].b, ps[i].bl.b, ps[i].size});
  double t2 = timed_copies(D, reps, hop2);
  uint64_t bad = 0;
  Wrong wrong;
  for (auto& p : ps) bad += check(D, p.bl, p.size, 0x7a11c0de, p.off / 4, &wrong);
  VkBufferCopy four{0, 0, 4};
  double l1 = timed(S, 10000, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, ps[0].a.b, ps[0].bi.b, 1, &four); });
  double l2 = timed(D, 10000, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, hd[0].b, ps[0].bl.b, 1, &four); });
  double g1 = bytes / t1 / 1e9, g2 = bytes / t2 / 1e9;
  printf("hop 1, %s VRAM -> system RAM: %6.2f GB/s\n", S.name.c_str(), g1);
  printf("hop 2, system RAM -> %s VRAM: %6.2f GB/s\n", D.name.c_str(), g2);
  printf("through system RAM, one hop after the other: %6.2f GB/s; with the hops overlapped at best: %6.2f GB/s\n",
         bytes / (t1 + t2) / 1e9, std::min(g1, g2));
  printf("4-byte copy through system RAM: %6.2f + %6.2f us (plus the wait between the two GPUs)\n", l1 * 1e6, l2 * 1e6);
  printf("checked on %s: %s (%llu wrong words)\n", D.name.c_str(), bad ? "WRONG" : "OK", (unsigned long long)bad);
  wrong.report("checked on D");
  printf("%s\n", bad ? "FAIL" : "ALL OK");
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <A|u> <B> [MiB]  |  %s s <S> <D> [MiB] (through system RAM)\n", argv[0], argv[0]);
    return 2;
  }
  bool stage = std::string(argv[1]) == "s";
  if (stage) { argv++; argc--; }
  bool udma = std::string(argv[1]) == "u";
  int ia = udma ? -1 : atoi(argv[1]), ib = atoi(argv[2]);
  const long long mib = argc > 3 ? atoll(argv[3]) : 64;
  const long long piece_mib = getenv("PIECE_MIB") ? atoll(getenv("PIECE_MIB")) : 2048;
  if (mib < 1) { fprintf(stderr, "MiB must be 1 or more\n"); return 2; }
  // NVIDIA's driver imports only dma-bufs under 4 GiB, and allocates at most 4094 MiB at once: pieces stay below both.
  if (piece_mib < 1 || piece_mib > 4094) { fprintf(stderr, "PIECE_MIB must be 1 to 4094\n"); return 2; }
  VkDeviceSize bytes = (VkDeviceSize)mib << 20, piece = (VkDeviceSize)piece_mib << 20;
  const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 10;

  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  VkInstance inst;
  VK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> all(n);
  vkEnumeratePhysicalDevices(inst, &n, all.data());
  std::vector<Gpu> gpus;
  for (auto pd : all) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
    Gpu g;
    g.pd = pd;
    g.vendor = p.vendorID;
    g.name = p.deviceName;
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &g.pci;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    gpus.push_back(g);
  }
  std::sort(gpus.begin(), gpus.end(), [](const Gpu& x, const Gpu& y) {
    return std::make_tuple(x.pci.pciDomain, x.pci.pciBus, x.pci.pciDevice) <
           std::make_tuple(y.pci.pciDomain, y.pci.pciBus, y.pci.pciDevice);
  });
  for (size_t i = 0; i < gpus.size(); i++)
    printf("GPU %zu: %s %s (%02x:%02x.%x)\n", i, vendor_name(gpus[i].vendor), gpus[i].name.c_str(),
           gpus[i].pci.pciBus, gpus[i].pci.pciDevice, gpus[i].pci.pciFunction);
  if (ib < 0 || ib >= (int)gpus.size() || (!udma && (ia < 0 || ia >= (int)gpus.size() || ia == ib))) {
    fprintf(stderr, "need A (a GPU index or u) and a different GPU B\n");
    return 2;
  }
  Gpu& B = gpus[ib];
  B.want_compute = getenv("QUEUE") && std::string(getenv("QUEUE")) == "compute";
  if (stage) {
    if (udma) { fprintf(stderr, "staged needs two GPUs\n"); return 2; }
    open_gpu(gpus[ia]);
    open_gpu(B);
    return staged(gpus[ia], B, bytes, piece, reps);
  }
  open_gpu(B);
  printf("B copies on queue family %u%s\n", B.qf, B.want_compute ? " (compute, no graphics)" : "");
  Exporter A;
  A.bytes = bytes;
  std::vector<Piece> ps = split(bytes, piece);
  if (udma) {
    if (!A.open_host("xv_dmabuf")) return 2;
    printf("A = udmabuf (system RAM), B = %s %s\n", vendor_name(B.vendor), B.name.c_str());
  } else {
    A.gpu = &gpus[ia];
    open_gpu(*A.gpu);
    printf("A = %s %s (%02x:%02x), B = %s %s (%02x:%02x)\n", vendor_name(A.gpu->vendor), A.gpu->name.c_str(),
           A.gpu->pci.pciBus, A.gpu->pci.pciDevice, vendor_name(B.vendor), B.name.c_str(), B.pci.pciBus,
           B.pci.pciDevice);
    for (auto& p : ps)
      p.a = alloc_buffer(*A.gpu, p.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true);
    printf("A: memory type %u (%s), heap %u\n", ps[0].a.type,
           flags_str(A.gpu->mp.memoryTypes[ps[0].a.type].propertyFlags).c_str(),
           A.gpu->mp.memoryTypes[ps[0].a.type].heapIndex);
  }
  printf("A: %llu MiB in %zu piece(s) of up to %llu MiB, one dma-buf each\n", (unsigned long long)(bytes >> 20), ps.size(),
         (unsigned long long)(std::min(piece, bytes) >> 20));
  for (auto& p : ps) p.fd = A.export_fd(p);
  show_dmabuf(ps[0].size, "export");
  show_amdgpu(ps[0].size, "export");
  if (A.gpu) printf("A fills its exported buffers, before B's import: %8.1f GB/s\n", A.fill_gbs(ps, reps));

  for (size_t i = 0; i < ps.size(); i++)
    if (!import_dmabuf(B, ps[i].fd, ps[i].size, ps[i].bi, i == 0)) return 1;
  printf("B: imported A's memory (%zu piece(s))\n", ps.size());

  int failures = 0;
  for (auto& p : ps) {
    p.bl = alloc_buffer(B, p.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
    upload(B, p.bl, p.size, 0x1234abcd, p.off / 4);
  }
  // udmabuf: the kernel zeroed the pages through the CPU caches; dirty lines written back after B's writes would
  // overwrite them.
  if (!A.gpu) A.flush_host();
  double s = timed_copies(B, reps, copies(ps, &Piece::bl, &Piece::bi));
  Wrong into;
  uint64_t bad = A.count_wrong(ps, 0x1234abcd, &into);
  printf("B copies into A:   %6.2f GB/s, checked on A: %s (%llu wrong words)\n", bytes / s / 1e9, bad ? "WRONG" : "OK",
         (unsigned long long)bad);
  into.report("checked on A");
  failures += bad != 0;
  show_dmabuf(ps[0].size, "in use");
  show_amdgpu(ps[0].size, "in use");
  if (A.gpu) printf("A fills its exported buffers, after B's import:  %8.1f GB/s\n", A.fill_gbs(ps, reps));

  A.write_pattern(ps, 0x5ee0cafe);
  s = timed_copies(B, reps, copies(ps, &Piece::bi, &Piece::bl));
  bad = 0;
  Wrong from;
  for (auto& p : ps) bad += check(B, p.bl, p.size, 0x5ee0cafe, p.off / 4, &from);
  printf("B reads from A:    %6.2f GB/s, checked on B: %s (%llu wrong words)\n", bytes / s / 1e9, bad ? "WRONG" : "OK",
         (unsigned long long)bad);
  from.report("checked on B");
  failures += bad != 0;

  VkBufferCopy four{0, 0, 4};
  s = timed(B, 10000, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, ps[0].bl.b, ps[0].bi.b, 1, &four); });
  printf("4-byte copy B -> A: %6.2f us\n", s * 1e6);

  printf("%s\n", failures ? "FAIL" : "ALL OK");
  return failures ? 1 : 0;
}
