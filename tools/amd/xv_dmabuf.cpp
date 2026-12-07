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

static Buf staging(Gpu& g, VkDeviceSize bytes) {
  return alloc_buffer(g, bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, false);
}

static void upload(Gpu& g, Buf& dst, VkDeviceSize bytes, uint32_t seed) {
  Buf st = staging(g, bytes);
  uint32_t* p;
  VK(vkMapMemory(g.dev, st.m, 0, bytes, 0, (void**)&p));
  for (uint64_t i = 0; i < bytes / 4; i++) p[i] = pattern(i, seed);
  vkUnmapMemory(g.dev, st.m);
  VkCommandBuffer cb = begin(g);
  VkBufferCopy c{0, 0, bytes};
  vkCmdCopyBuffer(cb, st.b, dst.b, 1, &c);
  finish(g, cb);
  vkDestroyBuffer(g.dev, st.b, nullptr);
  vkFreeMemory(g.dev, st.m, nullptr);
}

static uint64_t check(Gpu& g, Buf& src, VkDeviceSize bytes, uint32_t seed) {
  Buf st = staging(g, bytes);
  VkCommandBuffer cb = begin(g);
  VkBufferCopy c{0, 0, bytes};
  vkCmdCopyBuffer(cb, src.b, st.b, 1, &c);
  finish(g, cb);
  uint32_t* p;
  VK(vkMapMemory(g.dev, st.m, 0, bytes, 0, (void**)&p));
  uint64_t bad = 0;
  for (uint64_t i = 0; i < bytes / 4; i++) bad += p[i] != pattern(i, seed);
  vkUnmapMemory(g.dev, st.m);
  vkDestroyBuffer(g.dev, st.b, nullptr);
  vkFreeMemory(g.dev, st.m, nullptr);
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

// The exporter: a GPU's device-local memory, or system RAM through udmabuf.
struct Exporter {
  Gpu* gpu = nullptr;  // null: udmabuf
  Buf buf;
  int memfd = -1;
  uint32_t* host = nullptr;
  VkDeviceSize bytes = 0;

  int export_fd() {
    if (gpu) {
      VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
      gfi.memory = buf.m;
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
    c.offset = 0;
    c.size = bytes;
    int fd = ioctl(dev, UDMABUF_CREATE, &c);
    if (fd < 0) { perror("UDMABUF_CREATE"); exit(2); }
    close(dev);
    return fd;
  }
  // The importing GPU may reach system RAM without snooping the CPU caches (NVIDIA's memory type 0 for a foreign
  // dma-buf does): write CPU data back before the GPU reads, drop stale lines before the CPU checks.
  void flush_host() {
    for (uint64_t off = 0; off < bytes; off += 64) __builtin_ia32_clflush((char*)host + off);
    __builtin_ia32_mfence();
  }
  void write_pattern(uint32_t seed) {
    if (gpu) { upload(*gpu, buf, bytes, seed); return; }
    for (uint64_t i = 0; i < bytes / 4; i++) host[i] = pattern(i, seed);
    flush_host();
  }
  uint64_t count_wrong(uint32_t seed) {
    if (gpu) return check(*gpu, buf, bytes, seed);
    flush_host();
    uint64_t bad = 0;
    for (uint64_t i = 0; i < bytes / 4; i++) bad += host[i] != pattern(i, seed);
    return bad;
  }
  double fill_gbs(int reps) {
    if (!gpu) return 0;
    double s = timed(*gpu, reps, [&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, buf.b, 0, bytes, 0); });
    return bytes / s / 1e9;
  }
};

// Imports a dma-buf fd (taken over on success) into `g` as a transfer buffer; exits on failure.
static Buf import_dmabuf(Gpu& g, int fd, VkDeviceSize bytes) {
  VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
  VK(g.getFdProps(g.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp));
  Buf bi;
  bi.b = make_buffer(g, bytes, true);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g.dev, bi.b, &req);
  uint32_t bits = req.memoryTypeBits & fdp.memoryTypeBits;
  if (!bits) { fprintf(stderr, "%s cannot import the dma-buf\n", g.name.c_str()); exit(2); }
  bi.type = __builtin_ctz(bits);
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  imp.fd = fd;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &imp;
  mai.allocationSize = std::max<VkDeviceSize>(req.size, bytes);
  mai.memoryTypeIndex = bi.type;
  VK(vkAllocateMemory(g.dev, &mai, nullptr, &bi.m));
  VK(vkBindBufferMemory(g.dev, bi.b, bi.m, 0));
  return bi;
}

// The route without sharing: S copies its VRAM into one system-RAM buffer (a udmabuf both GPUs import), D copies it
// into its own VRAM. Each hop timed on its own GPU; D checks every word.
static int staged(Gpu& S, Gpu& D, VkDeviceSize bytes, int reps) {
  Exporter host;
  host.bytes = bytes;
  host.memfd = memfd_create("xv_staged", MFD_ALLOW_SEALING);
  if (host.memfd < 0 || ftruncate(host.memfd, bytes) != 0 || fcntl(host.memfd, F_ADD_SEALS, F_SEAL_SHRINK) != 0) {
    perror("memfd");
    return 2;
  }
  host.host = (uint32_t*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, host.memfd, 0);
  int fd = host.export_fd();
  host.flush_host();
  Buf hs = import_dmabuf(S, dup(fd), bytes), hd = import_dmabuf(D, dup(fd), bytes);
  printf("system RAM buffer imported: %s type %u, %s type %u\n", S.name.c_str(), hs.type, D.name.c_str(), hd.type);
  Buf sl = alloc_buffer(S, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
  Buf dl = alloc_buffer(D, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
  upload(S, sl, bytes, 0x7a11c0de);
  VkBufferCopy whole{0, 0, bytes}, four{0, 0, 4};
  double t1 = timed(S, reps, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, sl.b, hs.b, 1, &whole); });
  double t2 = timed(D, reps, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, hd.b, dl.b, 1, &whole); });
  uint64_t bad = check(D, dl, bytes, 0x7a11c0de);
  double l1 = timed(S, 10000, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, sl.b, hs.b, 1, &four); });
  double l2 = timed(D, 10000, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, hd.b, dl.b, 1, &four); });
  double g1 = bytes / t1 / 1e9, g2 = bytes / t2 / 1e9;
  printf("hop 1, %s VRAM -> system RAM: %6.2f GB/s\n", S.name.c_str(), g1);
  printf("hop 2, system RAM -> %s VRAM: %6.2f GB/s\n", D.name.c_str(), g2);
  printf("through system RAM, one hop after the other: %6.2f GB/s; with the hops overlapped at best: %6.2f GB/s\n",
         bytes / (t1 + t2) / 1e9, std::min(g1, g2));
  printf("4-byte copy through system RAM: %6.2f + %6.2f us (plus the wait between the two GPUs)\n", l1 * 1e6, l2 * 1e6);
  printf("checked on %s: %s (%llu wrong words)\n%s\n", D.name.c_str(), bad ? "WRONG" : "OK", (unsigned long long)bad,
         bad ? "FAIL" : "ALL OK");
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
  VkDeviceSize bytes = (argc > 3 ? atoll(argv[3]) : 64) << 20;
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
    return staged(gpus[ia], B, bytes, reps);
  }
  open_gpu(B);
  printf("B copies on queue family %u%s\n", B.qf, B.want_compute ? " (compute, no graphics)" : "");
  Exporter A;
  A.bytes = bytes;
  if (udma) {
    A.memfd = memfd_create("xv_dmabuf", MFD_ALLOW_SEALING);
    if (A.memfd < 0 || ftruncate(A.memfd, bytes) != 0 || fcntl(A.memfd, F_ADD_SEALS, F_SEAL_SHRINK) != 0) {
      perror("memfd");
      return 2;
    }
    A.host = (uint32_t*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, A.memfd, 0);
    if (A.host == MAP_FAILED) { perror("mmap"); return 2; }
    printf("A = udmabuf (system RAM), B = %s %s\n", vendor_name(B.vendor), B.name.c_str());
  } else {
    A.gpu = &gpus[ia];
    open_gpu(*A.gpu);
    printf("A = %s %s (%02x:%02x), B = %s %s (%02x:%02x)\n", vendor_name(A.gpu->vendor), A.gpu->name.c_str(),
           A.gpu->pci.pciBus, A.gpu->pci.pciDevice, vendor_name(B.vendor), B.name.c_str(), B.pci.pciBus,
           B.pci.pciDevice);
    A.buf = alloc_buffer(*A.gpu, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true);
    printf("A: %llu MiB in memory type %u (%s), heap %u\n", (unsigned long long)(bytes >> 20), A.buf.type,
           flags_str(A.gpu->mp.memoryTypes[A.buf.type].propertyFlags).c_str(),
           A.gpu->mp.memoryTypes[A.buf.type].heapIndex);
  }
  int fd = A.export_fd();
  printf("A: exported as dma-buf fd %d\n", fd);
  show_dmabuf(bytes, "export");
  show_amdgpu(bytes, "export");
  if (A.gpu) printf("A fills its exported buffer, before B's import: %8.1f GB/s\n", A.fill_gbs(reps));

  VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
  VkResult pr = B.getFdProps(B.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp);
  if (pr != VK_SUCCESS) { printf("B: vkGetMemoryFdPropertiesKHR failed: VkResult %d\nFAIL\n", (int)pr); return 1; }
  Buf bi;
  bi.b = make_buffer(B, bytes, true);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(B.dev, bi.b, &req);
  uint32_t bits = req.memoryTypeBits & fdp.memoryTypeBits;
  printf("B: import allowed in memory types 0x%x (buffer 0x%x, dma-buf 0x%x)\n", bits, req.memoryTypeBits,
         fdp.memoryTypeBits);
  for (uint32_t i = 0; i < B.mp.memoryTypeCount; i++)
    if (bits & (1u << i)) printf("B:   type %u: %s heap %u\n", i, flags_str(B.mp.memoryTypes[i].propertyFlags).c_str(),
                                 B.mp.memoryTypes[i].heapIndex);
  if (!bits) { printf("B cannot import A's dma-buf: no common memory type\nFAIL\n"); return 1; }
  bi.type = getenv("IMPORT_TYPE") ? atoi(getenv("IMPORT_TYPE")) : __builtin_ctz(bits);
  printf("B: importing into memory type %u (%s)\n", bi.type, flags_str(B.mp.memoryTypes[bi.type].propertyFlags).c_str());
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  imp.fd = fd;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &imp;
  mai.allocationSize = std::max<VkDeviceSize>(req.size, bytes);
  mai.memoryTypeIndex = bi.type;
  VkResult ir = vkAllocateMemory(B.dev, &mai, nullptr, &bi.m);
  if (ir != VK_SUCCESS) { printf("B cannot import A's dma-buf: VkResult %d\nFAIL\n", (int)ir); return 1; }
  VK(vkBindBufferMemory(B.dev, bi.b, bi.m, 0));
  printf("B: imported A's memory\n");

  int failures = 0;
  Buf bl = alloc_buffer(B, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
  upload(B, bl, bytes, 0x1234abcd);
  // udmabuf: the kernel zeroed the pages through the CPU caches; dirty lines written back after B's writes would
  // overwrite them.
  if (!A.gpu) A.flush_host();
  VkBufferCopy whole{0, 0, bytes};
  double s = timed(B, reps, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, bl.b, bi.b, 1, &whole); });
  uint64_t bad = A.count_wrong(0x1234abcd);
  printf("B copies into A:   %6.2f GB/s, checked on A: %s (%llu wrong words)\n", bytes / s / 1e9, bad ? "WRONG" : "OK",
         (unsigned long long)bad);
  failures += bad != 0;
  show_dmabuf(bytes, "in use");
  show_amdgpu(bytes, "in use");
  if (A.gpu) printf("A fills its exported buffer, after B's import:  %8.1f GB/s\n", A.fill_gbs(reps));

  A.write_pattern(0x5ee0cafe);
  s = timed(B, reps, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, bi.b, bl.b, 1, &whole); });
  bad = check(B, bl, bytes, 0x5ee0cafe);
  printf("B reads from A:    %6.2f GB/s, checked on B: %s (%llu wrong words)\n", bytes / s / 1e9, bad ? "WRONG" : "OK",
         (unsigned long long)bad);
  failures += bad != 0;

  VkBufferCopy four{0, 0, 4};
  s = timed(B, 10000, [&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, bl.b, bi.b, 1, &four); });
  printf("4-byte copy B -> A: %6.2f us\n", s * 1e6);

  printf("%s\n", failures ? "FAIL" : "ALL OK");
  return failures ? 1 : 0;
}
