// kfd_direct.h: memory for HIP kernels mapped through KFD's ioctls directly, at a VA reserved through ROCr
// (VRAMShare's NCCL bridge). Two uses, both found on the RX 470 (gfx803) with Linux 7.0, 2026-12-08:
//  - kfd_import: a dma-buf amdgpu did not export (VRAMShare's NVIDIA VRAM). HIP's and HSA's imports call
//    GET_DMABUF_INFO first, which refuses foreign buffers; IMPORT_DMABUF itself takes them.
//  - kfd_userptr: host pages shared with another process (a memfd). Registered this way they are coherent for a
//    running kernel both ways; through hipHostRegister or hsa_amd_memory_lock_to_pool they are not (the kernel never
//    sees the other side's writes, and its own stay in its L2 until it ends).
// HIP's copy functions don't know these addresses; kernels use them like any device pointer.
#pragma once
#include <fcntl.h>
#include <glob.h>
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

namespace kfdd {

// The KFD gpu_id of the HIP device in use: the topology node whose PCI address (properties: domain, location_id =
// bus << 8 | device << 3 | function) is the device's. The first GPU node if none matches (or the device can't be
// asked). The first GPU node alone was wrong with an APU or a second AMD card. Thread-safe (PyTorch's watchdog
// thread may tear a communicator down while another thread sets one up).
inline uint32_t gpu_id() {
  static std::mutex mu;
  static int cachedDev = -2;
  static uint32_t cached = 0;
  int dev = -1;
  if (hipGetDevice(&dev) != hipSuccess) dev = -1;
  std::lock_guard<std::mutex> lock(mu);
  if (dev == cachedDev) return cached;
  unsigned dom = 0, bus = 0, sl = 0, fn = 0;
  char bdf[32] = {0};
  bool have = dev >= 0 && hipDeviceGetPCIBusId(bdf, sizeof bdf, dev) == hipSuccess &&
              sscanf(bdf, "%x:%x:%x.%x", &dom, &bus, &sl, &fn) == 4;
  const unsigned loc = (bus << 8) | (sl << 3) | fn;
  uint32_t first = 0, match = 0;
  glob_t g{};
  if (glob("/sys/class/kfd/kfd/topology/nodes/*", 0, nullptr, &g) == 0)
    for (size_t i = 0; i < g.gl_pathc && !match; i++) {
      uint32_t id = 0;
      std::string base = g.gl_pathv[i];
      FILE* f = fopen((base + "/gpu_id").c_str(), "r");
      if (f) {
        if (fscanf(f, "%u", &id) != 1) id = 0;
        fclose(f);
      }
      if (!id) continue;  // a CPU node
      if (!first) first = id;
      if (!have) continue;
      unsigned nloc = ~0u, ndom = 0;
      if ((f = fopen((base + "/properties").c_str(), "r"))) {
        char key[64];
        unsigned long long v;
        while (fscanf(f, "%63s %llu", key, &v) == 2) {
          if (!strcmp(key, "location_id")) nloc = (unsigned)v;
          if (!strcmp(key, "domain")) ndom = (unsigned)v;
        }
        fclose(f);
      }
      if (nloc == loc && ndom == dom) match = id;
    }
  globfree(&g);
  if (!match && first)
    fprintf(stderr, "kfd_direct: no KFD node at PCI %04x:%02x:%02x.%x (HIP device %d): the first GPU node (gpu_id %u)\n",
            dom, bus, sl, fn, dev, first);
  cachedDev = dev;
  cached = match ? match : first;
  return cached;
}

inline int kfd_fd() {
  static int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  return fd;
}

// KFD's ioctls, retried when a signal or a busy driver interrupts them (as libhsakmt does; the map ioctl resumes
// from its n_success).
inline int kfd_ioctl(unsigned long req, void* arg) {
  int r;
  do r = ioctl(kfd_fd(), req, arg); while (r == -1 && (errno == EINTR || errno == EAGAIN));
  return r;
}

// Maps for one GPU. *mapped tells release() whether to unmap, also when the ioctl reported an error after mapping.
inline bool map(uint64_t handle, uint32_t gid, std::string& err, bool* mapped) {
  kfd_ioctl_map_memory_to_gpu_args ma{};
  ma.handle = handle;
  ma.device_ids_array_ptr = (uint64_t)&gid;
  ma.n_devices = 1;
  const int r = kfd_ioctl(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &ma);
  *mapped = r == 0 || ma.n_success == 1;
  if (r) {
    err = std::string("MAP_MEMORY_TO_GPU: ") + strerror(errno);
    return false;
  }
  return true;
}

// What release() needs to undo a mapping: the KFD handle, the reserved VA and its size, and the GPU it is mapped
// for (kept here: at teardown the current device may be another one, or not askable).
struct Mapping {
  void* va = nullptr;
  uint64_t handle = 0;
  size_t size = 0;
  uint32_t gid = 0;
  bool mapped = false;
};

// Unmaps a mapping from its GPU, frees its KFD object and returns the VA to ROCr. The GPU must be done with it (the
// caller synchronizes first). Also undoes a half-made mapping (import / userptr failing midway).
inline void release(Mapping& m) {
  if (m.handle) {
    uint32_t gid = m.gid ? m.gid : gpu_id();
    kfd_ioctl_unmap_memory_from_gpu_args ua{};
    ua.handle = m.handle;
    ua.device_ids_array_ptr = (uint64_t)&gid;
    ua.n_devices = 1;
    if (m.mapped) kfd_ioctl(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &ua);
    kfd_ioctl_free_memory_of_gpu_args fa{};
    fa.handle = m.handle;
    kfd_ioctl(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fa);
  }
  if (m.va) hsa_amd_vmem_address_free(m.va, m.size);
  m = Mapping{};
}

// A dma-buf (any exporter) mapped for this process's GPU; *size gets its size. nullptr and err on failure (with
// everything it reserved released). With `out`, what release() needs (empty on failure).
inline void* import(int dmabuf_fd, size_t* size, std::string& err, Mapping* out = nullptr) {
  if (out) *out = Mapping{};
  off_t sz = lseek(dmabuf_fd, 0, SEEK_END);
  lseek(dmabuf_fd, 0, SEEK_SET);
  if (sz <= 0) { err = std::string("lseek: ") + strerror(errno); return nullptr; }
  Mapping m;
  m.size = (size_t)sz;
  if (hsa_amd_vmem_address_reserve(&m.va, m.size, 0, 0) != HSA_STATUS_SUCCESS) { err = "vmem_address_reserve"; return nullptr; }
  m.gid = gpu_id();
  kfd_ioctl_import_dmabuf_args ia{};
  ia.va_addr = (uint64_t)m.va;
  ia.gpu_id = m.gid;
  ia.dmabuf_fd = (uint32_t)dmabuf_fd;
  if (kfd_ioctl(AMDKFD_IOC_IMPORT_DMABUF, &ia)) { err = std::string("IMPORT_DMABUF: ") + strerror(errno); release(m); return nullptr; }
  m.handle = ia.handle;
  if (!map(m.handle, m.gid, err, &m.mapped)) { release(m); return nullptr; }
  if (out) *out = m;
  *size = m.size;
  return m.va;
}

// Host pages at `cpu` (page aligned, e.g. an mmap'ed memfd) mapped for this process's GPU. nullptr and err on
// failure (everything it reserved released). With `out`, what release() needs (empty on failure).
inline void* userptr(void* cpu, size_t size, std::string& err, Mapping* out = nullptr) {
  if (out) *out = Mapping{};
  Mapping m;
  m.size = size;
  if (hsa_amd_vmem_address_reserve(&m.va, size, 0, 0) != HSA_STATUS_SUCCESS) { err = "vmem_address_reserve"; return nullptr; }
  m.gid = gpu_id();
  kfd_ioctl_alloc_memory_of_gpu_args a{};
  a.va_addr = (uint64_t)m.va;
  a.size = size;
  a.mmap_offset = (uint64_t)cpu;
  a.gpu_id = m.gid;
  a.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
  if (kfd_ioctl(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a)) { err = std::string("ALLOC_MEMORY_OF_GPU userptr: ") + strerror(errno); release(m); return nullptr; }
  m.handle = a.handle;
  if (!map(m.handle, m.gid, err, &m.mapped)) { release(m); return nullptr; }
  if (out) *out = m;
  return m.va;
}

}  // namespace kfdd
