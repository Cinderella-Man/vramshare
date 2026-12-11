// vramshare_cuda.h: a CUDA pointer on an NVIDIA GPU into another GPU's video memory (another NVIDIA card's, or an AMD
// card's), from that memory's dma-buf. The route the NCCL fork's direct mode uses:
//   1. the importing GPU's nvidia-drm render node imports the dma-buf (PRIME_FD_TO_HANDLE); nvidia-drm attaches it and
//      builds an RM system-memory object over the exporter's addresses;
//   2. DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY puts that RM object into an empty /dev/nvidiactl fd (as NVIDIA's
//      Vulkan driver does to map an imported dma-buf);
//   3. CUDA imports that fd as an opaque fd (cuImportExternalMemory) and maps it: kernels and copies on the importing
//      GPU then read and write the other GPU's memory across PCIe.
// Needs: for another NVIDIA card's memory, VRAMShare's nvidia-drm with peer_vidmem_dmabuf=1; for an AMD card's memory,
// amdgpu_nv_peer loaded (docs/amd.md), or the import lands in system RAM. The importing CUDA device's context current.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <string>

namespace vramshare {

struct PrimeHandle {
  uint32_t handle, flags;
  int32_t fd;
};
struct GemClose {
  uint32_t handle, pad;
};
struct ExportDmabufMemory {  // drm_nvidia_gem_export_dmabuf_memory_params (nv_drm_common_ioctl.h)
  uint32_t handle, pad;
  uint64_t nvkms_params_ptr, nvkms_params_size;
};
struct NvKmsExportMemory {  // NvKmsKapiPrivExportMemoryParams (nvkms-kapi-private.h)
  int memFd;
};
#define VRAMSHARE_IOCTL_PRIME_FD_TO_HANDLE _IOWR('d', 0x2e, vramshare::PrimeHandle)
#define VRAMSHARE_IOCTL_GEM_CLOSE _IOW('d', 0x09, vramshare::GemClose)
#define VRAMSHARE_IOCTL_NV_EXPORT_DMABUF_MEMORY _IOWR('d', 0x40 + 0x0d, vramshare::ExportDmabufMemory)

// The render node of CUDA device `dev` (matched by PCI address), "" if none.
inline std::string render_node(int dev) {
  char bus[32] = {0};
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) return "";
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

struct Import {
  int renderFd = -1;
  uint32_t gem = 0;
  CUexternalMemory ext = nullptr;
  CUdeviceptr ptr = 0;
  size_t size = 0;
};

// Steps 1-2: `dmabufFd` (another GPU's memory, exported as a dma-buf) imported by CUDA device `dev`'s nvidia-drm,
// and the RM object behind it put into a new /dev/nvidiactl export fd (*xfd, the caller's). out keeps the render fd
// and the GEM handle (release() closes them). The dma-buf fd stays the caller's. Returns "" or what failed.
inline std::string export_rm_fd(int dev, int dmabufFd, Import& out, int* xfd) {
  out = Import{};
  *xfd = -1;
  off_t size = lseek(dmabufFd, 0, SEEK_END);
  lseek(dmabufFd, 0, SEEK_SET);
  if (size <= 0) return "lseek on the dma-buf failed";
  // NVIDIA's driver imports only dma-bufs under 4 GiB: say so here, with a clear message.
  if ((uint64_t)size >= (4ull << 30)) return "the dma-buf is 4 GiB or larger; NVIDIA's driver imports only smaller ones: share it in pieces";
  out.size = (size_t)size;
  std::string node = render_node(dev);
  if (node.empty()) return "no render node for CUDA device " + std::to_string(dev);
  out.renderFd = open(node.c_str(), O_RDWR | O_CLOEXEC);
  if (out.renderFd < 0) return "open " + node + ": " + strerror(errno);
  PrimeHandle ph{0, 0, dmabufFd};
  if (ioctl(out.renderFd, VRAMSHARE_IOCTL_PRIME_FD_TO_HANDLE, &ph) < 0)
    return "PRIME_FD_TO_HANDLE on " + node + ": " + strerror(errno) + " (for another NVIDIA card's memory: VRAMShare's nvidia-drm loaded?)";
  out.gem = ph.handle;
  int fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
  if (fd < 0) return std::string("open /dev/nvidiactl: ") + strerror(errno);
  NvKmsExportMemory kp{fd};
  ExportDmabufMemory ep{ph.handle, 0, (uint64_t)(uintptr_t)&kp, sizeof kp};
  if (ioctl(out.renderFd, VRAMSHARE_IOCTL_NV_EXPORT_DMABUF_MEMORY, &ep) < 0) {
    close(fd);
    return std::string("NVIDIA_GEM_EXPORT_DMABUF_MEMORY: ") + strerror(errno);
  }
  *xfd = fd;
  return "";
}

// Maps `dmabufFd` (another GPU's memory, exported as a dma-buf) for CUDA device `dev`, whose context must be
// current. The dma-buf fd stays the caller's. Returns "" or what failed.
inline std::string import(int dev, int dmabufFd, Import& out) {
  int xfd = -1;
  std::string err = export_rm_fd(dev, dmabufFd, out, &xfd);
  if (!err.empty()) return err;
  off_t size = (off_t)out.size;
  CUDA_EXTERNAL_MEMORY_HANDLE_DESC d;
  memset(&d, 0, sizeof d);
  d.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
  d.handle.fd = xfd;  // CUDA owns it on success
  d.size = (size_t)size;
  CUresult r = cuImportExternalMemory(&out.ext, &d);
  if (r != CUDA_SUCCESS) {
    close(xfd);
    const char* s = nullptr;
    cuGetErrorName(r, &s);
    return std::string("cuImportExternalMemory: ") + (s ? s : "?");
  }
  CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd;
  memset(&bd, 0, sizeof bd);
  bd.size = (size_t)size;
  r = cuExternalMemoryGetMappedBuffer(&out.ptr, out.ext, &bd);
  if (r != CUDA_SUCCESS) {
    const char* s = nullptr;
    cuGetErrorName(r, &s);
    return std::string("cuExternalMemoryGetMappedBuffer: ") + (s ? s : "?");
  }
  return "";
}

// Unmaps (the importing device's context current).
inline void release(Import& im) {
  if (im.ptr) cuMemFree(im.ptr);
  if (im.ext) cuDestroyExternalMemory(im.ext);
  if (im.gem) {
    GemClose gc{im.gem, 0};
    ioctl(im.renderFd, VRAMSHARE_IOCTL_GEM_CLOSE, &gc);
  }
  if (im.renderFd >= 0) close(im.renderFd);
  im = Import{};
}

}  // namespace vramshare
