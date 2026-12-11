// vsnvml.cpp: VRAMShare's NVML stand-in, next to the CUDA layer.
//
// Built as libnvidia-ml.so.1 (and libnvidia-ml.so, the name nvidia-smi loads) in the CUDA layer's lib directory, found
// first through the same LD_LIBRARY_PATH. Every NVML function is a jump to NVIDIA's own (stubs_nvml.S, from its symbol
// list); NVIDIA's library is loaded by path with RTLD_DEEPBIND. One call is this library's own:
//
//   nvmlDeviceGetP2PStatus   reads, writes and P2P over PCIe answer OK between two cards NVIDIA says no for, when the
//                            CUDA layer carries them with its stage 2 (VRAMSHARE_CUDA not 0, VRAMSHARE_CUDA_IPC=1) and
//                            VRAMShare's nvidia-drm option is on: then cudaIpc, cuMem sharing and copies between them
//                            work, which is what programs that ask NVML go on to use. Atomics and NVLink stay NVIDIA's
//                            answers (atomics between cards over PCIe are not atomic at device scope with real P2P either).
//                            Real peer access by address is not given (the CUDA layer refuses it).
//
// Settings: VRAMSHARE_NVML=0 every answer NVIDIA's; VRAMSHARE_NVML_REAL the path of NVIDIA's libnvidia-ml (default
// /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1); VRAMSHARE_CUDA_DEBUG=1 one line per changed answer on stderr.
#include <nvml.h>

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

extern "C" {
extern __attribute__((visibility("hidden"))) void* vs_stub_slots[];
extern __attribute__((visibility("hidden"))) const char* const vs_stub_names[];
extern __attribute__((visibility("hidden"))) const unsigned vs_stub_count;
}

namespace {
void* g_real = nullptr;
bool g_on = false, g_debug = false;
nvmlReturn_t (*r_p2p)(nvmlDevice_t, nvmlDevice_t, nvmlGpuP2PCapsIndex_t, nvmlGpuP2PStatus_t*) = nullptr;

bool vramshare_ready() {
  char v = 'N';
  if (FILE* f = fopen("/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf", "r")) {
    if (fread(&v, 1, 1, f) != 1) v = 'N';
    fclose(f);
  }
  return v == 'Y' || v == '1';
}

__attribute__((constructor)) void vs_nvml_init() {
  const char* d = getenv("VRAMSHARE_CUDA_DEBUG");
  g_debug = d && atoi(d) != 0;
  const char* path = getenv("VRAMSHARE_NVML_REAL");
  if (!path || !*path) path = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1";
  g_real = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  if (!g_real) {
    fprintf(stderr, "[vsnvml] cannot load NVIDIA's libnvidia-ml %s: %s\n", path, dlerror());
    abort();
  }
  for (unsigned i = 0; i < vs_stub_count; i++) {
    vs_stub_slots[i] = dlsym(g_real, vs_stub_names[i]);
    if (!vs_stub_slots[i]) vs_stub_slots[i] = (void*)&abort;
  }
  r_p2p = (decltype(r_p2p))dlsym(g_real, "nvmlDeviceGetP2PStatus");
  const char* m = getenv("VRAMSHARE_CUDA");
  const int mode = m && *m ? atoi(m) : 1;
  const char* ipc = getenv("VRAMSHARE_CUDA_IPC");
  const char* n = getenv("VRAMSHARE_NVML");
  g_on = mode != 0 && ipc && atoi(ipc) != 0 && !(n && *n && atoi(n) == 0) && vramshare_ready();
  if (g_debug)
    fprintf(stderr, "[vsnvml %d] loaded: NVIDIA's %s, %u functions passed through; P2P answers %s\n", (int)getpid(), path,
            vs_stub_count, g_on ? "for VRAMShare's pairs" : "NVIDIA's (needs VRAMSHARE_CUDA_IPC=1 and VRAMShare's option)");
}
}  // namespace

extern "C" __attribute__((visibility("default"))) nvmlReturn_t nvmlDeviceGetP2PStatus(
    nvmlDevice_t a, nvmlDevice_t b, nvmlGpuP2PCapsIndex_t idx, nvmlGpuP2PStatus_t* status) {
  if (!r_p2p) return NVML_ERROR_FUNCTION_NOT_FOUND;
  nvmlReturn_t r = r_p2p(a, b, idx, status);
  if (r != NVML_SUCCESS || !status || !g_on || a == b || *status == NVML_P2P_STATUS_OK) return r;
  if (idx == NVML_P2P_CAPS_INDEX_READ || idx == NVML_P2P_CAPS_INDEX_WRITE || idx == NVML_P2P_CAPS_INDEX_PCI) {
    if (g_debug)
      fprintf(stderr, "[vsnvml %d] P2P status (capability %d): NVIDIA says %d, OK through VRAMShare\n", (int)getpid(),
              (int)idx, (int)*status);
    *status = NVML_P2P_STATUS_OK;
  }
  return r;
}
