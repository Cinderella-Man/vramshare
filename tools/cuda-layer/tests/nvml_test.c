// nvml_test: what NVML says about P2P between every pair of cards (read, write, NVLink, atomics, PCIe), as
// nvidia-smi topo -p2p does. For VRAMShare's NVML stand-in. Build: gcc -o nvml_test nvml_test.c
// -I<cuda>/include -ldl (NVML is loaded by name at run time, so LD_LIBRARY_PATH decides which one).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <nvml.h>
#include <stdio.h>

int main(void) {
  void* l = dlopen("libnvidia-ml.so.1", RTLD_NOW);
  if (!l) { printf("no libnvidia-ml.so.1: %s\n", dlerror()); return 1; }
  nvmlReturn_t (*init)(void) = (nvmlReturn_t(*)(void))dlsym(l, "nvmlInit_v2");
  nvmlReturn_t (*count)(unsigned*) = (nvmlReturn_t(*)(unsigned*))dlsym(l, "nvmlDeviceGetCount_v2");
  nvmlReturn_t (*byIndex)(unsigned, nvmlDevice_t*) = (nvmlReturn_t(*)(unsigned, nvmlDevice_t*))dlsym(l, "nvmlDeviceGetHandleByIndex_v2");
  nvmlReturn_t (*name)(nvmlDevice_t, char*, unsigned) = (nvmlReturn_t(*)(nvmlDevice_t, char*, unsigned))dlsym(l, "nvmlDeviceGetName");
  nvmlReturn_t (*p2p)(nvmlDevice_t, nvmlDevice_t, nvmlGpuP2PCapsIndex_t, nvmlGpuP2PStatus_t*) =
      (nvmlReturn_t(*)(nvmlDevice_t, nvmlDevice_t, nvmlGpuP2PCapsIndex_t, nvmlGpuP2PStatus_t*))dlsym(l, "nvmlDeviceGetP2PStatus");
  Dl_info di;
  if (dladdr((void*)p2p, &di)) printf("nvmlDeviceGetP2PStatus from %s\n", di.dli_fname);
  if (init() != NVML_SUCCESS) { printf("nvmlInit failed\n"); return 1; }
  unsigned n = 0;
  count(&n);
  nvmlDevice_t d[16];
  for (unsigned i = 0; i < n && i < 16; i++) {
    char nm[96] = {0};
    byIndex(i, &d[i]);
    name(d[i], nm, sizeof nm);
    printf("NVML card %u: %s\n", i, nm);
  }
  const char* cap[] = {"read", "write", "nvlink", "atomics", "pci"};
  for (unsigned a = 0; a < n && a < 16; a++)
    for (unsigned b = 0; b < n && b < 16; b++) {
      if (a == b) continue;
      printf("%u -> %u:", a, b);
      for (int c = 0; c < 5; c++) {
        nvmlGpuP2PStatus_t s = NVML_P2P_STATUS_UNKNOWN;
        nvmlReturn_t r = p2p(d[a], d[b], (nvmlGpuP2PCapsIndex_t)c, &s);
        printf(" %s %s", cap[c], r != NVML_SUCCESS ? "error" : s == NVML_P2P_STATUS_OK ? "OK" : "no");
      }
      printf("\n");
    }
  return 0;
}
