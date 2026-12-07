// Lookup-table reads from an NVIDIA GPU: random rows of 64 B - 4 KiB gathered by a CUDA kernel from a table in
// (a) the NVIDIA card's own VRAM, (b) an AMD card's VRAM through VRAMShare (the NCCL fork's direct-mode import of a
// RADV-exported dma-buf, vramshare_cuda.h; needs amdgpu_nv_peer loaded, docs/amd.md),
// (c) pinned system RAM mapped into the GPU (zero-copy). The question: is spare AMD VRAM a useful store for big
// lookup tables (n-gram tables that sit on SSD otherwise) next to system RAM. SSD numbers: xv_ssd.c.
//
// Throughput: many warps, each group of lanes gathers one random row, XOR-folds it (nothing written back but one word
// per thread). Latency: one thread chasing pointers through 64-byte lines spread over the table (each load's address
// comes from the previous load). Correctness: 4096 gathered rows compared word by word with what the table holds.
//
// Build: nvcc -O2 -std=c++17 -arch=native xv_lookup.cu -o xv_lookup -lvulkan -lcuda
// usage: xv_lookup [table MiB, default 1024]   (CUDA device 0 reads; the first AMD Vulkan device holds table b)
#define main xv_dmabuf_main
#include "xv_dmabuf.cpp"
#undef main
#include "vramshare_cuda.h"

#define CU(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } \
  } while (0)

__host__ __device__ uint32_t tpat(uint64_t i) { return (uint32_t)(i * 2654435761u) ^ 0x9e3779b9u; }

__global__ void fill(uint32_t* t, uint64_t n) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
    t[i] = tpat(i);
}

// Row indices: a cheap per-lookup hash, uniform over the rows.
__host__ __device__ uint64_t row_of(uint64_t l, uint64_t rows) {
  uint64_t x = l * 0x9E3779B97F4A7C15ull;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return x % rows;
}

// G lanes per row (G = min(32, S/16)), each lane loads 16 bytes at a time.
__global__ void gather(const uint4* t, uint64_t rows, int v4PerRow, uint64_t nlook, uint32_t* sink, uint4* out) {
  const int G = v4PerRow < 32 ? v4PerRow : 32;
  uint64_t gtid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t group = gtid / G, ngroups = ((uint64_t)gridDim.x * blockDim.x) / G;
  int lane = (int)(gtid % G);
  uint32_t acc = 0;
  for (uint64_t l = group; l < nlook; l += ngroups) {
    const uint4* row = t + row_of(l, rows) * v4PerRow;
    for (int k = lane; k < v4PerRow; k += G) {
      uint4 v = row[k];
      if (out) out[l * v4PerRow + k] = v;
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  sink[gtid] = acc;
}

// One thread: `hops` dependent loads, each next line chosen by the value just loaded.
__global__ void chase(const uint32_t* t, uint64_t lines, uint64_t hops, uint64_t* out) {
  uint64_t line = 0;
  for (uint64_t h = 0; h < hops; h++) {
    uint32_t v = t[line * 16];  // first word of a 64-byte line
    line = (line * 0x5851F42D4C957F2Dull + v + h) % lines;
  }
  *out = line;
}

struct Res { double gbs, mrows, lat_us; uint64_t bad; };

static Res run(const char* name, uint32_t* table, uint64_t bytes, int S, const cudaDeviceProp& prop) {
  const uint64_t rows = bytes / S;
  const int v4 = S / 16;
  const uint64_t nlook = (256ull << 20) / S;  // 256 MiB of rows per pass
  uint32_t* sink;
  const int blocks = prop.multiProcessorCount * 8, threads = 512;
  CU(cudaMalloc(&sink, (size_t)blocks * threads * 4));
  cudaEvent_t a, b;
  CU(cudaEventCreate(&a));
  CU(cudaEventCreate(&b));
  gather<<<blocks, threads>>>((const uint4*)table, rows, v4, nlook / 8, sink, nullptr);  // warm-up
  CU(cudaEventRecord(a));
  const int passes = 3;
  for (int p = 0; p < passes; p++) gather<<<blocks, threads>>>((const uint4*)table, rows, v4, nlook, sink, nullptr);
  CU(cudaEventRecord(b));
  CU(cudaEventSynchronize(b));
  float ms;
  CU(cudaEventElapsedTime(&ms, a, b));
  double s = ms * 1e-3 / passes;
  Res r;
  r.gbs = nlook * (double)S / s / 1e9;
  r.mrows = nlook / s / 1e6;
  // correctness: 4096 rows copied out and compared
  const uint64_t ncheck = 4096;
  uint4* out;
  CU(cudaMalloc(&out, ncheck * S));
  gather<<<64, 256>>>((const uint4*)table, rows, v4, ncheck, sink, out);
  std::vector<uint32_t> h(ncheck * S / 4);
  CU(cudaMemcpy(h.data(), out, ncheck * S, cudaMemcpyDeviceToHost));
  r.bad = 0;
  for (uint64_t l = 0; l < ncheck; l++) {
    uint64_t base = row_of(l, rows) * (S / 4);
    for (int k = 0; k < S / 4; k++) r.bad += h[l * (S / 4) + k] != tpat(base + k);
  }
  CU(cudaFree(out));
  CU(cudaFree(sink));
  r.lat_us = 0;
  return r;
}

static double latency(uint32_t* table, uint64_t bytes) {
  uint64_t* o;
  CU(cudaMalloc(&o, 8));
  const uint64_t hops = 20000, lines = bytes / 64;
  chase<<<1, 1>>>(table, lines, 1000, o);
  cudaEvent_t a, b;
  CU(cudaEventCreate(&a));
  CU(cudaEventCreate(&b));
  CU(cudaEventRecord(a));
  chase<<<1, 1>>>(table, lines, hops, o);
  CU(cudaEventRecord(b));
  CU(cudaEventSynchronize(b));
  float ms;
  CU(cudaEventElapsedTime(&ms, a, b));
  CU(cudaFree(o));
  return ms * 1e3 / hops;  // us per dependent load
}

int main(int argc, char** argv) {
  VkDeviceSize bytes = (argc > 1 ? atoll(argv[1]) : 1024) << 20;
  const uint64_t n = bytes / 4;

  CU(cudaSetDevice(0));
  CU(cudaFree(0));
  cudaDeviceProp prop;
  CU(cudaGetDeviceProperties(&prop, 0));

  // (b) the AMD card's VRAM
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  VkInstance inst;
  VK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t cnt = 0;
  vkEnumeratePhysicalDevices(inst, &cnt, nullptr);
  std::vector<VkPhysicalDevice> all(cnt);
  vkEnumeratePhysicalDevices(inst, &cnt, all.data());
  Gpu A;
  for (auto pd : all) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    if (p.vendorID == 0x1002 && p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) { A.pd = pd; break; }
  }
  if (!A.pd) { fprintf(stderr, "no AMD Vulkan device\n"); return 2; }
  open_gpu(A);
  Buf ab = alloc_buffer(A, bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true);
  VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gfi.memory = ab.m;
  gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd = -1;
  VK(A.getFd(A.dev, &gfi, &fd));
  vramshare::Import imp;
  std::string err = vramshare::import(0, fd, imp);
  if (!err.empty()) { printf("CUDA import of the AMD buffer failed: %s\n", err.c_str()); return 1; }
  uint32_t* tAmd = (uint32_t*)imp.ptr;
  show_amdgpu(bytes, "AMD table");

  // (a) local VRAM, (c) pinned system RAM, mapped
  uint32_t* tLocal;
  CU(cudaMalloc(&tLocal, bytes));
  uint32_t *hHost, *tHost;
  CU(cudaHostAlloc((void**)&hHost, bytes, cudaHostAllocMapped));
  CU(cudaHostGetDevicePointer((void**)&tHost, hHost, 0));

  // the same contents everywhere (the AMD table is written by the NVIDIA card through the pointer)
  for (uint32_t* t : {tLocal, tAmd, tHost}) fill<<<prop.multiProcessorCount * 4, 1024>>>(t, n);
  CU(cudaDeviceSynchronize());

  printf("%s reads a %llu MiB table; AMD table on %s (Vulkan memory type %u)\n", prop.name,
         (unsigned long long)(bytes >> 20), A.name.c_str(), ab.type);
  printf("%-22s %8s %10s %10s %8s\n", "table in", "row", "GB/s", "Mrows/s", "wrong");
  const char* names[3] = {"NVIDIA VRAM (local)", "AMD VRAM (VRAMShare)", "system RAM (pinned)"};
  uint32_t* tabs[3] = {tLocal, tAmd, tHost};
  int fails = 0;
  for (int S : {64, 256, 1024, 4096})
    for (int i = 0; i < 3; i++) {
      Res r = run(names[i], tabs[i], bytes, S, prop);
      printf("%-22s %7dB %10.2f %10.2f %8llu\n", names[i], S, r.gbs, r.mrows, (unsigned long long)r.bad);
      fails += r.bad != 0;
    }
  printf("dependent 4-byte loads (one thread, 64-byte lines over the table):\n");
  for (int i = 0; i < 3; i++) printf("  %-22s %8.3f us per load\n", names[i], latency(tabs[i], bytes));
  show_amdgpu(bytes, "after");
  printf("%s\n", fails ? "FAIL" : "ALL OK");
  return fails ? 1 : 0;
}
