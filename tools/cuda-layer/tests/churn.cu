// churn: NCCL communicators made and destroyed in a loop, one process with every listed card (through VRAMShare's CUDA
// layer: NCCL's buffers Vulkan memory, its peers' mappings remapped through VRAMShare, all of it released at destroy).
// Each iteration: ncclCommInitAll, an all-reduce of 4 MiB per card checked word by word, ncclCommDestroy. Every
// `every` iterations: open file descriptors and each card's free memory, to see anything the layer keeps.
// usage: churn <iterations> <every> <card> <card> [card ...]
#include <cuda_runtime.h>
#include <nccl.h>
#include <dirent.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
#define NC(x) do { ncclResult_t r_ = (x); if (r_ != ncclSuccess) { printf("FAIL %s: %s\n", #x, ncclGetErrorString(r_)); exit(1); } } while (0)

__global__ void fill(float* p, size_t n, float v) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v + (float)(i & 1023);
}
static int open_fds() {
  int n = 0;
  if (DIR* d = opendir("/proc/self/fd")) { while (readdir(d)) n++; closedir(d); }
  return n - 3;
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s <iterations> <every> <card> <card> [card ...]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int iters = atoi(argv[1]), every = atoi(argv[2]), n = argc - 3;
  std::vector<int> dev(n);
  for (int i = 0; i < n; i++) dev[i] = atoi(argv[3 + i]);
  const size_t count = 1 << 20;  // 4 MiB of float per card
  std::vector<float*> buf(n);
  std::vector<cudaStream_t> st(n);
  for (int i = 0; i < n; i++) {
    CU(cudaSetDevice(dev[i])); CU(cudaMalloc(&buf[i], count * 4)); CU(cudaStreamCreate(&st[i]));
  }
  unsigned long long bad = 0;
  int fd1 = -1;
  for (int it = 0; it < iters; it++) {
    std::vector<ncclComm_t> comm(n);
    NC(ncclCommInitAll(comm.data(), n, dev.data()));
    for (int i = 0; i < n; i++) {
      CU(cudaSetDevice(dev[i]));
      fill<<<256, 256, 0, st[i]>>>(buf[i], count, (float)(i + 1 + it % 7));
    }
    NC(ncclGroupStart());
    for (int i = 0; i < n; i++) NC(ncclAllReduce(buf[i], buf[i], count, ncclFloat, ncclSum, comm[i], st[i]));
    NC(ncclGroupEnd());
    for (int i = 0; i < n; i++) {
      CU(cudaSetDevice(dev[i]));
      std::vector<float> h(count);
      CU(cudaMemcpyAsync(h.data(), buf[i], count * 4, cudaMemcpyDeviceToHost, st[i]));
      CU(cudaStreamSynchronize(st[i]));
      const float base = (float)(n * (n + 1) / 2 + n * (it % 7));  // the sum of every rank's i + 1 + it % 7, plus n
                                                                     // times each element's own k & 1023
      for (size_t k = 0; k < count; k++)
        if (h[k] != base + (float)(n * (k & 1023))) bad++;
    }
    for (int i = 0; i < n; i++) NC(ncclCommDestroy(comm[i]));
    if (it == 0) fd1 = open_fds();
    if ((it + 1) % every == 0 || it == 0 || it == iters - 1) {
      printf("iteration %d: wrong %llu, open fds %d", it + 1, bad, open_fds());
      for (int i = 0; i < n; i++) {
        size_t fr, tot;
        CU(cudaSetDevice(dev[i])); CU(cudaMemGetInfo(&fr, &tot));
        printf(", card %d free %zu MiB", dev[i], fr >> 20);
      }
      printf("\n");
    }
  }
  printf("RESULT %d iterations on %d cards: %llu wrong; open fds after iteration 1 %d, at the end %d\n", iters, n, bad,
         fd1, open_fds());
  return bad ? 1 : 0;
}
