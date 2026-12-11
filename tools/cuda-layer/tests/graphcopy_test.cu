// graphcopy_test: copies between two cards captured into a CUDA graph (stream capture on the source card's stream),
// replayed 50 times with new data, every word checked: cudaMemcpyPeerAsync and a plain cudaMemcpyAsync between the cards.
// For VRAMShare's CUDA layer, stage 3 (a copy on the capturing stream's own card is captured as a memcpy node into the
// other card's mapping). usage: graphcopy_test <src> <dst> [MiB]
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
__global__ void fill(uint32_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = (uint32_t)i * 2654435761u ^ s;
}
__global__ void check(const uint32_t* p, size_t n, uint32_t s, unsigned long long* w) {
  unsigned long long b = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b += p[i] != ((uint32_t)i * 2654435761u ^ s);
  if (b) atomicAdd(w, b);
}
int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <src> <dst> [MiB]\n", argv[0]); return 2; }
  const int a = atoi(argv[1]), b = atoi(argv[2]);
  const size_t bytes = (argc > 3 ? strtoull(argv[3], nullptr, 0) : 4) << 20, n = bytes / 4;
  uint32_t *x, *y1, *y2; unsigned long long* w;
  cudaSetDevice(b); cudaMalloc(&y1, bytes); cudaMalloc(&y2, bytes); cudaMalloc(&w, 8);
  cudaSetDevice(a); cudaMalloc(&x, bytes);
  cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  // warm-up outside capture (the layer makes its mapping here)
  cudaMemcpyPeerAsync(y1, b, x, a, bytes, s); cudaMemcpyAsync(y2, x, bytes, cudaMemcpyDefault, s); cudaStreamSynchronize(s);
  cudaGraph_t g; cudaGraphExec_t ge;
  cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  if (e == cudaSuccess) e = cudaMemcpyPeerAsync(y1, b, x, a, bytes, s);
  cudaError_t e2 = e == cudaSuccess ? cudaMemcpyAsync(y2, x, bytes, cudaMemcpyDefault, s) : e;
  cudaError_t e3 = cudaStreamEndCapture(s, &g);
  printf("capture on card %d: peer copy %s, plain copy %s, end %s\n", a, cudaGetErrorString(e), cudaGetErrorString(e2), cudaGetErrorString(e3));
  if (e != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) return 1;
  size_t nodes = 0; cudaGraphGetNodes(g, nullptr, &nodes);
  if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) { printf("instantiate failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
  unsigned long long bad = 0;
  for (int it = 0; it < 50; it++) {
    cudaSetDevice(a); fill<<<256, 256, 0, s>>>(x, n, 0x1000 + it);
    cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    cudaSetDevice(b);
    for (uint32_t* y : {y1, y2}) {
      unsigned long long h = 0; cudaMemset(w, 0, 8); check<<<256, 256>>>(y, n, 0x1000 + it, w); cudaMemcpy(&h, w, 8, cudaMemcpyDeviceToHost); bad += h;
    }
  }
  printf("RESULT graph of %zu nodes, 50 replays of %zu MiB x 2 copies card %d -> card %d: %llu wrong (%s)\n", nodes, bytes >> 20, a, b, bad,
         cudaGetErrorString(cudaGetLastError()));
  return bad ? 1 : 0;
}
