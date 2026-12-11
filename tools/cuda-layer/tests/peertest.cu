// peertest: CUDA copies between two cards, every byte checked, then speed. For the VRAMShare peer-copy shim (queue item
// 67 stage 2): run plain (no peer access: CUDA goes through system RAM), under LD_PRELOAD=libvramshare_peer.so, and with
// --peer (CUDA peer access enabled: real P2P where the driver allows it).
// Build with the shared runtime, or LD_PRELOAD cannot see the calls:
//   nvcc -O2 -cudart shared -o peertest peertest.cu
// usage: peertest <src gpu> <dst gpu> [--peer] [--quick]   (nvidia-smi numbers; CUDA_DEVICE_ORDER=PCI_BUS_ID)
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static uint64_t s = 0x9E3779B97F4A7C15ull;
static uint8_t rnd8() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint8_t)(s >> 24); }

int main(int argc, char** argv) {
  setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
  if (argc < 3) { printf("usage: peertest <src gpu> <dst gpu> [--peer] [--quick]\n"); return 2; }
  int a = atoi(argv[1]), b = atoi(argv[2]);
  bool peer = false, quick = false;
  for (int i = 3; i < argc; i++) { if (!strcmp(argv[i], "--peer")) peer = true; if (!strcmp(argv[i], "--quick")) quick = true; }
  const size_t MAX = 256ull << 20;
  void *sa, *db;
  cudaStream_t stA, stB;
  CK(cudaSetDevice(a)); CK(cudaMalloc(&sa, MAX)); CK(cudaStreamCreateWithFlags(&stA, cudaStreamNonBlocking));
  if (peer) { cudaError_t e = cudaDeviceEnablePeerAccess(b, 0); printf("peer access %d -> %d: %s\n", a, b, cudaGetErrorString(e)); }
  CK(cudaSetDevice(b)); CK(cudaMalloc(&db, MAX)); CK(cudaStreamCreateWithFlags(&stB, cudaStreamNonBlocking));
  if (peer) { cudaError_t e = cudaDeviceEnablePeerAccess(a, 0); printf("peer access %d -> %d: %s\n", b, a, cudaGetErrorString(e)); }
  int can = 0; cudaDeviceCanAccessPeer(&can, a, b);
  printf("cudaDeviceCanAccessPeer(%d, %d) = %d\n", a, b, can);
  std::vector<uint8_t> h(MAX), back(MAX);
  for (size_t i = 0; i < MAX; i++) h[i] = rnd8();
  CK(cudaSetDevice(a)); CK(cudaMemcpy(sa, h.data(), MAX, cudaMemcpyHostToDevice));

  // ---- correctness: every mode, sizes and offsets that are not round
  const char* modes[] = {"PeerAsync, source stream", "PeerAsync, destination stream", "Peer (sync)", "MemcpyAsync D2D across",
                         "Memcpy Default across", "PeerAsync, per-thread stream"};
  size_t sizes[] = {1, 4, 255, 4096, 65537, 1 << 20, (8 << 20) + 13, (33 << 20) + 7, 200ull << 20};
  unsigned long long bad = 0, checked = 0;
  for (int m = 0; m < 6; m++) {
    for (size_t n : sizes) {
      size_t so = (n * 7 + m) % 4093, dof = (n * 13 + m * 3) % 4091;  // byte offsets
      if (so + n > MAX || dof + n > MAX) continue;
      CK(cudaSetDevice(b)); CK(cudaMemset(db, 0xA5, MAX)); CK(cudaDeviceSynchronize());
      char* dst = (char*)db + dof; const char* src = (const char*)sa + so;
      switch (m) {
        case 0: CK(cudaSetDevice(a)); CK(cudaMemcpyPeerAsync(dst, b, src, a, n, stA)); CK(cudaStreamSynchronize(stA)); break;
        case 1: CK(cudaSetDevice(b)); CK(cudaMemcpyPeerAsync(dst, b, src, a, n, stB)); CK(cudaStreamSynchronize(stB)); break;
        case 2: CK(cudaSetDevice(a)); CK(cudaMemcpyPeer(dst, b, src, a, n)); break;
        case 3: CK(cudaSetDevice(a)); CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, stA)); CK(cudaStreamSynchronize(stA)); break;
        case 4: CK(cudaSetDevice(b)); CK(cudaMemcpy(dst, src, n, cudaMemcpyDefault)); break;
        case 5: CK(cudaSetDevice(a)); CK(cudaMemcpyPeerAsync(dst, b, src, a, n, cudaStreamPerThread)); CK(cudaStreamSynchronize(cudaStreamPerThread)); break;
      }
      CK(cudaSetDevice(b)); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(back.data(), db, MAX < dof + n + 64 ? MAX : dof + n + 64, cudaMemcpyDeviceToHost));
      unsigned long long wrong = 0;
      for (size_t i = 0; i < n; i++) wrong += back[dof + i] != h[so + i];
      for (size_t i = 0; i < dof; i++) wrong += back[i] != 0xA5;                       // nothing before
      for (size_t i = dof + n; i < dof + n + 64 && i < MAX; i++) wrong += back[i] != 0xA5;  // nothing after
      if (wrong) printf("  WRONG: %s, %zu bytes at +%zu -> +%zu: %llu bytes\n", modes[m], n, so, dof, wrong);
      bad += wrong; checked += n;
    }
  }
  printf("correctness: %llu bytes checked, %llu wrong\n", checked, bad);

  // ---- speed: cudaMemcpyPeerAsync on the source card's stream, back to back
  printf("%10s %12s %10s\n", "size", "us per copy", "GB/s");
  size_t ssz[] = {4, 4096, 65536, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256ull << 20};
  for (size_t n : ssz) {
    if (quick && n > (16 << 20)) break;
    int it = n <= 65536 ? 2000 : n <= (4 << 20) ? 200 : 20;
    CK(cudaSetDevice(a));
    for (int i = 0; i < 5; i++) CK(cudaMemcpyPeerAsync(db, b, sa, a, n, stA));
    CK(cudaStreamSynchronize(stA));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; i++) CK(cudaMemcpyPeerAsync(db, b, sa, a, n, stA));
    CK(cudaStreamSynchronize(stA));
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
    printf("%10zu %12.2f %10.2f\n", n, us, n / us / 1e3);
  }
  return bad ? 1 : 0;
}
