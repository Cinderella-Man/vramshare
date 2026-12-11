// killtest: a process killed while another holds its memory through VRAMShare's CUDA layer (stage 2), the
// parts a script puts together (edge-check.sh):
//   killtest export <card> [free-file]  cudaMalloc 256 MiB, every byte 0x5a, prints "HANDLE <hex>" (its cudaIpc handle);
//                                       then waits: killed, or once free-file exists cudaFree, a new 256 MiB allocation
//                                       filled and checked, "FREED", exit
//   killtest import <card> <hex> <go-file|->  opens the handle on <card> (another card: VRAMShare's import), checks every
//                                       byte, prints "READY"; with a go-file waits for it, then reads everything again,
//                                       writes 0x11 and reads it back, closes the handle ("CLOSED"); with "-" holds
//                                       the memory until killed
#include <cuda_runtime.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e)); fflush(stdout); return 1; } } while (0)
static const size_t N = 256 << 20;
static void waitfile(const char* f) { while (access(f, F_OK) != 0) usleep(100000); }
static size_t count(const std::vector<unsigned char>& h, unsigned char v) {
  size_t bad = 0;
  for (unsigned char c : h) bad += c != v;
  return bad;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc >= 3 && !strcmp(argv[1], "export")) {
    void* p;
    CK(cudaSetDevice(atoi(argv[2]))); CK(cudaMalloc(&p, N)); CK(cudaMemset(p, 0x5a, N)); CK(cudaDeviceSynchronize());
    cudaIpcMemHandle_t h;
    CK(cudaIpcGetMemHandle(&h, p));
    printf("HANDLE ");
    for (size_t i = 0; i < sizeof h; i++) printf("%02x", ((unsigned char*)&h)[i]);
    printf("\n");
    if (argc < 4) { for (;;) pause(); }
    waitfile(argv[3]);
    CK(cudaFree(p));
    void* q;
    CK(cudaMalloc(&q, N)); CK(cudaMemset(q, 0x33, N));
    std::vector<unsigned char> host(N);
    CK(cudaMemcpy(host.data(), q, N, cudaMemcpyDeviceToHost));
    printf("FREED; a new 256 MiB allocation: %zu wrong bytes\n", count(host, 0x33));
    return 0;
  }
  if (argc >= 5 && !strcmp(argv[1], "import")) {
    cudaIpcMemHandle_t h;
    for (size_t i = 0; i < sizeof h; i++) { unsigned v; sscanf(argv[3] + 2 * i, "%2x", &v); ((unsigned char*)&h)[i] = (unsigned char)v; }
    void* p;
    CK(cudaSetDevice(atoi(argv[2])));
    CK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
    std::vector<unsigned char> host(N);
    CK(cudaMemcpy(host.data(), p, N, cudaMemcpyDeviceToHost));
    printf("READY: %zu wrong bytes\n", count(host, 0x5a));
    if (!strcmp(argv[4], "-")) { for (;;) pause(); }
    waitfile(argv[4]);
    cudaError_t e = cudaMemcpy(host.data(), p, N, cudaMemcpyDeviceToHost);
    printf("after the wait: read %s, %zu wrong bytes\n", cudaGetErrorString(e), e == cudaSuccess ? count(host, 0x5a) : N);
    CK(cudaMemset(p, 0x11, N)); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(host.data(), p, N, cudaMemcpyDeviceToHost));
    printf("wrote 0x11 and read it back: %zu wrong bytes\n", count(host, 0x11));
    CK(cudaIpcCloseMemHandle(p));
    printf("CLOSED\n");
    return 0;
  }
  fprintf(stderr, "usage: killtest export <card> [free-file] | import <card> <hex> <go-file|->\n");
  return 2;
}
