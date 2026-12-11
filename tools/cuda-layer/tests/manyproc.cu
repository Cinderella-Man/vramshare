// manyproc: many processes sharing memory through VRAMShare's CUDA layer at once (stage 2). The parent forks
// P processes before any CUDA call; process i works on card i % C: cudaMalloc 64 MiB, every 32-bit word i * 0x01010101 +
// round, its cudaIpc handle into a file; then, each round, it opens every other process's handle on its own card (on
// another card VRAMShare's import, on the same card the card's own memory), reads all of it with a kernel and counts
// wrong words, closes; file barriers between the steps. Open descriptors and the card's free memory per process are
// printed after round 1 and at the end. usage: manyproc <processes> <cards> <rounds> <dir>
#include <cuda_runtime.h>
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("p%d FAIL %s: %s\n", me, #x, cudaGetErrorString(e)); fflush(stdout); return 100; } } while (0)
static const size_t N = 64 << 20;
static int me;

__global__ void check(const unsigned* p, size_t n, unsigned want, unsigned long long* bad) {
  unsigned long long b = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b += p[i] != want;
  if (b) atomicAdd(bad, b);
}
static int nfds() {
  int n = 0;
  DIR* d = opendir("/proc/self/fd");
  for (dirent* e; d && (e = readdir(d));) n += e->d_name[0] != '.';
  if (d) closedir(d);
  return n - 1;
}
static void barrier(const std::string& dir, const char* what, int P) {
  std::string mine = dir + "/" + what + "." + std::to_string(me);
  FILE* f = fopen(mine.c_str(), "w"); if (f) fclose(f);
  for (int i = 0; i < P; i++) {
    std::string o = dir + "/" + what + "." + std::to_string(i);
    while (access(o.c_str(), F_OK) != 0) usleep(20000);
  }
}

static int child(int P, int C, int R, const std::string& dir) {
  const int card = me % C;
  CK(cudaSetDevice(card));
  unsigned* p;
  CK(cudaMalloc(&p, N));
  unsigned long long* bad;
  CK(cudaMalloc(&bad, 8));
  unsigned long long wrong = 0;
  int fd1 = -1;
  size_t free1 = 0, tot = 0;
  for (int r = 0; r < R; r++) {
    const unsigned mine = (unsigned)me * 0x01010101u + (unsigned)r;
    {  // the pattern, 32-bit words, from the host
      std::vector<unsigned> host(N / 4, mine);
      CK(cudaMemcpy(p, host.data(), N, cudaMemcpyHostToDevice));
    }
    cudaIpcMemHandle_t h;
    CK(cudaIpcGetMemHandle(&h, p));
    {
      std::string f = dir + "/h" + std::to_string(me) + "-" + std::to_string(r);
      FILE* o = fopen((f + ".tmp").c_str(), "wb"); fwrite(&h, sizeof h, 1, o); fclose(o);
      rename((f + ".tmp").c_str(), f.c_str());
    }
    barrier(dir, ("filled" + std::to_string(r)).c_str(), P);
    for (int j = 0; j < P; j++) {
      if (j == me) continue;
      cudaIpcMemHandle_t hj;
      std::string f = dir + "/h" + std::to_string(j) + "-" + std::to_string(r);
      FILE* in = fopen(f.c_str(), "rb");
      if (!in || fread(&hj, sizeof hj, 1, in) != 1) { printf("p%d: no handle of p%d\n", me, j); return 101; }
      fclose(in);
      void* q;
      CK(cudaIpcOpenMemHandle(&q, hj, cudaIpcMemLazyEnablePeerAccess));
      CK(cudaMemset(bad, 0, 8));
      check<<<160, 512>>>((const unsigned*)q, N / 4, (unsigned)j * 0x01010101u + (unsigned)r, bad);
      unsigned long long b = 0;
      CK(cudaMemcpy(&b, bad, 8, cudaMemcpyDeviceToHost));
      wrong += b;
      if (b) printf("p%d (card %d) round %d: p%d's memory (card %d) %llu wrong words\n", me, card, r, j, j % C, b);
      CK(cudaIpcCloseMemHandle(q));
    }
    barrier(dir, ("read" + std::to_string(r)).c_str(), P);
    if (r == 0) { fd1 = nfds(); cudaMemGetInfo(&free1, &tot); }
  }
  size_t free2 = 0;
  cudaMemGetInfo(&free2, &tot);
  printf("p%d (card %d): %d rounds, %d other processes each, %llu wrong words; fds %d -> %d, card free %zu -> %zu MiB\n", me,
         card, R, P - 1, wrong, fd1, nfds(), free1 >> 20, free2 >> 20);
  CK(cudaFree(p));
  return wrong ? 1 : 0;
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s <processes> <cards> <rounds> <dir>\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int P = atoi(argv[1]), C = atoi(argv[2]), R = atoi(argv[3]);
  std::vector<pid_t> kids;
  for (int i = 0; i < P; i++) {
    pid_t c = fork();
    if (c == 0) { me = i; _exit(child(P, C, R, argv[4])); }
    kids.push_back(c);
  }
  int fails = 0;
  for (pid_t c : kids) { int st = 0; waitpid(c, &st, 0); if (!WIFEXITED(st) || WEXITSTATUS(st)) fails++; }
  printf("RESULT %d processes on %d cards, %d rounds: %d failed\n", P, C, R, fails);
  return fails ? 1 : 0;
}
