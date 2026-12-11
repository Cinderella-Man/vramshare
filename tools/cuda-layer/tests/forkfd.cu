// forkfd: what a program started from a CUDA process inherits through VRAMShare's CUDA layer. The parent
// initialises CUDA on two cards, makes stage 2 memory (cudaMalloc on card A, its cudaIpc handle: the layer's fd server
// starts), opens a peer's memory the way NCCL does (cuMemCreate / export / import between the cards is stage 1; here a
// copy between the cards through stage 3), then:
//   exec   fork + exec of /bin/ls on /proc/self/fd: every descriptor the started program got beyond 0-2 is listed (a
//          descriptor without close-on-exec keeps card memory or the layer's socket alive in every program started)
//   fork   fork without exec, the child exits at once (_exit), as a forked worker that never touches CUDA; the parent's
//          copies and a second process opening its handle must still work afterwards
// usage: forkfd <A> <B>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>

static int nfds() {
  int n = 0;
  DIR* d = opendir("/proc/self/fd");
  for (dirent* e; d && (e = readdir(d));) n += e->d_name[0] != '.';
  if (d) closedir(d);
  return n - 1;  // the directory's own
}
static std::string fdlist() {  // the parent's descriptors 3+ and what they are
  std::string s;
  DIR* d = opendir("/proc/self/fd");
  for (dirent* e; d && (e = readdir(d));) {
    if (e->d_name[0] == '.' || atoi(e->d_name) < 3) continue;
    char p[64], t[256] = {0};
    snprintf(p, sizeof p, "/proc/self/fd/%s", e->d_name);
    if (readlink(p, t, sizeof t - 1) < 0) continue;
    s += std::string(" ") + e->d_name + "=" + t;
  }
  if (d) closedir(d);
  return s;
}
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("FAIL %s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

static int importer(int card, const char* hex) {  // forkfd import <card> <handle in hex>: open it, check 0x5a everywhere
  cudaIpcMemHandle_t h;
  unsigned char* hb = (unsigned char*)&h;
  for (size_t i = 0; i < sizeof h; i++) { unsigned v; sscanf(hex + 2 * i, "%2x", &v); hb[i] = (unsigned char)v; }
  void* p;
  CK(cudaSetDevice(card));
  CK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
  const size_t n = 64 << 20;
  unsigned char* host = (unsigned char*)malloc(n);
  CK(cudaMemcpy(host, p, n, cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < n; i++) bad += host[i] != 0x5a;
  CK(cudaIpcCloseMemHandle(p));
  printf("importer on card %d: %zu wrong bytes of %zu\n", card, bad, n);
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  if (argc >= 4 && !strcmp(argv[1], "import")) return importer(atoi(argv[2]), argv[3]);
  if (argc < 3) { fprintf(stderr, "usage: %s <A> <B>\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int A = atoi(argv[1]), B = atoi(argv[2]);
  const size_t n = 64 << 20;
  void *a, *b;
  CK(cudaSetDevice(A)); CK(cudaMalloc(&a, n)); CK(cudaMemset(a, 0x5a, n));
  CK(cudaSetDevice(B)); CK(cudaMalloc(&b, n));
  CK(cudaMemcpyPeer(b, B, a, A, n)); CK(cudaDeviceSynchronize());
  cudaIpcMemHandle_t h;
  CK(cudaSetDevice(A)); CK(cudaIpcGetMemHandle(&h, a));
  printf("parent: %d descriptors; 3+:%s\n", nfds(), fdlist().c_str());
  // exec: what /bin/ls inherits
  pid_t c = fork();
  if (c == 0) { execl("/bin/ls", "ls", "-l", "/proc/self/fd", (char*)nullptr); _exit(127); }
  int st = 0; waitpid(c, &st, 0);
  printf("exec child exit %d (its listing above: anything beyond 0, 1, 2 and ls's own directory descriptor is inherited)\n",
         WEXITSTATUS(st));
  // fork without exec: the child exits at once
  c = fork();
  if (c == 0) _exit(0);
  waitpid(c, &st, 0);
  // the parent still works: a copy between the cards, and another process opens its handle (a fresh process: exec of
  // ourselves in importer mode would need the handle passed; a second fork + exec of this binary with the handle in hex)
  CK(cudaMemcpyPeer(b, B, a, A, n)); CK(cudaDeviceSynchronize());
  unsigned char* hb = (unsigned char*)&h;
  char hex[2 * sizeof h + 1];
  for (size_t i = 0; i < sizeof h; i++) snprintf(hex + 2 * i, 3, "%02x", hb[i]);
  c = fork();
  if (c == 0) {
    char e[8]; snprintf(e, sizeof e, "%d", B);
    execl("/proc/self/exe", argv[0], "import", e, hex, (char*)nullptr);
    _exit(127);
  }
  waitpid(c, &st, 0);
  printf("after the fork: copy between the cards right; a new process opened the handle: exit %d; parent %d descriptors\n",
         WEXITSTATUS(st), nfds());
  CK(cudaFree(a));
  printf("RESULT done\n");
  return 0;
}
