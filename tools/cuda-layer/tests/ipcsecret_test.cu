// ipcsecret_test: what a process may take from another's cudaIpc server (queue 375 e).
//   forge <E> <W>   a second process of the same user, never given the handle, reads the exporting process's socket name
//                   from /proc/net/unix and asks for allocations 1 to 16 with handles it makes up itself (the layout of
//                   this release and of the one before, no secret): none may open. Then the real handle: it must.
//   orphan <E> <W>  the exporting process forks a child that sleeps 30 s and exits; once the exporter has exited, a third
//                   process opens the handle: it must fail at once (it waited until the child was gone: the child kept the
//                   socket and nobody answered)
// Prints RESULT with the count of failures. Run with VRAMSHARE_CUDA_IPC=1 through the layer.
#include <cuda_runtime.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      printf("FAIL %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);             \
      fflush(stdout);                                                                      \
      _exit(2);                                                                            \
    }                                                                                      \
  } while (0)

struct Forged {  // the layer's IpcHandle, both versions (the older one ends before `secret`)
  char magic[8];
  uint32_t pid, pad;
  uint64_t id, asize;
  uint8_t uuid[16];
  uint64_t tag;
  uint64_t secret;
};

__global__ void writeK(uint32_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}

static bool socket_tag(pid_t pid, uint64_t* tag) {
  FILE* f = fopen("/proc/net/unix", "r");
  if (!f) return false;
  char line[512];
  const std::string want = "@vramshare-cuda-" + std::to_string(pid) + "-";
  bool found = false;
  while (fgets(line, sizeof line, f)) {
    const char* at = strstr(line, want.c_str());
    if (at) {
      *tag = strtoull(at + want.size(), nullptr, 16);
      found = true;
      break;
    }
  }
  fclose(f);
  return found;
}

static int forge(int e, int w) {
  int down[2], up[2];
  if (pipe(down) || pipe(up)) return 2;
  const size_t bytes = 64 << 20;
  const pid_t child = fork();
  if (child == 0) {  // the other process: never given the handle until the end
    pid_t owner;
    if (read(down[0], &owner, sizeof owner) != (ssize_t)sizeof owner) _exit(3);
    uint64_t tag = 0;
    const bool named = socket_tag(owner, &tag);
    printf("other process: the owner's socket %s in /proc/net/unix (tag %016llx)\n", named ? "found" : "NOT found",
           (unsigned long long)tag);
    CK(cudaSetDevice(w));
    cudaDeviceProp pe;
    CK(cudaGetDeviceProperties(&pe, e));
    int opened = 0;
    for (int ver = 3; ver <= 4; ver++)
      for (uint64_t id = 1; id <= 16; id++) {
        Forged f;
        memset(&f, 0, sizeof f);
        memcpy(f.magic, ver == 3 ? "VRAMSHR3" : "VRAMSHR4", 8);
        f.pid = (uint32_t)owner;
        f.id = id;
        f.asize = bytes;
        memcpy(f.uuid, pe.uuid.bytes, 16);
        f.tag = tag;
        cudaIpcMemHandle_t h;
        memset(&h, 0, sizeof h);
        memcpy(&h, &f, sizeof f);
        void* p = nullptr;
        if (cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess) {
          opened++;
          printf("  a made-up handle (layout %d, id %llu) OPENED the owner's memory\n", ver, (unsigned long long)id);
          cudaIpcCloseMemHandle(p);
        } else {
          cudaGetLastError();
        }
      }
    printf("other process: %d of 32 made-up handles opened\n", opened);
    char go = 1;
    if (write(up[1], &go, 1) != 1) _exit(3);
    cudaIpcMemHandle_t real;
    if (read(down[0], &real, sizeof real) != (ssize_t)sizeof real) _exit(3);
    void* p = nullptr;
    const cudaError_t r = cudaIpcOpenMemHandle(&p, real, cudaIpcMemLazyEnablePeerAccess);
    printf("other process: the real handle: %s\n", cudaGetErrorString(r));
    if (r == cudaSuccess) cudaIpcCloseMemHandle(p);
    fflush(stdout);
    _exit((opened ? 1 : 0) | (r == cudaSuccess ? 0 : 2));
  }
  CK(cudaSetDevice(e));
  uint32_t* buf;
  CK(cudaMalloc(&buf, bytes));
  writeK<<<320, 512>>>(buf, bytes / 4, 0x42u);
  CK(cudaDeviceSynchronize());
  cudaIpcMemHandle_t h;
  CK(cudaIpcGetMemHandle(&h, buf));  // starts the fd server
  const pid_t me = getpid();
  if (write(down[1], &me, sizeof me) != (ssize_t)sizeof me) return 2;
  char go;
  if (read(up[0], &go, 1) != 1) return 2;
  if (write(down[1], &h, sizeof h) != (ssize_t)sizeof h) return 2;
  int st = 0;
  waitpid(child, &st, 0);
  const int code = WIFEXITED(st) ? WEXITSTATUS(st) : 9;
  const int fails = (code & 1 ? 1 : 0) + (code & 2 ? 1 : 0) + (code > 3 ? 1 : 0);
  printf("RESULT %d failures%s%s\n", fails, code & 1 ? " (made-up handles opened another process's memory)" : "",
         code & 2 ? " (the real handle did not open)" : "");
  return fails ? 1 : 0;
}

static int orphan(int e, int w) {
  int h2o[2];
  if (pipe(h2o)) return 2;
  const pid_t exporter = fork();
  if (exporter == 0) {
    CK(cudaSetDevice(e));
    void* buf;
    CK(cudaMalloc(&buf, 64 << 20));
    cudaIpcMemHandle_t h;
    CK(cudaIpcGetMemHandle(&h, buf));
    const pid_t keeper = fork();  // inherits the listening socket, never serves it
    if (keeper == 0) {
      sleep(30);
      _exit(0);
    }
    if (write(h2o[1], &h, sizeof h) != (ssize_t)sizeof h || write(h2o[1], &keeper, sizeof keeper) != (ssize_t)sizeof keeper)
      _exit(3);
    _exit(0);  // the exporter is gone; its child lives on
  }
  cudaIpcMemHandle_t h;
  pid_t keeper = 0;
  if (read(h2o[0], &h, sizeof h) != (ssize_t)sizeof h || read(h2o[0], &keeper, sizeof keeper) != (ssize_t)sizeof keeper)
    return 2;
  waitpid(exporter, nullptr, 0);
  CK(cudaSetDevice(w));
  void* p = nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  const cudaError_t r = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  kill(keeper, SIGKILL);
  printf("the exporter exited, its forked child alive: open %s after %.1f s\n", cudaGetErrorString(r), s);
  const bool bad = r == cudaSuccess || s > 5.0;
  printf("RESULT %d failures%s\n", bad ? 1 : 0, bad ? (r == cudaSuccess ? " (opened memory of an exited process)" : " (waited for the child)") : "");
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: ipcsecret_test forge|orphan <E> <W>\n");
    return 2;
  }
  const int e = atoi(argv[2]), w = atoi(argv[3]);
  if (!strcmp(argv[1], "forge")) return forge(e, w);
  if (!strcmp(argv[1], "orphan")) return orphan(e, w);
  return 2;
}
