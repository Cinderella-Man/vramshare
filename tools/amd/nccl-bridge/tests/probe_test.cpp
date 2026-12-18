// probe_test: rank 1 sends a known pattern to rank 0 (int32: value = call * 1000003 + index), a few sizes and rounds;
// rank 0 prints the first wrong elements of each receive (index, read, expected, and which call's value it was).
// For finding where data goes wrong between two builds. usage: RANK=0|1 probe_test <id file>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
typedef hipStream_t gpuStream_t;
#define GPU(x) hip##x
#elif defined(SYCL_LANGUAGE_VERSION)
#include "../sycl_gpu.h"
typedef syclStream_t gpuStream_t;
#define GPU(x) sycl##x
#else
#include <cuda_runtime.h>
typedef cudaStream_t gpuStream_t;
#define GPU(x) cuda##x
#endif
#include "../xccl_api.h"

extern "C" {
ncclResult_t ncclGetUniqueId(ncclUniqueId*);
ncclResult_t ncclCommInitRank(ncclComm_t*, int, ncclUniqueId, int);
ncclResult_t ncclCommDestroy(ncclComm_t);
const char* ncclGetErrorString(ncclResult_t);
ncclResult_t ncclSend(const void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclRecv(void*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
}
#define NC(x)                                                                                                  \
  do {                                                                                                         \
    ncclResult_t r_ = (x);                                                                                     \
    if (r_ != ncclSuccess) { fprintf(stderr, "%s: %s\n", #x, ncclGetErrorString(r_)); exit(2); }               \
  } while (0)

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: RANK=0|1 probe_test <id file>\n"); return 1; }
  const int rank = atoi(getenv("RANK") ? getenv("RANK") : "0");
  ncclUniqueId id;
  if (rank == 0) {
    NC(ncclGetUniqueId(&id));
    std::string tmp = std::string(argv[1]) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    fwrite(&id, sizeof id, 1, f);
    fclose(f);
    rename(tmp.c_str(), argv[1]);
  } else {
    FILE* f = nullptr;
    for (int i = 0; i < 600 && !(f = fopen(argv[1], "rb")); i++) usleep(100000);
    if (!f || fread(&id, sizeof id, 1, f) != 1) { fprintf(stderr, "no id\n"); return 1; }
    fclose(f);
    unlink(argv[1]);
  }
  ncclComm_t c;
  NC(ncclCommInitRank(&c, 2, id, rank));
  gpuStream_t st;
  if (GPU(StreamCreateWithFlags)(&st, GPU(StreamNonBlocking)) != GPU(Success)) return 3;
  const size_t sizes[] = {16, 1000, 4096, 65537, 1 << 20};
  int call = 0, bad = 0;
  for (size_t n : sizes)
    for (int round = 0; round < 3; round++, call++) {
      std::vector<int32_t> h(n);
      for (size_t i = 0; i < n; i++) h[i] = rank == 1 ? (int32_t)(call * 1000003 + i) : -1;
      void* d = nullptr;
      if (GPU(Malloc)(&d, n * 4) != GPU(Success)) return 4;
      GPU(Memcpy)(d, h.data(), n * 4, GPU(MemcpyHostToDevice));
      // a copy from pageable memory may still be landing when cudaMemcpy returns, and the call below runs on a
      // non-blocking stream: without this the late fill overwrote received data (-1 in the result)
      GPU(DeviceSynchronize)();
      if (rank == 1) NC(ncclSend(d, n, ncclInt32, 0, c, st));
      else NC(ncclRecv(d, n, ncclInt32, 1, c, st));
      GPU(StreamSynchronize)(st);
      if (rank == 0) {
        GPU(Memcpy)(h.data(), d, n * 4, GPU(MemcpyDeviceToHost));
        size_t wrong = 0, shown = 0;
        for (size_t i = 0; i < n; i++) {
          const int32_t want = (int32_t)(call * 1000003 + i);
          if (h[i] == want) continue;
          if (shown++ < 6) {
            const long v = h[i], fromCall = v >= 0 ? v / 1000003 : -1, fromIdx = v >= 0 ? v % 1000003 : -1;
            printf("  call %d n %zu: [%zu] read %ld (call %ld index %ld), want %d\n", call, n, i, v, fromCall, fromIdx, want);
          }
          wrong++;
        }
        printf("call %d n %zu round %d: %zu wrong%s\n", call, n, round, wrong, wrong ? "" : " ok");
        bad += wrong != 0;
      }
      GPU(Free)(d);
    }
  // the end: rank 0 says it received everything, and rank 1 waits for that before it leaves (a peer that leaves while
  // the other side still has calls to make fails those calls: the bridge's rule for a closed connection)
  {
    void* d = nullptr;
    if (GPU(Malloc)(&d, 4) != GPU(Success)) return 4;
    if (rank == 0) NC(ncclSend(d, 1, ncclInt32, 1, c, st));
    else NC(ncclRecv(d, 1, ncclInt32, 0, c, st));
    GPU(StreamSynchronize)(st);
    GPU(Free)(d);
  }
  NC(ncclCommDestroy(c));
  if (rank == 0) printf("%s\n", bad ? "PROBE FAIL" : "PROBE OK");
  return bad ? 1 : 0;
}
