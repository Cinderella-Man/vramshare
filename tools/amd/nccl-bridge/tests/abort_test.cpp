// abort_test: what the bridge does when the peer stops taking part. Three cases, rank 0's view:
//  timeout  rank 1 sets up the communicator, then never calls; rank 0's all-reduce must end by XCCL_TIMEOUT with
//           ncclCommGetAsyncError = ncclRemoteError, and the process must not hang
//  abort    the same, but a second thread calls ncclCommAbort after 2 s (PyTorch's watchdog does this): the waiting
//           kernel must stop at once, long before the timeout
//  exit     rank 1 exits (_exit) right after setting up: rank 0 as in "timeout"
//  destroy  rank 0 starts an all-reduce and destroys the communicator at once, rank 1 joins 2 s later: destroy must let
//           the call finish (NCCL does), so rank 0's buffer holds the full sum afterwards
//  queued   rank 1 never calls; rank 0 queues four all-reduces: once the first times out the other three must end at
//           once (not wait out XCCL_TIMEOUT each with stale step numbers), and destroy must not wait for them either
//  abort2   two communicators; rank 0's all-reduce on the second waits for rank 1, who never calls: aborting the first
//           meanwhile must return at once (not wait for the other communicator's kernel, as freeing GPU memory would)
//  splitabort  rank 1 never splits; rank 0's ncclCommSplit waits for it: ncclCommAbort from a second thread must end it
//  reinit   both ranks create a communicator, use it and abort it, six times: an aborted communicator's memory is kept
//           until the next init, so the GPU's free memory must not shrink round after round, and every round's
//           all-reduce must give the full sum (a later communicator may reuse an earlier one's lanes)
//  late     rank 1 sends its half of a reduce to rank 0 and exits; rank 0 receives only after rank 1 has gone: that
//           receive must complete with the full sum (its data is in the lanes), a second receive, whose data never
//           came, must fail from the call itself (not succeed and leave the output unwritten), and so must an all-reduce
// Build: nvcc -O2 -std=c++17 -x cu abort_test.cpp -o abort_test -L. -l:libnccl.so.2 (hipcc -x hip ... -l:librccl.so.1)
// usage: RANK=0|1 abort_test <id file> timeout|abort|exit|destroy|queued|abort2|splitabort|reinit|late
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
typedef hipStream_t gpuStream_t;
#define GPU(x) hip##x
#elif defined(SYCL_LANGUAGE_VERSION)  // the Intel build (icpx -fsycl): sycl_gpu.h answers the CUDA calls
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
ncclResult_t ncclCommAbort(ncclComm_t);
ncclResult_t ncclCommDestroy(ncclComm_t);
ncclResult_t ncclCommGetAsyncError(ncclComm_t, ncclResult_t*);
const char* ncclGetErrorString(ncclResult_t);
ncclResult_t ncclAllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, gpuStream_t);
ncclResult_t ncclReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, int, ncclComm_t, gpuStream_t);
ncclResult_t ncclCommSplit(ncclComm_t, int, int, ncclComm_t*, void*);
}

// the unique id through a file: rank 0 writes it, rank 1 reads (and removes) it
static bool share_id(int rank, const std::string& path, ncclUniqueId* id) {
  if (rank == 0) {
    ncclGetUniqueId(id);
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    fwrite(id, sizeof *id, 1, f);
    fclose(f);
    return rename(tmp.c_str(), path.c_str()) == 0;
  }
  FILE* f = nullptr;
  for (int i = 0; i < 600 && !(f = fopen(path.c_str(), "rb")); i++) usleep(100000);
  if (!f || fread(id, sizeof *id, 1, f) != 1) return false;
  fclose(f);
  unlink(path.c_str());
  return true;
}

int main(int argc, char** argv) {
  int rank = atoi(getenv("RANK") ? getenv("RANK") : "0");
  std::string mode = argc > 2 ? argv[2] : "timeout";
  ncclUniqueId id;
  if (rank == 0) {
    ncclGetUniqueId(&id);
    std::string tmp = std::string(argv[1]) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    fwrite(&id, sizeof id, 1, f);
    fclose(f);
    rename(tmp.c_str(), argv[1]);
  } else {
    FILE* f = nullptr;
    for (int i = 0; i < 600 && !(f = fopen(argv[1], "rb")); i++) usleep(100000);
    if (!f || fread(&id, sizeof id, 1, f) != 1) return 2;
    fclose(f);
    unlink(argv[1]);
  }
  ncclComm_t comm;
  if (ncclCommInitRank(&comm, 2, id, rank) != ncclSuccess) { printf("rank %d: init failed\n", rank); return 2; }
  if (mode == "reinit") {
    const int n = 1 << 18;  // 1 MiB: every channel, more than one chunk each
    float* buf;
    (void)GPU(Malloc)((void**)&buf, n * sizeof(float));
    float* h = (float*)malloc(n * sizeof(float));
    size_t freeMem[7] = {}, total = 0;
    long long wrong = 0;
    for (int round = 0; round < 7; round++) {
      if (round > 0) {
        ncclUniqueId idr;
        if (!share_id(rank, std::string(argv[1]) + ".r" + std::to_string(round), &idr) ||
            ncclCommInitRank(&comm, 2, idr, rank) != ncclSuccess) {
          printf("rank %d: init of round %d failed\n", rank, round);
          return 2;
        }
      }
      for (int i = 0; i < n; i++) h[i] = (float)(i % 97 + round + rank);
      (void)GPU(Memcpy)(buf, h, n * sizeof(float), GPU(MemcpyHostToDevice));
      ncclAllReduce(buf, buf, n, ncclFloat32, ncclSum, comm, nullptr);
      (void)GPU(DeviceSynchronize)();
      (void)GPU(Memcpy)(h, buf, n * sizeof(float), GPU(MemcpyDeviceToHost));
      long long w = 0;
      for (int i = 0; i < n; i++) w += h[i] != (float)(2 * (i % 97 + round) + 1);
      if (w) printf("rank %d: reinit: round %d: %lld of %d values wrong\n", rank, round, w, n);
      wrong += w;
      ncclCommAbort(comm);
      (void)GPU(DeviceSynchronize)();
      (void)GPU(MemGetInfo)(&freeMem[round], &total);
    }
    // rounds 1-6 each hold one kept communicator (the one just aborted): the same free memory every round
    long long drift = (long long)freeMem[1] - (long long)freeMem[6];
    printf("rank %d: reinit: free memory after rounds 1..6: %zu %zu %zu %zu %zu %zu MiB (drift %lld MiB)\n", rank,
           freeMem[1] >> 20, freeMem[2] >> 20, freeMem[3] >> 20, freeMem[4] >> 20, freeMem[5] >> 20, freeMem[6] >> 20,
           drift >> 20);
    printf("rank %d: reinit: %lld values wrong in seven rounds\n", rank, wrong);
    bool ok = drift < (16ll << 20) && wrong == 0;
    printf("rank %d: %s\n", rank, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  float* d;
  (void)GPU(Malloc)((void**)&d, 1 << 20);
  if (mode == "late") {
    const int n = 1 << 16;  // 256 KiB: rank 1's send fits in the lanes' free slots, so it completes without rank 0
    float* h = (float*)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) h[i] = (float)(i % 100) + rank;
    (void)GPU(Memcpy)(d, h, n * sizeof(float), GPU(MemcpyHostToDevice));
    if (rank == 1) {
      ncclResult_t r = ncclReduce(d, d, n, ncclFloat32, ncclSum, 0, comm, nullptr);
      GPU(Error_t) se = GPU(DeviceSynchronize)();
      printf("rank 1: my half of the reduce sent (%s, %s); exiting\n", ncclGetErrorString(r), GPU(GetErrorString)(se));
      fflush(stdout);
      _exit(0);
    }
    sleep(3);  // rank 1 has gone, and the watcher has seen its socket close
    float* o = d + n;
    (void)GPU(Memset)(o, 0, 2 * n * sizeof(float));
    ncclResult_t r1 = ncclReduce(d, o, n, ncclFloat32, ncclSum, 0, comm, nullptr);
    GPU(Error_t) se = GPU(DeviceSynchronize)();
    (void)GPU(Memcpy)(h, o, n * sizeof(float), GPU(MemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; i++) bad += h[i] != 2.0f * (i % 100) + 1;
    auto t1 = std::chrono::steady_clock::now();
    ncclResult_t r2 = ncclReduce(d, o + n, n, ncclFloat32, ncclSum, 0, comm, nullptr);
    double e2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    ncclResult_t r3 = ncclAllReduce(d, d, n, ncclFloat32, ncclSum, comm, nullptr);
    ncclResult_t ae = ncclSuccess;
    ncclCommGetAsyncError(comm, &ae);
    printf("rank 0: late: the receive whose data came: %s, %d of %d values wrong (%s); the receive whose data never came: "
           "%s after %.2f s; an all-reduce: %s; async error %d\n", ncclGetErrorString(r1), bad, n, GPU(GetErrorString)(se),
           ncclGetErrorString(r2), e2, ncclGetErrorString(r3), (int)ae);
    bool ok = r1 == ncclSuccess && bad == 0 && r2 == ncclRemoteError && e2 < 5.0 && r3 == ncclRemoteError && ae == ncclRemoteError;
    ncclCommAbort(comm);
    printf("rank 0: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  if (mode == "abort2") {
    ncclUniqueId id2;
    ncclComm_t comm2;
    if (!share_id(rank, std::string(argv[1]) + ".2", &id2) || ncclCommInitRank(&comm2, 2, id2, rank) != ncclSuccess) {
      printf("rank %d: second init failed\n", rank);
      return 2;
    }
    if (rank == 1) { sleep(30); return 0; }  // never calls on either
    // a call on the first communicator, so it has run work (an abort keeps such a communicator's memory)
    gpuStream_t s1, s2;
    (void)GPU(StreamCreateWithFlags)(&s1, GPU(StreamNonBlocking));
    (void)GPU(StreamCreateWithFlags)(&s2, GPU(StreamNonBlocking));
    ncclAllReduce(d, d, 1024, ncclFloat32, ncclSum, comm, s1);   // waits for rank 1 too
    ncclAllReduce(d + 2048, d + 2048, 1024, ncclFloat32, ncclSum, comm2, s2);
    sleep(1);
    auto ta = std::chrono::steady_clock::now();
    ncclCommAbort(comm);
    double ea = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
    printf("rank 0: abort2: aborting the first communicator returned after %.2f s while the second's call waits\n", ea);
    ncclCommAbort(comm2);
    printf("rank 0: %s\n", ea < 1.0 ? "PASS" : "FAIL");
    return ea < 1.0 ? 0 : 1;
  }
  if (mode == "splitabort") {
    if (rank == 1) { sleep(20); return 0; }  // never splits
    ncclComm_t child = nullptr;
    ncclResult_t sr = ncclSuccess;
    double es = -1;
    auto t0 = std::chrono::steady_clock::now();
    std::thread splitter([&] {
      sr = ncclCommSplit(comm, 0, 0, &child, nullptr);
      es = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    });
    sleep(2);
    ncclCommAbort(comm);
    splitter.join();
    printf("rank 0: splitabort: the split returned after %.2f s (%s)\n", es, ncclGetErrorString(sr));
    bool ok = sr != ncclSuccess && es > 1.5 && es < 4.0;
    printf("rank 0: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  if (mode == "destroy") {
    const int n = 1 << 18;
    float* h = (float*)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) h[i] = (float)(i % 100) + rank;
    (void)GPU(Memcpy)(d, h, n * sizeof(float), GPU(MemcpyHostToDevice));
    if (rank == 1) sleep(2);
    ncclAllReduce(d, d, n, ncclFloat32, ncclSum, comm, nullptr);
    auto t0 = std::chrono::steady_clock::now();
    ncclCommDestroy(comm);  // rank 0: right away, while the call still waits for rank 1
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    (void)GPU(Memcpy)(h, d, n * sizeof(float), GPU(MemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; i++) bad += h[i] != 2.0f * (i % 100) + 1;
    printf("rank %d: destroy returned after %.2f s; %d of %d values wrong\n", rank, el, bad, n);
    printf("rank %d: %s\n", rank, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
  }
  if (rank == 1) {
    if (mode == "exit") _exit(0);
    sleep(mode == "queued" ? 40 : 30);  // never calls
    printf("rank 1: done sleeping\n");
    return 0;
  }
  gpuStream_t s;
  (void)GPU(StreamCreateWithFlags)(&s, GPU(StreamNonBlocking));
  auto t0 = std::chrono::steady_clock::now();
  if (mode == "queued") {
    const double tmo = getenv("XCCL_TIMEOUT") ? atof(getenv("XCCL_TIMEOUT")) : 300;
    for (int i = 0; i < 4; i++) ncclAllReduce(d, d, 1 << 18, ncclFloat32, ncclSum, comm, s);
    GPU(Error_t) se = GPU(StreamSynchronize)(s);
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ncclResult_t ae = ncclSuccess;
    ncclCommGetAsyncError(comm, &ae);
    auto td = std::chrono::steady_clock::now();
    ncclCommDestroy(comm);
    double ed = std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
    printf("rank 0: queued: 4 calls ended after %.2f s (XCCL_TIMEOUT %.0f; %s, async error %d), destroy returned after %.2f s\n",
           el, tmo, GPU(GetErrorString)(se), (int)ae, ed);
    bool ok = el < tmo * 1.5 + 2 && ae == ncclRemoteError && ed < 3.0;
    printf("rank 0: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  ncclResult_t r = ncclAllReduce(d, d, 1 << 18, ncclFloat32, ncclSum, comm, s);
  printf("rank 0: all-reduce enqueued: %s\n", ncclGetErrorString(r));
  std::thread killer;
  if (mode == "abort")
    killer = std::thread([&] {
      std::this_thread::sleep_for(std::chrono::seconds(2));
      printf("rank 0: ncclCommAbort from a second thread at %.1f s\n",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      ncclCommAbort(comm);
    });
  // poll as PyTorch's watchdog does: the stream, and the communicator's async error
  ncclResult_t ae = ncclSuccess;
  bool done = false;
  while (!done) {
    usleep(10000);
    if (GPU(StreamQuery)(s) == GPU(Success)) done = true;
    if (mode != "abort") {
      ncclCommGetAsyncError(comm, &ae);
      if (ae != ncclSuccess) done = true;
    }
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) { printf("rank 0: STILL WAITING after 60 s\n"); break; }
  }
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (killer.joinable()) killer.join();
  // after an abort the communicator is gone; otherwise wait for the kernel to finish leaving
  GPU(Error_t) se = GPU(StreamSynchronize)(s);
  double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("rank 0: %s: noticed after %.2f s (async error %d: %s), stream synchronized after %.2f s (%s)\n", mode.c_str(),
         el, (int)ae, ncclGetErrorString(ae), el2, GPU(GetErrorString)(se));
  bool ok = mode == "abort" ? el < 4.0 : (ae == ncclRemoteError && el < 20.0);
  if (mode != "abort") ncclCommAbort(comm);
  printf("rank 0: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
