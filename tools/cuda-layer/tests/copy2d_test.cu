// copy2d_test: 2D / 3D / 3D peer / batched copies between two cards' cudaMalloc memory, every byte of the destination
// checked (the region against the source, the rest against zero). For VRAMShare's CUDA layer (stage 3's
// mappings for these copies); run without the layer for the driver's own result.
// usage: copy2d_test <A> <B> [third card, for a stream on neither, -1: none]. Built with CUDA older than 12.8 (the only
// way to cover a V100 with CUDA 12.x), the two batch kinds are skipped.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("    %s: %s\n", #x, cudaGetErrorString(e_)); return -1; } } while (0)

static const size_t PITCH_S = 4160, PITCH_D = 4352, YS = 260, BYTES = 8u << 20;
static std::vector<uint8_t> h_src(BYTES), h_dst(BYTES), h_exp(BYTES);
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint8_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint8_t)(rs >> 24); }

struct Bufs { int a, b; void* pa; void* pb; };

// fresh source pattern on card `from`, zeroed destination on card `to`
static int prepare(int from, void* src, int to, void* dst) {
  for (auto& x : h_src) x = rnd();
  cudaSetDevice(from); CK(cudaMemcpy(src, h_src.data(), BYTES, cudaMemcpyHostToDevice));
  cudaSetDevice(to); CK(cudaMemset(dst, 0, BYTES)); CK(cudaDeviceSynchronize());
  std::fill(h_exp.begin(), h_exp.end(), 0);
  return 0;
}
// expected: a pitched region copied
static void expect3(size_t sx, size_t sy, size_t sz, size_t dx, size_t dy, size_t dz, size_t w, size_t h, size_t d) {
  for (size_t k = 0; k < d; k++) for (size_t j = 0; j < h; j++)
    memcpy(&h_exp[((dz + k) * YS + dy + j) * PITCH_D + dx], &h_src[((sz + k) * YS + sy + j) * PITCH_S + sx], w);
}
static long long finish(int a, int b, int to, void* dst) {
  for (int c : {a, b}) { cudaSetDevice(c); if (cudaDeviceSynchronize() != cudaSuccess) return -1; }
  cudaSetDevice(to);
  if (cudaMemcpy(h_dst.data(), dst, BYTES, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
  long long bad = 0;
  for (size_t i = 0; i < BYTES; i++) bad += h_dst[i] != h_exp[i];
  return bad;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <A> <B> [third]\n", argv[0]); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int A = atoi(argv[1]), B = atoi(argv[2]), C = argc > 3 ? atoi(argv[3]) : -1;
  void *pa, *pb;
  cudaSetDevice(A); cudaMalloc(&pa, BYTES);
  cudaSetDevice(B); cudaMalloc(&pb, BYTES);
  cudaStream_t sA, sB, sC = nullptr;
  cudaSetDevice(A); cudaStreamCreateWithFlags(&sA, cudaStreamNonBlocking);
  cudaSetDevice(B); cudaStreamCreateWithFlags(&sB, cudaStreamNonBlocking);
  if (C >= 0) { cudaSetDevice(C); cudaFree(0); cudaStreamCreateWithFlags(&sC, cudaStreamNonBlocking); }
  const size_t W = 3001, H = 241, D = 4, SX = 17, SY = 3, DX = 33, DY = 7;
  long long total = 0;
  int tests = 0;
  auto report = [&](const char* what, long long bad) {
    tests++;
    if (bad < 0) total += 1;
    else total += bad;
    printf("  %-58s %s\n", what, bad < 0 ? "FAILED" : bad ? "WRONG" : "ok");
    if (bad > 0) printf("    %lld wrong bytes\n", bad);
  };
  for (int dir = 0; dir < 2; dir++) {
    const int from = dir ? B : A, to = dir ? A : B;
    void* src = dir ? pb : pa;
    void* dst = dir ? pa : pb;
    cudaStream_t sFrom = dir ? sB : sA, sTo = dir ? sA : sB;
    printf("card %d -> card %d:\n", from, to);
    char name[128];
    // 2D
    struct { const char* n; cudaStream_t s; int dev; bool async; } m2[] = {
        {"cudaMemcpy2D", nullptr, from, false}, {"cudaMemcpy2DAsync on the source card's stream", sFrom, from, true},
        {"cudaMemcpy2DAsync on the destination card's stream", sTo, to, true},
        {"cudaMemcpy2DAsync on a third card's stream", sC, C, true}};
    for (auto& m : m2) {
      if (m.async && !m.s) continue;
      long long bad = prepare(from, src, to, dst);
      if (!bad) {
        cudaSetDevice(m.dev);
        cudaError_t e = m.async ? cudaMemcpy2DAsync((char*)dst + DY * PITCH_D + DX, PITCH_D, (char*)src + SY * PITCH_S + SX, PITCH_S, W, H, cudaMemcpyDeviceToDevice, m.s)
                                : cudaMemcpy2D((char*)dst + DY * PITCH_D + DX, PITCH_D, (char*)src + SY * PITCH_S + SX, PITCH_S, W, H, cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) { printf("    %s: %s\n", m.n, cudaGetErrorString(e)); cudaGetLastError(); bad = -1; }
        else { expect3(SX, SY, 0, DX, DY, 0, W, H, 1); bad = finish(A, B, to, dst); }
      }
      report(m.n, bad);
    }
    // 3D and 3D peer
    for (int k = 0; k < 4; k++) {
      long long bad = prepare(from, src, to, dst);
      const char* n = k == 0 ? "cudaMemcpy3D" : k == 1 ? "cudaMemcpy3DAsync on the destination card's stream"
                    : k == 2 ? "cudaMemcpy3DPeer" : "cudaMemcpy3DPeerAsync on the source card's stream";
      if (!bad) {
        cudaError_t e;
        if (k < 2) {
          cudaMemcpy3DParms p; memset(&p, 0, sizeof p);
          p.srcPtr = make_cudaPitchedPtr(src, PITCH_S, PITCH_S, YS); p.srcPos = make_cudaPos(SX, SY, 1);
          p.dstPtr = make_cudaPitchedPtr(dst, PITCH_D, PITCH_D, YS); p.dstPos = make_cudaPos(DX, DY, 2);
          p.extent = make_cudaExtent(W, H, D); p.kind = cudaMemcpyDeviceToDevice;
          cudaSetDevice(k == 0 ? from : to);
          e = k == 0 ? cudaMemcpy3D(&p) : cudaMemcpy3DAsync(&p, sTo);
        } else {
          cudaMemcpy3DPeerParms p; memset(&p, 0, sizeof p);
          p.srcPtr = make_cudaPitchedPtr(src, PITCH_S, PITCH_S, YS); p.srcPos = make_cudaPos(SX, SY, 1); p.srcDevice = from;
          p.dstPtr = make_cudaPitchedPtr(dst, PITCH_D, PITCH_D, YS); p.dstPos = make_cudaPos(DX, DY, 2); p.dstDevice = to;
          p.extent = make_cudaExtent(W, H, D);
          cudaSetDevice(from);
          e = k == 2 ? cudaMemcpy3DPeer(&p) : cudaMemcpy3DPeerAsync(&p, sFrom);
        }
        if (e != cudaSuccess) { printf("    %s: %s\n", n, cudaGetErrorString(e)); cudaGetLastError(); bad = -1; }
        else { expect3(SX, SY, 1, DX, DY, 2, W, H, D); bad = finish(A, B, to, dst); }
      }
      report(n, bad);
    }
#if CUDART_VERSION >= 12080  // the batch calls came with CUDA 12.8 (a build for a Tesla V100 with CUDA 12.4: skipped)
    // batches: 8 pieces at odd offsets and sizes, on the source card's stream, then on a third card's
    for (int k = 0; k < 3; k++) {
      cudaStream_t s = k == 0 ? sFrom : k == 1 ? sC : sTo;
      if (!s) continue;
      snprintf(name, sizeof name, "cudaMemcpyBatchAsync, 8 copies, on the %s card's stream", k == 0 ? "source" : k == 1 ? "third" : "destination");
      long long bad = prepare(from, src, to, dst);
      if (!bad) {
        void* ds[8]; const void* ss[8]; size_t ns[8];
        size_t off = 101;
        for (int i = 0; i < 8; i++) {
          ns[i] = 1 + (size_t)i * 70001 + (i & 1) * 3;
          ss[i] = (char*)src + off; ds[i] = (char*)dst + off + 64;
          memcpy(&h_exp[off + 64], &h_src[off], ns[i]);
          off += ns[i] + 4093;
        }
        cudaMemcpyAttributes at; memset(&at, 0, sizeof at);
        at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t ai = 0;
        cudaSetDevice(k == 0 ? from : k == 1 ? C : to);
        cudaError_t e = cudaMemcpyBatchAsync(ds, ss, ns, 8, &at, &ai, 1, s);
        if (e != cudaSuccess) { printf("    batch: %s\n", cudaGetErrorString(e)); cudaGetLastError(); bad = -1; }
        else bad = finish(A, B, to, dst);
      }
      report(name, bad);
    }
    {
      long long bad = prepare(from, src, to, dst);
      if (!bad) {
        cudaMemcpy3DBatchOp op[2]; memset(op, 0, sizeof op);
        for (int i = 0; i < 2; i++) {
          op[i].src.type = cudaMemcpyOperandTypePointer;
          op[i].src.op.ptr.ptr = (char*)src + ((size_t)i * 2 * YS + SY) * PITCH_S + SX;
          op[i].src.op.ptr.rowLength = PITCH_S; op[i].src.op.ptr.layerHeight = YS;
          op[i].dst.type = cudaMemcpyOperandTypePointer;
          op[i].dst.op.ptr.ptr = (char*)dst + ((size_t)i * 2 * YS + DY) * PITCH_D + DX;
          op[i].dst.op.ptr.rowLength = PITCH_D; op[i].dst.op.ptr.layerHeight = YS;
          op[i].extent = make_cudaExtent(W, H, 2);
          op[i].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
          expect3(SX, SY, (size_t)i * 2, DX, DY, (size_t)i * 2, W, H, 2);
        }
        cudaSetDevice(from);
        cudaError_t e = cudaMemcpy3DBatchAsync(2, op, 0, sFrom);
        if (e != cudaSuccess) { printf("    3D batch: %s\n", cudaGetErrorString(e)); cudaGetLastError(); bad = -1; }
        else bad = finish(A, B, to, dst);
      }
      report("cudaMemcpy3DBatchAsync, 2 ops, on the source card's stream", bad);
    }
#else
    printf("  (batch copies skipped: built with CUDA %d.%d, they need 12.8)\n", CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10);
#endif
  }
  printf("RESULT %d copies: %s (%lld wrong bytes or failures)\n", tests, total ? "NOT ALL RIGHT" : "all right", total);
  return total ? 1 : 0;
}
