// hostgroup.h, included by multi.h: a vendor group through system RAM, for the cards of one vendor that have no shared
// library to talk through (two AMD cards whose chips RCCL wasn't built for, as an RX 470 beside an RX 6800 XT; or
// XCCL_GROUP_LIB=host). It answers the few NCCL calls multi.h makes of a vendor's library, with NCCL's signatures, over
// one POSIX shared-memory segment per group: a control page, two slots per rank (two buffers), a result area per buffer,
// one mailbox per ordered pair. Every call is synchronous: it waits for the caller's stream, copies through the slots
// and back, and returns with the result in place (slower than a vendor library, no graph capture). A barrier in the
// control page orders the ranks. All-reduce, reduce-scatter and all-gather go in chunks over the two buffers, so the
// copy of the next chunk from the card, the CPU's combining of this one and the copy back of the last overlap (the
// copies on two streams of the group's own, one each way).

#include <sys/mman.h>

namespace hostgroup {

constexpr int kMax = 16;                      // ranks in one host group
constexpr size_t kSlot = 8u << 20;            // bytes per rank per step
constexpr size_t kMbox = 4u << 20;            // bytes per mailbox (one per ordered pair)

struct Ctl {
  uint64_t magic;
  std::atomic<uint64_t> arrive, gen;
  std::atomic<uint64_t> aborted;
  alignas(64) std::atomic<uint64_t> ready[kMax * kMax];   // mailbox i -> j: chunks written
  alignas(64) std::atomic<uint64_t> taken[kMax * kMax];   // mailbox i -> j: chunks read
  alignas(64) uint64_t len[kMax * kMax];                   // bytes in the current chunk
};

// the control block's room at the start of the segment, whole pages (it is ~6 KB: a 4 KB page put its len[] inside
// slot 0, whose data then overwrote a mailbox's length; 2026-12-10, found by group_test)
constexpr size_t kCtl = (sizeof(Ctl) + 4095) / 4096 * 4096;

struct Comm {
  int k = 0, me = 0;
  char* base = nullptr;
  size_t bytes = 0;
  Ctl* ctl = nullptr;
  std::string name;
  std::vector<uint64_t> sent, got;  // per peer: chunks this rank sent to / took from it
  bool pinned = false;
  bool starting = false;                           // during CommInitRank: waits give up at `until` (if set) or on a death
  std::chrono::steady_clock::time_point until{};  // (XCCL_TIMEOUT; 0: no limit)
  gpuStream_t sd = nullptr, sh = nullptr;          // the copies from the card (sd) and to it (sh)
  GPU(Event_t) evD[2] = {}, evH[2] = {};           // per buffer: its last copy from the card / to the card done
  GPU(Event_t) evIn = nullptr;                     // the caller's stream at a call's start (both streams wait for it)
  // [control][buffer 0: k slots][buffer 1: k slots][result 0][result 1][k * k mailboxes]
  char* slotb(int b, int r) const { return base + kCtl + ((size_t)b * k + r) * kSlot; }
  char* slot(int r) const { return slotb(0, r); }
  char* res(int b) const { return base + kCtl + (size_t)2 * k * kSlot + (size_t)b * kSlot; }
  size_t pinBytes() const { return ((size_t)2 * k + 2) * kSlot; }
  char* mbox(int i, int j) const { return base + kCtl + ((size_t)2 * k + 2) * kSlot + (size_t)(i * k + j) * kMbox; }
};

struct Op { int kind; int peer; const void* s; void* r; size_t bytes; gpuStream_t st; };  // 1 send, 2 recv
static thread_local int g_depth = 0;
static thread_local std::vector<std::pair<Comm*, Op>> g_ops;

static void relax(int& spins) {
  if (++spins < 1000) return;
  if (spins < 2000) { std::this_thread::yield(); return; }
  usleep(50);
}

static ncclResult_t barrier(Comm* c) {
  const uint64_t g = c->ctl->gen.load(std::memory_order_acquire);
  if (c->ctl->arrive.fetch_add(1, std::memory_order_acq_rel) + 1 == (uint64_t)c->k) {
    c->ctl->arrive.store(0, std::memory_order_relaxed);
    c->ctl->gen.fetch_add(1, std::memory_order_acq_rel);
    return ncclSuccess;
  }
  int spins = 0;
  while (c->ctl->gen.load(std::memory_order_acquire) == g) {
    if (c->ctl->aborted.load(std::memory_order_relaxed)) return ncclRemoteError;
    if (c->starting && ((c->until != std::chrono::steady_clock::time_point{} && std::chrono::steady_clock::now() > c->until) ||
                        init_cancelled()))  // the start: too late, or a rank died
      return ncclSystemError;
    relax(spins);
  }
  return ncclSuccess;
}

// element-wise reduction on the host, in rank order 0..k-1, the same on every rank
template <class T> static T h_op(T a, T b, int op) {
  switch (op) {
    case ncclSum: return (T)(a + b);
    case ncclProd: return (T)(a * b);
    case ncclMax: return a > b ? a : b;
    default: return a < b ? a : b;
  }
}
static float h2f(uint16_t h) {  // IEEE half -> float
  const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else { int sh = 0; uint32_t mm = m; while (!(mm & 0x400)) { mm <<= 1; sh++; } u = s | ((uint32_t)(113 - sh) << 23) | ((mm & 0x3ff) << 13); }
  } else if (e == 31) u = s | 0x7f800000 | (m << 13);
  else u = s | ((e + 112) << 23) | (m << 13);
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint16_t f2h(float f) {  // float -> IEEE half, round to nearest even
  uint32_t u;
  memcpy(&u, &f, 4);
  const uint32_t s = (u >> 16) & 0x8000;
  int e = (int)((u >> 23) & 0xff) - 127 + 15;
  uint32_t m = u & 0x7fffff;
  if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
  if (e >= 31) return (uint16_t)(s | 0x7c00);
  if (e <= 0) {
    if (e < -10) return (uint16_t)s;
    m |= 0x800000;
    const int sh = 14 - e;
    uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (r & 1))) r++;
    return (uint16_t)(s | r);
  }
  uint32_t r = m >> 13, rem = m & 0x1fff;
  uint32_t out = s | ((uint32_t)e << 10) | r;
  if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) out++;
  return (uint16_t)out;
}
static float b2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2b(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// out = slots[0] op slots[1] op ... op slots[k-1], left to right (the same on every rank), n elements of type t from
// byte offset off of each slot. A rank's own piece only: out may be slot 0's bytes at off (the caller's piece).
template <class T, int OP> static void fold(Comm* c, int b, T* out, size_t off, size_t n) {
  const T* a = (const T*)(c->slotb(b, 0) + off);
  if ((const void*)out != (const void*)a) memcpy(out, a, n * sizeof(T));
  for (int r = 1; r < c->k; r++) {
    const T* x = (const T*)(c->slotb(b, r) + off);
    for (size_t i = 0; i < n; i++) out[i] = h_op<T>(out[i], x[i], OP);
  }
}
template <class T> static void fold_op(Comm* c, int b, T* out, size_t off, size_t n, int op) {
  switch (op) {
    case ncclSum: fold<T, ncclSum>(c, b, out, off, n); break;
    case ncclProd: fold<T, ncclProd>(c, b, out, off, n); break;
    case ncclMax: fold<T, ncclMax>(c, b, out, off, n); break;
    default: fold<T, ncclMin>(c, b, out, off, n); break;
  }
}
// 16-bit floats: in float, rounded once at the end (blocks of 4096 elements)
template <int OP> static void fold16(Comm* c, int bu, uint16_t* out, size_t off, size_t n, bool bf) {
  float acc[4096];
  for (size_t b = 0; b < n; b += 4096) {
    const size_t m = std::min<size_t>(4096, n - b);
    for (int r = 0; r < c->k; r++) {
      const uint16_t* x = (const uint16_t*)(c->slotb(bu, r) + off) + b;
      if (r == 0)
        for (size_t i = 0; i < m; i++) acc[i] = bf ? b2f(x[i]) : h2f(x[i]);
      else
        for (size_t i = 0; i < m; i++) acc[i] = h_op<float>(acc[i], bf ? b2f(x[i]) : h2f(x[i]), OP);
    }
    for (size_t i = 0; i < m; i++) out[b + i] = bf ? f2b(acc[i]) : f2h(acc[i]);
  }
}
static ncclResult_t reduce_slots(Comm* c, int b, char* out, size_t off, size_t n, ncclDataType_t t, int op) {
  switch (t) {
    case ncclInt8: fold_op(c, b, (int8_t*)out, off, n, op); break;
    case ncclUint8: fold_op(c, b, (uint8_t*)out, off, n, op); break;
    case ncclInt32: fold_op(c, b, (int32_t*)out, off, n, op); break;
    case ncclUint32: fold_op(c, b, (uint32_t*)out, off, n, op); break;
    case ncclInt64: fold_op(c, b, (int64_t*)out, off, n, op); break;
    case ncclUint64: fold_op(c, b, (uint64_t*)out, off, n, op); break;
    case ncclFloat32: fold_op(c, b, (float*)out, off, n, op); break;
    case ncclFloat64: fold_op(c, b, (double*)out, off, n, op); break;
    case ncclFloat16:
    case ncclBfloat16: {
      const bool bf = t == ncclBfloat16;
      auto* o16 = (uint16_t*)out;
      switch (op) {
        case ncclSum: fold16<ncclSum>(c, b, o16, off, n, bf); break;
        case ncclProd: fold16<ncclProd>(c, b, o16, off, n, bf); break;
        case ncclMax: fold16<ncclMax>(c, b, o16, off, n, bf); break;
        default: fold16<ncclMin>(c, b, o16, off, n, bf); break;
      }
      break;
    }
    default: return ncclInvalidArgument;
  }
  return ncclSuccess;
}

#define HG(x)                                                                                              \
  do {                                                                                                     \
    auto e_ = (x);                                                                                         \
    if (e_ != GPU(Success)) return fail(ncclUnhandledCudaError, "the host group: %s: %s", #x, GPU(GetErrorString)(e_)); \
  } while (0)
#define HN(x)                                          \
  do {                                                 \
    ncclResult_t r_ = (x);                             \
    if (r_ != ncclSuccess) return r_;                  \
  } while (0)

// Every call waits for the caller's stream first, which a stream being captured into a graph can't do: say so
static ncclResult_t sync(gpuStream_t st) {
  GPU(StreamCaptureStatus) cs = GPU(StreamCaptureStatusNone);
  if (GPU(StreamIsCapturing)(st, &cs) == GPU(Success) && cs != GPU(StreamCaptureStatusNone))
    return fail(ncclInvalidUsage, "a call through system RAM (the host group) can't be captured in a graph (vLLM: "
                                  "--enforce-eager; or every card of the vendor on one library, XCCL_GROUP_LIB)");
  return GPU(StreamSynchronize)(st) == GPU(Success) ? ncclSuccess : ncclUnhandledCudaError;
}

// A copy between the card and system RAM, on the call's stream, waited for. (A plain cudaMemcpy from pageable memory to
// the card can return before its DMA lands, on the legacy stream, which the library's own non-blocking streams don't
// wait for: the next step of a slice all-reduce then read the slice before it arrived. 2026-12-10, found by group_test.)
static ncclResult_t copy(void* d, const void* s, size_t n, GPU(MemcpyKind) k, gpuStream_t st) {
  if (!n) return ncclSuccess;
  auto e = GPU(MemcpyAsync)(d, s, n, k, st);
  if (e != GPU(Success))
    return fail(ncclUnhandledCudaError, "the host group: a copy of %zu bytes %s, %p <- %p: %s", n,
                k == GPU(MemcpyDeviceToHost) ? "from the card" : "to the card", d, s, GPU(GetErrorString)(e));
  HG(GPU(StreamSynchronize)(st));
  return ncclSuccess;
}

static ncclResult_t GetUniqueId(ncclUniqueId* id) {
  memset(id, 0, sizeof *id);
  memcpy(id->internal, "XCCLHOST", 8);
  int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
  if (fd < 0 || read(fd, id->internal + 8, 8) != 8) { if (fd >= 0) close(fd); return ncclSystemError; }
  close(fd);
  return ncclSuccess;
}

static ncclResult_t CommInitRank(void** out, int k, ncclUniqueId id, int me) {
  if (k < 1 || k > kMax || me < 0 || me >= k || memcmp(id.internal, "XCCLHOST", 8) != 0) return ncclInvalidArgument;
  auto* c = new Comm();
  c->k = k;
  c->me = me;
  c->bytes = kCtl + ((size_t)2 * k + 2) * kSlot + (size_t)k * k * kMbox;
  uint64_t nonce;
  memcpy(&nonce, id.internal + 8, 8);
  char nm[64];
  snprintf(nm, sizeof nm, "/xccl-hg-%016llx", (unsigned long long)nonce);
  c->name = nm;
  // every member is alive when this starts (they have all just met through rank 0); one that dies during it would
  // leave the others waiting, so the start gives up after XCCL_TIMEOUT (300 s)
  const uint64_t tmo = env_u64("XCCL_TIMEOUT", 300);  // 0: no limit (a death still stops the start)
  c->starting = true;
  if (tmo) c->until = std::chrono::steady_clock::now() + std::chrono::seconds(std::min<uint64_t>(tmo, 100000000ull));
  auto late = [&] {
    return (c->until != std::chrono::steady_clock::time_point{} && std::chrono::steady_clock::now() > c->until) || init_cancelled();
  };
  auto gone = [&](const char* what) {
    fail(ncclSystemError, "the host group's start (%s, rank %d of %d): %s", nm, me, k, what);
    return ncclSystemError;
  };
  int fd = -1;
  if (me == 0) {
    fd = shm_open(nm, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)c->bytes) != 0) {
      const int e = errno;
      if (fd >= 0) { close(fd); shm_unlink(nm); }
      delete c;
      return gone(strerror(e));
    }
    // the control block, the slots and the result areas allocated now (every call touches them; they get pinned):
    // a /dev/shm too small for them fails here, not as a SIGBUS in the middle of a call (a container's 64 MB default)
    const int fe = posix_fallocate(fd, 0, (off_t)(kCtl + c->pinBytes()));
    if (fe != 0) {
      close(fd); shm_unlink(nm); delete c;
      return gone((std::string("/dev/shm has no room for the group's ") + std::to_string((kCtl + ((size_t)2 * k + 2) * kSlot) >> 20) +
                   " MiB (" + strerror(fe) + "); containers: --ipc host").c_str());
    }
  } else {
    while ((fd = shm_open(nm, O_RDWR, 0600)) < 0 && !late()) usleep(10000);
    if (fd < 0) { delete c; return gone("the group's shared memory never appeared (is /dev/shm shared? containers: --ipc host)"); }
    struct stat st;
    while ((fstat(fd, &st) != 0 || (size_t)st.st_size < c->bytes) && !late()) usleep(10000);
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < c->bytes) {  // (a short file would SIGBUS at the first touch)
      close(fd); delete c;
      return gone("the group's shared memory never got its size");
    }
  }
  void* p = mmap(nullptr, c->bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) { const int e = errno; if (me == 0) shm_unlink(nm); delete c; return gone(strerror(e)); }
  c->base = (char*)p;
  c->ctl = (Ctl*)p;
  if (me == 0) __atomic_store_n(&c->ctl->magic, 0x584343484f5354ull, __ATOMIC_RELEASE);  // the segment starts zeroed
  else {
    int spins = 0;
    while (__atomic_load_n(&c->ctl->magic, __ATOMIC_ACQUIRE) != 0x584343484f5354ull && !late()) relax(spins);
  }
  c->sent.assign(k, 0);
  c->got.assign(k, 0);
  // the slots and result areas pinned for the card's copies (direct DMA, and copies that really run beside the CPU);
  // without it (a cap on locked memory) they still work, slower
  {
    const auto e = GPU(HostRegister)(c->slotb(0, 0), c->pinBytes(), GPU(HostRegisterDefault));
    c->pinned = e == GPU(Success);
    if (!c->pinned) {
      if (dbg() || me == 0) logf("the host group's slots (%zu MiB) could not be pinned (%s): copies go through staging", c->pinBytes() >> 20, GPU(GetErrorString)(e));
      (void)GPU(GetLastError)();
    }
  }
  bool streams = GPU(StreamCreateWithFlags)(&c->sd, GPU(StreamNonBlocking)) == GPU(Success) &&
                 GPU(StreamCreateWithFlags)(&c->sh, GPU(StreamNonBlocking)) == GPU(Success);
  for (int b = 0; b < 2 && streams; b++)
    streams = GPU(EventCreateWithFlags)(&c->evD[b], GPU(EventDisableTiming)) == GPU(Success) &&
              GPU(EventCreateWithFlags)(&c->evH[b], GPU(EventDisableTiming)) == GPU(Success);
  streams = streams && GPU(EventCreateWithFlags)(&c->evIn, GPU(EventDisableTiming)) == GPU(Success);
  auto drop = [&] {
    for (int b = 0; b < 2; b++) {
      if (c->evD[b]) (void)GPU(EventDestroy)(c->evD[b]);
      if (c->evH[b]) (void)GPU(EventDestroy)(c->evH[b]);
    }
    if (c->evIn) (void)GPU(EventDestroy)(c->evIn);
    if (c->sd) (void)GPU(StreamDestroy)(c->sd);
    if (c->sh) (void)GPU(StreamDestroy)(c->sh);
    if (c->pinned) (void)GPU(HostUnregister)(c->slotb(0, 0));
    munmap(c->base, c->bytes);
    delete c;
  };
  if (!streams) {  // (the others then wait for this rank at the barrier until XCCL_TIMEOUT or the watcher stops them)
    (void)GPU(GetLastError)();
    if (me == 0) shm_unlink(nm);
    drop();
    return gone("the group's copy streams could not be made");
  }
  if (barrier(c) != ncclSuccess) {
    if (me == 0) shm_unlink(nm);
    drop();
    return gone("not every member arrived");
  }
  c->starting = false;
  c->until = {};
  if (me == 0) shm_unlink(nm);  // every rank has it mapped now; it goes when the last unmaps it
  *out = c;
  return ncclSuccess;
}

static ncclResult_t CommDestroy(void* v) {
  auto* c = (Comm*)v;
  if (!c) return ncclSuccess;
  if (c->sd) (void)GPU(StreamSynchronize)(c->sd);
  if (c->sh) (void)GPU(StreamSynchronize)(c->sh);
  for (int b = 0; b < 2; b++) {
    if (c->evD[b]) (void)GPU(EventDestroy)(c->evD[b]);
    if (c->evH[b]) (void)GPU(EventDestroy)(c->evH[b]);
  }
  if (c->evIn) (void)GPU(EventDestroy)(c->evIn);
  if (c->sd) (void)GPU(StreamDestroy)(c->sd);
  if (c->sh) (void)GPU(StreamDestroy)(c->sh);
  if (c->pinned) (void)GPU(HostUnregister)(c->slotb(0, 0));
  munmap(c->base, c->bytes);
  delete c;
  return ncclSuccess;
}
static ncclResult_t CommAbort(void* v) {  // from another thread: waits stop; the struct stays (a call may still run)
  auto* c = (Comm*)v;
  if (c) c->ctl->aborted.store(1, std::memory_order_relaxed);
  return ncclSuccess;
}
static ncclResult_t CommGetAsyncError(void* v, ncclResult_t* e) {
  *e = ((Comm*)v)->ctl->aborted.load() ? ncclRemoteError : ncclSuccess;
  return ncclSuccess;
}
static const char* GetErrorString(ncclResult_t r) { return r == ncclSuccess ? "no error" : "the host group failed"; }

// The chunked calls: chunk i goes through buffer i % 2. Per chunk: wait for this rank's copy from the card of chunk i
// (issued one chunk earlier) and for its copy back of the chunk that last used the buffer's result area; barrier (every
// slot of the buffer holds chunk i); issue the copy from the card of chunk i + 1 into the other buffer (its slots were
// last read before the previous barrier); combine; copy back. So the copy from the card of i + 1, the combining of i and
// the copy back of i - 1 overlap. Every copy is on the group's own streams (sd from the card, sh to it) with an event
// per buffer; the call returns when the last copy back is done.
// A call's copies start after everything before the call on the caller's stream, as NCCL's kernels on that stream
// would, including what a blocking stream implicitly waits for (a cudaMemcpy from pageable memory on the legacy stream
// can return before its data lands: group_test's inputs did, and copies on the group's own non-blocking streams read
// them half-written; 2026-12-10). So: an event on the caller's stream, and both of the group's streams wait for it.
static ncclResult_t start(Comm* c, gpuStream_t st) {
  HN(sync(st));
  HG(GPU(EventRecord)(c->evIn, st));
  HG(GPU(StreamWaitEvent)(c->sd, c->evIn, 0));
  HG(GPU(StreamWaitEvent)(c->sh, c->evIn, 0));
  return ncclSuccess;
}
// What every rank checks the same way before a call starts (so an unsupported call fails on every rank, before any
// barrier): types this group can combine (not fp8), and the four plain ops (avg and premul arrive as sum).
static bool reducible(ncclDataType_t t, int op) {
  switch (t) {
    case ncclInt8: case ncclUint8: case ncclInt32: case ncclUint32: case ncclInt64: case ncclUint64:
    case ncclFloat16: case ncclBfloat16: case ncclFloat32: case ncclFloat64: break;
    default: return false;
  }
  return op == ncclSum || op == ncclProd || op == ncclMax || op == ncclMin;
}
static ncclResult_t unsupported(ncclDataType_t t, int op) {
  return fail(ncclInvalidArgument, "the host group can't combine data type %d with op %d", t, op);
}
// An error after a call has started (a copy failed, the group was aborted) leaves the other ranks at a barrier: the
// group is marked aborted, so they stop too, and this rank's copies are waited out, so none writes the caller's
// buffers after the call returns.
static ncclResult_t guard(Comm* c, ncclResult_t r) {
  if (r == ncclSuccess) return r;
  c->ctl->aborted.store(1);
  (void)GPU(StreamSynchronize)(c->sd);
  (void)GPU(StreamSynchronize)(c->sh);
  return r;
}
static ncclResult_t pre(Comm* c, int b, bool waitBack) {  // before chunk's barrier: its data in, the buffer's last copy back done
  HG(GPU(EventSynchronize)(c->evD[b]));
  if (waitBack) HG(GPU(EventSynchronize)(c->evH[b]));
  return ncclSuccess;
}

// all-reduce and reduce (root >= 0: only the root copies the result back). Each rank folds its own piece of the chunk
// from every slot into the buffer's result area, barrier, then every rank (or the root) copies the result back.
static ncclResult_t reduce_any(const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op, int root,
                               Comm* c, gpuStream_t st) {
  const size_t ts = type_size(t), per = kSlot / ts, nch = (count + per - 1) / per;
  const bool back = root < 0 || root == c->me;
  HN(start(c, st));
  auto in_ = [&](size_t i) -> ncclResult_t {  // chunk i from the card into this rank's slot of buffer i % 2
    const size_t o = i * per, n = std::min(per, count - o);
    HG(GPU(MemcpyAsync)(c->slotb(i & 1, c->me), (const char*)in + o * ts, n * ts, GPU(MemcpyDeviceToHost), c->sd));
    HG(GPU(EventRecord)(c->evD[i & 1], c->sd));
    return ncclSuccess;
  };
  if (nch) HN(in_(0));
  for (size_t i = 0; i < nch; i++) {
    const int b = i & 1;
    const size_t o = i * per, n = std::min(per, count - o);
    HN(pre(c, b, back && i >= 2));
    HN(barrier(c));
    if (i + 1 < nch) HN(in_(i + 1));
    const size_t q = (n + c->k - 1) / c->k, lo = std::min(n, (size_t)c->me * q), hi = std::min(n, lo + q);
    if (hi > lo) HN(reduce_slots(c, b, c->res(b) + lo * ts, lo * ts, hi - lo, t, op));
    HN(barrier(c));
    if (back) {
      HG(GPU(MemcpyAsync)((char*)out + o * ts, c->res(b), n * ts, GPU(MemcpyHostToDevice), c->sh));
      HG(GPU(EventRecord)(c->evH[b], c->sh));
    }
  }
  HG(GPU(StreamSynchronize)(c->sh));
  return ncclSuccess;
}
static ncclResult_t AllReduce(const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op, void* c, gpuStream_t st) {
  if (!reducible(t, op)) return unsupported(t, op);
  return guard((Comm*)c, reduce_any(in, out, count, t, op, -1, (Comm*)c, st));
}
static ncclResult_t Reduce(const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op, int root, void* c, gpuStream_t st) {
  if (!reducible(t, op)) return unsupported(t, op);
  if (root < 0 || root >= ((Comm*)c)->k) return fail(ncclInvalidArgument, "the host group: root %d of %d", root, ((Comm*)c)->k);
  return guard((Comm*)c, reduce_any(in, out, count, t, op, root, (Comm*)c, st));
}
static ncclResult_t broadcast_(const void* send, void* recv, size_t count, ncclDataType_t t, int root, void* v, gpuStream_t st) {
  auto* c = (Comm*)v;
  const size_t ts = type_size(t), per = kSlot / ts;
  HN(sync(st));
  for (size_t o = 0; o < count; o += per) {
    const size_t n = std::min(per, count - o);
    if (c->me == root) HN(copy(c->slot(root), (const char*)send + o * ts, n * ts, GPU(MemcpyDeviceToHost), st));
    HN(barrier(c));
    if (c->me != root || send != recv) HN(copy((char*)recv + o * ts, c->slot(root), n * ts, GPU(MemcpyHostToDevice), st));
    HN(barrier(c));
  }
  return ncclSuccess;
}
// all-gather: each rank's chunk into its slot, barrier, every slot of the buffer copied back. The copy from the card of
// chunk i + 1 overwrites the slots chunk i - 1 was copied back from, so each rank's copy back of i - 1 is waited for
// before the barrier of i. (In place, send is recv's block of this rank: read a chunk ahead of where it is written.)
static ncclResult_t Broadcast(const void* send, void* recv, size_t count, ncclDataType_t t, int root, void* v, gpuStream_t st) {
  if (!type_size(t)) return unsupported(t, ncclSum);
  if (root < 0 || root >= ((Comm*)v)->k) return fail(ncclInvalidArgument, "the host group: root %d of %d", root, ((Comm*)v)->k);
  return guard((Comm*)v, broadcast_(send, recv, count, t, root, v, st));
}
static ncclResult_t allgather_(const void* send, void* recv, size_t count, ncclDataType_t t, void* v, gpuStream_t st) {
  auto* c = (Comm*)v;
  const size_t ts = type_size(t), per = kSlot / ts, nch = (count + per - 1) / per;
  HN(start(c, st));
  auto in_ = [&](size_t i) -> ncclResult_t {
    const size_t o = i * per, n = std::min(per, count - o);
    HG(GPU(MemcpyAsync)(c->slotb(i & 1, c->me), (const char*)send + o * ts, n * ts, GPU(MemcpyDeviceToHost), c->sd));
    HG(GPU(EventRecord)(c->evD[i & 1], c->sd));
    return ncclSuccess;
  };
  if (nch) HN(in_(0));
  for (size_t i = 0; i < nch; i++) {
    const int b = i & 1;
    const size_t o = i * per, n = std::min(per, count - o);
    HG(GPU(EventSynchronize)(c->evD[b]));
    if (i >= 1) HG(GPU(EventSynchronize)(c->evH[b ^ 1]));  // chunk i - 1's copies back out of the other buffer
    HN(barrier(c));
    if (i + 1 < nch) HN(in_(i + 1));
    for (int r = 0; r < c->k; r++)
      HG(GPU(MemcpyAsync)((char*)recv + ((size_t)r * count + o) * ts, c->slotb(b, r), n * ts, GPU(MemcpyHostToDevice), c->sh));
    HG(GPU(EventRecord)(c->evH[b], c->sh));
  }
  HG(GPU(StreamSynchronize)(c->sh));
  HN(barrier(c));  // no rank's next call writes a slot another rank is still copying back from
  return ncclSuccess;
}
// reduce-scatter: each rank's k pieces of a chunk into its slot (piece j for rank j), barrier, each rank folds its own
// piece across the slots into its part of the buffer's result area and copies it back. Only this rank reads its part,
// and the slots are overwritten only after the next barrier, which every rank reaches after its fold: one barrier a
// chunk.
static ncclResult_t AllGather(const void* send, void* recv, size_t count, ncclDataType_t t, void* v, gpuStream_t st) {
  if (!type_size(t)) return unsupported(t, ncclSum);
  return guard((Comm*)v, allgather_(send, recv, count, t, v, st));
}
static ncclResult_t reducescatter_(const void* send, void* recv, size_t count, ncclDataType_t t, ncclRedOp_t op, void* v, gpuStream_t st) {
  auto* c = (Comm*)v;
  const size_t ts = type_size(t), per = kSlot / ts / c->k, nch = (count + per - 1) / per;  // a slot: k pieces of `per`
  HN(start(c, st));
  auto in_ = [&](size_t i) -> ncclResult_t {
    const size_t o = i * per, n = std::min(per, count - o);
    for (int j = 0; j < c->k; j++)
      HG(GPU(MemcpyAsync)(c->slotb(i & 1, c->me) + (size_t)j * per * ts, (const char*)send + ((size_t)j * count + o) * ts,
                          n * ts, GPU(MemcpyDeviceToHost), c->sd));
    HG(GPU(EventRecord)(c->evD[i & 1], c->sd));
    return ncclSuccess;
  };
  if (nch) HN(in_(0));
  for (size_t i = 0; i < nch; i++) {
    const int b = i & 1;
    const size_t o = i * per, n = std::min(per, count - o), mine = (size_t)c->me * per * ts;
    HN(pre(c, b, i >= 2));
    HN(barrier(c));
    if (i + 1 < nch) HN(in_(i + 1));
    HN(reduce_slots(c, b, c->res(b) + mine, mine, n, t, op));
    HG(GPU(MemcpyAsync)((char*)recv + o * ts, c->res(b) + mine, n * ts, GPU(MemcpyHostToDevice), c->sh));
    HG(GPU(EventRecord)(c->evH[b], c->sh));
  }
  HG(GPU(StreamSynchronize)(c->sh));
  HN(barrier(c));  // every rank's fold of the last chunks done before anyone's next call writes the slots
  return ncclSuccess;
}

static ncclResult_t ReduceScatter(const void* send, void* recv, size_t count, ncclDataType_t t, ncclRedOp_t op, void* v, gpuStream_t st) {
  if (!reducible(t, op)) return unsupported(t, op);
  return guard((Comm*)v, reducescatter_(send, recv, count, t, op, v, st));
}

// point to point through the mailboxes: every op of a group advances a chunk at a time, round after round, so two
// ranks sending to each other more than a mailbox holds in one group do not wait on each other. Ops to or from the same peer go in
// the order they were listed (the i-th send meets the i-th receive, as in NCCL); a zero-byte op passes one empty chunk.
static ncclResult_t run_p2p(std::vector<std::pair<Comm*, Op>>& ops) {
  const size_t N = ops.size();
  for (auto& o : ops) HN(sync(o.second.st));
  std::vector<size_t> chunk(N, 0), nch(N);
  for (size_t i = 0; i < N; i++) nch[i] = std::max<size_t>(1, (ops[i].second.bytes + kMbox - 1) / kMbox);
  auto blocked = [&](size_t i) {  // an earlier unfinished op with the same peer and direction goes first
    for (size_t j = 0; j < i; j++)
      if (chunk[j] < nch[j] && ops[j].first == ops[i].first && ops[j].second.peer == ops[i].second.peer &&
          ops[j].second.kind == ops[i].second.kind)
        return true;
    return false;
  };
  int spins = 0;
  for (;;) {
    bool left = false, moved = false;
    for (size_t i = 0; i < N; i++) {
      if (chunk[i] == nch[i]) continue;
      left = true;
      if (blocked(i)) continue;
      Comm* c = ops[i].first;
      const Op& o = ops[i].second;
      if (c->ctl->aborted.load(std::memory_order_relaxed)) return ncclRemoteError;
      const size_t off = chunk[i] * kMbox, n = o.bytes ? std::min(kMbox, o.bytes - off) : 0;
      if (o.kind == 1) {
        const int b = c->me * c->k + o.peer;
        if (c->ctl->taken[b].load(std::memory_order_acquire) != c->sent[o.peer]) continue;  // the last chunk not taken yet
        if (n) HN(copy(c->mbox(c->me, o.peer), (const char*)o.s + off, n, GPU(MemcpyDeviceToHost), o.st));  // from the card, a chunk at a time
        c->ctl->len[b] = n;
        c->sent[o.peer]++;
        c->ctl->ready[b].store(c->sent[o.peer], std::memory_order_release);
      } else {
        const int b = o.peer * c->k + c->me;
        if (c->ctl->ready[b].load(std::memory_order_acquire) == c->got[o.peer]) continue;  // nothing new
        const size_t len = c->ctl->len[b];
        if (len) HN(copy((char*)o.r + off, c->mbox(o.peer, c->me), len, GPU(MemcpyHostToDevice), o.st));
        c->got[o.peer]++;
        c->ctl->taken[b].store(c->got[o.peer], std::memory_order_release);
      }
      chunk[i]++;
      moved = true;
    }
    if (!left) break;
    if (!moved) relax(spins);
    else spins = 0;
  }
  // A send's last chunk sits in the mailbox now (a copy): the call returns without waiting for the receiver, so a send
  // of up to a mailbox (4 MiB) completes on its own, as NCCL's small sends do; the next op to the same peer waits for it
  // to be taken.
  return ncclSuccess;
}
static ncclResult_t p2p_guarded(std::vector<std::pair<Comm*, Op>>& ops) {
  const ncclResult_t r = run_p2p(ops);
  if (r != ncclSuccess)
    for (auto& o : ops) guard(o.first, r);
  return r;
}
static ncclResult_t Send(const void* buf, size_t count, ncclDataType_t t, int peer, void* c, gpuStream_t st) {
  if (!type_size(t)) return unsupported(t, ncclSum);
  Op o{1, peer, buf, nullptr, count * type_size(t), st};
  if (g_depth > 0) { g_ops.push_back({(Comm*)c, o}); return ncclSuccess; }
  std::vector<std::pair<Comm*, Op>> one{{(Comm*)c, o}};
  return p2p_guarded(one);
}
static ncclResult_t Recv(void* buf, size_t count, ncclDataType_t t, int peer, void* c, gpuStream_t st) {
  if (!type_size(t)) return unsupported(t, ncclSum);
  Op o{2, peer, nullptr, buf, count * type_size(t), st};
  if (g_depth > 0) { g_ops.push_back({(Comm*)c, o}); return ncclSuccess; }
  std::vector<std::pair<Comm*, Op>> one{{(Comm*)c, o}};
  return p2p_guarded(one);
}
static ncclResult_t GroupStart() { g_depth++; return ncclSuccess; }
static ncclResult_t GroupEnd() {
  if (g_depth > 0 && --g_depth > 0) return ncclSuccess;
  std::vector<std::pair<Comm*, Op>> ops;
  ops.swap(g_ops);
  return ops.empty() ? ncclSuccess : p2p_guarded(ops);
}

#undef HG
#undef HN

}  // namespace hostgroup
