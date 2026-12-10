// hostgroup.h, included by multi.h: a vendor group through system RAM, for the cards of one vendor that have no shared
// library to talk through (two AMD cards whose chips RCCL wasn't built for, as an RX 470 beside an RX 6800 XT; or
// XCCL_GROUP_LIB=host). It answers the few NCCL calls multi.h makes of a vendor's library, with NCCL's signatures, over
// one POSIX shared-memory segment per group: a control page, one slot per rank, one mailbox per ordered pair. Every call
// is synchronous: it waits for the caller's stream, copies through the slots and back, and returns with the result in
// place (slower than a vendor library, no graph capture). A barrier in the control page orders the ranks.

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
  std::vector<char> tmp;
  bool pinned = false;
  std::chrono::steady_clock::time_point until{};  // during CommInitRank only: when waiting for the others gives up
  char* slot(int r) const { return base + kCtl + (size_t)r * kSlot; }
  char* mbox(int i, int j) const { return base + kCtl + (size_t)k * kSlot + (size_t)(i * k + j) * kMbox; }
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
    if (c->until != std::chrono::steady_clock::time_point{} &&
        (std::chrono::steady_clock::now() > c->until || init_cancelled()))  // the start: too late, or a rank died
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
template <class T, int OP> static void fold(Comm* c, T* out, size_t off, size_t n) {
  const T* a = (const T*)(c->slot(0) + off);
  if ((const void*)out != (const void*)a) memcpy(out, a, n * sizeof(T));
  for (int r = 1; r < c->k; r++) {
    const T* x = (const T*)(c->slot(r) + off);
    for (size_t i = 0; i < n; i++) out[i] = h_op<T>(out[i], x[i], OP);
  }
}
template <class T> static void fold_op(Comm* c, T* out, size_t off, size_t n, int op) {
  switch (op) {
    case ncclSum: fold<T, ncclSum>(c, out, off, n); break;
    case ncclProd: fold<T, ncclProd>(c, out, off, n); break;
    case ncclMax: fold<T, ncclMax>(c, out, off, n); break;
    default: fold<T, ncclMin>(c, out, off, n); break;
  }
}
// 16-bit floats: in float, rounded once at the end (blocks of 4096 elements)
template <int OP> static void fold16(Comm* c, uint16_t* out, size_t off, size_t n, bool bf) {
  float acc[4096];
  for (size_t b = 0; b < n; b += 4096) {
    const size_t m = std::min<size_t>(4096, n - b);
    for (int r = 0; r < c->k; r++) {
      const uint16_t* x = (const uint16_t*)(c->slot(r) + off) + b;
      if (r == 0)
        for (size_t i = 0; i < m; i++) acc[i] = bf ? b2f(x[i]) : h2f(x[i]);
      else
        for (size_t i = 0; i < m; i++) acc[i] = h_op<float>(acc[i], bf ? b2f(x[i]) : h2f(x[i]), OP);
    }
    for (size_t i = 0; i < m; i++) out[b + i] = bf ? f2b(acc[i]) : f2h(acc[i]);
  }
}
static ncclResult_t reduce_slots(Comm* c, char* out, size_t off, size_t n, ncclDataType_t t, int op) {
  switch (t) {
    case ncclInt8: fold_op(c, (int8_t*)out, off, n, op); break;
    case ncclUint8: fold_op(c, (uint8_t*)out, off, n, op); break;
    case ncclInt32: fold_op(c, (int32_t*)out, off, n, op); break;
    case ncclUint32: fold_op(c, (uint32_t*)out, off, n, op); break;
    case ncclInt64: fold_op(c, (int64_t*)out, off, n, op); break;
    case ncclUint64: fold_op(c, (uint64_t*)out, off, n, op); break;
    case ncclFloat32: fold_op(c, (float*)out, off, n, op); break;
    case ncclFloat64: fold_op(c, (double*)out, off, n, op); break;
    case ncclFloat16:
    case ncclBfloat16: {
      const bool bf = t == ncclBfloat16;
      auto* o16 = (uint16_t*)out;
      switch (op) {
        case ncclSum: fold16<ncclSum>(c, o16, off, n, bf); break;
        case ncclProd: fold16<ncclProd>(c, o16, off, n, bf); break;
        case ncclMax: fold16<ncclMax>(c, o16, off, n, bf); break;
        default: fold16<ncclMin>(c, o16, off, n, bf); break;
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
  c->bytes = kCtl + (size_t)k * kSlot + (size_t)k * k * kMbox;
  uint64_t nonce;
  memcpy(&nonce, id.internal + 8, 8);
  char nm[64];
  snprintf(nm, sizeof nm, "/xccl-hg-%016llx", (unsigned long long)nonce);
  c->name = nm;
  // every member is alive when this starts (they have all just met through rank 0); one that dies during it would
  // leave the others waiting, so the start gives up after XCCL_TIMEOUT (300 s)
  const uint64_t tmo = std::max<uint64_t>(env_u64("XCCL_TIMEOUT", 300), 1);
  c->until = std::chrono::steady_clock::now() + std::chrono::seconds(std::min<uint64_t>(tmo, 100000000ull));
  auto late = [&] { return std::chrono::steady_clock::now() > c->until || init_cancelled(); };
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
  } else {
    while ((fd = shm_open(nm, O_RDWR, 0600)) < 0 && !late()) usleep(10000);
    if (fd < 0) { delete c; return gone("the group's shared memory never appeared (is /dev/shm shared? containers: --ipc host)"); }
    struct stat st;
    while ((fstat(fd, &st) != 0 || (size_t)st.st_size < c->bytes) && !late()) usleep(10000);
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
  c->tmp.resize(kSlot);
  // the slots pinned for the card's copies (direct DMA instead of staging); without it (a cap on locked memory) they
  // still work, slower
  c->pinned = GPU(HostRegister)(c->slot(0), (size_t)k * kSlot, GPU(HostRegisterDefault)) == GPU(Success);
  if (!c->pinned) (void)GPU(GetLastError)();
  if (barrier(c) != ncclSuccess) {
    if (c->pinned) (void)GPU(HostUnregister)(c->slot(0));
    munmap(p, c->bytes);
    if (me == 0) shm_unlink(nm);
    delete c;
    return gone("not every member arrived");
  }
  c->until = {};
  if (me == 0) shm_unlink(nm);  // every rank has it mapped now; it goes when the last unmaps it
  *out = c;
  return ncclSuccess;
}

static ncclResult_t CommDestroy(void* v) {
  auto* c = (Comm*)v;
  if (!c) return ncclSuccess;
  if (c->pinned) (void)GPU(HostUnregister)(c->slot(0));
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

// all-reduce and reduce (root >= 0: only the root writes the result). Each rank folds its own piece of the chunk
// into slot 0 (no other rank touches that piece of slot 0), then every rank (or the root) copies slot 0 out.
static ncclResult_t reduce_any(const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op, int root,
                               Comm* c, gpuStream_t st) {
  const size_t ts = type_size(t), per = kSlot / ts;
  HN(sync(st));
  for (size_t o = 0; o < count; o += per) {
    const size_t n = std::min(per, count - o);
    HN(copy(c->slot(c->me), (const char*)in + o * ts, n * ts, GPU(MemcpyDeviceToHost), st));
    HN(barrier(c));
    const size_t q = (n + c->k - 1) / c->k, a = std::min(n, (size_t)c->me * q), b = std::min(n, a + q);
    if (b > a) HN(reduce_slots(c, c->slot(0) + a * ts, a * ts, b - a, t, op));
    HN(barrier(c));
    if (root < 0 || root == c->me) HN(copy((char*)out + o * ts, c->slot(0), n * ts, GPU(MemcpyHostToDevice), st));
    HN(barrier(c));
  }
  return ncclSuccess;
}
static ncclResult_t AllReduce(const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op, void* c, gpuStream_t st) {
  return reduce_any(in, out, count, t, op, -1, (Comm*)c, st);
}
static ncclResult_t Reduce(const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op, int root, void* c, gpuStream_t st) {
  return reduce_any(in, out, count, t, op, root, (Comm*)c, st);
}
static ncclResult_t Broadcast(const void* send, void* recv, size_t count, ncclDataType_t t, int root, void* v, gpuStream_t st) {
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
static ncclResult_t AllGather(const void* send, void* recv, size_t count, ncclDataType_t t, void* v, gpuStream_t st) {
  auto* c = (Comm*)v;
  const size_t ts = type_size(t), per = kSlot / ts;
  HN(sync(st));
  std::vector<char> mine(std::min(per, count) * ts);
  for (size_t o = 0; o < count; o += per) {
    const size_t n = std::min(per, count - o);
    HN(copy(c->slot(c->me), (const char*)send + o * ts, n * ts, GPU(MemcpyDeviceToHost), st));
    HN(barrier(c));  // (in place: send is recv's block of this rank; it is read before anything is written)
    for (int r = 0; r < c->k; r++) HN(copy((char*)recv + ((size_t)r * count + o) * ts, c->slot(r), n * ts, GPU(MemcpyHostToDevice), st));
    HN(barrier(c));
  }
  return ncclSuccess;
}
static ncclResult_t ReduceScatter(const void* send, void* recv, size_t count, ncclDataType_t t, ncclRedOp_t op, void* v, gpuStream_t st) {
  auto* c = (Comm*)v;
  const size_t ts = type_size(t), per = kSlot / ts / c->k;  // each slot: k pieces of `per` elements
  HN(sync(st));
  for (size_t o = 0; o < count; o += per) {
    const size_t n = std::min(per, count - o);
    for (int j = 0; j < c->k; j++)
      HN(copy(c->slot(c->me) + (size_t)j * per * ts, (const char*)send + ((size_t)j * count + o) * ts, n * ts, GPU(MemcpyDeviceToHost), st));
    HN(barrier(c));
    HN(reduce_slots(c, c->tmp.data(), (size_t)c->me * per * ts, n, t, op));
    HN(copy((char*)recv + o * ts, c->tmp.data(), n * ts, GPU(MemcpyHostToDevice), st));
    HN(barrier(c));
  }
  return ncclSuccess;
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
static ncclResult_t Send(const void* buf, size_t count, ncclDataType_t t, int peer, void* c, gpuStream_t st) {
  Op o{1, peer, buf, nullptr, count * type_size(t), st};
  if (g_depth > 0) { g_ops.push_back({(Comm*)c, o}); return ncclSuccess; }
  std::vector<std::pair<Comm*, Op>> one{{(Comm*)c, o}};
  return run_p2p(one);
}
static ncclResult_t Recv(void* buf, size_t count, ncclDataType_t t, int peer, void* c, gpuStream_t st) {
  Op o{2, peer, nullptr, buf, count * type_size(t), st};
  if (g_depth > 0) { g_ops.push_back({(Comm*)c, o}); return ncclSuccess; }
  std::vector<std::pair<Comm*, Op>> one{{(Comm*)c, o}};
  return run_p2p(one);
}
static ncclResult_t GroupStart() { g_depth++; return ncclSuccess; }
static ncclResult_t GroupEnd() {
  if (g_depth > 0 && --g_depth > 0) return ncclSuccess;
  std::vector<std::pair<Comm*, Op>> ops;
  ops.swap(g_ops);
  return ops.empty() ? ncclSuccess : run_p2p(ops);
}

#undef HG
#undef HN

}  // namespace hostgroup
