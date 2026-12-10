// multi.h, included by xccl.cpp: a communicator over any number of cards of both vendors, one process per card.
//
// The ranks of one vendor (a "class": 0 the NVIDIA cards, 1 the AMD cards; in the test mode XCCL_ROLE=peer ranks count as
// class 1) form a group through that vendor's own NCCL or RCCL, loaded privately (XCCL_GROUP_LIB; dlopen with
// RTLD_LOCAL | RTLD_DEEPBIND, so its nccl* symbols stay apart from ours). Across the two classes, every pair of ranks
// has one of the bridge's two-rank communicators (the lanes and kernels of the two-rank bridge, unchanged). Each
// collective is composed of the two, in stream order on the caller's stream:
//   all-reduce      the group's all-reduce, the two leaders' (each class's lowest rank) all-reduce, the group's broadcast
//   broadcast       inside the root's class, leader to leader, inside the other class
//   reduce          an all-reduce whose result only the root keeps
//   all-gather      inside each class, the leaders swap their classes' blocks, inside each class again
//   reduce-scatter  an all-reduce of the whole buffer, then each rank's block
//   send / receive  inside a class through the group, across through the pair; in a group call the class's own first,
//                   then the pairs in one order every rank shares (no rank waits for a rank that waits for it)
// Rank 0 hosts the start-up on the bridge's socket: every rank says its class, rank 0 sends the list back and hands
// each group its leader's unique id; the pairs' ids follow from the communicator's. A communicator of two cards of the
// same vendor is a group alone.

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>

#include <condition_variable>
#include <memory>

struct VLib {  // the vendor's own library, for the ranks of one class
  void* h = nullptr;
  std::string path;
  ncclResult_t (*GetUniqueId)(ncclUniqueId*) = nullptr;
  ncclResult_t (*CommInitRank)(void**, int, ncclUniqueId, int) = nullptr;
  ncclResult_t (*CommDestroy)(void*) = nullptr;
  ncclResult_t (*CommAbort)(void*) = nullptr;
  ncclResult_t (*CommGetAsyncError)(void*, ncclResult_t*) = nullptr;
  ncclResult_t (*AllReduce)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, void*, gpuStream_t) = nullptr;
  ncclResult_t (*Broadcast)(const void*, void*, size_t, ncclDataType_t, int, void*, gpuStream_t) = nullptr;
  ncclResult_t (*ReduceScatter)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, void*, gpuStream_t) = nullptr;
  ncclResult_t (*AllGather)(const void*, void*, size_t, ncclDataType_t, void*, gpuStream_t) = nullptr;
  ncclResult_t (*Reduce)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, int, void*, gpuStream_t) = nullptr;
  ncclResult_t (*Send)(const void*, size_t, ncclDataType_t, int, void*, gpuStream_t) = nullptr;
  ncclResult_t (*Recv)(void*, size_t, ncclDataType_t, int, void*, gpuStream_t) = nullptr;
  ncclResult_t (*GroupStart)() = nullptr;
  ncclResult_t (*GroupEnd)() = nullptr;
  const char* (*GetErrorString)(ncclResult_t) = nullptr;
  int ver = 0;  // ncclGetVersion's (NCCL and RCCL alike: major * 10000 + minor * 100 + patch); 0: unknown
};

#include "hostgroup.h"

// The same calls through system RAM (hostgroup.h), for a class whose cards share no vendor library.
static VLib* host_lib() {
  static VLib v = [] {
    VLib h;
    h.h = (void*)1;
    h.path = "system RAM (no shared vendor library)";
    h.GetUniqueId = hostgroup::GetUniqueId;
    h.CommInitRank = hostgroup::CommInitRank;
    h.CommDestroy = hostgroup::CommDestroy;
    h.CommAbort = hostgroup::CommAbort;
    h.CommGetAsyncError = hostgroup::CommGetAsyncError;
    h.AllReduce = hostgroup::AllReduce;
    h.Broadcast = hostgroup::Broadcast;
    h.ReduceScatter = hostgroup::ReduceScatter;
    h.AllGather = hostgroup::AllGather;
    h.Reduce = hostgroup::Reduce;
    h.Send = hostgroup::Send;
    h.Recv = hostgroup::Recv;
    h.GroupStart = hostgroup::GroupStart;
    h.GroupEnd = hostgroup::GroupEnd;
    h.GetErrorString = hostgroup::GetErrorString;
    return h;
  }();
  return &v;
}

// The bridge marks itself, so XCCL_GROUP_LIB pointing at the bridge is caught.
XAPI int xccl_is_bridge() { return 1; }

static int find_torch_lib(dl_phdr_info* i, size_t, void* out) {
  const char* n = i->dlpi_name;
#if XCCL_CUDA
  if (n && strstr(n, "/torch/lib/libtorch_cuda.so")) { *(std::string*)out = n; return 1; }
#else
  if (n && strstr(n, "/torch/lib/libtorch_hip.so")) { *(std::string*)out = n; return 1; }
#endif
  return 0;
}

// Without XCCL_GROUP_LIB: the NCCL that came with PyTorch's CUDA build (site-packages/nvidia/nccl/lib), or the RCCL
// in PyTorch's ROCm build (torch/lib) or ROCm (/opt/rocm/lib).
static std::string default_group_lib() {
  std::string t;
  dl_iterate_phdr(find_torch_lib, &t);
  std::vector<std::string> c;
  if (!t.empty()) {
    const std::string lib = t.substr(0, t.rfind('/')), site = t.substr(0, t.rfind("/torch/lib/"));
#if XCCL_CUDA
    c = {site + "/nvidia/nccl/lib/libnccl.so.2", site + "/nvidia/nccl/lib/libnccl.so"};
#else
    c = {lib + "/librccl.so", lib + "/librccl.so.1"};
#endif
  }
#if XCCL_HIP
  c.push_back("/opt/rocm/lib/librccl.so.1");
#endif
  for (auto& p : c)
    if (access(p.c_str(), R_OK) == 0) return p;
  return "";
}

// Is this file (by device and inode) already loaded in the process? PyTorch loads its own NCCL (CUDA builds:
// site-packages/nvidia/nccl/lib) at import, globally; a dlopen of that path then returns that copy, whose calls to its own
// ncclXxx functions were bound to the first definitions in the process: ours (the bridge is preloaded). So its
// all-reduce ran our code on its own communicator (2026-12-10: three ranks through PyTorch hung at once).
static bool already_loaded(const std::string& path) {
  struct stat a;
  if (stat(path.c_str(), &a) != 0) return false;
  struct Ctx { dev_t d; ino_t i; bool found; } ctx{a.st_dev, a.st_ino, false};
  dl_iterate_phdr([](dl_phdr_info* i, size_t, void* p) -> int {
    auto* c = (Ctx*)p;
    struct stat b;
    if (i->dlpi_name && *i->dlpi_name && stat(i->dlpi_name, &b) == 0 && b.st_dev == c->d && b.st_ino == c->i) {
      c->found = true;
      return 1;
    }
    return 0;
  }, &ctx);
  return ctx.found;
}

// A copy of the file of our own (another inode): loaded with RTLD_DEEPBIND, its calls stay inside it. Kept in
// XCCL_CACHE_DIR (default ~/.cache/vramshare, on disk: /tmp is often memory), named by the source's size and time, made
// once and shared by every process (the page cache holds one copy).
static std::string private_copy(const std::string& src, std::string& err) {
  struct stat a;
  if (stat(src.c_str(), &a) != 0) { err = "stat " + src + ": " + strerror(errno); return ""; }
  std::string dir;
  if (getenv("XCCL_CACHE_DIR") && *getenv("XCCL_CACHE_DIR")) dir = getenv("XCCL_CACHE_DIR");
  else if (getenv("XDG_CACHE_HOME") && *getenv("XDG_CACHE_HOME")) dir = std::string(getenv("XDG_CACHE_HOME")) + "/vramshare";
  else if (getenv("HOME") && *getenv("HOME")) dir = std::string(getenv("HOME")) + "/.cache/vramshare";
  else dir = "/var/tmp/vramshare";
  for (size_t i = 1; i <= dir.size(); i++)
    if (i == dir.size() || dir[i] == '/') mkdir(dir.substr(0, i).c_str(), 0755);
  const std::string base = src.substr(src.rfind('/') + 1);
  char tail[96];
  snprintf(tail, sizeof tail, "-%lld-%lld.so", (long long)a.st_size, (long long)a.st_mtime);
  const std::string dst = dir + "/" + base + tail;
  struct stat b;
  if (stat(dst.c_str(), &b) == 0 && b.st_size == a.st_size) return dst;
  const std::string tmp = dst + ".tmp" + std::to_string(getpid());
  int in = open(src.c_str(), O_RDONLY | O_CLOEXEC), out = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  bool ok = in >= 0 && out >= 0;
  static char buf[1 << 20];
  while (ok) {
    ssize_t n = read(in, buf, sizeof buf);
    if (n == 0) break;
    if (n < 0 || write(out, buf, n) != n) ok = false;
  }
  if (in >= 0) close(in);
  if (out >= 0 && close(out) != 0) ok = false;
  if (!ok || rename(tmp.c_str(), dst.c_str()) != 0) {
    unlink(tmp.c_str());
    err = "copying " + src + " to " + dst + ": " + strerror(errno) + " (set XCCL_CACHE_DIR to a writable folder)";
    return "";
  }
  return dst;
}

static VLib* group_lib(std::string& err) {
  static std::mutex mu;
  static VLib lib;
  static bool tried = false;
  static std::string lerr;
  std::lock_guard<std::mutex> g(mu);
  if (tried) {
    err = lerr;
    return lib.h ? &lib : nullptr;
  }
  tried = true;
  const char* e = getenv("XCCL_GROUP_LIB");
  std::string p = e && *e ? e : default_group_lib();
  if (p.empty()) {
    lerr = err = "the cards of one vendor need that vendor's library: set XCCL_GROUP_LIB (NVIDIA: a libnccl.so.2, such "
                 "as VRAMShare's NCCL fork or PyTorch's nvidia/nccl/lib/libnccl.so.2; AMD: librccl.so.1)";
    return nullptr;
  }
  std::string load = p;
  if (already_loaded(p)) {
    load = private_copy(p, err);
    if (load.empty()) { lerr = err; return nullptr; }
    logf("%s is already loaded in this process (PyTorch loads its own): its private copy %s keeps its calls apart from the bridge's",
         p.c_str(), load.c_str());
  }
  void* h = dlopen(load.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  if (!h) {
    lerr = err = std::string("XCCL_GROUP_LIB: dlopen ") + load + ": " + dlerror();
    return nullptr;
  }
  if (dlsym(h, "xccl_is_bridge")) {
    lerr = err = "XCCL_GROUP_LIB=" + p + " is this bridge, not the vendor's library";
    return nullptr;  // the handle stays: it is the bridge itself, loaded anyway
  }
  VLib v;
  v.h = h;
  v.path = p;
  bool ok = true;
#define VSYM(f)                                              \
  v.f = (decltype(v.f))dlsym(h, "nccl" #f);                  \
  if (!v.f && strcmp(#f, "CommAbort") != 0 && strcmp(#f, "CommGetAsyncError") != 0) { \
    lerr = err = std::string("XCCL_GROUP_LIB=") + p + " has no nccl" #f;              \
    ok = false;                                                                        \
  }
  VSYM(GetUniqueId) VSYM(CommInitRank) VSYM(CommDestroy) VSYM(CommAbort) VSYM(CommGetAsyncError) VSYM(AllReduce)
  VSYM(Broadcast) VSYM(ReduceScatter) VSYM(AllGather) VSYM(Reduce) VSYM(Send) VSYM(Recv) VSYM(GroupStart) VSYM(GroupEnd) VSYM(GetErrorString)
#undef VSYM
  if (!ok) {
    dlclose(h);
    return nullptr;
  }
  if (auto gv = (ncclResult_t(*)(int*))dlsym(h, "ncclGetVersion")) (void)gv(&v.ver);
  lib = v;
  if (dbg()) logf("cards of one vendor can go through %s (version %d)", p.c_str(), v.ver);
  return &lib;
}

struct Multi {
  int n = 0, me = 0, myCls = 0;
  std::vector<int> cls;          // per global rank: its class
  std::vector<int> mem[2];       // each class's global ranks, ascending
  std::vector<int> grank;        // per global rank: its index in its class
  VLib* lib = nullptr;
  char gmode[2] = {'v', 'v'};     // each class: 'v' its vendor's library, 'h' system RAM (hostgroup.h)
  void* vcomm = nullptr;         // this rank's class group (null when the class has one rank)
  std::vector<ncclComm*> pair;   // per global rank: the two-rank communicator with it (the other class), else null
  std::vector<int> socks;        // rank 0: one per rank (-1 for itself); the others: [0], to rank 0
  void* scratch = nullptr;
  size_t scratchBytes = 0;
  // the pipelined all-reduce (m_allreduce_pipe): the group's calls on sv, the leaders' pair on sp, events between
  gpuStream_t sv = nullptr, sp = nullptr;
  std::vector<GPU(Event_t)> ev;
  uint64_t pipeB = 8192 << 10, chunkB = 4096 << 10;  // rank 0's XCCL_MULTI_PIPE_KB / _CHUNK_KB: every rank must cut alike
  std::atomic<bool> aborted{false};  // ncclCommAbort ran: its parts are stopped, the struct stays (another thread may be in a call)
  std::atomic<bool> ran{false};      // a call was made (an abort before any, as a failed start, frees everything)
  // A rank that exits without its goodbye (a crash, an OOM kill) closes its socket: the watcher aborts the group (so its
  // waiting calls return) and every later call fails at once; rank 0 then closes its sockets, so every rank hears it.
  std::thread watcher;
  int wakeFd = -1;
  std::atomic<bool> rankGone{false};
  // The watcher runs from the start-up on (before the groups and pairs connect): a rank that dies then cancels this
  // rank's start-up waits through initWake (xccl.cpp's t_initWake) instead of leaving them to XCCL_INIT_TIMEOUT.
  int initWake = -1;
  std::atomic<bool> started{false};
  int leader(int k) const { return mem[k].empty() ? -1 : mem[k][0]; }
  int other() const { return 1 - myCls; }
  bool hasOther() const { return !mem[1 - myCls].empty(); }
  bool isLeader() const { return leader(myCls) == me; }
};

static int slice_class(Multi* m);

#define MCHK(x)                              \
  do {                                       \
    ncclResult_t r_ = (x);                   \
    if (r_ != ncclSuccess) return r_;        \
  } while (0)

static ncclResult_t vchk(Multi* m, ncclResult_t r, const char* what) {
  if (r == ncclSuccess) return r;
  return fail(r, "%s through %s: %s", what, m->lib->path.c_str(), m->lib->GetErrorString ? m->lib->GetErrorString(r) : "?");
}

static uint64_t mix64(uint64_t x) {  // splitmix64
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
static uint64_t pair_nonce(uint64_t nonce, int a, int b) { return mix64(nonce ^ mix64(((uint64_t)a << 32) | (uint64_t)b)); }

static int my_class(const char*& vendor) {
  const bool peerRole = XCCL_HIP || (getenv("XCCL_ROLE") && strcmp(getenv("XCCL_ROLE"), "peer") == 0);
  vendor = XCCL_HIP ? GPU_VENDOR : peerRole ? "nvidia-peer" : GPU_VENDOR;
  return strcmp(vendor, "nvidia") == 0 ? 0 : 1;
}

static void multi_release(ncclComm* c, bool abort) {
  Multi* m = c->multi;
  if (!m) return;
  if (dbg()) logf("N-rank communicator %s (rank %d of %d)", abort ? "aborted" : "destroyed", m->me, m->n);
  if (m->watcher.joinable()) {  // a goodbye to every socket (not on an abort: the others should stop too), then the watcher stops
    if (!abort)
      for (int s : m->socks)
        if (s >= 0) msg_send(s, -1, "MBYE");
    uint64_t one = 1;
    if (write(m->wakeFd, &one, sizeof one) != sizeof one) {}
    if (m->watcher.get_id() != std::this_thread::get_id()) m->watcher.join();
    else m->watcher.detach();
  }
  if (!m->aborted.exchange(true)) {  // stop the parts once: the pairs (they keep their own memory if they ran), the group
    for (auto* p : m->pair)
      if (p) comm_free(p, abort);
    if (m->vcomm) {
      if (abort && m->lib->CommAbort) {
        m->lib->CommAbort(m->vcomm);
        if (m->lib == host_lib() && !m->ran) m->lib->CommDestroy(m->vcomm);  // (the host group's abort only flags; no call
                                                                              // can be running when none ever ran)
      } else {
        m->lib->CommDestroy(m->vcomm);
      }
    }
  }
  if (abort && m->ran) return;  // the rest stays: another thread may still be in a call (every call fails from now on)
  m->pair.clear();
  m->vcomm = nullptr;
  if (m->scratch) (void)GPU(Free)(m->scratch);
  for (auto e : m->ev) (void)GPU(EventDestroy)(e);
  if (m->sv) (void)GPU(StreamDestroy)(m->sv);
  if (m->sp) (void)GPU(StreamDestroy)(m->sp);
  for (int s : m->socks)
    if (s >= 0) close(s);
  if (m->wakeFd >= 0) close(m->wakeFd);
  if (m->initWake >= 0) close(m->initWake);
  delete m;
  c->multi = nullptr;
}

static std::string hex_of(const void* p, size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; i++) {
    s += d[((const unsigned char*)p)[i] >> 4];
    s += d[((const unsigned char*)p)[i] & 15];
  }
  return s;
}
static bool bytes_of(const char* h, void* p, size_t n) {
  for (size_t i = 0; i < n; i++) {
    unsigned v;
    if (sscanf(h + 2 * i, "%2x", &v) != 1) return false;
    ((unsigned char*)p)[i] = (unsigned char)v;
  }
  return true;
}
// a vendor's unique id (128 bytes) in two messages of 64 bytes as hex (a message holds 255 characters)
static bool send_vid(int s, int k, const ncclUniqueId& id) {
  return msg_send(s, -1, "MGID %d 0 %s", k, hex_of(id.internal, 64).c_str()) &&
         msg_send(s, -1, "MGID %d 1 %s", k, hex_of(id.internal + 64, 64).c_str());
}
static bool recv_vid(int s, int k, ncclUniqueId& id) {
  for (int part = 0; part < 2; part++) {
    std::string m;
    int kk = -1, pp = -1, off = 0;
    if (!msg_recv(s, m) || sscanf(m.c_str(), "MGID %d %d %n", &kk, &pp, &off) < 2 || kk != k || pp != part ||
        m.size() < (size_t)off + 128 || !bytes_of(m.c_str() + off, id.internal + 64 * part, 64))
      return false;
  }
  return true;
}

// After every rank knows every rank's class (m->cls): the class groups, then the pairs.
static ncclResult_t multi_connect(ncclComm* c, Multi* m, uint64_t nonce) {
  for (int r = 0; r < m->n; r++) m->mem[m->cls[r]].push_back(r);
  m->grank.assign(m->n, 0);
  for (int k = 0; k < 2; k++)
    for (size_t i = 0; i < m->mem[k].size(); i++) m->grank[m->mem[k][i]] = (int)i;
  m->myCls = m->cls[m->me];
  // Which library each class of two or more cards uses: its vendor's when every one of its cards can load it, the same
  // version on every card (different versions don't talk to each other), else system RAM (hostgroup.h). Each card of
  // such a class tells rank 0 what it has; rank 0 decides for all and says why.
  const bool needLib = m->mem[m->myCls].size() >= 2;
  std::string err, why;
  int avail = 0, ver = 0;
  char arch[32] = "?";
  if (needLib) {
#if XCCL_HIP
    hipDeviceProp_t prop;
    if (GPU(GetDeviceProperties)(&prop, c->dev) == GPU(Success)) snprintf(arch, sizeof arch, "%.*s", (int)strcspn(prop.gcnArchName, ":"), prop.gcnArchName);
#else
    int ma = 0, mi = 0;
    if (GPU(DeviceGetAttribute)(&ma, cudaDevAttrComputeCapabilityMajor, c->dev) == GPU(Success) &&
        GPU(DeviceGetAttribute)(&mi, cudaDevAttrComputeCapabilityMinor, c->dev) == GPU(Success))
      snprintf(arch, sizeof arch, "sm_%d%d", ma, mi);
#endif
    const char* e = getenv("XCCL_GROUP_LIB");
    if (e && strcmp(e, "host") == 0) why = "XCCL_GROUP_LIB=host";
#if XCCL_HIP
    else if (!(e && *e) && strncmp(arch, "gfx8", 4) == 0)  // RCCL has no RX 400/500 build (a gfx803 image's carries no GPU code)
      why = "RCCL has no build for RX 400/500 cards (gfx8)";
#endif
    else if (VLib* l = group_lib(err)) { avail = 1; ver = l->ver; }
    else why = err;
    if (!avail && !(e && strcmp(e, "host") == 0))  // (asked for: rank 0's line says it)
      logf("this card (%s) can't use its vendor's library for the cards of its vendor: %s", arch, why.c_str());
  }
  auto vtxt = [](int v) { char b[24]; snprintf(b, sizeof b, "%d.%d.%d", v / 10000, v / 100 % 100, v % 100); return std::string(b); };
  char mode[3] = "vv";
  if (m->me == 0) {
    for (int k = 0; k < 2; k++) {
      if (m->mem[k].size() < 2) continue;
      bool ok = true, same = true, asked = false;
      int v0 = -1;
      std::string list;
      for (int r : m->mem[k]) {
        int a = avail ? 1 : why == "XCCL_GROUP_LIB=host" ? 2 : 0, v = ver;  // 1 the card can use the library, 0 it can't, 2 XCCL_GROUP_LIB=host
        std::string ar = arch;
        if (r != 0) {
          std::string h;
          int kk = -1, off = 0;
          if (!msg_recv(m->socks[r], h) || sscanf(h.c_str(), "MGL %d %d %d %n", &kk, &a, &v, &off) != 3 || kk != k)
            return fail(ncclSystemError, "start-up: rank %d gone or a bad message ('%s')", r, h.c_str());
          ar = h.substr(off);
        }
        ok &= a == 1;
        asked |= a == 2;
        if (a == 1) { if (v0 < 0) v0 = v; else same &= v == v0; }
        list += (list.empty() ? "" : ", ") + std::string("rank ") + std::to_string(r) + " " + ar + " " +
                (a == 1 ? vtxt(v) : a == 2 ? "asked for system RAM" : "none");
      }
      mode[k] = ok && same ? 'v' : 'h';
      if (mode[k] == 'h' && asked)
        logf("the %zu %s cards talk among themselves through system RAM, as XCCL_GROUP_LIB=host asks (slower than a "
             "vendor library, no graph capture): %s", m->mem[k].size(), k ? "AMD" : "NVIDIA", list.c_str());
      else if (mode[k] == 'h')
        logf("the %zu %s cards talk among themselves through system RAM (slower than a vendor library, no graph "
             "capture): %s (%s). For the faster path every one of them needs the same library: XCCL_GROUP_LIB%s",
             m->mem[k].size(), k ? "AMD" : "NVIDIA", !ok ? "not every card can use its vendor's library" : "their libraries' versions differ",
             list.c_str(), k ? " (run-group.sh: AMD_GROUP_LIB)" : "");
    }
    for (int r = 1; r < m->n; r++)
      if (!msg_send(m->socks[r], -1, "MGMODE %c%c", mode[0], mode[1])) return fail(ncclSystemError, "start-up: rank %d gone", r);
  } else {
    const int code = avail ? 1 : why == "XCCL_GROUP_LIB=host" ? 2 : 0;
    if (needLib && !msg_send(m->socks[0], -1, "MGL %d %d %d %s", m->myCls, code, ver, arch)) return fail(ncclSystemError, "start-up: rank 0 gone");
    std::string h;
    if (!msg_recv(m->socks[0], h) || sscanf(h.c_str(), "MGMODE %2s", mode) != 1) return fail(ncclSystemError, "start-up: no group mode from rank 0");
  }
  m->gmode[0] = mode[0];
  m->gmode[1] = mode[1];
  m->wakeFd = eventfd(0, EFD_CLOEXEC);
  m->initWake = eventfd(0, EFD_CLOEXEC);
  try {
  m->watcher = std::thread([m, c] {
    // Only a closed socket wakes it (the sockets also carry ncclCommSplit's messages, which it must not read); then a
    // peek: the goodbye still unread means a clean end, nothing means the process is gone.
    std::vector<pollfd> f;
    for (int s : m->socks)
      if (s >= 0) f.push_back({s, POLLRDHUP, 0});
    f.push_back({m->wakeFd, POLLIN, 0});
    for (;;) {
      if (poll(f.data(), f.size(), -1) < 0) { if (errno == EINTR) continue; return; }
      if (f.back().revents) return;  // our own destroy
      for (size_t i = 0; i + 1 < f.size(); i++) {
        if (!f[i].revents) continue;
        char buf[256] = {};
        ssize_t n = recv(f[i].fd, buf, sizeof buf - 1, MSG_PEEK | MSG_DONTWAIT);
        f[i].fd = -1;  // done with this one either way
        if (n > 0 && strncmp(buf, "MBYE", 4) == 0) continue;  // a clean end
        // the other side is gone without its goodbye
        m->rankGone = true;
        if (!m->started) {  // still starting: cancel this rank's start-up waits (the start fails and frees what it made)
          logf("a rank of this %d-rank communicator exited during its start: the start stops", m->n);
          uint64_t one = 1;
          if (write(m->initWake, &one, sizeof one) != sizeof one) {}
        } else {
          m->aborted = true;
          logf("a rank of this %d-rank communicator exited without destroying it: its calls stop, every later call fails", m->n);
          if (m->vcomm && m->lib->CommAbort) m->lib->CommAbort(m->vcomm);
          for (auto* p : m->pair)
            if (p && p->abortHost) __atomic_store_n(p->abortHost, 1, __ATOMIC_RELEASE);
        }
        if (m->me == 0)
          for (int s : m->socks)
            if (s >= 0) shutdown(s, SHUT_RDWR);  // every rank hears it
        return;
      }
    }
  });
  } catch (const std::exception& ex) {
    return fail(ncclSystemError, "start-up: no watcher thread (%s)", ex.what());
  }
  // from here until the pairs are up, a rank's death cancels this thread's waits (xccl.cpp's t_initWake)
  struct InitWakeScope {
    int prev;
    explicit InitWakeScope(int fd) : prev(t_initWake) { t_initWake = fd; }
    ~InitWakeScope() { t_initWake = prev; }
  } initWakeScope(m->initWake);
  if (needLib) {
    m->lib = mode[m->myCls] == 'h' ? host_lib() : group_lib(err);
    if (!m->lib) return fail(ncclSystemError, "%s", err.c_str());
    if (mode[m->myCls] == 'v' && m->isLeader()) logf("the cards of this vendor talk among themselves through %s (%s)", m->lib->path.c_str(), vtxt(m->lib->ver).c_str());
  }
  // the groups' unique ids: each leader makes its group's; rank 0 (always its own class's leader) passes on the other's
  ncclUniqueId vid[2];
  if (m->me == 0) {
    for (int k = 0; k < 2; k++) {
      if (m->mem[k].size() < 2) continue;
      const int L = m->leader(k);
      if (L == 0) {
        MCHK(vchk(m, m->lib->GetUniqueId(&vid[k]), "ncclGetUniqueId"));
      } else if (!recv_vid(m->socks[L], k, vid[k])) {
        return fail(ncclSystemError, "start-up: no unique id from rank %d (class %d's leader)", L, k);
      }
      for (int r : m->mem[k])
        if (r != 0 && r != L && !send_vid(m->socks[r], k, vid[k])) return fail(ncclSystemError, "start-up: rank %d gone", r);
    }
  } else if (needLib) {
    const int k = m->myCls;
    if (m->isLeader()) {
      MCHK(vchk(m, m->lib->GetUniqueId(&vid[k]), "ncclGetUniqueId"));
      if (!send_vid(m->socks[0], k, vid[k])) return fail(ncclSystemError, "start-up: rank 0 gone");
    } else if (!recv_vid(m->socks[0], k, vid[k])) {
      return fail(ncclSystemError, "start-up: no unique id for class %d from rank 0", k);
    }
  }
  if (needLib && getenv("XCCL_TEST_DIE_AT_GROUP")) _exit(9);  // test: a rank that dies as its group starts
  if (needLib && mode[m->myCls] == 'h') {  // the host group's start watches t_initWake itself
    MCHK(vchk(m, m->lib->CommInitRank(&m->vcomm, (int)m->mem[m->myCls].size(), vid[m->myCls], m->grank[m->me]),
              "the group's ncclCommInitRank"));
  } else if (needLib) {
    // The vendor's start can't be interrupted: when a rank dies during it, NCCL's bootstrap root waits for it forever
    // (2026-12-10: rank 0 still waiting after 300 s; rank 1 gave up after 61 s). So it runs on a thread of its own,
    // and this thread waits for it or for a rank's death (t_initWake): then the start fails at once and the vendor's
    // start is left behind (the process ends on that error anyway; a communicator it makes later is not used).
    struct Job { std::mutex mu; std::condition_variable cv; bool done = false; ncclResult_t r = ncclInternalError; void* comm = nullptr; };
    auto job = std::make_shared<Job>();
    VLib* lib = m->lib;
    const int k = (int)m->mem[m->myCls].size(), gr = m->grank[m->me], dev = c->dev;
    const ncclUniqueId id = vid[m->myCls];
    try {
    std::thread([job, lib, k, gr, dev, id] {
      RelaxedCapture relaxed;     // (capture mode is per thread: another thread's graph capture must not see this start)
      (void)GPU(SetDevice)(dev);  // NCCL works on the calling thread's device
      void* comm = nullptr;
      const ncclResult_t r = lib->CommInitRank(&comm, k, id, gr);
      std::lock_guard<std::mutex> g(job->mu);
      job->r = r;
      job->comm = comm;
      job->done = true;
      job->cv.notify_all();
    }).detach();
    } catch (const std::exception& ex) {
      return fail(ncclSystemError, "the group's start: no thread for it (%s)", ex.what());
    }
    std::unique_lock<std::mutex> lk(job->mu);
    while (!job->cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return job->done; })) {
      if (init_cancelled())
        return fail(ncclRemoteError, "a rank exited while the %s cards' group started: the start stops (the vendor "
                                     "library's own start is left behind)", m->myCls ? "AMD" : "NVIDIA");
      if (past(t_deadline))
        return fail(ncclSystemError, "the %s cards' group did not start within XCCL_INIT_TIMEOUT", m->myCls ? "AMD" : "NVIDIA");
    }
    m->vcomm = job->comm;
    MCHK(vchk(m, job->r, "the group's ncclCommInitRank"));
  }
  // the pairs, every rank in the same order: (a, b) ascending
  m->pair.assign(m->n, nullptr);
  for (int a = 0; a < m->n; a++)
    for (int b = a + 1; b < m->n; b++) {
      if (m->cls[a] == m->cls[b] || (m->me != a && m->me != b)) continue;
      IdBody body;
      memcpy(body.magic, "XCCL0001", 8);
      body.nonce = pair_nonce(nonce, a, b);
      ncclUniqueId id;
      memset(&id, 0, sizeof id);
      memcpy(id.internal, &body, sizeof body);
      const int peer = m->me == a ? b : a;
      ncclComm_t pc = nullptr;
      MCHK(comm_init(&pc, 2, id, m->me == a ? 0 : 1));
      m->pair[peer] = pc;
    }
  m->started = true;
  if (m->rankGone) {  // a death the watcher saw just before `started`: everything now up stops, every call fails
    m->aborted = true;
    if (m->vcomm && m->lib->CommAbort) m->lib->CommAbort(m->vcomm);
    for (auto* p : m->pair)
      if (p && p->abortHost) __atomic_store_n(p->abortHost, 1, __ATOMIC_RELEASE);
  }
  (void)c;
  if (dbg() || m->me == 0) {
    std::string s;
    for (int r = 0; r < m->n; r++) s += m->cls[r] ? "A" : "N";
    logf("communicator of %d ranks (%s: N an NVIDIA card, A an AMD card or a test-mode peer): %zu + %zu, %s",
         m->n, s.c_str(), m->mem[0].size(), m->mem[1].size(),
         m->mem[0].empty() || m->mem[1].empty() ? "one vendor" : "the leaders' pair links the two vendors");
  }
  return ncclSuccess;
}

// 1: a class of this communicator talks through system RAM (hostgroup.h), so its calls can't be captured in a graph on
// any rank (the tests skip their graph checks then)
XAPI int xccl_host_group(ncclComm_t c) {
  return c && c->multi && ((c->multi->mem[0].size() >= 2 && c->multi->gmode[0] == 'h') ||
                           (c->multi->mem[1].size() >= 2 && c->multi->gmode[1] == 'h')) ? 1 : 0;
}

// Three or more ranks: the start-up through rank 0.
static ncclResult_t multi_init(ncclComm_t* out, int nranks, const IdBody& body, int rank) {
  if (rank < 0 || rank >= nranks) return fail(ncclInvalidArgument, "rank %d of %d", rank, nranks);
  RelaxedCapture relaxed;
  sweep_aborted();
  auto* c = new ncclComm();
  c->rank = rank;
  c->nranks = nranks;
  c->nonce = body.nonce;
  auto* m = new Multi();
  c->multi = m;
  m->n = nranks;
  m->me = rank;
  auto bad = [&](ncclResult_t r) { multi_release(c, true); delete c; return r; };
  if (GPU(GetDevice)(&c->dev) != GPU(Success)) return bad(fail(ncclUnhandledCudaError, "no device"));
  const uint64_t initS = std::min<uint64_t>(env_u64("XCCL_INIT_TIMEOUT", 1800), 100000000ull);
  t_deadline = initS ? std::chrono::steady_clock::now() + std::chrono::seconds(initS) : Deadline{};
  struct Clear { ~Clear() { t_deadline = Deadline{}; } } clear;
  char name[64];
  snprintf(name, sizeof name, "xccl-%016llx", (unsigned long long)body.nonce);
  const char* vendor = nullptr;
  const int mine = my_class(vendor);
  m->cls.assign(nranks, -1);
  m->cls[rank] = mine;
  const std::string bus = my_pci_bus(c->dev);
  if (rank == 0) {
    m->socks.assign(nranks, -1);
    int l = sock_listen(name);
    if (l < 0) return bad(fail(ncclSystemError, "listen on @%s: %s", name, strerror(errno)));
    for (int got = 1; got < nranks;) {
      if (!wait_readable(l, t_deadline)) { close(l); return bad(fail(ncclSystemError, "start-up: %d of %d ranks came", got, nranks)); }
      int s = accept4(l, nullptr, nullptr, SOCK_CLOEXEC);
      if (s < 0) continue;
      std::string h;
      int r = -1, k = -1;
      if (!msg_recv(s, h) || sscanf(h.c_str(), "MHELLO %d %d", &r, &k) != 2 || r <= 0 || r >= nranks || m->socks[r] >= 0 || k < 0 || k > 1) {
        close(s);
        close(l);
        return bad(fail(ncclInternalError, "start-up: bad hello '%s' (the same bridge on every rank?)", h.c_str()));
      }
      m->socks[r] = s;
      m->cls[r] = k;
      got++;
    }
    close(l);
    std::string list;
    for (int r = 0; r < nranks; r++) list += (char)('0' + m->cls[r]);
    m->pipeB = env_u64("XCCL_MULTI_PIPE_KB", 8192) << 10;
    m->chunkB = std::max<uint64_t>(env_u64("XCCL_MULTI_CHUNK_KB", 4096), 64) << 10;
    for (int r = 1; r < nranks; r++)
      if (!msg_send(m->socks[r], -1, "MROSTER %d %s %llu %llu", nranks, list.c_str(), (unsigned long long)m->pipeB,
                    (unsigned long long)m->chunkB))
        return bad(fail(ncclSystemError, "start-up: rank %d gone", r));
  } else {
    int s = sock_connect(name, t_deadline);
    if (s < 0) return bad(fail(ncclSystemError, "start-up: connecting to rank 0 (@%s): %s", name, strerror(errno)));
    m->socks.assign(1, s);
    if (!msg_send(s, -1, "MHELLO %d %d %s %s", rank, mine, vendor, bus.c_str())) return bad(fail(ncclSystemError, "start-up: rank 0 gone"));
    std::string h;
    int n = 0;
    char list[512] = "";
    unsigned long long pb = 0, cb = 0;
    if (!msg_recv(s, h) || sscanf(h.c_str(), "MROSTER %d %511s %llu %llu", &n, list, &pb, &cb) != 4 || n != nranks ||
        (int)strlen(list) != nranks)
      return bad(fail(ncclInternalError, "start-up: bad roster '%s' (the same bridge on every rank?)", h.c_str()));
    m->pipeB = pb;
    m->chunkB = cb;
    for (int r = 0; r < nranks; r++) m->cls[r] = list[r] - '0';
  }
  ncclResult_t r = multi_connect(c, m, body.nonce);
  if (r != ncclSuccess) return bad(r);
  *out = c;
  return ncclSuccess;
}

// Two ranks of the same vendor (comm_setup found it in the hello): a group alone, over the socket comm_setup opened.
static ncclResult_t multi_same_vendor(ncclComm* c, ncclComm_t* out, int rank, const char* vendor) {
  auto* m = new Multi();
  c->multi = m;
  m->n = 2;
  m->me = rank;
  const char* v = nullptr;
  const int k = my_class(v);
  (void)vendor;
  m->cls.assign(2, k);
  m->socks = rank == 0 ? std::vector<int>{-1, c->sock} : std::vector<int>{c->sock};
  c->sock = -1;
  ncclResult_t r = multi_connect(c, m, c->nonce);
  if (r != ncclSuccess) return r;  // comm_init frees c (and with it m)
  *out = c;
  return ncclSuccess;
}

// ---- the calls

static bool float_type(ncclDataType_t t) { return t == ncclFloat16 || t == ncclFloat32 || t == ncclFloat64 || t == ncclBfloat16; }

static ncclResult_t m_scale(void* dst, const void* src, size_t n, double s, ncclDataType_t t, gpuStream_t st) {
  switch (t) {
    case ncclFloat16: return scale_copy<__half>(dst, src, n, s, st);
    case ncclBfloat16: return scale_copy<bf16>(dst, src, n, s, st);
    case ncclFloat32: return scale_copy<float>(dst, src, n, s, st);
    case ncclFloat64: return scale_copy<double>(dst, src, n, s, st);
    default: return fail(ncclInvalidArgument, "scaling data type %d", t);
  }
}

static ncclResult_t m_copy(void* dst, const void* src, size_t bytes, gpuStream_t st) {
  if (dst != src && bytes) GCHECK(GPU(MemcpyAsync)(dst, src, bytes, GPU(MemcpyDeviceToDevice), st));
  return ncclSuccess;
}

static ncclResult_t m_scratch(Multi* m, size_t bytes, gpuStream_t st) {
  if (bytes <= m->scratchBytes) return ncclSuccess;
  if (capture_of(st)) return fail(ncclInvalidUsage, "a %zu-byte reduce-scatter or reduce inside a graph capture needs a buffer made outside it first (run the call once before capturing)", bytes);
  if (m->scratch) {
    GCHECK(GPU(StreamSynchronize)(st));
    (void)GPU(Free)(m->scratch);
    m->scratch = nullptr;
    m->scratchBytes = 0;
  }
  GCHECK(GPU(Malloc)(&m->scratch, bytes));
  m->scratchBytes = bytes;
  return ncclSuccess;
}

// The op as the composed sum sees it: avg = sum, then times 1/n; a premul sum = the input scaled first, then a sum.
static ncclResult_t m_op(Multi* m, const void*& in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t& op,
                         double& post, gpuStream_t st) {
  post = 1;
  if (op == ncclAvg) {
    if (!float_type(t)) return fail(ncclInvalidArgument, "an average over %d ranks of integers (not supported yet)", m->n);
    op = ncclSum;
    post = 1.0 / m->n;
  } else if (op >= ncclNumOps) {
    double s = 1;
    {
      std::lock_guard<std::mutex> g(g_opMu);
      size_t i = op - ncclNumOps;
      if (i >= g_premul.size() || !g_premul[i].used) return fail(ncclInvalidArgument, "unknown reduction op %d", op);
      s = g_premul[i].scale;
      if (g_premul[i].devScalar) {
        if (capture_of(st)) return fail(ncclInvalidUsage, "a device-resident premul scalar inside a graph capture (not supported yet)");
        unsigned char raw[8] = {};
        GCHECK(GPU(MemcpyAsync)(raw, g_premul[i].devScalar, type_size(g_premul[i].type), GPU(MemcpyDeviceToHost), st));
        GCHECK(GPU(StreamSynchronize)(st));
        switch (g_premul[i].type) {
          case ncclFloat32: { float f; memcpy(&f, raw, 4); s = f; break; }
          case ncclFloat64: memcpy(&s, raw, 8); break;
          case ncclFloat16: { __half h; memcpy(&h, raw, 2); s = __half2float(h); break; }
          case ncclBfloat16: { uint32_t u = (uint32_t)(raw[0] | raw[1] << 8) << 16; float f; memcpy(&f, &u, 4); s = f; break; }
          default: return fail(ncclInvalidArgument, "premul scalar type %d", g_premul[i].type);
        }
      }
    }
    if (!float_type(t)) return fail(ncclInvalidArgument, "a premul sum over integers across %d ranks (not supported yet)", m->n);
    MCHK(m_scale(out, in, count, s, t, st));
    in = out;
    op = ncclSum;
  }
  return ncclSuccess;
}

static ncclResult_t m_allreduce_core(Multi* m, const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op,
                                     gpuStream_t st) {
  if (dbg()) logf("all-reduce of %d ranks: %zu x type %d op %d%s%s", m->n, count, t, op, m->vcomm ? ", the group's" : "",
                  m->hasOther() && m->isLeader() ? ", the leaders' pair" : "");
  if (m->vcomm) MCHK(vchk(m, m->lib->AllReduce(in, out, count, t, op, m->vcomm, st), "the group's all-reduce"));
  else MCHK(m_copy(out, in, count * type_size(t), st));
  if (!m->hasOther()) return ncclSuccess;
  if (m->isLeader()) {
    Xfer x;
    x.outSrc = out; x.outCount = count; x.inDst = out; x.inLocal = out; x.inCount = count; x.type = t; x.op = op;
    MCHK(launch(m->pair[m->leader(m->other())], x, st));
  }
  if (m->vcomm)
    MCHK(vchk(m, m->lib->Broadcast(out, out, count, t, m->grank[m->leader(m->myCls)], m->vcomm, st), "the group's broadcast"));
  return ncclSuccess;
}

// A large all-reduce in chunks, its three steps overlapped: while the leaders' pair moves chunk i, the group reduces
// chunk i+1 and broadcasts chunk i-1. The group's calls go on stream sv in one order on every rank (NCCL needs the same
// order everywhere): AR 0, AR 1, BC 0, AR 2, BC 1, ..., BC K-1; on the leader each BC waits for its chunk's pair call
// (stream sp). Both streams fork from the caller's stream and join it again, so graph capture follows them.
// XCCL_MULTI_CHUNK_KB (default 4096) per chunk; from XCCL_MULTI_PIPE_KB (default 8192) up; 0: never. Rank 0's values,
// sent with the roster: a rank that cut differently would call the group in another order and wait for ever.
static ncclResult_t m_allreduce_pipe(Multi* m, const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op,
                                     gpuStream_t st) {
  const size_t ts = type_size(t);
  const size_t ce = std::max<size_t>(m->chunkB / ts / 256 * 256, 256);
  const size_t K = (count + ce - 1) / ce;
  if (!m->sv) {
    GCHECK(GPU(StreamCreateWithFlags)(&m->sv, GPU(StreamNonBlocking)));
    GCHECK(GPU(StreamCreateWithFlags)(&m->sp, GPU(StreamNonBlocking)));
  }
  while (m->ev.size() < 2 * K + 3) {
    GPU(Event_t) e;
    GCHECK(GPU(EventCreateWithFlags)(&e, GPU(EventDisableTiming)));
    m->ev.push_back(e);
  }
  GPU(Event_t) fork = m->ev[0], joinV = m->ev[1], joinP = m->ev[2];
  auto evA = [&](size_t i) { return m->ev[3 + 2 * i]; };
  auto evP = [&](size_t i) { return m->ev[4 + 2 * i]; };
  const bool pairs = m->hasOther() && m->isLeader(), group = m->vcomm != nullptr, bcast = group && m->hasOther();
  const int lead = m->grank[m->leader(m->myCls)];
  GCHECK(GPU(EventRecord)(fork, st));
  GCHECK(GPU(StreamWaitEvent)(m->sv, fork, 0));
  GCHECK(GPU(StreamWaitEvent)(m->sp, fork, 0));
  auto ci = [&](size_t i, size_t& n) { n = std::min(ce, count - i * ce); return i * ce * ts; };
  auto bc = [&](size_t i) -> ncclResult_t {
    size_t n;
    const size_t o = ci(i, n);
    if (pairs) GCHECK(GPU(StreamWaitEvent)(m->sv, evP(i), 0));
    return vchk(m, m->lib->Broadcast((char*)out + o, (char*)out + o, n, t, lead, m->vcomm, m->sv), "the group's broadcast");
  };
  for (size_t i = 0; i < K; i++) {
    size_t n;
    const size_t o = ci(i, n);
    if (group) MCHK(vchk(m, m->lib->AllReduce((const char*)in + o, (char*)out + o, n, t, op, m->vcomm, m->sv), "the group's all-reduce"));
    else MCHK(m_copy((char*)out + o, (const char*)in + o, n * ts, m->sv));
    if (pairs) {
      GCHECK(GPU(EventRecord)(evA(i), m->sv));
      GCHECK(GPU(StreamWaitEvent)(m->sp, evA(i), 0));
      Xfer x;
      x.outSrc = (char*)out + o; x.outCount = n; x.inDst = (char*)out + o; x.inLocal = (char*)out + o; x.inCount = n;
      x.type = t; x.op = op;
      MCHK(launch(m->pair[m->leader(m->other())], x, m->sp));
      GCHECK(GPU(EventRecord)(evP(i), m->sp));
    }
    if (bcast && i >= 1) MCHK(bc(i - 1));
  }
  if (bcast) MCHK(bc(K - 1));
  GCHECK(GPU(EventRecord)(joinV, m->sv));
  GCHECK(GPU(EventRecord)(joinP, m->sp));
  GCHECK(GPU(StreamWaitEvent)(st, joinV, 0));
  GCHECK(GPU(StreamWaitEvent)(st, joinP, 0));
  return ncclSuccess;
}

// One card of one vendor and two or more of the other (the usual mix: several NVIDIA cards and an AMD card), a large
// all-reduce: the group reduce-scatters, so each of its cards holds one slice of the sum; each of them all-reduces its
// own slice with the single card (its pair); the group all-gathers. No card's link carries the whole buffer across the
// vendors but the single card's (which must), and the group moves less than an all-reduce and a broadcast. In chunks, the
// steps overlapped as in m_allreduce_pipe: the group's calls on sv (RS 0, RS 1, AG 0, RS 2, AG 1, ..., AG K-1, the same
// order on every rank), the pairs on sp; the single card all-reduces each chunk with every member in rank order.
// Elements past a multiple of the group's size go the leaders' way (m_allreduce_core).
static ncclResult_t m_allreduce_slices(Multi* m, int gc, const void* in, void* out, size_t count, ncclDataType_t t,
                                       ncclRedOp_t op, gpuStream_t st) {
  const size_t ts = type_size(t), ka = m->mem[gc].size();
  const bool inG = m->myCls == gc;
  const int single = m->mem[1 - gc][0], j = m->grank[m->me];
  // a chunk of XCCL_MULTI_CHUNK_KB per slice, so each pair call moves that much whatever the group's size (two 3090s
  // + one: 4 MiB a pair call was best, 64 MiB in 21.4 ms against 22.3 with 2 MiB and 21.6 with 8)
  const size_t unit = ka * 256, ce = std::max(unit, m->chunkB * ka / ts / unit * unit);
  const size_t mainN = count / ka * ka, tail = count - mainN, K = (mainN + ce - 1) / ce;
  if (!m->sv) {
    GCHECK(GPU(StreamCreateWithFlags)(&m->sv, GPU(StreamNonBlocking)));
    GCHECK(GPU(StreamCreateWithFlags)(&m->sp, GPU(StreamNonBlocking)));
  }
  while (m->ev.size() < 2 * K + 3) {
    GPU(Event_t) e;
    GCHECK(GPU(EventCreateWithFlags)(&e, GPU(EventDisableTiming)));
    m->ev.push_back(e);
  }
  GPU(Event_t) fork = m->ev[0], joinV = m->ev[1], joinP = m->ev[2];
  auto evA = [&](size_t i) { return m->ev[3 + 2 * i]; };
  auto evP = [&](size_t i) { return m->ev[4 + 2 * i]; };
  GCHECK(GPU(EventRecord)(fork, st));
  GCHECK(GPU(StreamWaitEvent)(m->sv, fork, 0));
  GCHECK(GPU(StreamWaitEvent)(m->sp, fork, 0));
  auto ag = [&](size_t i) -> ncclResult_t {
    const size_t o = i * ce, q = std::min(ce, mainN - o) / ka;
    GCHECK(GPU(StreamWaitEvent)(m->sv, evP(i), 0));
    return vchk(m, m->lib->AllGather((char*)out + (o + j * q) * ts, (char*)out + o * ts, q, t, m->vcomm, m->sv),
                "the group's all-gather");
  };
  auto pairAR = [&](ncclComm* pc, char* p, size_t n) -> ncclResult_t {
    Xfer x;
    x.outSrc = p; x.outCount = n; x.inDst = p; x.inLocal = p; x.inCount = n; x.type = t; x.op = op;
    return launch(pc, x, m->sp);
  };
  for (size_t i = 0; i < K; i++) {
    const size_t o = i * ce, n = std::min(ce, mainN - o), q = n / ka;
    if (inG) {
      MCHK(vchk(m, m->lib->ReduceScatter((const char*)in + o * ts, (char*)out + (o + j * q) * ts, q, t, op, m->vcomm, m->sv),
                "the group's reduce-scatter"));
      GCHECK(GPU(EventRecord)(evA(i), m->sv));
      GCHECK(GPU(StreamWaitEvent)(m->sp, evA(i), 0));
      MCHK(pairAR(m->pair[single], (char*)out + (o + j * q) * ts, q));
      GCHECK(GPU(EventRecord)(evP(i), m->sp));
      if (i >= 1) MCHK(ag(i - 1));
    } else {
      MCHK(m_copy((char*)out + o * ts, (const char*)in + o * ts, n * ts, m->sv));
      GCHECK(GPU(EventRecord)(evA(i), m->sv));
      GCHECK(GPU(StreamWaitEvent)(m->sp, evA(i), 0));
      for (size_t jj = 0; jj < ka; jj++) MCHK(pairAR(m->pair[m->mem[gc][jj]], (char*)out + (o + jj * q) * ts, q));
      GCHECK(GPU(EventRecord)(evP(i), m->sp));
    }
  }
  if (inG && K) MCHK(ag(K - 1));
  GCHECK(GPU(EventRecord)(joinV, m->sv));
  GCHECK(GPU(EventRecord)(joinP, m->sp));
  GCHECK(GPU(StreamWaitEvent)(st, joinV, 0));
  GCHECK(GPU(StreamWaitEvent)(st, joinP, 0));
  if (tail) MCHK(m_allreduce_core(m, (const char*)in + mainN * ts, (char*)out + mainN * ts, tail, t, op, st));
  return ncclSuccess;
}

static ncclResult_t m_allreduce(Multi* m, const void* in, void* out, size_t count, ncclDataType_t t, ncclRedOp_t op,
                                gpuStream_t st) {
  if (m->aborted) return m->rankGone ? fail(ncclRemoteError, "a rank of this communicator exited") : fail(ncclInvalidUsage, "the communicator was aborted");
  m->ran = true;
  double post;
  MCHK(m_op(m, in, out, count, t, op, post, st));
  const bool big = m->pipeB && count * type_size(t) >= m->pipeB && m->hasOther();
  const int gc = slice_class(m);
  if (big && gc >= 0) MCHK(m_allreduce_slices(m, gc, in, out, count, t, op, st));
  else if (big && (m->vcomm || m->isLeader())) MCHK(m_allreduce_pipe(m, in, out, count, t, op, st));
  else MCHK(m_allreduce_core(m, in, out, count, t, op, st));
  if (post != 1) MCHK(m_scale(out, out, count, post, t, st));
  return ncclSuccess;
}

static ncclResult_t m_broadcast(Multi* m, const void* send, void* recv, size_t count, ncclDataType_t t, int root,
                                gpuStream_t st) {
  if (m->aborted) return m->rankGone ? fail(ncclRemoteError, "a rank of this communicator exited") : fail(ncclInvalidUsage, "the communicator was aborted");
  m->ran = true;
  if (root < 0 || root >= m->n) return fail(ncclInvalidArgument, "broadcast root %d of %d", root, m->n);
  const int rc = m->cls[root];
  if (rc == m->myCls) {
    if (m->vcomm) MCHK(vchk(m, m->lib->Broadcast(send, recv, count, t, m->grank[root], m->vcomm, st), "the group's broadcast"));
    else if (m->me == root) MCHK(m_copy(recv, send, count * type_size(t), st));
    if (m->hasOther() && m->isLeader()) {
      Xfer x;
      x.type = t; x.outSrc = recv; x.outCount = count;
      MCHK(launch(m->pair[m->leader(m->other())], x, st));
    }
  } else {
    if (m->isLeader()) {
      Xfer x;
      x.type = t; x.inDst = recv; x.inCount = count;
      MCHK(launch(m->pair[m->leader(rc)], x, st));
    }
    if (m->vcomm)
      MCHK(vchk(m, m->lib->Broadcast(recv, recv, count, t, m->grank[m->leader(m->myCls)], m->vcomm, st), "the group's broadcast"));
  }
  return ncclSuccess;
}

static ncclResult_t m_reduce(Multi* m, const void* send, void* recv, size_t count, ncclDataType_t t, ncclRedOp_t op,
                             int root, gpuStream_t st) {
  if (root < 0 || root >= m->n) return fail(ncclInvalidArgument, "reduce root %d of %d", root, m->n);
  void* out = recv;
  if (m->me != root) {
    MCHK(m_scratch(m, count * type_size(t), st));
    out = m->scratch;
  }
  return m_allreduce(m, send, out, count, t, op, st);
}

static ncclResult_t m_allgather_slices(Multi* m, int gc, const void* send, void* recv, size_t count, ncclDataType_t t,
                                       gpuStream_t st);
static ncclResult_t m_allgather(Multi* m, const void* send, void* recv, size_t count, ncclDataType_t t, gpuStream_t st) {
  if (m->aborted) return m->rankGone ? fail(ncclRemoteError, "a rank of this communicator exited") : fail(ncclInvalidUsage, "the communicator was aborted");
  m->ran = true;
  const int gc = slice_class(m);
  if (gc >= 0 && m->pipeB && count * type_size(t) * m->n >= m->pipeB) return m_allgather_slices(m, gc, send, recv, count, t, st);
  const size_t bytes = count * type_size(t);
  auto blk = [&](int r) { return (char*)recv + (size_t)r * bytes; };
  MCHK(m_copy(blk(m->me), send, bytes, st));
  auto inside = [&](const std::vector<int>& owners, bool fromLeader) -> ncclResult_t {
    if (!m->vcomm || owners.empty()) return ncclSuccess;
    MCHK(vchk(m, m->lib->GroupStart(), "ncclGroupStart"));
    for (int r : owners) {
      ncclResult_t e = m->lib->Broadcast(blk(r), blk(r), count, t, fromLeader ? m->grank[m->leader(m->myCls)] : m->grank[r], m->vcomm, st);
      if (e != ncclSuccess) { m->lib->GroupEnd(); return vchk(m, e, "the group's broadcast"); }
    }
    return vchk(m, m->lib->GroupEnd(), "ncclGroupEnd");
  };
  MCHK(inside(m->mem[m->myCls], false));
  if (!m->hasOther()) return ncclSuccess;
  if (m->isLeader()) {  // the i-th block of each class in the i-th kernel, both ways
    const auto &mine = m->mem[m->myCls], &theirs = m->mem[m->other()];
    ncclComm* pc = m->pair[m->leader(m->other())];
    for (size_t i = 0; i < std::max(mine.size(), theirs.size()); i++) {
      Xfer x;
      x.type = t;
      if (i < mine.size()) { x.outSrc = blk(mine[i]); x.outCount = count; }
      if (i < theirs.size()) { x.inDst = blk(theirs[i]); x.inCount = count; }
      MCHK(launch(pc, x, st));
    }
  }
  return inside(m->mem[m->other()], true);
}

// The class that slices when one class has a single rank and the other two or more (-1: neither).
static int slice_class(Multi* m) {
  return m->mem[0].size() >= 2 && m->mem[1].size() == 1 ? 0 : m->mem[1].size() >= 2 && m->mem[0].size() == 1 ? 1 : -1;
}

// Reduce-scatter with one single rank (FSDP's gradients): the group reduce-scatters its own ranks' blocks; the single
// rank adds its part of each into that block's owner (its pair, a two-rank reduce); the single rank's own block is
// reduced in the group to the leader and reduced into the single rank's own part over their pair. Every link carries
// only what must cross it (before: an all-reduce of the whole buffer, then each rank's block).
static ncclResult_t m_reducescatter_slices(Multi* m, int gc, const void* send, void* recv, size_t count, ncclDataType_t t,
                                           ncclRedOp_t op, gpuStream_t st) {
  const size_t ts = type_size(t), bytes = count * ts, ka = m->mem[gc].size(), N = m->n;
  const int S = m->mem[1 - gc][0], L = m->mem[gc][0];
  const bool inG = m->myCls == gc;
  double post = 1;
  if (op == ncclAvg) {
    if (!float_type(t)) return fail(ncclInvalidArgument, "an average over %d ranks of integers (not supported yet)", m->n);
    op = ncclSum;
    post = 1.0 / N;
  }
  const bool premul = op >= ncclNumOps;
  bool consec = true;
  for (size_t i = 1; i < ka; i++) consec = consec && m->mem[gc][i] == m->mem[gc][0] + (int)i;
  MCHK(m_scratch(m, (premul ? N * bytes : 0) + (inG && !consec ? ka * bytes : 0) + (m->me == L ? bytes : 0) + 1, st));
  char* sc = (char*)m->scratch;
  const char* src = (const char*)send;
  if (premul) {  // the whole input scaled into scratch first, then a sum
    const void* in = send;
    double unused;
    MCHK(m_op(m, in, sc, N * count, t, op, unused, st));
    src = sc;
    sc += N * bytes;
  }
  auto blk = [&](int r) { return src + (size_t)r * bytes; };
  if (inG) {
    const char* gsrc = blk(m->mem[gc][0]);
    if (!consec) {
      for (size_t i = 0; i < ka; i++) MCHK(m_copy(sc + i * bytes, blk(m->mem[gc][i]), bytes, st));
      gsrc = sc;
      sc += ka * bytes;
    }
    MCHK(vchk(m, m->lib->ReduceScatter(gsrc, recv, count, t, op, m->vcomm, st), "the group's reduce-scatter"));
    Xfer x;
    x.inDst = recv; x.inLocal = recv; x.inCount = count; x.type = t; x.op = op;
    MCHK(launch(m->pair[S], x, st));
    char* tmp = m->me == L ? sc : (char*)blk(S);
    MCHK(vchk(m, m->lib->Reduce(blk(S), tmp, count, t, op, m->grank[L], m->vcomm, st), "the group's reduce"));
    if (m->me == L) {
      Xfer y;
      y.outSrc = tmp; y.outCount = count; y.type = t; y.op = op;
      MCHK(launch(m->pair[S], y, st));
    }
  } else {
    for (int r : m->mem[gc]) {
      Xfer x;
      x.outSrc = blk(r); x.outCount = count; x.type = t; x.op = op;
      MCHK(launch(m->pair[r], x, st));
    }
    Xfer y;
    y.inDst = recv; y.inLocal = blk(m->me); y.inCount = count; y.type = t; y.op = op;
    MCHK(launch(m->pair[L], y, st));
  }
  if (post != 1) MCHK(m_scale(recv, recv, count, post, t, st));
  return ncclSuccess;
}

// All-gather with one single rank: the group's blocks inside the group; each group rank sends its own block to the
// single rank over its own pair (the leader takes the single rank's block in the same call); the group broadcasts the
// single rank's block from the leader. The leader's link carries two blocks (before: every block of its class).
static ncclResult_t m_allgather_slices(Multi* m, int gc, const void* send, void* recv, size_t count, ncclDataType_t t,
                                       gpuStream_t st) {
  const size_t bytes = count * type_size(t);
  const int S = m->mem[1 - gc][0], L = m->mem[gc][0];
  auto blk = [&](int r) { return (char*)recv + (size_t)r * bytes; };
  MCHK(m_copy(blk(m->me), send, bytes, st));
  if (m->myCls == gc) {
    MCHK(vchk(m, m->lib->GroupStart(), "ncclGroupStart"));
    for (int r : m->mem[gc]) {
      ncclResult_t e = m->lib->Broadcast(blk(r), blk(r), count, t, m->grank[r], m->vcomm, st);
      if (e != ncclSuccess) { m->lib->GroupEnd(); return vchk(m, e, "the group's broadcast"); }
    }
    MCHK(vchk(m, m->lib->GroupEnd(), "ncclGroupEnd"));
    Xfer x;
    x.type = t; x.outSrc = blk(m->me); x.outCount = count;
    if (m->me == L) { x.inDst = blk(S); x.inCount = count; }
    MCHK(launch(m->pair[S], x, st));
    MCHK(vchk(m, m->lib->Broadcast(blk(S), blk(S), count, t, m->grank[L], m->vcomm, st), "the group's broadcast"));
  } else {
    for (int r : m->mem[gc]) {
      Xfer x;
      x.type = t; x.inDst = blk(r); x.inCount = count;
      if (r == L) { x.outSrc = blk(m->me); x.outCount = count; }
      MCHK(launch(m->pair[r], x, st));
    }
  }
  return ncclSuccess;
}

static ncclResult_t m_reducescatter(Multi* m, const void* send, void* recv, size_t count, ncclDataType_t t,
                                    ncclRedOp_t op, gpuStream_t st) {
  if (m->aborted) return m->rankGone ? fail(ncclRemoteError, "a rank of this communicator exited") : fail(ncclInvalidUsage, "the communicator was aborted");
  m->ran = true;
  const int gc = slice_class(m);
  if (gc >= 0 && m->pipeB && count * type_size(t) * m->n >= m->pipeB)
    return m_reducescatter_slices(m, gc, send, recv, count, t, op, st);
  const size_t bytes = count * type_size(t);
  MCHK(m_scratch(m, bytes * m->n, st));
  MCHK(m_allreduce(m, send, m->scratch, count * m->n, t, op, st));
  return m_copy(recv, (char*)m->scratch + (size_t)m->me * bytes, bytes, st);
}

// point to point: kind 1 send, 2 receive
struct MOp {
  ncclComm* c;
  int kind, peer;
  const void* sbuf;
  void* rbuf;
  size_t count;
  ncclDataType_t t;
  gpuStream_t st;
};
static thread_local std::vector<MOp> g_mpending;

static ncclResult_t flush_ops(std::vector<Pending>& ops);

static ncclResult_t m_flush(std::vector<MOp>& all) {
  for (auto& o : all) {
    if (o.c->multi->aborted) return o.c->multi->rankGone ? fail(ncclRemoteError, "a rank of this communicator exited") : fail(ncclInvalidUsage, "the communicator was aborted");
    o.c->multi->ran = true;
  }
  // per communicator, by its nonce (the same order on every rank)
  std::vector<ncclComm*> comms;
  for (auto& o : all)
    if (std::find(comms.begin(), comms.end(), o.c) == comms.end()) comms.push_back(o.c);
  std::sort(comms.begin(), comms.end(), [](ncclComm* a, ncclComm* b) { return a->nonce < b->nonce; });
  for (auto* c : comms) {
    Multi* m = c->multi;
    std::vector<const MOp*> ss, rs, same;
    std::vector<Pending> cross;
    for (auto& o : all) {
      if (o.c != c) continue;
      if (o.peer < 0 || o.peer >= m->n) return fail(ncclInvalidArgument, "%s rank %d of %d", o.kind == 1 ? "send to" : "receive from", o.peer, m->n);
      if (o.peer == m->me) (o.kind == 1 ? ss : rs).push_back(&o);
      else if (m->cls[o.peer] == m->myCls) same.push_back(&o);
      else {
        Pending p{m->pair[o.peer], o.st, o.kind, Xfer{}};
        p.x.type = o.t;
        if (o.kind == 1) { p.x.outSrc = o.sbuf; p.x.outCount = o.count; }
        else { p.x.inDst = o.rbuf; p.x.inCount = o.count; }
        cross.push_back(p);
      }
    }
    if (ss.size() != rs.size()) return fail(ncclInvalidUsage, "%zu sends to its own rank against %zu receives in one group", ss.size(), rs.size());
    for (size_t i = 0; i < ss.size(); i++) {
      const size_t sb = ss[i]->count * type_size(ss[i]->t), rb = rs[i]->count * type_size(rs[i]->t);
      if (sb != rb) return fail(ncclInvalidUsage, "a send to its own rank of %zu bytes against a receive of %zu", sb, rb);
      MCHK(m_copy(rs[i]->rbuf, ss[i]->sbuf, sb, rs[i]->st));
    }
    if (!same.empty()) {
      MCHK(vchk(m, m->lib->GroupStart(), "ncclGroupStart"));
      for (auto* o : same) {
        ncclResult_t e = o->kind == 1 ? m->lib->Send(o->sbuf, o->count, o->t, m->grank[o->peer], m->vcomm, o->st)
                                      : m->lib->Recv(o->rbuf, o->count, o->t, m->grank[o->peer], m->vcomm, o->st);
        if (e != ncclSuccess) { m->lib->GroupEnd(); return vchk(m, e, o->kind == 1 ? "the group's send" : "the group's receive"); }
      }
      MCHK(vchk(m, m->lib->GroupEnd(), "ncclGroupEnd"));
    }
    if (!cross.empty()) MCHK(flush_ops(cross));
  }
  return ncclSuccess;
}

static ncclResult_t m_p2p(ncclComm* c, int kind, int peer, const void* sbuf, void* rbuf, size_t count, ncclDataType_t t,
                          gpuStream_t st) {
  MOp o{c, kind, peer, sbuf, rbuf, count, t, st};
  if (g_groupDepth > 0) {
    g_mpending.push_back(o);
    return ncclSuccess;
  }
  if (peer == c->rank) return fail(ncclInvalidUsage, "a send to or receive from its own rank outside a group (it would wait for itself)");
  std::vector<MOp> one{o};
  return m_flush(one);
}

static ncclResult_t m_alltoallv(ncclComm* c, const void* send, const size_t sc[], const size_t sd[], void* recv,
                                const size_t rc[], const size_t rd[], ncclDataType_t t, gpuStream_t st) {
  const size_t ts = type_size(t);
  std::vector<MOp> ops;
  for (int r = 0; r < c->nranks; r++) {
    ops.push_back({c, 1, r, (const char*)send + sd[r] * ts, nullptr, sc[r], t, st});
    ops.push_back({c, 2, r, nullptr, (char*)recv + rd[r] * ts, rc[r], t, st});
  }
  if (g_groupDepth > 0) {
    g_mpending.insert(g_mpending.end(), ops.begin(), ops.end());
    return ncclSuccess;
  }
  return m_flush(ops);
}

static ncclResult_t m_gather(ncclComm* c, const void* send, void* recv, size_t count, ncclDataType_t t, int root, gpuStream_t st) {
  const size_t bytes = count * type_size(t);
  std::vector<MOp> ops;
  ops.push_back({c, 1, root, send, nullptr, count, t, st});
  if (c->rank == root)
    for (int r = 0; r < c->nranks; r++) ops.push_back({c, 2, r, nullptr, (char*)recv + (size_t)r * bytes, count, t, st});
  if (g_groupDepth > 0) {
    g_mpending.insert(g_mpending.end(), ops.begin(), ops.end());
    return ncclSuccess;
  }
  return m_flush(ops);
}

static ncclResult_t m_async_error(ncclComm* c, ncclResult_t* e) {
  Multi* m = c->multi;
  *e = ncclSuccess;
  if (m->aborted) { *e = m->rankGone ? ncclRemoteError : ncclInvalidUsage; return ncclSuccess; }
  if (m->vcomm && m->lib->CommGetAsyncError) {
    ncclResult_t v = ncclSuccess;
    if (m->lib->CommGetAsyncError(m->vcomm, &v) == ncclSuccess && v != ncclSuccess && v != ncclInProgress) { *e = v; return ncclSuccess; }
  }
  for (auto* p : m->pair) {
    if (!p) continue;
    if (p->errHost && __atomic_load_n(p->errHost, __ATOMIC_ACQUIRE)) {
      report_stop(p);
      p->asyncErr = ncclRemoteError;
    }
    if (p->asyncErr != ncclSuccess) { *e = p->asyncErr; return ncclSuccess; }
  }
  return ncclSuccess;
}

// Split: every rank tells rank 0 its color and key; rank 0 answers each with its new communicator's id, rank and size.
static ncclResult_t m_split(ncclComm* c, int color, int key, ncclComm_t* nc) {
  Multi* m = c->multi;
  *nc = nullptr;
  if (m->aborted) return fail(ncclInvalidUsage, "ncclCommSplit of an aborted communicator");
  int newRank = -1, newSize = 0;
  unsigned long long nonce = 0;
  if (m->me == 0) {
    std::vector<int> col(m->n), ky(m->n);
    col[0] = color;
    ky[0] = key;
    for (int r = 1; r < m->n; r++) {
      std::string s;
      if (!msg_recv(m->socks[r], s) || sscanf(s.c_str(), "MSPLIT %d %d", &col[r], &ky[r]) != 2)
        return fail(ncclSystemError, "ncclCommSplit: rank %d gone or a bad message", r);
    }
    std::vector<int> nr(m->n, -1), ns(m->n, 0);
    std::vector<unsigned long long> nn(m->n, 0);
    std::vector<int> done(m->n, 0);
    for (int r = 0; r < m->n; r++) {
      if (done[r] || col[r] == NCCL_SPLIT_NOCOLOR) continue;
      std::vector<int> g;
      for (int q = 0; q < m->n; q++)
        if (col[q] == col[r]) g.push_back(q);
      std::stable_sort(g.begin(), g.end(), [&](int a, int b) { return ky[a] < ky[b]; });
      ncclUniqueId id;
      MCHK(ncclGetUniqueId(&id));
      IdBody b;
      memcpy(&b, id.internal, sizeof b);
      for (size_t i = 0; i < g.size(); i++) {
        nr[g[i]] = (int)i;
        ns[g[i]] = (int)g.size();
        nn[g[i]] = b.nonce;
        done[g[i]] = 1;
      }
    }
    for (int r = 1; r < m->n; r++)
      if (!msg_send(m->socks[r], -1, "MSPLITID %016llx %d %d", nn[r], nr[r], ns[r])) return fail(ncclSystemError, "ncclCommSplit: rank %d gone", r);
    newRank = nr[0];
    newSize = ns[0];
    nonce = nn[0];
  } else {
    std::string s;
    if (!msg_send(m->socks[0], -1, "MSPLIT %d %d", color, key) || !msg_recv(m->socks[0], s) ||
        sscanf(s.c_str(), "MSPLITID %llx %d %d", &nonce, &newRank, &newSize) != 3)
      return fail(ncclSystemError, "ncclCommSplit: rank 0 gone or a bad answer");
  }
  if (color == NCCL_SPLIT_NOCOLOR || newSize == 0) return ncclSuccess;
  if (newSize == 1) return comm_init_single(nc);
  ncclUniqueId id;
  memset(&id, 0, sizeof id);
  IdBody b;
  memcpy(b.magic, "XCCL0001", 8);
  b.nonce = nonce;
  memcpy(id.internal, &b, sizeof b);
  return comm_init(nc, newSize, id, newRank);
}
