// multi_none.h: the Intel build's stand-in for multi.h. That build joins one Intel card with one NVIDIA card: three or
// more ranks, or two ranks of one vendor, are refused at init (multi.h's groups load the vendor's own library, and
// there is none for Intel cards here yet). Included by xccl.cpp in place of multi.h.
#pragma once

struct Multi {
  bool ran = false;
};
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

XAPI int xccl_is_bridge() { return 1; }

static ncclResult_t multi_none(const char* what) {
  return fail(ncclInvalidUsage, "%s: the Intel build joins one Intel card and one NVIDIA card (two ranks) only", what);
}
static void multi_release(ncclComm*, bool) {}
static ncclResult_t multi_init(ncclComm_t*, int nranks, const IdBody&, int) {
  return fail(ncclInvalidUsage, "%d ranks: the Intel build joins one Intel card and one NVIDIA card (two ranks) only", nranks);
}
static ncclResult_t multi_same_vendor(ncclComm*, ncclComm_t*, int, const char* vendor) {
  return fail(ncclInvalidUsage, "both ranks are %s cards: the Intel build joins an Intel card with an NVIDIA card", vendor);
}
static ncclResult_t m_flush(std::vector<MOp>&) { return multi_none("a group of sends and receives"); }
static ncclResult_t m_async_error(ncclComm*, ncclResult_t* e) {
  *e = ncclInvalidUsage;
  return ncclSuccess;
}
static ncclResult_t m_allreduce(Multi*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, gpuStream_t) { return multi_none("all-reduce"); }
static ncclResult_t m_broadcast(Multi*, const void*, void*, size_t, ncclDataType_t, int, gpuStream_t) { return multi_none("broadcast"); }
static ncclResult_t m_reduce(Multi*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, int, gpuStream_t) { return multi_none("reduce"); }
static ncclResult_t m_allgather(Multi*, const void*, void*, size_t, ncclDataType_t, gpuStream_t) { return multi_none("all-gather"); }
static ncclResult_t m_reducescatter(Multi*, const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, gpuStream_t) { return multi_none("reduce-scatter"); }
static ncclResult_t m_p2p(ncclComm*, int, int, const void*, void*, size_t, ncclDataType_t, gpuStream_t) { return multi_none("send / receive"); }
static ncclResult_t m_alltoallv(ncclComm*, const void*, const size_t[], const size_t[], void*, const size_t[], const size_t[],
                                ncclDataType_t, gpuStream_t) {
  return multi_none("all-to-all");
}
static ncclResult_t m_gather(ncclComm*, const void*, void*, size_t, ncclDataType_t, int, gpuStream_t) { return multi_none("gather"); }
static ncclResult_t m_split(ncclComm*, int, int, ncclComm_t*) { return multi_none("split"); }
