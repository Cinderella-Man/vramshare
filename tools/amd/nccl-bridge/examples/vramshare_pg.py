"""vramshare_pg.py: a torch.distributed process group, "vramshare", over the bridge's library, for a job whose cards
PyTorch has no common backend for: an Intel card (PyTorch's XPU build has no NCCL) beside an NVIDIA card.

Every rank loads the bridge built for its own card (XCCL_LIB: build-cuda/libnccl.so.2 on the NVIDIA rank,
build-sycl/libxccl.so on the Intel rank) and calls it directly. Each call runs on the caller's current stream (CUDA)
or queue (XPU), where NCCL's work would wait, so a call's Work is done when it is returned. Importing this module
registers the backend; a script then names it:

    import vramshare_pg  # noqa: F401
    dist.init_process_group("vramshare", rank=rank, world_size=2)

Both ranks use it: the communicator's id goes through the job's store under this module's own keys. Covered: what
DDP needs (all-gather, broadcast, all-reduce), all-gather and reduce-scatter into one tensor (FSDP2's, where this
PyTorch lets a Python group answer them), reduce, all-to-all, send and receive, barrier. Two ranks (the bridge's
Intel build), or one.
"""
import atexit
import ctypes
import os
import threading

import torch
import torch.distributed as dist


class _UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_ubyte * 128)]


_DT = {torch.int8: 0, torch.uint8: 1, torch.bool: 1, torch.int32: 2, torch.int64: 4, torch.float16: 6,
       torch.float32: 7, torch.float64: 8, torch.bfloat16: 9}
_SUM, _PROD, _MAX, _MIN, _AVG = 0, 1, 2, 3, 4

_lib = None
_lib_mu = threading.Lock()


def _load():
    """The bridge for this rank's card (XCCL_LIB), loaded once."""
    global _lib
    with _lib_mu:
        if _lib is not None:
            return _lib
        path = os.environ.get("XCCL_LIB")
        if not path:
            raise RuntimeError("vramshare: set XCCL_LIB to the bridge built for this card "
                               "(build-cuda/libnccl.so.2 on the NVIDIA rank, build-sycl/libxccl.so on the Intel rank)")
        # RTLD_DEEPBIND: the library's nccl* functions call each other, not the NCCL that PyTorch loaded globally
        lib = ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_LOCAL | getattr(os, "RTLD_DEEPBIND", 0))
        P, I, S = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
        SP = ctypes.POINTER(S)
        sig = {
            "ncclGetUniqueId": [ctypes.POINTER(_UniqueId)],
            "ncclCommInitRank": [ctypes.POINTER(P), I, _UniqueId, I],
            "ncclCommDestroy": [P],
            "ncclCommAbort": [P],
            "ncclAllReduce": [P, P, S, I, I, P, P],
            "ncclBroadcast": [P, P, S, I, I, P, P],
            "ncclReduce": [P, P, S, I, I, I, P, P],
            "ncclAllGather": [P, P, S, I, P, P],
            "ncclReduceScatter": [P, P, S, I, I, P, P],
            "ncclSend": [P, S, I, I, P, P],
            "ncclRecv": [P, S, I, I, P, P],
            "ncclAllToAll": [P, P, S, I, P, P],
            "ncclAllToAllv": [P, SP, SP, P, SP, SP, I, P, P],
        }
        for name, args in sig.items():
            f = getattr(lib, name)
            f.argtypes, f.restype = args, I
        lib.ncclGetErrorString.argtypes, lib.ncclGetErrorString.restype = [I], ctypes.c_char_p
        lib.ncclGetLastError.argtypes, lib.ncclGetLastError.restype = [P], ctypes.c_char_p
        try:
            lib.xcclSyclUseQueue.argtypes, lib.xcclSyclUseQueue.restype = [P], I
        except AttributeError:
            pass  # the CUDA build: the device is CUDA's current one
        _lib = lib
        return lib


def _check(r, what):
    if r != 0:
        lib = _load()
        raise RuntimeError(f"vramshare: {what}: {lib.ncclGetErrorString(r).decode()} "
                           f"({(lib.ncclGetLastError(None) or b'').decode()})")


def _stream(dev):
    """The handle of the current stream (CUDA) or queue (XPU) of a device: the bridge runs the call there."""
    if dev.type == "cuda":
        return torch.cuda.current_stream(dev).cuda_stream
    if dev.type == "xpu":
        return torch.xpu.current_stream(dev).sycl_queue
    raise RuntimeError(f"vramshare: a tensor on {dev.type}; the bridge moves the cards' own memory (cuda or xpu)")


def _sync(dev):
    (torch.cuda if dev.type == "cuda" else torch.xpu).current_stream(dev).synchronize()


def _op(op):
    R = dist.ReduceOp
    inner = getattr(op, "op", None)
    for k, v in ((R.SUM, _SUM), (R.PRODUCT, _PROD), (R.MAX, _MAX), (R.MIN, _MIN), (R.AVG, _AVG)):
        try:
            if op == k or (inner is not None and inner == k):
                return v
        except TypeError:
            pass
    raise RuntimeError(f"vramshare: reduce op {op} is not supported (sum, product, max, min, avg)")


def _dt(t):
    if t.dtype not in _DT:
        raise RuntimeError(f"vramshare: data type {t.dtype} is not supported")
    return _DT[t.dtype]


def _contig(t):
    """t as one block of memory, and what writes the result back into t when it wasn't one."""
    if t.is_contiguous():
        return t, lambda: None
    x = t.contiguous()
    return x, lambda: t.copy_(x)


_Work = getattr(dist, "Work", None) or getattr(dist, "_Work")


class _Done(_Work):
    """A call already queued on the caller's stream: what follows on that stream sees its result, as after NCCL's
    work.wait(). The future holds the result for DDP's hooks."""

    def __init__(self, result=None):
        super().__init__()
        self._fut = torch.futures.Future()
        self._fut.set_result(result)

    def wait(self, timeout=None):
        return True

    def get_future(self):
        return self._fut


class VramshareGroup(dist.ProcessGroup):
    def __init__(self, store, rank, size, timeout=None):
        super().__init__(rank, size)
        if size > 2:
            raise ValueError("vramshare: two ranks at most (the bridge's Intel build joins one Intel and one NVIDIA card)")
        # The store PyTorch hands a backend carries the device type in its prefix ("cuda/" on one rank, "xpu/" on the
        # other): the group's own store beneath it is the same on both.
        self._store = getattr(store, "underlying_store", None) or store
        self._comm = None
        self._dev = None
        self._mu = threading.Lock()
        _groups.append(self)

    def getBackendName(self):
        return "vramshare"

    # PyTorch reads a group's name from the backends registered inside it, and this group, returned to PyTorch as the
    # whole group, has none: asking for it fails with "ProcessGroup name not set". DDP never asks; FSDP2's device mesh
    # and DTensor do. So the group keeps the name PyTorch gives it.
    def _set_group_name(self, name):
        self._vs_name = name
        try:
            super()._set_group_name(name)
        except Exception:
            pass

    @property
    def group_name(self):
        name = getattr(self, "_vs_name", None)
        return name if name is not None else super().group_name

    def _c(self, t):
        """The communicator: made at the group's first call, on the card of that call's tensor (every rank makes its
        first call at the same point, as with every collective)."""
        if self._comm is not None:
            return self._comm
        with self._mu:
            if self._comm is not None:
                return self._comm
            lib, dev = _load(), t.device
            if dev.type == "xpu":
                if not hasattr(lib, "xcclSyclUseQueue"):
                    raise RuntimeError("vramshare: an XPU tensor, but XCCL_LIB is not the Intel build (build-sycl/libxccl.so)")
                if lib.xcclSyclUseQueue(ctypes.c_void_p(_stream(dev))) < 0:
                    raise RuntimeError("vramshare: the bridge doesn't know this XPU device")
            elif dev.type == "cuda":
                torch.cuda.set_device(dev)
            else:
                _stream(dev)  # raises
            key = "vramshare/comm"
            if self.rank() == 0:
                uid = _UniqueId()
                _check(lib.ncclGetUniqueId(ctypes.byref(uid)), "ncclGetUniqueId")
                self._store.set(key, bytes(uid.internal))
            else:
                uid = _UniqueId.from_buffer_copy(self._store.get(key))
            comm = ctypes.c_void_p()
            _check(lib.ncclCommInitRank(ctypes.byref(comm), self.size(), uid, self.rank()), "ncclCommInitRank")
            self._comm, self._dev = comm, dev
            return comm

    # ---- collectives: every one on the current stream of its tensor's device
    def _allreduce1(self, t, op):
        x, back = _contig(t)
        if x.dtype == torch.bool:  # as NCCL's PyTorch group: a logical or (sum, max) or and (product, min)
            op = _MAX if op in (_SUM, _MAX, _AVG) else _MIN
        c = self._c(x)
        _check(_load().ncclAllReduce(x.data_ptr(), x.data_ptr(), x.numel(), _dt(x), op, c, _stream(x.device)),
               "all-reduce")
        back()

    def allreduce(self, tensors, opts=None):
        op = _op(opts.reduceOp) if opts is not None else _SUM
        for t in tensors:
            self._allreduce1(t, op)
        return _Done(tensors)

    def allreduce_coalesced(self, tensors, opts=None):
        return self.allreduce(tensors, opts)

    def broadcast(self, tensors, opts):
        for t in tensors:
            x, back = _contig(t)
            c = self._c(x)
            _check(_load().ncclBroadcast(x.data_ptr(), x.data_ptr(), x.numel(), _dt(x), opts.rootRank, c,
                                         _stream(x.device)), "broadcast")
            back()
        return _Done(tensors)

    def reduce(self, tensors, opts):
        op = _op(opts.reduceOp)
        for t in tensors:
            x, back = _contig(t)
            c = self._c(x)
            _check(_load().ncclReduce(x.data_ptr(), x.data_ptr(), x.numel(), _dt(x), op, opts.rootRank, c,
                                      _stream(x.device)), "reduce")
            back()
        return _Done(tensors)

    def _allgather_base(self, output, input, opts=None):
        x = input.contiguous()
        o, back = _contig(output)
        c = self._c(x)
        _check(_load().ncclAllGather(x.data_ptr(), o.data_ptr(), x.numel(), _dt(x), c, _stream(x.device)), "all-gather")
        back()
        return _Done([output])

    def allgather(self, output_tensors, input_tensors, opts=None):
        for outs, inp in zip(output_tensors, input_tensors):
            x = inp.contiguous()
            flat = torch.empty((self.size(), x.numel()), dtype=x.dtype, device=x.device)
            c = self._c(x)
            _check(_load().ncclAllGather(x.data_ptr(), flat.data_ptr(), x.numel(), _dt(x), c, _stream(x.device)),
                   "all-gather")
            for r, o in enumerate(outs):
                o.copy_(flat[r].view(o.shape))
        return _Done(output_tensors)

    def allgather_into_tensor_coalesced(self, outputs, inputs, opts=None):
        for o, i in zip(outputs, inputs):
            self._allgather_base(o, i, opts)
        return _Done(outputs)

    def _reduce_scatter_base(self, output, input, opts=None):
        op = _op(opts.reduceOp) if opts is not None else _SUM
        x = input.contiguous()
        o, back = _contig(output)
        c = self._c(x)
        _check(_load().ncclReduceScatter(x.data_ptr(), o.data_ptr(), o.numel(), _dt(x), op, c, _stream(x.device)),
               "reduce-scatter")
        back()
        return _Done([output])

    def reduce_scatter(self, output_tensors, input_tensor_lists, opts=None):
        for out, ins in zip(output_tensors, input_tensor_lists):
            flat = torch.cat([i.reshape(-1) for i in ins])
            self._reduce_scatter_base(out, flat, opts)
        return _Done(output_tensors)

    def reduce_scatter_tensor_coalesced(self, outputs, inputs, opts=None):
        for o, i in zip(outputs, inputs):
            self._reduce_scatter_base(o, i, opts)
        return _Done(outputs)

    def alltoall_base(self, output, input, output_split_sizes, input_split_sizes, opts=None):
        x = input.contiguous()
        o, back = _contig(output)
        c, n, lib = self._c(x), self.size(), _load()
        if not output_split_sizes and not input_split_sizes:
            _check(lib.ncclAllToAll(x.data_ptr(), o.data_ptr(), x.numel() // n, _dt(x), c, _stream(x.device)),
                   "all-to-all")
        else:
            row = x[0].numel() if x.dim() and x.shape[0] else 1
            ins = list(input_split_sizes) or [x.shape[0] // n] * n
            outs = list(output_split_sizes) or [o.shape[0] // n] * n
            S = ctypes.c_size_t * n
            sc, rc = S(*[k * row for k in ins]), S(*[k * row for k in outs])
            sd = S(*[sum(ins[:r]) * row for r in range(n)])
            rd = S(*[sum(outs[:r]) * row for r in range(n)])
            _check(lib.ncclAllToAllv(x.data_ptr(), sc, sd, o.data_ptr(), rc, rd, _dt(x), c, _stream(x.device)),
                   "all-to-all")
        back()
        return _Done([output])

    # PyTorch 2.14 and newer call these names from all_gather_into_tensor, reduce_scatter_tensor, all_to_all_single
    # and their coalesced forms (FSDP2 uses the first two); older versions call the ones above.
    def all_gather_single(self, output, input, opts=None):
        return self._allgather_base(output, input, opts)

    def all_gather_single_coalesced(self, outputs, inputs, opts=None):
        return self.allgather_into_tensor_coalesced(outputs, inputs, opts)

    def reduce_scatter_single(self, output, input, opts=None):
        return self._reduce_scatter_base(output, input, opts)

    def reduce_scatter_single_coalesced(self, outputs, inputs, opts=None):
        return self.reduce_scatter_tensor_coalesced(outputs, inputs, opts)

    def all_to_all_single(self, output, input, output_split_sizes, input_split_sizes, opts=None):
        return self.alltoall_base(output, input, output_split_sizes, input_split_sizes, opts)

    # gather and scatter: the root receives from (sends to) every other rank in turn, through send and recv below.
    def gather(self, output_tensors, input_tensors, opts):
        root, x = opts.rootRank, input_tensors[0]
        if self.rank() == root:
            for r, o in enumerate(output_tensors[0]):
                if r == root:
                    o.copy_(x)
                else:
                    self.recv([o], r)
        else:
            self.send([x], root)
        return _Done(output_tensors)

    def scatter(self, output_tensors, input_tensors, opts):
        root, out = opts.rootRank, output_tensors[0]
        if self.rank() == root:
            for r, i in enumerate(input_tensors[0]):
                if r == root:
                    out.copy_(i)
                else:
                    self.send([i], r)
        else:
            self.recv([out], root)
        return _Done(output_tensors)

    def send(self, tensors, dst, tag=0):
        for t in tensors:
            x = t.contiguous()
            c = self._c(x)
            _check(_load().ncclSend(x.data_ptr(), x.numel(), _dt(x), dst, c, _stream(x.device)), "send")
        return _Done(tensors)

    def recv(self, tensors, src, tag=0):
        for t in tensors:
            x, back = _contig(t)
            c = self._c(x)
            _check(_load().ncclRecv(x.data_ptr(), x.numel(), _dt(x), src, c, _stream(x.device)), "receive")
            back()
        return _Done(tensors)

    def barrier(self, opts=None):
        """An all-reduce of one number, waited for on the host (NCCL's barrier blocks the same way)."""
        dev = self._dev
        if dev is None:
            ids = list(getattr(opts, "device_ids", []) or [])
            if torch.cuda.is_available():
                dev = torch.device("cuda", ids[0] if ids else torch.cuda.current_device())
            else:
                dev = torch.device("xpu", ids[0] if ids else torch.xpu.current_device())
        t = torch.zeros(1, device=dev)
        self._allreduce1(t, _SUM)
        _sync(dev)
        return _Done([t])

    def _destroy(self):
        if getattr(self, "_comm", None) is not None and _lib is not None:
            try:
                _lib.ncclCommDestroy(self._comm)
            except Exception:
                pass
        self._comm = None

    def shutdown(self):
        self._destroy()

    def __del__(self):
        self._destroy()


# Every group's communicator is destroyed when Python exits, before the cards' runtimes go: a group still referenced
# then (FSDP2's device mesh keeps it to the end) never runs __del__ in time, and the library's watcher thread, still
# running, wrote into memory Intel's runtime had already freed when the other rank closed its connection (a segfault
# at exit, after the results). Destroying the communicator stops the watcher first.
_groups = []


@atexit.register
def _destroy_all():
    for g in _groups:
        g._destroy()


def _create(store, rank, size, timeout):
    return VramshareGroup(store, rank, size, timeout)


if not hasattr(dist.Backend, "VRAMSHARE"):
    dist.Backend.register_backend("vramshare", _create, devices=["cpu", "cuda", "xpu"])
