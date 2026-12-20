"""vramshare_park: PyTorch tensors on an NVIDIA card whose memory is an AMD card's video memory.

A program that parks data it copies in when needed (a model's weights, block by block) can park it on a spare AMD card
instead of in system RAM: the NVIDIA card's copy engines read it across PCIe. Needs libvramshare_park.so (built next
to this file, see vramshare_park.cpp) and amdgpu_nv_peer loaded (docs/amd.md).

    park = Park(torch.device("cuda:0"))     # the NVIDIA card; the first AMD card (VRAMSHARE_PARK_AMD=<n> another)
    p = park.park(t)                        # a copy of t on the AMD card: a CUDA tensor of cuda:0
    park.copy_(w, p, stream)                # w <- p on `stream` with a copy engine (beside the card's kernels)
    park.enable_push()                      # from then on, park.fetch([w...], [p...], stream): the AMD card writes
                                            # into the NVIDIA card (faster where reads cross a chipset)

Parked memory is kept until free(t), reset() or the end of the process. free(t) gives one buffer back (later ones
reuse its room; wait for the copies that use it first); reset() gives back everything at once. reserve(n) makes the
memory ahead, in a thread of its own (a piece takes ~90 ms per GiB), so the first copies do not wait for it. Only the
card's video memory is used: when it is full, empty_like() raises OutOfMemoryError (amdgpu would otherwise put the
memory in system RAM without saying so).
"""
import ctypes
import os
import weakref

import torch

_LIB = None
_NV_LIBS = {}   # NVIDIA card index -> the library NvPark uses for it (one card per loaded copy, see _lib_for_nvidia)


def _path():
    return os.environ.get("VRAMSHARE_PARK_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                "libvramshare_park.so")


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = _setup(ctypes.CDLL(_path()))
    return _LIB


def _lib_for_nvidia(index):
    """The library for NvPark on NVIDIA card `index`. The library holds one NVIDIA card per process (its state is
    global), so each further card gets a copy of it loaded from another path, which has state of its own: a program
    on the AMD card can park on two NVIDIA cards (or more) at once."""
    if index in _NV_LIBS:
        return _NV_LIBS[index]
    if not _NV_LIBS:
        lib = _lib()
    else:
        import shutil
        import tempfile
        fd, path = tempfile.mkstemp(prefix="libvramshare_park_nvidia%d_" % index, suffix=".so")
        os.close(fd)
        try:
            shutil.copyfile(_path(), path)
            lib = _setup(ctypes.CDLL(path))
        finally:
            os.unlink(path)              # stays loaded
    _NV_LIBS[index] = lib
    return lib


def _setup(lib):
    lib.vsp_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.vsp_alloc.restype = ctypes.c_ulonglong
    lib.vsp_alloc.argtypes = [ctypes.c_ulonglong]
    lib.vsp_copy.argtypes = [ctypes.c_ulonglong] * 4
    lib.vsp_reserved.restype = ctypes.c_ulonglong
    if hasattr(lib, "vsp_vram_free"):  # a library built before it has none
        lib.vsp_vram_free.restype = ctypes.c_ulonglong
    if hasattr(lib, "vsp_push_init"):  # a library built before push has neither
        lib.vsp_push_init.argtypes = [ctypes.c_int]
        ull_p = ctypes.POINTER(ctypes.c_ulonglong)
        lib.vsp_fetch.argtypes = [ctypes.c_int, ull_p, ull_p, ull_p, ctypes.c_ulonglong]
        if hasattr(lib, "vsp_fetch_async"):
            lib.vsp_fetch_async.argtypes = [ctypes.c_int, ull_p, ull_p, ull_p, ctypes.c_ulonglong]
    if hasattr(lib, "vsp_free"):  # a library built before per-buffer free has neither
        lib.vsp_free.argtypes = [ctypes.c_ulonglong]
        lib.vsp_live.restype = ctypes.c_ulonglong
    if hasattr(lib, "vsp_reserve"):  # nor before pieces made ahead
        lib.vsp_reserve.argtypes = [ctypes.c_ulonglong]
    if hasattr(lib, "vsp_rev_init"):  # the other way round (a program on the AMD card)
        ull_p = ctypes.POINTER(ctypes.c_ulonglong)
        lib.vsp_rev_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.vsp_rev_alloc.restype = ctypes.c_ulonglong
        lib.vsp_rev_alloc.argtypes = [ctypes.c_ulonglong]
        lib.vsp_rev_free.argtypes = [ctypes.c_ulonglong]
        lib.vsp_rev_live.restype = ctypes.c_ulonglong
        lib.vsp_rev_vram_free.restype = ctypes.c_ulonglong
        lib.vsp_rev_fetch.argtypes = [ctypes.c_int, ull_p, ull_p, ull_p, ctypes.c_ulonglong, ctypes.c_int]
        lib.vsp_rev_store.argtypes = [ctypes.c_int, ull_p, ull_p, ull_p, ctypes.c_ulonglong]
        lib.vsp_rev_card.restype = ctypes.c_char_p
    if hasattr(lib, "vsp_shutdown"):
        lib.vsp_shutdown.restype = None
    lib.vsp_card.restype = ctypes.c_char_p
    lib.vsp_error.restype = ctypes.c_char_p
    return lib


class _Memory:
    """A range of parked memory, seen by torch.as_tensor through __cuda_array_interface__."""

    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3,
                                         "strides": None}


class Park:
    def __init__(self, device, amd_index=None):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("vramshare_park: the parking card is read by a CUDA device")
        torch.cuda.init()
        torch.empty(1, device=self.device)  # the card's primary context exists before the library imports into it
        index = int(os.environ.get("VRAMSHARE_PARK_AMD", "0")) if amd_index is None else amd_index
        lib = _lib()
        if lib.vsp_init(self.device.index if self.device.index is not None else torch.cuda.current_device(), index):
            raise RuntimeError("vramshare_park: " + lib.vsp_error().decode())
        self.card = lib.vsp_card().decode()
        self.push = False
        # fetch() waits for the AMD card's copies; VRAMSHARE_PARK_ASYNC=1 returns at once instead. Not the default:
        # in ComfyUI (RTX 3090 + RX 6800 XT, MiniMax H3) the waiting fetch was 4-6 % faster (11.53 against 12.26 s at
        # 16 GB of RAM, 11.72 against 12.16 at 12 GB): the stream that waits on the counter holds up other work that
        # shares its hardware channel, while ComfyUI's thread, which the waiting fetch holds, runs ahead of the card.
        # fetch(..., wait=False) asks for it per call (ComfyUI-GPU-Offload does when ComfyUI's thread is busy).
        self.can_fetch_async = hasattr(lib, "vsp_fetch_async")
        self.fetch_async = (self.can_fetch_async and os.environ.get("VRAMSHARE_PARK_ASYNC", "0") == "1"
                            and os.environ.get("VRAMSHARE_PARK_SYNC", "0") != "1")

    def empty_like(self, t):
        nbytes = t.numel() * t.element_size()
        ptr = _lib().vsp_alloc(max(nbytes, 1))
        if not ptr:
            raise torch.cuda.OutOfMemoryError(f"vramshare_park: {self.card} has no room for {nbytes} bytes "
                                              f"({_lib().vsp_error().decode()})")
        raw = torch.as_tensor(_Memory(ptr, max(nbytes, 1)), device=self.device)[:nbytes]
        return raw.view(t.dtype).view(t.shape)

    def park(self, t):
        """A copy of t in the AMD card's memory (contiguous), as a CUDA tensor of the parking device."""
        p = self.empty_like(t)
        p.copy_(t.contiguous())
        return p

    def copy_(self, dst, src, stream=None):
        """dst <- src (same size, contiguous, on the parking device) on `stream`, preferring a copy engine."""
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        nbytes = src.numel() * src.element_size()
        r = _lib().vsp_copy(dst.data_ptr(), src.data_ptr(), nbytes, s.cuda_stream)
        if r:
            raise RuntimeError(f"vramshare_park: copy failed ({r})")
        return dst

    def enable_push(self, slot_mib=64):
        """The AMD card writes each copy into a landing buffer on the NVIDIA card (needs VRAMShare's nvidia-drm with
        peer_vidmem_dmabuf=1); fetch() then works. Raises if it cannot be set up."""
        if not hasattr(_lib(), "vsp_push_init"):
            raise RuntimeError("vramshare_park: this libvramshare_park.so has no push (rebuild it)")
        if _lib().vsp_push_init(slot_mib):
            raise RuntimeError("vramshare_park: push: " + _lib().vsp_error().decode())
        self.push = True

    def fetch(self, dsts, srcs, stream, wait=None):
        """dsts[i] <- srcs[i] (parked), pushed by the AMD card, in order with `stream` (the NVIDIA card's): work queued
        on `stream` afterwards sees them done. It blocks while the AMD card copies. With wait=False (or
        VRAMSHARE_PARK_ASYNC=1 and wait=None) it returns at once: the copies out of the landing slots are queued on
        `stream`, each behind a wait on a counter that a thread of the library writes once the AMD card's copy into
        that slot is done. Waiting was faster in ComfyUI while its thread had time to spare, not waiting once the
        thread also read the model file (RTX 3090 + RX 6800 XT, MiniMax H3)."""
        n = len(srcs)
        arr = ctypes.c_ulonglong * n
        d = arr(*[t.data_ptr() for t in dsts])
        s = arr(*[t.data_ptr() for t in srcs])
        z = arr(*[t.numel() * t.element_size() for t in srcs])
        lib = _lib()
        if self.can_fetch_async and (self.fetch_async if wait is None else not wait):
            if lib.vsp_fetch_async(n, d, s, z, stream.cuda_stream) == 0:
                return
            err = lib.vsp_error().decode()
            if "stream memory operations" not in err:
                raise RuntimeError("vramshare_park: fetch: " + err)
            self.can_fetch_async = self.fetch_async = False   # this card or driver cannot: the waiting fetch from now on
        if lib.vsp_fetch(n, d, s, z, stream.cuda_stream):
            raise RuntimeError("vramshare_park: fetch: " + lib.vsp_error().decode())

    def reserve(self, nbytes):
        """Make pieces up to `nbytes` in all, in the background (stops early when the card's video memory is full).
        Returns False when this library cannot (an older build): then pieces are made when needed."""
        lib = _lib()
        if not hasattr(lib, "vsp_reserve"):
            return False
        if lib.vsp_reserve(int(nbytes)):
            raise RuntimeError("vramshare_park: reserve: " + lib.vsp_error().decode())
        return True

    @property
    def reserving(self):
        """True while reserve()'s thread is still making pieces."""
        lib = _lib()
        return bool(hasattr(lib, "vsp_reserving") and lib.vsp_reserving())

    @property
    def can_free(self):
        """True when this libvramshare_park.so gives single buffers back (free())."""
        return hasattr(_lib(), "vsp_free")

    def free(self, t):
        """Give back one buffer from empty_like() or park() (a tensor of it, or its data_ptr()): later ones reuse its
        room. Nothing may still use it: wait for the copies first (the caller's stream, or torch.cuda.synchronize)."""
        if not self.can_free:
            raise RuntimeError("vramshare_park: this libvramshare_park.so has no single free (rebuild it)")
        ptr = t if isinstance(t, int) else t.data_ptr()
        if _lib().vsp_free(ptr):
            raise RuntimeError("vramshare_park: free: " + _lib().vsp_error().decode())

    def live(self):
        """Bytes handed out and not given back."""
        return _lib().vsp_live() if self.can_free else _lib().vsp_reserved()

    def reset(self):
        """Give back everything parked; every tensor from park() or empty_like() is invalid afterwards."""
        torch.cuda.synchronize(self.device)
        _lib().vsp_reset()

    def reserved(self):
        return _lib().vsp_reserved()

    def vram_free(self):
        """Bytes this process may still take on the parking card (the Vulkan driver's memory budget), or None when
        the driver or an older library cannot say. For a card without amdgpu's sysfs counters (an Intel Arc card)."""
        lib = _lib()
        if not hasattr(lib, "vsp_vram_free"):
            return None
        v = lib.vsp_vram_free()
        return None if v == 2**64 - 1 else v


def _loaded(key):
    with open("/proc/self/maps") as f:
        for line in f:
            if key in line and ".so" in line:
                return line.split()[-1]
    return None


class NvPark:
    """The other way round: an NVIDIA card's memory for a program running on an AMD card (ROCm PyTorch).

    The NVIDIA card's memory cannot be mapped for the AMD card (a GeForce card shows the bus 256 MB of it), so its
    buffers are handed out as placeholders: `meta` tensors of the right size whose `_vs_ptr` is the NVIDIA card's
    address. fetch() copies them into the AMD card's tensors (the NVIDIA card writes each chunk into a landing buffer
    in the AMD card's video memory, the AMD card copies it on, in order with the given stream, without waiting);
    store() copies an AMD card's tensor into one (waiting).

        park = NvPark(torch.device("cuda:0"))   # the AMD card (ROCm); the first NVIDIA card (VRAMSHARE_PARK_NVIDIA=<n>)
        p = park.empty_like(t)                   # room for t on the NVIDIA card
        park.store(p, t, stream)
        park.fetch([w], [p], stream)             # w <- p

    Two NVIDIA cards (or more): one NvPark each, NvPark(dev, nvidia_index=n); each holds its buffers on its own card
    (the library is loaded once per card) and they can be used at the same time.
    """

    reverse = True
    push = True
    can_free = True

    def __init__(self, device, nvidia_index=None, slot_mib=64):
        self.device = torch.device(device)
        if not getattr(torch.version, "hip", None):
            raise ValueError("vramshare_park: NvPark is for PyTorch on an AMD card (ROCm)")
        torch.empty(1, device=self.device)
        hip = _loaded("amdhip64")
        if not hip:
            raise RuntimeError("vramshare_park: PyTorch's libamdhip64 not found")
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")    # NVIDIA cards numbered as nvidia-smi does
        index = int(os.environ.get("VRAMSHARE_PARK_NVIDIA", "0")) if nvidia_index is None else nvidia_index
        lib = _lib_for_nvidia(index)
        self._l, self.index = lib, index
        lib._vs_nvpark = weakref.ref(self)  # the NvPark whose state the library holds now (close() checks it)
        if not hasattr(lib, "vsp_rev_init"):
            raise RuntimeError("vramshare_park: this libvramshare_park.so cannot park on an NVIDIA card (rebuild it)")
        if lib.vsp_init(index, int(os.environ.get("VRAMSHARE_PARK_AMD", "0"))):
            raise RuntimeError("vramshare_park: " + lib.vsp_error().decode())
        if lib.vsp_rev_init(hip.encode(), slot_mib):
            raise RuntimeError("vramshare_park: " + lib.vsp_error().decode())
        self.card = lib.vsp_rev_card().decode()
        self._live = set()

    @staticmethod
    def ptr(t):
        """The NVIDIA card's address of a placeholder (or of a slice of one from its start), or an int as it is.
        Under torch.inference_mode() a slice forgets the tensor it came from: there pass the address
        (ptr(placeholder) + offset) instead of a slice."""
        if isinstance(t, int):
            return t
        p = getattr(t, "_vs_ptr", None)
        if p is None and t._base is not None:
            p = getattr(t._base, "_vs_ptr", None)
        if p is None:
            raise ValueError("vramshare_park: not a buffer of NvPark")
        return p + t.storage_offset() * t.element_size()

    def empty_like(self, t):
        nbytes = t.numel() * t.element_size()
        p = self._l.vsp_rev_alloc(max(nbytes, 1))
        if not p:
            raise torch.cuda.OutOfMemoryError("vramshare_park: " + self._l.vsp_error().decode())
        ph = torch.empty(t.shape, dtype=t.dtype, device="meta")
        ph._vs_ptr = p
        self._live.add(p)
        return ph

    def enable_push(self, slot_mib=64):
        return None

    def reserve(self, nbytes):
        return False

    def _arrays(self, dsts, srcs, dptr, sptr, sized):
        """Addresses and sizes; the sizes from `sized`, the AMD card's tensors (placeholders may be addresses)."""
        n = len(srcs)
        arr = ctypes.c_ulonglong * n
        return (n, arr(*[dptr(t) for t in dsts]), arr(*[sptr(t) for t in srcs]),
                arr(*[t.numel() * t.element_size() for t in sized]))

    can_fetch_async = True

    def fetch(self, dsts, srcs, stream, wait=None):
        """dsts[i] (the AMD card's tensors) <- srcs[i] (placeholders or their addresses, dsts[i]'s size), in order
        with `stream`: without waiting (the default; VRAMSHARE_PARK_SYNC=1 waits), or as `wait` says."""
        n, d, s, z = self._arrays(dsts, srcs, lambda t: t.data_ptr(), self.ptr, dsts)
        if self._l.vsp_rev_fetch(n, d, s, z, stream.cuda_stream, -1 if wait is None else int(bool(wait))):
            raise RuntimeError("vramshare_park: fetch: " + self._l.vsp_error().decode())

    def store(self, dst, src, stream=None):
        """dst (a placeholder) <- src (the AMD card's tensor, after the work queued on `stream`); returns when done."""
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        src = src.contiguous()
        n, d, sp, z = self._arrays([dst], [src], self.ptr, lambda t: t.data_ptr(), [src])
        if self._l.vsp_rev_store(n, d, sp, z, s.cuda_stream):
            raise RuntimeError("vramshare_park: store: " + self._l.vsp_error().decode())

    def free(self, t):
        p = self.ptr(t)
        if self._l.vsp_rev_free(p):
            raise RuntimeError("vramshare_park: free: " + self._l.vsp_error().decode())
        self._live.discard(p)

    def live(self):
        return self._l.vsp_rev_live()

    def reserved(self):
        return self._l.vsp_rev_live()

    def vram_free(self):
        v = self._l.vsp_rev_vram_free()
        return None if v == 2**64 - 1 else v

    def reset(self):
        """Every buffer on the NVIDIA card given back (as Park.reset does on the AMD card); placeholders still held
        point at nothing after it."""
        torch.cuda.synchronize(self.device)
        for p in list(self._live):
            self._l.vsp_rev_free(p)
        self._live.clear()

    def close(self):
        """Lets the NVIDIA card go: every buffer given back (reset), then the landing buffer in the AMD card's memory,
        the library's streams and its CUDA context on the NVIDIA card. For a program that decides not to use the card
        after all (it copies slower than system RAM): the context and the landing buffer otherwise stay for the life of
        the process. Returns False with a library built before close() existed (nothing is let go then). The object
        is not usable afterwards."""
        if not hasattr(self._l, "vsp_rev_shutdown"):
            return False
        owner = getattr(self._l, "_vs_nvpark", None)
        if getattr(self, "_closed", False) or (owner is not None and owner() is not self):
            return True                  # closed already, or a newer NvPark has this library now: its state is not ours
        self.reset()
        if self._l.vsp_rev_shutdown():
            raise RuntimeError("vramshare_park: " + self._l.vsp_error().decode())
        self._l.vsp_shutdown()
        self._closed = True
        if _NV_LIBS.get(self.index) is self._l:
            del _NV_LIBS[self.index]     # a later NvPark for this card starts it again (a fresh copy, or the first one)
        return True
