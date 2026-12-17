"""accel.py: the card these examples run on, whatever its vendor.

TYPE is "cuda" for an NVIDIA card (and an AMD card under ROCm's PyTorch, which calls itself cuda) and "xpu" for an
Intel card; mod is torch.cuda or torch.xpu (set_device, synchronize, get_device_name, Stream, stream,
max_memory_allocated). XCCL_DEVICE_TYPE overrides the guess. backend() takes a process-group backend name as the
scripts' --backend does: "vramshare" loads vramshare_pg.py (the bridge called directly: an Intel card with an NVIDIA
card) and registers it.
"""
import os

import torch


def _guess():
    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cuda"  # neither: CUDA's own error follows, as before


TYPE = os.environ.get("XCCL_DEVICE_TYPE") or _guess()
mod = getattr(torch, TYPE)


def device(i=0):
    return torch.device(TYPE, i)


def build():
    v = torch.version
    if getattr(v, "hip", None):
        return f"torch {torch.__version__} hip {v.hip}"
    if TYPE == "xpu":
        return f"torch {torch.__version__} xpu {getattr(v, 'xpu', '?')}"
    return f"torch {torch.__version__} cuda {v.cuda}"


def backend(name):
    if name == "vramshare":
        import vramshare_pg  # noqa: F401  (registers the backend)
    return name
