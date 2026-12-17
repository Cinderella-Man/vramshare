# RTX 3090 + Radeon RX 6800 XT, Gigabyte X570 AORUS ULTRA, both in slots wired to the CPU (works)

**In short:** ComfyUI on the RTX 3090, with the Radeon RX 6800 XT holding what does not fit in RAM, through
[ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) and VRAMShare's AMD park library. Both
cards sit in slots wired to the CPU (x8/x8, PCIe 4.0), and the Radeon writes into the 3090 at 13.3 GB/s, as fast as
system RAM reaches it (13.4). MiniMax H3 (a 34 GB image model and a 27 GB text encoder): with 12 GB of RAM, 16 s per
image against 39-112 s for ComfyUI alone, and with 8 GB 17 s against 59 s (3.4x); with 16 GB, 7 % faster (1.3x with
the Radeon first, 2.4x with a SATA-SSD-speed disk); with RAM to spare, up to 4 % slower. **With the park library's
single frees (ComfyUI-GPU-Offload 0.3.1) the Radeon also holds the copies for model switches: 14 s with 8 GB (4.2x),
12 s with 12 GB (3.9x), 11.8 s with 16 GB (as fast as ComfyUI alone with 24 GB), 17 s against 42 s with 32 GB and a
new prompt each image (2.4x), level with 24 GB.** Every image pixel for pixel the same as ComfyUI's own. The same two cards on a B550 board:
[the 3090 behind the chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt_rtx3090-chipset.md),
[the Radeon behind the chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_rx6800xt-chipset.md).

| | |
|---|---|
| Result | works: correct everywhere; faster when RAM is short |
| CPU | AMD Ryzen 9 5900X, one socket |
| Board | Gigabyte X570 AORUS ULTRA (AMD X570 chipset); IOMMU in passthrough (`iommu=pt`) |
| Cards | RTX 3090 24 GB (ComfyUI's card) in the first CPU slot and Radeon RX 6800 XT 16 GB in the second (x8/x8, PCIe 4.0, 32 GB and 16 GB windows); a second RTX 3090 behind the chipset, hidden from ComfyUI (`--cuda-device`); the 3090s at 250 W |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04, kernel 7.0.0-48; NVIDIA 620.73.04 (open) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); amdgpu with `amdgpu_nv_peer`, the Radeon kept awake at power level high (docs/amd.md steps 3-4); VRAMShare's park library (`tools/amd/park`); ComfyUI v0.49.0, PyTorch 2.14.1 (CUDA 13.0), ComfyUI-GPU-Offload 0.3.0 (`GPU_OFFLOAD_AMD`); the models on a Crucial P3 (PCIe 3.0 NVMe) under LUKS and LVM |
| Who, when | my test machine, 2026-12-17 |

**Result:** ComfyUI, MiniMax H3 text to image (an int8 fine-tune of 34 GB, the int8 Qwen3-VL 32B text encoder of
27 GB), 10 steps at 1024x1024, ComfyUI held to the RAM shown by a memory cgroup, the page cache dropped before each row,
6 images per row (4 where marked). Seconds per image, the median of the images after the first (range); every image
compared with ComfyUI's own, all identical:

| | ComfyUI alone | RAM first, the rest on the Radeon (the add-on's default) | The Radeon first |
|---|---|---|---|
| 24 GB of RAM | **11.59** | 12.04: 4 % slower | |
| 16 GB of RAM | 17.25, 9.8 GB read from disk per image | 16.04: 7 % faster | **13.03**, nothing read: 1.32x |
| 12 GB of RAM | 47.71 (38.96-111.88), 60.8 GB read per image | **16.21**: 2.9x on the median | 26.56 (17.04-36.07) |
| **8 GB of RAM** (4 images) | 58.66, **96 GB read per image** | **17.04: 3.4x** | 17.05 |
| 16 GB, a new prompt each image (4 images) | 52.19 | 49.70: 5 % faster | **42.94: 1.22x** |
| 32 GB, a new prompt each image (4 images) | **41.81** | 41.81: level | 42.90: 3 % slower |
| 16 GB, the disk held to 500 MB/s (4 images) | 30.61 | 29.56: 3 % faster | **13.04**, nothing read: **2.35x** |

**With single frees** (VRAMShare's park library `Park.free`, ComfyUI-GPU-Offload 0.3.1: the Radeon also holds the
copies for model switches; park_test.py's step 5 passed on this machine, 9 of 18 buffers freed and their room reused):

| | ComfyUI alone | 0.3.1 | Read from disk per image |
|---|---|---|---|
| 24 GB of RAM | 11.59 | **11.68**: level | 0 |
| 16 GB of RAM | 17.25 | **11.79**: 1.46x | 0 |
| 12 GB of RAM | 47.71 (38.96-111.88) | **12.10**: 3.9x on the median | 0 |
| 8 GB of RAM (4 images) | 58.66 | **14.06**: 4.2x | 0.3 GB |
| 16 GB, a new prompt each image (4 images) | 52.19 | **24.35**: 2.1x | 11.4 GB |
| 32 GB, a new prompt each image (4 images) | 41.81 | **17.14**: 2.4x | 0 |

The first image takes longer while the Radeon fills (68-163 s against about 60). Every image identical.

With 12 GB ComfyUI alone gets uneven: read once a second, the disk gave 1.6-1.8 GB/s at 55-60 % busy during the model
load, and 0.35-0.40 GB/s at 87-89 % busy during its slowest image (the page cache, short of RAM, re-reading in small
pieces). With the Radeon holding what RAM cannot, every image takes the same time. The disk's top speed through the
same layers: 2.6-3.2 GB/s read direct, 0.6 GB/s through the page cache (GNU dd); on a faster, unencrypted disk ComfyUI
alone reads faster and the gains get smaller.

**On the way:** the first boot after the card moved failed in amdgpu ("Failed to process memory training", the
card's memory training timed out); reseating its two 8-pin power cables fixed it. The bench script started ComfyUI
with `--default-device`, which rewrites `CUDA_VISIBLE_DEVICES` to every card: ComfyUI's own `--cuda-device` hid the
third card.

**Not tested:** an unencrypted or faster disk; video models; long runs.
