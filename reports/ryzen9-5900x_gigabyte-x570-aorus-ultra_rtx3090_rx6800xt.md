# RTX 3090 + Radeon RX 6800 XT, Gigabyte X570 AORUS ULTRA, both in slots wired to the CPU (works)

**In short:** ComfyUI on the RTX 3090, with the Radeon RX 6800 XT holding what does not fit in RAM, through
[ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) and VRAMShare's AMD park library. Both
cards sit in slots wired to the CPU (x8/x8, PCIe 4.0), and the Radeon writes into the 3090 at 13.3 GB/s, as fast as
system RAM reaches it (13.4). MiniMax H3 (a 34 GB image model and a 27 GB text encoder): with 12 GB of RAM, 16 s per
image against 39-112 s for ComfyUI alone, and with 8 GB 17 s against 59 s (3.4x); with 16 GB, 7 % faster (1.3x with
the Radeon first, 2.4x with a SATA-SSD-speed disk); with RAM to spare, up to 4 % slower. **With the park library's
single frees the Radeon also holds the copies for model switches (ComfyUI-GPU-Offload 0.4.0): 11.9 s with 12 GB
(4.0x), 11.6 s with 16 GB (as fast as ComfyUI alone with 24 GB), 18.5 s with 8 GB (3.2x), 33 s against 42 s with 32
GB and a new prompt each image (1.25x), level with 24 GB.** 0.3.1's numbers here at 8 GB and with a new prompt each
image (14 s, 24 s, 17 s) were wrong: the Radeon's memory filled, and amdgpu put further copies in system RAM, outside
the test's RAM limit. **The other way round works too:** ComfyUI on the Radeon (ROCm), the 3090 holding what does not
fit, at 13.0 GB/s: level with Qwen Image 2.1, 1.07x with a new prompt each image. Every image made on the 3090 pixel
for pixel the same as ComfyUI's own. The same two cards on a B550 board:
[the 3090 behind the chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt_rtx3090-chipset.md),
[the Radeon behind the chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_rx6800xt-chipset.md).

| | |
|---|---|
| Result | works: correct everywhere; faster when RAM is short |
| CPU | AMD Ryzen 9 5900X, one socket |
| Board | Gigabyte X570 AORUS ULTRA (AMD X570 chipset); IOMMU in passthrough (`iommu=pt`) |
| Cards | RTX 3090 24 GB (ComfyUI's card) in the first CPU slot and Radeon RX 6800 XT 16 GB in the second (x8/x8, PCIe 4.0, 32 GB and 16 GB windows); a second RTX 3090 behind the chipset, hidden from ComfyUI (`--cuda-device`); the 3090s at 250 W |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04, kernel 7.0.0-48; NVIDIA 620.73.04 (open) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); amdgpu with `amdgpu_nv_peer`, the Radeon kept awake at power level high (docs/amd.md steps 3-4); VRAMShare's park library (`tools/amd/park`); ComfyUI v0.49.0, PyTorch 2.14.1 (CUDA 13.0; ROCm 7.14 for ComfyUI on the Radeon), ComfyUI-GPU-Offload 0.3.0, 0.3.1 and 0.4.0 (`GPU_OFFLOAD_AMD`); the models on a Crucial P3 (PCIe 3.0 NVMe) under LUKS and LVM |
| Who, when | my test machine, 2026-12-17; 0.4.0, three cards and ComfyUI on the Radeon 2026-12-18 |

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
| 8 GB of RAM (4 images) | 58.66 | 14.06: wrong (below) | 0.3 GB |
| 16 GB, a new prompt each image (4 images) | 52.19 | 24.35: wrong (below) | 11.4 GB |
| 32 GB, a new prompt each image (4 images) | 41.81 | 17.14: wrong (below) | 0 |

The first image takes longer while the Radeon fills (68-163 s against about 60). Every image identical.

**The 8 GB row and the two rows with a new prompt each image above are wrong.** The Radeon's 16 GB filled up, and
amdgpu then put the further copies in system RAM (GTT) without an error, outside the memory cgroup: those rows ran
with more RAM than their label (with a new prompt each image, about 40 GB of copies sat there). ComfyUI-GPU-Offload
0.4.0 puts no more on the Radeon than its video memory had free at the start, and the park library itself refuses a
piece amdgpu would place in system RAM. **Measured again with 0.4.0** (the Radeon's memory made ahead, so the first
image no longer waits; each copy from the Radeon waits or is queued, picked every 5 s):

| | ComfyUI alone | 0.4.0 | Read from disk per image | First image |
|---|---|---|---|---|
| 24 GB of RAM | 11.59 | 11.55: level | 0 | 59.0 s |
| 16 GB of RAM | 17.25 | **11.57**: 1.49x | 0 | 62.4 s |
| 12 GB of RAM | 47.71 (38.96-111.88) | **11.86**: 4.0x on the median | 0-0.15 GB | 91.1 s |
| 8 GB of RAM (4 images) | 58.66 | **18.54**: 3.2x | 10.0-10.7 GB | 61.9 s |
| 16 GB, a new prompt each image (4 images) | 52.19 | **43.36**: 1.20x | 48.4 GB | 60.8 s |
| 32 GB, a new prompt each image (4 images) | 41.81 | **33.37**: 1.25x | 33.4 GB | 58.4 s |

Every image identical to ComfyUI alone's (30 compared).

**Three cards** (the chipset 3090 shown to ComfyUI too; it reaches the working 3090 at 6.6 GB/s and holds only
copies for model switches): 12 GB 11.84-11.88 s, 16 GB 11.56-11.60 s, level with the Radeon alone; 32 GB with a new
prompt each image 18.9 s against ComfyUI alone's 41.8 (2.2x), nothing read. Every image identical (28 compared).

**ComfyUI on the Radeon, the 3090 holding** (ComfyUI on PyTorch 2.14.1 for ROCm 7.14; VRAMShare's park library the
other way round, `NvPark`: the 3090 writes each weight into the Radeon at 13.0 GB/s). Qwen Image 2.1 bf16 with its
int8 text encoder, 10 steps at 1024x1024 (the Radeon takes 6.1 s per step):

| | ComfyUI alone on the Radeon | With the 3090 holding | Read from disk per image (alone / with the 3090) |
|---|---|---|---|
| 16 GB of RAM | 64.2 | 64.3: level | 0 / 0 |
| 8 GB of RAM | 64.3-66.1 | 64.3-64.7: level | up to 0.8 GB / up to 0.9 GB |
| 16 GB, a new prompt each image (4 images) | 66.3-69.2 | **62.2-65.1** once filled: 1.07x | 10.7 GB / 0 |

On ROCm two runs of ComfyUI alone already differ slightly (0.04-0.06 of 255 on average, 10-15 % of the pixels); the
images with the 3090 holding differ from them by no more.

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
