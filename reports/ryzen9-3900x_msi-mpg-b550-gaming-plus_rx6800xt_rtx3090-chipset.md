# Radeon RX 6800 XT + RTX 3090, MSI MPG B550 GAMING PLUS, the 3090 behind the chipset (works with limits)

**In short:** ComfyUI on the RTX 3090, with the Radeon RX 6800 XT holding the part of the model that does not fit the
3090, through [ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) and VRAMShare's AMD park
library. The Radeon writes the weights into the 3090 at about 2.7 GiB/s, as fast as system RAM reaches it in this
slot. MiniMax H3 (a 34 GB model with a 27 GB text encoder): with 16 GB of RAM, 8 % faster per image; with RAM to
spare, 3 % slower to level. Every image pixel for pixel the same as ComfyUI's own. The 3090 sits in a
PCIe 3.0 x4 slot behind the chipset, so every copy into it, from RAM, disk or the Radeon, is capped at about 3 GB/s.

| | |
|---|---|
| Result | works with limits: correct everywhere; faster only when RAM is short, and only a little in this slot |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset), BIOS 1.E0; IOMMU in passthrough (`iommu=pt`) |
| Cards | Radeon RX 6800 XT 16 GB in the CPU's x16 slot (PCIe 4.0 x16, 16 GB window); RTX 3090 24 GB behind the chipset (PCIe 3.0 x4, 32 GB window), power limit 250 W |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04.1, kernel 7.0.0-48; NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); amdgpu with `amdgpu_nv_peer`, the Radeon kept awake at power level high (docs/amd.md steps 3-4); VRAMShare's park library (`tools/amd/park`); ComfyUI v0.49.0, PyTorch 2.14.1 (CUDA 13.0), ComfyUI-GPU-Offload 0.2.0 (`GPU_OFFLOAD_AMD`); 32 GB of RAM, the models on a Samsung 980 PRO NVMe |
| Who, when | my test machine, 2026-12-17 |

**Result:**

The park library's own test (`tools/amd/park/park_test.py`), the Radeon's memory as CUDA memory of the 3090: 3 GiB
in 18 pieces and odd sizes, every byte right. Copies into the 3090:

| Route | GiB/s |
|---|---|
| the 3090 reads the Radeon (NVIDIA's stock `nvidia-drm`) | 0.53-0.57 |
| the Radeon writes into the 3090 (VRAMShare's `nvidia-drm`) | **2.71**, while the 3090 computes |
| the 3090 writes into the Radeon | 2.92 |
| pinned system RAM into the 3090 (ComfyUI-GPU-Offload's own timing) | 2.5 (2.7 GB/s) |

ComfyUI, MiniMax H3 text to image (an int8 fine-tune of 34 GB, the int8 Qwen3-VL 32B text encoder of 27 GB), 10 steps at
1024x1024, ComfyUI held to the RAM shown by a memory cgroup, the page cache dropped before each row; seconds per image
after the first, every image compared with ComfyUI's own (all identical):

| | ComfyUI alone | The Radeon holding the rest |
|---|---|---|
| 24 GB of RAM | 38.08 / 38.17 (3.04 s per step) | 39.35 / 39.16 (3.12 s per step), 3 % slower |
| 16 GB of RAM | 42.61 / 42.63 (3.4-3.5 s per step), 9.8 GB read from disk per image | **39.45 / 39.16** (3.12 s per step), nothing read once warm: 8 % faster |
| 24 GB, a new prompt each image | 58.22 / 58.44, 60.6 GB read per image | 58.37 / 58.22, 48-49 GB read: level |
| 16 GB, a new prompt each image | 62.87 / 62.73 (3.4-3.5 s per step), 63.0 GB read per image | **57.91 / 58.19** (3.12 s per step), 49.0 GB read: 8 % faster |

With 16 GB of RAM, ComfyUI alone reads part of the per-step weights from disk at every step; with the Radeon it
reads none of them. A new prompt each image also makes the text encoder and the model push each other off the 3090,
and those come back from disk either way (49-63 GB per image). The Radeon holds 15.2 GB, the part of H3 copied into the
3090 at every step. It does not hold copies for model
switches: the park library frees its memory only all at once, and the 16 GB card is full with the 15 GB anyway.

**On the way:** with NVIDIA's stock `nvidia-drm` the 3090 has to read the Radeon itself, across the chipset, at about
0.55 GiB/s: five times slower than RAM. The Radeon writing into the 3090 needs VRAMShare's `nvidia-drm`
([guide.md](../docs/guide.md), steps 6 and 7). The `amdgpu_nv_peer` module built for kernel 7.0.0-44 had to be built
again for -48.

**Not tested:** the 3090 in the CPU slot and the Radeon behind the chipset (the common layout, where RAM reaches the
3090 eight times faster than the Radeon can); ComfyUI's legacy loader with the Radeon (not supported); video models;
long runs (3 images per row).
