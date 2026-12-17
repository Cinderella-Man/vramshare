# Radeon RX 6800 XT + RTX 3090, MSI MPG B550 GAMING PLUS, the 3090 behind the chipset (works with limits)

**In short:** ComfyUI on the RTX 3090, with the Radeon RX 6800 XT holding the part of the model that does not fit the
3090, through [ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) and VRAMShare's AMD park
library. The Radeon writes the weights into the 3090 at about 2.7 GiB/s, as fast as system RAM reaches it in this
slot. MiniMax H3 (a 34 GB model with a 27 GB text encoder): with 8-16 GB of RAM, 7-9 % faster per image and little or
nothing read from disk; with a disk as slow as a SATA SSD, 1.2-1.4x faster; with RAM to spare, level (RAM first, the add-on's default; 4 % slower with the Radeon first);
a model that fits the 3090, no change. Every image pixel for pixel the same as ComfyUI's own. The 3090 sits in a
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
1024x1024, ComfyUI held to the RAM shown by a memory cgroup, the page cache dropped before each row, 6 images per row
(4 for 30 steps and 1536x1536). ComfyUI on NVIDIA cannot use the Radeon, so ComfyUI alone is its best on this machine
(its `--disable-fast-disk` was slower: 58.3 s per image at 16 GB). Seconds per image, the median of the images after
the first (range); every image compared with ComfyUI's own, all identical:

| | ComfyUI alone | The Radeon holding the rest |
|---|---|---|
| 24 GB of RAM | 37.60 (37.38-38.23), 2.97 s per step | 39.14 (39.13-39.40), 3.12 s per step: 4 % slower |
| 16 GB of RAM | 42.15 (41.90-42.34), 3.46 s per step, 9.8 GB read from disk per image | **39.14** (39.09-39.41), 3.11 s per step, nothing read: 7 % faster |
| 12 GB of RAM | 43.67 (43.62-43.71), 60.8 GB read per image | **39.75** (39.68-39.77), 9.9 GB read: 9 % faster |
| 24 GB, a new prompt each image | 58.65 (58.64-58.67), 60.1 GB read per image | 58.19 (58.13-58.23), 47.7 GB read: level |
| 16 GB, a new prompt each image | 62.93 (62.68-63.00), 63.0 GB read per image | **58.03** (57.98-58.21), 49.0 GB read: 8 % faster |
| 16 GB, 30 steps | 111.31 (111.30-111.64) | **101.62** (101.45-101.65): 9 % faster |
| 16 GB, 30 steps, a new prompt each image | 132.12 (131.75-132.36) | **120.50** (120.46-120.65): 9 % faster |
| 16 GB, 1536x1536 | 49.12 (48.77-49.13) | **44.74** (44.73-45.15): 9 % faster |
| 8 GB of RAM | 43.64 (43.63-43.77), **79 GB read per image** | **39.74** (39.72-39.76), 9.9 GB read: 9 % faster |
| **16 GB, a slow disk** (reads capped at 500 MB/s, like a SATA SSD) | 55.87 (55.68-56.20), 9.8 GB read | **39.26** (39.21-44.15), nothing read: **1.42x faster** |
| 16 GB, a slow disk, a new prompt each image | 160.00 (159.98-160.18), 63.0 GB read | **133.57** (133.49-133.57), 49.5 GB read: 1.20x faster |
| 24 GB, RAM first (ComfyUI-GPU-Offload 0.3.0's default; the Radeon holds only what RAM cannot) | 37.60 | 38.18 (38.08-38.20): level |
| 12 GB, RAM first | 43.67 | **38.63** (38.58-38.68): 12 % faster |
| 16 GB, RAM first | 42.15 | 39.07 (38.80-39.10): 7 % faster |
| 16 GB, a slow disk, RAM first | 55.87 | 52.17 (52.16-52.22): 7 % faster (the Radeon first: 1.42x) |
| 16 GB, the 3090 reading the Radeon (NVIDIA's stock `nvidia-drm`) | 42.15 | 67.80 (67.11-68.06), 6.08 s per step: 1.6x slower |

Qwen Image 2.1 bf16 (14 GB, fits the 3090), 25 steps, 16 GB of RAM: 29.05 s per image either way, images identical:
the Radeon changes nothing when the model fits. On a 12 GB card (12 GiB of the 3090 held by another process), where the 5 GB that does not fit stays in RAM even at 10 GB, the Radeon is 8 % slower: 57.7 s alone against 62.4 s at 16 GB, 57.7 against 62.3 at 10 GB (2.2 against 2.4 s per step). The Radeon's copy holds ComfyUI's thread until it is done, while a copy from RAM lets it queue the next layers.

With 16 GB of RAM or less, ComfyUI alone reads part of the per-step weights from disk at every step; with the Radeon it
reads none of them (12 GB: a tenth). A new prompt each image also makes the text encoder and the model push each
other off the 3090, and those come back from disk either way (48-63 GB per image). The Radeon holds 15.2 GB, the part of
H3 copied into the 3090 at every step. It does not hold copies for model switches: the park library frees its memory
only all at once, and the 16 GB card is full with the 15 GB anyway.

**On the way:** with NVIDIA's stock `nvidia-drm` the 3090 has to read the Radeon itself, across the chipset, at about
0.55 GiB/s: five times slower than RAM. The Radeon writing into the 3090 needs VRAMShare's `nvidia-drm`
([guide.md](../docs/guide.md), steps 6 and 7). The `amdgpu_nv_peer` module built for kernel 7.0.0-44 had to be built
again for -48.

**Not tested:** the 3090 in the CPU slot and the Radeon behind the chipset (the common layout, where RAM reaches the
3090 eight times faster than the Radeon can); ComfyUI's legacy loader with the Radeon (not supported); video models;
both cards on the CPU's lanes (a reader's AM5 board measured the NVIDIA card reading the Radeon at 13 GB/s with
VRAMShare's copy test, as fast as RAM; ComfyUI not run there).
