# RTX 3090 + Radeon RX 6800 XT, MSI MPG B550 GAMING PLUS, the Radeon behind the chipset (works, no gain)

**In short:** the same two cards as [the 3090-behind-the-chipset report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt_rtx3090-chipset.md),
swapped: the RTX 3090 in the CPU's x16 slot, the Radeon RX 6800 XT behind the B550 chipset, the layout most boards with
one fast slot give you. ComfyUI on the 3090 with the Radeon holding what does not fit, through
[ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) and VRAMShare's AMD park library: every image
pixel for pixel the same as ComfyUI's own, but **no faster**. The Radeon writes into the 3090 at 3.2 GB/s through the
chipset, while system RAM reaches it at 25 GB/s and the NVMe keeps up with ComfyUI's reads: with the Radeon holding
part of MiniMax H3, ComfyUI got 14-34 % slower (2.5x with the Radeon first), even with the disk held to 500 MB/s.
Only with the disk held to a hard disk's speed (200 MB/s) did the Radeon pay: 1.75x faster. ComfyUI-GPU-Offload
0.3.0 detects a card this slow and leaves it out unless the model file is on a hard disk: level with ComfyUI alone.

| | |
|---|---|
| Result | works, no gain: correct everywhere; the Radeon behind the chipset is slower than RAM and the NVMe |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset), BIOS 1.E0; IOMMU in passthrough (`iommu=pt`) |
| Cards | RTX 3090 24 GB in the CPU's x16 slot (PCIe 4.0 x16, 32 GB window), power limit 250 W; Radeon RX 6800 XT 16 GB behind the chipset (PCIe 3.0 x4 when awake, 16 GB window) |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04.1, kernel 7.0.0-48; NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); amdgpu with `amdgpu_nv_peer`, the Radeon kept awake at power level high (docs/amd.md steps 3-4); VRAMShare's park library (`tools/amd/park`); ComfyUI v0.49.0, PyTorch 2.14.1 (CUDA 13.0), ComfyUI-GPU-Offload 0.3.0 (`GPU_OFFLOAD_AMD`); 32 GB of RAM, the models on a Samsung 980 PRO NVMe |
| Who, when | my test machine, 2026-12-17 |

**Result:** copies into the 3090 (ComfyUI-GPU-Offload's own timing): the Radeon writing 3.2 GB/s, pinned system RAM
24.9-25.0 GB/s.

ComfyUI, MiniMax H3 text to image (an int8 fine-tune of 34 GB, the int8 Qwen3-VL 32B text encoder of 27 GB), 10 steps
at 1024x1024, ComfyUI held to the RAM shown by a memory cgroup, the page cache dropped before each row, 6 images per
row (4 where marked). Seconds per image, the median of the images after the first (range); every image compared with
ComfyUI's own, all identical:

| | ComfyUI alone | RAM first, the rest on the Radeon | The Radeon first |
|---|---|---|---|
| 24 GB of RAM | 9.04 (9.03-9.53) | 9.13 (9.04-9.53): level | |
| 16 GB of RAM | **13.73** (13.71-13.81), 9.8 GB read per image | 18.37: 34 % slower | 33.74: 2.5x slower |
| 12 GB of RAM | **20.21**, 60.8 GB read per image | 23.55: 17 % slower | 34.73 |
| 8 GB of RAM (4 images) | **24.60**, 79.2 GB read per image | 30.22: 23 % slower | |
| 16 GB, a new prompt each image (4 images) | **29.78** | 34.86: 17 % slower | |
| 16 GB, the disk held to 500 MB/s (like a SATA SSD) | **29.71** | 34.57: 16 % slower | 33.88: 14 % slower |
| 16 GB, the disk held to 200 MB/s (like a hard disk; 4 images) | 59.19, 9.8 GB read per image | | **33.87**, nothing read: **1.75x faster** |
| **ComfyUI-GPU-Offload 0.3.0, which leaves such a card out**: 16 GB | 13.73 | **13.69** (13.64-13.70): level | |
| the same, the disk held to 500 MB/s | 29.71 | **30.12** (30.10-30.14): level | |

Every step that takes weights from the Radeon costs about 21 s per image against RAM; the disk reads it saves (9.8 GB
per image at 16 GB) take 20 s at 500 MB/s, 49 s at 200 MB/s. The NVMe on the CPU's lanes reads them much faster than that (ComfyUI alone
read 79 GB per image at 8 GB of RAM and still beat the Radeon).

**On the way:** the Radeon's link behind the chipset idles at 2.5 GT/s x1 and comes up to 8 GT/s x4 at power level high
(docs/amd.md step 4), as in the other layout.

**Not tested:** both cards on the CPU's lanes (a board that splits its x16 lanes into x8/x8); a real hard disk; video
models; long runs.
