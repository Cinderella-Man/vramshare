# RTX 3060 + RTX 3090, MSI MPG B550 GAMING PLUS, the 3090 behind the chipset (works)

**In short:** an RTX 3060 and an RTX 3090 on NVIDIA's own driver, the 3090 in the chipset slot. Through VRAMShare's
CUDA layer they share memory both ways and copy 3090 -> 3060 at 3.3 GB/s, against 2.8 GB/s for NVIDIA's own copy
through system RAM, every word checked. In ComfyUI, with the RTX 3060 making the images and the 3090 holding what does
not fit ([ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload)), there is no gain: the 3090's
copies through this chipset come slower than ComfyUI's own reads from the NVMe, so ComfyUI-GPU-Offload 0.4.2 leaves
it out and runs level with ComfyUI alone. Every image the same as ComfyUI alone's.

| | |
|---|---|
| Result | works: memory sharing and copies right both ways, faster than system RAM; ComfyUI no faster on this board |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset), BIOS 1.E0; IOMMU in passthrough (`iommu=pt`) |
| Cards | RTX 3060 12 GB in the CPU slot (PCIe 4.0 x16); RTX 3090 24 GB in the chipset slot (PCIe 3.0 x4), power limit 250 W |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04.1, kernel 7.0.0-48; NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); VRAMShare's CUDA layer from main, 2026-12-18 (`tools/cuda-layer`, `VRAMSHARE_CUDA_IPC=1`); ComfyUI v0.49.0, PyTorch 2.14.1 (CUDA 13.0), ComfyUI-GPU-Offload 0.4.1 and 0.4.2's code; 32 GB of RAM, the models on a Samsung 980 PRO NVMe |
| Who, when | my test machine, 2026-12-18 |

**Result:**

The CUDA layer's own check (`tools/cuda-layer/check.sh`): sharing 3090 -> 3060 and 3060 -> 3090, 10 rounds of 64 MiB
each, 0 wrong; `cudaIpc` both ways, 10 rounds, 0 wrong; copies 3090 -> 3060, 1,522,951,830 bytes checked, 0 wrong.
Copy speed 3090 -> 3060 at 16 MiB: **3.3 GB/s through the layer, 2.8 GB/s NVIDIA's own** (through system RAM). The
3090's PCIe 3.0 x4 link through the chipset sets that speed.

ComfyUI, MiniMax H3 text to image (34 GB model, 27 GB text encoder, both int8), 10 steps at 1024x1024, ComfyUI on the
RTX 3060 (`--default-device 1`), the page cache dropped before each row. Seconds per image after the first:

| | ComfyUI alone | ComfyUI-GPU-Offload 0.4.1 | 0.4.2 |
|---|---|---|---|
| 32 GB of RAM | 22.73-22.94 | 57.63-59.73 | **22.62-22.65** |
| 32 GB, a new prompt each image | 42.74-44.26 | 80.51-80.73 | **43.32-43.55** |
| 16 GB of RAM | 51.92-52.03 | 161.97-165.96 | **52.80-52.84** |

While ComfyUI works, the 3090's copies into the 3060 come at about 1.5 GB/s (the 3060's link is busy with ComfyUI's
own copies), and this NVMe gives ComfyUI the same weights at 3.4-3.8 GB/s. 0.4.1 still fed the 3060 from the 3090 at
every step; 0.4.2 times the copies and leaves a card slower than the disk out. With the add-on off, the layer loaded
costs nothing (22.64-22.70 s). The full write-up, with ComfyUI's own options beside it:
[ComfyUI-GPU-Offload's report](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload/blob/main/reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx3090-chipset.md).

**On the way:** nothing failed. Without the layer, NVIDIA's own driver refuses the copy ComfyUI-GPU-Offload asks for
between these cards ("invalid argument").

**Not tested:** copies 3060 -> 3090 timed; NCCL (`check.sh`'s NCCL check needs a Python with PyTorch, not given);
llama.cpp and vLLM on this pair; the same pair with CUDA P2P (the P2P guide's patched driver).
