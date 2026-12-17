# RTX 3060 + Radeon RX 6800 XT, the Radeon behind the chipset (works)

**In short:** two runs on an RTX 3060 12 GB and a Radeon RX 6800 XT 16 GB in a machine with 8 GB of RAM. SeedVR2's 7B
video model (15.6 GB) fits neither card nor RAM: parked on the Radeon, which writes each block into the RTX 3060 when it
is needed, the upscaling ran at the RTX 3060's own speed (19.3 s per batch), as fast as from a PCIe 4.0 NVMe. And
musubi-tuner trained one Wan LoRA on both cards together at 1.76 times the RTX 3060 alone, with the same weights on
both, bit for bit.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3060 12 GB on the CPU slot's splitter (PCIe 3.0 x4); Radeon RX 6800 XT 16 GB in the chipset slot (PCIe 3.0 x4); 8 GB of RAM, 4 GB of swap; an RTX 3090 on the splitter for the comparison of the first run |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | Ubuntu 26.04, kernel 7.0.0-44, NVIDIA's closed 580.178.04 (with VRAMShare's `nvidia-drm` for SeedVR2, with its own for the training); `amdgpu_nv_peer`; PyTorch 2.14.1; ComfyUI's SeedVR2 node; musubi-tuner |
| Who, when | my test rig, 2026-12-11 and 2026-12-12 |

**Result:** two runs below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="rtx-3060-rx-6800-xt-seedvr2"></a>
## RTX 3060 + Radeon RX 6800 XT: SeedVR2's model parked on the Radeon (works)

**In short:** SeedVR2, ComfyUI's video upscaler, with its 7B model (15.6 GB of weights) on an RTX 3060 12 GB in a
machine with 8 GB of RAM: the model fits neither. With its blocks parked on a Radeon RX 6800 XT and the Radeon writing
each one into the RTX 3060 when it is needed, the upscaling took 19.3 s per batch, the 3060's own speed. Streamed from
a PCIe 4.0 NVMe it took 20.0 s, a tie; from an RTX 3090 on NVIDIA's own driver 29.2 s. Every output was the same, bit
for bit.

| | |
|---|---|
| Cards | RTX 3060 12 GB on the CPU slot's x4x4x4x4 splitter (PCIe 3.0 x4), doing the work; Radeon RX 6800 XT 16 GB behind the chipset (PCIe 3.0 x4), holding the blocks; an RTX 3090 on the splitter for the comparison |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB of RAM, 4 GB of swap, an NVMe SSD |
| Software | Ubuntu 26.04, kernel 7.0.0-44, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` (peer_vidmem_dmabuf=1, for the Radeon writing); `amdgpu_nv_peer`; Mesa's RADV; PyTorch 2.14.1; ComfyUI 0.48.0 with SeedVR2 `f736211` and [my four patches](https://github.com/Cinderella-Man/patches/tree/main/numz/ComfyUI-SeedVR2_VideoUpscaler); [`tools/amd/park`](../docs/amd.md#park-a-models-weights-on-the-amd-card) |
| Who, when | my test machine, 2026-12-11 |

**Result.** A 480x272 clip upscaled to 720p, 33 frames per batch, all 36 blocks swapped, VAE in 512 px tiles, the
model loaded while the VAE encodes (patch 0002). Seconds:

| Blocks held by | upscaling | whole run | 99 frames: upscaling / whole run |
|---|---|---|---|
| **the RX 6800 XT, written into the RTX 3060 by the Radeon** | **19.3, 19.4, 19.3** | **103, 104, 103** | **57.3 / 287** |
| **the NVMe (a PCIe 4.0 Samsung 980 PRO), memory-mapped** | **19.9, 20.0** | **102, 103** | **59.4 / 286** |
| the RTX 3090, NVIDIA's own driver (copies staged through RAM) | 29.2, 29.2 | 112, 112 | 87.5 / 315 |
| the RX 6800 XT, read by the RTX 3060 | 33.8 | 118 | |

- **The RTX 3060's own computation takes about 19 s per batch.** The Radeon writing the blocks and the NVMe streaming
  them both deliver in time: a tie on this machine. The RTX 3090 on NVIDIA's driver and the 3060 reading the Radeon
  keep it waiting. With an RTX 3090 you would rather run SeedVR2 on the 3090 itself.
- **Where the AMD card pays**: a machine without a fast NVMe. The model needs about 0.8 GB/s of reads for the 3060's
  computing; a SATA SSD gives about 0.5. Not measured.
- **Reading across the chipset is slow, writing is not**: the RTX 3060 read the Radeon's memory at 1.04 GiB/s, the
  Radeon wrote into the RTX 3060 at 2.98 GiB/s (`park_test.py`, a block's 465 MiB; every byte checked). Under the
  3060's own load a block's reads took 748 ms, the Radeon's writes 584 ms, the 3060's matmuls 558.
- **Both fast rows need my SeedVR2 patches**: SeedVR2 as released copies every block back into RAM after it runs,
  more than 8 GB of RAM can hold (not tried), and streams nothing ahead. The Radeon row needs patch 0003 and this
  repository's library.
- **Checks**: every output video the same, bit for bit, whichever place held the blocks (md5 2014c393 at 33 frames,
  a66e02c9 at 99). 0 driver errors (Xid), 0 GPU faults, no kernel oops.

**On the way:**
- The model did not load at all, with any offload device: SeedVR2 maps the 16.5 GB model file whole, which Linux
  refuses on 8 GB of RAM and 4 GB of swap by default. Every run here used `vm.overcommit_memory=1` (the file is only
  read).
- At first the RTX 3060 read the parked blocks itself: 34 s per batch. Locking its clocks changed nothing (it stayed
  at PCIe 3.0); reads crossing the chipset are slow. The Radeon writing instead brought it to 19.3.
- **The NVMe row was first measured at 28.5 s, and the Radeon at 32 % less time: that was my patch's fault.** My
  BlockSwap prefetch issued the file's copies from the main thread, where CUDA's copy from pageable memory held back
  the computation, though the drive reads the file at 5.7 GB/s. With the copies issued from a worker thread through
  pinned buffers (patch 0001 as published now), the NVMe reaches the 3060's own speed too. The first numbers were
  published for a few hours on 2026-12-11.
- SeedVR2's decoding at 720p in its default 1024 px tiles ran the RTX 3060 out of memory: 512 px tiles.
- A 99-frame run with the Radeon ended at about 640 MB of free RAM, 1 GB less than with the RTX 3090 holding the
  blocks. Not explained yet.

**Not tested:** the Radeon on CPU lanes; other models or programs; ComfyUI's own interface (the command line runs the
same code); another AMD card; a machine with more RAM (where RAM itself would hold the model).

<a id="rtx-3060-rx-6800-xt-musubi"></a>
## RTX 3060 + Radeon RX 6800 XT: one LoRA training job on both cards (works)

**In short:** musubi-tuner trained one Wan LoRA on an RTX 3060 and a Radeon RX 6800 XT together, each card on its own
share of the images, at 1.76 times the speed of the RTX 3060 alone. Both cards ended with the same weights, bit for
bit. With the faster card computing 7 images per update and the RX 6800 XT 6, the pair reached 95 % of the two cards'
speeds added together.

| | |
|---|---|
| Cards | RTX 3060 12 GB on the CPU slot's x4x4x4x4 splitter (PCIe 3.0 x4, 100 W power cap), rank 0; Radeon RX 6800 XT 16 GB behind the chipset (PCIe 3.0 x4), rank 1 |
| Board | as the sixteenth: MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB of RAM |
| Software | NVIDIA's closed 580.178.04 with its own `nvidia-drm` (so the data went through system RAM); this repository's library for PyTorch across both vendors, built from `main` as [amd.md step 1](../docs/amd.md#pytorch-and-vllm-step-1) says; PyTorch 2.14.1 (CUDA 13.0) on the RTX 3060, AMD's `rocm/pytorch` 2.15.0 image (ROCm 10.2) on the RX 6800 XT; musubi-tuner `f8a1b03` with [two patches](https://github.com/Cinderella-Man/patches/tree/main/kohya-ss/musubi-tuner) and their `musubi_pair.py`, started by `examples/run-pair.sh` |
| Who, when | my test machine, 2026-12-12 |

**Result.** A Wan 2.1 T2V 1.3B LoRA (rank 32, fp16, 16 images at 480x272, latents and text cached, gradient
checkpointing). Images per second, from the step times of steps 10 to 24:

| | Images per update | Images per second | vs the RTX 3060 alone |
|---|---|---|---|
| RTX 3060 alone | 5.3 | 2.41 | 1.00x |
| RX 6800 XT alone, fp16 | 5.3 | 2.02 | 0.84x |
| RX 6800 XT alone, bf16 | 1 | 0.71 | 0.30x |
| both, gradients exchanged after every image (1 + 1) | 2 | 2.82 | 1.17x |
| both, 4 + 4 | 8 | 3.86 | 1.60x |
| both, 6 + 6 | 12 | 4.00 | 1.66x |
| **both, 7 on the RTX 3060 + 6 on the RX 6800 XT** (two runs) | 13 | **4.23** | **1.76x** |
| both, 8 + 7 | 15 | 4.29 | 1.78x |

- **Checks:** at the end of every run on both cards, each card printed a checksum of its LoRA's weights. The two were
  the same in every run (`sha256` of all 600 tensors). 0 driver errors (Xid), 0 GPU faults, no kernel oops.
- **Why 7 and 6:** alone, the RTX 3060 took 0.41 s an image and the RX 6800 XT 0.50. With the same count on each, the
  RTX 3060 waits for the RX 6800 XT every update; with counts in the ratio of their speeds, neither waits. Each card's
  gradient is weighted by its share, so every update is the mean over all 13 images.
- **The exchange is cheap here.** It goes through system RAM, about 0.1 s per update; with 4 images or more per card
  per update it costs a few percent. A packed exchange of all 600 gradients at once was no faster than one call each.
- **RAM:** each card's training took about 2 GB of RAM with `--max_data_loader_n_workers 0`; both together left at
  least 2.5 GB of the 8 GB free.

**On the way:**
- The RX 6800 XT computed bf16 2.5 times slower than fp16 (RX 6000 cards have no fast bf16), so both cards trained in
  fp16. musubi-tuner's Wan trainer takes its precision from the model file: an fp16 copy of the bf16 file.
- The first uneven runs stopped with `Invalid mt19937 state`. accelerate shares the random state between the cards at
  the start of every pass over the data. With uneven counts the cards start their passes at different steps, and
  that share met a gradient exchange. The patch turns it off in this mode, and trains as one pass that cycles through
  the data, so the cards' other shared steps line up too.
- musubi-tuner forces an update at the end of each pass over the data. With 16 images and 7 per update, the RTX 3060
  alone made updates of 5.3 images on average, so its speed is counted per image.

**Not tested:** VRAMShare's direct route between the cards (VRAMShare's `nvidia-drm` was not loaded); an RTX 3060
without the power cap (faster alone, so a smaller gain); other models than Wan 2.1 1.3B; a larger dataset; video
datasets; FSDP; another AMD card.
