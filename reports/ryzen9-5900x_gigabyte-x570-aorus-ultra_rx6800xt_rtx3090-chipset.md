# Radeon RX 6800 XT + RTX 3090, Gigabyte X570 AORUS ULTRA, the 3090 behind the chipset (works)

**In short:** ComfyUI on an RTX 3090 in the chipset slot, with the Radeon RX 6800 XT in a CPU slot holding what does not
fit in RAM. The chipset's x4 link caps every copy into the 3090 at about 6.5 GB/s, from RAM and from the Radeon alike,
so the Radeon helps where it saves reads from the disk. MiniMax H3: with 12 GB of RAM 20.6 s per image against 38.9 s
for ComfyUI alone (1.9x), with 16 GB 19.7 s against 25.7 s (1.3x), with 32 GB and a new prompt each image 42.2 s against
49.3 s (1.17x). The other way round, ComfyUI on the Radeon with this 3090 holding, works and is level: the 3090 writes
into the Radeon slower than RAM does, so it holds nothing unless told to, and the Radeon's own computing sets the pace.
Every image with ComfyUI on the 3090 identical to ComfyUI alone's (15 compared); with ComfyUI on the Radeon the images
differ from ComfyUI alone's by 0.03 of 255 on average, as two runs of ComfyUI alone on ROCm already do. Training
across both cards through VRAMShare's NCCL bridge runs card to card here, steps about 30 % shorter than through system RAM
([below](#the-nccl-bridge-behind-the-chipset)).

| | |
|---|---|
| Result | works: faster when RAM is short (ComfyUI on the 3090); level (ComfyUI on the Radeon) |
| CPU | AMD Ryzen 9 5900X, one socket |
| Board | Gigabyte X570 AORUS ULTRA (AMD X570 chipset); IOMMU in passthrough (`iommu=pt`) |
| Cards | RTX 3090 24 GB behind the chipset (PCIe 4.0 x4, 32 GB window), power limit 250 W; Radeon RX 6800 XT 16 GB in the second CPU slot (PCIe 4.0 x8, 16 GB window). The machine's other RTX 3090 (first CPU slot) hidden from ComfyUI (`--cuda-device`) in these rows |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04, kernel 7.0.0-48; NVIDIA 620.73.04 (open, with the P2P guide's patch) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); amdgpu with `amdgpu_nv_peer`, the Radeon kept awake at power level high; VRAMShare's park library (`tools/amd/park`, 2026-12-18 evening); ComfyUI v0.49.0, PyTorch 2.14.1 (CUDA 13.0; ROCm 7.14 for ComfyUI on the Radeon); ComfyUI-GPU-Offload 0.4.0 and 0.4.1's code; the models on a Crucial P3 (PCIe 3.0 NVMe) under LUKS and LVM |
| Who, when | my test machine, 2026-12-18 |

**Result, ComfyUI on the 3090:** MiniMax H3 text to image (an int8 fine-tune of 34 GB, the int8 Qwen3-VL 32B text
encoder of 27 GB), 10 steps at 1024x1024, ComfyUI held to the RAM shown by a memory cgroup, the page cache dropped
before each row. Seconds per image after the first:

| | ComfyUI alone | The Radeon holding |
|---|---|---|
| 16 GB of RAM | 25.72 / 25.64 / 25.68, 9.8 GB read from disk per image | 24.57, then **19.72 / 19.77**, nothing read: 1.30x |
| 12 GB of RAM | 38.92 / 38.90 / 38.83, 60.9 GB read per image | 25.16, then **20.57 / 20.58**, nothing read: 1.89x |
| 32 GB, a new prompt each image | 49.31 / 49.31, 49.6 GB read | **42.15 / 42.17**, 33.5 GB read: 1.17x |

ComfyUI-GPU-Offload's own timing: the Radeon writes into this 3090 at 6.5 GB/s, pinned RAM at 6.4 GB/s. Both cross the
chipset's x4 link, so the Radeon is not faster than RAM here; its gain is the disk reads it saves (the copies for model
switches: 16 GB of them on the Radeon with a new prompt each image). The first image after ComfyUI starts took 150 s
alone and 152 s with the Radeon; on the machine's CPU-slot 3090 the same first image takes about 60 s.

With the CPU-slot 3090 holding as well (both other cards shown to ComfyUI), 12 GB of RAM: 24.63, 21.55, 20.60 s,
the same as with the Radeon alone. The CPU-slot 3090 writes into the chipset card at only 3.6 GB/s, so ComfyUI-GPU-Offload
leaves the per-step copies to RAM and the Radeon ([the two 3090s alone](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload/blob/main/reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rtx3090-chipset.md)).

**Result, ComfyUI on the Radeon** (ROCm 7.14, Qwen Image 2.1 bf16 with its int8 text encoder, 1024x1024; this 3090
the only NVIDIA card holding, `VRAMSHARE_PARK_NVIDIA=0`):

| | Seconds per image after the first |
|---|---|
| ComfyUI alone, 8 GB of RAM | 64.62 / 64.27 |
| The 3090 holding, 16 GB of RAM (it holds nothing: slower than RAM) | 64.21 / 64.20 |
| The 3090 holding, 8 GB, told to (`GPU_OFFLOAD_RAM_FIRST=0`): 4.2 GB on it | 64.82 / 64.77 |

The 3090 writes into the Radeon at 6.6 GB/s, below RAM's 14 GB/s, so by default it holds nothing, as a Radeon behind a
chipset does for an NVIDIA card. Told to hold, it carries 4.2 GB at the same speed: the Radeon computes a step in about
6 s, which hides the copies.

<a id="the-nccl-bridge-behind-the-chipset"></a>
**The NCCL bridge behind the chipset** (2026-12-19 and 20; `xccl_test` from `tools/amd/nccl-bridge`, 1,106 checks per
side, 0 wrong in every run; `amdgpu_nv_peer` loaded, the Radeon at power level high, the 3090 at its 250 W limit). The
bridge's `auto` took system RAM on this layout: on the one machine measured before (a B550 board, whose chipset is
linked to the CPU at PCIe 3.0, an RTX 3080 behind it and a Radeon RX 470) the Radeon's writes into the NVIDIA card were
the slower path. Behind this X570 chipset, linked at PCIe 4.0 (x4), they are the faster one at every size. All-reduce
fp32 in place, GB/s, two or three runs each:

| Size | system RAM (`auto`'s choice before) | card to card, one chunk per channel | card to card, the new chunks (`auto` now) |
|---|---|---|---|
| 4 B | 16.4-16.5 us | 15.0 us | 14.9-15.0 us |
| 64 KiB | 1.67 | 1.90-1.91 | 1.91 |
| 256 KiB | 2.59-2.60 | 3.65 | 3.65 |
| 1 MiB | 3.04 | 4.23 | 4.28-4.29 |
| 4 MiB | 3.17-3.18 | 4.41 | **5.17-5.22** |
| 16 MiB | 3.20-3.21 | 4.46 | **5.70-5.72** |
| 64 MiB | 3.67-3.70 | 5.15-5.19 | **5.92-5.97** |
| 256 MiB | 3.98-4.04 | 5.46-5.61 | **6.00** |

DDP training (`train_check.py`, 42 M parameters; PyTorch 2.14.0 for CUDA 13.0 on the 3090, 2.14.0 for ROCm in the
image `tools/vllm-rocm-build` makes on the Radeon), median step on the 3090 / the Radeon, two runs each: **through
system RAM 52.20 / 49.76 and 51.45 / 49.20 ms; card to card with the new chunks 36.55 / 34.24 and 36.71 / 34.29 ms,
29-31 % shorter**, the parameters equal on both cards every time. So `auto` now takes system RAM behind a chipset only
when the chipset's link to the CPU runs below 16 GT/s (PCIe 4.0); this one runs at 16 GT/s, and `auto` goes card to
card.

Card to card, DDP sending its gradients in bf16 (`train_check.py --compress bf16`, PyTorch's own
`bf16_compress_hook`: half the bytes on the link) took **26.64 / 24.29 and 26.19 / 24.21 ms against 36.71 / 34.28 and
36.66 / 34.22 ms in fp32, 28-29 % shorter**, the parameters equal on both cards. The x4 link gains more than the 3090
on CPU lanes beside it (17-20 % there). Syncing every fourth micro-batch (`--accum 4`: four times the rows per optimizer
step) took 50.96 / 44.42 and 50.04 / 44.00 ms a step: 10,047-10,232 rows a second on the 3090 against 3,487-3,491 in
fp32, every batch synced (2.9x; a change to the training, so a choice, not a free gain).

FSDP2 (`--mode fsdp`) with `--compress bf16` (`MixedPrecisionPolicy(reduce_dtype=bf16)`; the parameters are still
gathered in fp32): **45.07 / 42.40 and 42.39 / 39.40 ms against 48.76 / 45.94 and 50.30 / 47.58 ms, 8-16 % shorter**
(the runs varied more here). With four micro-batches a step, FSDP2 now reduce-scatters once, after the last
(`set_requires_gradient_sync`; before, after each): **159.96 / 153.25 and 160.24 / 153.92 ms against 192.40 / 186.21
and 211.05 / 204.91 ms, 17-24 % shorter**. The gathered parameters equal on both cards every time.

A real model, DDP across both cards: [train_gpt.py](../tools/nccl-bench/train_gpt.py) (a GPT-2-style decoder, fp16
autocast with a GradScaler, 1,024-token sequences, synthetic tokens) with `--compress bf16`. The 125M model, 4
sequences a micro-batch: **330.8 and 331.8 ms a step against 356.2 and 356.7 ms in fp32, 7 % shorter**. The 350M model,
2 sequences a micro-batch (4 did not fit in the Radeon's 16 GB): **577.4 and 578.7 against 622.3 and 621.7 ms with
AdamW, 509.1 and 504.2 against 548.9 and 550.1 ms with SGD, 7-8 % shorter**, against 3-5 % with the 3090 on CPU lanes
([that report](ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md)). The weights were equal on both cards in every run but one AdamW run with bf16, which differed by 1.2e-7 at most; with plain SGD (no gradient clipping) all eight runs were equal, which points to the two cards' AdamW and clipping arithmetic, not the link.

**On the way:** nothing failed. ComfyUI-GPU-Offload's log said "ComfyUI keeps what does not fit, as without this package" for a
slow NVIDIA card that still held the copies for model switches; 0.4.1 says what such a card holds.

**Not tested:** MiniMax H3 with ComfyUI on the Radeon and only this 3090 holding (with ComfyUI-GPU-Offload 0.4.1 it
runs, and the machine's CPU-slot 3090 holding makes it 1.9x faster: [that
report](ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md)); video; a model file on a hard disk, where a slow
card takes the per-step copies too.
