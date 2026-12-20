# RTX 3090 + Radeon RX 6800 XT, Gigabyte X570 AORUS ULTRA, both in slots wired to the CPU (works)

**In short:** ComfyUI on the RTX 3090, with the Radeon RX 6800 XT holding what does not fit in RAM, through
[ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) and VRAMShare's AMD park library. Both
cards sit in slots wired to the CPU (x8/x8, PCIe 4.0), and the Radeon writes into the 3090 at 13.3 GB/s, as fast as
system RAM reaches it (13.4). MiniMax H3 (a 34 GB image model and a 27 GB text encoder): with 12 GB of RAM, 16 s per
image against 39-112 s for ComfyUI alone, and with 8 GB 17 s against 59 s (3.4x); with 16 GB, 7 % faster (1.3x with the
Radeon first, 2.4x with a SATA-SSD-speed disk); with RAM to spare, up to 4 % slower. **With the park library's single
frees the Radeon also holds the copies for model switches (ComfyUI-GPU-Offload 0.4.0): 11.9 s with 12 GB (4.0x), 11.6 s
with 16 GB (as fast as ComfyUI alone with 24 GB), 18.5 s with 8 GB (3.2x), 33 s against 42 s with 32 GB and a new prompt
each image (1.25x), level with 24 GB.** 0.3.1's numbers here at 8 GB and with a new prompt each image (14 s, 24 s, 17 s)
were wrong: the Radeon's memory filled, and amdgpu put further copies in system RAM, outside the test's RAM limit. **The
other way round works too:** ComfyUI on the Radeon (ROCm), the 3090 holding what does not fit, at 13.0 GB/s: level with
Qwen Image 2.1, 1.07x with a new prompt each image; **with MiniMax H3, too big for the Radeon and RAM, 1.9x (55 s per
image against 104 s with 16 GB of RAM, as fast as all of the RAM; ComfyUI-GPU-Offload 0.4.1).** Video works as well:
1.07-1.12x for 3 s clips. Every image and every video frame made on the 3090 pixel for pixel the same as ComfyUI's own.
The same two cards on a B550 board: [the 3090 behind the
chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt_rtx3090-chipset.md), [the Radeon behind the
chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_rx6800xt-chipset.md).

| | |
|---|---|
| Result | works: correct everywhere; faster when RAM is short |
| CPU | AMD Ryzen 9 5900X, one socket |
| Board | Gigabyte X570 AORUS ULTRA (AMD X570 chipset); IOMMU in passthrough (`iommu=pt`) |
| Cards | RTX 3090 24 GB (ComfyUI's card) in the first CPU slot and Radeon RX 6800 XT 16 GB in the second (x8/x8, PCIe 4.0, 32 GB and 16 GB windows); a second RTX 3090 behind the chipset, hidden from ComfyUI (`--cuda-device`); the 3090s at 250 W |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04, kernel 7.0.0-48; NVIDIA 620.73.04 (open) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); amdgpu with `amdgpu_nv_peer`, the Radeon kept awake at power level high (docs/amd.md steps 3-4); VRAMShare's park library (`tools/amd/park`); ComfyUI v0.49.0, PyTorch 2.14.1 (CUDA 13.0; ROCm 7.14 for ComfyUI on the Radeon), ComfyUI-GPU-Offload 0.3.0, 0.3.1, 0.4.0 and 0.4.1's code (`GPU_OFFLOAD_AMD`); the models on a Crucial P3 (PCIe 3.0 NVMe) under LUKS and LVM |
| Who, when | my test machine, 2026-12-17; 0.4.0, three cards and ComfyUI on the Radeon 2026-12-18; video the same evening |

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

**Both 3090s holding for the Radeon** (2026-12-18 evening, 0.4.1's code and the park library's version for several
NVIDIA cards; the chipset 3090 writes into the Radeon at 6.6 GB/s, below RAM's 14.0, the CPU-slot one at 13.0). Qwen
Image 2.1 as above, seconds per image after the first: with 16 GB of RAM 64.19 / 64.32 (the CPU-slot 3090 holds 0.5 GB
of copies for model switches, the chipset one nothing); with 16 GB and a new prompt each image 70.74, then 62.60,
nothing read from disk (10.7 GB of copies for model switches on the CPU-slot 3090); with 8 GB and both cards made to
hold (`GPU_OFFLOAD_RAM_FIRST=0`, 22.8 GB kept free on each so that each holds about 1 GB) 64.40 / 64.59, 1.04 and 1.11
GB on them: both cards at once work. The same as with one 3090: the Radeon's computing sets the pace with this model,
and a second 3090 adds room, not speed. The images differ from ComfyUI alone's by 0.03 of 255 on average, within
ROCm's own noise.

**A model that fits neither the Radeon nor RAM: MiniMax H3 with ComfyUI on the Radeon** (2026-12-18 evening, 16 GB of
RAM, both 3090s shown to the package). ComfyUI on ROCm could not run H3 at first, with or without this package: ROCm
keeps an open file per memory allocation, and past the usual limit of 1,024 (H3 used 1,240 alone, 1,330 with the 3090s) every
allocation failed as "out of memory" with 5.4 GB of the card free; then ComfyUI's int8 matmuls failed, because they
need hipBLASLt and ROCm 7.14's has no RX 6000 kernels. ComfyUI-GPU-Offload 0.4.1 works around both on ROCm (raises the
limit; lets ComfyUI dequantize int8 weights on such a card). Seconds per image after the first:

| | ComfyUI alone | The 3090s holding |
|---|---|---|
| 16 GB of RAM | 104.51 / 103.25, 162 GB read from disk per image (8.9 s a step) | 57.75, then **55.18**, 3.1 GB read (4.4 s a step): 1.9x |
| All 121 GB of RAM | 54.20, nothing read | |

The CPU-slot 3090 held 23.5 GB, as much as it had room for (18.1 GB copied in at every step, 5.4 GB of copies for
model switches), written into the Radeon at 13.0 GB/s; the chipset 3090 (6.6 GB/s, below RAM's 13.6) held nothing.
With it, 16 GB of RAM ran as fast as all of the machine's. The same row with only the package's fixes, started as
anyone starts ComfyUI: 57.71, then 55.21 s. The images differ from ComfyUI alone's by 0.18 of 255 on average; two
runs of ComfyUI alone (16 GB and all of the RAM) differ by 0.33.

With 12 GB ComfyUI alone gets uneven: read once a second, the disk gave 1.6-1.8 GB/s at 55-60 % busy during the model
load, and 0.35-0.40 GB/s at 87-89 % busy during its slowest image (the page cache, short of RAM, re-reading in small
pieces). With the Radeon holding what RAM cannot, every image takes the same time. The disk's top speed through the
same layers: 2.6-3.2 GB/s read direct, 0.6 GB/s through the page cache (GNU dd); on a faster, unencrypted disk ComfyUI
alone reads faster and the gains get smaller.

**Video** (2026-12-18 evening, 0.4.1's code; the chipset 3090 hidden): MiniMax H3 text to video, 832x480, 73
frames (about 3 s), 10 steps, the same models and settings. Seconds per video after the first:

| | ComfyUI alone | The Radeon holding | Read from disk per video (alone / with the Radeon) |
|---|---|---|---|
| 16 GB of RAM | 51.00 / 50.95 | 50.75, then **47.57**: 1.07x | 9.6-9.9 GB / 0.15 GB |
| 32 GB, a new prompt each video | 128.78, 74.53 | **66.78 / 66.77**: 1.12x | 48.7 GB / 32.7 GB |
| All 121 GB of RAM | 47.78 | | 0 |

A video step takes 3.5 s, so the copies of each step hide behind the computing; the gain is the disk reads the Radeon
saves. With the Radeon holding, 16 GB of RAM ran as fast as all of the machine's RAM. Every frame identical to
ComfyUI alone's (438 compared).

<a id="copies-through-system-ram"></a>
**Copies through system RAM, every word checked** (2026-12-19; VRAMShare's `nvidia-drm` loaded, which this route
does not use, `amdgpu_nv_peer` not loaded,
the Radeon kept awake at power level high): the test program `tools/amd/xv_dmabuf` with `s 1 2 64`, the route without
memory sharing. The 3090 copies 64 MiB of its memory into system RAM, the Radeon copies it into its own, and every
word is checked on the Radeon: 13.15 GB/s for the first hop, 14.37 GB/s for the second (means of 50 runs). The program
as it was until this date gave wrong words in 27 of 81 runs, always whole 64-byte lines that read 0, while system RAM
held the right data: the CPU's caches still held copies of those lines from before the 3090 wrote (the 3090 writes
past them), and the Radeon's reads were answered from those copies. The program cleared the caches once, before it had
mapped its buffer and long before the 3090's turn. Fixed (it maps the buffer first and clears the caches right before
each card's turn): 130 runs of 130 right, at the same speed. The other way round (the Radeon into system RAM, the
3090 out of it) 5 of 5, and system RAM shared with each card directly (`u 1 64`, `u 2 64`) right both ways.

<a id="the-nccl-bridge-without-amdgpu_nv_peer"></a>
**The NCCL bridge without `amdgpu_nv_peer`** (2026-12-19; `xccl_test` from `tools/amd/nccl-bridge`, 1,106 checks per
side, in place; the 3090 on CPU lanes with the Radeon, the Radeon at power level high). On this layout the bridge's
`auto` has the Radeon write into the 3090's video memory. With the module not loaded, the bridge as it was until this
date did that and got 53 and 24 of its 1,106 checks wrong: the Radeon's cache sends those writes on in its own order,
some after the flag that says they are there. The bridge now checks at the start that the module maps the 3090's memory
uncached for this card's generation. Without the module it takes system RAM and says why: 0 wrong. With the module of
the version before (it does not say whether it maps that memory uncached) it asks for a rebuild and takes system RAM:
0 wrong. With `XCCL_TRANSPORT=vram` and no module it stops at the start with the reason. With the module as built
now (`uncached_hooks` 7: RX 6000, 7000 and 9000) it goes card to card: 0 wrong.

<a id="the-nccl-bridges-chunks"></a>
**The NCCL bridge's chunks** (2026-12-19 and 20; `xccl_test` from `tools/amd/nccl-bridge`, 1,106 checks per side, 0
wrong in every run; `amdgpu_nv_peer` loaded, the Radeon at power level high, the 3090 at its 250 W limit). The bridge
cut a call into one chunk per channel (9 channels here), up to 1 MiB each, and the 3090 adds up a chunk only once all
of it has arrived, so the link waited meanwhile. On this route a call of 1 MiB or more now goes in two or more chunks
per channel, at most 128 KiB each (of 64 KiB to 2 MiB and 9 to 27 channels tried, 128 KiB on the 9 channels was the
fastest). All-reduce fp32, GB/s, two runs each:

| Size | in place, before | in place, now | into another buffer, before | into another buffer, now |
|---|---|---|---|---|
| 1 MiB | 6.51-6.54 | 6.74-6.75 | 6.94-6.96 | **7.95-7.99** |
| 4 MiB | 6.99-7.00 | **9.29** | 7.60-7.61 | **9.47-9.62** |
| 16 MiB | 7.09-7.11 | **10.55-10.60** | 9.13-9.14 | **10.47-10.58** |
| 64 MiB | 9.43-9.56 | **11.03-11.10** | 9.16-9.43 | 10.24-10.52 |
| 256 MiB | 10.67-10.79 | 11.08-11.12 | 9.33-11.44 | 10.10-10.28 |

Below 1 MiB nothing changed (4 B 13.5 us, 256 KiB 5.25-5.27 GB/s either way). Into another buffer, 256 MiB varies from
run to run with either. Training through the bridge (`train_check.py`, 42 M parameters; PyTorch 2.14.0 for CUDA 13.0
on the 3090, 2.14.0 for ROCm in the image `tools/vllm-rocm-build` makes on the Radeon), median step on the 3090 / the
Radeon, two runs each: **DDP 23.53 / 21.14 and 23.60 / 21.18 ms against 25.98 / 23.62 and 26.10 / 23.64 (9-10 %
shorter); FSDP2 29.60 / 26.74 and 29.82 / 27.05 against 33.12 / 29.96 and 33.24 / 29.74 (10 % shorter)**; the
parameters equal on both cards every time. Through system RAM (`XCCL_TRANSPORT=host`) the smaller chunks were slower
(4 MiB 6.0 against 6.4 GB/s) and DDP took as long (33.0-33.2 ms either way); both ways card to card (`vram2`) they
gained nothing (1-4 MiB 3-4 % slower). Those keep one chunk per channel.

With the new chunks, DDP sending its gradients in bf16 (`train_check.py --compress bf16`, PyTorch's own
`bf16_compress_hook`: half the bytes on the link) took **19.41 / 16.99 and 19.78 / 17.30 ms against 23.83 / 21.26 and
23.85 / 21.39 ms in fp32, 17-20 % shorter**, the same loss at the last step (0.0795) and the parameters equal on both
cards. Syncing every fourth micro-batch (`--accum 4`, DDP's `no_sync` on the other three: four times the rows per
optimizer step) took 38.02 / 31.35 and 37.62 / 31.40 ms a step: 13,468-13,611 rows a second on the 3090 against
5,366-5,371 in fp32, every batch synced (2.5x; a change to the training, so a choice, not a free gain).

FSDP2 (`--mode fsdp`) sends the gradients in bf16 with `--compress bf16` (`MixedPrecisionPolicy(reduce_dtype=bf16)`;
the parameters are still gathered in fp32, so a smaller share of the traffic halves): **26.62 / 23.77 and 26.48 /
23.64 ms against 30.26 / 27.20 and 29.62 / 26.87 ms, 11-13 % shorter**. With four micro-batches a step, FSDP2 now
reduce-scatters once, after the last (`set_requires_gradient_sync`; before, after each): **90.25 / 83.41 and 90.28 /
83.56 ms against 115.81 / 109.71 and 116.62 / 110.09 ms, 22-24 % shorter**. The gathered parameters equal on both
cards every time.

A real model, DDP across both cards: [train_gpt.py](../tools/nccl-bench/train_gpt.py) (a GPT-2-style decoder, fp16
autocast with a GradScaler, 1,024-token sequences, synthetic tokens) with `--compress bf16`. The 125M model, 4
sequences a micro-batch: **312.9 and 313.6 ms a step against 323.6 and 324.9 ms in fp32, 3 % shorter**. The 350M model,
2 sequences a micro-batch (4 did not fit in the Radeon's 16 GB): **514.6 and 514.1 against 539.7 and 539.6 ms with
AdamW, 442.2 and 444.0 against 466.8 and 467.4 ms with SGD, 5 % shorter**. Most of such a step is compute, so halving
the gradients saves less of it than of the small model's. The weights were equal on both cards in every run but one AdamW run with bf16, which differed by 1.2e-7 at most; with plain SGD (no gradient clipping) all eight runs were equal, which points to the two cards' AdamW and clipping arithmetic, not the link.

<a id="two-nvidia-to-amd-lanes"></a>
**Two NVIDIA to AMD lanes** (2026-12-20; `xccl_test` from `tools/amd/nccl-bridge`, 1,106 checks per side, 0 wrong in
every run; `amdgpu_nv_peer` loaded, the Radeon at power level high, the 3090 at its 250 W limit). By default the 3090
writes its data for the Radeon into system RAM. Each piece of the other routes runs at the link's speed: the 3090
writes into system RAM or into the Radeon's memory at 13.1 GB/s, the Radeon reads system RAM or the 3090's memory at
14.3-14.4 and its own uncached memory at 198. Only both cards writing into each other at once (`vram2`) falls, to 7.6
GB/s each way. One way at 16 MiB, the 3090's data for the Radeon went at 12.6 GB/s through system RAM and at 14.1 out
of the 3090's own memory (`XCCL_N2A=vram`), read by the Radeon. `XCCL_N2A=auto` keeps system RAM for calls under 1 MiB
and sends larger ones out of the 3090's memory. All-reduce fp32 in place, GB/s, two runs each:

| Size | system RAM (default) | the 3090's memory (`XCCL_N2A=vram`) | both, by size (`XCCL_N2A=auto`) |
|---|---|---|---|
| 4 B | 13.5 us | 14.4 us | 13.5-13.6 us |
| 64 KiB | 29.0 us | 31.2 us | 29.0-29.1 us |
| 1 MiB | 6.72-6.74 | 6.61-6.62 | 6.62 |
| 4 MiB | 9.16-9.18 | **9.98-10.00** | **9.97-10.01** |
| 16 MiB | 10.54-10.64 | **11.67-11.70** | **11.66** |
| 64 MiB | 11.14-11.24 | **12.32-12.36** | **12.34-12.39** |
| 256 MiB | 11.00-11.06 | **12.49-12.52** | **12.47-12.48** |

Into another buffer `auto` reached 9.2 GB/s at 1 MiB and 11.9 at 16 MiB; out of the 3090's memory, reduce-scatter
16 MiB ran at 22.3 against 19.7-20.1 and all-gather 16 MiB at 10.5-10.6 against 9.8. Training (`train_check.py`, 42 M parameters), median step on the 3090 / the
Radeon, three runs each in turn: **DDP 22.61 / 19.97, 22.56 / 19.95 and 22.36 / 20.00 ms with `auto` against 24.18 /
21.37, 23.90 / 21.20 and 23.89 / 21.28 through system RAM, 6 % shorter**; FSDP2 31.09 / 28.36, 31.19 / 28.13 and
30.86 / 28.09 against 29.86 / 26.95, 30.02 / 26.66 and 29.69 / 26.91, 4 % longer (in three later runs 30.10-31.46
against 29.89-30.09, 0.4-4.6 %); the parameters equal on both cards every time.

FSDP2's calls are large (all-gathers and reduce-scatters of 33.5 and 8.4 MB), and each is faster out of the 3090's
memory when it runs alone. Beside compute it is not: each call launched with four matmuls of 2048 x 2048 on both
cards, as FSDP2 overlaps them, took 5.91-5.92 against 5.85-5.87 ms (all-gather, 33.5 MB), 6.18-6.21 against
5.88-5.94 (reduce-scatter) and 5.93-5.97 against 5.72-5.76 (all-reduce), while alone they took 3.12-3.13 against
3.36-3.39, 2.82-2.84 against 3.21-3.46 and 2.78-2.79 against 3.11-3.16. With the matmuls on the Radeon only or on the 3090 only it was the same.
Making the Radeon poll the flags less often changed nothing. So `auto` is not the default; it is worth setting for
DDP. With the 3090 behind the chipset ([that report](ryzen9-5900x_gigabyte-x570-aorus-ultra_rx6800xt_rtx3090-chipset.md))
`XCCL_N2A=vram` made DDP's steps 11-12 % longer (41.0-41.3 against 36.8-36.9 ms), and `auto` keeps one lane there.

<a id="the-nccl-bridges-copy-engines"></a>
**The NCCL bridge's copy engines** (2026-12-20; `XCCL_CE=1`, both sides; `amdgpu_nv_peer` loaded, the Radeon at power
level high, the 3090 at its 250 W limit; the default `vram` route with system RAM for the 3090's data). Why: beside a
transfer the cards' own kernels slow down. In FSDP2 training (`train_check.py`, 42 M parameters, 64 rows per card),
traced with Nsight Systems on the 3090, its matrix multiplications took 414 and 630 us beside the transfer kernel
against 178 and 153 us beside the copy engines (`ampere_sgemm_128x64_tn` and CUTLASS's `sgemm_128x64` nn), PyTorch's
`split_with_sizes` copies 184 against 104 us. With `XCCL_CE=1` the 3090's copy engines move the chunks, gated by CUDA's
stream waits on the same flags, and the Radeon's SDMA engines move them through ROCm, released by a one-thread kernel
as the flags arrive.

`xccl_test` (1,106 checks per side, 0 wrong in every run), rank 0's bus GB/s, all-reduce fp32 in place, and the time
of a 64 MiB all-gather and send-receive:

| | 4 MiB | 16 MiB | 64 MiB | 256 MiB | all-gather 64 MiB | send-receive 64 MiB |
|---|---|---|---|---|---|---|
| transfer kernel | 9.29 | 10.62 | 11.22 | 11.08 | 6,669 us | 5,587 us |
| copy engines | 8.72 | 10.03 | 10.51 | 10.59 | **5,992 us** | 6,089 us |
| the Radeon's alone | 7.06 | 8.65 | 9.29 | 10.69 | 7,033 us | 6,148 us |
| the 3090's alone | 6.54 | 6.86 | 8.84 | 9.46 | 6,903 us | 7,117 us |

Each call launched with four matmuls of 2048 x 2048 on both cards (FSDP2's all-gather and reduce-scatter of 33.5 MB,
DDP's all-reduce), ms, two runs agreeing within 0.1: all-gather **4.88** against 5.86 with the kernel, reduce-scatter
**4.94** against 5.92, all-reduce **4.88** against 5.73; alone 3.05 against 3.38, 3.14 against 3.41, 3.15 against
3.17. With one side's copy engines alone, 5.6-6.3 (the call ends when the side still on its kernel does).

Training, median step on the 3090 in ms with 4 MiB slots (`XCCL_SLOT_KB=4096`), two runs each in turn; the parameters
equal on both cards in every run:

| Rows per card | | transfer kernel | copy engines | the Radeon's alone | the 3090's alone |
|---|---|---|---|---|---|
| 64 | DDP | 23.81 / 23.80 | 23.84 / 23.81 | | |
| 64 | FSDP2 | 30.19 / 30.07 | 33.88 / 33.72 | | |
| 256 | DDP | 26.63 / 26.12 | **24.97 / 24.95** | 27.38 / 27.85 | 31.97 / 31.53 |
| 256 | FSDP2 | 30.40 / 31.14 | 33.59 / 33.83 | 43.31 / 42.94 | 36.71 / 37.56 |
| 1024 | DDP | 37.91 / 37.97 | **34.23 / 34.75** | 37.77 / 37.85 | 42.69 / 42.24 |
| 1024 | FSDP2 | 39.19 / 39.41 | 38.73 / 39.60 | 49.41 / 49.15 | 43.64 / 43.55 |

In an earlier set the same DDP steps took 24.85 / 24.81 against 27.57 / 26.31 (256 rows) and 34.46 / 34.87 against
38.88 / 37.33 (1,024). With 1 MiB slots the copy engines' DDP steps were 2-5 % longer than with 4 MiB ones, FSDP2's the
same. FSDP2 here is the link's job: 240 MiB cross each way per step (4 all-gathers of 33.5 MB and 4 of 8.4 MB, 2
reduce-scatters of each), and the 3090's copy engine wrote them into system RAM at 10.4 GB/s (3,921 copies of 1 MiB at
101 us), about 24 ms of each 34 ms step. Alone it writes system RAM at 13.0 GB/s; with the reverse direction busy, 10.9
(1 MiB pieces) and 11.2 (4 MiB), on one copy stream or three alike, while the kernel's stores fell to 7.4. The rest of
FSDP2's loss is each call's start and end with large chunks. With `XCCL_N2A=auto` on top (the Radeon's copy engines
reading the 3090's memory) DDP took 27.3-28.3 ms (64 and 256 rows), FSDP2 34.5-35.0: 14-15 % and 3 % longer than the copy engines
over system RAM.

The first version hung on the 3090 when its peer was gone (`abort_test`: exit, timeout, abort): CUDA loads a kernel
at its first launch and that load waited for the copies, which waited for the peer, and the release of the copies
waited for the load. The library now loads its kernels when the communicator starts. A communicator aborted after
the 3090's copy-engine calls still kept 20 MiB of its memory until the process ended (`abort_test reinit`: 23,738 to
23,638 MiB free over five rounds; without copy engines, or over system RAM, 23,758 every round).

**The 20 MiB a group, found and fixed** (2026-12-20 evening). CUDA keeps memory that a stream memory operation (the
copy engines' waits on flags and their flag writes) touched until the process ends, even after the memory is freed.
A test with CUDA alone, no bridge, showed it: Vulkan memory imported by CUDA, one flag write into it, everything
freed, and the card's free memory dropped by exactly the allocation every round (64 KiB to 64 MiB). Copies and
kernels on the same memory, or importing the same memory again, didn't do it. So the library now keeps such a lane
and gives it to the next group once the Radeon has let go of it. `abort_test reinit`, which now also checks every
round's all-reduce (1 MiB through the copy engines), with the 3090's copy engines: 23,748 MiB free every round, 0
values wrong, one lane reused six times; the same with both cards' copy engines and with `XCCL_N2A=vram` or `auto`
(both of the 3090's lanes reused). The previous library with the same test: 23,736 to 23,636 MiB. Over
`XCCL_TRANSPORT=vram2` the 3090 holds level too, but the Radeon still loses 20 MiB a group (16,144 to 16,042): the
lane in its memory, which the 3090 maps and CUDA keeps.

<a id="stock-pytorch-against-the-nccl-bridge"></a>
**Stock PyTorch against the NCCL bridge** (2026-12-20; the bridge of `v2026.12.20.2`, `amdgpu_nv_peer` loaded, the
Radeon at power level high, the 3090 at its 250 W limit). Without VRAMShare, PyTorch joins the two cards only through
its `gloo` backend, which copies every gradient through the CPU and system RAM. The same DDP job
(`train_check.py --mode ddp`, 42 M parameters, 30 steps), median step on the 3090 in ms, two runs of each, all rows in
turn; the parameters equal on both cards in every run:

| | 64 rows per card | 256 rows per card |
|---|---|---|
| stock PyTorch (`--backend gloo`, one connection) | 86.43 / 82.29 | 86.89 / 88.68 |
| stock PyTorch, gradients in bf16 (`--backend gloo --compress bf16`) | 49.81 / 47.95 | 51.01 / 50.48 |
| the bridge through system RAM (`XCCL_TRANSPORT=host`) | 33.59 / 33.45 | 34.53 / 34.13 |
| the bridge with `v2026.12.19.2`'s chunks (`XCCL_VRAM_CHUNK_KB=0`) | 26.22 / 26.07 | 27.85 / 27.70 |
| **the bridge, nothing set** | **23.72 / 23.90** | **25.68 / 26.21** |
| the bridge, `XCCL_N2A=auto` | 22.65 / 22.55 | 25.75 / 25.44 |
| the bridge, copy engines (`XCCL_CE=1 XCCL_SLOT_KB=4096`) | 23.72 / 23.83 | 25.04 / 24.89 |
| the bridge, gradients in bf16 | 20.12 / 19.41 | 21.69 / 21.69 |
| **the bridge, copy engines and bf16** | **19.01 / 18.37** | **19.52 / 19.11** |

gloo does better than its default with more than one connection: with `GLOO_SOCKET_IFNAME=lo,lo,lo,lo` (four TCP
connections, which gloo deals DDP's gradient buckets out to; `run-pair.sh` sets `lo`, one) the same job, 64 rows per
card, in another set of runs in turn:

| | ms per step |
|---|---|
| stock PyTorch, one connection | 86.44 / 86.04 |
| **stock PyTorch, four connections** | **76.93 / 73.46** |
| stock PyTorch, bf16, one connection | 50.30 / 49.88 |
| **stock PyTorch, bf16, four connections** | **47.64 / 45.82** |
| the bridge, nothing set | 23.67 / 23.73 |

Against gloo at its best the bridge's steps were 3.2 times shorter with nothing set, about 2.4 times with bf16
gradients on both sides, and 2.5 times with the copy engines as well (gloo's default: 3.5, 2.5 and 2.6 times). Where
gloo's time goes, for one step's 168 MB of gradients on each card: the copy into host memory took 12-13 ms, the copy
back 12 ms, and gloo's all-reduce of the host copies over the loopback connection, with the sum on the CPU, 54-56 ms:
about 80 ms, nearly the whole step (four connections did not shorten one all-reduce on its own; in training they let
the buckets overlap). The bridge moves the same data card to card and sums it on the cards. This job spends most of
each step moving its gradients; a model that computes more per byte gains less.

**On the way:** the first boot after the card moved failed in amdgpu ("Failed to process memory training", the
card's memory training timed out); reseating its two 8-pin power cables fixed it. The bench script started ComfyUI
with `--default-device`, which rewrites `CUDA_VISIBLE_DEVICES` to every card: ComfyUI's own `--cuda-device` hid the
third card.

**Not tested:** an unencrypted or faster disk; longer or larger videos; long runs.
