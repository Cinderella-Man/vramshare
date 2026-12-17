# Two RTX 3090s on the CPU lanes of a Gigabyte X570 AORUS ULTRA (works)

**In short:** two of the three RTX 3090s of the machine above, the two on CPU lanes. SeedVR2's video upscaling with its
model parked on the second card took 12 to 34 % less time than with the model in system RAM, through VRAMShare's CUDA
layer on NVIDIA's stock driver, as fast as over real CUDA P2P. ComfyUI with the part of a model that does not fit one
card kept on the other card: 11.5 s per image against ComfyUI's 17-36 s at its best when RAM is short (16 GB), as fast
as RAM when it is not;
without CUDA P2P only through VRAMShare's CUDA layer. With CUDA P2P on, vLLM's own all-reduce is the fastest setting:
keep it, the fork is for where CUDA P2P does not work.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 5900X, one socket |
| Board | Gigabyte X570 AORUS ULTRA (AMD X570 chipset) |
| Cards | two RTX 3090 24 GB on CPU lanes (PCIe 4.0 x8 each), 32 GB windows; the third RTX 3090 behind the chipset idle |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04; NVIDIA's stock 620.73.04 with VRAMShare's `nvidia-drm` and the CUDA layer (SeedVR2); the P2P guide's patched 615.71.09 with vLLM 0.34 and release `v2.32.7-vramshare.2` (vLLM); the patched 620.73.04 with ComfyUI v0.49.0 and ComfyUI-GPU-Offload 0.1.0, CUDA P2P switched off through the CUDA layer for the comparison (ComfyUI) |
| Who, when | another machine of mine, 2026-12-02, 2026-12-11 and 2026-12-17 |

**Result:** three runs below. The NCCL fork's series on this pair: [direct and combined
mode](../docs/results/nccl.md#direct-mode-and-the-combined-mode), [read or write
mode](../docs/results/nccl.md#read-or-write-mode-chosen-by-the-fork), [with CUDA P2P on as
well](../docs/results/nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones).

**On the way:** in each run below.

**Not tested:** in each run below.

**The same machine with CUDA P2P:** the P2P guide's report of these cards, [ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md), for background.

The runs, as they were first written up:

<a id="two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on"></a>
## Two RTX 3090s with CUDA P2P: vLLM's own all-reduce against the fork (keep vLLM's own all-reduce on)

**In short:** on two identical cards with CUDA P2P, vLLM's own all-reduce is what makes vLLM fast: 26-37 % faster
generation than with P2P off, where NCCL's P2P alone gave 5-13 %. The released fork under it changed nothing, and in
its place, carrying every sum, the fork was 5-21 % slower. Leave vLLM's default on such a pair; the fork is for cards
CUDA will not pair, where vLLM's own all-reduce cannot run.

**Correction, 2026-12-14.** The 26-37 % and the 5-13 % compare with medians of three starts, and in two of the three
NCCL ran in its slow state at 1 to 32 chats. vLLM's own all-reduce does not go through NCCL and has no such state.
Against the start in which NCCL ran at its usual speed, vLLM's own all-reduce made one chat 10 % faster, 8 chats 16 %
and 32 chats 32 %; from 64 chats up nothing changes (36, 30 and 26 %). NCCL's P2P alone: 4 to 13 %. Every start's
value is in [the P2P guide's vLLM page](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/benchmarks/vllm/README.md#correction-2026-12-14-the-first-two-columns-are-mostly-slow-starts).

| | |
|---|---|
| Cards | two RTX 3090 24 GB, each on the CPU's lanes at PCIe 4.0 x8; a third RTX 3090 behind the chipset not used |
| Board | X570, Ryzen 9 5900X |
| Software | the P2P guide's patched driver 615.71.09 (CUDA P2P on), vLLM 0.34.0 with its own NCCL 2.30.7, release `v2.32.7-vramshare.2` (the CUDA 13.5 archive), Qwen2.5-1.5B-Instruct in bfloat16, tensor parallel 2, CUDA graphs, prefix caching off |
| Who, when | my second test machine, 2026-12-02 |

**Result:** tokens per second, the median of three starts with four timed rounds each, the order rotated between
starts ([the script](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/benchmarks/vllm/batched.py)).
Generating: 256 tokens for each of 1 to 256 chats at once; reading prompts: 64 different prompts of 1,024 tokens.

| | P2P off | NCCL's P2P | vLLM's own all-reduce (vLLM's default) | the fork under it | the fork instead of it |
|---|---|---|---|---|---|
| Generating, 1 chat | 219 | 230 | **299** | 298 | 286 |
| 8 chats | 1,288 | 1,371 | **1,750** | 1,749 | 1,594 |
| 32 chats | 4,405 | 4,894 | **6,050** | 6,057 | 5,049 |
| 64 chats | 7,175 | 7,797 | **9,795** | 9,787 | 7,747 |
| 128 chats | 9,101 | 10,272 | **11,835** | 11,859 | 10,216 |
| 256 chats | 10,808 | 12,162 | **13,610** | 13,600 | 12,108 |
| Reading prompts | 21,166 | 23,677 | **23,750** | 23,778 | 23,719 |

- P2P off, NCCL's P2P and vLLM's own all-reduce come from one run of three starts each, the fork's two columns from
  a second run with vLLM's own all-reduce again. Its column is the mean of both runs' medians, which agreed within
  0.1 %.
  "P2P off" is `NCCL_P2P_DISABLE=1` with vLLM's own all-reduce off: what a stock driver gives.
- **The fork under vLLM's own all-reduce: level** (within 0.3 % at every size). vLLM's kernel carries the sums the
  fork would speed up.
- **The fork instead of it: 4.5 % slower for one chat, 9-21 % at 8-256 chats**, prompts level. The fork's
  [direct mode](../docs/nccl.md#direct-mode-small-calls-card-to-card-too) and read mode were not set; they are for cards
  CUDA will not pair.
- No [Xid](../docs/glossary.md#xid) in the kernel log. vLLM's own all-reduce ran clean in every start, about 30 on this pair
  that day, prompts of 1,024 tokens included (on the P2P guide's test rig, a different board with a card behind the
  chipset, this kernel reset the machine:
  [troubleshooting](../docs/troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).

**On the way:** nothing failed.

**Not tested:** the RTX 3090 behind the chipset with vLLM's own all-reduce; a larger model; `vllm serve` with its web
server; the fork's direct mode on this pair under vLLM; other boards.

## Two RTX 3090s, X570, NVIDIA's stock driver 620: SeedVR2 with its blocks on the second card (works)

**In short:** SeedVR2 is a video upscaler that runs in ComfyUI. Its BlockSwap option keeps the model's blocks off the
working card and brings each one in when it is needed. With the blocks on the second RTX 3090 and the layer in front,
the upscaling took 12-34 % less time than with the blocks in system RAM, as fast as over real CUDA P2P. Every output
video was the same, bit for bit.

| | |
|---|---|
| Cards | two RTX 3090 24 GB on CPU lanes (PCIe 4.0 x8 each): one does the work, the other holds the model's blocks; a third RTX 3090 stayed idle |
| Board | Gigabyte X570 AORUS ULTRA, Ryzen 9 5900X, 121 GB RAM; memory window 32 GB (geforce-bar1-resize); each card capped at 250 W |
| Software | Ubuntu 26.04, kernel 7.0.0-48, Ubuntu's `nvidia-driver-620-open` 620.73.04 with VRAMShare's `nvidia-drm`; ComfyUI 0.48.0 with the SeedVR2 node ([numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) `f736211`), PyTorch 2.14.1; the layer built from this repository |
| Who, when | my test machine, 2026-12-11 |

**Result.** SeedVR2's 7B model (fp16, 15 GB) with all 36 of its blocks parked, upscaling a 480x272 clip, 33 frames per
batch, through SeedVR2's own command line (the code its ComfyUI node runs). Each cell gives SeedVR2's three phases in
seconds, as it logs them: encoding the frames / upscaling / decoding the frames. Only the upscaling moves blocks. "Real
P2P" is the P2P guide's patched driver on the same cards, the same day.

| Clip | Blocks in system RAM | Blocks on the second card, without the layer | **Through the layer** | Real P2P |
|---|---|---|---|---|
| 720p, 33 frames | 7.3 / 16.7 / 17.2 | 7.3 / 16.0 / 17.2 | **7.3 / 13.4 / 17.2** | 7.3 / 13.1 / 17.2 |
| 1080p, 33 frames (tiled encoding and decoding) | 19.1 / 25.5 / 46.1 | 19.2 / 25.1 / 46.2 | **19.2 / 22.5 / 46.1** | 19.1 / 22.2 / 46.1 |
| 720p, 99 frames (three batches) | 21.3 / 50.6 / 51.2 | 21.3 / 41.2 / 51.2 | **21.4 / 33.4 / 51.2** | 21.3 / 32.4 / 51.2 |
| The whole run, model loading included: 720p / 1080p / 99 frames | 48 / 99 / 132 s | 47 / 99 / 122 s | **45 / 96 / 115 s** | 44 / 95 / 113 s |

- **The upscaling: 20 % less time at 720p, 12 % at 1080p, 34 % on the 99-frame clip.** A longer clip moves the blocks
  more often for the same work, so it gains more.
- **The whole clip finished 3-13 % sooner.** Encoding and decoding the frames run on the working card alone and do not
  change. On a 33-frame clip they are most of the time.
- **Without the layer, the second card was barely better than system RAM** (16.0 against 16.7 s at 720p): the stock
  driver copies between the cards through system RAM.
- **Why park at all:** at 1080p the 7B model does not fit one 24 GB card (out of memory while upscaling). At 720p it
  fits, but parking on the second card was faster than not parking (13.4 against 19.2 s): the whole model nearly
  fills the card.
- **Checks**: every output video bit for bit the same in every column, and the same as without parking at 720p. The
  layer's log showed its route for the copies. 0 driver errors.

The run through the layer (the layer's folder as in [cuda-layer.md](../docs/cuda-layer.md), the card numbers yours):

```bash
LD_LIBRARY_PATH=~/vramshare/tools/cuda-layer/lib VRAMSHARE_CUDA_IPC=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  python custom_nodes/seedvr2_videoupscaler/inference_cli.py clip.mp4 --output out.mp4 \
  --dit_model seedvr2_ema_7b_fp16.safetensors --resolution 720 --batch_size 33 \
  --cuda_device 0 --dit_offload_device cuda:1 --blocks_to_swap 36
```

**On the way:** the first runs through the layer ran out of memory while decoding (3 of 4 runs). The layer then kept
the memory free, but encoding and decoding ran 45 % slower. The cause was SeedVR2's choice of PyTorch's
`cudaMallocAsync` allocator, which the layer served from a pool of its own. The layer now leaves that memory to
NVIDIA's own pool and still sends the copies between cards through VRAMShare ([changelog](../CHANGELOG.md),
2026-12-11). Every number above is with the current layer.

**With a faster BlockSwap (later the same day).** A patch for SeedVR2
([Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/numz/ComfyUI-SeedVR2_VideoUpscaler))
copies the next block in while the current one computes and no longer copies blocks back. It speeds up every column,
and system RAM gains the most. Upscaling in seconds, the same model, clip and cards, NVIDIA's patched driver with the
layer acting on every pair (as on the stock driver above), outputs bit for bit the same:

| Clip | Blocks in system RAM | Second card, real P2P | **Second card, the layer** | The layer with `backend:native` |
|---|---|---|---|---|
| 720p, 33 frames | 8.3 | 10.8 | **12.4** | **10.8** |
| 1080p, 33 frames | 17.2 | 20.0 | **21.1** | **19.9** |
| 720p, 99 frames | 24.4 | 25.5 | **29.6** | **25.5** |

- **With the patch, start SeedVR2 with `PYTORCH_CUDA_ALLOC_CONF=backend:native` through the layer.** Its copies then
  go straight into the layer's memory, as fast as over real P2P. With SeedVR2's own choice, `cudaMallocAsync`, they
  take the layer's detour for NVIDIA's own memory, which costs 15 %.
- **On a machine with RAM to spare, system RAM is then as good as the second card**: faster for one batch, because the
  second card first has to receive the whole model, and about 10 % slower per further batch. The second card is for a
  machine whose RAM cannot hold the model.

**With the model loaded while the VAE encodes, and the VAE on all the cards (later that evening).** Two more patches
in the same place: the model goes to the second card while SeedVR2 encodes the frames, so the upscaling no longer
starts with a wait; and the VAE's tiles are shared with the other cards. Through the layer with `backend:native`, at
720p: the upscaling 7.4 s (10.8 with the first patch alone, 13.4 as released), the whole run 39 s, the output the
same. The second card is ahead of system RAM again (8.4 s). Sharing the VAE's tiles was measured over real P2P only
(720p 41 → 31 s, 1080p 91 → 61 s, outputs the same as one card with the same tiles); through the layer it is not
tested.

**Not tested:** a smaller working card (12-16 GB), the case BlockSwap is for; SeedVR2's 3B model; ComfyUI's own
interface (the command line runs the same code); other models that park blocks on another card; a card behind the
chipset holding the blocks; the Tesla V100 + RTX 3090.

<a id="two-rtx-3090s-x570-comfyui-keeps-what-does-not-fit-one-card-on-the-other-works"></a>
## Two RTX 3090s, X570: ComfyUI keeps what does not fit one card on the other (works)

**In short:** [ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) makes ComfyUI keep the part of a
model that does not fit its card on another card instead of in system RAM. ComfyUI still runs on one card, with no
change to the workflow. MiniMax H3 (a 34 GB model with a 27 GB text encoder) on one RTX 3090 and the second one
holding the rest: with 16 GB of RAM, 11.5 s per image against 17-36 s for ComfyUI at its best (one card; its own
option to put the text encoder on the second card took 29.5 s), and nothing read from disk; with RAM to spare, the same
speed as RAM. Without CUDA P2P the second card makes ComfyUI 1.7 times slower, unless VRAMShare's CUDA layer
carries the copies: then it is level with RAM again. Every image pixel for pixel the same as ComfyUI's own.

| | |
|---|---|
| Cards | RTX 3090 24 GB running ComfyUI (CPU lanes, PCIe 4.0 x8); RTX 3090 24 GB holding the rest (CPU lanes, x8); power limit 250 W each |
| Software | the P2P guide's patched 620.73.04 (CUDA P2P), Ubuntu 26.04, kernel 7.0.0-48; ComfyUI v0.49.0 (DynamicVRAM, comfy-aimdo 0.6.2), PyTorch 2.14.1 (CUDA 13.0); ComfyUI-GPU-Offload 0.1.0; VRAMShare's CUDA layer from `222943e` for the rows without CUDA P2P |
| Workload | MiniMax H3 text to image (ComfyUI's template, LoRA off): an int8 fine-tune of 34 GB, the int8 Qwen3-VL 32B text encoder of 27 GB, 10 steps at 1024x1024; the models on the NVMe; less RAM through a memory cgroup, which ComfyUI recognizes; the page cache dropped before each row |
| When | 2026-12-17 |

**Result** (seconds per image after the first one; every image compared with ComfyUI's own, all identical):

| Machine | ComfyUI alone | With the second card |
|---|---|---|
| 121 GB of RAM | 11.60 / 11.57 (1.55 it/s) | 11.54 / 11.55 (1.54 it/s) |
| 32 GB of RAM | 12.55 / 11.60 | 15.54 / 11.54 |
| 16 GB of RAM | **17.05 / 16.88, 9.8 GB read from disk per image** | **12.73 / 11.36, 0 GB once warm** |
| 32 GB, a new prompt each image | 41.24 / 41.37, 49.6 GB read per image | 36.59 / 36.59, 41.0 GB |
| 16 GB, a new prompt each image | 51.87 / 52.16 / 52.16, 62.9 GB read per image | 36.08 / 35.94 / 36.08, 41.0 GB |

**Every side at its best, 6 images per row (again 2026-12-17, ComfyUI-GPU-Offload 0.2.0; the median of the images after
the first):** ComfyUI's own way to use the second card is its Select CLIP Device node (the text encoder on it).

| Machine | ComfyUI, one card | ComfyUI, the text encoder on the second card | With the second card holding the rest |
|---|---|---|---|
| 16 GB of RAM | 26.78 (17.24-36.37: the sampler steady, stalls outside it), 9.8 GB read per image | 29.58 once warm, 44 GB read | **11.54** (11.53-13.17), 0 GB |
| 32 GB, a new prompt each image | **43.16**, 49.6 GB read | 65.34, 97.8 GB read | 37.08, 40.9 GB |
| 16 GB, a new prompt each image | **52.68**, 62.9 GB read | 128.22, 71.4 GB read | 37.09, 40.9 GB |

With the text encoder on the second card both models stay loaded, and their copies compete for the same RAM: slower
than one card whenever RAM is short. `--disable-fast-disk` made ComfyUI slower in every row too.

The copies feed the working card at 13.1-13.4 GB/s from the second card and 13.4 GB/s from pinned system RAM: both
cross the same x8 slot. The gain is where RAM cannot hold what is copied in at every step.

**Without CUDA P2P** (switched off with VRAMShare's CUDA layer, `VRAMSHARE_CUDA=2 VRAMSHARE_CUDA_IPC=1`; for the first
row also `VRAMSHARE_CUDA_PEERCOPY=0`, which sends copies through system RAM as NVIDIA's stock driver does), 121 GB:

| Route | Seconds per image |
|---|---|
| ComfyUI alone | 11.60 / 11.57 |
| the second card, copies through system RAM (6.0 GB/s) | **19.55 / 19.54** |
| the second card through VRAMShare's CUDA layer (12.9 GB/s) | 11.85 / 11.85 |
| the same, PyTorch's native allocator (`--disable-cuda-malloc`, 13.4 GB/s) | 11.60 / 11.61 |

With the third RTX 3090 (behind the chipset) as well, 32 GB of RAM ran as fast as 121 GB:
[the three-card report](ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#three-rtx-3090s-x570-comfyui-keeps-what-does-not-fit-one-card-on-the-other-two-works).

**On the way:** PyTorch's copy between cards runs on the source card, which cannot write into ComfyUI's buffers on the
working card: the working card reads instead. The second card fell to PCIe Gen1 about 18 s after its own last work,
since serving reads is not work for it: 3.5 s per step instead of 1.1, until a one-element kernel kept it awake. The
first image came out black once: a copy raced ComfyUI's file reader.

**Not tested:** NVIDIA's stock driver itself (CUDA P2P was switched off through the layer instead), a working card
smaller than 24 GB, video models, other ComfyUI versions.
