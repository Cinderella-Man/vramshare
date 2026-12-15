# Results: the CUDA layer

- **What you find here:** every measurement behind [cuda-layer.md](../cuda-layer.md): NVIDIA's own NCCL, PyTorch,
  vLLM and llama.cpp through VRAMShare's CUDA layer, against the same programs through system RAM and over real CUDA
  P2P. Each machine is one report.
- **In short:** on GeForce cards with NVIDIA's stock driver the layer gave programs real P2P's speed: GPT training
  10 % faster on two RTX 3090s and 30 % on three, vLLM 10-39 %, llama.cpp's prompts 26 %, with every checked answer
  the same. On a Tesla V100 + RTX 3090 with the closed driver 580, NVIDIA's NCCL ran 15-28 % faster and llama.cpp's
  prompts 13 %. SeedVR2's video upscaling, with its model kept on the second card, took 12-34 % less time than with
  the model in system RAM, as over real P2P.
- **Who it is for:** you own cards like these and want to know what to expect, or you want the number behind a claim.

| Cards | Driver | Result |
|---|---|---|
| [Three RTX 3090s, X570](#three-rtx-3090s-x570-nvidias-stock-driver-615-works) | NVIDIA's stock open 615 | **works**: real P2P's speed, three hours of load |
| [Tesla V100, RTX 3090 and RTX 2060, B550](#tesla-v100-rtx-3090-and-rtx-2060-b550-nvidias-closed-driver-580-works) | NVIDIA's closed 580 | **works**: 15-28 % faster than system RAM |
| [Two RTX 3090s, X570: SeedVR2](#two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works) | NVIDIA's stock open 620 | **works**: video upscaling in 12-34 % less time than with the model in system RAM |
| [RTX 3060 + GTX 1070 Ti, B550: llama.cpp's prompts on the newer card](#rtx-3060--gtx-1070-ti-b550-nvidias-closed-driver-580-llamacpps-prompts-on-the-newer-card-works) | NVIDIA's closed 580 | **works**: prompts 3-5 % faster than through system RAM, 6-35 % ahead of the plain layer split |
| [RTX 3060 + RTX 3090, Intel Core i9-10900KF: writes only](#rtx-3060--rtx-3090-intel-core-i9-10900kf-the-p2p-guides-patched-driver-620-works-writes-only) | the P2P guide's patched 620 | **works, writes only**, after two fixes: NVIDIA's NCCL through the layer at the NCCL fork's speed, every result right |

## Three RTX 3090s, X570, NVIDIA's stock driver 615 (works)

**In short:** NVIDIA's stock driver offers no peer access between GeForce cards. With VRAMShare's option and the
layer, NVIDIA's own NCCL, PyTorch and vLLM ran as fast as over real CUDA P2P on the patched driver, on the same cards.
Three hours of load ended with every answer the same and nothing leaked.

| | |
|---|---|
| Cards | three RTX 3090 24 GB: one behind the X570 chipset (PCIe 4.0 x4), two on CPU lanes (PCIe 4.0 x8 each) |
| Board | Gigabyte X570 AORUS ULTRA, Ryzen 9 5900X, 121 GB RAM; Resizable BAR off, the memory window raised to 32 GB by geforce-bar1-resize; IOMMU in passthrough |
| Software | Ubuntu 26.04, kernel 7.0.0-44, Ubuntu's `nvidia-driver-615-open` 615.71.09 with VRAMShare's `nvidia-drm`; NVIDIA's NCCL 2.32.7, PyTorch 2.14 (vLLM 0.34) and 2.15, llama.cpp built with NCCL |
| Who, when | our test machine, 2026-12-03 and 2026-12-04 |

**Result.** Each against the same program with NVIDIA's NCCL through system RAM, which is what it does on this driver.
"Real P2P" is the P2P guide's patched driver on the same cards, the same day.

| Program | Through system RAM | Through the layer | Change | Real P2P |
|---|---|---|---|---|
| GPT training, 350 M parameters, DDP, two CPU-lane cards, ms per step | 431-433 | 393 | **10 % faster** | |
| the same, three cards, with `NCCL_P2P_LEVEL=SYS` | 686-693 | 531 | **30 % faster** | |
| vLLM 0.34, tensor parallel 2, Qwen2.5-1.5B, tokens/s, one stream | 272 | 299 | **+10 %** | 299 |
| the same, 32 / 64 / 128 streams | 4,672 / 7,075 / 9,168 | 6,066 / 9,815 / 11,894 | **+30 / +39 / +30 %** | 6,059 / 9,815 / 11,880 |
| llama.cpp, Qwen3.8-27B Q8_0, `-sm tensor`, three cards, prompts (pp512) | 1,387 | 1,747 | **+26 %** | 1,752 |
| the same, generation (tg128) | 50.7 | 54.8 | **+8 %** | 54.8 |
| a PyTorch tensor to the other card, 256 MiB, GB/s: CPU-lane pair | 6.1 | 13.1 | **2.2x** | |
| the same, from the chipset card | 4.1 | 6.6 | **1.6x** | |

- vLLM's gain needs `VRAMSHARE_CUDA_IPC=1` and `VLLM_SKIP_P2P_CHECK=0`: then vLLM's own all-reduce turns on. With the
  layer alone it was 4-13 % faster (NCCL card to card, vLLM's own all-reduce still off).
- llama.cpp and training on three cards need `NCCL_P2P_LEVEL=SYS`; without it NCCL keeps three cards on system RAM,
  with real P2P as with the layer (NCCL's own rule).
- NCCL alone, one all-reduce, a process per card: 12-21 % less time on the CPU-lane pair at every size from 1 KiB to
  256 MiB, 23-38 % with the chipset card, 27-53 % on three cards with `NCCL_P2P_LEVEL=SYS`.
- **Checks**: NVIDIA's NCCL test suite (grouptest, a consistency test, CUDA graphs, a process per card), every
  element compared, on all three cards and both pairs: 0 wrong. `cudaIpc` on all six directions, every copy kind
  (peer, 2D, 3D, batched, inside CUDA graphs, pools), a 6 GiB buffer shared, 300 NCCL communicators made and
  destroyed: 0 wrong, open descriptors flat. GPT training's weights after 20 deterministic steps: bit for bit the same
  with and without the layer. 0 driver errors (Xid).
- **Three hours of load**: vLLM's server through the layer for two hours, 201 rounds and 64,320 requests, every
  round's 16 checked answers the same, memory and descriptors flat, speed flat. Then 4,000 FSDP training steps on
  three cards at the speed of a short run, and 2,000 training steps with the final weights bit for bit the same with
  and without the layer.
- **Edge cases**: a program started from a CUDA process inherits nothing; a process killed while another holds its
  memory leaves the other running and the memory comes back; twelve processes sharing at once; inside one container
  and in two containers at once: all right.

**Checked again on 2026-12-11**, the layer built from this repository's source on the same machine and driver (PyTorch
2.14 and 2.15, vLLM 0.34, NVIDIA's NCCL 2.32.7): every result the same as on 2026-12-03. Copies between cards 13.17
and 6.60 GB/s (0 wrong in 1.5 GB per pair); GPT training 431 -> 392 ms per step on two cards and 685-694 -> 531-534 on
three; the deterministic run's final weights bit for bit the same with and without the layer, and the same hash as on
2026-12-03; vLLM 273 / 4,611 / 7,185 / 9,094 tokens/s without the layer and 300 / 6,074 / 9,857 / 11,884 with it at 1
/ 32 / 64 / 128 streams. The three hours of load again: 201 rounds of vLLM serving (64,320 requests) with every
round's answers the same, speed and memory flat; 4,000 FSDP training steps at 658 ms per step (654 on 2026-12-03); the
2,000 deterministic steps bit for bit the same with and without the layer. 0 driver errors.

**On the way:** llama.cpp crashed at start through the first build: the layer and its NVML stand-in shared one table
of addresses. Fixed before any number above. Two containers on the host network clashed on one name; fixed and
checked. A cross-card copy inside `torch.cuda.graph` fails to capture, as it does over real P2P.

**Not tested:** more than three cards; an Intel CPU; RTX 40 and RTX 50 cards.

## Tesla V100, RTX 3090 and RTX 2060, B550, NVIDIA's closed driver 580 (works)

**In short:** on the closed driver 580 no pair of these cards has peer access. The layer found every pair by itself,
NVIDIA's own NCCL went card to card with every check right, and llama.cpp's prompts ran 13 % faster than through
system RAM. The NCCL fork's copy-engine route stays faster on prompts on these slow slots.

| | |
|---|---|
| Cards | Tesla V100-PCIE-32GB and RTX 3090 on the CPU slot's x4/x4 splitter (PCIe 3.0 x4 each); RTX 2060 in the chipset slot (x4) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM; the V100 at 1053 MHz memory for the speed runs |
| Software | Ubuntu 26.04, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; NVIDIA's NCCL 2.32.7, PyTorch 2.14.1 (CUDA 12.6), llama.cpp built with NCCL |
| Who, when | our test machine, 2026-12-03 |

**Result**, V100 + RTX 3090, a process per card:

| | Through system RAM | Through the layer | The NCCL fork, its best setting |
|---|---|---|---|
| all-reduce 1 KiB | 11.6 µs | **10.1 µs** | 7.9 µs |
| all-reduce 64 KiB | 65.1 µs | **51.0 µs** | 49.1 µs |
| all-reduce 1 MiB | 543 µs | **454 µs** | 453 µs |
| all-reduce 64 MiB | 32.3 ms | **26.6 ms** | 24.6 ms |
| llama.cpp, Qwen3.8-27B UD-Q3_K_XL, prompts (pp512), tokens/s | 729 | **827** (+13 %) | 894 |
| llama.cpp, generation (tg128), tokens/s | 44.4 | **47.1** (+6 %) | 47.9 |

- **Checks**: NVIDIA's NCCL test suite on the V100 + RTX 3090, the RTX 2060 with each of them, and all three cards, one process
  and one per card, CUDA graphs: 0 wrong (2.9 billion and 151 billion elements per run of the suite). `cudaIpc`
  across every pair, every copy kind, PyTorch's copies and DDP: 0 wrong. llama.cpp's perplexity the same to four
  decimals as through system RAM. 0 driver errors.
- The NCCL fork through the layer (its own route off) matched the fork's own card-to-card route; its copy-engine
  route is 8-9 % faster on prompts and 4-12 % on all-reduces from 16 MiB, on these PCIe 3.0 x4 links.

**On the way:** llama.cpp built with NCCL asked for one address on two cards for its memory pool and aborted at start;
the layer now gives only the owner's access there, and tells only NCCL that the cards are paired. NCCL's registration
of user buffers hung on the size the layer first reported; fixed. Turing's Vulkan memory was up to 7 times slower than
a plain allocation above 64 MiB; the layer now asks for dedicated allocations, which are not slower.

**Not tested:** vLLM through the layer on this pair (vLLM on a V100 needs its own build); hours of load.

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
| Who, when | our test machine, 2026-12-11 |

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

The run through the layer (the layer's folder as in [cuda-layer.md](../cuda-layer.md), the card numbers yours):

```bash
LD_LIBRARY_PATH=~/vramshare/tools/cuda-layer/lib VRAMSHARE_CUDA_IPC=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  python custom_nodes/seedvr2_videoupscaler/inference_cli.py clip.mp4 --output out.mp4 \
  --dit_model seedvr2_ema_7b_fp16.safetensors --resolution 720 --batch_size 33 \
  --cuda_device 0 --dit_offload_device cuda:1 --blocks_to_swap 36
```

**On the way:** the first runs through the layer ran out of memory while decoding (3 of 4 runs). The layer then kept
the memory free, but encoding and decoding ran 45 % slower. The cause was SeedVR2's choice of PyTorch's
`cudaMallocAsync` allocator, which the layer served from a pool of its own. The layer now leaves that memory to
NVIDIA's own pool and still sends the copies between cards through VRAMShare ([changelog](../../CHANGELOG.md),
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

## RTX 3060 + GTX 1070 Ti, B550, NVIDIA's closed driver 580: llama.cpp's prompts on the newer card (works)

**In short:** a GTX 10 card beside a newer one makes llama.cpp's answers much faster but its prompts slower. With
the [sched-offload-peer](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/sched-offload-peer)
patch the newer card does the prompt work, copying the older card's weights over for each batch. Through the layer
that copy goes card to card, and prompts ran 3-5 % faster than with NVIDIA's own copy through system RAM, 6-35 % ahead
of the plain layer split, with the same answers.

| | |
|---|---|
| Cards | RTX 3060 12 GB in the CPU slot (PCIe 4.0 x16); GTX 1070 Ti 8 GB (Pascal) in the chipset slot (PCIe 3.0 x4) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 32 GB RAM |
| Software | Ubuntu 26.04, kernel 7.0.0-48, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; llama.cpp `0528f5a21` with sched-offload-peer, built with CUDA 12.9 for both cards; the layer with `VRAMSHARE_CUDA_IPC=1` |
| Who, when | our test machine, 2026-12-12 |

**Result**, Qwen3.8-27B UD-IQ4_XS (13.4 GiB, more than the RTX 3060 holds), `llama-bench`, layer split with
`GGML_SCHED_OFFLOAD_PEER=1`, prompt tokens per second, 3 repetitions each:

| Split, batches | Plain layer split | The patch, NVIDIA's copy | **The patch, through the layer** |
|---|---|---|---|
| `-ts 2/1`, 2,048 | 421 | 443 | **466** (+5 %) |
| `-ts 4/1`, 2,048 | 507 | 523 | **539** (+3 %) |
| `-ts 3/2`, 4,096 (`LLAMA_N_OUTPUTS_MAX=64`) | 382 | 499 | **517** (+4 %) |

- Generation is the same in every column (17.1 tokens/s at `-ts 2/1`, 18.5 at `-ts 4/1`). The RTX 3060 alone, with
  the rest of the model on the CPU: 591 prompt and 5.8 generation (`-ngl 44`).
- **Checks:** llama.cpp's perplexity (20 chunks of 2,048) 4.3771 through the layer, the same as with NVIDIA's copy
  (the plain split 4.3766, ± 0.067). The layer's `check.sh`: works, copies 3.2 GB/s against NVIDIA's 2.7-2.8. A test of
  every copy kind with the other card current (host to card, card to host, blocking, within a card, memsets), each
  byte compared: right. 0 driver errors.
- The weights cross from the GTX 1070 Ti into the RTX 3060's memory, written by the GTX 1070 Ti. Copies the other way
  are read by the GTX 1070 Ti (2.9 GB/s), because a GTX 10 card lets other cards map only a 256 MB window of its
  memory.
- The gain over NVIDIA's copy is small here because the GTX 1070 Ti's PCIe 3.0 x4 slot caps both routes.

**Result**, the same cards and model, llama.cpp's tensor split (`-sm tensor -ts 3/2`, 2,048-token batches) from the
[ready-to-run download with NCCL](https://github.com/Cinderella-Man/patches/blob/main/ggml-org/llama.cpp/NCCL.md), NVIDIA's NCCL 2.27.3:

| | prompt (pp2048) | generation (tg128) |
|---|---|---|
| llama.cpp's internal all-reduce (as its own Linux downloads, built without NCCL) | 261 | 21.1 |
| NCCL through system RAM (`via SHM`) | 385 | 22.7 |
| **NCCL through the layer** (`via P2P/CUMEM`) | **428** (+11 %) | **23.5** (+4 %) |

NCCL's log named the route in each run. With NCCL through the layer, the tensor split reads prompts as fast as the
layer split (421) and generates 37 % faster (17.1).

**On the way:** with `VRAMSHARE_CUDA_IPC=1`, llama.cpp aborted at the start: `CUDA error: invalid argument` in
`ggml_backend_cuda_set_tensor_async`. llama.cpp wrote a batch's input into one card while the other card was current.
CUDA allows that on its own memory but refused it on the layer's; the layer now makes the owning card current for such
copies and memsets. Then every copy into the GTX 1070 Ti tried to map 2 GB of its memory on the RTX 3060, failed, and
was retried (nearly 2,000 `Failed to map NvKmsKapiMemory` lines in the kernel log in a few minutes); the layer now
remembers a failed mapping and copies the other way. Building for the GTX 1070 Ti took CUDA 12 on Ubuntu 26.04
([troubleshooting](../troubleshooting.md#cuda-12-on-ubuntu-2604-unsupported-gnu-version-or-exception-specification-is-incompatible)).

**Not tested:** both cards on CPU lanes, where NVIDIA's own copy is slower and the layer's gain larger; llama-server
through the layer (without it: [the patch's page](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/sched-offload-peer#two-nvidia-cards-rtx-3060--gtx-1070-ti));
hours of load.

## RTX 3060 + RTX 3090, Intel Core i9-10900KF, the P2P guide's patched driver 620 (works, writes only)

**In short:** an Intel Core CPU passes writes between its slots but not reads. The layer as released did nothing there
for a user without root, and once that was fixed it read across and copied wrong data. Both are fixed (2026-12-15): on
such a CPU the layer now only pushes, and NVIDIA's own NCCL through it reaches the NCCL fork's speed.

| | |
|---|---|
| Cards | RTX 3060 12 GB and RTX 3090 24 GB, each in a CPU slot at PCIe 3.0 x8 |
| Board | Alienware, Intel Core i9-10900KF (10th generation), IOMMU in passthrough |
| Software | Ubuntu 26.04, kernel 7.0, the P2P guide's patched driver 620.73.04 with VRAMShare's `nvidia-drm` (the pair refused for CUDA P2P, `TNS`); NVIDIA's NCCL 2.32.7, PyTorch's own NCCL 2.27.5, llama.cpp built with NCCL |
| Who, when | a reader's machine ([the P2P guide's issue 10](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/10)), run by us over SSH, 2026-12-15 |

**Result:**

- `tools/cuda-layer/check.sh`: copies between the cards 6.6 GB/s through the layer against 3.0 through system RAM, every
  word right. A `cudaIpc` buffer of one card opened on the other by a program other than NCCL is refused (`peer access
  is not supported between these two devices`, NVIDIA's own answer without P2P): such a program would read across.
- PyTorch with its own NCCL through the layer, `NCCL_P2P_LEVEL=SYS`: all-reduce 6.0-6.14 GB/s, the NCCL fork's speed,
  against 4.05 through system RAM.
- llama.cpp, tensor split, NVIDIA's NCCL through the layer, Qwen3.8-27B Q4_K_M: prompts 1,146-1,189 tokens/s against
  1,028-1,057 without it (+11-13 %), generation 39.7 against 38.6; Qwen4-35B-A3B: prompts +7 %, generation 94.5 against
  92.8. The full table: [results/nccl.md](nccl.md#rtx-3060--rtx-3090-on-the-two-cpu-slots-of-a-core-i9-10900kf-works-writes-only).

**On the way:**

- The option file `/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` is readable by root only in `nvidia-drm`
  builds before 2026-12-15. The layer took "cannot read it" for "off" and carried no pair for any other user. It now
  takes a root-only file as on, and VRAMShare's change makes the file readable by everyone.
- Then the layer's copies came out wrong: it had the receiving card read from the sender (it pulls where both cards
  have their own CPU slot), and every such read returns `0xffffffff` on this CPU. It now recognises an Intel Core CPU
  and pushes every copy there, sets `NCCL_P2P_READ_ENABLE=0`, and opens the other card's `cudaIpc` buffers only for
  NCCL.

**Not tested:** vLLM, three or more cards, other Intel generations.
