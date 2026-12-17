# Three RTX 3090s on a Gigabyte X570 AORUS ULTRA, one behind the chipset (works)

**In short:** three RTX 3090s share memory in all six directions, with 0 wrong words in every test. These cards can also
use CUDA P2P with the P2P guide's patched driver, so VRAMShare was measured against both routes: the NCCL fork read
prompts 22 % faster than stock NCCL through system RAM (1,814 against 1,492 tokens/s on a 27B model, 96 % of CUDA P2P)
over a four-hour stress with every answer identical, and on NVIDIA's stock driver the CUDA layer gave NVIDIA's own NCCL,
PyTorch and vLLM the speed of real CUDA P2P. Where CUDA P2P is possible, take it. ComfyUI with what does not fit one
card kept on the other two: with 32 GB of RAM and a new prompt each image, 19 s per image instead of 41 s, as fast as
with 121 GB of RAM.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 5900X, one socket |
| Board | Gigabyte X570 AORUS ULTRA (AMD X570 chipset) |
| Cards | three RTX 3090 24 GB: two on CPU lanes (PCIe 4.0 x8 each), one in the chipset slot (PCIe 4.0 x4); 32 GB windows from geforce-bar1-resize (256 MB as they come); 121 GB of RAM |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04, kernel 7.0.0-44 and later -48; Ubuntu's driver 615.71.09 (open modules) with VRAMShare's change, later 620.73.04; the P2P guide's patched driver for the comparisons with CUDA P2P; llama.cpp, NCCL 2.32.7, the NCCL fork, PyTorch, vLLM |
| Who, when | another machine of mine, 2026-11-25 to 2026-12-04, and 2026-12-17 (ComfyUI) |

**Result:** five runs below: copies and llama.cpp's Vulkan backend (other pages call it D5), the setup steps run again
with 256 MB windows, the four-hour stress, the CUDA layer on the stock driver, and ComfyUI with two cards holding what
does not fit the third. The NCCL fork's series on these
cards: [release .4](../docs/results/nccl.md#release-4-final), [release .3](../docs/results/nccl.md#release-3-final),
[release .2](../docs/results/nccl.md#release-2-final), [one process per
card](../docs/results/nccl.md#one-process-per-gpu), [read or write
mode](../docs/results/nccl.md#read-or-write-mode-chosen-by-the-fork), [with CUDA P2P on as
well](../docs/results/nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones), [GPT
training](../docs/results/nccl.md#training-a-gpt-model-pytorch-ddp). Two of the three cards alone: [that
report](ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md).

**On the way:** in each run below.

**Not tested:** in each run below.

**The same machine with CUDA P2P:** the P2P guide's report of these cards, [ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md), for background.

The runs, as they were first written up:

<a id="d5-three-rtx-3090s"></a>
## Three RTX 3090s, one behind the chipset (works)

**In short:** three RTX 3090s share memory in all six directions, with 0 wrong words in every test. With one model
split across them in llama.cpp's Vulkan backend, 2048-token prompts went from 835 to 1,213 tokens per second (+45 %).
Generation stayed the same, and from about 32,000 prompt tokens on the gain is a few percent. For cards that CUDA
runs, like these, llama.cpp's CUDA backend built with NCCL is faster still: use that. Other pages call this report D5.

| | |
|---|---|
| Cards | three RTX 3090 24 GB: one card behind the chipset at PCIe 4.0 x4, two on CPU lanes at x8 each |
| Board | another board, an AMD X570 desktop board |
| Software | Ubuntu's driver 615.71.09 with the open modules, the 615 version of the change |
| Set for this test | each card's window 32 GiB (enlarged at runtime with [geforce-bar1-resize](../docs/glossary.md#geforce-bar1-resize), `RMForceStaticBar1=0` per card) and the IOMMU in passthrough; the cards ran at a 250 W power cap |
| Who | another machine of mine |

**Result**, three RTX 3090 24 GB with one behind the chipset at PCIe 4.0 x4, on driver 615.71.09 with the 615 version
of the change: every exported buffer is imported by both other cards, every card writes into both others at once, and
llama.cpp's [all-reduce](../docs/glossary.md#all-reduce), the exchange of partial results after every layer, runs over
three devices.

| Test | Result |
|---|---|
| Copies, 1 GiB, every word checked | 6.60 GB/s for each pair with the card behind the chipset (its x4 link), 13.1-13.2 GB/s between the two x8 cards; 4-byte copy 2.6-3.2 µs. Through system RAM (CUDA, stock driver): 4.0-4.1 GB/s, 15.5-18.8 µs |
| All six directions at once | 10 minutes (7 TB checked), then an hour with the copy engine (42.6 TB) and 15 minutes of shader writes (6.8 TB): 0 wrong words |
| llama.cpp, Qwen3.8-27B Q8_0, `-sm tensor -ts 1,1,1` | perplexity identical chunk for chunk; 20 greedy answers through llama-server identical token by token, also after 15 minutes of serving under load |
| Speed, `llama-bench`, routes alternated, same binary | 2048-token prompts 835 -> 1,213 tokens/s (**+45 %**), 512: +47 %; generation the same (37.2 -> 37.0). Layer split, same binary: prompts faster still (1,483) but generation at half the speed (18.5) |
| Reads while programs start and stop on the card being read (the case that freezes a V100 in a chipset slot, [troubleshooting](../docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)) | 386 runs, with the card behind the chipset and with one on CPU lanes as the card being read: none failed |

Long context, llama-server `-c 262144 -np 1`, one request per length with exactly that many prompt tokens, then 200
tokens generated; tokens per second, one run per length and route:

| Prompt tokens | Prompt, system RAM | Prompt, shared | Generation, system RAM | Generation, shared |
|---|---|---|---|---|
| 8,192 | 800 | 1,120 | 37.9 | 37.3 |
| 32,768 | 478 | 524 | 38.0 | 38.5 |
| 65,536 | 458 | 467 | 34.9 | 36.4 |
| 131,072 | 432 | 518 | 31.9 | 34.0 |
| 261,888 | 397 | 410 | 29.0 | 29.5 |

The 200 generated tokens were identical on both routes at every length. The cards' clocks varied between runs under the
power cap, so each figure carries about ±10 %. The gain is large at short prompts and shrinks to a few percent from
about 32,000 tokens on: the all-reduce per step stays the same size while the attention work grows with the context.

**Against CUDA on the same cards.** For cards that CUDA runs, use llama.cpp's CUDA backend built with
[NCCL](../docs/glossary.md#nccl), NVIDIA's library for moving data between cards
([nccl.md step 2](../docs/nccl.md#2-build-llamacpp-with-nccl) builds it); memory sharing is for pairs CUDA cannot join and
for Vulkan programs. Card to card, memory sharing copies exactly as fast as CUDA P2P with the P2P guide's patched
driver: 6.60 GB/s through the chipset's x4 link, 13.1-13.2 GB/s between the x8 cards, for both. In llama.cpp the two
cannot be compared one to one (memory sharing works only in the Vulkan backend, CUDA P2P only in the CUDA backend),
but llama.cpp's **CUDA backend built with NCCL** was faster on these cards than the Vulkan backend with memory
sharing, even without P2P: 1,366 tokens/s on 2048-token prompts and 51.2 generating on the stock driver (through
system RAM), 1,695 / 54.7 with the patched driver, against 1,213 / 37.0 here
([the P2P guide's three-cards.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/three-cards.md#llamacpp-build-it-with-nccl)).
Whole stacks compared on different days, not copy paths.

**On the way:** one `llama-bench` run in 41 aborted at exit with a heap corruption, not reproduced in 38 more tries
(with and without AddressSanitizer); after a two-hour benchmark (copies, shader writes, perplexity and serving),
unloading the changed module left one card's display engine hung until a reboot (the two earlier unloads were clean).
Neither is explained.

**Not tested:** anything beyond the limits of this test: about four and a half hours with the module loaded, one
board, one model, the machine's runtime state above (not its boot state with 256 MB windows). The copy test in that
boot state is the next report.

<a id="the-steps-run-again-on-three-rtx-3090s"></a>
## Three RTX 3090s with 256 MB windows, the setup steps run again (works)

**In short:** the setup steps of [dmabuf-615.md](../docs/dmabuf-615.md), followed as written from a fresh clone, work on
three RTX 3090s with their 256 MB windows: the test ends `ALL OK` in all four directions tried, with 0 wrong words.

| | |
|---|---|
| Cards | three RTX 3090s, one card behind the chipset, 256 MB windows |
| Board | AMD X570 |
| Software | driver 615, already installed |
| Who, when | another machine of mine, 2026-11-28 |

**Result:** [D0 to D3](../docs/dmabuf-615.md) were run again as written on 2026-11-28, from a fresh clone, with the cards'
256 MB windows: D0's checks (615 was already installed), D1 in 27 s, D2 `Y`, and D3 `ALL OK` in all four directions
tried, 0 wrong words, 6.60 GB/s through the chipset's x4 link and 13.2 GB/s between the two cards on CPU lanes.

<a id="three-rtx-3090s-on-driver-615-a-four-hour-stress"></a>
## Three RTX 3090s on driver 615: a four-hour stress (no failure, prompts 22 % faster)

**In short:** three RTX 3090s ran llama.cpp through the fork for 4 h 12 min without a failure. With the two lanes,
every answer matched stock NCCL's byte for byte. Prompts on the 27B model ran at 1,814 tokens per second against
1,492 with stock NCCL (+22 %), which is 96 % of real CUDA P2P on the same cards. Generation was the same as with
stock NCCL.

| Cards and their slots | Driver | When |
|---|---|---|
| Three RTX 3090s: one in a PCIe 4.0 x4 chipset slot, two on PCIe 4.0 x8 CPU lanes, 250 W caps | Ubuntu's stock `nvidia.ko` 615.71.09 with VRAMShare's 615 `nvidia-drm` ([dmabuf-615.md](../docs/dmabuf-615.md)), no CUDA P2P | 2026-11-27 |

This was the fork's first run beyond two cards, and its first on driver 615.

**Result:** NCCL builds a ring 0 -> 1 -> 2 -> 0 `via VRAM`, the chipset card included. llama.cpp-vramshare ran with
Qwen3.8-27B Q8_0 and Qwen3.8-Flash-Next IQ3_S: `llama-server` sessions of six requests (one of them an 8,000-token
prompt), temperature 0, every answer compared byte for byte, for 4 h 12 min:

| Setting | Sessions | Generation, tokens/s | Answers vs stock NCCL |
|---|---|---|---|
| 27B, MTP 3 (its own nextn layer), two lanes | 11 | 85.1-85.5 | **132 of 132 identical** |
| 27B, plain, two lanes | 11 | 49.8-50.0 | **132 of 132 identical** |
| 27B, DFlash2 draft (7 tokens), tensor split, two lanes | 10 | 89.4-89.6 | identical (control) |
| Flash-Next, plain, two lanes | 12 | 70.1-70.2 | **144 of 144 identical** |
| Flash-Next, DFlash2 draft (3), tensor split, two lanes | 12 | 114.0-114.2 | **144 of 144 identical** |
| every all-reduce card to card (both models) | 23 | 43.8-46.5 | differ (see below) |

- **Speed**: 27B prompts (`llama-bench -sm tensor -ub 2048`) ran at **1,814 tokens/s against 1,492 with stock NCCL
  (+22 %)**. That is 96 % of real CUDA P2P on the same cards (1,880-1,891). Generation was the same as stock (51.3:
  the shared-memory lane). Long prompts in the server ran +16-18 % on the 27B and +6-7 % on Flash-Next, a mixture of
  experts with less all-reduce per token of compute.
- **Every all-reduce card to card** (`NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_PROTO=Simple`) costs 37-46 %
  of generation (the copy engine's latency per small transfer), so keep the two lanes on three cards too. Its answers
  differ from stock NCCL's default, yet are identical to stock NCCL forced to the same Simple protocol (6 of 6 on each
  model). The protocol sums in another order; the data arrives intact.

**Checked:**

- **No failure** in 95 sessions (the 96th was the DFlash2 attempt before the draft fix below), no hang, nothing in
  the kernel log (Xid, PCIe errors, `nvidia-drm` errors, GSP timeouts). Every session repeated its setting's first
  answers byte for byte (1,140 answers).
- **The back-to-back test** (`stale_test` for N cards, every element of every all-reduce checked on the card, card to
  card 64 KiB-4 MiB and the two lanes 1-16 MiB, f32 and bf16): about 1.66 million all-reduces, 6.37 trillion
  elements, **0 wrong**. Perplexity over 16 chunks identical to stock NCCL chunk for chunk, both models.

**On the way:** **DFlash2 with `-sm tensor`** needs a draft with its own token embeddings and output head. A draft
without them borrows the target's, which tensor split cuts by vocabulary across the cards, and llama.cpp aborts
(`ggml-backend-meta.cpp:578`). [`scripts/dflash_add_head.py`](../scripts/dflash_add_head.py) copies the two
tensors from the target into the draft (pure Python, byte for byte). Then run the draft on one card (`-devd CUDA1`)
with `LLAMA_DFLASH_DEV=0` (the target's hidden states reach the draft by copies through system RAM).

## Three RTX 3090s, X570, NVIDIA's stock driver 615 (works)

**In short:** NVIDIA's stock driver offers no peer access between GeForce cards. With VRAMShare's option and the
layer, NVIDIA's own NCCL, PyTorch and vLLM ran as fast as over real CUDA P2P on the patched driver, on the same cards.
Three hours of load ended with every answer the same and nothing leaked.

| | |
|---|---|
| Cards | three RTX 3090 24 GB: one behind the X570 chipset (PCIe 4.0 x4), two on CPU lanes (PCIe 4.0 x8 each) |
| Board | Gigabyte X570 AORUS ULTRA, Ryzen 9 5900X, 121 GB RAM; Resizable BAR off, the memory window raised to 32 GB by geforce-bar1-resize; IOMMU in passthrough |
| Software | Ubuntu 26.04, kernel 7.0.0-44, Ubuntu's `nvidia-driver-615-open` 615.71.09 with VRAMShare's `nvidia-drm`; NVIDIA's NCCL 2.32.7, PyTorch 2.14 (vLLM 0.34) and 2.15, llama.cpp built with NCCL |
| Who, when | my test machine, 2026-12-03 and 2026-12-04 |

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

<a id="three-rtx-3090s-x570-comfyui-keeps-what-does-not-fit-one-card-on-the-other-two-works"></a>
## Three RTX 3090s, X570: ComfyUI keeps what does not fit one card on the other two (works)

**In short:** [ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) with both other cards holding
what does not fit the one ComfyUI runs on. MiniMax H3 (a 34 GB model, a 27 GB text encoder), a new prompt for each
image, so the text encoder and the model push each other off the card every time: with 32 GB of RAM, 43 s per image
for ComfyUI at its best (one card: its own options to put the text encoder and the VAE on the other cards took 57-65
s), 18.6 s with the two other cards, as fast as the same machine with 121 GB of RAM; with 16 GB, 53 s against 27 s.
Every image pixel for pixel the same as ComfyUI's own. The one-card runs and the setup:
[the two-card report](ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-x570-comfyui-keeps-what-does-not-fit-one-card-on-the-other-works).

| | |
|---|---|
| Cards | RTX 3090 running ComfyUI (CPU lanes, PCIe 4.0 x8); RTX 3090 (CPU lanes, x8) and RTX 3090 (behind the chipset, PCIe 4.0 x4) holding the rest; power limit 250 W each |
| Software | the P2P guide's patched 620.73.04 (CUDA P2P), ComfyUI v0.49.0, ComfyUI-GPU-Offload 0.1.0 and 0.2.0 |
| When | 2026-12-17 |

**Result** (MiniMax H3, 10 steps at 1024x1024, a new prompt each image, seconds per image after the first):

| RAM | ComfyUI alone | Two other cards | Disk read per image |
|---|---|---|---|
| 32 GB | 41.24 / 41.37 | **20.71 / 19.78 / 18.55** (again with 0.1.0: 21.09 / 19.78 / 18.42) | 49.6 GB alone, 0 with the cards |
| 16 GB | 51.87 / 52.16 / 52.16 | **25.34 / 26.08 / 24.78** | 62.9 GB alone, 17.1 GB with the cards |
| 121 GB, for comparison | 19.59 / 19.22 / 19.61 | | 0 |

**Every side at its best, 6 images per row (again 2026-12-17, 0.2.0; the median of the images after the first):**

| RAM | ComfyUI, one card | ComfyUI, text encoder on the x8 card, VAE on the chipset card | The package, two other cards |
|---|---|---|---|
| 32 GB | **43.16**, 49.6 GB read | 56.71, 88.0 GB read | **18.55** (18.40-21.06), 0 GB |
| 16 GB | **52.68**, 62.9 GB read | 110.42, 63.0 GB read | **26.55** (25.15-26.56), 17.1 GB |

ComfyUI's text encoder alone on the x8 card was slower still (65.34 s at 32 GB). The package with the text encoder on
the chipset card through ComfyUI's own node and the rest on the x8 card: 19.26 s at 32 GB, 105.92 s at 16 GB.

The x8 card holds the 15 GB copied in at every step; the chipset card and the rest of the x8 card hold 32 GB of the
weights that come back after each switch, which ComfyUI would otherwise read from the model file again.

**On the way:** at first the per-step weights landed half on the chipset card, which feeds at 6.6 GB/s against 13.3
from the x8 card: sampling fell from 1.54 to 1.01 steps per second until the package put them on the faster card first.

**Not tested:** NVIDIA's stock driver itself, video models, other ComfyUI versions.
