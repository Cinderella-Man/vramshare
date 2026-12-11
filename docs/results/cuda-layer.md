# Results: the CUDA layer

- **What you find here:** every measurement behind [cuda-layer.md](../cuda-layer.md): NVIDIA's own NCCL, PyTorch,
  vLLM and llama.cpp through VRAMShare's CUDA layer, against the same programs through system RAM and over real CUDA
  P2P. Each machine is one report.
- **In short:** on GeForce cards with NVIDIA's stock driver the layer gave programs real P2P's speed: GPT training
  10 % faster on two RTX 3090s and 30 % on three, vLLM 10-39 %, llama.cpp's prompts 26 %, with every checked answer
  the same. On a Tesla V100 + RTX 3090 with the closed driver 580, NVIDIA's NCCL ran 15-28 % faster and llama.cpp's
  prompts 13 %.
- **Who it is for:** you own cards like these and want to know what to expect, or you want the number behind a claim.

| Cards | Driver | Result |
|---|---|---|
| [Three RTX 3090s, X570](#three-rtx-3090s-x570-nvidias-stock-driver-615-works) | NVIDIA's stock open 615 | **works**: real P2P's speed, three hours of load |
| [Tesla V100, RTX 3090 and RTX 2060, B550](#tesla-v100-rtx-3090-and-rtx-2060-b550-nvidias-closed-driver-580-works) | NVIDIA's closed 580 | **works**: 15-28 % faster than system RAM |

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
