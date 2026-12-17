# GTX 750 Ti + RTX 3090, the GTX 750 Ti in the chipset slot (works with limits)

**In short:** a GTX 750 Ti (Maxwell, the oldest generation NVIDIA's driver 580 runs) shares memory with an RTX 3090, and
a model split across both gives identical answers. It only costs speed: llama.cpp read prompts at 280 tokens/s across
the pair against 1,533 on the RTX 3090 alone. Copies run at 2.95 / 3.28 GB/s against 2.52 / 2.80 through system RAM; the
GTX 750 Ti shares buffers of up to about 192-224 MiB.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3090 24 GB in the CPU slot (PCIe 4.0 x16), 32 GB window; GTX 750 Ti 2 GB (GM107) in the chipset slot (PCIe 3.0 x4), fixed 256 MB window |
| Switches, splitters, cables | none |
| Software | NVIDIA's closed 580.178.04 (NVIDIA's last branch for Maxwell) with VRAMShare's `nvidia-drm`; Vulkan 1.4; llama.cpp-vramshare and the NCCL fork |
| Who, when | my test rig, 2026-11-27 |

**Result:** two runs below: copies, and llama.cpp and NCCL's all-reduce through the fork.

**On the way:** on this card the fork's `release` ordering gave wrong values twice; `readback`, the default now, gave
none (below).

**Not tested:** the GTX 750 Ti on CPU lanes beside the RTX 3090 alone (it ran on a splitter with other cards: [three generations](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx750ti-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md)).

The runs, as they were first written up:

<a id="gtx-750-ti--rtx-3090-maxwell--ampere-no-v100"></a>
## GTX 750 Ti + RTX 3090, the oldest generation the driver runs (works with limits)

**In short:** a GTX 750 Ti shares memory with an RTX 3090, and a model split across both gives identical results. As
a llama.cpp partner a GTX 750 Ti only costs speed (Qwen3.8-27B with DFlash2: 98 tokens/s on the RTX 3090 alone, 22.5
split across both): this pair shows coverage, not a gain. The copies run at 2.95 / 3.28 GB/s, against
2.52 / 2.80 GB/s through system RAM, and the GTX 750 Ti shares only buffers of up to about 192-224 MiB.

| | |
|---|---|
| Cards | the V100 swapped for a **GTX 750 Ti** (GM107, Maxwell, 2 GB) in the same PCIe 3.0 x4 chipset slot; the RTX 3090 (Ampere) in the CPU slot (PCIe 4.0 x16) |
| Board | the same board as the reports above: B550 board, Ryzen 9 3900X |
| Software | the same driver, closed 580.178.04; Vulkan 1.4 on both cards |
| Who | my test rig |

**Result:** the steps are [volta-dmabuf.md](../docs/volta-dmabuf.md)'s V1-V4, unchanged, with the GTX 750 Ti (2 GB) in the
PCIe 3.0 x4 chipset slot and the RTX 3090 in the PCIe 4.0 x16 CPU slot, on the closed 580.178.04. 580 is NVIDIA's last
branch for Maxwell, and only its closed package runs it. The stock `nvidia-drm` refuses the import
(`no common memory type`), the changed one allows it.

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy RTX 3090 -> 750 Ti (192 MiB) | 2.52 GB/s | **2.95 GB/s** |
| Copy 750 Ti -> RTX 3090 (1 GiB) | 2.80 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 192 MiB x 100 each, three rounds) | | **5.63 GB/s** (2.75 + 2.88) |
| A 4-byte copy, 3090 -> 750 Ti / 750 Ti -> 3090 | 14.4 / 18.1 µs | **2.39 / 1.94 µs** |
| Reads of the other card's memory | | 1.16 / 1.29 GB/s |

Soak, 20 runs, one direction at a time (192 MiB of the GTX 750 Ti's memory, 1 GiB of the RTX 3090's): 20/20 `ALL OK`,
0 wrong words, nothing new in the kernel log. Medians (in the table): writes 2.95 / 3.28 GB/s, reads 1.16 / 1.29 GB/s,
4-byte copy 2.39 / 1.94 µs (the GTX 750 Ti's memory / the RTX 3090's memory).

The same chipset slot gives the same speeds as with the V100: the slot is the ceiling, not the card. llama.cpp's Vulkan
backend, Qwen3-0.6B Q8_0 split across both cards with
[tensor parallel](../docs/glossary.md#tensor-parallel-tensor-split-layer-split) (`-sm tensor`: every card works on every
layer), perplexity over 8 chunks: 20.3075 through the shared memory and 20.3075 through system RAM, identical chunk
for chunk. Perplexity is a score of the model's output on a text, so equal scores mean equal results.

CUDA programs can use it through the [NCCL fork](../docs/glossary.md#nccl-fork), VRAMShare's own build of NVIDIA's library
for moving data between cards ([nccl.md](#maxwell-a-gtx-750-ti-with-an-rtx-3090)); CUDA P2P for this pair does
not work, also with NVIDIA's [`ForceP2P`](../docs/glossary.md#forcep2p) key
([how-it-works.md](../docs/how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

**On the way:** like the GTX 1070 Ti, the GTX 750 Ti has a fixed 256 MB window (no Resizable BAR on Maxwell), so it
shares buffers of up to about 192-224 MiB; the RTX 3090's own buffers have no such limit.

<a id="maxwell-a-gtx-750-ti-with-an-rtx-3090"></a>
## GTX 750 Ti + RTX 3090, a Maxwell card (works, not faster than the RTX 3090 alone)

**In short:** a GTX 750 Ti works with the fork beside an RTX 3090, and the answers are right. It does not make the
RTX 3090 faster: llama.cpp read prompts at 280 tokens per second across the pair, against 1,533 on the RTX 3090
alone. Against stock NCCL the fork was ahead on prompts (280 against 260) and level on generation (16.7). On this
card the `release` ordering gave wrong values twice. `readback`, the default now, gave none.

| Cards and their slots | Driver and software | When |
|---|---|---|
| GTX 750 Ti (GM107, Maxwell, 2 GB, 256 MB [window](../docs/glossary.md#bar1-the-memory-window)) in a PCIe 3.0 x4 chipset slot + RTX 3090 (PCIe 4.0 x16) | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` ([copies.md](#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)); the fork built with Ubuntu's CUDA 12.4 for `compute_50` + `sm_86` | 2026-11-27 |

**Result, llama.cpp:** llama.cpp's CUDA backend runs across the pair (llama.cpp-vramshare, `-sm tensor`). It is
slow, though: the 750 Ti's compute holds every step back.

| Qwen3.8-27B UD-Q3_K_XL, tokens/s | RTX 3090 alone | 750 Ti + 3090, NCCL | 750 Ti + 3090, this fork |
|---|---|---|---|
| llama-bench, prompt 512 / generation | 1,533 / 47.2 | 260 / 16.7 | 280 / 16.7 |
| llama-server, MTP 3 | 79.3 | 19.0 | 19.0 |
| llama-server, DFlash2 draft | 98.3 | 22.5 | 22.5 |

A coverage result: a Maxwell card works with the fork, it does not make a 3090 faster.

**Result, all-reduce:** the transport comes up on the Maxwell card
(`VRAMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 750 Ti`, connections `via VRAM`). `all_reduce_perf`, every
result checked, 0 wrong:

| | 8 B | 2 MiB | 8 MiB | 128 MiB |
|---|---|---|---|---|
| NCCL (shared memory in system RAM) | 13.7 µs | 1.75 GB/s | 1.82 GB/s | 1.85 GB/s |
| **this fork, two lanes** | 13.5 µs | **2.24 GB/s** | **2.62 GB/s** | **2.66 GB/s** |
| this fork, every all-reduce card to card | 122.7 µs | 2.37 GB/s | 2.62 GB/s | 2.66 GB/s |

The same as the V100 + RTX 3090 in that slot: the slot is the ceiling.

**Checked:**

- Qwen3-0.6B: perplexity identical through the fork and through stock NCCL, chunk for chunk.
- Qwen3.8-27B UD-Q3_K_XL split 1:23 with MTP and DFlash2 drafting: every answer identical through the fork and
  through stock NCCL.

**On the way:**

- **`release` (the default then) was not safe on this card.** The back-to-back test with every all-reduce card to
  card (`stale_test`, fresh process each run, 3000 per size) gave, with `release`, **wrong values twice in about 50
  runs**: 64 and 1,152 elements, each time at 64 KiB, the first all-reduces of a fresh connection, in the 750 Ti's
  results. With **`readback`, 0 wrong in 48 runs** (over 480,000 all-reduces, 59 billion elements checked).
- The cause is not known (the 750 Ti's writes through its window seen out of order?). The V100 + RTX 3090 never
  showed it ([above](ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md#tesla-v100--rtx-3090-all-reduce-and-llamacpp)). This and the slow-link failures made
  `readback` the default
  ([safe by default](../docs/nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere)).
- **Use `-ub 512`**: at 2048 the 750 Ti's 2 GB runs out.
- **Building the test**: NCCL builds for sm_50. nccl-tests' all-to-all test needs sm_60 and up, so build
  `all_reduce_perf` alone: `make -C src MPI=0 ... ../build/all_reduce_perf`.
