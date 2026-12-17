# Tesla V100 + RTX 3090, the Tesla V100 in the chipset slot (works)

**In short:** a Tesla V100 and an RTX 3090 are two generations, which CUDA will not pair. With VRAMShare they copy into
each other at 2.96 / 3.26 GB/s, as fast as CUDA P2P between two RTX 3090s in the same slots, against 2.50 / 2.79 GB/s
through system RAM. llama.cpp read prompts 29 % faster through the NCCL fork (932 against 720 tokens/s) and 18 % faster
through memory sharing in its Vulkan backend; generation stayed about the same.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3090 24 GB in the CPU slot (PCIe 4.0 x16), 32 GB window (Resizable BAR); Tesla V100-PCIE-32GB in the chipset slot (PCIe 3.0 x4), 32 GB window from the factory |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44; NVIDIA's closed driver 580.178.04 with VRAMShare's `nvidia-drm`; llama.cpp's Vulkan backend with the all-reduce through shared memory; llama.cpp's CUDA backend with NCCL 2.32.6 and with the NCCL fork |
| Who, when | my test rig, 2026-11-24 to 2026-11-26 |

**Result:** three runs, each below with its numbers: copies with every word checked (other pages call it V5),
llama.cpp's Vulkan backend (V6), and llama.cpp's CUDA backend and NCCL's all-reduce through the fork (the all-reduce
2.63 against 1.82 GB/s at 128 MiB, +44 %). With the two cards' slots swapped the gain turns into a loss: [that
report](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset.md).

**On the way:** the Tesla V100 in a chipset slot can freeze (`Xid 62`) while the other card reads its memory and a
program starts or stops on it
([troubleshooting](../docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
Writes into it are not affected.

**Not tested:** vLLM in this layout (it ran with both cards on a splitter: [that report](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx3090-splitter_rtx2060-chipset.md)); drivers other than 580.

The runs, as they were first written up:

<a id="tesla-v100-pairs-on-driver-580"></a><a id="v5-results"></a>
## Tesla V100 + RTX 3090, the Tesla V100 in a chipset slot (works)

**In short:** a Tesla V100 and an RTX 3090 copy into each other at 2.96 / 3.26 GB/s, against 2.50 / 2.79 GB/s through
system RAM, which is the route CUDA takes for this pair. That is the speed of real
[CUDA P2P](../docs/glossary.md#p2p-peer-to-peer-peer-access), NVIDIA's own direct route between two cards, on two RTX 3090s
in the same two slots. Reading the other card's memory is slower than writing into it. Other pages call this report
V5.

<a id="test-rigs"></a>
The machine is the right column: my test rig, 2026-11-24. The left column is the second machine, of
[the two Tesla V100s](ryzen7-5700x_asus-tuf-gaming-b450-plus-ii_tesla-v100-32gb_tesla-v100-32gb-chipset.md#two-tesla-v100s-one-in-a-pcie-20-x4-chipset-slot-works).

| | Two V100s | V100 + RTX 3090 (the test rig) |
|---|---|---|
| Board, CPU | ASUS TUF GAMING B450-PLUS II, Ryzen 7 5700X | B550 board, Ryzen 9 3900X |
| GPU in the CPU slot | Tesla V100-PCIE-32GB, PCIe 3.0 x16 | RTX 3090 (GA102), PCIe 4.0 x16, 32 GB window (Resizable BAR) |
| GPU in the chipset slot | Tesla V100-PCIE-32GB, **PCIe 2.0 x4** | Tesla V100-PCIE-32GB, PCIe 3.0 x4 |
| Memory windows | 32 GB each, from the factory | 32 GB each |
| Software | Ubuntu 24.04.5, kernel 7.0.0-43, `nvidia-driver-580` 580.178.04 (Ubuntu's prebuilt modules), CUDA 12.9 | Ubuntu 26.04.1, kernel 7.0.0-44, `nvidia-driver-580` 580.178.04 (DKMS), Ubuntu's CUDA 12.4 |

Both run `iommu=pt`, the [IOMMU in passthrough mode](../docs/glossary.md#iommu-passthrough-iommupt), which lets traffic
pass between two cards ([machine-setup.md step 2](../docs/machine-setup.md#2-iommu-in-passthrough-mode)).
[Resizable BAR](../docs/glossary.md#resizable-bar-above-4g-decoding) is the BIOS setting that gives a card a window as
large as its memory. A V100 PCIe has no fan: give it airflow straight through its fins. It takes an 8-pin CPU (EPS)
power plug, not a PCIe one.

<a id="tesla-v100--rtx-3090-against-cuda-p2p"></a>
**Result, against CUDA P2P:**

| | Through system RAM (CUDA today) | **Memory sharing** | Real CUDA P2P, RTX 3090 pair ([benchmarks.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/benchmarks.md)) |
|---|---|---|---|
| Copy one way, 3090 -> V100 / V100 -> 3090 | 2.50 / 2.79 GB/s | **2.96 / 3.26 GB/s** | 2.96 / 3.27 GB/s |
| Both ways at once (writes) | | **5.62 GB/s** | 5.52 GB/s |
| A small (4-byte) copy | 17.0 / 19.5 µs | **1.0-2.4 / 2.1-3.1 µs** | 1.06 / 1.90 µs |
| Byte-exact checks | | 20 runs x 1 GiB, 0 wrong words | |

Same two slots in all three columns, so the same PCIe ceiling: the V100's chipset slot (PCIe 3.0 x4).

**Result, each direction:** Tesla V100 + RTX 3090, 64 MiB, every word checked. The V100 sits in the B550 board's
chipset slot, **PCIe 3.0 x4** (about 3.3 GB/s each way at most), the RTX 3090 in a CPU slot (PCIe 4.0 x16): the x4
link sets every speed below, for any route between the two cards. Each row names the card whose memory is shared and
the card whose [copy engine](../docs/glossary.md#copy-engine), the part of a card that copies memory, does the work.

| | Copies into the other card | Reads from it | 4-byte copy |
|---|---|---|---|
| V100's memory, 3090's copy engine | 2.96 GB/s | 1.14 GB/s | 1.04 µs |
| 3090's memory, V100's copy engine | 3.27 GB/s | 2.93 GB/s | 2.08 µs |
| Both ways at once (1 GiB, writes) | 2.76 + 2.86 = **5.62 GB/s** | | |

Soak, 20 runs at 1 GiB, one direction at a time: 20/20 `ALL OK`, 0 wrong words, nothing in the kernel log. Medians:
writes 2.96 / 3.26 GB/s, reads 1.14 / 1.38 GB/s, 4-byte copy 2.39 / 3.11 µs. Writes hold their speed at 1 GiB, reads of
the RTX 3090's memory drop (2.93 GB/s at 64 MiB): write across, do not read across.

**On the way:** a Tesla V100 in a chipset slot can freeze while another card reads its memory and a program starts or
stops on it
([troubleshooting](../docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
Writes into it are not affected.

<a id="tesla-v100--rtx-3090-v6"></a>
## Tesla V100 + RTX 3090, the Tesla V100 in the x4 chipset slot (works)

**In short:** with Qwen3.8-27B split across a Tesla V100 and an RTX 3090, the all-reduce through shared video memory
reads prompts 18 % faster and generates 3.5 % faster than through system RAM, with the same results. Two limits.
llama.cpp's CUDA backend built with NCCL reads prompts 74 % faster and generates 15 % faster than the Vulkan backend
with memory sharing, so use that for llama.cpp on this pair. And the gain belongs to this slot layout:
[with the slots swapped](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset.md#tesla-v100--rtx-3090-with-the-slots-swapped-slower-with-memory-sharing-works) it is a loss.
Other pages call this report V6.

| | |
|---|---|
| Cards | Tesla V100 in the x4 [chipset slot](../docs/glossary.md#cpu-slot-cpu-lanes-chipset-slot), RTX 3090 in the x16 slot |
| Board | the B550 board of [copies.md](#test-rigs) |
| Software | NVIDIA's closed driver 580; llama.cpp's Vulkan backend with the change of [volta-dmabuf.md V6](../docs/volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory) |
| Who, when | my test rig; the comparison with the CUDA backend on 2026-11-26 |

**Result, correctness:** Qwen3-0.6B Q8_0, perplexity over 16 chunks of 512 tokens of the P2P guide's own text:

| | Perplexity |
|---|---|
| layer split | 18.3425 +/- 0.95615 (different arithmetic) |
| tensor-parallel, upstream all-reduce | **18.3614 +/- 0.95733** |
| tensor-parallel, patched build, variable unset | **18.3614 +/- 0.95733** |
| tensor-parallel, all-reduce through shared video memory | **18.3614 +/- 0.95733** |

**Result, speed on a small model:** `llama-bench`, 5 repetitions, tokens per second:

| Qwen3-0.6B Q8_0 | Prompt, 512 | Prompt, 2048 | Generation, 128 |
|---|---|---|---|
| layer split | 12216 | 12547 | 318 |
| tensor-parallel, upstream all-reduce | 4115 | 3787 | 168 |
| tensor-parallel, all-reduce through shared video memory | 5048 (**+23 %**) | 4562 (**+20 %**) | 175 (**+4 %**) |

The all-reduce through shared video memory makes tensor-parallel 20-23 % faster on prompts. On a model this small,
splitting by layer is still faster than either: each layer is so little work that exchanging results after every layer
dominates.

**Result, speed on a 27B model:** **Qwen3.8-27B Q8_0**
([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-Q8_0.gguf),
29 GB, sha256 `a680f44a...`), split across the V100 and the RTX 3090. Perplexity over 8 chunks of 512 tokens: upstream
all-reduce and all-reduce through shared video memory both give **5.9896 +/- 0.32753**; the log shows a 40 MiB receive
buffer in each card. Speed, `llama-bench`, 3 repetitions, tokens per second:

| Qwen3.8-27B Q8_0 | Prompt, 512 | Prompt, 2048 | Generation, 128 |
|---|---|---|---|
| layer split | 433 +/- 48 | **504** | 23.3 |
| tensor-parallel, upstream all-reduce | 347 | 347 | 27.9 |
| tensor-parallel, all-reduce through shared video memory | 410 (**+18 %**) | 412 (**+18 %**) | **28.9** (+3.5 %) |

On the big model tensor-parallel pays off for generation: 27.9 tokens per second against 23.3 split by layer, which is
upstream's tensor parallelism at work. The all-reduce through shared video memory adds 3.5 % on top (28.9, the fastest
of the three for generation) and 18 % on prompts. Split by layer still reads a long prompt fastest.

**Result, against llama.cpp's CUDA backend:** for llama.cpp on this pair, use the CUDA backend built with
[NCCL](../docs/glossary.md#nccl), NVIDIA's library for moving data between cards; memory sharing speeds up the Vulkan
backend and other Vulkan programs. The CUDA backend with NCCL reads prompts 74 % faster and generates 15 % faster than
the Vulkan backend with memory sharing, with no memory sharing and no P2P at all. [nccl.md](../docs/results/nccl.md) has the CUDA
backend on this pair with VRAMShare's NCCL fork.

How it was measured: the same cards in the first layout (V100 in the x4 chipset slot), the same day as the slot
comparison below (2026-11-26), the same model and command, two rounds with the routes alternated; the CUDA routes
from the same llama.cpp commit built with CUDA 12.4 (CUDA 13 has no sm_70) and NCCL 2.32.6 for sm_70 + sm_86.
sm_70 and sm_86 are CUDA's names for the generations of the Tesla V100 and the RTX 3090. CUDA refuses
[peer access](../docs/glossary.md#p2p-peer-to-peer-peer-access), one card reaching straight into the other's memory,
between two architectures, so every CUDA route goes through system RAM. Tokens per second:

| Route | Prompts, 512 | Prompts, 2048 | Generation, 128 |
|---|---|---|---|
| Vulkan, all-reduce through system RAM | 347 | 347 | 27.9 |
| Vulkan, all-reduce through shared video memory | 412 | 412 | 28.9 |
| CUDA, generic copies through system RAM (`GGML_CUDA_ALLREDUCE=none`) | 419 | 420 | 33.1 |
| CUDA, built-in all-reduce through pinned system RAM | 668 | 647 | **34.7** |
| **CUDA with NCCL** (NCCL's shared memory in system RAM) | **739** | **719** | 33.2 |

Perplexity over 8 chunks: 5.9896 on both Vulkan routes, 5.993-5.996 on the CUDA routes, all within the ±0.33 error bar
but not identical to each other.

**Not tested:** why the CUDA routes differ (llama.cpp's NCCL path reduces some tensors in bf16) is still to be checked.

<a id="tesla-v100--rtx-3090-all-reduce-and-llamacpp"></a>
## Tesla V100 in a chipset slot + RTX 3090: llama.cpp and all-reduce (prompts up to 29 % faster)

**In short:** with the Tesla V100 in the narrow chipset slot, plain llama.cpp read a 2048-token prompt at 932-933
tokens per second with the fork, against 720 with stock NCCL (+29 %). On top of llama.cpp's own tensor-parallel
speed-ups the fork added 5 %. Generation was the same on every route. These figures use the fork's `release`
ordering, which is now an opt-in for fast links. With `readback` and the V100 fetching its own data, plain llama.cpp
gained 16 %. Plain `readback`, the default now, was not measured in this layout.

| Cards and their slots | Driver and software | When |
|---|---|---|
| Tesla V100 (PCIe 3.0 x4, a slot wired through the board's chipset) + RTX 3090 (PCIe 4.0 x16) | NVIDIA's closed driver 580.178.04 with VRAMShare's `nvidia-drm`, NCCL 2.32.6 | 2026-11-26 |

**Result, llama.cpp:** Qwen3.8-27B Q8_0, `-sm tensor`, tokens per second on a 2048-token prompt, 2 rounds each. The
last column is generation, the same for every route:

| llama.cpp | stock NCCL | **fork (`release`)** | fork, `readback` + `NOREAD` | generation, all |
|---|---|---|---|---|
| plain (upstream as of 2026-11-24) | 720 | **932-933 (+29 %)** | 836 (+16 %) | 33.1-33.3 |
| with its tensor-parallel speed-ups, `-ts 3/1 -ub 2048` (best prompts) | 974-975 | **1,017-1,028 (+5 %)** | 931-937 (-3 %, older build) | 33.7-33.8 |
| the same at `-ts 3/2` (best generation), `readback` | 921-927 | | 909-910 (-1.6 %) | 37.4 |
| the same at `-ts 3/2`, 8k / 32k-token prompts, `readback` | 821 / 552 | | 818 / 550 | 36.0 at 8k, 34.1-34.6 at 32k |

With llama.cpp's speed-ups, moving data overlaps with computing. What counts then is how little the transfer
disturbs the cards, as well as its speed. With the V100 fetching its own data (`NOREAD`: its copy engine then works
both directions), `readback` cost more there than it saved. `release` (every card writes its own data, no read
across) came out ahead. Both links in this machine are fast, where `release` is safe.

**Result, all-reduce:** NCCL's `all_reduce_perf`, two cards:

| | 8 B | 2 MiB | 8 MiB | 128 MiB |
|---|---|---|---|---|
| NCCL (shared memory in system RAM) | 13.6 µs | 1.75 GB/s | 1.80 GB/s | 1.82 GB/s |
| this fork, `readback` with the V100 in `NCCL_VRAMSHARE_NOREAD` (it fetches its data itself) | 13.0 µs | 1.52 GB/s | 1.94 GB/s | 1.94 GB/s |
| **this fork, `release`** (an opt-in since 2026-11-27: fast links only) | 13.0 µs | **2.18 GB/s** | **2.60 GB/s** | **2.63 GB/s** |

The ceiling is the V100's PCIe 3.0 x4 slot with both directions busy, about 2.8 GB/s: these numbers measure the slot
as much as the method. Two cards in faster slots move several times more: 13.1 GB/s between two RTX 3090s on PCIe 4.0
x8 lanes, on driver 615 ([copies.md D5](ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#d5-three-rtx-3090s)). Small all-reduces go through NCCL's own
shared memory, which is in system RAM, either way (the fork's two lanes).

**Checked:** every NCCL result was checked. Every llama.cpp comparison gave identical perplexity, chunk for chunk.
Perplexity is llama.cpp's score over a fixed text: the same score on every chunk means the same results.

**Not tested:** `readback` without `NOREAD`, the default now, was not measured in this layout. On the same two cards
with CPU lanes it was 0.5 % behind `release`
([safe by default](../docs/nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere)).
