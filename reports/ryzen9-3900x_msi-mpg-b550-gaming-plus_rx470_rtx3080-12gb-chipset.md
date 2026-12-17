# Radeon RX 470 + RTX 3080 12 GB, the RTX 3080 behind the chipset (works with limits)

**In short:** an NVIDIA card and an AMD card read and write each other's video memory, every word checked. As storage,
the RX 470's memory served the RTX 3080's random reads as fast as system RAM and 12 to 56 times faster than an NVMe SSD
for rows of 64 to 256 bytes. llama.cpp, PyTorch and vLLM ran across both cards, with limits that come from the RX 470's
4 GB and its old architecture; a llama.cpp patch made prompts four times faster.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Sapphire Radeon RX 470 4 GB (Polaris) in the CPU slot (PCIe 3.0 x16), 4 GB window; RTX 3080 12 GB in the chipset slot (PCIe 3.0 x4), 256 MB window (Resizable BAR off); 8 GB of RAM |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44, `iommu=pt`; NVIDIA's closed 580.178.04 with its own `nvidia-drm` and with VRAMShare's; `amdgpu_nv_peer`; Mesa 26 (RADV); llama.cpp, PyTorch 2.14, vLLM 0.35; ROCm on the AMD side |
| Who, when | my test rig, 2026-12-07 to 2026-12-09 |

**Result:** four runs below: memory sharing both ways and the RX 470 as storage, one model across both in llama.cpp, the
offload patch, PyTorch and vLLM. The first run also covers the other slot layout, with the RX 470 behind the chipset
([that report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-chipset_rtx3080-12gb-splitter.md)). Both cards on CPU lanes:
[the splitter](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md).

**On the way:** on a split CPU slot the RX 470 did not start until the BIOS's Re-Size BAR was on ([both on CPU
lanes](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md)).

**Not tested:** in each run below.

The runs, as they were first written up:

<a id="radeon-rx-470--rtx-3080-12-gb"></a>
## Radeon RX 470 + RTX 3080 12 GB, AMD B550 board (works with limits)

**In short:** both cards reach each other's video memory, with nothing copied through system RAM. The RTX 3080 reads
the RX 470's memory as fast as system RAM once the RX 470 sits on CPU lanes. Behind the chipset it reads it five times
more slowly. On a split CPU slot the RX 470 did not start at all (it did later, with the BIOS's Re-Size BAR on:
[the fifth report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB (BAR1 window 256 MB, Resizable BAR off); Sapphire Radeon RX 470 4 GB (Polaris; `amdgpu` gives it a 4 GB window, all of its video memory) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM; NVMe SSD Samsung PM9A1 class (PCIe 4.0 x4, CPU lanes). Two slot layouts, below |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44 (`CONFIG_PCI_P2PDMA=y`, `CONFIG_DMABUF_MOVE_NOTIFY=y`), `iommu=pt`; NVIDIA 580.178.04 closed, with NVIDIA's own `nvidia-drm` and with VRAMShare's; Mesa 26.0.8 (RADV) for the AMD card; `amdgpu_nv_peer` ([tools/amd](../tools/amd)); CUDA 13.5 |
| Who, when | my test rig, 2026-12-07 |

| Layout | Radeon RX 470 | RTX 3080 |
|---|---|---|
| A | chipset slot (PCI_E3, PCIe 3.0 x4) | CPU slot through a splitter (PCIe 3.0 x4) |
| B | CPU slot (PCI_E1, PCIe 3.0 x16, BIOS lane setting "Auto") | chipset slot (PCI_E3, PCIe 3.0 x4) |

**Result.** Every copy and every gathered row checked word by word: all correct.

Storage, layout B: the RTX 3080's CUDA kernel gathers random rows from a 1 GiB table (256 MiB of rows per pass, three
passes timed; 4096 rows compared word by word), two runs, within 1 %. One thread chasing pointers gives the time of a
single read. The SSD: random 4 KiB reads (`O_DIRECT`, no page cache) from an 8 GiB file, 10 s each, with 1, 32 and
128 reads in flight. Tools: `xv_lookup.cu`, `xv_ssd.c` in [tools/amd](../tools/amd).

| Row size | RTX 3080's own VRAM | **RX 470's VRAM** | system RAM | NVMe SSD, 32 in flight | NVMe SSD, 128 in flight |
|---|---|---|---|---|---|
| 64 B | 2,810-5,630 M rows/s | **29.8 M** (1.90 GB/s) | 29.8 M (1.90 GB/s) | 0.53 M | 0.93 M |
| 256 B | 3,234-3,237 M | **11.3-11.4 M** (2.89-2.91 GB/s) | 11.1-11.2 M (2.85-2.87 GB/s) | 0.53 M | 0.93 M |
| 1 KiB | 806-808 M | **2.81-2.82 M** (2.88-2.89 GB/s) | 2.78-2.79 M | 0.53 M | 0.93 M |
| 4 KiB | 205-206 M | **0.70 M** (2.87-2.88 GB/s) | 0.70 M (2.87-2.88 GB/s) | 0.53 M (2.16 GB/s) | 0.93 M (3.79 GB/s) |
| one read alone | 0.45 µs | **2.86-2.87 µs** | 2.12 µs | 43 µs (1 in flight); 60 / 138 µs under load | |

The same in layout A, with the RX 470 behind the chipset:

| Row size | RX 470's VRAM | system RAM (RTX 3080 on CPU lanes here) |
|---|---|---|
| 64 B | 8.7-9.8 M rows/s (0.56-0.63 GB/s) | 45.8 M (2.93 GB/s) |
| 256 B | 1.95-2.34 M (0.50-0.60 GB/s) | 13.1 M (3.36 GB/s) |
| 1 KiB | 0.49-0.56 M (0.50-0.57 GB/s) | 3.28 M (3.36 GB/s) |
| 4 KiB | 0.13 M (0.53-0.55 GB/s) | 0.82 M (3.36 GB/s) |
| one read alone | 4.4-4.7 µs | 1.5 µs |

Copies with `xv_dmabuf.cpp` (Vulkan on both cards, 64 MiB unless noted). "Through system RAM": both cards share one
buffer in system RAM, the sender copies in and the receiver copies out. "Overlapped" is the slower of the two hops,
the best a pipelined program could do.

| Who copies, into whose memory | What it needs | Layout A | Layout B |
|---|---|---|---|
| RX 470 into the RTX 3080's VRAM / reading it | VRAMShare's `nvidia-drm` | 1.07-1.78 / 1.46-1.88 GB/s (16 runs, 5 of 192 MiB) | not measured |
| RTX 3080 into the RX 470's VRAM / reading it | `amdgpu_nv_peer` | 2.75-2.92 / 0.47-0.93 GB/s (19 runs, 10 of 1 GiB) | **3.27-3.28 / 2.89-2.90 GB/s** |
| 4-byte copy | | 1.3-1.6 µs (RTX 3080 writing), 3.2-5.2 µs (RX 470 writing) | 2.29 µs (RTX 3080 writing) |
| Through system RAM, RTX 3080 → RX 470, one hop after the other / overlapped | | 1.18-1.19 / 1.84-1.86 GB/s | 2.54 / 3.28 GB/s |
| Through system RAM, RX 470 → RTX 3080 | | 1.10-1.13 / 1.63-1.70 GB/s | 2.11 / 2.88 GB/s |

Layout B again with the published tools, the RX 470's power saving at its default (`auto`): with `amdgpu_nv_peer`
the RX 470's memory gave 28.6 M 64-byte rows a second (1.83 GB/s), 2.49-2.51 GB/s for rows of 256 B to 4 KiB, and
4.85 µs for a single read, against system RAM's 29.7 M, 2.85-2.86 GB/s and 2.12 µs: about 13 % slower, a single
read 2.3 times longer, still 9 times quicker than the SSD's. Without the module the table lands in system RAM
(`amdgpu_gem_info` says `GTT`), and the "AMD" rows show exactly the system RAM numbers.

A CUDA pointer into the RX 470's memory (layout A, NVIDIA's own `nvidia-drm` and `amdgpu_nv_peer`): CUDA kernels store
at 2.76-2.80 GB/s, `cudaMemcpy` at 2.75-2.76 GB/s, kernels load at 0.49-0.51 GB/s, a one-word store kernel takes
2.38 µs. Checked by the AMD card (stores) and by CUDA (loads).

What the numbers say:

- In layout B the AMD card's memory and system RAM give the same rows per second at every size. Both cross the RTX
  3080's x4 chipset link, which is the limit. A single read takes 0.75 µs longer than from RAM.
- Against the SSD: 32-56x the rows per second at 64 B, 12-21x at 256 B, 3-5x at 1 KiB, about even at 4 KiB. A single
  read is 15 times faster.
- Reads aimed at a card behind the chipset come back at about 0.55 GB/s whatever their size (layout A). Writes into
  that card, and reads made by it, run at full speed. So the AMD card goes on CPU lanes; the NVIDIA card can sit
  behind the chipset.
- In layout A the RX 470's chipset slot capped its copies near 1.8 GB/s. On CPU lanes (layout B) it copies to and from
  system RAM at 7.9 and 11.3 GB/s.
- The direct route beats the plain route through system RAM by 1.3-2.5x, and equals a perfectly overlapped one or beats
  it by 1.6x (layout A, the RTX 3080 writing).
- After every run nothing was left behind: no shared buffer, no locked memory, the AMD card's VRAM use back to
  5 MiB. No kernel warning, no Xid.

**On the way:**

- **The RX 470 did not start on a split CPU slot.** On the board's x16 slot divided four ways (BIOS x4x4x4x4 at Gen3,
  for a passive splitter card), it fell off the bus as `amdgpu` started it on the first boot (`ring gfx test failed
  (-110)`, then the card's configuration reading all ones). Later boots, on two other ports of the splitter and straight
  in the slot without the splitter, stopped earlier: `broken device, retraining non-functional downstream link`. With
  the BIOS lane setting at "Auto" it started at x16 in the same slot. NVIDIA cards worked on the split slot
  ([troubleshooting](../docs/troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)).
- **Without `amdgpu_nv_peer` the RTX 3080's import works but lands in system RAM**, with no message: `amdgpu` moves the
  buffer out of video memory, the copies run at system-RAM speed, and the AMD card's own speed on the buffer drops from
  60-190 GB/s to 1.0-1.5 GB/s
  ([troubleshooting](../docs/troubleshooting.md#the-nvidia-cards-copies-into-an-amd-cards-memory-run-at-system-ram-speed)).
- **With NVIDIA's own `nvidia-drm`, the AMD card cannot use the RTX 3080's memory.** The import is accepted, then the
  first copy fails with `Not enough memory for command submission` and a lost Vulkan device
  ([troubleshooting](../docs/troubleshooting.md#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission)).
- **Slow reads from a card behind the chipset**: layout A
  ([troubleshooting](../docs/troubleshooting.md#reading-an-amd-card-behind-the-chipset-about-05-gbs)).
- **An idle RX 470 slows itself and its slot down** to save power: the first copies after a pause ran at 1.07 instead
  of about 1.5 GB/s, and the lookups at the default setting are in the paragraph above. The other numbers are with the
  card kept at full speed (`power/control` = `on`, `power_dpm_force_performance_level` = `high`), both set back to
  `auto` afterwards.

An NVIDIA-side alternative to `amdgpu_nv_peer` was also tested: NVIDIA's open kernel modules with a changed
`nvidia-drm` that asks `amdgpu` for video memory itself. It worked as well, with the RTX 3080 writing at 2.84-2.92 GB/s
in layout A. It is not in this repository.

**Not tested:**

- A program that keeps a table in the AMD card's memory: only the test programs ran.
- Both cards on CPU lanes at once, and the RTX 3080 at x16.
- The RX 470 copying from the RTX 3080's memory in layout B.
- Another AMD card, another board, NVIDIA driver 595 or 615, runs longer than a few minutes (the longest series: five
  runs of 1 GiB and five of 192 MiB).
- A Tesla V100, Pascal or Maxwell card with an AMD card. Nothing in `amdgpu_nv_peer` depends on the NVIDIA card.

<a id="radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp"></a>
## Radeon RX 470 + RTX 3080 12 GB: one model across both cards (llama.cpp) (works with limits)

**In short:** a model that does not fit the RTX 3080 ran more than twice as fast at generating with the RX 470
holding the part that otherwise runs on the CPU, and stayed usable after long prompts. That is stock llama.cpp (CUDA
for the RTX 3080, Vulkan for the RX 470). VRAMShare's tensor parallel added about 15 % generation after 32,000-token
prompts and read prompts more slowly. A smaller model file on the RTX 3080 alone was the fastest of all. The machine
has slow RAM (2 x 4 GB DDR4-2667), which sets the size of the gain.

**Correction (2026-12-10):** stock tensor parallel's 7 tokens per second after a prompt was a bug in stock llama.cpp,
not a limit of system RAM ([troubleshooting](../docs/troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)). On an RX 6800 XT pair, stock tensor parallel with the
fix generated as fast as VRAMShare's. This pair was not measured again, so the 15 % is most likely tensor parallel's
own gain over the layer split, not VRAMShare's.

| | |
|---|---|
| Cards | RTX 3080 12 GB in the chipset slot (PCIe 3.0 x4); Radeon RX 470 4 GB in the CPU slot (PCIe 3.0 x16): layout B of the first report |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, **8 GB RAM** (2 x 4 GB DDR4-2667) |
| Software | as in the first report, NVIDIA 580.178.04 closed with VRAMShare's `nvidia-drm` and `amdgpu_nv_peer`; llama.cpp `aace1f594` (stock, 2026-12-07) built for CUDA, for Vulkan, and for both; llama.cpp-vramshare `c984f7b19` (branch `vk-allreduce-shared-vram`, `GGML_VK_ALLREDUCE_P2P=1`) |
| Model | Qwen3.8-27B, Unsloth's GGUF files: UD-Q3_K_XL (12.2 GiB), UD-IQ4_XS (13.37 GiB), UD-Q5_K_S (17.48 GiB), UD-IQ3_XXS (10.18 GiB), SHA-256 checked |
| Who, when | my test rig, 2026-12-07 13:00-18:30 |

**Result.** `llama-bench -p 512 -n 128 -r 3` for short chats; `llama-batched-bench` for long ones (one prompt of the
given length, then 64 generated tokens, `-ub 512`). Each setup at the most layers and the split that fit without the
RX 470 overflowing into system RAM; the RX 470's use of system RAM (GTT) was logged in every run, and runs that
overflowed are left out. RX 470 at its default power setting. Tokens per second, prompt / generation.

UD-IQ4_XS (q8_0 context cache for the long runs):

| Setup | Short | After 4,096 | After 16,384 | After 32,512 |
|---|---|---|---|---|
| RTX 3080 alone, CUDA (55 layers short, 50 long; the rest on the CPU) | 438 / 11.2 | 343 / 7.6 | 334 / 5.8 | 319 / 4.4 |
| + RX 470, CUDA + Vulkan, `-ts 4/1` | 198 / 24.7 | 214 / 23.6 | 198 / 21.3 | 177 / 18.8 |
| + RX 470, Vulkan only, no `-ts` | 122 / 22.1 | 130 / 21.5 | 120 / 20.0 | 110 / 18.7 |
| + RX 470, Vulkan only, layer split `1/4` | 142 / 23.5 | 157 / 23.0 | 150 / 21.8 (after 16,128) | does not fit |
| + RX 470, tensor parallel through system RAM (stock), `10/3` (short: `4/1`) | 180 / 24.8 | 162 / 7.4 | 155 / 7.4 | 146 / 7.4 |
| + RX 470, **tensor parallel with VRAMShare**, `10/3` (short: `4/1`) | 177 / 24.8 | 152 / 23.5 | 146 / **22.6** | 137 / **21.8** |

UD-Q3_K_XL (f16 context cache), the same comparison: the RTX 3080 alone (60 layers short, 48 long) 646 / 17.3 short
and 308 / 3.7 after 32,512; CUDA + Vulkan `11/2` 269 / 28.2 and 258 / 18.8; Vulkan only, no `-ts`, 120 / 21.5 and
111 / 17.8; tensor parallel with VRAMShare `10/3` 155 / 23.9 and 139 / 21.5; stock tensor parallel 162 / 24.3 short and
145 / 7.3 after 32,512.

UD-IQ3_XXS fits the RTX 3080 entirely: 1,346 / 46.7 short; with q8_0 context cache 16,384 tokens fit at most (1,214 /
38.0 after 16,128). With the RX 470 added it is slower at short context, 273 / 30.4 (`11/2`) and 204 / 27.7 (`4/1`),
and it holds 32,768 tokens: 309 / 28.8 after 4,096, 289 / 25.6 after 16,384, 260 / 22.4 after 32,512 (`11/2`).

UD-Q5_K_S does not fit the RTX 3080 and 8 GB of RAM. The RTX 3080 alone (42 and 41 layers) made the machine
unreachable for about 15 minutes each time until Linux's out-of-memory daemon stopped llama.cpp: llama.cpp copies the
CPU's layers into its own memory by default ("repack"), and they did not fit. With the RX 470 (CUDA + Vulkan `10/3`,
56 layers on the cards): 121 / 7.2 short, 132 / 6.7 after 4,096; a 16,384-token prompt overflowed the RX 470.

Perplexity, 24 chunks of 512 tokens of this repository's docs (lower is better): UD-IQ4_XS 6.117-6.122 in every setup
(the RTX 3080 alone, layer split, CUDA + Vulkan, tensor parallel with VRAMShare), UD-Q3_K_XL 6.103-6.110, UD-IQ3_XXS
6.336 (each ± 0.18-0.19). The same file gives the same answers in every setup. This short test does not separate
UD-Q3_K_XL from UD-IQ4_XS; UD-IQ3_XXS comes out 3.6 % worse on the same text. The RX 470 drew 45-90 W on average while
computing (peaks around 100 W), 9 W idle.

What the numbers say:

- The RX 470 more than doubles short-chat generation for a file that does not fit the RTX 3080, because the layers
  it takes would otherwise be read from RAM (43 GB/s on paper here) instead of its own memory (211 GB/s). After long
  prompts the gain is larger also because the RTX 3080 alone gives up more layers to make room for the context.
- Prompts are read more slowly with the RX 470 in every setup.
- VRAMShare's tensor parallel: the same as stock at short context, 6 % ahead of the best layer split after 16,384
  tokens, 16 % after 32,512, 3 times stock tensor parallel (whose sums through system RAM fall to 7.4 tokens per
  second after any prompt). It reads prompts 23-29 % more slowly than CUDA + Vulkan.
- Without `-ts`, llama.cpp splits by free memory. With CUDA + Vulkan on this machine the RX 470 got about 40 % of the
  model, overflowed into system RAM, and generated at about 5 tokens per second. CUDA reported only about 6 GB free on
  the idle RTX 3080 here; the cause is not known.

**On the way:**

- **NVIDIA's Vulkan driver imports an AMD buffer only when its size is a multiple of 64 KiB**; otherwise
  `VK_ERROR_OUT_OF_DEVICE_MEMORY`. llama.cpp-vramshare's tensor parallel now rounds its shared buffers up
  ([troubleshooting](../docs/troubleshooting.md#the-nvidia-card-cannot-import-an-amd-buffer-vk_error_out_of_device_memory)).
- **Overflow into system RAM** is silent: llama.cpp runs, slowly
  ([troubleshooting](../docs/troubleshooting.md#llamacpp-with-an-amd-card-generation-crawls-at-about-5-tokens-a-second)).
- **A split that gives the RX 470 too much** (`3/1` in tensor parallel) overflowed at 32,000 tokens; `10/3` fit.
- **After a reboot NVIDIA's own `nvidia-drm` is back**, and tensor parallel with VRAMShare ends in a lost device
  ([troubleshooting](../docs/troubleshooting.md#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission)).
- **A model larger than the cards and RAM froze the machine** (UD-Q5_K_S, RTX 3080 alone)
  ([troubleshooting](../docs/troubleshooting.md#the-machine-freezes-while-llamacpp-loads-a-model-larger-than-the-cards-and-ram)).

**Not tested:**

- A machine with faster RAM (DDR5): the gain should be smaller there.
- Which model file answers better beyond this short test (a longer one, KL divergence against the Q8_0).
- Another AMD card with more memory; another board; the AMD card behind the chipset for this.
- Tensor parallel with some layers left on the CPU (its runs here were made without VRAMShare's `nvidia-drm` loaded).

<a id="radeon-rx-470--rtx-3080-12-gb-the-offload-patch-faster-prompts"></a>
## Radeon RX 470 + RTX 3080 12 GB: the offload patch, faster prompts (works)

**In short:** with one patch from [my llama.cpp patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp) (`sched-offload-peer`), the RTX 3080 does the prompt work for the
RX 470's layers too, copying them over once per batch of prompt tokens. Prompts went from 200 to 860 tokens per second
(1,090 with 4,096-token batches) with generation unchanged at 25, so the old card no longer costs prompt speed. Against
the RTX 3080 alone set up for prompts (at best 880 tokens per second, generating at 8) both are faster.

| | |
|---|---|
| Cards | RTX 3080 12 GB in PCI_E3 (B550 chipset, PCIe 3.0 x4); Radeon RX 470 4 GB in PCI_E1 (CPU lanes, PCIe 3.0 x16) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB of DDR4-2667 |
| Software | NVIDIA 580.178.04 closed with NVIDIA's own `nvidia-drm`; llama.cpp `5c28615b8` + my llama.cpp patches (`sched-offload-peer` and `llama-outputs-cap` as of 2026-12-08 03:00), CUDA + Vulkan; for the VRAMShare copy also `amdgpu_nv_peer` |
| Who, when | my test machine, 2026-12-07 22:57 to 2026-12-08 03:02 |

**Result:** Qwen3.8-27B UD-IQ4_XS (13.4 GiB), `-dev CUDA0,Vulkan0 -ts 4,1`, `GGML_SCHED_OFFLOAD_PEER=1`,
`llama-bench -r 3`, tokens per second, prompt of 2,048 tokens at `-ub 2048` / generation of 128:

| Setup | Prompt | Generation |
|---|---|---|
| RTX 3080 alone, 55 layers (`-ub 512`; `-ub 2048` does not fit) | 433 (512 tokens) | 10.9 |
| RTX 3080 alone, 44 layers, `-ub 2048` | 625-628 | 6.6 |
| RTX 3080 alone, 52 layers, `-ub 2048`, `LLAMA_N_OUTPUTS_MAX=64` | 789 | 9.4 |
| RTX 3080 alone, 48 layers, `-ub 4096`, `LLAMA_N_OUTPUTS_MAX=64` (4,096-token prompt) | 882 | 7.9 |
| Both cards, stock llama.cpp | 197-203 | 24.1-24.6 |
| Both cards, with the patch | **859** | **24.3-24.7** |
| Both cards, with the patch, `-ub 4096`, `LLAMA_N_OUTPUTS_MAX=64` (4,096-token prompt) | **1,089** | **24.7** |
| Both cards, with the patch and `offload-peer-vramshare` (the copy through VRAMShare) | 865 | 24.4 |
| the same, overlapped with compute (`GGML_SCHED_OFFLOAD_PEER_OVERLAP=1`) | 882-888 | 24.3 |
| The patch's first version (01:00), as above: pinned / through VRAMShare / overlapped | 716-725 / 713-718 / 727-739 | 24.2-24.6 |
| The first version, both on Vulkan (`-dev Vulkan1,Vulkan0`) | 613 | |

`llama-server` (`-np 1`, q8_0 context cache, chat requests): with the patch at `-c 32768 -ub 2048` a 3,366-token prompt at
672 t/s and answers at 23.7, 80-token messages at 86-100 t/s and answers at 24.1-24.2, all as fast as stock llama.cpp
except the long prompt (stock 205); at `-c 12288 -b 4096 -ub 4096` the long prompt at 909 (at `-c 16384` a fresh build
ran out of CUDA's scratch memory on the first long prompt; my development build did not, 873). The RTX 3080 alone with
those settings (46 layers): 625-719 / 6.3-6.5 (a 3,301-token prompt).

After a 30,720-token chat (q8_0 context cache, flash attention), a 2,048-token prompt: stock 106 / 17.7, with the patch
661 / 20.1 (first version 572 / 19.1), the RTX 3080 alone set up for prompts (40 layers) 330. Perplexity in 2,048-token
chunks: 4.2713 without the patch, 4.2714 with it (79 chunks, ± 0.032), the current version identical to the first over
20 chunks; 40 chunks of 512 tokens: 5.7705 with the pinned copy and with the overlap.

**On the way:**

- The first version of the patch slowed prompts (171 against 203) and could not allocate at `-ub 2048`: llama.cpp kept
  four copies of every copied weight for pipeline parallelism, put the output layer's 2 GB of logits on the fast card,
  and pinned each layer's norms to the slower card, so activations crossed back and forth five times a layer. Each
  is changed in the patch, only while `GGML_SCHED_OFFLOAD_PEER` is set.
- llama.cpp's own copy between two GPUs of different kinds goes through a fresh buffer in RAM for every tensor and
  waits for the fast card first: about 1.2 GB/s here. Two pinned buffers used in turn reach the slot's limit: prompts
  520 → 720.
- A perplexity run in 2,048-token chunks with the copy through VRAMShare ran the 8 GB machine out of memory (2 GB of
  logits in RAM plus the RX 470's own 2 GB logits buffer spilling into system RAM); the kernel stopped the desktop's
  login screen and the run. 512-token chunks fit.
- A profile of one batch (nsys) showed the RTX 3080 waiting on 84 MB copies to system RAM, one per recurrent layer of
  the RX 470: a layer saves the last three columns of its convolution input (120 KB) into the RX 470's cache, and
  llama.cpp copies the whole input that view is cut from. Gathering those columns on the RTX 3080 first: 720 → 860.
- With 4,096-token batches `llama-bench` could not fit its room for results on the RX 470 (one row per prompt token,
  4 GB here). `llama-server` sets aside one row per chat instead. `LLAMA_N_OUTPUTS_MAX=64` (patch `llama-outputs-cap`)
  gives `llama-bench` the same: the RX 470's buffer went from 2,036 MiB to 96 MiB, and the RTX 3080 alone fit 48
  layers at 4,096-token batches (625 → 882), as `llama-server` can. With a 32K context the RTX 3080 had no room for
  4,096-token batches either way.
- In `llama-server` the patch first cost generation ~7 % (22.2 against stock's 24.1) and read short messages three
  times slower (80 tokens at ~30 t/s against ~90): a rule meant for prompt batches also reshuffled every generated
  token, and every batch of 32+ tokens paid the whole copy, including short ones whose quantized cache rotation looked
  like a large batch. Since the fix both match stock; batches under 256 tokens stay on the RX 470 (break-even here).
- A 30-minute `llama-server` run with the patch (270 requests of 300-6,000 tokens, temperature 0): every answer the
  same as in the first round, no errors, no Xid, memory steady.
- Spreading the RX 470's layers out (every fifth layer by `-ot`) gave faster prompts (845) but halved generation; with
  those layers' caches on the RX 470 too, prompts fell to 640 and generation to 20. The default split stayed best.

**Not tested:** another pair; a faster link for the RTX 3080 (both cards behind a PCIe switch, where the copy through
VRAMShare and the overlap should pay); other model families (UD-Q3_K_XL of the same model: prompts 199 → 860).

<a id="radeon-rx-470--rtx-3080-12-gb-pytorch-and-vllm-across-both-cards"></a>
## Radeon RX 470 + RTX 3080 12 GB: PyTorch and vLLM across both cards (works with limits)

**In short:** PyTorch's distributed operations, DDP and FSDP2 training, and vLLM 0.35's tensor and pipeline parallel
ran across an RTX 3080 and a Radeon RX 470 through the NCCL bridge of `tools/amd/nccl-bridge`, every result checked.
A model too big for vLLM on the RTX 3080 (Yi-1.5-6B, 11.3 GB) generated 37 tokens per second across both (40 with
graphs) against 5 on the RTX 3080 with vLLM's CPU offload, with the RTX 3080's own tokens; llama.cpp runs it on the RTX
3080 alone ([every way, measured](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#a-model-too-big-for-vllm-on-the-rtx-3080-every-way-measured)). Models that fit the RTX
3080 run slower across both: the pair runs at the RX 470's pace.

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB, chipset slot (PCI_E3, PCIe 3.0 x4); Sapphire Radeon RX 470 4 GB, CPU slot (PCI_E1, PCIe 3.0 x16) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44; NVIDIA 580.178.04 closed, CUDA 13.0, the stock `nvidia-drm` and VRAMShare's in turn; NVIDIA side: PyTorch 2.14.0+cu130, vLLM 0.35.0 with `vllm-project/vllm/next/patches/0002` of [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main); AMD side: the gfx803 image built from that repository (ROCm 10.2, PyTorch 2.14, vLLM 0.35 with its patches up to `0005`), in Docker, with the three gfx803 settings |
| Who, when | my test rig, 2026-12-09 |

**Result:**

| Check | Result |
|---|---|
| The bridge's own suite (every collective x data type x operation x size) | 1,106 checks, 0 failed, through VRAMShare and through system RAM; graph capture, split communicators and the eight abort cases passed |
| `torch_check.py`: every `torch.distributed` operation | 471 checks, 0 failed, on both cards |
| `train_check.py`: DDP, 30 steps of a 42 M-parameter model | about 120-130 ms a step; the two cards' parameters within 7.5e-9 of each other at the end |
| All-reduce, fp16 | 2 bytes in 44 µs; 8 MiB in 5.4 ms (1.56 GB/s) |
| The same, with sending and receiving at once (`XCCL_SPLIT`, added later that day), fp32, through system RAM | into another buffer (vLLM's): 8-12 % faster at 4-16 MiB (16 MiB in 9.8 ms against 11.0); in place (PyTorch's): 4-6 % faster at 16-64 MiB; DDP 120 ms a step against 126; the suite again 1,106 checks, 0 failed, and DDP's parameters again within 7.5e-9 |

vLLM 0.35, greedy decoding, fp16, one run each:

| Model, mode | Generating, tok/s, eager / graphs | 768-token prompt, tok/s | Tokens |
|---|---|---|---|
| Qwen3-0.6B, RTX 3080 alone | 81 / 400 | 29,299 | reference |
| Qwen3-0.6B, RX 470 alone | 67 / 102 | 736 | one prompt of four differs (fp16 rounding) |
| Qwen3-0.6B, tensor parallel across both | 51 / 129 | 1,318 | the RTX 3080's |
| Qwen3-0.6B, pipeline parallel 14/14 | 54 / - | 1,416 | both cards equal |
| Qwen3-0.6B, pipeline parallel 20/8 (more on the RTX 3080) | 53 / - | 2,415 | both cards equal |
| Yi-1.5-6B, RTX 3080 alone | does not fit (out of memory with 11.3 GB loaded) | | |
| Yi-1.5-6B, RTX 3080 with 2 GB in system RAM (CPU offload) | 1.2 / 1.2 | 145 | reference |
| Yi-1.5-6B, RTX 3080 with 0.5 GB in system RAM (the least offload that fits; measured later, layout of the fifth report) | 5.1 / - | 688 | |
| **Yi-1.5-6B, pipeline parallel 28/4** | **37.4 / 40.2** | 745 | the RTX 3080's, all four prompts |

The same runs through VRAMShare and through system RAM (`XCCL_TRANSPORT`), same session: equal generation (52.0
against 51.3 tok/s eager, 127.0 against 127.8 with graphs, Qwen3-0.6B tensor parallel); prompts about 9 % slower through
VRAMShare (1,198 against 1,309). In this layout the RX 470 writes into the RTX 3080's memory across the chipset at
1.9 GB/s, while the RTX 3080 reads system RAM at about 2.8 GB/s; the slot itself carries 3.3 GB/s one way, but only
about 1.8 each way when both directions run at once. Since then the library sees this layout and takes system RAM by
itself (`XCCL_TRANSPORT=auto`); with it, Qwen3-0.6B tensor parallel with graphs ran at 132 tok/s and Yi-1.5-6B at
37.2, with the same tokens as before.

**On the way:**

- The first image for the RX 470 (ROCm 10.1, vLLM 0.29) ran PyTorch and this library: the suite, the 471 operations
  and DDP above all passed on it. It did not run vLLM. Its `torch.topk` is built without optimisation, because ROCm
  10.1's compiler did not finish it otherwise, and on the RX 470 that build faults and never returns: vLLM hung at its
  first sampled token. The ROCm 10.2 image builds the same kernel optimised, and vLLM runs there
  ([where the older image stops](https://github.com/Cinderella-Man/patches/tree/main/tools/gfx803-build#where-current-stops)).
- vLLM's start hung with both cards waiting: the container had its own `/tmp`, where vLLM keeps the socket files the
  two sides connect through ([troubleshooting](../docs/troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
- vLLM's pipeline parallel hung after loading: vLLM chose the hand-over between the stages per vendor, and the two
  sides chose differently. `VLLM_PP_TRANSPORT=nccl` on both.
- vLLM 0.35 gathers results through a different path on AMD cards than on NVIDIA cards, so the two sides waited in
  different places: fixed for the RX 470 in the gfx803 patches (`0004`).
- On the 4 GB RX 470 a long prompt failed with `hipErrorLaunchOutOfResources` until vLLM's batch budget was lowered
  (`--max-batched 1024 --blocks 128`).
- Yi-1.5-6B failed on the RX 470 with `hipErrorLaunchFailure`: the gfx803 decode kernel launched blocks larger than it
  was built for when a model has more than 4 query heads per key-value head. Fixed in the gfx803 patches (`0005`).
- With the stock `nvidia-drm`, a run that asked for the VRAMShare lane failed with `IMPORT_DMABUF: Cannot allocate
  memory` and left the shared buffer in the kernel until the next reboot. The library now refuses that lane unless
  VRAMShare's `nvidia-drm` is loaded, and `auto` falls back to system RAM. The buffer that stays behind is a Linux
  7.0 bug in amdgpu's import error path, fixed upstream on 2026-11-04 ("drm/amdgpu: drop the dma-buf reference when a
  KFD import fails", in Linux 7.4, 7.3.5 and 6.18.64).
- The first version of sending and receiving at once broke DDP: the two cards' parameters ended 3.7e-4 apart instead
  of equal. PyTorch reduces DDP's gradients in place, and a receiving block could overwrite part of a gradient before
  the sending block had sent it. The test suite's in-place checks never hit that timing; DDP did at once. Fixed before
  release: in place, a receiving block waits for its sending block (above: within 7.5e-9 again).

**Not tested:** another AMD card (RX 6000 and later would use AMD's own ROCm PyTorch); three or more cards; vLLM's
server; Strata; models larger than 12 GB on this pair. (The RTX 3080 on CPU lanes was tested since:
[the fifth report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes).)
