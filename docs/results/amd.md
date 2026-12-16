# An NVIDIA card and an AMD card: memory sharing, and AMD video memory as storage

- **What you find here:** every number behind [docs/amd.md](../amd.md), with the machine, the slots and the date.
- **In short:** an RTX 3080 and a Radeon RX 470 read and write each other's video memory directly, every word checked.
  As storage, the RX 470's memory served the RTX 3080's random reads as fast as system RAM and 12 to 56 times faster
  than an NVMe SSD for rows of 64 to 256 bytes. The AMD card has to sit on CPU lanes; on a split slot it needs the
  BIOS's Re-Size BAR on.
  Running one model across both: [the second report](#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp);
  faster prompts with a llama.cpp patch: [the third](#radeon-rx-470--rtx-3080-12-gb-the-offload-patch-faster-prompts).
  PyTorch and vLLM across both cards, including a model too big for vLLM on the RTX 3080:
  [the fourth](#radeon-rx-470--rtx-3080-12-gb-pytorch-and-vllm-across-both-cards); training a model too big for the
  RTX 3080: [every way, measured](#training-a-model-too-big-for-the-rtx-3080-every-way-measured). Both cards on the CPU's lanes through
  a splitter, every route measured, RAM against VRAMShare:
  [the fifth](#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes).
- **Who it is for:** you own an NVIDIA card and an AMD card and want to know what to expect, or you want the number
  behind a claim. What your AMD card needs, and the numbers in short, are on its family's page, linked from
  [which AMD card](../amd.md#which-amd-card).

<a id="index"></a>
## The reports

| AMD card | NVIDIA card | Slots | What | When | Result | Report |
|---|---|---|---|---|---|---|
| Radeon RX 470 4 GB ([RX 400/500](../amd/rx-400-500.md)) | RTX 3080 12 GB | both ways round: each card on CPU lanes, the other behind the chipset; AMD B550 board | memory sharing both ways, AMD video memory as storage | 2026-12-07 | works with limits | [first](#radeon-rx-470--rtx-3080-12-gb) |
| Radeon RX 470 4 GB | RTX 3080 12 GB | RX 470 on CPU lanes, RTX 3080 behind the chipset | one model across both in llama.cpp | 2026-12-07 | works with limits | [second](#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp) |
| Radeon RX 470 4 GB | RTX 3080 12 GB | as the second | the offload patch, faster prompts | 2026-12-07 and 08 | works | [third](#radeon-rx-470--rtx-3080-12-gb-the-offload-patch-faster-prompts) |
| Radeon RX 470 4 GB | RTX 3080 12 GB | as the second | PyTorch and vLLM across both | 2026-12-09 | works with limits | [fourth](#radeon-rx-470--rtx-3080-12-gb-pytorch-and-vllm-across-both-cards) |
| Radeon RX 470 4 GB | RTX 3080 12 GB | both on the CPU's lanes through a splitter, PCIe 3.0 x4 each | every route, RAM against VRAMShare; a model and a training job too big for the RTX 3080, every way | 2026-12-09 | works | [fifth](#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes) |
| Radeon RX 6800 XT 16 GB ([RX 6000](../amd/rx-6000.md)) | RTX 3080 12 GB | as the fifth | storage, copies, the NCCL bridge, PyTorch (DDP 20 % faster with VRAMShare), llama.cpp every way; vLLM across both, llama.cpp tensor parallel against its fixed stock | 2026-12-09 and 10 | works | [sixth](#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes) |
| Radeon RX 6800 XT 16 GB | RTX 3080 12 GB, Tesla V100 32 GB, RTX 2060 6 GB | all four on the splitter, PCIe 3.0 x4 each | one PyTorch job across four cards; a pipeline too big for the V100 alone; a 42 GB model in llama.cpp; every mix of the four (seven), the same checks | 2026-12-10 | works with limits | [seventh](#four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060) |
| Radeon RX 6800 XT 16 GB, Radeon RX 470 4 GB | Tesla V100 32 GB, RTX 3080 12 GB | the RX 6800 XT behind the chipset, the others on the splitter, PCIe 3.0 x4 each | two AMD cards of two generations in one job: every mix of the four (nine), the same checks | 2026-12-10 | works with limits | [eighth](#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080) |
| Radeon RX 6800 XT 16 GB, Radeon RX 470 4 GB | GTX 750 Ti 2 GB, RTX 3080 12 GB | as the eighth, the GTX 750 Ti in place of the V100 and with no power cable | a Maxwell card in every mix with the AMD cards (six) | 2026-12-10 | works | [ninth](#gtx-750-ti-rx-6800-xt-rx-470-rtx-3080) |
| Radeon RX 6800 XT 16 GB, Radeon RX 470 4 GB | GTX 1070 Ti 8 GB, GTX 750 Ti 2 GB | as the ninth, the GTX 1070 Ti in place of the RTX 3080 | four chip generations in one job (Maxwell, Pascal, Polaris, RDNA 2): every mix with the GTX 1070 Ti (six) | 2026-12-10 | works | [tenth](#gtx-1070-ti-gtx-750-ti-rx-6800-xt-rx-470) |
| Radeon RX 6800 XT 16 GB, Radeon RX 470 4 GB | GTX 1650 SUPER 4 GB, GTX 1070 Ti 8 GB | as the tenth, the GTX 1650 SUPER in place of the GTX 750 Ti | a GTX 16 card in every mix with the AMD cards (six), vLLM on two 4 GB cards | 2026-12-10 | works | [eleventh](#gtx-1650-super-gtx-1070-ti-rx-6800-xt-rx-470) |
| Radeon RX 6800 XT 16 GB, Radeon RX 470 4 GB | RTX 2060 6 GB, GTX 1650 SUPER 4 GB | as the eleventh, the RTX 2060 in place of the GTX 1070 Ti | every mix with the RTX 2060 (six), vLLM across all four | 2026-12-10 | works | [twelfth](#rtx-2060-gtx-1650-super-rx-6800-xt-rx-470) |
| Radeon RX 6800 XT 16 GB, Radeon RX 470 4 GB | Tesla V100 32 GB, RTX 2060 6 GB | as the twelfth, the V100 in place of the GTX 1650 SUPER, GSP on | the V100 and the RTX 2060 together beside the AMD cards (three mixes) | 2026-12-10 | works | [thirteenth](#tesla-v100-rtx-2060-rx-6800-xt-rx-470) |
| Radeon RX 6800 XT 16 GB, Radeon RX 470 4 GB | RTX 3060 12 GB, RTX 3090 24 GB | as the thirteenth, the RTX 3060 and RTX 3090 in place of the V100 and the RTX 2060 | every mix of the four (nine) | 2026-12-10 | works | [fourteenth](#rtx-3060-rtx-3090-rx-6800-xt-rx-470) |
| Radeon AI PRO R9700 32 GB | RTX 3090 Ti 24 GB | both on CPU lanes: the R9700 PCIe 5.0 x8, the RTX 3090 Ti PCIe 4.0 x8; Ryzen 9 9950X | a reader's machine: memory sharing both ways, AMD video memory as storage, HIP kernels on the NVIDIA card's memory | 2026-12-11 | works | [fifteenth](#r9700-rtx-3090-ti) |
| Radeon RX 6800 XT 16 GB | RTX 3060 12 GB | the RTX 3060 on the CPU slot's splitter, PCIe 3.0 x4; the RX 6800 XT behind the chipset, PCIe 3.0 x4; 8 GB of RAM | SeedVR2's 7B model (15.6 GB) parked on the RX 6800 XT for the RTX 3060: at the card's own speed, as from a fast NVMe | 2026-12-11 | works | [sixteenth](#rtx-3060-rx-6800-xt-seedvr2) |
| Radeon RX 6800 XT 16 GB | RTX 3060 12 GB | as the sixteenth | one LoRA training job on both cards (musubi-tuner): 1.76 times the RTX 3060 alone | 2026-12-12 | works | [seventeenth](#rtx-3060-rx-6800-xt-musubi) |

<a id="radeon-rx-470--rtx-3080-12-gb"></a>
## Radeon RX 470 + RTX 3080 12 GB, AMD B550 board (works with limits)

**In short:** both cards reach each other's video memory, with nothing copied through system RAM. The RTX 3080 reads
the RX 470's memory as fast as system RAM once the RX 470 sits on CPU lanes. Behind the chipset it reads it five times
more slowly. On a split CPU slot the RX 470 did not start at all (it did later, with the BIOS's Re-Size BAR on:
[the fifth report](#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB (BAR1 window 256 MB, Resizable BAR off); Sapphire Radeon RX 470 4 GB (Polaris; `amdgpu` gives it a 4 GB window, all of its video memory) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM; NVMe SSD Samsung PM9A1 class (PCIe 4.0 x4, CPU lanes). Two slot layouts, below |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44 (`CONFIG_PCI_P2PDMA=y`, `CONFIG_DMABUF_MOVE_NOTIFY=y`), `iommu=pt`; NVIDIA 580.178.04 closed, with NVIDIA's own `nvidia-drm` and with VRAMShare's; Mesa 26.0.8 (RADV) for the AMD card; `amdgpu_nv_peer` ([tools/amd](../../tools/amd)); CUDA 13.5 |
| Who, when | my test rig, 2026-12-07 |

| Layout | Radeon RX 470 | RTX 3080 |
|---|---|---|
| A | chipset slot (PCI_E3, PCIe 3.0 x4) | CPU slot through a splitter (PCIe 3.0 x4) |
| B | CPU slot (PCI_E1, PCIe 3.0 x16, BIOS lane setting "Auto") | chipset slot (PCI_E3, PCIe 3.0 x4) |

**Result.** Every copy and every gathered row checked word by word: all correct.

Storage, layout B: the RTX 3080's CUDA kernel gathers random rows from a 1 GiB table (256 MiB of rows per pass, three
passes timed; 4096 rows compared word by word), two runs, within 1 %. One thread chasing pointers gives the time of a
single read. The SSD: random 4 KiB reads (`O_DIRECT`, no page cache) from an 8 GiB file, 10 s each, with 1, 32 and
128 reads in flight. Tools: `xv_lookup.cu`, `xv_ssd.c` in [tools/amd](../../tools/amd).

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
  ([troubleshooting](../troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)).
- **Without `amdgpu_nv_peer` the RTX 3080's import works but lands in system RAM**, with no message: `amdgpu` moves the
  buffer out of video memory, the copies run at system-RAM speed, and the AMD card's own speed on the buffer drops from
  60-190 GB/s to 1.0-1.5 GB/s
  ([troubleshooting](../troubleshooting.md#the-nvidia-cards-copies-into-an-amd-cards-memory-run-at-system-ram-speed)).
- **With NVIDIA's own `nvidia-drm`, the AMD card cannot use the RTX 3080's memory.** The import is accepted, then the
  first copy fails with `Not enough memory for command submission` and a lost Vulkan device
  ([troubleshooting](../troubleshooting.md#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission)).
- **Slow reads from a card behind the chipset**: layout A
  ([troubleshooting](../troubleshooting.md#reading-an-amd-card-behind-the-chipset-about-05-gbs)).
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
not a limit of system RAM ([troubleshooting](../troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)). On an RX 6800 XT pair, stock tensor parallel with the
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
  ([troubleshooting](../troubleshooting.md#the-nvidia-card-cannot-import-an-amd-buffer-vk_error_out_of_device_memory)).
- **Overflow into system RAM** is silent: llama.cpp runs, slowly
  ([troubleshooting](../troubleshooting.md#llamacpp-with-an-amd-card-generation-crawls-at-about-5-tokens-a-second)).
- **A split that gives the RX 470 too much** (`3/1` in tensor parallel) overflowed at 32,000 tokens; `10/3` fit.
- **After a reboot NVIDIA's own `nvidia-drm` is back**, and tensor parallel with VRAMShare ends in a lost device
  ([troubleshooting](../troubleshooting.md#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission)).
- **A model larger than the cards and RAM froze the machine** (UD-Q5_K_S, RTX 3080 alone)
  ([troubleshooting](../troubleshooting.md#the-machine-freezes-while-llamacpp-loads-a-model-larger-than-the-cards-and-ram)).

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
3080 alone ([every way, measured](#a-model-too-big-for-vllm-on-the-rtx-3080-every-way-measured)). Models that fit the RTX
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
  two sides connect through ([troubleshooting](../troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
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
[the fifth report](#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes).)

<a id="radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes"></a>
## Radeon RX 470 + RTX 3080 12 GB: both cards on the CPU's lanes, through a splitter (works)

**In short:** with both cards in the CPU's x16 slot through a four-way splitter (PCIe 3.0 x4 each), every route
between them ran, and both directions now go card to card: the RTX 3080 writes into the RX 470's video memory and the
RX 470 into the RTX 3080's, with nothing through system RAM. VRAMShare was faster than system RAM wherever the link
carried both directions at once or a hop through RAM was saved: the NCCL bridge's all-reduce 31-34 % faster from
64 KiB to 4 MiB, copies between the cards about twice as fast as through RAM one hop after the other. Programs that
don't wait on the link ran at the same speed either way: vLLM's generation and DDP training. As storage, the RX 470's
memory served the RTX 3080 as fast as system RAM. The RX 470 started on the split slot only with the BIOS's Re-Size
BAR on.

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB and Sapphire Radeon RX 470 4 GB, both through a passive x16-to-4x4 splitter in the CPU slot PCI_E1: the RTX 3080 behind root port 00:03.3, the RX 470 behind 00:03.4, PCIe 3.0 x4 each; the chipset slot empty |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM. BIOS: PCI_E1 Lanes x4+x4+x4+x4, PCI_E1 Gen Switch Gen3, Re-Size BAR Support Enabled, Above 4G Enabled, ASPM Control for CPU PCIe Disabled |
| Software | as in the fourth report, plus: the NCCL bridge of `tools/amd/nccl-bridge` with its new NVIDIA to AMD lanes; on the AMD side ROCm's runtime with the patch set's `gfx8-coherent-vram-aperture` (built from the `gfx803` set, mounted over the image's runtime for these runs) |
| Who, when | my test rig, 2026-12-09 |

**Starting the RX 470 on a split slot.** One cold boot each:

| BIOS | Result |
|---|---|
| Gen3, Re-Size BAR off (2026-12-07) | linked at PCIe 3.0 x4; amdgpu found the 4 GB, then the card stopped answering about 50 ms after amdgpu enlarged its memory window |
| Gen2, Re-Size BAR still off, the RX 470 on either of two splitter ports (today, twice) | no link at all; the RTX 3080 linked on both ports |
| **Gen3, Re-Size BAR on** (today) | **linked and started**: the BIOS gave the card its 4 GB window at power-on, so amdgpu did not move it; everything below ran on this boot, no PCIe errors logged |

Both Gen2 boots were with Re-Size BAR still off, like every boot of 2026-12-07; with it on, the card has come up on
both cold boots since (the second after a power cycle). So Re-Size BAR is the setting that matters, not the speed.

**As storage** (`xv_lookup`: the RTX 3080's kernel gathers random rows from a 1 GiB table, two runs within 1 %):

| Row size | RX 470's VRAM | system RAM |
|---|---|---|
| 64 B | 45.2 M rows/s (2.89 GB/s) | 45.7 M (2.93 GB/s) |
| 256 B - 4 KiB | 3.31-3.33 GB/s | 3.36 GB/s |
| one read alone | 2.40 us (2.70 with amdgpu's power saving) | 1.50 us |

Both are limited by the RTX 3080's x4 link: 50 % more 64-byte rows than with the RTX 3080 behind the chipset (29.8 M).

**Copies** (`xv_dmabuf`, 64 MiB, every word checked):

| Copy | Card to card | Through system RAM, one hop after the other / overlapped at best |
|---|---|---|
| RTX 3080 into the RX 470's VRAM | **3.30 GB/s** | 1.54 / 2.90 GB/s |
| RTX 3080 reading the RX 470's VRAM | **3.33 GB/s** | 1.48 / 2.64 GB/s |
| 4-byte copy | 1.6 us | 4.3 us |

The other direction, with VRAMShare's `nvidia-drm`: the RX 470 copies into the RTX 3080's VRAM at **2.65 GB/s** and
reads it at **2.90 GB/s** (64 MiB, twice, 0 wrong words; a 4-byte copy 2.4 us). A 1 GiB run of the same test hung the
RX 470's copy, and then the machine (below).

**The NCCL bridge** (both sides' results checked: the suite's 1,106 checks, 0 failed, on every route). The routes:
system RAM both ways (`XCCL_TRANSPORT=host`); AMD to NVIDIA into the RTX 3080's VRAM and NVIDIA to AMD through RAM
(`vram`, which `auto` takes on this layout); both ways card to card (`vram2`). GB/s per direction at 1 / 8 / 32 MiB
(`dir_bench`):

| | system RAM | `vram` | `vram2` |
|---|---|---|---|
| NVIDIA to AMD, one way | 2.57 / 2.93 / 2.90 | (through RAM) | **3.00 / 3.11 / 3.11** |
| AMD to NVIDIA, one way | 2.43 / 2.70 / 2.94 | 2.55 / 2.87 / 2.91 | 2.55 / 2.87 / 2.92 |
| both at once | 1.31 / 1.54 / 1.99 | 1.65 / 1.80 / **2.13** | **1.84 / 1.89** / 1.91 |
| all-reduce | 1.40 / 1.50 / 1.85 | 1.41 / 1.52 / **2.00** | **1.75 / 1.83** / 1.86 |

The suite's all-reduce (fp32, in place, as PyTorch calls it), time per call:

| Size | system RAM | `vram` | `vram2` |
|---|---|---|---|
| 4 B | 27.3 us | 28.1 us | **26.4 us** |
| 64 KiB | 71 us | 72 us | **53 us** |
| 1 MiB | 760 us | 753 us | **567 us** |
| 4 MiB | 2.90 ms | 2.92 ms | **2.22 ms** |
| 16 MiB | 9.59 ms | 9.72 ms | **8.91 ms** |
| 64 MiB | 34.8 ms | **32.4 ms** | 36.6 ms |
| 256 MiB | 126 ms | **123 ms** | 143 ms |

So `vram2` up to about 16 MiB, `vram` above it. `auto` keeps taking `vram`; `vram2` is chosen by hand for now.

**Programs** (vLLM 0.35 greedy, tokens per second; DDP step time, two runs each):

| | system RAM | `vram` | `vram2` | Tokens |
|---|---|---|---|---|
| Qwen3-0.6B tensor parallel, eager / graphs | 51.0 / 126.5 | 50.4 / 126.4 | 50.2 / **129.3** | the same on every route |
| Qwen3-0.6B pipeline parallel 20/8 | 53.1 | 53.3 | **55.2** | the same |
| Yi-1.5-6B pipeline parallel 28/4, eager / graphs | 37.4 / 40.4 | 37.5 / 40.3 | 37.5 / 40.3 | the same as on the RTX 3080 alone |
| PyTorch DDP, 42 M parameters | 117.9 / 119.5 ms | 120.2 / 120.6 ms | 120.6 / 120.9 ms | parameters within 7.5e-9 every time |
| `torch_check.py` | 471 / 471 | 471 / 471 | 471 / 471 | |

**llama.cpp** (Qwen3.8-27B UD-Q3_K_XL, 12.2 GiB, as in the second report; tensor parallel `10/3`; llama.cpp `aace1f594`
stock, llama.cpp-vramshare `c984f7b19`; tokens per second):

| | Reading a 512-token prompt / generating 128 | Generating with a 32K context allocated: after 512 / 16K / 32K tokens |
|---|---|---|
| stock layer split `11/2` | 254 / 23.4 | |
| tensor parallel, the sums through system RAM (stock) | 154 / 22.9 | 7.3 / 7.5 / out of memory (Vulkan) |
| **tensor parallel, the sums in each other's VRAM (VRAMShare)** | 157 / 22.8 | **22.4 / 21.3 / 20.7** |

The same as with the RTX 3080 behind the chipset (the second report: 21.5 against 7.3 after 32,512 tokens). The stock
run ran out of video memory at 32K this time; on 2026-12-07 it fit. **Correction (2026-12-10):** the stock row's 7.3
was a bug in stock llama.cpp ([troubleshooting](../troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)); not measured again with the fix on this pair.

**On the way:**

- **The RX 470 never saw the RTX 3080's writes into its own video memory** while a kernel ran. The RX 400/500 have no
  cache type per page, and ROCm put every allocation of video memory in the process's cached address range, even one
  asked for as uncached. A patch to ROCm's runtime (`gfx8-coherent-vram-aperture` in the patch set) puts uncached video
  memory in the range the card does not cache. The bridge now checks at start: the AMD card's kernel watches the lane
  while the NVIDIA card writes into it, and `vram2` is refused when the write is not seen (as on stock ROCm).
- **With that fixed, `vram2` still stalled under steady traffic.** The bridge's new timeout report showed where: the
  RX 470 had acknowledged two pieces in its own memory, and the RTX 3080 kept reading the old value there. Now every
  "your data is here" and "this slot is free" flag lives in the memory of the card that waits for it, and the other
  card writes it across PCIe; DDP and vLLM then ran on `vram2`.
- **The machine froze** in a copy test after these runs: `xv_dmabuf` with the RX 470 copying 1 GiB into the RTX 3080's
  VRAM through Vulkan. The RX 470's command queue stopped (`ring gfx timeout` on `xv_dmabuf`), `amdgpu` reset the card
  and recovered it, then the whole machine stopped answering; a power cycle brought both cards back. The two 64 MiB runs
  before it were right. Behind the chipset (the first report) the same 1 GiB runs passed. Not known yet: why, and
  whether it repeats. The bridge, whose lanes are smaller, ran for an hour on this layout without trouble.
- Reading the other card's memory across PCIe stays the slow direction: `XCCL_N2A=vram` (the RX 470 reading the NVIDIA
  to AMD data out of the RTX 3080's VRAM) all-reduced at 1.6 GB/s at 64 MiB, below system RAM's 1.9.

### A model too big for vLLM on the RTX 3080, every way, measured

Yi-1.5-6B in fp16 (11.3 GB of weights) runs out of memory in vLLM on the RTX 3080 alone: the weights load, and 13 MiB
are left for vLLM's working memory. Other tools need less around the weights, and a smaller file of the same model
fits too, so here is every way of running it on this layout (quiet machine, greedy; llama.cpp `aace1f594` stock with
files converted from the same model, vLLM 0.35):

| Yi-1.5-6B | Generating, tokens per second | Generating with a 32K context allocated: after 512 / 4K / 16K / 32K tokens |
|---|---|---|
| llama.cpp fp16, RTX 3080 alone | **68.8** | does not fit with a 32K context; with 4 of its 32 layers on the CPU: 15.0 / 14.0 / 11.4 / 8.5 |
| llama.cpp 8-bit (Q8_0, 6.4 GB), RTX 3080 alone | **117.7** | **112.6 / 94.1 / 60.2 / 40.7** |
| llama.cpp fp16, stock split: RTX 3080 (CUDA) + RX 470 (Vulkan), no VRAMShare | 47.1 | 42.5 / 40.2 / 32.3 / 25.5 |
| vLLM fp16, RTX 3080 alone, 0.5 GB of the model in system RAM (CPU offload; 0.25 GB ran out of memory, 1 GB gave 2.9, 2 GB 1.2) | 5.1 | (1,024-token context) |
| **vLLM fp16, RTX 3080 + RX 470, pipeline parallel 28/4 through the NCCL bridge** | **37.5** (40.4 with graphs) | not measured |

Perplexity over 24 pieces of 512 tokens: 10.60 ± 0.37 for fp16, 10.63 ± 0.37 for the 8-bit file.

What this means:

- "Too big for the RTX 3080" is vLLM's limit, not the card's: llama.cpp runs this model in fp16 on the RTX 3080 alone,
  faster than any setup across both cards.
- The 8-bit file on the RTX 3080 alone is the fastest at every length, at a perplexity within the error of fp16.
- For vLLM, the RX 470 turns 5 tokens per second into 37-40: about 7x its best CPU offload. The earlier reports
  compared against 1.2, which was vLLM with 2 GB offloaded, more than it needs.
- For llama.cpp in fp16 with a long context the RX 470 helps 3x at 32K (25.5 against 8.5), with llama.cpp's own stock
  split, without VRAMShare.
- So the RX 470 helps programs that need vLLM or PyTorch's `nccl` backend with a model just past the NVIDIA card's
  memory. Training such a model across both cards was not measured.

### Training a model too big for the RTX 3080, every way, measured

**The job:** full fine-tuning (every weight trained, AdamW) of Qwen3-0.6B with its own output layer, a copy of its
embedding trained apart: 0.75 billion parameters, 12.0 GB of training state in the standard recipe (fp32 weights and
gradients, AdamW's two fp32 moments: 16 bytes per parameter). No common model sits just past the RTX 3080 in this
recipe: Qwen3-0.6B as shipped (9.5 GB of state) fits it, Qwen3-1.7B (27.5 GB) fits neither card nor both.

**The recipe, the same everywhere:** bf16 autocast over fp32 weights, gradient checkpointing per layer, cross-entropy
in 512-token chunks, one 2,048-token sequence per micro-batch, eight micro-batches per optimizer step (16,384 tokens),
AdamW at 1e-5, 12 steps, the median of steps 2-11. Text: 161,060 tokens of English prose, the same windows in every
run. PyTorch 2.14.1 (CUDA 12.6) on the RTX 3080, 2.14.0 in the RX 470's image. Every process on the RTX 3080 ran with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: its part sits at the card's limit, and without it, whether AdamW's
last 594 MiB tensor found room changed from run to run. The model code is plain PyTorch, the same on both cards; its
loss over the first 2,048 tokens was 2.9778 against 2.9786 from transformers. The script:
[`tools/amd/nccl-bridge/examples/train_big.py`](../../tools/amd/nccl-bridge/examples/train_big.py).

| Setup | Training, tokens per second | Memory used | Loss at the 12th step |
|---|---|---|---|
| RTX 3080 alone, AdamW | out of memory: 10.98 GiB in use when AdamW asked for 594 MiB more | 11.63 GiB card | |
| RTX 3080, the embedding table in system RAM with PyTorch's FSDP2 CPU offload | out of memory: FSDP2 brings the table and its gradient onto the card for forward and backward | | |
| RTX 3080, the table in system RAM, plain code (lookup and AdamW on the CPU, dense gradient per micro-batch) | 3,224 | 11.12 GiB; the table's 2.5 GB in RAM | 2.3495 |
| RTX 3080, the table in system RAM, the best code I wrote (sparse gradient per micro-batch, PyTorch's fused CPU AdamW once per step) | 4,608 (default CPU AdamW: 4,190 / 4,204) | 11.12 GiB | 2.3493 |
| **RTX 3080 + RX 470, the table on the RX 470** (lookup, gradient and AdamW there; through the NCCL bridge) | **5,056 / 5,057** (`vram`), 5,058 (`host`), 5,051 (`vram2`) | 11.20 GiB; RX 470 3.00 of 4 GiB | 2.3499 |
| RTX 3080 + RX 470, the same, through PyTorch's own gloo backend instead of the library (`--backend gloo`: each hand-over through system RAM) | 4,965 / 4,969 (the library in the same session: 5,058) | 11.20 GiB; RX 470 3.00 GiB | (random token ids, as below) |
| RTX 3080 alone, Adafactor instead of AdamW | 5,055 | 7.84 GiB | 2.9702 (went up) |

- **The RX 470 gave the RTX 3080's full speed.** 5,056 tokens per second, the same as the RTX 3080 running the whole
  model itself (the Adafactor row, whose smaller state fits). The RTX 3080 waited 0.09 s per 3.24-second step for the
  RX 470, mostly its AdamW step over the table (0.08 s).
- **System RAM came close with care:** 4,608 tokens per second, 9 % slower, the CPU's AdamW over the 155.6 M-parameter
  table taking 0.33 s per step. The plain code ran at 3,224, 36 % slower. PyTorch's ready-made offload, FSDP2, did not
  fit at all.
- **The route between the cards made no difference:** about 64 MB per step crossed between them, so system RAM
  (`host`), one way into the RTX 3080's memory (`vram`, `auto`'s choice) and both ways card to card (`vram2`) all ran
  at 5,051-5,058. PyTorch's own gloo backend, without this repository's library, ran at 4,965-4,969, 2 % slower. Here
  the RX 470 serves as memory plus a little work, not as a fast link; what made it usable at all is a PyTorch for the
  RX 470, which AMD no longer ships (this project's build).
- **The same training:** the per-step losses of the pair and the system-RAM runs agree within 0.0015 at every step
  (2.91825 at step 0 in all). Adafactor is another optimizer: with the same settings its loss went up (2.97 against
  AdamW's 2.35 at the 12th step); it fits and is fast, but needs its own tuning.
- **Run as a reader would** (`run-pair.sh`, `XCCL_TRANSPORT=auto`, the RX 470's power level at its default, random token
  ids): 5,072 tokens per second on the pair, 4,558 with `--mode ram`, 3,197 with `--mode ram-plain`, 5,062 with
  `--mode adafactor`, `--mode alone` and `--mode fsdp-offload` out of memory; `--backend gloo` 4,965 and 4,969 around
  the library's 5,058.
- **Not measured:** an 8-bit optimizer (bitsandbytes) or LoRA, either of which would let the RTX 3080 train this model
  alone; a model needing more than the RX 470's 4 GB, which would put layers on the RX 470 at its pace.

My test rig, 2026-12-09, both cards on the CPU's lanes as above, the machine otherwise idle (2 x 4 GB DDR4-2667, dual
channel).

<a id="radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes"></a>
## Radeon RX 6800 XT + RTX 3080 12 GB: both cards on the CPU's lanes, through a splitter (works)

**In short:** an RX 6800 XT in the RX 470's place, on the same splitter. Everything that ran with the RX 470 ran, with
three fixes on the way: `amdgpu_nv_peer` maps the NVIDIA card's memory uncached for this card (without it the NCCL
bridge gave wrong results card to card), the bridge answers `ncclAlltoAllv`, and `run-pair.sh` keeps PyTorch 2.15 on
its classic NCCL group. With this faster card VRAMShare's memory sharing made PyTorch's DDP training 20 % faster than
through system RAM. In llama.cpp a 27B model too big for the RTX 3080 ran at 31 tokens per second across both,
against 9 with the rest on the CPU. An idle card moves its video memory into system RAM: keep it awake.

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB behind root port 00:03.3; XFX Speedster MERC 319 Radeon RX 6800 XT 16 GB (Navi 21, gfx1030, 72 compute units) behind 00:03.4, its own PCIe switch in front of the GPU; both through the passive x16-to-4x4 splitter in PCI_E1, PCIe 3.0 x4 each (the RX 6800 XT drops to 2.5 GT/s x1 when idle); the chipset slot empty |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM (2 x 4 GB DDR4-2667). BIOS as in the fifth report: x4+x4+x4+x4, Gen3, Re-Size BAR on (the RX 6800 XT's 16 GB window, all of its memory), Above 4G on, ASPM for CPU PCIe off |
| Software | Ubuntu 26.04, kernel 7.0, NVIDIA's closed driver 580 (VRAMShare's `nvidia-drm` for the AMD-to-NVIDIA direction); `amdgpu_nv_peer` with the uncached mapping (built with pahole); AMD's `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0` on the AMD side (PyTorch 2.15.0, ROCm 10.2), PyTorch 2.14.1 (CUDA 12.6) on the NVIDIA side; llama.cpp `aace1f594` stock and llama.cpp-vramshare `c984f7b19` |
| Who, when | my test rig, 2026-12-09 |

**Bring-up.** One cold boot; the card came up on the split slot with the BIOS left as for the RX 470. `amdgpu` started
it without errors. Its PyTorch 2.15 multiplies 4096 x 4096 matrices at 18.4 TFLOPS in fp32, 36.2 in fp16 and 9.6 in
bf16 (RDNA 2 has no bf16 hardware).

**As storage** (`xv_lookup 1024`, the RTX 3080 gathering random rows, every row checked):

| Row | RX 6800 XT's VRAM, held at full speed (two runs) | at amdgpu's default | system RAM |
|---|---|---|---|
| 64 B | 2.69 / 2.71 GB/s (42.1 / 42.3 M rows/s) | 2.88 GB/s (45.0 M) | 2.93 GB/s (45.75 M) |
| 256 B | 2.86 / 3.25 | 3.32 | 3.36 |
| 4 KiB | 2.51 / 2.53 | 3.32 | 3.36 |
| one read alone | 10.0 us | 18.5 us | 1.49 us |

As fast as system RAM in bulk at the default, but a single dependent read takes 7 to 12 times as long (2.4 us on the
RX 470). Why is not known.

**Copies** (`xv_dmabuf`, 64 MiB, every word checked):

| Copy | Card to card | (RX 470) |
|---|---|---|
| RTX 3080 into the RX 6800 XT's VRAM | 3.30 GB/s | 3.30 |
| RTX 3080 reading the RX 6800 XT's VRAM | 1.86-2.11 GB/s | 3.33 |
| RX 6800 XT into the RTX 3080's VRAM | **3.58 GB/s** | 2.65 |
| RX 6800 XT reading the RTX 3080's VRAM | **3.56 GB/s** | 2.90 |
| through system RAM, one hop after the other / overlapped at best | 1.72 / 3.30-3.36 GB/s | 1.54 / 2.90 |

The test program's own copy through system RAM into the RX 6800 XT was wrong in 2 of 18 runs (240 and 320 words of 16.7
million); every card-to-card copy was right.

**The NCCL bridge** (`xccl_test`, 1,106 checks per side, in place and out of place, every route: 0 failed with the
uncached mapping). All-reduce time per call, in place:

| Size | system RAM | `vram` (`auto`'s choice here) | `vram2` |
|---|---|---|---|
| 4 B | 14.7 us | 15.5 us | 16.3 us |
| 64 KiB | 53.7 us | 54.3 us | **46.2 us** |
| 1 MiB | 642 us | 596 us | **549 us** |
| 16 MiB | 10.05 ms | 9.37 ms | **8.94 ms** |
| 64 MiB | 33.6 ms | **27.9 ms** | 37.8 ms |
| 256 MiB | 128.0 ms | **91.4 ms** | 148.3 ms |

Per direction (PyTorch, 32 MiB): AMD to NVIDIA 3.26 GB/s through RAM, **3.55** into the RTX 3080's VRAM; NVIDIA to AMD
3.30 through RAM, 2.96 into the RX 6800 XT's VRAM; all-reduce 1.89 against **2.53**.

**PyTorch** (2.14.1 on the RTX 3080, 2.15.0 on the RX 6800 XT): `torch_check.py` 471 of 471 operations right on both
sides on every route. DDP (`train_check.py`, 42 M parameters, step time, two runs each): **70.9 and 71.0 ms with
`vram`**, 88.1 and 88.6 ms through system RAM, 94.2 and 94.3 ms with `vram2`; the parameters identical on both cards
every time. With the RX 470 all three routes ran at 118-121 ms. FSDP2 (`train_check.py --mode fsdp`, two runs each,
the median step on the RTX 3080's rank): **113.1 and 113.5 ms with `vram`**, 130.7 and 132.5 ms through system RAM,
137.5 and 139.2 ms with `vram2`; the gathered parameters identical on both cards. (`vram`: the RX 6800 XT writes
straight into the RTX 3080's memory, the other direction goes through system RAM; `vram2`: both directions card to
card, slower here because two card-to-card streams share the processor's I/O die.)

**llama.cpp** (Qwen3.8-27B, Unsloth's GGUFs; `llama-bench -p 512 -n 128 -r 3`; tokens per second, prompt / generating;
the card kept awake, its clocks at the default):

| Setup | File | Prompt / generating |
|---|---|---|
| RTX 3080 alone | UD-IQ3_XXS, 10.4 GB | 1,355 / 47.1 |
| RTX 3080, 50 layers, the rest on the CPU | UD-IQ4_XS, 13.7 GB | 383 / 8.6 |
| RX 6800 XT alone (Vulkan) | UD-IQ4_XS | 462 / 27.3 |
| RX 6800 XT, 52 layers, the rest on the CPU | UD-Q5_K_S, 17.9 GB | 183 / 6.3 |
| Both, stock layer split, CUDA + Vulkan, `-ts 3/4` | UD-IQ4_XS | **687 / 31.2** |
| Both, stock layer split, Vulkan for both | UD-IQ4_XS | 641 / 26.6 |
| Both, stock layer split, CUDA + Vulkan | UD-Q5_K_S | 563 / 26.9 |
| Both, stock layer split, Vulkan for both | Q8_0, 27.7 GB | 633 / 17.6 (CUDA + Vulkan ran out of CUDA memory) |
| Both, stock tensor parallel | UD-IQ4_XS | 507 / 31.4 |
| Both, VRAMShare's tensor parallel | UD-IQ4_XS | 585 / 32.3 |
| Both, stock tensor parallel / VRAMShare's | UD-Q5_K_S | 456 / 27.7 and 501 / 28.4 |

Long chats (`llama-batched-bench`, a 32,768-token context allocated, UD-IQ4_XS; tokens per second generating after
512 / 4,096 / 16,384 / 32,512 tokens, and reading the prompt at those lengths):

| Setup | Generating | Reading the prompt |
|---|---|---|
| Both, stock layer split, CUDA + Vulkan, `-ts 3,4` | 30.8 / 30.3 / 26.8 / 23.9 | 633 / 796 / 751 / 652 |
| Both, stock layer split, Vulkan for both | 28.1 / 27.0 / 26.2 / 23.3 | 592 / 788 / 745 / 648 |
| Both, stock tensor parallel (the sums through system RAM) | 7.3 / 7.4 / 7.4 / 7.5 | 317 / 498 / 459 / 411 |
| **Both, VRAMShare's tensor parallel** (the sums in each other's VRAM) | **25.6 / 31.1 / 30.1 / 29.0** | 544 / 572 / 522 / 461 |

After 32,500 tokens VRAMShare's tensor parallel generates 21 % faster than the stock split and four times as fast as
stock tensor parallel; it reads prompts about 30 % more slowly than the stock split. With the RX 470 the same mode gave
22.4 after 32,500 tokens against 7.3 for stock tensor parallel. **Correction (2026-12-10):** stock tensor parallel's 7.3
was a llama.cpp bug ([troubleshooting](../troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)); with the fix, stock tensor parallel generated as fast as
VRAMShare's on Yi-1.5-6B (below), and on this 27B model, measured again in one session (2026-12-10, generating /
reading the prompt):

| Setup | Generating after 512 / 4K / 16K / 32.5K tokens | Reading the prompt |
|---|---|---|
| Stock layer split, CUDA + Vulkan, `-ts 3,4` | 30.9 / 30.3 / 26.7 / 23.9 | 630 / 817 / 755 / 654 |
| Stock tensor parallel, with the fix (`vulkan-allreduce-host-shrink`) | 30.4 / 30.1 / 29.6 / 28.6 | 463 / 498 / 459 / 411 |
| Stock tensor parallel, with llama.cpp's own fix (PR #34027) | 30.4 / 30.0 / 29.4 / 28.3 | 442 / 491 / 453 / 407 |
| **VRAMShare's tensor parallel** | **31.2 / 31.0 / 30.2 / 28.9** | 539 / 575 / 521 / 461 |

So the 21 % over the split by layer after 32,500 tokens is tensor parallel's own gain. VRAMShare adds 1-3 % to its
generation and 12-16 % to its prompt reading; the split by layer still reads prompts fastest.

**Training a model too big for the RTX 3080 with layers on the RX 6800 XT** (`train_big.py --mode pair --amd-layers K`,
Qwen3-0.6B with its own output layer, 0.75 B parameters, 12 GB of AdamW state; random token ids, 16,384 tokens a step,
the median of steps 2-11; each exchange carries one micro-batch's activations forward and the previous one's gradient
back):

| On the RX 6800 XT | Tokens per second | The RTX 3080 waits per step | RX 6800 XT memory |
|---|---|---|---|
| the embedding table only | 5,143 (again: 5,088) | 0.04 s | 3.0 GiB |
| the table and layers 0-1, fp32 | 5,262 | 0.15 s | 4.5 GiB |
| the table and layers 0-3, fp32 | 5,363 | 0.26 s | 4.8 GiB |
| **the table and layers 0-5, fp32** | **5,460** | 0.38 s | 5.3 GiB |
| the table and layers 0-5, fp16 | 5,493 | 0.35 s | 5.1 GiB |
| the table and layers 0-7, fp32 | 4,467 | 1.20 s | 5.8 GiB |
| the table and layers 0-11, fp32 | 3,108 | 3.18 s | 6.9 GiB |
| the table and layers 0-5, bf16 (emulated on RDNA 2) | 1,621 | 7.48 s | 5.1 GiB |

Six layers on the RX 6800 XT made the pair 6-7 % faster than the table alone, which ran at the RTX 3080's own speed;
with more the RX 6800 XT is the slower stage. fp16 hardly helped, so its time goes to attention, which runs PyTorch's
plain path on RDNA 2. With the moved layers in bf16, the precision the RTX 3080 trains in, the losses equal the
table-only run's within 0.001 at every step (12.08013 against 12.08039 after 12 steps); in fp32 they fall a little
faster (12.069 with six layers).

**Both vendors in one process** ([`examples/one_process.cpp`](../../tools/amd/nccl-bridge/examples/one_process.cpp)):
one process loaded the bridge's CUDA build and its ROCm build side by side, with a thread per card and one communicator.
All-reduce was right on both cards at 1, 1,000, 262,144, 4 M and 16 M floats on every route, and as fast as two
processes: 16 M floats (64 MiB) took 34.0 ms through system RAM, 27.4 ms with `vram`, 37.5 ms with `vram2`.

**An MoE model across both** (Qwen3.6-35B-A3B Q4_K_M, 19.5 GB, 40 layers, 256 experts of which 8 run per token;
llama.cpp's Vulkan build for both cards, because its CUDA build stopped on this model with `CUDA error: invalid
argument` in `ggml_cuda_mul_mat_q`; `llama-bench -p 512 -n 128 -r 3`, tokens per second):

| Setup | Prompt / generating |
|---|---|
| Layer split, half the layers on each card (`-ts 1/1`) | **2,565 / 85.3** |
| Layer split, more on the RX 6800 XT (`-ts 3/4`) | 2,481 / 82.6 |
| Every layer on the RTX 3080, the experts of layers 0-22 on the RX 6800 XT (`-ts 1/0 -ot ...ffn_(up\|gate\|down)_exps=Vulkan1`) | 1,396 / 55.4 |
| ... the experts of layers 0-27 | 1,144 / 47.7 |
| ... the experts of layers 0-32 | 1,033 / 42.3 |

Parking experts on the AMD card was slower than a plain layer split, and slower the more were parked: each parked
layer sends every token's activations to the AMD card and back, through system RAM, against one crossing for the
layer split. llama.cpp keeps all of a layer's experts in one tensor, so it parks whole layers' experts. With a slower
AMD card, which a layer split gives whole layers, the result may differ; not tested. The experts in system RAM instead
(`--n-cpu-moe`), the usual way on a small card, needs more RAM than this 8 GB machine has: it ran the machine out of
memory, paging from the SSD.

**An hour under load** (the route `auto` takes, `vram`, and every fourth round `vram2` too): 96 rounds back to back of
the bridge's own checks, PyTorch's distributed operations (`torch_check.py`) and DDP training (`train_check.py`). All
177,936 checks were right on both cards, DDP's parameters were equal on both cards after every round, and a training
step took 69-73 ms from the first round to the last. No driver errors on either card and no PCIe errors; the RTX 3080
reached 64 °C, the RX 6800 XT 51 °C.

**On the way:**

- **Wrong results card to card.** The bridge's checks failed on `vram` (115-189 of 1,106) and `vram2` (23-63), from 4 MiB
  calls up; system RAM was right. The RX 6800 XT's L2 cache holds its writes into the imported NVIDIA memory and sends
  them on in its own order, some after the "data is here" flag: AMD's driver maps an import with the cache type for
  memory only this card uses. `amdgpu_nv_peer` now sets the uncached type in the page tables of buffers `nvidia-drm`
  exported, on RX 6000 and 7000 cards ([troubleshooting](../troubleshooting.md#wrong-results-card-to-card-with-an-rx-6000-or-newer)).
  The RX 470 has no per-page cache type and never showed it.
- **PyTorch 2.15 and 2.14 did not meet.** 2.15 starts its NCCL group a new way; `TORCH_DIST_USE_NCCL2=0` keeps the
  classic one ([troubleshooting](../troubleshooting.md#pytorch-215-beside-an-older-pytorch-both-sides-wait-at-the-start)).
  2.15's ROCm build also calls `ncclAlltoAllv` for an uneven all-to-all; the bridge now answers it.
- **AMD's image hides nothing, mine did.** My RX 470 image sets `HSA_OVERRIDE_GFX_VERSION=8.0.3`, which made ROCm see
  no usable card in the RX 6800 XT.
- **The machine ran out of memory twice** while llama.cpp had 10-14 GB on the card: the idle card suspended itself and
  `amdgpu` copied its video memory into the 8 GB of system RAM. A 0.6 GB model showed the move (687 MiB from VRAM to
  system RAM 5 seconds after going idle, and back on waking); with `power/control` at `on` nothing moved and every run
  went through ([troubleshooting](../troubleshooting.md#the-machine-runs-out-of-memory-when-a-model-sits-idle-on-an-amd-card)).

**llama.cpp tensor parallel (2026-12-10).** Yi-1.5-6B f16, `-sm tensor -ts 1,1`, Vulkan on both cards, llama.cpp
`aace1f594` with the patch `vulkan-allreduce-host-shrink` (without it stock tensor parallel fell to 16 tokens per second
after a long prompt: a llama.cpp bug, [troubleshooting](../troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)).
`llama-server`, chat requests, tokens per second:

| | Short prompt: generating | 3,013-token prompt: reading / generating |
|---|---|---|
| Stock split by layer (CUDA + Vulkan) | 45.3-45.4 | 2,483-2,567 / 42.3-43.5 |
| Stock tensor parallel, the sums through system RAM | 48.6-49.3 | 1,345-1,367 / 46.1-47.4 |
| **Tensor parallel, the sums in each other's VRAM (VRAMShare)** | **49.7-50.4** | 1,612-1,641 / **48.2-48.3** |

VRAMShare's memory sharing made tensor parallel's prompts about 20 % faster and its generation 2-4 % faster. Against
the stock split by layer, tensor parallel generated about 11 % faster and read prompts about 35 % slower: for a long
prompt with a short answer, the split by layer finished first.

**Measured again on llama.cpp's current code (2026-12-10, master `64aa64d1d`, with llama.cpp's own fix for AMD
cards; every row in one session).** Stock llama.cpp, and for VRAMShare's rows the patch `vulkan-allreduce-shared-vram`
of [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/vulkan-allreduce-shared-vram)
(card to card); the RX 6800 XT kept awake; tokens per second.

`llama-bench -p 512 -n 128 -r 5`, Qwen3.8-27B (Unsloth's GGUFs):

| Setup | File | Prompt / generating |
|---|---|---|
| RTX 3080 alone | UD-IQ3_XXS | 1,353 / 47.6 |
| RTX 3080, 50 layers, the rest on the CPU | UD-IQ4_XS | 386 / 8.6 |
| RX 6800 XT alone (Vulkan) | UD-IQ4_XS | 462 / 27.2 |
| RX 6800 XT, 52 layers, the rest on the CPU | UD-Q5_K_S | 183 / 6.3 |
| Both, stock layer split, CUDA + Vulkan, `-ts 3/4` | UD-IQ4_XS | **688 / 31.6** |
| Both, stock layer split, Vulkan for both | UD-IQ4_XS | 645 / 26.0 |
| Both, stock layer split, CUDA + Vulkan / Vulkan for both | UD-Q5_K_S | 563 / 26.9 and 537 / 22.8 |
| Both, stock layer split, CUDA + Vulkan / Vulkan for both | Q8_0 | 670 / 19.4 (it fits now) and 635 / 17.2 |
| Both, stock tensor parallel / **VRAMShare's** | UD-IQ4_XS | 496 / 31.3 and **588 / 32.5** |
| Both, stock tensor parallel / **VRAMShare's** | UD-Q5_K_S | 454 / 27.8 and **519 / 28.8** |

Long chats (`llama-batched-bench`, 32,768-token context, UD-IQ4_XS, `-ts 3,4`), after 512 / 4,096 / 16,384 / 32,512
tokens:

| Setup | Generating | Reading the prompt |
|---|---|---|
| Stock layer split, CUDA + Vulkan | 31.4 / 30.5 / 27.0 / 24.2 | 629 / 813 / 751 / 652 |
| Stock layer split, Vulkan for both | 25.1 / 27.4 / 26.0 / 25.1 | (its first pass) / 791 / 749 / 651 |
| Stock tensor parallel | 30.9 / 30.6 / 29.6 / 28.5 | 449 / 490 / 453 / 407 |
| **VRAMShare's tensor parallel** | **32.1 / 31.5 / 30.8 / 29.7** | **545 / 575 / 524 / 462** |

`llama-server`, Yi-1.5-6B f16, chat requests (the same answers in every row):

| | Short prompt: generating | 3,013-token prompt: reading / generating |
|---|---|---|
| Stock split by layer (CUDA + Vulkan) | 45.2-45.4 | 2,499-2,575 / 42.4-43.4 |
| Stock tensor parallel | 48.5-49.1 | 1,316-1,364 / 46.5-46.6 |
| **VRAMShare's tensor parallel** | **49.5-50.3** | **1,593-1,632 / 48.1-48.2** |

`llama-bench` with Yi-1.5-6B f16 (an earlier session the same day): stock tensor parallel 1,402 / 49.0, VRAMShare's
**1,701 / 50.1**; the patch with its switch off 1,386 / 48.9.

**What is VRAMShare's here:** tensor parallel reads prompts 14-22 % faster card to card than through system RAM (21 %
for Yi-1.5-6B) and generates 2-4 % faster. **What is llama.cpp's own:** tensor parallel itself, which in long chats
generates faster than the split by layer (28.5 and 29.7 against 24.2 after 32,500 tokens), and the split by layer, which
still reads prompts fastest (2,500 against 1,600 for a 3,000-token prompt). Perplexity was identical through VRAMShare
and llama.cpp's own path (5.7450 both, 4 x 512 tokens at `-b 512`). The Q8_0 file now fits across both with CUDA +
Vulkan, where it ran out of CUDA memory on the older llama.cpp. (An earlier run that day measured stock tensor parallel
at 364 after 32,500 tokens, which made the gain there look like 27 %; this session's 407 is the one to compare.)

**vLLM 0.35 (2026-12-10).** AMD's PyTorch image has no vLLM, and AMD's vLLM image is built for other AMD chips: its
own kernels skip `gfx1030`. On this card: vLLM 0.35.0 built for `gfx1030` on that image, with AMD's three `gfx1030`
PyTorch packages added ([how](../amd/rx-6000.md#what-you-need-for-pytorch-and-vllm)). The RTX 3080 ran vLLM 0.35.0 (CUDA).
`vllm_pair.py`, fp16, eager, four prompts of 48 tokens; every rank's tokens were the same as the RX 6800 XT alone.

| Qwen3-0.6B | Generating, tokens per second | Reading a 768-token prompt, tokens per second |
|---|---|---|
| RTX 3080 alone | 77.6 | 14,104 |
| RX 6800 XT alone | 56.1 | 9,484 |
| Tensor parallel across both, through system RAM | 47.8 | 5,381 |
| Tensor parallel across both, VRAMShare's memory sharing | 48.2 | 5,936 |
| Pipeline parallel across both, through system RAM | 49.0 | 9,372 |
| Pipeline parallel across both, VRAMShare's memory sharing | 49.8 | 9,684 |

| Yi-1.5-6B (12 GB in fp16; too big for the RTX 3080 alone) | Generating, tokens per second | Reading a 768-token prompt, tokens per second |
|---|---|---|
| RX 6800 XT alone | 11.3 | 1,497 |
| Pipeline parallel across both (12 layers on the RTX 3080, 20 on the RX 6800 XT), VRAMShare's memory sharing | 16.1 | 2,018 |
| Tensor parallel across both, through system RAM | 28.9 | 1,052 |
| Tensor parallel across both, VRAMShare's memory sharing | 28.9 | 1,113 |
| RX 6800 XT alone, with TunableOp on the AMD side | **30.4** | 1,853 |
| Pipeline parallel across both, VRAMShare's memory sharing, with TunableOp | **39.6** | 2,396 |
| Tensor parallel across both, VRAMShare's memory sharing, with TunableOp | **49.0** | 2,203 |

vLLM works across the two vendors here. Without help it is slow on this card: Yi-1.5-6B generated 11 tokens per
second on the RX 6800 XT alone, where llama.cpp's Vulkan backend gives 35. A profile put 95 % of a generation step in
matrix multiplies, run with rocBLAS kernels made for big matrices (about 120 GB/s for one token's weights). PyTorch's
TunableOp, which times the kernels per shape and keeps the fastest, made it 30 alone and 49 across both
([troubleshooting](../troubleshooting.md#vllm-on-a-radeon-rx-6000-generates-at-a-third-of-llamacpps-speed)); llama.cpp gives 46-50 across both. The run that tunes is slow (its 768-token
prompt took 32-62 s); later runs read the saved choices. The rows without TunableOp are the first runs above. A model this small gains nothing from two cards. VRAMShare's memory sharing changed prompt reading by up to
10 % and generation by up to 2 %. Two runs of the RTX 3080 alone differed in one of the four prompts' tokens, so fp16
greedy output is not stable from run to run even on one card.

**Qwen3-32B-AWQ** (Qwen's own 4-bit release, 19.3 GB), tensor parallel across both cards with TunableOp, VRAMShare's
memory sharing: generating 7.8 tokens per second, reading a 768-token prompt at 561. Both cards gave the same tokens;
each held about 11 GB. That is slow, and not profiled yet. vLLM runs AWQ on the RTX 3080 with its Marlin kernels and
on the RX 6800 XT with generic Triton kernels (vLLM's choice on ROCm), the likely brake. The first run tuned for 12
minutes without a message (start it with `XCCL_TIMEOUT=0`). Pipeline parallel with 42 of the 64 layers on the RX 6800
XT ran out of its memory, since the output layer alone is 1.6 GB; a split with fewer layers there is not tested yet.

**On the way, vLLM:**

- **`invalid kernel file` at the first kernel.** AMD's vLLM image keeps PyTorch's GPU code in one package per chip and
  ships none for `gfx1030`, although `torch.cuda.get_arch_list()` lists it. The three packages from AMD's index fixed it.
- **Tensor parallel stopped at the first logits** (pipeline parallel ran). vLLM built for ROCm gathers through a second
  communicator the CUDA side never joins; a one-line vLLM change behind `VLLM_ROCM_ALL_GATHER_PYNCCL=1`, which
  `run-pair.sh` sets ([troubleshooting](../troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).

**Not tested:** the other RX 6000 cards, other boards, vLLM with CUDA and HIP graphs on this card.

<a id="four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060"></a>
## Radeon RX 6800 XT + RTX 3080 + Tesla V100 + RTX 2060: four cards in one job (works with limits)

**In short:** three NVIDIA cards of three generations and an AMD card trained together in one PyTorch job through
VRAMShare's NCCL bridge, with identical weights on all four. A full fine-tune of Qwen3-1.7B ran as a pipeline across
them, where the V100 alone (32 GB) ran out of memory. Stock llama.cpp ran a 42 GB model that no card or pair here
holds. Every mix of the RX 6800 XT with one, two or all three NVIDIA cards (seven in all) passed the same checks, the
AMD card writing straight into the NVIDIA cards' video memory in each ([every mix](#four-cards-every-mix)). The
limits: on this small test model four cards trained slower than one card alone, PyTorch's own pipelining
needs the same PyTorch version on every card, and vLLM across all four (the V100 through volta-forever) needs swap
beside this machine's 8 GB of RAM.

| | |
|---|---|
| Cards | RTX 2060 6 GB, Tesla V100 32 GB, RTX 3080 12 GB, Radeon RX 6800 XT 16 GB: all four in the CPU's x16 slot through an x4x4x4x4 splitter, PCIe 3.0 x4 each |
| Board | MSI B550 board, Ryzen 9 3900X, 8 GB of RAM, 850 W supply: power caps 125 / 114 / 160 / 239 W (the RX 6800 XT goes no lower than 239 W) |
| Software | NVIDIA's closed driver 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT; the NCCL bridge (the NVIDIA cards among themselves through the NCCL fork); llama.cpp `64aa64d1d` (Vulkan) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

- The bridge's test suite: 114 checks on every card, 0 failed. PyTorch's distributed operations: 560-567 on each card,
  0 failed.
- DDP and FSDP2 across all four: the parameters identical on every card after training. DDP took 190 ms a step (104 ms
  with bf16 gradients), FSDP2 279 ms. The test model is small (42 million parameters), and its gradients cross four
  PCIe x4 links every step, so four cards here were slower than the V100 alone (18,188 rows a second against 1,346).
  These runs check that the training is right.
- A full fine-tune of Qwen3-1.7B as a pipeline (`examples/train_pipe.py`): the layers shared by each card's speed and
  memory (V100 6, RTX 2060 4, RTX 3080 11, RX 6800 XT 7 and the output layer), 1,843 tokens a second, every card within
  its memory (the RX 6800 XT at 13.8 of 16 GB). The same run on the V100 alone ran out of memory.
- llama.cpp (stock, Vulkan on all four, split by layer): Flint Preview Q8_0 (42.3 GB, a mixture-of-experts model) read
  a 512-token prompt at 811 tokens a second and generated at 14 (`llama-bench`); in `llama-server` it answered
  correctly at 11-14. A model that fits two cards runs slower on four: Qwen3.8-27B UD-IQ4_XS generated at 8 against
  32 on the RTX 3080 + RX 6800 XT alone.
- No driver error and no GPU fault in any of it.

<a id="four-cards-every-mix"></a>
**Every mix:** the RX 6800 XT with each combination of the three NVIDIA cards, one job per mix, the same checks in
each, one run each (2026-12-10, 16:04-16:20): the bridge's test suite (`tests/group_test`), PyTorch's distributed
operations (`examples/torch_check.py`), DDP and FSDP2 (`examples/train_check.py`, the parameters compared across the
cards after training), and vLLM pipeline parallel with Qwen3-0.6B (`examples/vllm_pair.py`, four prompts of 128
tokens, the tokens compared with one card's; the V100 through `examples/vf-rank.sh`). Every mix's log names the route
`transport vram`: the AMD card writes straight into the NVIDIA cards' video memory; the other way goes through system
RAM.

| NVIDIA cards beside the RX 6800 XT | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| RTX 2060 | 106 a card, 0 failed | 472 a card, 0 failed | identical, 85 ms a step | identical, 117 ms a step | 46 tokens/s; 3 prompts of 4 as one card's* |
| Tesla V100 | 106 a card, 0 failed | 472 a card, 0 failed | identical, 86 ms | identical, 120 ms | 46 tokens/s; all 4 as one card's |
| RTX 3080 | 106 a card, 0 failed | 472 a card, 0 failed | identical, 72 ms | identical, 115 ms | 49 tokens/s; 3 of 4* |
| RTX 2060 + Tesla V100 | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 176 ms | identical, 339 ms | 43 tokens/s; all 4 |
| RTX 2060 + RTX 3080 | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 177 ms | identical, 335 ms | 45 tokens/s; 3 of 4* |
| Tesla V100 + RTX 3080 | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 171 ms | identical, 326 ms | 46 tokens/s; all 4 |
| RTX 2060 + Tesla V100 + RTX 3080 | 114 a card, 0 failed | 560-567 a card, 0 failed | identical, 191 ms | identical, 277 ms | 41 tokens/s; all 4 |

\* The fourth prompt is not stable on one card: it takes either of two words at one point (fp16; the V100 alone gave
both in different runs); in these mixes it took the other word than the one-card run did. The step times are of the small
test model (42 million parameters) across PCIe 3.0 x4 links: they show the runs, not a speed to expect. vLLM ran
with `MEM_SWAP=3500M` in every mix (this machine has 8 GB of RAM): 0.4-0.9 GB of swap used at the peak with two
cards, 2.1-2.2 GB with three, 3.3 GB with four. No driver error and no GPU fault in any mix.

**On the way:**

- PyTorch's own pipelining (`torch.distributed.pipelining`) hung at its start for 10 minutes: the AMD side ran PyTorch
  2.15 (AMD's image), whose pipelining begins with an all-reduce among the ranks that PyTorch 2.14 (the NVIDIA cards)
  never joins. With PyTorch 2.14 on every card (the RX 6800 XT in the image `tools/vllm-rocm-build` of [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/tools/vllm-rocm-build) makes) and NumPy in the NVIDIA cards' Python
  (2.14's pipelining needs it), `frameworks_check.py pipeline` passed on all four. It now compares the versions first
  and stops at once when they differ
  ([troubleshooting](../troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
- vLLM pipeline parallel across the RTX 2060, RTX 3080 and RX 6800 XT first ran out of the 4.8 GB of RAM the job could
  have: the memory cap stopped one process, and the machine was fine. Three vLLM processes need about 6.6-7.2 GB here.
  With `run-group.sh`'s `MEM_SWAP=3G` (the job may use up to 3 GB of the swap file beside its RAM cap) it ran, twice:
  Qwen3-0.6B at 44-45 tokens a second, 1.9-2.5 GB of swap at the peak, no process stopped. Three of the four prompts
  gave the same tokens as the RTX 2060 alone; the fourth took another word at some point, the same way in both runs
  (the cards' fp16 arithmetic differs).
- vLLM across all four, the V100 too: vLLM's CUDA 13 build has no code for a V100, so its process ran under
  [volta-forever](https://github.com/nbald/volta-forever) (its `main` at `2cd5e9b`), started by
  `examples/vf-rank.sh` as that card's `CUDA_PY_<i>`. The V100 alone: 61-68 tokens a second in three runs. Pipeline
  parallel across the RTX 2060, V100, RTX 3080 and RX 6800 XT, two runs: every prompt's tokens the same as one card's,
  41 tokens a second, prompts at 7,700-8,600, no process stopped. Four vLLM processes needed about 8 GB here: the job
  ran with `MEM_SWAP=3500M` and used up to 3.4 GB of it, so this machine has almost no room left; more RAM is the
  better answer. (The fourth prompt above is not stable on any one card: the V100 alone gave both variants in different
  runs.)
- The RX 6800 XT's power cap goes no lower than 239 W, so the NVIDIA cards took lower caps to stay within the 850 W
  supply.

**Not tested:** two AMD cards together; a card behind the chipset in this set; vLLM's tensor parallel across all four;
speed with the cards uncapped.


<a id="two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080"></a>
## Radeon RX 6800 XT + Radeon RX 470 + Tesla V100 + RTX 3080: two AMD cards in one job (works with limits)

**In short:** two AMD cards of two generations and two NVIDIA cards trained together in PyTorch through VRAMShare's
NCCL bridge, in each of the nine mixes of the four that have an AMD card in them, and vLLM ran one model across all of
a mix's cards in every one. Every check was right in every mix (the RX 470's DDP weights one float32 rounding step
from the others'). Each AMD card wrote straight into the NVIDIA cards' memory, the RX 6800 XT also from a slot behind
the chipset; the two AMD cards talked to each other through system RAM. The limits: the RX 470 needs a slot wired to the CPU for PyTorch and
vLLM, a DDP step with both AMD cards took three to four and a half times as long as with the RX 6800 XT alone, and
vLLM on the 4 GB RX 470 needs the small-card settings.

| | |
|---|---|
| Cards | Radeon RX 6800 XT 16 GB in the chipset's x4 slot; Tesla V100 32 GB, RTX 3080 12 GB and Radeon RX 470 4 GB in the CPU's x16 slot through an x4x4x4x4 splitter, PCIe 3.0 x4 each |
| Board | MSI B550 board, Ryzen 9 3900X, 8 GB of RAM, 850 W supply: power caps V100 124 W, RTX 3080 173 W, RX 470 45 W, RX 6800 XT 239 W (581 W) |
| Software | NVIDIA's closed driver 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu with `amdgpu_nv_peer`; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT, this project's gfx803 image (PyTorch 2.14.0) on the RX 470; vLLM 0.35 on every card (the V100 under volta-forever, the RX 6800 XT in this project's gfx1030 build, the RX 470 in the gfx803 image) |
| Who, when | my test machine, 2026-12-10 |

**Result:** the same checks as [every mix](#four-cards-every-mix) of the four-card set, one job per mix: the bridge's
test suite, PyTorch's distributed operations, DDP and FSDP2 (the parameters compared across the cards after training),
and vLLM pipeline parallel with Qwen3-0.6B (four prompts of 128 tokens, the tokens compared with one card's).

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| Tesla V100 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 189 ms a step | identical, 195 ms a step | 49-51 tokens/s (two runs); 3 prompts of 4 as one card's** |
| RTX 3080 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 181 ms | identical, 193 ms | 50 tokens/s; 3 of 4** |
| Tesla V100 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 98 ms | identical, 138 ms | 46 tokens/s; all 4 as one card's |
| RTX 3080 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 92 ms | identical, 138 ms | 48 tokens/s; 3 of 4** |
| V100 + RTX 3080 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 262 ms | identical, 382 ms | 45 tokens/s; all 4 |
| V100 + RTX 3080 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 151 ms | identical, 338 ms | 44 tokens/s; 3 of 4** |
| V100 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 421 ms | identical, 563 ms | 39 tokens/s; 3 of 4** |
| RTX 3080 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 413 ms | identical, 557 ms | 42 tokens/s; 3 of 4** |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 440 ms | identical, 737 ms | 36 tokens/s; 3 of 4** |

\* The RX 470's parameters differed from the other cards' by at most 7.45e-9, which is 2^-27: one step in the last bit
of a float32 number between 0.0625 and 0.125. The RX 6800 XT and the NVIDIA cards matched exactly, and FSDP2's
parameters matched exactly on all of them. Most likely the RX 470's own arithmetic in the optimizer step rounds one
value differently; not traced further.
\** The fourth prompt is not stable on one card (it takes either of two words at one point; the V100 alone gave both in
different runs). Every vLLM job with the RX 470 in it ran with the small-card values (below, "On the way"), every rank
exited cleanly.

- Every mix's log names the route `transport vram` between each AMD and each NVIDIA card (AMD to NVIDIA into the
  NVIDIA card's memory, NVIDIA to AMD through system RAM), the RX 6800 XT behind the chipset too. With both AMD cards
  in a job, rank 0 says "the 2 AMD cards talk among themselves through system RAM": RCCL has no build for the RX 470,
  so the bridge combines the two AMD cards' data in system RAM.
- A DDP step took about twice as long with the RX 470 in place of the RX 6800 XT (189 against 98 ms beside the V100),
  and 2.9-4.5 times as long with both AMD cards as with the RX 6800 XT alone: the RX 470 is slow at the math and was
  capped at 45 W here, and with both AMD cards each step also goes through system RAM between them. The test model is
  small (42 million parameters); these times show the runs, not a speed to expect.
- vLLM ran with `MEM_SWAP=3500M` (8 GB of RAM): up to 2.7 GB of swap used with four cards. No driver error and no GPU
  fault in any mix.

**On the way:**

- **The RX 470 on the splitter:** no link on ports 1 and 2 in four boots, with three other cards on the splitter (also
  after the BIOS's Gen2-then-Gen3 round); it came up at once on port 4. NVIDIA cards linked on ports 1 and 2
  ([troubleshooting](../troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)).
- **The RX 470 behind the chipset:** it came up there, but ROCm skipped it (`kfd: skipped device 1002:67df, PCI rejects
  atomics`), so PyTorch and vLLM did not see it. The RX 6800 XT in the same slot was fine
  ([troubleshooting](../troubleshooting.md#an-rx-400500-card-is-missing-from-pytorch-and-rocm-pci-rejects-atomics)).
- **Each AMD card's container sees only its own card now**, and each image gets the bridge built in it. With every card
  visible, this project's gfx803 image found no card at all beside the RX 6800 XT; a bridge built in one image did not
  load in the other (`run-group.sh`, `run-pair.sh`;
  [troubleshooting](../troubleshooting.md#two-amd-cards-of-two-families-a-rank-finds-no-card-or-the-bridge-does-not-load)).
- **vLLM on the RX 470** first found no room for its cache: at vLLM's default memory share (0.6), and again at 0.92 with
  vLLM sizing the cache itself (1.3 GB left after the model). With the small-card values of
  [the AMD guide](../amd.md#pytorch-and-vllm-step-4) (`--blocks 128 --max-batched 1024`, the RX 470's share 0.92 through
  `run-group.sh`'s new `XMEM_AMD_<i>`) it ran.

**Not tested:** the cards' speed against system RAM in this layout; vLLM's tensor parallel; two AMD cards of the same
family; an RX 400/500 card beside an RX 6000 card with `XCCL_TRANSPORT=vram2`.

<a id="gtx-750-ti-rx-6800-xt-rx-470-rtx-3080"></a>
## GTX 750 Ti + RTX 3080 + Radeon RX 6800 XT + Radeon RX 470: a Maxwell card among them (works)

**In short:** a GTX 750 Ti from 2014 (Maxwell, 2 GB) trained in one PyTorch job with an RTX 3080 and both AMD cards,
in each of the six mixes it is part of, every check right. Each AMD card wrote straight into the GTX 750 Ti's memory
too. vLLM does not run on a Maxwell card, so these mixes have no vLLM step.

| | |
|---|---|
| Cards | GTX 750 Ti 2 GB in place of the Tesla V100 of [the eighth report](#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080), on a splitter port with no power cable (all its power through the slot); RTX 3080 12 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 750 Ti 30 W, RTX 3080 223 W, RX 470 58 W, RX 6800 XT 239 W (550 W) |
| Software | as the eighth; the GTX 750 Ti on the same PyTorch 2.14.1 as the RTX 3080 (built for Maxwell and newer) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 |
|---|---|---|---|---|
| GTX 750 Ti + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 123 ms a step | identical, 151 ms a step |
| GTX 750 Ti + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 120 ms | identical, 150 ms |
| GTX 750 Ti + RTX 3080 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 208 ms | identical, 324 ms |
| GTX 750 Ti + RTX 3080 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 194 ms | identical, 328 ms |
| GTX 750 Ti + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 332 ms | identical, 545 ms |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 402 ms | identical, 714 ms |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.

- Every mix's log names the route `transport vram` between each AMD card and the GTX 750 Ti (and the RTX 3080); the
  two AMD cards talk through system RAM. The GTX 750 Ti and the RTX 3080 talk through NCCL (the fork) among
  themselves.
- No driver error and no GPU fault. The step times are of the small test model on capped cards: they show the runs,
  not a speed to expect.

**Not tested:** vLLM (not on Maxwell); llama.cpp across these four; the GTX 750 Ti with its power capped higher.

<a id="gtx-1070-ti-gtx-750-ti-rx-6800-xt-rx-470"></a>
## GTX 1070 Ti + GTX 750 Ti + Radeon RX 6800 XT + Radeon RX 470: four chip generations in one job (works)

**In short:** a GTX 1070 Ti (Pascal) in place of the RTX 3080 of [the ninth report](#gtx-750-ti-rx-6800-xt-rx-470-rtx-3080):
four cards of four chip generations and both vendors, Maxwell, Pascal, Polaris and RDNA 2, trained in one PyTorch job,
every check right in each of the six mixes with the GTX 1070 Ti. Each AMD card wrote straight into the NVIDIA cards'
memory. vLLM does not run on Pascal or Maxwell, so these mixes have no vLLM step.

| | |
|---|---|
| Cards | GTX 1070 Ti 8 GB on the RTX 3080's splitter port and power cable; GTX 750 Ti 2 GB (no power cable) and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 750 Ti 31 W, GTX 1070 Ti 149 W, RX 470 76 W, RX 6800 XT 239 W (495 W) |
| Software | as the eighth; both NVIDIA cards on the same PyTorch 2.14.1 (built for Maxwell and newer) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 |
|---|---|---|---|---|
| GTX 1070 Ti + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 110 ms a step | identical, 141 ms a step |
| GTX 1070 Ti + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 93 ms | identical, 129 ms |
| GTX 1070 Ti + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 339 ms | identical, 551 ms |
| GTX 750 Ti + GTX 1070 Ti + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 210 ms | identical, 337 ms |
| GTX 750 Ti + GTX 1070 Ti + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 195 ms | identical, 343 ms |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 402 ms | identical, 713 ms |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.

- Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
  through system RAM, the two NVIDIA cards through NCCL (the fork).
- No driver error and no GPU fault. The step times are of the small test model on capped cards: they show the runs,
  not a speed to expect.

**Not tested:** vLLM (not on Pascal or Maxwell); llama.cpp across these four; the GTX 1070 Ti and the GTX 750 Ti with
the RTX 3080 and the V100 in one job (the machine's supply has cables for four powered cards).

<a id="gtx-1650-super-gtx-1070-ti-rx-6800-xt-rx-470"></a>
## GTX 1650 SUPER + GTX 1070 Ti + Radeon RX 6800 XT + Radeon RX 470: a GTX 16 card, vLLM on two 4 GB cards (works)

**In short:** a GTX 1650 SUPER (Turing, 4 GB) in place of the GTX 750 Ti of [the tenth report](#gtx-1070-ti-gtx-750-ti-rx-6800-xt-rx-470):
its six mixes with the GTX 1070 Ti and both AMD cards passed every check, and vLLM ran one model across the GTX 1650
SUPER and the AMD cards in each, the same tokens as one card. NVIDIA's driver ran with its GSP firmware off, as a
precaution; no driver error.

| | |
|---|---|
| Cards | GTX 1650 SUPER 4 GB on a splitter port (the V100's power cable), GTX 1070 Ti 8 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 1650 SUPER 74 W, GTX 1070 Ti 134 W, RX 470 68 W, RX 6800 XT 239 W (515 W) |
| Software | as the eighth, NVIDIA's driver loaded with `NVreg_EnableGpuFirmware=0` (GSP off); vLLM 0.35 on the GTX 1650 SUPER (it does not run on the GTX 1070 Ti) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| GTX 1650 SUPER + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 106 ms a step | identical, 174 ms a step | 49 tokens/s; all 4 prompts as one card's |
| GTX 1650 SUPER + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 92 ms | identical, 140 ms | 46 tokens/s; all 4 |
| GTX 1650 SUPER + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 332 ms | identical, 563 ms | 40 tokens/s; all 4 |
| GTX 1650 SUPER + GTX 1070 Ti + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 207 ms | identical, 384 ms | 48 tokens/s (the GTX 1650 SUPER and the RX 470); all 4 |
| GTX 1650 SUPER + GTX 1070 Ti + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 173 ms | identical, 365 ms | 46 tokens/s (the GTX 1650 SUPER and the RX 6800 XT); all 4 |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 404 ms | identical, 745 ms | 40 tokens/s (all but the GTX 1070 Ti); all 4 |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.

- vLLM on the 4 GB GTX 1650 SUPER ran with the small-card values, as on the RX 470 (`--blocks 128 --max-batched 1024`,
  the card's share 0.92 through `run-group.sh`'s `XMEM_NVIDIA_<i>`), the one-card reference on the GTX 1650 SUPER too.
- Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
  through system RAM, the two NVIDIA cards through NCCL (the fork).
- GSP off: VRAMShare's `nvidia-drm` was loaded, then the driver loaded again with `NVreg_EnableGpuFirmware=0`, as a
  precaution: this GTX 1650 SUPER had hung with GSP on in an earlier test, with two cards behind one chipset
  ([troubleshooting](../troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)), a
  layout this test does not use. No driver error and no GPU fault in any mix.

**Not tested:** the GTX 1650 SUPER with GSP on in these mixes; llama.cpp across these four.

<a id="rtx-2060-gtx-1650-super-rx-6800-xt-rx-470"></a>
## RTX 2060 + GTX 1650 SUPER + Radeon RX 6800 XT + Radeon RX 470: vLLM across four cards of both vendors (works)

**In short:** an RTX 2060 in place of the GTX 1070 Ti of [the eleventh report](#gtx-1650-super-gtx-1070-ti-rx-6800-xt-rx-470).
Its six mixes with the GTX 1650 SUPER and both AMD cards passed every check, and vLLM ran one model across every card
of each mix, all four in the last, the same tokens as one card. With this run every NVIDIA card of the test machine
(GTX 750 Ti, GTX 1070 Ti, GTX 1650 SUPER, RTX 2060, Tesla V100, RTX 3080) has run beside both AMD cards.

| | |
|---|---|
| Cards | RTX 2060 6 GB on the GTX 1070 Ti's splitter port and power cable; GTX 1650 SUPER 4 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 1650 SUPER 76 W, RTX 2060 129 W, RX 470 70 W, RX 6800 XT 239 W (514 W) |
| Software | as the eleventh (GSP off) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| RTX 2060 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 116 ms a step | identical, 188 ms a step | 49 tokens/s; all 4 prompts as one card's |
| RTX 2060 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 88 ms | identical, 129 ms | 46 tokens/s; 3 of 4** |
| RTX 2060 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 341 ms | identical, 572 ms | 41 tokens/s; all 4 |
| GTX 1650 SUPER + RTX 2060 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 217 ms | identical, 383 ms | 44 tokens/s; all 4 |
| GTX 1650 SUPER + RTX 2060 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 184 ms | identical, 365 ms | 43 tokens/s; all 4 |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 406 ms | identical, 750 ms | 38 tokens/s across all four; all 4 |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.
\** The prompt that is not stable on one card (the eighth report).

- Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
  through system RAM, the two NVIDIA cards through NCCL (the fork). vLLM on the 4 GB cards with the small-card values.
- No driver error and no GPU fault. vLLM across four cards used up to 2.2 GB of swap beside the 8 GB of RAM.

**Not tested:** llama.cpp across these four; GSP on.

<a id="tesla-v100-rtx-2060-rx-6800-xt-rx-470"></a>
## Tesla V100 + RTX 2060 + Radeon RX 6800 XT + Radeon RX 470: GSP on (works)

**In short:** the Tesla V100 in place of the GTX 1650 SUPER of [the twelfth report](#rtx-2060-gtx-1650-super-rx-6800-xt-rx-470),
with NVIDIA's driver as it ships (GSP firmware on for the RTX 2060). The three mixes not run before, the V100 and the
RTX 2060 together with each AMD card and with both, passed every check, and vLLM ran across every card of each.

| | |
|---|---|
| Cards | Tesla V100 32 GB, RTX 2060 6 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps V100 153 W, RTX 2060 125 W, RX 470 56 W, RX 6800 XT 239 W (573 W) |
| Software | as the eighth, GSP on; vLLM on the V100 under volta-forever |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| Tesla V100 + RTX 2060 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 227 ms a step | identical, 362 ms a step | 44 tokens/s; all 4 prompts as one card's |
| Tesla V100 + RTX 2060 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 178 ms | identical, 347 ms | 42 tokens/s; 3 of 4** |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 416 ms | identical, 734 ms | 39 tokens/s across all four; 3 of 4** |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'.
\** The prompt that is not stable on one card; here the V100 alone gave the other variant.

Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card. No driver error and no
GPU fault.

<a id="rtx-3060-rtx-3090-rx-6800-xt-rx-470"></a>
## RTX 3060 + RTX 3090 + Radeon RX 6800 XT + Radeon RX 470: every mix (works)

**In short:** an RTX 3060 12 GB and an RTX 3090 24 GB in place of the Tesla V100 and the RTX 2060 of
[the thirteenth report](#tesla-v100-rtx-2060-rx-6800-xt-rx-470). All nine mixes of the four with an AMD card in them
passed every check, and vLLM ran one model across every card of each.

| | |
|---|---|
| Cards | RTX 3060 12 GB, RTX 3090 24 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps RTX 3060 100 W, RTX 3090 189 W, RX 6800 XT 239 W, RX 470 49 W (577 W) |
| Software | as the eighth, GSP on |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| RTX 3060 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 142 ms a step | identical, 170 ms a step | 54 tokens/s; all 4 prompts as one card's |
| RTX 3060 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 87 ms | identical, 128 ms | 48 tokens/s; all 4 |
| RTX 3060 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 386 ms | identical, 546 ms | 41 tokens/s; all 4 |
| RTX 3090 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 148 ms | identical, 171 ms | 50 tokens/s; 3 of 4** |
| RTX 3090 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 92 ms | identical, 130 ms | 48 tokens/s; all 4 |
| RTX 3090 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 385 ms | identical, 545 ms | 42 tokens/s; all 4 |
| RTX 3060 + RTX 3090 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 252 ms | identical, 359 ms | 48 tokens/s; all 4 |
| RTX 3060 + RTX 3090 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 159 ms | identical, 337 ms | 46 tokens/s; 3 of 4** |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 417 ms | identical, 746 ms | 40 tokens/s across all four; all 4 |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'.
\** The prompt that is not stable on one card (the eighth report).

Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
through system RAM, the two NVIDIA cards through NCCL (the fork). No driver error and no GPU fault. vLLM across four
cards used up to 2.8 GB of swap beside the 8 GB of RAM.

<a id="r9700-rtx-3090-ti"></a>
## Radeon AI PRO R9700 + RTX 3090 Ti: a reader's RX 9000-family card (works)

**In short:** a reader's Radeon AI PRO R9700 (RDNA 4, the RX 9000 family) and RTX 3090 Ti read and write each other's
video memory at 13-14 GB/s, as fast as the RTX 3090 Ti's PCIe 4.0 x8 link carries, every word checked. As storage, the
R9700's memory served the RTX 3090 Ti's random reads as fast as system RAM. RDNA 4 needed one more hook in
`amdgpu_nv_peer`, which the reader wrote: without it the AMD card's writes into the NVIDIA card arrived after the signal
that said they were there.

| | |
|---|---|
| Cards | AMD Radeon AI PRO R9700 32 GB (`gfx1201`), PCIe 5.0 x8 (x16 only to the switch on the card), CPU lanes; NVIDIA GeForce RTX 3090 Ti 24 GB, PCIe 4.0 x8, CPU lanes, its clock capped at 1,770 MHz |
| Board | Ryzen 9 9950X; the board was not named |
| Software | Ubuntu 26.04, kernel 7.0.0-48, Secure Boot on (both modules signed with a MOK); NVIDIA 620.73.04 open (Ubuntu's packages) with VRAMShare's `nvidia-drm` change applied to the installed source; ROCm 7.10 (HIP); `amdgpu_nv_peer` with the RDNA 4 hook |
| Who, when | router0mail, [pull request 3](https://github.com/Cinderella-Man/vramshare/pull/3); 2026-12-11 |

**Result:** every copy checked word for word.

| Route | GB/s |
|---|---|
| The RTX 3090 Ti reads a 1 GiB table in the R9700's memory, rows of 64 B / 256 B and larger (`xv_lookup`) | 4.8 / 13.4, the same as from pinned system RAM; one read alone 1.13 µs (system RAM 1.31) |
| The RTX 3090 Ti's copy engine into / out of the R9700's memory (`xv_dmabuf 1 0`) | 13.19 / 8.87 |
| The R9700's copy engine into / out of the RTX 3090 Ti's memory (`xv_dmabuf 0 1`) | 11.35 / 1.80 |
| CUDA copies into / out of the R9700's memory (`hipMalloc` memory exported as a dma-buf, imported with `vramshare_cuda.h`) | 13.19 / 13.31 |
| HIP kernels on the R9700 writing / reading the RTX 3090 Ti's memory, mapped uncached (needed: below) | 11.38 / 13.34 |
| The same, cached (gives wrong data) | 14.30 / 14.33 |
| HIP kernels on pinned system RAM, for comparison | 28.56 / 28.91 |

A small copy took 2.43 µs from the RTX 3090 Ti and 1.45 µs from the R9700. The RTX 3090 Ti's PCIe 4.0 x8 link caps every
route between the cards at about 13-14 GB/s.

**On the way:**

- The R9700 wrote stale data into the RTX 3090 Ti's memory. A HIP kernel filled 200 slots of 512 KiB, each followed by
  a device-wide fence and a flag, while the NVIDIA card copied each slot out as its flag arrived: every slot held old
  words, in three rounds of three. With the NVIDIA card's memory mapped uncached, none did. `amdgpu_nv_peer` did that
  for RX 6000 and 7000 cards only; the reader added RDNA 4
  ([troubleshooting](../troubleshooting.md#wrong-results-card-to-card-with-an-rx-6000-or-newer)). Code that publishes
  with a system-wide fence was right either way.
- NVIDIA's Vulkan driver did not start on this machine with no desktop until `libegl1` was installed
  ([troubleshooting](../troubleshooting.md#vulkan-finds-no-nvidia-card-on-a-machine-with-no-desktop)).
- CUDA's own dma-buf export is not offered on this GeForce card (`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` is 0), so the
  NVIDIA card's memory goes to the AMD card through VRAMShare's Vulkan export.

**Not tested:** PyTorch, vLLM and llama.cpp across the pair; the NCCL bridge; the RX 9060 and RX 9070 cards (the same
chip family). My test machines have no RDNA 4 card; the change still passes there on the RX 6800 XT.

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
| Software | Ubuntu 26.04, kernel 7.0.0-44, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` (peer_vidmem_dmabuf=1, for the Radeon writing); `amdgpu_nv_peer`; Mesa's RADV; PyTorch 2.14.1; ComfyUI 0.48.0 with SeedVR2 `f736211` and [my four patches](https://github.com/Cinderella-Man/patches/tree/main/numz/ComfyUI-SeedVR2_VideoUpscaler); [`tools/amd/park`](../amd.md#park-a-models-weights-on-the-amd-card) |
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
| Software | NVIDIA's closed 580.178.04 with its own `nvidia-drm` (so the data went through system RAM); this repository's library for PyTorch across both vendors, built from `main` as [amd.md step 1](../amd.md#pytorch-and-vllm-step-1) says; PyTorch 2.14.1 (CUDA 13.0) on the RTX 3060, AMD's `rocm/pytorch` 2.15.0 image (ROCm 10.2) on the RX 6800 XT; musubi-tuner `f8a1b03` with [two patches](https://github.com/Cinderella-Man/patches/tree/main/kohya-ss/musubi-tuner) and their `musubi_pair.py`, started by `examples/run-pair.sh` |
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
