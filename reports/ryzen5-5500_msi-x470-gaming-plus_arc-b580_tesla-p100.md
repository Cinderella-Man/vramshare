# Arc B580 + Tesla P100 on the two CPU slots of an MSI X470 GAMING PLUS (works)

**In short:** an Intel Arc card and an NVIDIA card share their video memory in both directions and run one model
together. In llama.cpp, a 27B model too big for either card answers a long chat in 33 s across both, against 60 s on
the better card alone, and VRAMShare makes the two cards' tensor parallel read prompts 2.5 to 2.8 times faster than
through system RAM; a 30B model, 29 s a chat against 43 s. PyTorch trains across both, which stock PyTorch cannot do at
all, and with the work split by the cards' speed 10 % faster than the B580 alone. The NVIDIA card using the Arc
card's memory needs a small module for Intel's driver (`xe_nv_peer`); without it NVIDIA's driver refuses the Arc
card's memory. The other direction needs only VRAMShare's NVIDIA option. In ComfyUI the B580 holds 11 GB of an
image model too big for the P100, with every image the same; on this machine that is up to 14 % faster after a
prompt change and level otherwise, because the P100's own compute sets the pace.

How to set it up: [docs/arc.md](../docs/arc.md).

| | |
|---|---|
| Result | works: memory sharing both ways (with `xe_nv_peer`), llama.cpp across both cards, PyTorch training across both, ComfyUI keeping part of a model in the B580's memory |
| CPU | AMD Ryzen 5 5500 (Zen 3, "Cezanne"; 6 cores / 12 threads, up to 4.27 GHz, 16 MiB L3, AVX2, no AVX-512; PCIe 3.0 only), one socket; microcode `0xa500014` |
| Board | MSI X470 GAMING PLUS (MS-7B79, board revision 2.0), AMD X470 chipset ("400 Series"); BIOS A.M7, 2025-08-28 |
| Memory | 20 GB DDR4-2400 in four mixed sticks (three Crucial `CT4G4DFS8266` 4 GB, one Samsung `M378A1K43BB2-CRC` 8 GB); 19.4 GB visible |
| Cards | **Tesla P100 PCIe 16 GB** (GP100, `10de:15f8`, subsystem `10de:118f`, vBIOS 86.00.4D.00.01), passively cooled, a case fan (`SYS_FAN4`) blows on it; CPU root port `00:01.1`, PCIe 3.0 x8 (the card does x16); memory window (BAR1) 16 GB, the whole card. **Arc B580 12 GB** (BMG-G21, `8086:e20b`, Intel's own card, subsystem `8086:1100`, stepping B0); CPU root port `00:01.2`, PCIe 3.0 x8 to the card's own switch (upstream port `8086:e2ff`, its links inside the card show 2.5 GT/s x1, as Arc cards do); Resizable BAR on: BAR2 16 GB, all 12 GB of memory CPU-visible |
| Switches, splitters, cables | none outside the cards (the B580's own switch: upstream `12:00.0`, GPU behind `13:01.0`, audio behind `13:02.0`); the CPU's 16 lanes split x8 / x8 between the two slots |
| IOMMU | AMD-Vi on; `iommu=pt` set for the tests; each card in its own group (P100 group 10; B580 group 14) |
| Storage | one 750 GB SATA laptop hard disk (Hitachi `HTS54757`); models read from a USB 3.0 stick |
| Software | Ubuntu 26.04.1, kernel 7.0.0-48; NVIDIA 580.196.07 (DKMS) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); B580 on `xe` (DMC 2.6, GuC 70.58.0, HuC 8.2.10), Mesa 26.2.4 (ANV), Level Zero `libze-intel-gpu1` 26.05, oneAPI DPC++ 2026.2; CUDA 12.4 (Ubuntu's) with g++-13; PyTorch 2.14.1+cu126 (P100) and 2.16.0+xpu (B580); llama.cpp `e0c489147` with Cinderella-Man/patches; `xe_nv_peer` loaded for the tests that need it; Secure Boot off |
| Who, when | a reader's machine ([VRAMShare issue 6](https://github.com/Cinderella-Man/vramshare/issues/6)), lent to me; I ran everything over SSH, 2026-12-17/18. The same machine later with the Arc B580 behind the chipset: [its report](ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md). Then a Tesla M40 24GB in the Tesla P100's place: [its report](ryzen5-5500_msi-x470-gaming-plus_tesla-m40-24gb_arc-b580.md); the M40 behind the chipset with the Tesla P100 back: [its report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md) |

## Result

### llama.cpp: a model too big for either card

Qwen3.8-27B (Huihui abliterated, UD-DW-Q4_K_S, 14.5 GiB: more than the B580's 12 GB, a little more than the P100 holds
with its working memory), `llama-bench -p 512,2048 -n 128 -b 2048 -ub 2048 -r 5`, tokens per second. Every row is
the same llama.cpp build (`e0c489147` with the patches of Cinderella-Man/patches, each off unless the row says so);
each single card at its best of two batch setups (`-ub 2048` and llama.cpp's default 512). The CUDA rows include
the fix for the P100's fused RMS norm (below); without it they need `GGML_CUDA_DISABLE_FUSION=1` and are 1-4 % slower.

| | prompt (512) | prompt (2,048) | generation |
|---|---|---|---|
| Arc B580 alone, the rest in system RAM | 214 | **333** | 3.8 |
| Tesla P100 alone on CUDA, the rest in system RAM | 146 | 228 | 14.1 |
| Tesla P100 alone on Vulkan, the rest in system RAM | 155 | 160 | 14.3 |
| both, by layers: B580 on Vulkan, P100 on CUDA (split by free memory) | 215 | 308 | 11.1 |
| both, by layers, two thirds on the B580 (`-ts 2/1`, `-ub 512`) | 297 | **420** | 13.4 |
| both on Vulkan, by tensors, through system RAM (`-ts 3/2`) | 82 | 82 | 18.0 |
| both on Vulkan, by tensors, **VRAMShare one way** (stock Intel driver; `-ts 3/2`) | 199 | 200 | 18.0 |
| both on Vulkan, by tensors, **VRAMShare both ways** (`xe_nv_peer` loaded; `-ts 3/2`) | **207** | **209** | **18.2** |

- **VRAMShare's gain:** the tensor parallel reads prompts 2.5 to 2.8 times faster card to card than through system
  RAM ([vulkan-allreduce-shared-vram](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/vulkan-allreduce-shared-vram),
  `GGML_VK_ALLREDUCE_P2P=1`). Generation is the same either way.
- **Against the better card alone:** generation 18.2 against the P100's 14.3 (+27 %); long prompts are still read
  fastest by the B580 alone (333) or by the layer split with two thirds on the B580 (420), whose generation is lower.
- **`xe_nv_peer` in llama.cpp:** both ways reads prompts 4 % faster than one way (207 / 209 against 199 / 200).
- **A real chat**, `llama-server` (q8_0 context cache, one chat at a time), a 3,704-token prompt and a 200-token
  answer at temperature 0:

  | | reading | answering | whole chat |
  |---|---|---|---|
  | Tesla P100 alone (Vulkan) | 83 t/s | 13.2 t/s | 59.9 s |
  | both by tensors, through system RAM | 77-79 t/s | 15.6-16.3 t/s | 59.7-60.2 s |
  | both by tensors, VRAMShare one way | 184 t/s | 15.9 t/s | 32.7 s |
  | **both by tensors, VRAMShare both ways** | **188 t/s** | **16.5 t/s** | **32.0-32.8 s** |

  The answers were word for word the same in every run of the two cards; perplexity (4 x 512 tokens) 3.5528 through
  system RAM, one way and both ways.
- **Another model too big for either card, Muse-Glimmer-30B** (Q4_K_M, 15.6 GiB; `llama-bench -r 3`,
  `GGML_VK_ALLREDUCE_SPIN_US=2000` on every row):

  | | prompt (512) | prompt (2,048) | generation |
  |---|---|---|---|
  | Arc B580 alone, the rest in system RAM | 217 | **368** | 4.4 |
  | Tesla P100 alone (Vulkan), the rest in system RAM | 149 | 159 | 13.6 |
  | both by tensors, through system RAM | 77 | 77 | 24.0 |
  | **both by tensors, VRAMShare both ways** | **207** | **295** | **24.2** |

  Generation across both cards is 1.8 times the better single card's; VRAMShare reads prompts 2.7 to 3.8 times
  faster than through system RAM.

  In `llama-server` (q8_0 context cache, a 3,397-token text to summarize, a 200-token reply, temperature 0, three
  chats per server, the first one included): **29 s a chat across both cards with VRAMShare**, 55 s across both
  through system RAM, 43 s on the P100 alone, 73 s on the B580 alone. The run's own log shows the path (`-lv 4`:
  "all-reduce writes straight into peer VRAM", no one-way line). Replies: the same with and without VRAMShare;
  from the 157th character on they differ from a single card's, which happens with tensor parallel itself (the
  cards' parts are added in another order), not with VRAMShare.
- **Long documents:** the 27B reading an 8,192-token prompt: 201 tokens/s across both cards with VRAMShare, 81
  through system RAM, 144 on the P100 alone, 311 on the B580 alone (which then generates at 3.8).
- **Qwen4-35B-A3B** (33.6 GiB, more than both cards together), both cards by layers plus system RAM: 128 t/s
  reading, 22.8 t/s generation. One card would need about 24 GB of system RAM for the rest; this machine has 18.
- **A model that fits the faster card** runs fastest on that card: Qwen3-8B on the B580 alone 2,172 / 67.5; both
  cards only cost speed there.
- **A model that fits only the P100**, gpt-oss-20b (MXFP4, 11.3 GiB; `-r 3`, spin 2000 on the pair rows):

  | | prompt (512) | prompt (2,048) | generation |
  |---|---|---|---|
  | Tesla P100 alone (Vulkan) | 501 | 711 | 61.5 |
  | both by tensors, through system RAM (`-ts 1/1`) | 381 | 364 | 75.6 |
  | **both by tensors, VRAMShare both ways** (`-ts 1/1`) | **779** | **970** | **77.4** |

  Here the pair beats the card that holds the model alone: prompts 1.4 to 1.6 times, generation +26 %. Through
  system RAM the pair reads prompts slower than the P100 alone.
- **Two soaks with `xe_nv_peer` loaded, 2 h 22 min, nothing wrong**: the first hour 96 chats on one `llama-server`
  (the 27B by tensors, VRAMShare both ways), 111 runs of the PyTorch library's test suite (1,106 checks on each card
  each time) and 27 training runs; the second, 82 minutes, 128 chats, 152 test suites and 38 training runs. Every
  answer word for word the first round's, every check passed, every training run ended with identical weights on both
  cards. Long prompts read at 184-188 tokens/s all the way through.

### The cards using each other's memory

Copies of 1 GiB, median of 5, every word checked by the other card:

| | reads | writes | one read's wait |
|---|---|---|---|
| the B580 in the P100's memory (stock Intel driver) | 5.18 GB/s | 7.13 GB/s | 2.24 us |
| the B580 in pinned system RAM | 5.30 GB/s | 7.13 GB/s | 1.60 us |
| the P100 in the B580's memory, Vulkan (`xe_nv_peer`) | 5.25 GB/s | 5.30 GB/s | |
| the P100 in the B580's memory, CUDA through VRAMShare (`xe_nv_peer`) | 5.49 GB/s (kernels 4.88) | 5.31 GB/s (kernels 5.31) | 2.28 us |
| the P100 in pinned system RAM | 6.68 GB/s | 6.60 GB/s | 0.91 us |

- **Without `xe_nv_peer`** the P100 cannot use the B580's memory at all: NVIDIA's Vulkan driver reports no memory
  type for the B580's buffer (`0x0`), and VRAMShare's CUDA route gets `Operation not supported`. Intel's `xe` hands
  its video memory only to drivers that say they can take another card's memory, which NVIDIA's closed driver may
  not say. `xe_nv_peer` says it for NVIDIA cards.
- **The B580's switch:** everything that reads through the B580's side stops at about 5.2-5.5 GB/s and waits about
  0.7 us longer than the P100's own slot; the B580's own writes are not slowed (7.1 GB/s).

### PyTorch across both cards

- **Stock PyTorch cannot run this job.** PyTorch's XPU build has no NCCL, and gloo has no XPU support: DDP through
  gloo stops at once with "No backend type associated with device type xpu" (torch 2.16).
- **VRAMShare's library, Intel build**, the P100 on PyTorch 2.14.1 (CUDA 12.6) and the B580 on PyTorch 2.16.0 (XPU)
  in one job: the test suite **1,106 of 1,106 checks right on both cards** in every lane mode, results bit-identical;
  DDP training with **identical parameters on both cards** after every run.

  | all-reduce (rank 0) | 4 B | 64 KiB | 1 MiB | 4 MiB | 256 MiB |
  |---|---|---|---|---|---|
  | through system RAM | 19.7 us | 40.9 us | 2.59 GB/s | 2.66 GB/s | 3.76 GB/s |
  | the B580 writes into the P100 | 18.7 us | 36.4 us | 2.59 GB/s | 2.66 GB/s | 3.80 GB/s |
  | both lanes in the P100 (`XCCL_N2A=vram`) | 17.4 us | 34.9 us | 2.46 GB/s | 2.54 GB/s | 2.93 GB/s |
  | **each lane in the receiving card** (`vram2`, `xe_nv_peer`) | **17.6 us** | **32.7 us** | **3.15 GB/s** | **3.21 GB/s** | 3.47 GB/s |

  Send / receive of 1 MiB: 2.77, 3.29, 3.86 and 3.39 GB/s in the same order.
- **A language model, GPT 125M** (`tools/nccl-bench/train_gpt.py`: fp16 autocast, AdamW, 16 sequences of 1,024 tokens
  a card per step): the B580 alone trains 46,463 tokens/s, the P100 alone 8,437. Both together, with the same work
  per card, 15,800-16,000 tokens/s in every lane mode: the pair runs at the P100's pace (the B580 has matrix engines
  for fp16, the P100 none), so for this model the B580 alone is best. With plain SGD the two cards' weights stay
  bit-identical; with AdamW they end within 6e-8 of each other (one rounding step), because each card does the
  optimizer's arithmetic its own way: the exchange between them is exact.
- **The work split by the cards' speed** (`train_gpt.py --accum-ranks P100,B580`: each card its own number of
  micro-batches of 4 x 1,024 tokens per optimizer step, the losses weighted so the step equals one over all of them;
  AdamW, 20 timed steps), against the B580 alone with the same batch (the same optimizer steps on the same tokens):

  | batch (tokens a step) | B580 alone | P100 + B580 split | both |
  |---|---|---|---|
  | 106,496 | 50,235 tokens/s | 4 : 22 | 49,562 (-1 %) |
  | 159,744 | 50,632 | 6 : 33 | 52,660 (+4 %) |
  | 172,032 | 50,618 | 6 : 36 | 52,701 (+4 %); through system RAM 52,690 |
  | **344,064** | **51,060** | **12 : 72** | **56,152 (+10 %)** |

  An even split runs at the P100's pace (16,659 tokens/s at 13 : 13). Each step costs about 0.3 s of exchanging the
  421 MiB of gradients and waiting, so the pair pulls ahead with larger batches; if the P100 added all of its 8,400
  tokens/s the pair would reach about 59,500. The lane makes no difference here (VRAMShare's or system RAM): the gain
  is that the job runs at all. Weights equal or up to 1.2e-07 apart (the optimizer's rounding, as above).
- **Training speed** (a 42 M-parameter MLP, fp32, 8,192 rows an optimizer step: `train_check.py --accum 4`): B580
  alone 52,886 rows/s, P100 alone 30,535; both, rows split by speed (768 / 1,280), 42,000-55,000 rows/s by the two
  ranks' timers in every lane mode: every step sends 168 MB of gradients over PCIe 3.0 x8, which costs what the P100
  adds on this small model.
- **FSDP2 trains across the two vendors too** (PyTorch's `fully_shard`, `train_check.py` at its defaults: the same
  42 M-parameter MLP, fp32, 168 MB of gradients after every step; rank 0's median step, three runs a lane): the
  gathered parameters identical on both cards in every run, the losses equal to DDP's to the last digit. It needed
  fixes to VRAMShare's PyTorch group (its name, the five collectives PyTorch 2.14 and 2.16 call by new names, gather
  and scatter, and closing the group before the runtimes go). PyTorch's own collective checks over the group: 464 of
  464 right on both cards.

  | step | through system RAM | the B580 writes into the P100 | each lane in the receiving card (`vram2`) |
  |---|---|---|---|
  | DDP | 52.8 ms | 52.9 ms | 55.8 ms |
  | FSDP2 | **71.1 ms** | 73.9 ms | 84.0 ms |

  On this machine card to card is no faster than system RAM for training: both cards are at x8, where the CPU's way
  to RAM is as fast as the way between the cards. The gain is that the job runs at all.

### ComfyUI: a model too big for the P100, the rest in the B580's memory

Chroma1-HD (a Flux-based image model; its file is 17.8 GB of bf16 weights, more than the P100's 16 GB) in ComfyUI
v0.49.0 on the P100: 768x768, 12 steps, cfg 4 with a negative prompt, euler. With
[ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) and VRAMShare's park library, the B580
holds what ComfyUI would otherwise keep in system RAM: **11.3 GB of the model** (the B580's own count of the ComfyUI
process's video memory), with `xe_nv_peer` loaded. **Every image was pixel for pixel the same** as ComfyUI's alone
(6 compared).

| Seconds per image | ComfyUI alone | With the B580 |
|---|---|---|
| The first image after ComfyUI starts (nothing in the page cache) | 430-437 | 442-533 |
| The same prompt again | 159.8 | **153.9** (4 % faster) |
| A new prompt: the next image | 239.4 (7.7 GB read from the disk) | **205.9** (4.5 GB; 14 % faster) |
| A new prompt: the image after | 152.2 (nothing read) | 154.8 (0.1 GB; level) |

- **ComfyUI's defaults do not run this model on this machine, with or without the B580**: the kernel killed ComfyUI
  for lack of memory while it loaded. With the model file on a hard disk, ComfyUI keeps the whole model in RAM
  (17 GB, plus the text encoder's 4.5 GB, against 18 GB). ComfyUI's own `--fast-disk` (read the model from its file,
  no copy in RAM) makes it run; every row above uses it, on both sides.
- **Why the B580 adds so little here:** the P100 computes a step in 12.4 s either way (it has no bf16, so ComfyUI
  computes in fp32), which hides the copies, and once the model is loaded the 18 GB of RAM keeps what the P100 cannot
  hold in the page cache. The B580 saves reads from the hard disk after a prompt change, when the text encoder pushes
  part of the model off the P100.
- **Two fixes were needed:** the park library took only AMD cards, and the package read the other card's free memory
  from amdgpu's counters, so an Intel card looked full after its first gigabyte.

## On the way

- **The B580 does not see memory change under a running kernel with ordinary loads.** Its kernels waiting for flags
  the P100 or the CPU wrote never saw them with an atomic acquire load, a volatile load, an atomic read-modify-write or
  a fenced load (host memory, 2,000,000 tries). Intel's uncached read hint (`sycl_ext_intel_cache_controls`) does, at
  about 1.7 us a load. For the B580's own memory written by the P100, the uncached hint and a system-scope atomic load
  see the write within 20-30 us; a volatile load and the streaming hint never (a test of every allocation flag and
  read method, 72 combinations). The bridge's Intel build reads all such memory with the uncached hint.
- **A loop of nothing but that load needs a fence.** The uncached load is not volatile, so a loop that only reads it
  may be compiled into one read: the bridge's own start-up check of the `vram2` lane ran 2^31 loads without seeing the
  P100's write, which first looked like the card's caches. With a fence after each load (as the bridge's transfer
  loops do) the check passes every time.
- **The B580's block barrier did not order its writes for the other card.** With 256 work-items a block, a slot's
  ready flag could reach the P100 before the other work-items' data. SYCL's barrier fences at work-group scope by
  default; fencing at system scope before the flag fixed it. Found because DDP's parameters drifted (5.9e-05) while
  the test suite's sizes had passed. Not PCIe relaxed ordering.
- **llama.cpp's Vulkan backend on the Tesla P100: prompts at 40 tokens per second.** NVIDIA's driver reports the
  packed 8-bit dot product as hardware-accelerated on GP100, which has no such instruction, so llama.cpp's integer-dot
  shaders run emulated. `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` gives 504, but for every card in the process (the
  B580's generation drops 19 %); [vulkan-gp100-no-intdot](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/vulkan-gp100-no-intdot)
  takes the P100 alone off that path.
- **llama.cpp's CUDA backend on the Tesla P100 aborts on Qwen3.8-27B**: "too many resources requested for launch" in
  the fused RMS norm, also on llama.cpp master of 12-17. One variant of that kernel compiles to 72 registers a thread
  for the P100, and 1,024 threads a block allow 64. `__launch_bounds__` on the kernel brings it to 64 and the model
  runs, 1-4 % faster than with `GGML_CUDA_DISABLE_FUSION=1`, the way around it until then. Qwen3-8B was never
  affected. Already reported for the GTX 10 cards ([llama.cpp #34949](https://github.com/ggml-org/llama.cpp/issues/34949)),
  with the same fix in an approved pull request ([#34667](https://github.com/ggml-org/llama.cpp/pull/34667)).
- **llama.cpp master does not build with Ubuntu's CUDA 12.4 and g++-13** (`internal-ops.cu` includes `<immintrin.h>`,
  which nvcc 12.4 cannot parse with gcc 13's AMX header); `-DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED` gets past
  it. Already reported ([llama.cpp #34981](https://github.com/ggml-org/llama.cpp/issues/34981)), fix in
  [#34991](https://github.com/ggml-org/llama.cpp/pull/34991).
- **The tensor split with two thirds on the B580 (`-ts 2/1`) at 2,048-token batches ran the B580 out of memory**
  (`device lost on Vulkan0`, through system RAM as well as with VRAMShare); `-ts 3/2` runs.

## Not tested

vLLM and Strata (no Pascal support), an Intel Core CPU, an Arc A-series card, `xe_nv_peer` loaded for days.

## Temperatures and cooling

The owner: "if p100 gets too hot, set sys_fan 4 to a higher speed". Idle at the start: P100 35 °C, B580 34-38 °C,
CPU 31 °C. The board's fan chip is a Nuvoton NCT6795D (`nct6775` driver); `SYS_FAN4`, the case fan for the P100, is
fan6 / pwm6 (1,610 rpm at the board's 58 %, 3,161 rpm at full). The board drives it from its own sensor, not from
the P100. A guard watched the P100 every 2 s during every run: at 70 °C it set `SYS_FAN4` to full (it did once,
after a long CUDA run: the P100 came back from 70 to 58 °C at 176 W), at 78 °C it would have stopped the job (never
needed). The B580's package peaked at 78 °C on its own short runs.

## Dead man switch (the owner could not reach the power button)

After a kernel panic, an oops, a CPU lockup or a task stuck for 5 minutes the machine reboots by itself 10 s later
(`/etc/sysctl.d/90-vramshare-deadman.conf`); a hang the kernel cannot report is caught by the chipset's watchdog
(AMD's SP5100 TCO timer, driver `sp5100_tco`), which systemd feeds every 30 s with a 60 s timeout
(`/etc/systemd/system.conf.d/90-vramshare-deadman.conf`). Ubuntu's default was to hang after a panic
(`kernel.panic = 0`) with no hardware watchdog running. It never had to act.
