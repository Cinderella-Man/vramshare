# Tesla P100 on the CPU + Arc B580 behind the X470 chipset, MSI X470 GAMING PLUS (works, slow card to card)

**In short:** with the Arc card behind this board's chipset, the two cards still share their video memory in both
directions, every word right, and run one model together, but card to card is slow: the chipset's slot is PCIe 2.0
x4, and the P100 reads the B580's memory at 0.6 GB/s (5.3 in the CPU slots). In llama.cpp a 27B model split by
tensors across both cards reads prompts at 42 tokens per second with VRAMShare and 40 through system RAM, a fifth of
what the same pair did in the CPU slots; split by layers it is as fast as before (305 / 423). For a chat the P100 alone
is now the best choice (41.5 s against 103 s across both). Training split by the cards' speed still gains 3-4 % over
the B580 alone with a large batch; the lane makes no difference. On this board, put both cards in the CPU slots.

How to set it up: [docs/arc.md](../docs/arc.md).

| | |
|---|---|
| Result | works, slow card to card: memory sharing both ways (with `xe_nv_peer`), llama.cpp across both cards, PyTorch training across both; the chipset slot (PCIe 2.0 x4) caps card to card near 1.6 GB/s and the P100's reads of the B580 at 0.6 |
| CPU | AMD Ryzen 5 5500 (Zen 3, "Cezanne"; 6 cores / 12 threads, up to 4.27 GHz, 16 MiB L3, AVX2, no AVX-512; **PCIe 3.0 only**), one socket; microcode `0xa500014` |
| Board | MSI X470 GAMING PLUS (MS-7B79, board revision 2.0), AMD X470 chipset ("400 Series"); BIOS A.M7, 2025-08-28 |
| Memory | 20 GB DDR4-2400 in four mixed sticks (three Crucial `CT4G4DFS8266` 4 GB, one Samsung `M378A1K43BB2-CRC` 8 GB); 19.4 GB visible |
| Cards | **Tesla P100 PCIe 16 GB** (GP100, `10de:15f8`, subsystem `10de:118f`, vBIOS 86.00.4D.00.01), passively cooled, a case fan (`SYS_FAN4`) blows on it; CPU root port `00:01.1`, **PCIe 3.0 x16** now that it is alone on the CPU's lanes (x8 beside the B580 before); memory window (BAR1) 16 GB, the whole card. **Arc B580 12 GB** (BMG-G21, `8086:e20b`, Intel's own card, subsystem `8086:1100`, stepping B0) **in the long slot wired to the X470 chipset**: the card's own switch (upstream port `25:00.0`, `8086:e2ff`, capable of 16 GT/s x8) trains at **5 GT/s x4 (PCIe 2.0 x4, about 2 GB/s)** to the chipset's port `20:04.0` (5 GT/s x4 at most); the chipset reaches the CPU over PCIe 3.0 x4 (`16:00.2` to root port `00:02.1`), shared with the chipset's network, SATA and USB. The links inside the card read 2.5 GT/s x1, as on Arc cards. Resizable BAR on: BAR2 16 GB, all 12 GB of memory CPU-visible |
| Switches, splitters, cables | none outside the cards (the B580's own switch: upstream `25:00.0`, GPU behind `26:01.0`, audio behind `26:02.0`); between the cards: the CPU's root complex, the chipset's uplink and the chipset |
| IOMMU | AMD-Vi on; `iommu=pt`; each card in its own group (P100 group 9; B580 group 10) |
| Storage | one 750 GB SATA laptop hard disk (Hitachi `HTS54757`); models read from a USB 3.0 stick |
| Software | as in the CPU-slot report: Ubuntu 26.04.1, kernel 7.0.0-48; NVIDIA 580.196.07 (DKMS) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); B580 on `xe`, Mesa 26.2.4 (ANV), Level Zero `libze-intel-gpu1` 26.05, oneAPI DPC++ 2026.2; CUDA 12.4 with g++-13; PyTorch 2.14.1+cu126 (P100) and 2.16.0+xpu (B580); llama.cpp `e0c489147` with Cinderella-Man/patches (the GP100 integer-dot fix and the CUDA launch-bounds fix applied); **`xe_nv_peer` loaded for every run** but the B580's copy test (which does not need it); Secure Boot off |
| Who, when | a reader's machine ([VRAMShare issue 6](https://github.com/Cinderella-Man/vramshare/issues/6)), lent to me; the owner moved the card, I ran everything over SSH, 2026-12-18. The same machine with both cards in the CPU slots: [its report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100.md). Then a Tesla M40 24GB with the Arc B580 in the CPU slots: [its report](ryzen5-5500_msi-x470-gaming-plus_tesla-m40-24gb_arc-b580.md); the M40 behind the chipset with the Tesla P100 back: [its report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md) |

## Result

### The cards using each other's memory

Copies of 1 GiB, median of 5, every word checked by the other card; the CPU-slot report's numbers beside them.

| | reads | writes | one read's wait | CPU slots (reads / writes / wait) |
|---|---|---|---|---|
| the P100 in the B580's memory, Vulkan (`xe_nv_peer`) | 0.57 GB/s | 1.66 GB/s | | 5.25 / 5.30 |
| the P100 in the B580's memory, CUDA through VRAMShare (`xe_nv_peer`), copy engine | 0.59 GB/s | 1.66 GB/s | 2.91 us | 5.49 / 5.31 / 2.28 us |
| the same, the P100's kernels | 0.60 GB/s | 1.66 GB/s | | 4.88 / 5.31 |
| the P100 in pinned system RAM | 13.39 GB/s | 13.18 GB/s | 0.90 us | 6.68 / 6.60 / 0.91 us (at x8) |
| the P100 in pageable system RAM | 10.49 GB/s | 9.88 GB/s | | 6.60 / 6.53 |
| the B580 in the P100's memory (stock Intel driver) | 1.57 GB/s | 1.57 GB/s | 3.02 us | 5.18 / 7.13 / 2.24 us |
| the B580 in pinned system RAM | 1.59 GB/s | 1.57 GB/s | 2.31 us | 5.30 / 7.13 / 1.60 us |
| the B580 in pageable system RAM | 1.49 GB/s | 1.48 GB/s | | 4.35 / 5.52 |

- **Everything the B580 moves stops near 1.6 GB/s**: the chipset's slot is PCIe 2.0 x4. For the B580 the P100's
  memory is as fast as pinned system RAM, as in the CPU slots; its gain is space (16 GB beside 18 GB of RAM).
- **The P100 reading the B580's memory falls to 0.6 GB/s**, a third of what the link carries the other way (1.66):
  reads from one card to another through this chipset are slow. Writes are not.
- **The P100 alone on the CPU's lanes now runs at x16**, so its copies to and from system RAM doubled (13.4 GB/s).

### llama.cpp: Qwen3.8-27B, too big for either card

The same model, build and command lines as the CPU-slot report (`llama-bench -p 512,2048 -n 128 -b 2048 -ub 2048
-r 5`, tokens per second; the two-card tensor rows at `-ts 3/2`; one card with the rest in system RAM fitted with a
1 GiB margin, at its better batch setup).

| | prompt (512) | prompt (2,048) | generation | CPU slots |
|---|---|---|---|---|
| Arc B580 alone, the rest in system RAM | 94 | **175** | 3.7 | 214 / 333 / 3.8 |
| Tesla P100 alone on Vulkan, the rest in system RAM | 155 | 162 | 14.3 | 155 / 160 / 14.3 |
| both, by layers, two thirds on the B580 (`-ts 2/1`, `-ub 512`) | **305** | **423** | 12.7 | 297 / 420 / 13.4 |
| both on Vulkan, by tensors, through system RAM | 40 | 40 | 16.7 | 82 / 82 / 18.0 |
| both on Vulkan, by tensors, **VRAMShare both ways** (`xe_nv_peer`) | 42 | 42 | **17.5** | 207 / 209 / 18.2 |

- **VRAMShare's gain behind the chipset:** 5 % on prompts and generation over system RAM (2.5x in the CPU slots).
  The run's own log (`-v`) shows the path: "all-reduce writes straight into peer VRAM (dma-buf P2P)", a 40 MiB receive
  buffer in each card's memory, no one-way line: each card writes into the other's memory.
- **By tensors loses its point here:** every one of the model's all-reduces crosses the chipset. By layers only the
  activations between the two halves cross, and it reads prompts as fast as in the CPU slots.
- **The B580 alone got slower** (175 against 333 at 2,048 tokens): the part of the model in system RAM now comes over
  the chipset. The P100 alone did not change (it holds nearly all of the model).
- **A real chat**, `llama-server` (q8_0 context cache, one chat at a time), the same 3,704-token prompt and 200-token
  answer at temperature 0 as the CPU-slot report:

  | | reading | answering | whole chat | CPU slots |
  |---|---|---|---|---|
  | **Tesla P100 alone (Vulkan)** | **141 t/s** | 13.2 t/s | **41.5 s** | 59.9 s (at x8, 83 t/s) |
  | both by tensors, through system RAM | 39 t/s | 15.7 t/s | 107.8 s | 59.7-60.2 s |
  | both by tensors, VRAMShare both ways | 41 t/s | 15.6 t/s | 102.9 s | 32.0-32.8 s |

  The short answers were word for word the same with and without VRAMShare. The P100 alone reads the prompt faster
  than in the CPU slots because its part in system RAM now comes over 16 lanes instead of 8.

### PyTorch training split by the cards' speed

GPT 125M (`train_gpt.py --accum-ranks P100,B580`, AdamW, 4 x 1,024 tokens a micro-batch, 20 timed steps), against
the B580 alone with the same batch, VRAMShare's library (Intel build) with `xe_nv_peer`:

| batch (tokens a step) | B580 alone | split | VRAMShare's lane (`vram2`) | through system RAM | CPU slots (alone / `vram2` / RAM) |
|---|---|---|---|---|---|
| 172,032 | 50,497 tokens/s | 6 : 36 | 47,025 (-7 %) | 47,520 (-6 %) | 50,618 / 52,701 (+4 %) / 52,690 |
| 344,064 | 50,931 | 12 : 72 | 52,662 (+3 %) | **52,983 (+4 %)** | 51,060 / 56,152 (+10 %) / not run |

- Behind the chipset each step's exchange of 421 MiB of gradients costs more, so only the larger batch still beats
  the B580 alone. The lane makes no difference (system RAM a hair ahead). Weights identical or within 1.2e-07 (the
  optimizer's rounding on two vendors, as in the CPU-slot report).

## On the way

- Intel's `setvars.sh` stops a script that runs with bash's `set -u`; the B580's copy test ran on its own.

## Not tested

ComfyUI (the CPU-slot report has it), the test suites and soaks, FSDP2, vLLM, Strata, the P100 behind the chipset
instead of the B580.

## Temperatures and cooling

The heat guard of the CPU-slot report again (from 13:17 to 14:20: SYS_FAN4 to full at 70 °C, jobs stopped at 78 °C).
Idle at the start: P100 33 °C, B580 34 °C. The P100 reached 70 °C once, in its own long llama.cpp run (13:43), and
the guard set SYS_FAN4 to full; it stayed in the 40s and 50s after that. The B580's package peaked at 63 °C. No job was
stopped; no PCIe errors (AER) and no GPU errors in the kernel log.
