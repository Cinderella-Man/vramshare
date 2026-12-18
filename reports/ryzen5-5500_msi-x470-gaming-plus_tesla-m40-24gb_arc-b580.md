# Tesla M40 24GB + Arc B580, both on the CPU, MSI X470 GAMING PLUS (works)

**In short:** a Tesla M40 24GB (Maxwell, 2015) and an Arc B580 (Battlemage, 2024) share their video memory in both
directions through VRAMShare, every word right, at the speeds a Tesla P100 got in the same slot: 5.3-5.6 GB/s. For a
27B model the M40 is best on CUDA: alone it answered a 3,700-token chat in 74 s, faster than both cards together
(87 s). Both cards together help in a llama.cpp build with both backends, the M40 on CUDA and the B580 on Vulkan, split
by layers: 35 % faster prompts than the M40 alone at the same power limit. VRAMShare's tensor split gains only 2-5 %
here: the M40's own computing sets the pace, not the exchange. For training use the B580 alone: Maxwell has no fast
fp16 and holds it back. Two catches: an idle M40 drops its PCIe link and the B580's copies do not wake it (1.5-1.8 GB/s
then), and with one fan the M40 needs a 180 W power limit for long CUDA work.

How to set it up: [docs/arc.md](../docs/arc.md).

| | |
|---|---|
| Result | works: memory sharing both ways (with `xe_nv_peer`), every word right; llama.cpp across both (both on Vulkan, or the M40 on CUDA + the B580 on Vulkan); PyTorch training across both (slower than the B580 alone); for a model it holds, the M40 alone on CUDA is the best choice |
| CPU | AMD Ryzen 5 5500 (Zen 3, "Cezanne"; 6 cores / 12 threads, up to 4.27 GHz, 16 MiB L3, AVX2, no AVX-512; **PCIe 3.0 only**), one socket; microcode `0xa500014` |
| Board | MSI X470 GAMING PLUS (MS-7B79, board revision 2.0), AMD X470 chipset ("400 Series"); BIOS A.M7, 2025-08-28 |
| Memory | 20 GB DDR4-2400 in four mixed sticks (three Crucial `CT4G4DFS8266` 4 GB, one Samsung `M378A1K43BB2-CRC` 8 GB); 19.4 GB visible |
| Cards | **Tesla M40 24GB** (GM200GL, Maxwell, compute capability 5.2, `10de:17fd`, subsystem `10de:1173`, vBIOS 84.00.56.00.03; 3,072 CUDA cores, 288 GB/s, 250 W, power limit 180-250 W; slows down at 89 °C, shuts down at 92 °C), passively cooled, a fan of the owner's on it that is not PWM and always runs at full (not on any board header); in the P100's slot, CPU root port `00:01.2`, **PCIe 3.0 x8** (the card is x16-capable; the CPU's lanes are split x8/x8 with two cards); idle it sits at P8 with its link at 2.5 GT/s; memory window (BAR1) **32 GB**. **Arc B580 12 GB** (BMG-G21, `8086:e20b`, Intel's own card, subsystem `8086:1100`, stepping B0) back in its CPU slot: the card's own switch (upstream `10:00.0`, capable of 16 GT/s x8) at **8 GT/s x8** to CPU root port `00:01.1`; the links inside the card read 2.5 GT/s x1, as on Arc cards. Resizable BAR on: BAR2 16 GB, all 12 GB CPU-visible |
| Switches, splitters, cables | none outside the cards (the B580's own switch: upstream `10:00.0`, GPU behind `11:01.0`); between the cards: the CPU's root complex |
| IOMMU | AMD-Vi on; `iommu=pt`; each card in its own group (M40 group 15; B580 group 13) |
| Storage | one 750 GB SATA laptop hard disk (Hitachi `HTS54757`); models read from a USB 3.0 stick |
| Software | as in the CPU-slot report: Ubuntu 26.04.1, kernel 7.0.0-48; NVIDIA 580.196.07 (DKMS; 580 is the last branch for Maxwell) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); B580 on `xe`, Mesa 26.2.4 (ANV), Level Zero `libze-intel-gpu1` 26.05, oneAPI DPC++ 2026.2; CUDA 12.4 with g++-13 (sm_52 builds); PyTorch 2.14.1+cu126 (its sm_50 code runs the M40) and 2.16.0+xpu (B580); llama.cpp `e0c489147` with Cinderella-Man/patches (as before; built again CUDA-only for sm_52); **`xe_nv_peer` loaded for every run**; Secure Boot off |
| Who, when | a reader's machine ([VRAMShare issue 6](https://github.com/Cinderella-Man/vramshare/issues/6)), lent to me; the owner swapped the cards, I ran everything over SSH, 2026-12-18. The same machine's other reports: the Arc B580 with the Tesla P100 in the CPU slots ([report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100.md)), the Arc B580 behind the chipset ([report](ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md)), the Tesla M40 behind the chipset with the Tesla P100 back ([report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md)) |

## Result

### The cards using each other's memory

Copies of 1 GiB, median of 5, every word checked by the other card; the P100's numbers from the CPU-slot report
beside them.

| | reads | writes | one read's wait | the P100 in this slot (reads / writes / wait) |
|---|---|---|---|---|
| the M40 in the B580's memory, Vulkan (`xe_nv_peer`) | 5.26 GB/s | 5.31 GB/s | | 5.25 / 5.30 |
| the M40 in the B580's memory, CUDA through VRAMShare (`xe_nv_peer`), copy engine | 5.59 GB/s | 5.31 GB/s | 2.30 us | 5.49 / 5.31 / 2.28 us |
| the same, the M40's kernels | 4.86 GB/s | 5.31 GB/s | | 4.88 / 5.31 |
| the M40 in pinned system RAM | 6.68 GB/s | 6.60 GB/s | 0.94 us | 6.68 / 6.60 / 0.91 us |
| the B580 in the M40's memory, the M40 busy | 4.88 GB/s (kernels 4.81) | 7.12 GB/s | 2.20 us | 5.18 / 7.13 / 2.24 us |
| the B580 in the M40's memory, the M40 idle (P8, link 2.5 GT/s) | **1.50 GB/s** (kernels 1.49) | **1.82 GB/s** | 2.81 us | the P100 kept its link up when idle |
| the B580 in pinned system RAM | 5.64 GB/s | 7.12 GB/s | 1.60 us | 5.30 / 7.13 / 1.60 us |

- "The M40 busy": one thread block spinning on it (`keepalive`, 64 W), which puts it at P0 with its link at 8 GT/s.
  `nvidia-smi -lgc` was accepted but left it at P8. In a job split across both cards the M40 is working anyway; as
  plain storage for the B580 it needs waking.
- The M40 reports `integerDotProduct4x8BitPackedSignedAccelerated = false`, so llama.cpp's Vulkan backend does not
  take the integer path the P100 needed a fix for.

### llama.cpp: Qwen3.8-27B (14.5 GiB, fits the M40 alone now)

The same model, build and command lines as the CPU-slot report (`llama-bench -p 512,2048 -n 128 -b 2048 -ub 2048
-r 5`, tokens per second; one card alone with `-fitt 1024`), `xe_nv_peer` loaded; the P100's rows beside them.

| | prompt (512) | prompt (2,048) | generation | with the P100 in this slot |
|---|---|---|---|---|
| Tesla M40 alone on Vulkan | 23 | 25 | 9.2 | 155 / 160 / 14.3 (the rest in RAM) |
| Tesla M40 alone on CUDA (250 W; at 180 W: 66 / 70 / 8.1) | **77** | **87** | 8.1 at 180 W | 146 / 228 / 14.1 (the rest in RAM) |
| **both, by layers: the M40 on CUDA, the B580 on Vulkan** (split by free memory; 180 W) | **89** | **94** | **9.2** | 215 / 308 / 11.1 |
| both on Vulkan, by layers, two thirds on the M40 (`-ts 1/2`, `-ub 512`) | 35 | 36 | 9.5 | |
| both, by layers, two thirds on the B580 (`-ts 2/1`, `-ub 512`) | 69 | 74 | 8.4 | 297 / 420 / 13.4 |
| both on Vulkan, by tensors, through system RAM (`-ts 3/2`) | 51 | 55 | **15.7** | 82 / 82 / 18.0 |
| both on Vulkan, by tensors, **VRAMShare both ways** (`-ts 3/2`) | 52 | **58** | **15.6** | 207 / 209 / 18.2 |
| both by tensors, even split, through system RAM | 44 | 47 | 14.6 | |
| both by tensors, even split, VRAMShare both ways | 44 | 48 | 14.3 | |

- **VRAMShare's gain with the M40: 2-5 %** on prompts at `-ts 3/2`, nothing at the even split (2.5 to 2.8 times with
  the P100). The run's log shows the path ("all-reduce writes straight into peer VRAM (dma-buf P2P)", a 40 MiB receive
  buffer in each card, no one-way line): each card writes into the other's memory as before. The pair reads prompts
  at a quarter of the P100 pair's speed either way, so the M40's own compute sets the pace, not the exchange.
- **The pair that helps an M40 owner: the M40 on CUDA and the B580 on Vulkan, split by layers** (a llama.cpp build
  with both backends). Against the M40 alone on CUDA at the same 180 W limit it reads prompts 35 % faster and generates
  14 % faster; against the M40 alone at its full 250 W, 16 / 8 % faster on prompts. This split does not use VRAMShare:
  only the activations between the two halves cross, through system RAM.
- **llama.cpp's Vulkan backend is slow on Maxwell** (23 against 77 tokens/s on CUDA for the same card): the M40 reports
  no fp16, no integer dot product and no matrix cores to Vulkan. For a model it holds, run the M40 on CUDA.
- **A chat**, `llama-server` (q8_0 context cache, one chat at a time), the same 3,704-token prompt and 200-token answer
  at temperature 0 as the CPU-slot report:

  | | reading | answering | whole chat |
  |---|---|---|---|
  | Tesla M40 alone (Vulkan) | 22.8 t/s | 8.2 t/s | 186.7 s |
  | **Tesla M40 alone (CUDA, 250 W)** | **72.6 t/s** | 8.9 t/s | **73.6 s** |
  | both by tensors, even split, through system RAM | 42.8 t/s | 13.4 t/s | 101.5 s |
  | both by tensors, even split, VRAMShare both ways | 37.7 t/s | 13.3 t/s | 113.3 s |
  | both by tensors, `-ts 3/2`, through system RAM | 48.3 t/s | 14.4 t/s | 90.7 s |
  | both by tensors, `-ts 3/2`, VRAMShare both ways | 50.6 t/s | **14.4 t/s** | 87.2 s |

  The answers were word for word the same with and without VRAMShare, at both splits. **For this model the M40 alone
  on CUDA is the best choice:** it reads the prompt 1.4 times as fast as the pair and finishes the chat first, while
  the pair answers 1.6 times as fast (14.4 against 8.9 tokens/s). At `-ts 3/2` VRAMShare beats system RAM by 4 %. At
  the even split (`-sm tensor` without
  `--tensor-split`) VRAMShare was slower than system RAM, as on an RTX 3060 + RTX 3090 with CUDA P2P (the P2P
  guide's report): give `--tensor-split`.
- **Qwen4-35B-A3B** (33.6 GiB, more than the M40 holds), `-p 512 -n 128 -r 3`: both cards by layers (`-fitt 1024`,
  a little of the model in system RAM) **70 / 22.0**; the M40 alone with the rest in system RAM: on Vulkan 53 / 22.3,
  on CUDA (180 W) **99** / 19.4; the M40 on CUDA + the B580 on Vulkan by layers (180 W) **106 / 19.9**. In every
  placement, by llama.cpp's fit or by hand (`-ncmoe`, without memory mapping), 13.4 GB of the model stayed in system
  RAM and the cards held 16-17 GB of their 33.7 free, so the B580 adds only 5-8 % here. The P100 pair with system RAM
  gave 128 / 22.8.

### PyTorch across both cards

GPT 125M (`train_gpt.py`: fp16 autocast with a GradScaler on both cards, AdamW, 4 x 1,024 tokens a micro-batch),
VRAMShare's library (Intel build; its CUDA side built for the M40's sm_52), `xe_nv_peer` loaded; the work split by the
cards' measured speed (`--accum-ranks`), against the B580 alone with the same batch:

| batch (tokens a step) | B580 alone | M40 alone | M40 + B580 split | VRAMShare's lane (`vram2`) | through system RAM |
|---|---|---|---|---|---|
| 172,032 | **50,618 tokens/s** | 1,480 | 1 : 41 | 32,955 (-35 %) | 32,958 |
| 344,064 | **51,081** | | 2 : 82 | 40,653 (-20 %) | 40,676 |

- **The M40 slows training down.** Maxwell has no fast fp16: the M40 alone trains 1,480 tokens/s (the P100 8,437, the
  B580 50,618), so even one micro-batch of 42 on it holds the B580 back. Train on the B580 alone. The lane makes no
  difference. Weights identical or within 1.2e-07 (AdamW's rounding on two vendors, as in the other reports).
- **PyTorch's own NCCL fails on the M40**: PyTorch 2.14.1's NCCL 2.29.3 stops even a one-card DDP job at the start
  ("Cuda failure 'operation not supported'"): the M40 has no CUDA memory pools, which NCCL 2.23 to 2.31 set up when
  they start, and NVIDIA's NCCL builds carry no Maxwell code. The M40-alone row ran through gloo; VRAMShare's library
  runs on it. **NCCL 2.32.7 built for the M40 works:** later the same day, with the M40 behind the chipset, an M40 +
  Tesla P100 all-reduce came out right and a DDP job across both left the weights identical
  ([the report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md#pytorch-nccl-built-for-the-m40); how:
  [troubleshooting](../docs/troubleshooting.md#a-maxwell-card-tesla-m40-pytorchs-nccl-stops-at-the-start)).

## Temperatures and cooling

The owner's fan on the M40 always runs at full; a heat guard watched the M40's temperature every 2 s and stopped the
jobs at 85 °C (the card slows down at 89 °C). The copy tests: at most 37 °C, 65 W. llama.cpp on Vulkan draws
105-175 W and stayed at 49-62 °C. **On CUDA the M40 draws its full 238-244 W and went from 70 to 85 °C in four
minutes**: the guard stopped that run after its prompt rows. From then on the M40 ran at a 180 W power limit (its
lowest; `nvidia-smi -pl 180`) for every CUDA job except one short chat at 250 W. With this cooling, cap a Tesla M40
before long CUDA work, or give it more air than one fan.

## Not tested

ComfyUI, vLLM, Strata, the test suites and soaks, FSDP2 with the M40. The M40 behind the chipset: [its own
report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md).
