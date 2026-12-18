# Tesla M40 24GB behind the X470 chipset + Tesla P100 + Arc B580, MSI X470 GAMING PLUS (works, slow card to card)

**In short:** with a Tesla M40 behind this board's chipset and a Tesla P100 and an Arc B580 on the CPU's lanes, all
three cards share their video memory through VRAMShare, every word right, the two Teslas included: NVIDIA's driver
will not pair those two for CUDA P2P on this board. But the chipset's slot is PCIe 2.0 x4, so the M40 reaches the other
cards' memory at 1.4-1.6 GB/s, no faster than system RAM through that slot (5.3-5.6 GB/s in a CPU slot). The other
cards write into the M40's memory at 1.66 GB/s and read it at only 0.9. With the Arc card behind the chipset earlier
the same day it was the same: on this board, reading the memory of the card behind the chipset is the slow direction,
whichever card sits there. Put the cards you want to pair in the CPU slots. PyTorch's NCCL runs across the two
Teslas once NCCL is built for the M40.

How to set it up: [docs/arc.md](../docs/arc.md).

| | |
|---|---|
| Result | works, slow card to card: memory sharing between all three cards (the Arc B580 with `xe_nv_peer`), every word right; the chipset slot (PCIe 2.0 x4) caps the M40 near 1.6 GB/s, and the other cards read its memory at 0.9; PyTorch DDP across the two Teslas over NCCL 2.32.7 built for the M40 |
| CPU | AMD Ryzen 5 5500 (Zen 3, "Cezanne"; 6 cores / 12 threads, up to 4.27 GHz, 16 MiB L3, AVX2, no AVX-512; **PCIe 3.0 only**), one socket; microcode `0xa500014` |
| Board | MSI X470 GAMING PLUS (MS-7B79, board revision 2.0), AMD X470 chipset ("400 Series"); BIOS A.M7, 2025-08-28 |
| Memory | 20 GB DDR4-2400 in four mixed sticks (three Crucial `CT4G4DFS8266` 4 GB, one Samsung `M378A1K43BB2-CRC` 8 GB); 19.4 GB visible |
| Cards | **Tesla M40 24GB** (GM200GL, Maxwell, compute capability 5.2, `10de:17fd`, subsystem `10de:1173`, vBIOS 84.00.56.00.03), passively cooled, a fan of the owner's on it that always runs at full, **in the long slot wired to the X470 chipset**: **5 GT/s x4 (PCIe 2.0 x4, about 2 GB/s)** to the chipset's port `20:04.0` (5 GT/s x4 at most); the chipset reaches the CPU over PCIe 3.0 x4 (`16:00.2` to root port `00:02.1`), shared with the chipset's network, SATA and USB; idle it sits at P8 with its link at 2.5 GT/s; memory window (BAR1) 32 GB. **Tesla P100 PCIe 16 GB** (GP100, `10de:15f8`, subsystem `10de:118f`, vBIOS 86.00.4D.00.01), passively cooled, a case fan (`SYS_FAN4`) blows on it; CPU root port `00:01.2`, **PCIe 3.0 x8** (the CPU's lanes split x8/x8); BAR1 16 GB. **Arc B580 12 GB** (BMG-G21, `8086:e20b`, Intel's own card, subsystem `8086:1100`, stepping B0): the card's own switch (upstream `10:00.0`, capable of 16 GT/s x8) at **8 GT/s x8** to CPU root port `00:01.1`; Resizable BAR on: BAR2 16 GB, all 12 GB CPU-visible |
| Switches, splitters, cables | none outside the cards (the B580's own switch: upstream `10:00.0`, GPU behind `11:01.0`); between the Tesla P100 and the Arc B580: the CPU's root complex; between either of them and the M40: the root complex, the chipset's uplink and the chipset |
| IOMMU | AMD-Vi on; `iommu=pt`; each card in its own group (B580 group 13, P100 group 15, M40 group 16) |
| Storage | one 750 GB SATA laptop hard disk (Hitachi `HTS54757`) |
| Software | as in the other reports of this machine: Ubuntu 26.04.1, kernel 7.0.0-48; NVIDIA 580.196.07 (DKMS) with VRAMShare's `nvidia-drm` (`peer_vidmem_dmabuf=1`); B580 on `xe`, Mesa 26.2.4 (ANV), Level Zero `libze-intel-gpu1` 26.05, oneAPI DPC++ 2026.2; CUDA 12.4 with g++-13; VRAMShare's copy test `tools/p2p_dmabuf.cpp` for the two Teslas; PyTorch 2.14.1+cu126 with NCCL v2.32.7-1 built for sm_52 (the M40) and NVIDIA's `nvidia-nccl-cu12` 2.32.7 (the P100); **`xe_nv_peer` loaded for every run**; Secure Boot off |
| Who, when | a reader's machine ([VRAMShare issue 6](https://github.com/Cinderella-Man/vramshare/issues/6)), lent to me; the owner moved the cards, I ran everything over SSH, 2026-12-18. The same machine's other reports: the Arc B580 with the Tesla P100 in the CPU slots ([report](ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100.md)), the Arc B580 behind the chipset ([report](ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md)), the Tesla M40 with the Arc B580 in the CPU slots ([report](ryzen5-5500_msi-x470-gaming-plus_tesla-m40-24gb_arc-b580.md)) |

## Result

### The cards using each other's memory

Copies of 1 GiB, median of 5 (the two Teslas: the average of 10 in a row), every word checked by the other card; the M40's numbers
in a CPU slot ([the M40 report](ryzen5-5500_msi-x470-gaming-plus_tesla-m40-24gb_arc-b580.md)) beside them.

| | reads | writes | one read's wait | the M40 in a CPU slot (reads / writes / wait) |
|---|---|---|---|---|
| the M40 in the B580's memory, Vulkan (`xe_nv_peer`) | 1.45 GB/s | 1.62 GB/s | | 5.26 / 5.31 |
| the M40 in the B580's memory, CUDA through VRAMShare (`xe_nv_peer`), copy engine | 1.44 GB/s | 1.62 GB/s | 3.22 us | 5.59 / 5.31 / 2.30 us |
| the same, the M40's kernels | 1.40 GB/s | 1.62 GB/s | | 4.86 / 5.31 |
| the M40 in the Tesla P100's memory, Vulkan through VRAMShare | 1.42 GB/s | 1.63 GB/s | | not run |
| the M40 in pinned system RAM | 1.45 GB/s | 1.63 GB/s | 1.85 us | 6.68 / 6.60 / 0.94 us |
| the M40 in pageable system RAM | 1.44 GB/s | 1.62 GB/s | | |
| the Tesla P100 in the M40's memory, Vulkan through VRAMShare | **0.94 GB/s** | 1.66 GB/s | | not run |
| the B580 in the M40's memory, the M40 busy | **0.91 GB/s** | 1.66 GB/s | 3.09 us | 4.88 / 7.12 / 2.20 us |
| the B580 in the M40's memory, the M40 idle (P8, link 2.5 GT/s) | 0.59 GB/s | 0.83 GB/s | 3.73 us | 1.50 / 1.82 / 2.81 us |
| the B580 in pinned system RAM | 5.64 GB/s | 7.13 GB/s | 1.60 us | 5.64 / 7.12 / 1.60 us |
| the Tesla P100 in pinned system RAM | 6.68 GB/s | 6.60 GB/s | 0.92 us | (the P100 at x8 in the CPU-slot report: 6.68 / 6.60 / 0.91 us) |

- **The M40 reaches everything at its slot's speed**: 1.4-1.45 GB/s reading, 1.6 writing, the other cards' memory
  and system RAM alike. A quarter of what it did in a CPU slot.
- **Reading the M40's memory from the other cards is slower still: about 0.9 GB/s**, while their writes into it run at
  1.66, as fast as the slot carries. Earlier the same day, with the Arc B580 behind the chipset, the Tesla P100 read the Arc
  card's memory at 0.6 GB/s and wrote it at 1.66 ([the report](ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md)). So on this board the slow direction
  is reading the memory of the card behind the chipset, whichever card sits there; that card's own reads are not slow.
  llama.cpp's all-reduce through VRAMShare writes into the other card's memory, so it uses the fast direction.
- **The two Teslas share memory through VRAMShare.** NVIDIA's driver reports CUDA P2P between them as not supported
  on this board (`nvidia-smi topo -p2p r`: `NS`). VRAMShare's copy test (`p2p_dmabuf`, Vulkan on both) passed both
  ways, every word right; a 4-byte copy into the other card's memory took 2.52 us (the M40 into the P100) and 1.18 us
  (the P100 into the M40).
- **An idle M40 slows the Arc card's copies down further** (0.59 / 0.83 GB/s): at P8 its link drops to 2.5 GT/s, and
  the B580's copies do not wake it. One thread block spinning on the M40 brought it back to 5 GT/s, as in the CPU slot.
  In the Tesla P100's rows the M40 first fills its own buffer, which wakes it: idle and awake came out the same.

### PyTorch: NCCL built for the M40

PyTorch's own NCCL (2.29.3 in PyTorch 2.14.1) stops on the M40 at the start, "Cuda failure 'operation not
supported'": NCCL 2.23 to 2.31 set up a CUDA memory pool when they start, and the M40 reports none. NVIDIA's NCCL
2.32.7 (`nvidia-nccl-cu12`) checks first and gets past that, then stops at the first all-reduce, "named symbol not
found": its library holds code for sm_60 to sm_120, none for Maxwell. NCCL v2.32.7-1 built for sm_52 (Ubuntu's CUDA
12.4, 282 s on 12 threads), loaded with `LD_PRELOAD` in the M40's process, with NVIDIA's 2.32.7 in the Tesla P100's:

| | result |
|---|---|
| one process on the M40 | starts ("CUDA memory pools are not supported on device 0; using synchronous allocations") |
| the M40 + the Tesla P100, all-reduce of 64 MiB | every element right; 69.6 ms an all-reduce (0.96 GB/s), through system RAM (`via SHM/direct`) |
| DDP across both (a 1024-4096-1024 MLP, fp32, SGD, 20 steps, different data on each card) | the weights identical on both cards (8.4 million, largest difference 0); 41.9 ms a step |

How to build and load it: [troubleshooting](../docs/troubleshooting.md#a-maxwell-card-tesla-m40-pytorchs-nccl-stops-at-the-start).

## On the way

- With two NVIDIA cards in the machine, test programs written for one took the wrong card: CUDA numbers the fastest
  card first (the Tesla P100). The CUDA tests ran with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n>` (the
  card's number in `nvidia-smi`), the Vulkan tests with Mesa's device-select layer showing them only the M40
  (`MESA_VK_DEVICE_SELECT=10de:17fd MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1`; `vulkaninfo --summary` then lists
  that card alone).

## Not tested

llama.cpp and PyTorch training beyond the DDP check on this layout ([the chipset report](ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md) shows what a card behind this chipset
does to them); the two Teslas on the CPU's lanes together; the Tesla P100 behind the chipset.

## Temperatures and cooling

A heat guard watched both Teslas every 2 s (`SYS_FAN4` to full at 70 °C; jobs stopped at 78 °C for the Tesla P100,
which slows down at 82 °C, and at 85 °C for the M40). Copies only: the M40 reached 38 °C, the Tesla P100 35 °C, and
`SYS_FAN4` was never raised. No PCIe errors (AER) and no GPU errors in the kernel log.
