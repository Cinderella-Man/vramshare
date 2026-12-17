# Tesla V100 + GTX 1070 Ti, a fixed 256 MB window (works with limits)

**In short:** the pair shares memory with 0 wrong words, but the GTX 1070 Ti's fixed 256 MB window lets it share buffers
of up to 224 MiB only. Large copies through system RAM are almost as fast here; memory sharing makes small copies 9 to
12 times quicker and runs 5.6 GB/s both ways at once.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | GTX 1070 Ti 8 GB (GP104) in the CPU slot (PCIe 3.0 x16), fixed 256 MB window; Tesla V100-PCIE-32GB in the chipset slot (PCIe 3.0 x4), 32 GB window |
| Switches, splitters, cables | none |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` |
| Who, when | my test rig, 2026-11-24 |

**Result:** below.

**On the way:** the buffers the GTX 1070 Ti shares stop at 224 MiB; the V100's own buffers have no such limit (below).

**Not tested:** programs across this pair alone. The GTX 1070 Ti ran with other cards: [three generations on a splitter](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md), [four cards with the GTX 1070 Ti behind the chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md).

The runs, as they were first written up:

<a id="v100--gtx-1070-ti-volta--pascal"></a>
## Tesla V100 + GTX 1070 Ti, a fixed 256 MB window (works with limits)

**In short:** the pair shares memory with 0 wrong words, but the GTX 1070 Ti can share only buffers of up to 224 MiB.
With this card, CUDA's copy through system RAM is almost as fast for big copies; what the memory sharing adds is the
small copy (9-12 times shorter) and the same 5.6 GB/s both ways as with the other two cards.

| | |
|---|---|
| Cards | Tesla V100 (Volta) still in the PCIe 3.0 x4 chipset slot; the RTX 2060 swapped for a GTX 1070 Ti (Pascal, GP104) in the CPU slot (PCIe 3.0 x16) |
| Board | the same test rig: B550 board, Ryzen 9 3900X |
| Software | the same steps and driver: NVIDIA's closed 580.178.04 |
| Who, when | my test rig, 2026-11-24 |

**Result:** the stock `nvidia-drm` refuses the import (`no common memory type`), the changed one allows it.

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 1070 Ti -> V100 (1 GiB) | 2.82 GB/s | **2.96 GB/s** |
| Copy V100 -> 1070 Ti (192 MiB) | 3.22 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 192 MiB x 100 each, three rounds) | | **5.63 GB/s** (2.75 + 2.88) |
| A 4-byte copy, 1070 Ti -> V100 / V100 -> 1070 Ti | 18.4 / 20.4 µs | **1.51 / 2.17 µs** |
| Reads of the other card's memory | | 1.18 / 2.84 GB/s |

Soak, 20 runs, one direction at a time (1 GiB of the V100's memory, 192 MiB of the GTX 1070 Ti's): 20/20 `ALL OK`,
0 wrong words, nothing new in the kernel log. Medians: writes 2.96 / 3.28 GB/s, reads 1.18 / 2.83 GB/s, 4-byte copy
1.51 / 2.17 µs (the V100's memory / the GTX 1070 Ti's memory).

**On the way:** the GTX 1070 Ti's memory window stays at 256 MB (the P2P guide's resize step is for Turing cards), so
the buffers it shares stop at 224 MiB: at 256 and 512 MiB `nvidia-drm` logs `Failed to map NvKmsKapiMemory` and the
import is refused. No crash, no wrong data. The V100's own buffers have no such limit: the GTX 1070 Ti copies into
1 GiB of the V100's memory.
