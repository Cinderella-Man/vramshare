# Tesla V100 + RTX 2060, the RTX 2060's window enlarged to 8 GB (works)

**In short:** a Tesla V100 and an RTX 2060 (Volta and Turing, which CUDA will not pair) copy 1 GiB into each other at
2.91 / 3.28 GB/s with VRAMShare, against 2.27 / 2.51 GB/s through system RAM, every word checked. The RTX 2060 needs its
memory window enlarged first: with its stock 256 MB window it shares only buffers of up to 224 MiB.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 2060 6 GB (TU104) in the CPU slot (PCIe 3.0 x16), window enlarged from 256 MB to 8 GB; Tesla V100-PCIE-32GB in the chipset slot (PCIe 3.0 x4), 32 GB window |
| Switches, splitters, cables | none |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` |
| Who, when | my test rig, 2026-11-24 |

**Result:** below.

**On the way:** with the stock 256 MB window, buffers larger than 224 MiB are refused (`no common memory type`), with no
crash and no wrong data (below).

**Not tested:** programs across this pair in this layout. The RTX 2060 ran with the V100 in other layouts: [on a splitter](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx3090-splitter_rtx2060-chipset.md), [with the RTX 3090 behind the chipset](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx2060-splitter_rtx3090-chipset.md).

The runs, as they were first written up:

<a id="v100--rtx-2060-volta--turing"></a>
## Tesla V100 + RTX 2060, the RTX 2060's window enlarged to 8 GB (works)

**In short:** with the RTX 2060's memory window enlarged to 8 GB, the pair copies 1 GiB at 2.91 / 3.28 GB/s, against
2.27 / 2.51 GB/s through system RAM. With its stock 256 MB window the RTX 2060 shares only buffers of up to 224 MiB.

| | |
|---|---|
| Cards | Tesla V100 ([Volta](../docs/glossary.md#card-generations)) still in the chipset slot (PCIe 3.0 x4); an RTX 2060 (Turing, TU104) in the CPU slot (PCIe 3.0 x16) |
| Board | the same test rig: B550 board, Ryzen 9 3900X |
| Software | the same driver and steps: NVIDIA's closed 580.178.04 |
| Who, when | my test rig, 2026-11-24 |

**Result:** with the window enlarged to 8 GB
([machine-setup.md step 3](../docs/machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory): the boot-time
resize after the USB-C step), 1 GiB, every word checked:

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 2060 -> V100 | 2.27 GB/s | **2.91 GB/s** |
| Copy V100 -> 2060 | 2.51 GB/s | **3.28 GB/s** |
| Both ways at once (writes) | | **5.62 GB/s** (2.73 + 2.89) |
| A 4-byte copy, 2060 -> V100 / V100 -> 2060 | 19.9 / 21.5 µs | **2.15 / 3.19 µs** |
| Reads of the other card's memory | | 1.15 / 1.63 GB/s |

Soak, 20 runs at 1 GiB, one direction at a time: 20/20 `ALL OK`, 0 wrong words, nothing in the kernel log. Medians:
writes 2.91 / 3.28 GB/s, reads 1.15 / 1.61 GB/s, 4-byte copy 2.15 / 3.18 µs (the V100's memory / the RTX 2060's
memory). Both ways at once gives the same 5.62 GB/s as with the RTX 3090: the V100's chipset slot is the ceiling for
every pair.

**On the way:** with the RTX 2060's stock 256 MB window, the memory sharing works for buffers that fit in it: 64 MiB
both ways byte-exact (writes 2.92 / 3.28 GB/s, reads 1.17 / 2.87 GB/s, a 4-byte copy in 1.15 / 2.17 µs), and the
RTX 2060 shared up to 224 MiB. At 512 MiB its buffer no longer fits the window: `nvidia-drm` logs
`Failed to map NvKmsKapiMemory` and the import is refused (`no common memory type`). No crash, no wrong data.
