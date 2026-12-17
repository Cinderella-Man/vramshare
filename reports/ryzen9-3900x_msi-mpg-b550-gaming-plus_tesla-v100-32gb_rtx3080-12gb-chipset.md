# Tesla V100 + RTX 3080 12 GB, the RTX 3080 in the chipset slot (works)

**In short:** Volta and Ampere, which CUDA will not pair: with VRAMShare the Tesla V100 and an RTX 3080 12 GB copy at
2.96 / 3.26 GB/s, 2.77 + 2.87 GB/s both ways at once, 0 wrong words in 10 of 10 soak runs.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Tesla V100-PCIE-32GB in the CPU slot (PCIe 3.0 x16); Zotac RTX 3080 12 GB in the chipset slot (PCIe 3.0 x4), window enlarged from 256 MB to 16 GB with geforce-bar1-resize (Resizable BAR off in the BIOS) |
| Switches, splitters, cables | none |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` |
| Who, when | my test rig, 2026-11-28 |

**Result:** the copy test only, every word checked: 2.96 / 3.26 GB/s, both ways at once 2.77 + 2.87 GB/s, soak 10/10
([compatibility](../docs/compatibility.md#tesla-v100--rtx-3080-12-gb)).

**On the way:** the RTX 3080 needed its window enlarged first
([machine-setup.md](../docs/machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)).

**Not tested:** any program across the pair.
