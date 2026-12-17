# Radeon RX 470 + RTX 3080 12 GB, the RX 470 behind the chipset (works with limits)

**In short:** the first slot layout tried: the RX 470 behind the B550 chipset, the RTX 3080 on a splitter in the CPU
slot. Both cards reach each other's memory, but reads aimed at the RX 470 behind the chipset come back at about 0.55
GB/s, five times slower than with the RX 470 on CPU lanes, and its copies stop near 1.8 GB/s. Put the AMD card on CPU
lanes.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Sapphire Radeon RX 470 4 GB in the chipset slot (PCIe 3.0 x4), 4 GB window; RTX 3080 12 GB on a splitter in the CPU slot (PCIe 3.0 x4), 256 MB window |
| Switches, splitters, cables | a splitter in the CPU slot for the RTX 3080 |
| Software | as in [the other layout](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md) |
| Who, when | my test rig, 2026-12-07 |

**Result:** the numbers are in the first run of [the other layout's
report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb) (layout A
there).

**On the way:** none in this layout.

**Not tested:** programs across the pair in this layout.
