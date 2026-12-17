# Two Tesla V100s on an ASUS TUF GAMING B450-PLUS II, one in a PCIe 2.0 x4 chipset slot (works)

**In short:** two Tesla V100s share memory and copy at 1.67 / 1.63 GB/s, every soak run byte-exact. CUDA P2P works
between these two cards without VRAMShare and is as fast: the board's PCIe 2.0 x4 chipset slot caps both.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 7 5700X, one socket |
| Board | ASUS TUF GAMING B450-PLUS II (AMD B450 chipset) |
| Cards | two Tesla V100-PCIE-32GB: one in the CPU slot (PCIe 3.0 x16), one in the chipset slot (PCIe 2.0 x4); 32 GB windows from the factory |
| Switches, splitters, cables | none |
| Software | Ubuntu 24.04.5, kernel 7.0.0-43, `nvidia-driver-580` 580.178.04 (Ubuntu's prebuilt modules), CUDA 12.9, `iommu=pt` |
| Who, when | a second machine of mine, 2026-11-24 |

**Result:** below.

**On the way:** below; the V100 in the chipset slot can freeze while the other card reads its memory
([troubleshooting](../docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).

**Not tested:** programs across the pair through VRAMShare.

**The same machine with CUDA P2P:** the P2P guide's report of these cards, [ryzen7-5700x_asus-tuf-gaming-b450-plus-ii_tesla-v100-32gb_tesla-v100-32gb-chipset.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen7-5700x_asus-tuf-gaming-b450-plus-ii_tesla-v100-32gb_tesla-v100-32gb-chipset.md), for background.

The runs, as they were first written up:

## Two Tesla V100s, one in a PCIe 2.0 x4 chipset slot (works)

**In short:** two Tesla V100s share memory and copy at 1.67 / 1.63 GB/s with every soak run byte-exact. CUDA P2P works
between these two cards without VRAMShare, and it is as fast: the board's PCIe 2.0 x4 chipset slot caps both.

| | |
|---|---|
| Cards | two Tesla V100-PCIE-32GB: one in the CPU slot (PCIe 3.0 x16), one in the chipset slot (PCIe 2.0 x4); 32 GB windows from the factory |
| Board | ASUS TUF GAMING B450-PLUS II, Ryzen 7 5700X |
| Software | Ubuntu 24.04.5, kernel 7.0.0-43, `nvidia-driver-580` 580.178.04 (Ubuntu's prebuilt modules), CUDA 12.9, `iommu=pt` |
| Who, when | a second machine of mine, 2026-11-24 |

**Result:** two V100s on the second machine: 1.67 / 1.63 GB/s writes, 0.91 / 1.12 GB/s reads, 20/20 soak runs
byte-exact. NVIDIA's native CUDA P2P between the same two V100s: 1.62 / 1.67 GB/s. Both are capped by that board's
PCIe 2.0 x4 chipset slot.

**On the way:** on this board too, the Tesla V100 in the chipset slot can freeze while the other card reads its memory
through memory sharing and a program starts or stops on it
([troubleshooting](../docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
