# P106-090s behind the PCIe switches of a mining board (does not work)

**In short:** on a mining board the import works and the copy engine "finishes", but no word arrives at the other card,
and nothing is logged. The board does not route data from one card to another; VRAMShare removes NVIDIA's software
refusals, not the hardware's. CUDA P2P does not work there either.

| | |
|---|---|
| Result | does not work |
| CPU | Intel Celeron 3865U, one socket |
| Board | a mining board, model not recorded (Intel Sunrise Point-LP chipset) |
| Cards | nine P106-090 (GP106, Pascal), each on a PCIe 1.0 x1 link: eight behind the board's two switches, one straight on a chipset root port |
| Switches, splitters, cables | two ASMedia ASM1184e PCIe switches on the board, four GPUs each |
| Software | Ubuntu 24.04.5, NVIDIA 580.178.04 with `nvidia-drm` built from [V2](../docs/volta-dmabuf.md#v2-build-nvidia-drm-with-the-option)'s steps; the IOMMU translating |
| Who, when | another machine of mine, 2026-11-24 |

**Result:** writes only (`NO_READ=1`), 64 MiB, both directions: nothing arrived, no IOMMU fault, no PCIe error, no GPU
error ([troubleshooting](../docs/troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic)).

**On the way:** none: the import itself works, which is why the board needs the word-for-word test before it is trusted.

**Not tested:** other mining boards.

**The same machine with CUDA P2P:** the P2P guide's report of these cards, [celeron-3865u_sunrise-point-lp_8x-p106-090-asm1184e_p106-090-chipset.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/celeron-3865u_sunrise-point-lp_8x-p106-090-asm1184e_p106-090-chipset.md), for background.
