# GTX 1070 Ti + GTX 750 Ti + Radeon RX 6800 XT + Radeon RX 470: four chip generations in one job (works)

**In short:** four cards of four chip generations and both vendors, Maxwell, Pascal, Polaris and RDNA 2, trained in one
PyTorch job, every check right in each of the six mixes with the GTX 1070 Ti. Each AMD card wrote straight into the
NVIDIA cards' memory. vLLM does not run on Pascal or Maxwell.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | GTX 1070 Ti 8 GB, GTX 750 Ti 2 GB (no power cable) and Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; Radeon RX 6800 XT 16 GB in the chipset's x4 slot; 8 GB of RAM, 850 W supply, power caps GTX 750 Ti 31 W, GTX 1070 Ti 149 W, RX 470 76 W, RX 6800 XT 239 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu with `amdgpu_nv_peer`; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT; the NCCL bridge |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="gtx-1070-ti-gtx-750-ti-rx-6800-xt-rx-470"></a>
## GTX 1070 Ti + GTX 750 Ti + Radeon RX 6800 XT + Radeon RX 470: four chip generations in one job (works)

**In short:** a GTX 1070 Ti (Pascal) in place of the RTX 3080 of [the ninth report](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx750ti-splitter_rtx3080-12gb-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-750-ti-rx-6800-xt-rx-470-rtx-3080):
four cards of four chip generations and both vendors, Maxwell, Pascal, Polaris and RDNA 2, trained in one PyTorch job,
every check right in each of the six mixes with the GTX 1070 Ti. Each AMD card wrote straight into the NVIDIA cards'
memory. vLLM does not run on Pascal or Maxwell, so these mixes have no vLLM step.

| | |
|---|---|
| Cards | GTX 1070 Ti 8 GB on the RTX 3080's splitter port and power cable; GTX 750 Ti 2 GB (no power cable) and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 750 Ti 31 W, GTX 1070 Ti 149 W, RX 470 76 W, RX 6800 XT 239 W (495 W) |
| Software | as the eighth; both NVIDIA cards on the same PyTorch 2.14.1 (built for Maxwell and newer) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 |
|---|---|---|---|---|
| GTX 1070 Ti + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 110 ms a step | identical, 141 ms a step |
| GTX 1070 Ti + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 93 ms | identical, 129 ms |
| GTX 1070 Ti + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 339 ms | identical, 551 ms |
| GTX 750 Ti + GTX 1070 Ti + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 210 ms | identical, 337 ms |
| GTX 750 Ti + GTX 1070 Ti + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 195 ms | identical, 343 ms |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 402 ms | identical, 713 ms |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.

- Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
  through system RAM, the two NVIDIA cards through NCCL (the fork).
- No driver error and no GPU fault. The step times are of the small test model on capped cards: they show the runs,
  not a speed to expect.

**Not tested:** vLLM (not on Pascal or Maxwell); llama.cpp across these four; the GTX 1070 Ti and the GTX 750 Ti with
the RTX 3080 and the V100 in one job (the machine's supply has cables for four powered cards).
