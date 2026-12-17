# GTX 750 Ti + RTX 3080 + Radeon RX 6800 XT + Radeon RX 470: a Maxwell card among them (works)

**In short:** a GTX 750 Ti from 2014 (Maxwell, 2 GB) trained in one PyTorch job with an RTX 3080 and both AMD cards, in
each of the six mixes it is part of, every check right. Each AMD card wrote straight into the GTX 750 Ti's memory too.
vLLM does not run on a Maxwell card.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | GTX 750 Ti 2 GB on a splitter port with no power cable, RTX 3080 12 GB and Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; Radeon RX 6800 XT 16 GB in the chipset's x4 slot; 8 GB of RAM, 850 W supply, power caps GTX 750 Ti 30 W, RTX 3080 223 W, RX 470 58 W, RX 6800 XT 239 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu with `amdgpu_nv_peer`; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT; the NCCL bridge |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="gtx-750-ti-rx-6800-xt-rx-470-rtx-3080"></a>
## GTX 750 Ti + RTX 3080 + Radeon RX 6800 XT + Radeon RX 470: a Maxwell card among them (works)

**In short:** a GTX 750 Ti from 2014 (Maxwell, 2 GB) trained in one PyTorch job with an RTX 3080 and both AMD cards,
in each of the six mixes it is part of, every check right. Each AMD card wrote straight into the GTX 750 Ti's memory
too. vLLM does not run on a Maxwell card, so these mixes have no vLLM step.

| | |
|---|---|
| Cards | GTX 750 Ti 2 GB in place of the Tesla V100 of [the eighth report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080), on a splitter port with no power cable (all its power through the slot); RTX 3080 12 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 750 Ti 30 W, RTX 3080 223 W, RX 470 58 W, RX 6800 XT 239 W (550 W) |
| Software | as the eighth; the GTX 750 Ti on the same PyTorch 2.14.1 as the RTX 3080 (built for Maxwell and newer) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 |
|---|---|---|---|---|
| GTX 750 Ti + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 123 ms a step | identical, 151 ms a step |
| GTX 750 Ti + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 120 ms | identical, 150 ms |
| GTX 750 Ti + RTX 3080 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 208 ms | identical, 324 ms |
| GTX 750 Ti + RTX 3080 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 194 ms | identical, 328 ms |
| GTX 750 Ti + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 332 ms | identical, 545 ms |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 402 ms | identical, 714 ms |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.

- Every mix's log names the route `transport vram` between each AMD card and the GTX 750 Ti (and the RTX 3080); the
  two AMD cards talk through system RAM. The GTX 750 Ti and the RTX 3080 talk through NCCL (the fork) among
  themselves.
- No driver error and no GPU fault. The step times are of the small test model on capped cards: they show the runs,
  not a speed to expect.

**Not tested:** vLLM (not on Maxwell); llama.cpp across these four; the GTX 750 Ti with its power capped higher.
