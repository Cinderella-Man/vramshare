# Tesla V100 + RTX 2060 + Radeon RX 6800 XT + Radeon RX 470: GSP on (works)

**In short:** the Tesla V100 and the RTX 2060 together beside the AMD cards, with NVIDIA's driver as it ships (GSP
firmware on for the RTX 2060): the three mixes not run before passed every check, and vLLM ran across every card of
each.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Tesla V100 32 GB, RTX 2060 6 GB and Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; Radeon RX 6800 XT 16 GB in the chipset's x4 slot; 8 GB of RAM, 850 W supply, power caps V100 153 W, RTX 2060 125 W, RX 470 56 W, RX 6800 XT 239 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | as in [the two-AMD-card report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md), GSP on; vLLM on the V100 through volta-forever |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="tesla-v100-rtx-2060-rx-6800-xt-rx-470"></a>
## Tesla V100 + RTX 2060 + Radeon RX 6800 XT + Radeon RX 470: GSP on (works)

**In short:** the Tesla V100 in place of the GTX 1650 SUPER of [the twelfth report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx2060-splitter_gtx1650super-splitter_rx6800xt-chipset_rx470-splitter.md#rtx-2060-gtx-1650-super-rx-6800-xt-rx-470),
with NVIDIA's driver as it ships (GSP firmware on for the RTX 2060). The three mixes not run before, the V100 and the
RTX 2060 together with each AMD card and with both, passed every check, and vLLM ran across every card of each.

| | |
|---|---|
| Cards | Tesla V100 32 GB, RTX 2060 6 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps V100 153 W, RTX 2060 125 W, RX 470 56 W, RX 6800 XT 239 W (573 W) |
| Software | as the eighth, GSP on; vLLM on the V100 under volta-forever |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| Tesla V100 + RTX 2060 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 227 ms a step | identical, 362 ms a step | 44 tokens/s; all 4 prompts as one card's |
| Tesla V100 + RTX 2060 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 178 ms | identical, 347 ms | 42 tokens/s; 3 of 4** |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 416 ms | identical, 734 ms | 39 tokens/s across all four; 3 of 4** |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'.
\** The prompt that is not stable on one card; here the V100 alone gave the other variant.

Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card. No driver error and no
GPU fault.
