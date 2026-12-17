# RTX 3060 + RTX 3090 + Radeon RX 6800 XT + Radeon RX 470: every mix (works)

**In short:** an RTX 3060 12 GB and an RTX 3090 24 GB beside both AMD cards: all nine mixes of the four with an AMD card
in them passed every check, and vLLM ran one model across every card of each.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3060 12 GB, RTX 3090 24 GB and Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; Radeon RX 6800 XT 16 GB in the chipset's x4 slot; 8 GB of RAM, 850 W supply, power caps RTX 3060 100 W, RTX 3090 189 W, RX 6800 XT 239 W, RX 470 49 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | as in [the two-AMD-card report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md), GSP on |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="rtx-3060-rtx-3090-rx-6800-xt-rx-470"></a>
## RTX 3060 + RTX 3090 + Radeon RX 6800 XT + Radeon RX 470: every mix (works)

**In short:** an RTX 3060 12 GB and an RTX 3090 24 GB in place of the Tesla V100 and the RTX 2060 of
[the thirteenth report](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx2060-splitter_rx6800xt-chipset_rx470-splitter.md#tesla-v100-rtx-2060-rx-6800-xt-rx-470). All nine mixes of the four with an AMD card in them
passed every check, and vLLM ran one model across every card of each.

| | |
|---|---|
| Cards | RTX 3060 12 GB, RTX 3090 24 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps RTX 3060 100 W, RTX 3090 189 W, RX 6800 XT 239 W, RX 470 49 W (577 W) |
| Software | as the eighth, GSP on |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| RTX 3060 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 142 ms a step | identical, 170 ms a step | 54 tokens/s; all 4 prompts as one card's |
| RTX 3060 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 87 ms | identical, 128 ms | 48 tokens/s; all 4 |
| RTX 3060 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 386 ms | identical, 546 ms | 41 tokens/s; all 4 |
| RTX 3090 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 148 ms | identical, 171 ms | 50 tokens/s; 3 of 4** |
| RTX 3090 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 92 ms | identical, 130 ms | 48 tokens/s; all 4 |
| RTX 3090 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 385 ms | identical, 545 ms | 42 tokens/s; all 4 |
| RTX 3060 + RTX 3090 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 252 ms | identical, 359 ms | 48 tokens/s; all 4 |
| RTX 3060 + RTX 3090 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 159 ms | identical, 337 ms | 46 tokens/s; 3 of 4** |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 417 ms | identical, 746 ms | 40 tokens/s across all four; all 4 |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'.
\** The prompt that is not stable on one card (the eighth report).

Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
through system RAM, the two NVIDIA cards through NCCL (the fork). No driver error and no GPU fault. vLLM across four
cards used up to 2.8 GB of swap beside the 8 GB of RAM.
