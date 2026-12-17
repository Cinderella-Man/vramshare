# RTX 2060 + GTX 1650 SUPER + Radeon RX 6800 XT + Radeon RX 470: vLLM across four cards of both vendors (works)

**In short:** an RTX 2060 in place of the GTX 1070 Ti: its six mixes with the GTX 1650 SUPER and both AMD cards passed
every check, and vLLM ran one model across every card of each mix, all four in the last, the same tokens as one card.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 2060 6 GB, GTX 1650 SUPER 4 GB and Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; Radeon RX 6800 XT 16 GB in the chipset's x4 slot; 8 GB of RAM, 850 W supply, power caps GTX 1650 SUPER 76 W, RTX 2060 129 W, RX 470 70 W, RX 6800 XT 239 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | as in [the GTX 1650 SUPER report](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1650super-splitter_gtx1070ti-splitter_rx6800xt-chipset_rx470-splitter.md) (GSP off) |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="rtx-2060-gtx-1650-super-rx-6800-xt-rx-470"></a>
## RTX 2060 + GTX 1650 SUPER + Radeon RX 6800 XT + Radeon RX 470: vLLM across four cards of both vendors (works)

**In short:** an RTX 2060 in place of the GTX 1070 Ti of [the eleventh report](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1650super-splitter_gtx1070ti-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-1650-super-gtx-1070-ti-rx-6800-xt-rx-470).
Its six mixes with the GTX 1650 SUPER and both AMD cards passed every check, and vLLM ran one model across every card
of each mix, all four in the last, the same tokens as one card. With this run every NVIDIA card of the test machine
(GTX 750 Ti, GTX 1070 Ti, GTX 1650 SUPER, RTX 2060, Tesla V100, RTX 3080) has run beside both AMD cards.

| | |
|---|---|
| Cards | RTX 2060 6 GB on the GTX 1070 Ti's splitter port and power cable; GTX 1650 SUPER 4 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 1650 SUPER 76 W, RTX 2060 129 W, RX 470 70 W, RX 6800 XT 239 W (514 W) |
| Software | as the eleventh (GSP off) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| RTX 2060 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 116 ms a step | identical, 188 ms a step | 49 tokens/s; all 4 prompts as one card's |
| RTX 2060 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 88 ms | identical, 129 ms | 46 tokens/s; 3 of 4** |
| RTX 2060 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 341 ms | identical, 572 ms | 41 tokens/s; all 4 |
| GTX 1650 SUPER + RTX 2060 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 217 ms | identical, 383 ms | 44 tokens/s; all 4 |
| GTX 1650 SUPER + RTX 2060 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 184 ms | identical, 365 ms | 43 tokens/s; all 4 |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 406 ms | identical, 750 ms | 38 tokens/s across all four; all 4 |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.
\** The prompt that is not stable on one card (the eighth report).

- Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
  through system RAM, the two NVIDIA cards through NCCL (the fork). vLLM on the 4 GB cards with the small-card values.
- No driver error and no GPU fault. vLLM across four cards used up to 2.2 GB of swap beside the 8 GB of RAM.

**Not tested:** llama.cpp across these four; GSP on.
