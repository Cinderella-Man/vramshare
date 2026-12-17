# GTX 1650 SUPER + GTX 1070 Ti + Radeon RX 6800 XT + Radeon RX 470: a GTX 16 card, vLLM on two 4 GB cards (works)

**In short:** a GTX 1650 SUPER (Turing, 4 GB): its six mixes with the GTX 1070 Ti and both AMD cards passed every check,
and vLLM ran one model across the GTX 1650 SUPER and the AMD cards in each, the same tokens as one card. NVIDIA's driver
ran with its GSP firmware off, as a precaution.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | GTX 1650 SUPER 4 GB, GTX 1070 Ti 8 GB and Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; Radeon RX 6800 XT 16 GB in the chipset's x4 slot; 8 GB of RAM, 850 W supply, power caps GTX 1650 SUPER 74 W, GTX 1070 Ti 134 W, RX 470 68 W, RX 6800 XT 239 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | as in [the two-AMD-card report](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md), NVIDIA's driver loaded with `NVreg_EnableGpuFirmware=0` (GSP off); vLLM 0.35 on the GTX 1650 SUPER |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="gtx-1650-super-gtx-1070-ti-rx-6800-xt-rx-470"></a>
## GTX 1650 SUPER + GTX 1070 Ti + Radeon RX 6800 XT + Radeon RX 470: a GTX 16 card, vLLM on two 4 GB cards (works)

**In short:** a GTX 1650 SUPER (Turing, 4 GB) in place of the GTX 750 Ti of [the tenth report](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-splitter_gtx750ti-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-1070-ti-gtx-750-ti-rx-6800-xt-rx-470):
its six mixes with the GTX 1070 Ti and both AMD cards passed every check, and vLLM ran one model across the GTX 1650
SUPER and the AMD cards in each, the same tokens as one card. NVIDIA's driver ran with its GSP firmware off, as a
precaution; no driver error.

| | |
|---|---|
| Cards | GTX 1650 SUPER 4 GB on a splitter port (the V100's power cable), GTX 1070 Ti 8 GB and Radeon RX 470 4 GB on the splitter; Radeon RX 6800 XT 16 GB in the chipset's x4 slot |
| Board | as the eighth; power caps GTX 1650 SUPER 74 W, GTX 1070 Ti 134 W, RX 470 68 W, RX 6800 XT 239 W (515 W) |
| Software | as the eighth, NVIDIA's driver loaded with `NVreg_EnableGpuFirmware=0` (GSP off); vLLM 0.35 on the GTX 1650 SUPER (it does not run on the GTX 1070 Ti) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| GTX 1650 SUPER + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 106 ms a step | identical, 174 ms a step | 49 tokens/s; all 4 prompts as one card's |
| GTX 1650 SUPER + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 92 ms | identical, 140 ms | 46 tokens/s; all 4 |
| GTX 1650 SUPER + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 332 ms | identical, 563 ms | 40 tokens/s; all 4 |
| GTX 1650 SUPER + GTX 1070 Ti + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 207 ms | identical, 384 ms | 48 tokens/s (the GTX 1650 SUPER and the RX 470); all 4 |
| GTX 1650 SUPER + GTX 1070 Ti + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 173 ms | identical, 365 ms | 46 tokens/s (the GTX 1650 SUPER and the RX 6800 XT); all 4 |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 404 ms | identical, 745 ms | 40 tokens/s (all but the GTX 1070 Ti); all 4 |

\* As in the eighth report: the RX 470's DDP parameters one float32 rounding step (2^-27) from the others'; every
other card's identical.

- vLLM on the 4 GB GTX 1650 SUPER ran with the small-card values, as on the RX 470 (`--blocks 128 --max-batched 1024`,
  the card's share 0.92 through `run-group.sh`'s `XMEM_NVIDIA_<i>`), the one-card reference on the GTX 1650 SUPER too.
- Every mix's log names the route `transport vram` between each AMD card and each NVIDIA card; the two AMD cards talk
  through system RAM, the two NVIDIA cards through NCCL (the fork).
- GSP off: VRAMShare's `nvidia-drm` was loaded, then the driver loaded again with `NVreg_EnableGpuFirmware=0`, as a
  precaution: this GTX 1650 SUPER had hung with GSP on in an earlier test, with two cards behind one chipset
  ([troubleshooting](../docs/troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)), a
  layout this test does not use. No driver error and no GPU fault in any mix.

**Not tested:** the GTX 1650 SUPER with GSP on in these mixes; llama.cpp across these four.
