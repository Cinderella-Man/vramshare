# Tesla V100 + RTX 2060 on a splitter, RTX 3090 behind the chipset (works)

**In short:** a process per card, as PyTorch and vLLM start them, on cards CUDA will not pair: the NCCL fork made vLLM
read prompts 15.5 to 17 % faster than stock NCCL through system RAM, and a PyTorch training step ran 1.26 to 1.42 times
as fast.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Tesla V100-PCIE-32GB and RTX 2060 6 GB on the CPU slot's splitter, PCIe 3.0 x4 each; RTX 3090 24 GB in the chipset slot (PCIe 3.0 x4) |
| Switches, splitters, cables | a bifurcation splitter in the CPU's x16 slot, split four ways |
| Software | NVIDIA's closed 580 (the V100 runs only the closed modules) with VRAMShare's `nvidia-drm`; the NCCL fork, PyTorch, vLLM |
| Who, when | my test rig |

**Result:** the tables are in the NCCL fork's series: [one process per
card](../docs/results/nccl.md#one-process-per-gpu).

**On the way:** two cards on CPU ports of one split slot gained nothing in write mode: writes from one port to the other
ran at system RAM's speed there. Reading across had no such limit, and the fork now chooses reading there by itself.

**Not tested:** the CUDA layer in this layout.
