# GTX 1650 SUPER + RTX 3090 + Tesla V100, all three on a splitter in the CPU slot (works)

**In short:** with each card on its own CPU link through a bifurcation splitter, three generations (Turing, Ampere,
Volta) share memory with each other: all six directions at once at 3.30 GB/s, 196 GB checked, 0 wrong. The NCCL fork
runs one ring over all three, but the model gets slower: llama.cpp read prompts at 460 tokens/s with the GTX 1650 SUPER
as the third card, against 838 on the RTX 3090 + Tesla V100 alone, and the fork was slower than stock NCCL here (405
against 460).

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | GTX 1650 SUPER 4 GB (TU116), RTX 3090 24 GB and Tesla V100-PCIE-32GB, each on a port of the splitter at PCIe 3.0 x4 (each on its own CPU port) |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`, IOMMU in passthrough; Ubuntu's CUDA 12.4 (built for sm_50 to sm_86), NCCL 2.32.6, the NCCL fork, llama.cpp-vramshare |
| Who, when | my test rig, 2026-11-27 |

**Result:** the numbers are in the five-set report ([memory
sharing](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#memory-sharing-every-pair-every-word-checked),
[NCCL](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#nccl-one-ring-over-three-four-and-five-generations),
[llama.cpp](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#llamacpp-qwen38-27b-q8_0-across-them))
and in the NCCL fork's run on these three cards ([the fork, all three on CPU
lanes](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090)).

**On the way:** with the board's default settings the splitter's cards were not found at all: set the two BIOS options
first, with one card straight in the slot ([the five-card
report](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md)).

**Not tested:** vLLM.
