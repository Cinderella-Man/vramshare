# RTX 2060 + GTX 750 Ti + RTX 3090 + Tesla V100: four generations, the RTX 2060 behind the chipset (works)

**In short:** four generations, Turing, Maxwell, Ampere and Volta: three cards on the splitter, the RTX 2060 behind the
chipset. Every pair shares memory with 0 wrong words (3.29-3.31 GB/s between the splitter cards; into the RTX 2060 2.96,
out of it 3.28, its memory read at 1.1). One model across all four reads prompts at 350 tokens/s, against 831 on the RTX
3090 + Tesla V100 alone.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | GTX 750 Ti 2 GB, RTX 3090 24 GB and Tesla V100-PCIE-32GB on the splitter, PCIe 3.0 x4 each; RTX 2060 6 GB in the chipset slot (PCIe 3.0 x4) |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`, IOMMU in passthrough; Ubuntu's CUDA 12.4 (built for sm_50 to sm_86), NCCL 2.32.6, the NCCL fork, llama.cpp-vramshare |
| Who, when | my test rig, 2026-11-27 |

**Result:** in the five-set report: [memory
sharing](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#memory-sharing-every-pair-every-word-checked),
[NCCL](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#nccl-one-ring-over-three-four-and-five-generations),
[llama.cpp](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#llamacpp-qwen38-27b-q8_0-across-them).

**On the way:** with the board's default settings the splitter's cards were not found at all: set the two BIOS options
first, with one card straight in the slot ([the five-card
report](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md)).

**Not tested:** vLLM (it does not run on Maxwell).
