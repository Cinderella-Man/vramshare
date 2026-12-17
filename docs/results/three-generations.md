# Mixed GPU generations in one machine

- **What you find here:** one machine with three cards of three different
  [generations](../glossary.md#card-generations) at once (three different sets), then four and finally five
  generations at once: a GTX 750 Ti (Maxwell), a GTX 1070 Ti (Pascal), a Tesla V100 (Volta), an RTX 2060 or a GTX 1650
  SUPER (Turing) and an RTX 3090 (Ampere). Every pair shares memory, every copy checked word for word; VRAMShare's
  [NCCL fork](../glossary.md#nccl-fork), its own build of NVIDIA's library for moving data between cards, runs one
  ring over all of them; and llama.cpp runs one model across them. Tested 2026-11-27.
- **In short:** it works, and it is not faster. Every card of a mixed set shares memory with every other with not one
  wrong word, and llama.cpp gives the same answers. But a small card slows the model down: with a GTX 1650 SUPER as
  the third card a 27B model reads prompts at 460 tokens per second, against 838 on the RTX 3090 + Tesla V100 alone.
- **Who it is for:** you have cards of several generations in one machine, an old GTX beside an RTX or a Tesla, and
  want to know whether they can work together and what you would get.
- **Where the reports are:** each report of this page is now a file of its own in [reports](../../reports/README.md), named after the machine's hardware (CPU, board, cards and their slots); the table below links them.

VRAMShare lets every card of a mixed set share memory with every other, on NVIDIA's closed driver 580, with no
[CUDA P2P](../glossary.md#p2p-peer-to-peer-peer-access), NVIDIA's own direct route between two cards, and no patched
driver.

## The sets

One row per set of cards, all on the same machine. The
[splitter](../glossary.md#riser-oculink-bifurcation-splitter) divides the CPU's x16 slot into four narrower ones, so
each of its cards has a link of its own to the CPU. The
[chipset slot](../glossary.md#cpu-slot-cpu-lanes-chipset-slot) goes through the board's chipset. The tokens per second
are for reading a 2048-token prompt with stock NCCL: with the whole set, and with the RTX 3090 + Tesla V100 alone.

| Cards | Their slots | Driver | Outcome | Numbers |
|---|---|---|---|---|
| GTX 1650 SUPER + RTX 3090 + Tesla V100 | all three on the splitter, PCIe 3.0 x4 each | 580.178.04, closed | works: 0 wrong; the model reads prompts at 460 tokens/s, against 838 without the GTX 1650 SUPER | [memory sharing](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#memory-sharing-every-pair-every-word-checked), [NCCL](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#nccl-one-ring-over-three-four-and-five-generations), [llama.cpp](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#llamacpp-qwen38-27b-q8_0-across-them) |
| GTX 1070 Ti + RTX 3090 + Tesla V100 | all three on the splitter, PCIe 3.0 x4 each | 580.178.04, closed | works: 0 wrong; 756 tokens/s, against 826 without the GTX 1070 Ti | [memory sharing](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#memory-sharing-every-pair-every-word-checked), [NCCL](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#nccl-one-ring-over-three-four-and-five-generations), [llama.cpp](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#llamacpp-qwen38-27b-q8_0-across-them) |
| GTX 750 Ti + RTX 3090 + Tesla V100 | all three on the splitter, PCIe 3.0 x4 each | 580.178.04, closed | works: 0 wrong; no llama.cpp numbers for this set | [memory sharing](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#memory-sharing-every-pair-every-word-checked), [NCCL](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#nccl-one-ring-over-three-four-and-five-generations) |
| RTX 2060 + GTX 750 Ti + RTX 3090 + Tesla V100 | three on the splitter, the RTX 2060 in the chipset slot (PCIe 3.0 x4) | 580.178.04, closed | works: 0 wrong; 350 tokens/s, against 831 on the RTX 3090 + Tesla V100 alone | [memory sharing](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#memory-sharing-every-pair-every-word-checked), [NCCL](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#nccl-one-ring-over-three-four-and-five-generations), [llama.cpp](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#llamacpp-qwen38-27b-q8_0-across-them) |
| GTX 1070 Ti + GTX 750 Ti + RTX 2060 + RTX 3090 + Tesla V100 | four on the splitter, the GTX 1070 Ti in the chipset slot (PCIe 3.0 x4) | 580.178.04, closed | works with limits: 0 wrong with 32 MiB buffers, 3 of 20 directions stopped with 64 MiB; 375 tokens/s, against 784 on the RTX 3090 + Tesla V100 alone, every card power-capped | [memory sharing](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#memory-sharing-every-pair-every-word-checked), [NCCL](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#nccl-one-ring-over-three-four-and-five-generations), [llama.cpp](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#llamacpp-qwen38-27b-q8_0-across-them) |

## Moved from this page

Each report on this page is now a file of its own in [reports](../../reports/README.md), named after the hardware it ran on. Old links land on its row here.

| Report | Now in |
|---|---|
| <a id="three-to-five-generations-on-a-b550-board-a-splitter-in-the-cpu-slot-works"></a><a id="the-machine"></a><a id="memory-sharing-every-pair-every-word-checked"></a><a id="nccl-one-ring-over-three-four-and-five-generations"></a><a id="llamacpp-qwen38-27b-q8_0-across-them"></a><a id="what-it-shows-and-what-it-does-not"></a>Three to five generations on a B550 board, a splitter in the CPU slot (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_gtx750ti-splitter_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md) |
