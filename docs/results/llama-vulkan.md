# Results: llama.cpp's Vulkan backend with memory sharing

- **What you find here:** one model split across two cards in llama.cpp's
  [Vulkan](../glossary.md#cuda-and-vulkan) backend, measured twice on each set of cards: with the cards exchanging
  their results through [system RAM](../glossary.md#system-ram), as llama.cpp does it, and through shared
  [video memory](../glossary.md#vram-video-memory). Tokens per second, and a check that both give the same results.
- **In short:** the results are identical on every set, and the gain depends on the cards and their slots. On a Tesla
  V100 + RTX 3090 with the Tesla V100 in the narrow slot, a 27B model reads prompts 18 % faster and generates 3.5 %
  faster. With the slots swapped it reads prompts 18 % slower. On an RTX 2060 + RTX 3060 the speed is the same within
  1-4 %. The main limit: on the Tesla V100 + RTX 3090, llama.cpp's CUDA backend built with NCCL is faster than both
  Vulkan routes.
- **Who it is for:** you run llama.cpp's Vulkan backend across two cards, or you want to check the number behind a
  claim. For llama.cpp's CUDA backend, PyTorch and vLLM, read [nccl.md](nccl.md).
- **Where the reports are:** each report of this page is now a file of its own in [reports](../../reports/README.md), named after the machine's hardware (CPU, board, cards and their slots); the table below links them.

How the model is split: llama.cpp's [tensor parallel](../glossary.md#tensor-parallel-tensor-split-layer-split)
(`-sm tensor`) puts a share of every layer on each card. After each layer the cards add up their partial results, an
[all-reduce](../glossary.md#all-reduce). Every report compares that all-reduce through shared video memory
(`GGML_VK_ALLREDUCE_P2P=1`) against system RAM. Layer split is the other way to split a model: each card holds whole
layers. In the tables, "upstream" is llama.cpp as published, with the all-reduce through system RAM, and "patched
build, variable unset" is the changed llama.cpp without that variable. Perplexity is a score of the model's output on
a text: the same number means the same results.

## The reports

| Cards and their slots | Driver | Outcome | Report |
|---|---|---|---|
| Tesla V100 (x4 chipset slot) + RTX 3090 (x16 slot) | 580, closed | works: prompts +18 %, generation +3.5 % on a 27B model; the CUDA backend built with NCCL is faster | [Tesla V100 + RTX 3090](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md#tesla-v100--rtx-3090-v6) |
| Tesla V100 (x16 slot) + RTX 3090 (x4 chipset slot): the slots swapped | 580, closed | works, but slower: prompts -18 %, generation the same | [the slots swapped](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset.md#tesla-v100--rtx-3090-with-the-slots-swapped-slower-with-memory-sharing-works) |
| RTX 2060 (chipset slot, PCIe 3.0 x4) + RTX 3060 (CPU slot, PCIe 4.0 x16) | 580.178.04, 595.99.02 and 615.71.09, open | works, no gain: the same speed within 1-4 % | [RTX 2060 + RTX 3060](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset.md#rtx-2060--rtx-3060-on-driver-615-d4) |

## Moved from this page

Each report on this page is now a file of its own in [reports](../../reports/README.md), named after the hardware it ran on. Old links land on its row here.

| Report | Now in |
|---|---|
| <a id="tesla-v100--rtx-3090-v6"></a><a id="tesla-v100--rtx-3090-the-tesla-v100-in-the-x4-chipset-slot-works"></a>Tesla V100 + RTX 3090, the Tesla V100 in the x4 chipset slot (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md) |
| <a id="tesla-v100--rtx-3090-with-the-slots-swapped-slower-with-memory-sharing-works"></a>Tesla V100 + RTX 3090 with the slots swapped, slower with memory sharing (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset.md) |
| <a id="rtx-2060--rtx-3060-on-driver-615-d4"></a><a id="rtx-2060--rtx-3060-on-drivers-580-595-and-615-no-faster-with-memory-sharing-works"></a><a id="llamacpp-on-each-driver"></a>RTX 2060 + RTX 3060 on drivers 580, 595 and 615, no faster with memory sharing (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset.md) |
