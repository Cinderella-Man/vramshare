# Tesla V100 + RTX 3090 with the slots swapped: the Tesla V100 in the x16 slot (works)

**In short:** with the Tesla V100 in the x16 slot and the RTX 3090 behind the chipset, the route through system RAM got
22 to 37 % faster on prompts, and memory sharing lost its lead: llama.cpp's Vulkan backend read prompts 18 % slower with
it (388 against 474 tokens/s), and the NCCL fork's lead over stock NCCL shrank to 5 % or less. On this board the V100
belongs in the x16 slot, with stock NCCL. Every result was right.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Tesla V100-PCIE-32GB in the CPU slot (PCIe 3.0 x16), 32 GB window; RTX 3090 24 GB in the chipset slot (PCIe 3.0 x4), 32 GB window |
| Switches, splitters, cables | none |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; the same llama.cpp builds, scripts and NCCL fork as with [the V100 in the chipset slot](ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md) |
| Who, when | my test rig, 2026-11-26 |

**Result:** both runs are below, each against the other layout on the same day.

**On the way:** nothing failed.

**Not tested:** vLLM and training in this layout.

The runs, as they were first written up:

## Tesla V100 + RTX 3090 with the slots swapped, slower with memory sharing (works)

**In short:** the slot layout decides the gain. With the Tesla V100 in the x16 slot and the RTX 3090 in the x4 chipset
slot, the all-reduce through shared video memory reads prompts 18 % slower than stock llama.cpp and generates at the
same speed. On this board the fastest setup is the V100 on x16 with the all-reduce through system RAM.

| | |
|---|---|
| Cards | Tesla V100 in x16, RTX 3090 in the x4 chipset slot; compared with the layout of the report above |
| Board | the same board |
| Software | the same binary in both layouts, the routes alternated |
| Who, when | my test rig, 2026-11-26 |

**Result:** the runs of the report above had the V100 in the x4 chipset slot and the RTX 3090 in the x16 slot.
Measured again on 2026-11-26 in both layouts, same binary, same day, routes alternated (`-p 512,2048 -n 128 -r 3`,
tokens per second at 2048 / 128):

| Layout | System RAM | Shared video memory |
|---|---|---|
| V100 in the x4 chipset slot, RTX 3090 in x16 (as above) | 347 / 27.8 | **413 / 28.9** (+19 % / +4 %) |
| V100 in x16, RTX 3090 in the x4 chipset slot | **474 / 30.1** | 388 / 30.2 (-18 % / 0 %) |

The V100 is the slower card and sets the pace. On the x4 link, reading the other card's partial results from system
RAM costs it most, and the shared all-reduce avoids those reads. On x16 they are cheap, while its write into the
RTX 3090 then has to cross the RTX 3090's x4 link, so stock llama.cpp is faster.

<a id="the-v100--rtx-3090-with-the-slots-swapped"></a>
## Tesla V100 + RTX 3090 with the slots swapped: the V100 in the x16 slot (the fork's lead shrinks to 5 % or less)

**In short:** with a Tesla V100 and a GeForce card, put the V100 in the x16 slot if you can, and use stock NCCL. With
the V100 there, every route through system RAM got 22 to 37 % faster on prompts, and the fork's lead over stock NCCL
shrank from +29 % to +5 % or less. The fork pays off when the slower card has to sit behind the narrow link.

The numbers [above](ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md#tesla-v100--rtx-3090-all-reduce-and-llamacpp) for this pair are with the V100 in the PCIe 3.0 x4
chipset slot and the RTX 3090 in the x16 CPU slot. A reader asked for the other way round:

| Cards and their slots | Software |
|---|---|
| The RTX 3090 in the chipset slot, the Tesla V100 in the CPU slot (PCIe 3.0 x16) | the same scripts, builds and settings |

**Result:** Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation, in both layouts:

![Tesla V100 + RTX 3090, llama.cpp routes in both slot layouts (prompt 2048 / generation, tokens/s). V100 x4 and RTX 3090 x16 against RTX 3090 x4 and V100 x16: 1 Vulkan through host RAM 347 / 27.9 against 474 / 30.2; 2 Vulkan + VRAMShare 412 / 28.9 against 388 / 30.3; 3 CUDA, llama.cpp's own all-reduce 647 / 34.7 against 787 / 36.2; 4 CUDA + NCCL 720 / 33.2 against 878 / 35.2; 5 CUDA + this fork 932 / 33.1 against 926 / 35.2; 6 llama.cpp-vramshare's changes with NCCL, -ts 3/1, 974-984 / 33.8 against 992-1,037 / 31.6; 7 the same with this fork 1,017-1,028 / 33.7 against 1,033-1,040 / 31.6; 8 the changes at -ts 3/2 925 / 37.3 against 1,035-1,040 / 36.2](../docs/assets/llama-routes-v100-3090-swapped.png)

- **Every route through system RAM gains** (+22-37 % on prompts): the V100, the slower card, now moves its data over
  x16. Routes that copy card to card still cross the RTX 3090's x4 link, so they gain nothing, and **this fork's lead
  over stock NCCL shrinks from +29 % to +5 % or less**.
- **Best in this layout: llama.cpp-vramshare's changes with stock NCCL at `-ts 3/2`, about 1,038 / 36.2**, one
  setting for prompts and chat.

**Checked:** perplexity: the fork identical to stock NCCL chunk for chunk, in both layouts.
