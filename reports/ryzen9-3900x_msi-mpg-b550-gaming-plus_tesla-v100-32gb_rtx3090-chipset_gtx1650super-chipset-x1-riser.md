# Tesla V100 + RTX 3090 + GTX 1650 SUPER, two of them behind the chipset (works with limits)

**In short:** three generations in one machine, two of them behind the B550 chipset: the RTX 3090 in the x4 slot, the
GTX 1650 SUPER on an x1 riser. The Tesla V100 on the CPU's lanes shares memory with each of them, but the two chipset
cards cannot reach each other: every word is lost, with no error. The GTX 1650 SUPER works at what its riser carries,
0.21 GB/s. On the V100 + GTX 1650 SUPER pair the NCCL fork read prompts 32 % faster than stock NCCL (105 against 80
tokens/s), and far slower than the V100 alone.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Tesla V100-PCIE-32GB in the CPU slot (PCIe 3.0 x16); RTX 3090 24 GB in the chipset's x16-size slot (PCIe 3.0 x4); GTX 1650 SUPER 4 GB (TU116) on a USB-cable x1 riser in a chipset x1 slot |
| Switches, splitters, cables | a USB-cable x1 riser for the GTX 1650 SUPER |
| Software | NVIDIA's closed 580.178.04 (GSP on for the two newer cards) with VRAMShare's `nvidia-drm`; Ubuntu's CUDA 12.4, llama.cpp-vramshare, NCCL 2.32.6 and the NCCL fork |
| Who, when | my test rig, 2026-11-27 |

**Result:** two runs below: copies between every pair, and llama.cpp and the NCCL fork. The same three cards on a
splitter, where all six directions work: [that
report](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1650super-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md).

**On the way:** two cards behind one AMD B550 chipset cannot reach each other
([troubleshooting](../docs/troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)). On
the V100 + GTX 1650 SUPER pair the fork's `release` ordering let wrong values through; `readback`, the default now, gave
none (below).

**Not tested:** vLLM.

The runs, as they were first written up:

<a id="v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine"></a>
## Tesla V100 + GTX 1650 SUPER + RTX 3090, three cards in one machine (works with limits)

**In short:** the first GTX 1650 SUPER with VRAMShare works, at whatever its link carries: 0.21 GB/s on a USB-cable
riser. With two of the three cards behind the chipset, those two cannot share memory with each other, and the Tesla
V100 on the CPU's lanes works with each of them. With all three cards on a splitter in the CPU slot, all six
directions work at 3.30 GB/s.

| | |
|---|---|
| Cards | three generations at once (2026-11-27): the Tesla V100 in the CPU slot (PCIe 3.0 x16), an RTX 3090 in the chipset's x16-size slot (PCIe 3.0 x4), and a **GTX 1650 SUPER** (TU116, 4 GB, its window 256 MB at most) on a USB-cable [riser](../docs/glossary.md#riser-oculink-bifurcation-splitter) in one of the chipset's x1 slots |
| Board | the same board as the reports above: B550 board, Ryzen 9 3900X |
| Software | the same driver, closed 580.178.04, in its default load (the GSP on for the two newer cards) |
| Who, when | my test rig, 2026-11-27 |

**Result:** the default driver load (the GSP on for the two newer cards), 64 MiB, every word checked:

| Direction | Copies into the other card | Reads from it |
|---|---|---|
| V100's memory, 1650 SUPER's copy engine | 0.21 GB/s | 0.19 GB/s |
| 1650 SUPER's memory, V100's copy engine | 0.21 GB/s | 0.20 GB/s |
| V100's memory, 3090's copy engine | 3.27 GB/s | 2.57 GB/s |
| 3090's memory, V100's copy engine | 2.96 GB/s | 1.12 GB/s |

All four directions at once for 60 seconds, 64 MiB blocks with random pauses: **0 wrong in 47.9 GB checked** (0.90 +
1.95 GB/s on the RTX 3090 pair, 0.17 + 0.20 GB/s on the GTX 1650 SUPER pair), nothing in the kernel log. The first
TU116 with VRAMShare: it works, at whatever its link carries.

**The same three cards on CPU lanes** (the board rebuilt the same day with a x16 -> 4 x x4 Gen 3 bifurcation splitter
in the CPU slot, the board's lane setting x4x4x4x4 and its speed Gen3): each card on its own CPU port at PCIe 3.0 x4.
**All six directions work, the RTX 3090 <-> GTX 1650 SUPER pair included: 3.30 GB/s writes and 3.28-3.31 GB/s reads
every way, 0 wrong; all six at once for 60 seconds, 196 GB checked, 0 wrong**, no link errors on the splitter's cables.

The NCCL fork on the V100 + GTX 1650 SUPER, one ring over all three, and llama.cpp across all three cards:
[nccl.md](#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090).

**On the way:** two things to know about the first setup, and one about the splitter.

- **The riser needs the link held at 2.5 GT/s**, or the card
  [falls off the bus](../docs/glossary.md#falls-off-the-bus) (it stops answering until a reboot) when the driver starts it
  ([troubleshooting](../docs/troubleshooting.md#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it)).
  At 2.5 GT/s x1 it carries about 0.25 GB/s each way, and that is the ceiling for everything above with this card.
- **The RTX 3090 and the GTX 1650 SUPER cannot share memory with each other**: both sit behind the chipset, which does
  not pass traffic between its own slots
  ([troubleshooting](../docs/troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
  The V100, on the CPU's lanes, works with each of them.
- **The splitter needs the board's lane setting and speed set as above.** With the defaults the board found no card
  behind the splitter at all: no picture, its VGA debug light on.

<a id="three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090"></a>
## Tesla V100 + GTX 1650 SUPER + RTX 3090: three generations in one machine (works, not faster)

**In short:** three cards of three generations ran one model together, with the right answers, but the third card
only cost speed. With two of the cards behind the chipset the fork cannot run all three: use stock NCCL there. On the
Tesla V100 + GTX 1650 SUPER pair the fork read prompts 32 % faster than stock NCCL (105 against 80 tokens per
second), and far slower than the V100 alone (715). With every card on its own CPU link the fork ran one ring over all
three, and was slower than stock NCCL (405 against 460).

| Cards and their slots | Driver and software | When |
|---|---|---|
| A Tesla V100 (Volta) in the CPU slot (PCIe 3.0 x16), an RTX 3090 (Ampere) in the chipset's x16-size slot (PCIe 3.0 x4), and a GTX 1650 SUPER (Turing, TU116, 4 GB) on a USB-cable x1 riser in a chipset x1 slot, held at 2.5 GT/s ([troubleshooting](../docs/troubleshooting.md#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it)), so about 0.25 GB/s each way | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; built with Ubuntu's CUDA 12.4 for `sm_70;75;86` | 2026-11-27 |
| The same three cards on a bifurcation splitter in the CPU slot (x16 -> 4 x x4, Gen 3; the board's lane setting x4x4x4x4 and its speed Gen3): each card on its own CPU port at PCIe 3.0 x4, nothing behind the chipset | the same | the same day |

**The first layout: the fork cannot run all three.** NCCL's ring on three cards uses every pair, and the RTX 3090
and the GTX 1650 SUPER, both behind the chipset, cannot reach each other at all
([troubleshooting](../docs/troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)). With
all three cards, use stock NCCL (shared memory in system RAM), which never needs one card to reach another.

**Result on the Tesla V100 + GTX 1650 SUPER pair** (both reached through the CPU; `CUDA_VISIBLE_DEVICES` hiding the
3090). llama.cpp-vramshare, Qwen3.8-27B UD-Q3_K_XL split 1:11 (the 1650 SUPER's 4 GB):

| Tokens/s, prompt 2048 / generation | V100 alone | V100 + 1650 SUPER, NCCL | V100 + 1650 SUPER, this fork |
|---|---|---|---|
| llama-bench | 715 / 33.9 | 80 / 21.5 | **105 / 21.5** |
| llama-server, MTP 3 | | 19.9 | 19.9 |
| llama-server, DFlash2 draft | | 23.5 | 23.4 |

The fork is 32 % ahead of stock NCCL on prompts, but any split over a 0.25 GB/s riser is far slower than the V100
alone: like the GTX 750 Ti, a coverage result.

**Checked on the pair:**

- The transport comes up (`VRAMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 1650 SUPER`, connections `via VRAM`).
- With `NCCL_VRAMSHARE_ORDER=readback` and `NCCL_VRAMSHARE_SPLIT_BYTES=4194304`: the back-to-back test card to card
  (64 KiB-4 MiB x 3,000) and through the two lanes (4-16 MiB x 300), f32 and bf16, **0 wrong**.
- `all_reduce_perf` with every result checked, 0 wrong (0.13 GB/s for stock NCCL, 0.18-0.19 GB/s for the fork: the
  riser's limit).
- Perplexity **identical** to stock NCCL chunk for chunk. `llama-server` with MTP 3 and with a DFlash2 draft,
  **every answer identical** to stock NCCL (5 of 5 each, with the same drafted and accepted counts).

**On the way, on the pair:** **`release` ordering let wrong values through on every run**: up to 6.5 % of the
elements at 64-256 KiB, on both cards. **`readback`: 0 wrong** in every check above. A likely reason is the slow link,
which widens the gap between the data landing and the "data ready" mark; the V100 + RTX 3090 at x4 never showed it.

**Result with all three generations in one llama.cpp process** (stock NCCL through system RAM for CUDA, system RAM
for Vulkan; the RTX 3090 at its stock 350 W), Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation:

| Route | RTX 3090 + V100 | RTX 3090 + GTX 1650 SUPER + V100 |
|---|---|---|
| CUDA + NCCL, tensor split (`-ts 12/15`, `12/1/15`) | 844 / 33.1 | 75 / 19.1 |
| CUDA, layer split | 1,268 / 25.3 | 558 / 22.9 |
| Vulkan through system RAM, tensor split | 441 / 29.0 | 47 / 13.2 |
| Vulkan, layer split | | 468 / 9.0 |

It runs, and the answers hold: perplexity over 8 chunks 5.9998 on three cards against 5.9984 on two (CUDA; another
order of summing), 6.0008 on Vulkan. Nothing in the kernel log. The third card only costs speed here, because every
all-reduce waits for its 0.25 GB/s riser. An outside report on an Intel board found three cards slower than two as
well.

**Result with the same three cards on CPU lanes: one ring across three generations** (with the other sets, GTX 1070
Ti or GTX 750 Ti + RTX 3090 + V100, and a ring over four generations, in
[three-generations.md](../docs/results/three-generations.md)). The same day the board was rebuilt with the splitter of the second row
above. Now every pair reaches every other (memory sharing 3.30 GB/s each way, all six directions at once 196 GB
checked, 0 wrong), and the fork builds one ring over Turing, Ampere and Volta
(`VRAMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 1650 SUPER`, `1 = ... RTX 3090`, `2 = Tesla V100`, six
connections `via VRAM`):

- **Correct**: the back-to-back test card to card and through the two lanes, f32 and bf16, 0 wrong.
  `all_reduce_perf` over three cards, every result checked, 0 wrong. Perplexity identical to stock NCCL chunk for
  chunk. `llama-server` with MTP 3 and with the DFlash2 draft, every answer identical (5 of 5 each).
- **`release` held here too** (0 wrong, 3,000 all-reduces per size): on the slow riser it failed, at x4 it did not.
- **But not faster**: with every card on its own CPU link, NCCL's route through system RAM is the better one.

  | Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation | stock NCCL | this fork |
  |---|---|---|
  | `all_reduce_perf`, three cards, 8-128 MiB | 2.33-2.38 GB/s | 1.51-1.54 GB/s (`readback` or `release`) |
  | RTX 3090 + V100 | 838 / 32.2 | 857 / 32.1 |
  | all three | **460 / 30.8** | 405 / 30.8 |

  One pair alone copies at 3.30 GB/s, but in a ring every card sends and receives at once, and all the card-to-card
  traffic turns at the CPU (about 1.5 GB/s per card here), while each card's own x4 link to system RAM carries the
  shared-memory route at 2.4. **The fork pays off where a card's path to system RAM is the bottleneck** (a card in a
  chipset slot: +29 % on the V100 + RTX 3090), **not when every card has CPU lanes**: measure both on your machine.

**Since then:** two later changes moved that last line. The fork can read across instead of writing, and two cards on
CPU lanes gained that way ([read or write mode](../docs/results/nccl.md#read-or-write-mode-chosen-by-the-fork)). A mix of both routes put
the fork ahead on four cards ([both routes at once](ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-chipset_rtx2060-splitter_rtx3090-splitter_tesla-v100-32gb-splitter.md#both-routes-at-once-on-cpu-lanes)). This page has no later run
of this three-card ring.
