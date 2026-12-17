# GTX 1070 Ti + RTX 2060 + RTX 3090 + Tesla V100: four generations, the GTX 1070 Ti behind the chipset (works)

**In short:** four cards of four generations: three on the CPU's lanes through a splitter, the GTX 1070 Ti behind the
chipset. The NCCL fork checks every pair before using it and gave right results everywhere, 0 wrong in its default
`readback` ordering where `release` let up to 175,296 wrong elements through. Card to card alone it was slower than
stock NCCL (544 against 621-624 tokens/s on prompts); one channel in four card to card and three through system RAM put
it ahead, at 657-658 (+6 %).

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 2060 6 GB, RTX 3090 24 GB and Tesla V100-PCIE-32GB on the splitter, PCIe 3.0 x4 each; GTX 1070 Ti 8 GB in the chipset slot (PCIe 3.0 x4) |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; the NCCL fork, llama.cpp-vramshare |
| Who, when | my test rig |

**Result:** two runs below: the pair check and the orderings, then both routes at once.

**On the way:** below.

**Not tested:** vLLM; the CUDA layer on this set.

The runs, as they were first written up:

<a id="the-pair-check-and-readback-tests"></a>
## GTX 1070 Ti + RTX 2060 + RTX 3090 + Tesla V100: the pair check and `readback`, tested (0 wrong)

**In short:** the fork checks every pair of cards before it uses it. A pair that cannot reach each other now goes
through system RAM, with right results, where it used to give an error or wrong results. With one slow link in the
machine the `release` ordering gave up to 175,296 wrong elements, and the default `readback` gave 0. `readback` costs
little: llama.cpp read prompts at 856-857 tokens per second with it, against 861-862 with `release` (0.5 % less).

| Cards and their slots | Driver |
|---|---|
| Four cards in one machine: a GTX 1070 Ti (Pascal) behind the B550 chipset (PCIe 3.0 x4), and an RTX 2060 (Turing), an RTX 3090 (Ampere) and a Tesla V100 (Volta) on a bifurcation splitter's CPU ports (PCIe 3.0 x4 each) | NVIDIA's closed 580.178.04 |

**Result:**

- **The check** ran on the four pairs NCCL's ring connects, writes and read-backs both ways. All passed. It adds
  about 0.15 s per pair to the start.
- **The fallback**, with one pair refused on purpose (`NCCL_VRAMSHARE_TEST_REFUSE`, a test setting): that pair's two
  connections went `via SHM/direct`, the other six `via VRAM`, 0 wrong. With every pair refused for real (VRAMShare's
  option switched off, so no card can import another's memory): the warning names the cause, everything goes through
  system RAM at stock NCCL's speed, 0 wrong. Before this change the first was a hard error at the first large
  all-reduce, and a pair behind one chipset gave wrong results without any error.
- **Why `readback` for every pair.** `release` goes wrong whenever any link that carries peer writes is slow, also on
  pairs whose own links are fast. With the RTX 2060's port held at 2.5 GT/s and every other link at 8 GT/s, all
  card to card, 64 KiB-4 MiB x 3,000, f32:

  | Orderings | Wrong elements |
  |---|---|
  | four cards, `readback` on the 2060's two pairs, `release` on the other two | 175,296 / 90,144 / 114,204 (3 runs) |
  | four cards, `readback` on every pair | **0 / 0 / 0** |
  | RTX 3090 + V100 (both at 8 GT/s), `release`, while another program sends through the slow port | **25,376** |
  | the same RTX 3090 + V100, `release`, alone | 0 |
  | RTX 2060 + RTX 3090 (the slow pair), `release` / `readback` | 10 of 10 short runs wrong / 0 |

  A program cannot see what other programs send through the machine, so no check inside the fork can make `release`
  safe. Use it only where every card's link runs at 8 GT/s and x4 or wider and nothing sends through a slower one;
  with `release` set on a pair whose own link is slow, the fork warns.
- **What `readback` costs**: little. RTX 3090 + V100 on CPU lanes (x4 each), Qwen3.8-27B Q8_0, prompt 2048, tokens/s,
  2 rounds: stock NCCL 819-831, the fork with `release` 861-862, with `readback` 856-857 (0.5 % less); generation 32.2
  with every route. `all_reduce_perf` was the same for both orderings (2.07-2.08 GB/s at 128 MiB). The 4 bytes read
  back per step are far from what stopped a V100 behind a chipset (bursts of 1 MiB:
  [troubleshooting](../docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
- **Links between bursts**: a GeForce card runs its link at 2.5 GT/s when idle. With a program running, the links in
  use stayed at 8 GT/s through 3-second pauses (sampled four times a second), and `release` held across them
  (0 wrong): an idle card's slow link only matters once it carries traffic.

<a id="both-routes-at-once-on-cpu-lanes"></a>
## GTX 1070 Ti + RTX 2060 + RTX 3090 + Tesla V100: both routes at once on CPU lanes (prompts 5-6 % faster)

**In short:** on these four cards the card-to-card route alone was slower than stock NCCL: llama.cpp read prompts at
544-545 tokens per second against 621-624. Sending one channel in four card to card and three through system RAM put
the fork ahead, at 657-658 (+6 %). On the RTX 3090 + Tesla V100 pair the same mix gave 869-872 against 821-831
(+5 %). Generation was the same on every route.

**The machine:** the same four cards as [above](#the-pair-check-and-readback-tests) (GTX 1070 Ti, RTX 2060, RTX 3090,
V100, PCIe 3.0 x4 each).

**Result:**

- llama.cpp-vramshare, Qwen3.8-27B Q8_0, `-sm tensor -ub 2048`, prompt 2048 tokens/s (2 rounds); generation was the
  same on every route (20.1-20.6 on four power-capped cards, 32.1-32.3 on the pair):

  | | four cards (`-ts 4/3/16/23`, power-capped) | RTX 3090 + V100 (`-ts 12/15`) |
  |---|---|---|
  | stock NCCL | 621-624 | 821-831 |
  | stock NCCL, four channels | 644 | 824 |
  | the fork, card to card only | 544-545 | 856-861 |
  | **the fork, mix `1:3`, four channels** | **657-658 (+6 % over stock)** | **869-872 (+5 %)** |

- `all_reduce_perf` at 128 MiB, GB/s (busbw):

  | | four cards | RTX 3090 + V100 |
  |---|---|---|
  | stock NCCL | 2.10 | 2.07-2.14 |
  | stock NCCL, `NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4` | 2.14 | 2.21 |
  | the fork, card to card only | 1.43 | 2.08 |
  | the fork, mix `1:1` (two channels) | 1.92 | 2.17 |
  | **the fork, mix `1:3` with four channels** | **2.15** | **2.24** |
  | the fork, mix `3:1` with four channels | 1.64 | 2.06 |

- **The card-to-card route is bandwidth-bound here, not latency-bound**: NCCL's buffer size (4-16 MiB, so fewer
  copies and fewer start costs) and channel count (1-4) changed nothing (four cards 1.42-1.45 GB/s, two 2.06-2.11).

**Checked:** every result.

- **Correct**: the back-to-back test through the mix on four cards, 4-32 MiB x 300, f32 and bf16, 0 wrong; perplexity
  identical chunk for chunk to stock NCCL **with four channels** (6.0012; with two channels both give 5.9937: four
  channels sum in another order, in stock NCCL too).
