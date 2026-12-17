# Radeon RX 6800 XT + RTX 3080 + Tesla V100 + RTX 2060: four cards in one job (works with limits)

**In short:** three NVIDIA cards of three generations and an AMD card trained together in one PyTorch job through
VRAMShare's NCCL bridge, with identical weights on all four. A full fine-tune of Qwen3-1.7B ran as a pipeline across
them where the V100 alone ran out of memory, and llama.cpp ran a 42 GB model no card or pair here holds. Every mix of
the four (seven) passed the same checks. On a small test model four cards trained slower than one.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 2060 6 GB, Tesla V100 32 GB, RTX 3080 12 GB and Radeon RX 6800 XT 16 GB, all four on the splitter, PCIe 3.0 x4 each; 8 GB of RAM, 850 W supply, power caps 125 / 114 / 160 / 239 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu with `amdgpu_nv_peer`; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT; the NCCL bridge |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060"></a>
## Radeon RX 6800 XT + RTX 3080 + Tesla V100 + RTX 2060: four cards in one job (works with limits)

**In short:** three NVIDIA cards of three generations and an AMD card trained together in one PyTorch job through
VRAMShare's NCCL bridge, with identical weights on all four. A full fine-tune of Qwen3-1.7B ran as a pipeline across
them, where the V100 alone (32 GB) ran out of memory. Stock llama.cpp ran a 42 GB model that no card or pair here
holds. Every mix of the RX 6800 XT with one, two or all three NVIDIA cards (seven in all) passed the same checks, the
AMD card writing straight into the NVIDIA cards' video memory in each ([every mix](#four-cards-every-mix)). The
limits: on this small test model four cards trained slower than one card alone, PyTorch's own pipelining
needs the same PyTorch version on every card, and vLLM across all four (the V100 through volta-forever) needs swap
beside this machine's 8 GB of RAM.

| | |
|---|---|
| Cards | RTX 2060 6 GB, Tesla V100 32 GB, RTX 3080 12 GB, Radeon RX 6800 XT 16 GB: all four in the CPU's x16 slot through an x4x4x4x4 splitter, PCIe 3.0 x4 each |
| Board | MSI B550 board, Ryzen 9 3900X, 8 GB of RAM, 850 W supply: power caps 125 / 114 / 160 / 239 W (the RX 6800 XT goes no lower than 239 W) |
| Software | NVIDIA's closed driver 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT; the NCCL bridge (the NVIDIA cards among themselves through the NCCL fork); llama.cpp `64aa64d1d` (Vulkan) |
| Who, when | my test machine, 2026-12-10 |

**Result:**

- The bridge's test suite: 114 checks on every card, 0 failed. PyTorch's distributed operations: 560-567 on each card,
  0 failed.
- DDP and FSDP2 across all four: the parameters identical on every card after training. DDP took 190 ms a step (104 ms
  with bf16 gradients), FSDP2 279 ms. The test model is small (42 million parameters), and its gradients cross four
  PCIe x4 links every step, so four cards here were slower than the V100 alone (18,188 rows a second against 1,346).
  These runs check that the training is right.
- A full fine-tune of Qwen3-1.7B as a pipeline (`examples/train_pipe.py`): the layers shared by each card's speed and
  memory (V100 6, RTX 2060 4, RTX 3080 11, RX 6800 XT 7 and the output layer), 1,843 tokens a second, every card within
  its memory (the RX 6800 XT at 13.8 of 16 GB). The same run on the V100 alone ran out of memory.
- llama.cpp (stock, Vulkan on all four, split by layer): Flint Preview Q8_0 (42.3 GB, a mixture-of-experts model) read
  a 512-token prompt at 811 tokens a second and generated at 14 (`llama-bench`); in `llama-server` it answered
  correctly at 11-14. A model that fits two cards runs slower on four: Qwen3.8-27B UD-IQ4_XS generated at 8 against
  32 on the RTX 3080 + RX 6800 XT alone.
- No driver error and no GPU fault in any of it.

<a id="four-cards-every-mix"></a>
**Every mix:** the RX 6800 XT with each combination of the three NVIDIA cards, one job per mix, the same checks in
each, one run each (2026-12-10, 16:04-16:20): the bridge's test suite (`tests/group_test`), PyTorch's distributed
operations (`examples/torch_check.py`), DDP and FSDP2 (`examples/train_check.py`, the parameters compared across the
cards after training), and vLLM pipeline parallel with Qwen3-0.6B (`examples/vllm_pair.py`, four prompts of 128
tokens, the tokens compared with one card's; the V100 through `examples/vf-rank.sh`). Every mix's log names the route
`transport vram`: the AMD card writes straight into the NVIDIA cards' video memory; the other way goes through system
RAM.

| NVIDIA cards beside the RX 6800 XT | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| RTX 2060 | 106 a card, 0 failed | 472 a card, 0 failed | identical, 85 ms a step | identical, 117 ms a step | 46 tokens/s; 3 prompts of 4 as one card's* |
| Tesla V100 | 106 a card, 0 failed | 472 a card, 0 failed | identical, 86 ms | identical, 120 ms | 46 tokens/s; all 4 as one card's |
| RTX 3080 | 106 a card, 0 failed | 472 a card, 0 failed | identical, 72 ms | identical, 115 ms | 49 tokens/s; 3 of 4* |
| RTX 2060 + Tesla V100 | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 176 ms | identical, 339 ms | 43 tokens/s; all 4 |
| RTX 2060 + RTX 3080 | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 177 ms | identical, 335 ms | 45 tokens/s; 3 of 4* |
| Tesla V100 + RTX 3080 | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 171 ms | identical, 326 ms | 46 tokens/s; all 4 |
| RTX 2060 + Tesla V100 + RTX 3080 | 114 a card, 0 failed | 560-567 a card, 0 failed | identical, 191 ms | identical, 277 ms | 41 tokens/s; all 4 |

\* The fourth prompt is not stable on one card: it takes either of two words at one point (fp16; the V100 alone gave
both in different runs); in these mixes it took the other word than the one-card run did. The step times are of the small
test model (42 million parameters) across PCIe 3.0 x4 links: they show the runs, not a speed to expect. vLLM ran
with `MEM_SWAP=3500M` in every mix (this machine has 8 GB of RAM): 0.4-0.9 GB of swap used at the peak with two
cards, 2.1-2.2 GB with three, 3.3 GB with four. No driver error and no GPU fault in any mix.

**On the way:**

- PyTorch's own pipelining (`torch.distributed.pipelining`) hung at its start for 10 minutes: the AMD side ran PyTorch
  2.15 (AMD's image), whose pipelining begins with an all-reduce among the ranks that PyTorch 2.14 (the NVIDIA cards)
  never joins. With PyTorch 2.14 on every card (the RX 6800 XT in the image `tools/vllm-rocm-build` of [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/tools/vllm-rocm-build) makes) and NumPy in the NVIDIA cards' Python
  (2.14's pipelining needs it), `frameworks_check.py pipeline` passed on all four. It now compares the versions first
  and stops at once when they differ
  ([troubleshooting](../docs/troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
- vLLM pipeline parallel across the RTX 2060, RTX 3080 and RX 6800 XT first ran out of the 4.8 GB of RAM the job could
  have: the memory cap stopped one process, and the machine was fine. Three vLLM processes need about 6.6-7.2 GB here.
  With `run-group.sh`'s `MEM_SWAP=3G` (the job may use up to 3 GB of the swap file beside its RAM cap) it ran, twice:
  Qwen3-0.6B at 44-45 tokens a second, 1.9-2.5 GB of swap at the peak, no process stopped. Three of the four prompts
  gave the same tokens as the RTX 2060 alone; the fourth took another word at some point, the same way in both runs
  (the cards' fp16 arithmetic differs).
- vLLM across all four, the V100 too: vLLM's CUDA 13 build has no code for a V100, so its process ran under
  [volta-forever](https://github.com/nbald/volta-forever) (its `main` at `2cd5e9b`), started by
  `examples/vf-rank.sh` as that card's `CUDA_PY_<i>`. The V100 alone: 61-68 tokens a second in three runs. Pipeline
  parallel across the RTX 2060, V100, RTX 3080 and RX 6800 XT, two runs: every prompt's tokens the same as one card's,
  41 tokens a second, prompts at 7,700-8,600, no process stopped. Four vLLM processes needed about 8 GB here: the job
  ran with `MEM_SWAP=3500M` and used up to 3.4 GB of it, so this machine has almost no room left; more RAM is the
  better answer. (The fourth prompt above is not stable on any one card: the V100 alone gave both variants in different
  runs.)
- The RX 6800 XT's power cap goes no lower than 239 W, so the NVIDIA cards took lower caps to stay within the 850 W
  supply.

**Not tested:** two AMD cards together; a card behind the chipset in this set; vLLM's tensor parallel across all four;
speed with the cards uncapped.
