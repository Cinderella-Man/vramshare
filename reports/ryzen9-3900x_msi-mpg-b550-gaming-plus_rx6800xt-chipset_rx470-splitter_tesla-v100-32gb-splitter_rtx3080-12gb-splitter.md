# Radeon RX 6800 XT + Radeon RX 470 + Tesla V100 + RTX 3080: two AMD cards in one job (works with limits)

**In short:** two AMD cards of two generations and two NVIDIA cards trained together in PyTorch, in each of the nine
mixes of the four with an AMD card in them, and vLLM ran one model across all of a mix's cards in every one. Every check
was right. Each AMD card wrote straight into the NVIDIA cards' memory, the RX 6800 XT also from behind the chipset; the
two AMD cards talked to each other through system RAM. The RX 470 needs a slot wired to the CPU for PyTorch and vLLM.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Radeon RX 6800 XT 16 GB in the chipset's x4 slot; Tesla V100 32 GB, RTX 3080 12 GB and Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; 8 GB of RAM, 850 W supply, power caps V100 124 W, RTX 3080 173 W, RX 470 45 W, RX 6800 XT 239 W |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu with `amdgpu_nv_peer`; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT; the NCCL bridge |
| Who, when | my test rig, 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080"></a>
## Radeon RX 6800 XT + Radeon RX 470 + Tesla V100 + RTX 3080: two AMD cards in one job (works with limits)

**In short:** two AMD cards of two generations and two NVIDIA cards trained together in PyTorch through VRAMShare's
NCCL bridge, in each of the nine mixes of the four that have an AMD card in them, and vLLM ran one model across all of
a mix's cards in every one. Every check was right in every mix (the RX 470's DDP weights one float32 rounding step
from the others'). Each AMD card wrote straight into the NVIDIA cards' memory, the RX 6800 XT also from a slot behind
the chipset; the two AMD cards talked to each other through system RAM. The limits: the RX 470 needs a slot wired to the CPU for PyTorch and
vLLM, a DDP step with both AMD cards took three to four and a half times as long as with the RX 6800 XT alone, and
vLLM on the 4 GB RX 470 needs the small-card settings.

| | |
|---|---|
| Cards | Radeon RX 6800 XT 16 GB in the chipset's x4 slot; Tesla V100 32 GB, RTX 3080 12 GB and Radeon RX 470 4 GB in the CPU's x16 slot through an x4x4x4x4 splitter, PCIe 3.0 x4 each |
| Board | MSI B550 board, Ryzen 9 3900X, 8 GB of RAM, 850 W supply: power caps V100 124 W, RTX 3080 173 W, RX 470 45 W, RX 6800 XT 239 W (581 W) |
| Software | NVIDIA's closed driver 580.178.04 with VRAMShare's `nvidia-drm`; amdgpu with `amdgpu_nv_peer`; PyTorch 2.14.1 (CUDA) on the NVIDIA cards, AMD's PyTorch 2.15 image on the RX 6800 XT, this project's gfx803 image (PyTorch 2.14.0) on the RX 470; vLLM 0.35 on every card (the V100 under volta-forever, the RX 6800 XT in this project's gfx1030 build, the RX 470 in the gfx803 image) |
| Who, when | my test machine, 2026-12-10 |

**Result:** the same checks as [every mix](ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-every-mix) of the four-card set, one job per mix: the bridge's
test suite, PyTorch's distributed operations, DDP and FSDP2 (the parameters compared across the cards after training),
and vLLM pipeline parallel with Qwen3-0.6B (four prompts of 128 tokens, the tokens compared with one card's).

| Cards | Bridge tests | PyTorch operations | DDP | FSDP2 | vLLM pipeline parallel |
|---|---|---|---|---|---|
| Tesla V100 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 189 ms a step | identical, 195 ms a step | 49-51 tokens/s (two runs); 3 prompts of 4 as one card's** |
| RTX 3080 + RX 470 | 106 a card, 0 failed | 472 a card, 0 failed | equal*, 181 ms | identical, 193 ms | 50 tokens/s; 3 of 4** |
| Tesla V100 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 98 ms | identical, 138 ms | 46 tokens/s; all 4 as one card's |
| RTX 3080 + RX 6800 XT | 106 a card, 0 failed | 472 a card, 0 failed | identical, 92 ms | identical, 138 ms | 48 tokens/s; 3 of 4** |
| V100 + RTX 3080 + RX 470 | 110 a card, 0 failed | 516-520 a card, 0 failed | equal*, 262 ms | identical, 382 ms | 45 tokens/s; all 4 |
| V100 + RTX 3080 + RX 6800 XT | 110 a card, 0 failed | 516-520 a card, 0 failed | identical, 151 ms | identical, 338 ms | 44 tokens/s; 3 of 4** |
| V100 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 421 ms | identical, 563 ms | 39 tokens/s; 3 of 4** |
| RTX 3080 + RX 6800 XT + RX 470 | 111 a card, 0 failed | 516-520 a card, 0 failed | equal*, 413 ms | identical, 557 ms | 42 tokens/s; 3 of 4** |
| All four | 115 a card, 0 failed | 560-567 a card, 0 failed | equal*, 440 ms | identical, 737 ms | 36 tokens/s; 3 of 4** |

\* The RX 470's parameters differed from the other cards' by at most 7.45e-9, which is 2^-27: one step in the last bit
of a float32 number between 0.0625 and 0.125. The RX 6800 XT and the NVIDIA cards matched exactly, and FSDP2's
parameters matched exactly on all of them. Most likely the RX 470's own arithmetic in the optimizer step rounds one
value differently; not traced further.
\** The fourth prompt is not stable on one card (it takes either of two words at one point; the V100 alone gave both in
different runs). Every vLLM job with the RX 470 in it ran with the small-card values (below, "On the way"), every rank
exited cleanly.

- Every mix's log names the route `transport vram` between each AMD and each NVIDIA card (AMD to NVIDIA into the
  NVIDIA card's memory, NVIDIA to AMD through system RAM), the RX 6800 XT behind the chipset too. With both AMD cards
  in a job, rank 0 says "the 2 AMD cards talk among themselves through system RAM": RCCL has no build for the RX 470,
  so the bridge combines the two AMD cards' data in system RAM.
- A DDP step took about twice as long with the RX 470 in place of the RX 6800 XT (189 against 98 ms beside the V100),
  and 2.9-4.5 times as long with both AMD cards as with the RX 6800 XT alone: the RX 470 is slow at the math and was
  capped at 45 W here, and with both AMD cards each step also goes through system RAM between them. The test model is
  small (42 million parameters); these times show the runs, not a speed to expect.
- vLLM ran with `MEM_SWAP=3500M` (8 GB of RAM): up to 2.7 GB of swap used with four cards. No driver error and no GPU
  fault in any mix.

**On the way:**

- **The RX 470 on the splitter:** no link on ports 1 and 2 in four boots, with three other cards on the splitter (also
  after the BIOS's Gen2-then-Gen3 round); it came up at once on port 4. NVIDIA cards linked on ports 1 and 2
  ([troubleshooting](../docs/troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)).
- **The RX 470 behind the chipset:** it came up there, but ROCm skipped it (`kfd: skipped device 1002:67df, PCI rejects
  atomics`), so PyTorch and vLLM did not see it. The RX 6800 XT in the same slot was fine
  ([troubleshooting](../docs/troubleshooting.md#an-rx-400500-card-is-missing-from-pytorch-and-rocm-pci-rejects-atomics)).
- **Each AMD card's container sees only its own card now**, and each image gets the bridge built in it. With every card
  visible, this project's gfx803 image found no card at all beside the RX 6800 XT; a bridge built in one image did not
  load in the other (`run-group.sh`, `run-pair.sh`;
  [troubleshooting](../docs/troubleshooting.md#two-amd-cards-of-two-families-a-rank-finds-no-card-or-the-bridge-does-not-load)).
- **vLLM on the RX 470** first found no room for its cache: at vLLM's default memory share (0.6), and again at 0.92 with
  vLLM sizing the cache itself (1.3 GB left after the model). With the small-card values of
  [the AMD guide](../docs/amd.md#pytorch-and-vllm-step-4) (`--blocks 128 --max-batched 1024`, the RX 470's share 0.92 through
  `run-group.sh`'s new `XMEM_AMD_<i>`) it ran.

**Not tested:** the cards' speed against system RAM in this layout; vLLM's tensor parallel; two AMD cards of the same
family; an RX 400/500 card beside an RX 6000 card with `XCCL_TRANSPORT=vram2`.
