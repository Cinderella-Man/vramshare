# Tesla V100 + RTX 3090 on a splitter, RTX 2060 behind the chipset (works)

**In short:** no pair of these three cards can use CUDA P2P on NVIDIA's closed driver 580. With VRAMShare, NVIDIA's own
NCCL went card to card through the CUDA layer and llama.cpp read prompts 13 % faster than through system RAM. The NCCL
fork, a process per card, made vLLM read prompts 15.5 % faster on the Tesla V100 + RTX 3090 (vLLM through volta-forever)
and a GPT training step 21 to 26 % faster.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | Tesla V100-PCIE-32GB and RTX 3090 24 GB on the CPU slot's splitter, PCIe 3.0 x4 each; RTX 2060 6 GB in the chipset slot (PCIe 3.0 x4) |
| Switches, splitters, cables | a bifurcation splitter in the CPU's x16 slot (BIOS x4x4x4x4, Gen3) |
| Software | Ubuntu 26.04, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; NVIDIA's NCCL 2.32.7 through the CUDA layer; the NCCL fork; PyTorch 2.14; vLLM 0.34 through volta-forever on the V100 |
| Who, when | my test rig, 2026-11-29 to 2026-12-03 |

**Result:** two runs below: the CUDA layer, and vLLM through volta-forever. Measured on these cards in the NCCL fork's
series as well: [release .2 on every route](../docs/results/nccl.md#every-route-release-2), [release .2 as
released](../docs/results/nccl.md#release-2-final), [direct and combined
mode](../docs/results/nccl.md#direct-mode-and-the-combined-mode), [read or write
mode](../docs/results/nccl.md#read-or-write-mode-chosen-by-the-fork), [GPT
training](../docs/results/nccl.md#training-a-gpt-model-pytorch-ddp), [release
tests](../docs/results/nccl.md#release-tests).

**On the way:** with a Tesla V100 set `CUDA_DEVICE_MAX_CONNECTIONS=1`: without it the fork in write mode was slower than
stock NCCL ([training](../docs/results/nccl.md#training-a-gpt-model-pytorch-ddp)). Two cards on CPU ports of one split
slot gained nothing in write mode; the fork now reads there by itself.

**Not tested:** vLLM through the CUDA layer on this pair; hours of load.

The runs, as they were first written up:

## Tesla V100, RTX 3090 and RTX 2060, B550, NVIDIA's closed driver 580 (works)

**In short:** on the closed driver 580 no pair of these cards has peer access. The layer found every pair by itself,
NVIDIA's own NCCL went card to card with every check right, and llama.cpp's prompts ran 13 % faster than through
system RAM. The NCCL fork's copy-engine route stays faster on prompts on these slow slots.

| | |
|---|---|
| Cards | Tesla V100-PCIE-32GB and RTX 3090 on the CPU slot's x4/x4 splitter (PCIe 3.0 x4 each); RTX 2060 in the chipset slot (x4) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM; the V100 at 1053 MHz memory for the speed runs |
| Software | Ubuntu 26.04, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; NVIDIA's NCCL 2.32.7, PyTorch 2.14.1 (CUDA 12.6), llama.cpp built with NCCL |
| Who, when | my test machine, 2026-12-03 |

**Result**, V100 + RTX 3090, a process per card:

| | Through system RAM | Through the layer | The NCCL fork, its best setting |
|---|---|---|---|
| all-reduce 1 KiB | 11.6 µs | **10.1 µs** | 7.9 µs |
| all-reduce 64 KiB | 65.1 µs | **51.0 µs** | 49.1 µs |
| all-reduce 1 MiB | 543 µs | **454 µs** | 453 µs |
| all-reduce 64 MiB | 32.3 ms | **26.6 ms** | 24.6 ms |
| llama.cpp, Qwen3.8-27B UD-Q3_K_XL, prompts (pp512), tokens/s | 729 | **827** (+13 %) | 894 |
| llama.cpp, generation (tg128), tokens/s | 44.4 | **47.1** (+6 %) | 47.9 |

- **Checks**: NVIDIA's NCCL test suite on the V100 + RTX 3090, the RTX 2060 with each of them, and all three cards, one process
  and one per card, CUDA graphs: 0 wrong (2.9 billion and 151 billion elements per run of the suite). `cudaIpc`
  across every pair, every copy kind, PyTorch's copies and DDP: 0 wrong. llama.cpp's perplexity the same to four
  decimals as through system RAM. 0 driver errors.
- The NCCL fork through the layer (its own route off) matched the fork's own card-to-card route; its copy-engine
  route is 8-9 % faster on prompts and 4-12 % on all-reduces from 16 MiB, on these PCIe 3.0 x4 links.

**On the way:** llama.cpp built with NCCL asked for one address on two cards for its memory pool and aborted at start;
the layer now gives only the owner's access there, and tells only NCCL that the cards are paired. NCCL's registration
of user buffers hung on the size the layer first reported; fixed. Turing's Vulkan memory was up to 7 times slower than
a plain allocation above 64 MiB; the layer now asks for dedicated allocations, which are not slower.

**Not tested:** vLLM through the layer on this pair (vLLM on a V100 needs its own build); hours of load.

<a id="vllm-on-a-tesla-v100-through-volta-forever"></a>
## Tesla V100 + RTX 3090: vLLM through volta-forever (prompts 15.5 % faster)

**In short:** vLLM's own builds have no code for a Tesla V100; [volta-forever](../docs/glossary.md#volta-forever) runs
them on one. On a Tesla V100 + RTX 3090, vLLM with the fork then read prompts 15.5 to 15.6 % faster than with stock
NCCL through system RAM, and generated 7.0 to 7.4 % faster with 32 streams at once. One stream stayed at 198-199
tokens per second. The answers were the same.

| Cards and their slots | Driver and software | When |
|---|---|---|
| The Tesla V100 + RTX 3090 of [the B550 above](../docs/results/nccl.md#one-process-per-gpu), both on CPU ports of the split slot | NVIDIA's closed 580.178.04; volta-forever v0.1.6 (`3acad54`, built from source), one process per card; vLLM 0.34 with its CUDA 13 PyTorch | 2026-11-29 |
| The same machine, driver, model and vLLM | volta-forever's `main` at `2cd5e9b`, the fix of [nbald/volta-forever#27](https://github.com/nbald/volta-forever/issues/27), one process tree ([how](../docs/nccl.md#with-volta-forevers-main-one-process)) | 2026-12-01 |

**Result with volta-forever's `main`, one process tree (2026-12-01).** vLLM's own start with every card through `vf`,
the NCCL given by `VF_AUDIT_MAP` alone, `CUDA_DEVICE_MAX_CONNECTIONS=1`. It is compared with one process per card
(`tools/vllm-volta run`, the V100's through the same build) in the same session. Stock NCCL 2.32.6 and the fork were
both built with CUDA 12 for sm_70 and sm_86. Tokens per second:

| | prefill | decode, batch 32 | decode, one stream | mixed |
|---|---|---|---|---|
| stock NCCL, one process tree, RTX 3090 first (two runs) | 7,115-7,119 | 2,205-2,206 | 199 | 6,726-6,731 |
| stock NCCL, one process tree, the V100 first | 7,118 | 2,197 | 198 | 6,731 |
| stock NCCL, one process per card (two runs) | 7,049-7,058 | 2,202-2,207 | 198-199 | 6,676-6,680 |
| **the fork, one process tree** (two runs) | **8,229-8,232 (+15.6 %)** | **2,358-2,361 (+7.0 %)** | 198 | **7,722-7,723 (+14.8 %)** |
| the fork, one process per card | 8,155 | 2,375 | 198 | 7,657 |

- **What the percentages compare:** the fork against stock NCCL in the same layout.
- **Power:** the fork's runs had VRAMShare's `nvidia-drm` in, which caps the RTX 3090 at 250 W here, as in every fork
  run on this page. Stock NCCL ran at 350 W. One process per card gave stock NCCL the same speed at 250 W on
  2026-11-29.
- **Read mode:** the fork read across in both directions ("reading across 5.50 GB/s: read mode", every rank pulling).
  Its answers were identical to stock NCCL's in the same layout, on all four workloads.
- **No errors:** no kernel refused, no Xid.
- **Answers:** prefill and one-stream answers were the same in all five rows. At batch 32 and in the mixed workload,
  vLLM's own start answers differently from one process per card, and differently again with the V100 first, as it
  did with my patch of v0.1.6. That is its scheduler, not the layer: one process per card with every rank through
  the layer gave the per-card answers.
- **As a server**, `vf vllm serve --tensor-parallel-size 2`: ready in 75 seconds, the same answers as
  `tools/vllm-volta serve`, 2,171 tokens/s for 32 requests at once (`tools/vllm-volta serve`: 2,179).
- **With `VF_AUDIT_MAP` alone** (no `LD_PRELOAD`, no `VLLM_NCCL_SO_PATH`) both ranks loaded the CUDA 12 NCCL: ready
  in 78 seconds, 2,152 tokens/s.
- **With no NCCL setting at all** vLLM loaded its own CUDA 13 NCCL 2.30.7, which volta-forever handed to the driver
  as PTX. The server answered after 870 seconds (the driver compiling), then at the same speed.
- **With the fork**: ready in 51 seconds, the same answers, **2,326 tokens/s for 32 requests at once (+7.1 %)**.

**Result with volta-forever v0.1.6, one process per card (2026-11-29):**

- **Results** (Qwen2.5-1.5B-Instruct, float16, `--attention-backend TRITON_ATTN`, two runs each): the row for this
  pair in [the table above](../docs/results/nccl.md#one-process-per-gpu), stock NCCL through system RAM against the fork in read mode.
  Prefill +15.5 %, decode at batch 32 +7.4 %, one stream level. The answers of all four workloads were identical.
- **Started by `tools/vllm-volta run`**: the same answers and speed as the processes started by hand (prefill
  7,039-7,052 against 8,157-8,159 tokens/s, decode at batch 32 2,208 against 2,366-2,371).
- **As a server**, `tools/vllm-volta serve`: ready in under a minute and a half, the same answers with both NCCLs. 32
  requests at once generated 2,179 tokens/s with stock NCCL and 2,347 with the fork (+7.7 %).
- **The layer costs nothing in training**: GPT 350M ([training](../docs/results/nccl.md#training-a-gpt-model-pytorch-ddp)) with the V100's
  rank through volta-forever (PyTorch 2.14.0+cu130) ran within 0.2 % of both ranks native (PyTorch 2.14.1+cu126),
  with stock NCCL (10,541-10,567 against 10,550 tokens/s) and with the fork (12,837-12,839 against 12,833-12,846). A
  deterministic run gave the same weights in all four.
