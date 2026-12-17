# Radeon RX 470 + RTX 3080 12 GB, both on the CPU's lanes through a splitter (works)

**In short:** with both cards in the CPU's x16 slot through a four-way splitter, every route between them ran, and both
directions go card to card, with nothing through system RAM. VRAMShare was faster than system RAM wherever the link
carried both directions at once or a hop through RAM was saved: the NCCL bridge's all-reduce 31-34 % faster from 64 KiB
to 4 MiB, copies between the cards about twice as fast as through RAM one hop after the other. Programs that do not wait
on the link ran at the same speed either way.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3080 12 GB and Sapphire Radeon RX 470 4 GB on the splitter, PCIe 3.0 x4 each; 8 GB of RAM |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3; Re-Size BAR Support Enabled, Above 4G Enabled, ASPM for CPU PCIe Disabled |
| Software | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; `amdgpu_nv_peer`; the NCCL bridge of `tools/amd/nccl-bridge`; ROCm on the AMD side |
| Who, when | my test rig, 2026-12-09 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes"></a>
## Radeon RX 470 + RTX 3080 12 GB: both cards on the CPU's lanes, through a splitter (works)

**In short:** with both cards in the CPU's x16 slot through a four-way splitter (PCIe 3.0 x4 each), every route
between them ran, and both directions now go card to card: the RTX 3080 writes into the RX 470's video memory and the
RX 470 into the RTX 3080's, with nothing through system RAM. VRAMShare was faster than system RAM wherever the link
carried both directions at once or a hop through RAM was saved: the NCCL bridge's all-reduce 31-34 % faster from
64 KiB to 4 MiB, copies between the cards about twice as fast as through RAM one hop after the other. Programs that
don't wait on the link ran at the same speed either way: vLLM's generation and DDP training. As storage, the RX 470's
memory served the RTX 3080 as fast as system RAM. The RX 470 started on the split slot only with the BIOS's Re-Size
BAR on.

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB and Sapphire Radeon RX 470 4 GB, both through a passive x16-to-4x4 splitter in the CPU slot PCI_E1: the RTX 3080 behind root port 00:03.3, the RX 470 behind 00:03.4, PCIe 3.0 x4 each; the chipset slot empty |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM. BIOS: PCI_E1 Lanes x4+x4+x4+x4, PCI_E1 Gen Switch Gen3, Re-Size BAR Support Enabled, Above 4G Enabled, ASPM Control for CPU PCIe Disabled |
| Software | as in the fourth report, plus: the NCCL bridge of `tools/amd/nccl-bridge` with its new NVIDIA to AMD lanes; on the AMD side ROCm's runtime with the patch set's `gfx8-coherent-vram-aperture` (built from the `gfx803` set, mounted over the image's runtime for these runs) |
| Who, when | my test rig, 2026-12-09 |

**Starting the RX 470 on a split slot.** One cold boot each:

| BIOS | Result |
|---|---|
| Gen3, Re-Size BAR off (2026-12-07) | linked at PCIe 3.0 x4; amdgpu found the 4 GB, then the card stopped answering about 50 ms after amdgpu enlarged its memory window |
| Gen2, Re-Size BAR still off, the RX 470 on either of two splitter ports (today, twice) | no link at all; the RTX 3080 linked on both ports |
| **Gen3, Re-Size BAR on** (today) | **linked and started**: the BIOS gave the card its 4 GB window at power-on, so amdgpu did not move it; everything below ran on this boot, no PCIe errors logged |

Both Gen2 boots were with Re-Size BAR still off, like every boot of 2026-12-07; with it on, the card has come up on
both cold boots since (the second after a power cycle). So Re-Size BAR is the setting that matters, not the speed.

**As storage** (`xv_lookup`: the RTX 3080's kernel gathers random rows from a 1 GiB table, two runs within 1 %):

| Row size | RX 470's VRAM | system RAM |
|---|---|---|
| 64 B | 45.2 M rows/s (2.89 GB/s) | 45.7 M (2.93 GB/s) |
| 256 B - 4 KiB | 3.31-3.33 GB/s | 3.36 GB/s |
| one read alone | 2.40 us (2.70 with amdgpu's power saving) | 1.50 us |

Both are limited by the RTX 3080's x4 link: 50 % more 64-byte rows than with the RTX 3080 behind the chipset (29.8 M).

**Copies** (`xv_dmabuf`, 64 MiB, every word checked):

| Copy | Card to card | Through system RAM, one hop after the other / overlapped at best |
|---|---|---|
| RTX 3080 into the RX 470's VRAM | **3.30 GB/s** | 1.54 / 2.90 GB/s |
| RTX 3080 reading the RX 470's VRAM | **3.33 GB/s** | 1.48 / 2.64 GB/s |
| 4-byte copy | 1.6 us | 4.3 us |

The other direction, with VRAMShare's `nvidia-drm`: the RX 470 copies into the RTX 3080's VRAM at **2.65 GB/s** and
reads it at **2.90 GB/s** (64 MiB, twice, 0 wrong words; a 4-byte copy 2.4 us). A 1 GiB run of the same test hung the
RX 470's copy, and then the machine (below).

**The NCCL bridge** (both sides' results checked: the suite's 1,106 checks, 0 failed, on every route). The routes:
system RAM both ways (`XCCL_TRANSPORT=host`); AMD to NVIDIA into the RTX 3080's VRAM and NVIDIA to AMD through RAM
(`vram`, which `auto` takes on this layout); both ways card to card (`vram2`). GB/s per direction at 1 / 8 / 32 MiB
(`dir_bench`):

| | system RAM | `vram` | `vram2` |
|---|---|---|---|
| NVIDIA to AMD, one way | 2.57 / 2.93 / 2.90 | (through RAM) | **3.00 / 3.11 / 3.11** |
| AMD to NVIDIA, one way | 2.43 / 2.70 / 2.94 | 2.55 / 2.87 / 2.91 | 2.55 / 2.87 / 2.92 |
| both at once | 1.31 / 1.54 / 1.99 | 1.65 / 1.80 / **2.13** | **1.84 / 1.89** / 1.91 |
| all-reduce | 1.40 / 1.50 / 1.85 | 1.41 / 1.52 / **2.00** | **1.75 / 1.83** / 1.86 |

The suite's all-reduce (fp32, in place, as PyTorch calls it), time per call:

| Size | system RAM | `vram` | `vram2` |
|---|---|---|---|
| 4 B | 27.3 us | 28.1 us | **26.4 us** |
| 64 KiB | 71 us | 72 us | **53 us** |
| 1 MiB | 760 us | 753 us | **567 us** |
| 4 MiB | 2.90 ms | 2.92 ms | **2.22 ms** |
| 16 MiB | 9.59 ms | 9.72 ms | **8.91 ms** |
| 64 MiB | 34.8 ms | **32.4 ms** | 36.6 ms |
| 256 MiB | 126 ms | **123 ms** | 143 ms |

So `vram2` up to about 16 MiB, `vram` above it. `auto` keeps taking `vram`; `vram2` is chosen by hand for now.

**Programs** (vLLM 0.35 greedy, tokens per second; DDP step time, two runs each):

| | system RAM | `vram` | `vram2` | Tokens |
|---|---|---|---|---|
| Qwen3-0.6B tensor parallel, eager / graphs | 51.0 / 126.5 | 50.4 / 126.4 | 50.2 / **129.3** | the same on every route |
| Qwen3-0.6B pipeline parallel 20/8 | 53.1 | 53.3 | **55.2** | the same |
| Yi-1.5-6B pipeline parallel 28/4, eager / graphs | 37.4 / 40.4 | 37.5 / 40.3 | 37.5 / 40.3 | the same as on the RTX 3080 alone |
| PyTorch DDP, 42 M parameters | 117.9 / 119.5 ms | 120.2 / 120.6 ms | 120.6 / 120.9 ms | parameters within 7.5e-9 every time |
| `torch_check.py` | 471 / 471 | 471 / 471 | 471 / 471 | |

**llama.cpp** (Qwen3.8-27B UD-Q3_K_XL, 12.2 GiB, as in the second report; tensor parallel `10/3`; llama.cpp `aace1f594`
stock, llama.cpp-vramshare `c984f7b19`; tokens per second):

| | Reading a 512-token prompt / generating 128 | Generating with a 32K context allocated: after 512 / 16K / 32K tokens |
|---|---|---|
| stock layer split `11/2` | 254 / 23.4 | |
| tensor parallel, the sums through system RAM (stock) | 154 / 22.9 | 7.3 / 7.5 / out of memory (Vulkan) |
| **tensor parallel, the sums in each other's VRAM (VRAMShare)** | 157 / 22.8 | **22.4 / 21.3 / 20.7** |

The same as with the RTX 3080 behind the chipset (the second report: 21.5 against 7.3 after 32,512 tokens). The stock
run ran out of video memory at 32K this time; on 2026-12-07 it fit. **Correction (2026-12-10):** the stock row's 7.3
was a bug in stock llama.cpp ([troubleshooting](../docs/troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)); not measured again with the fix on this pair.

**On the way:**

- **The RX 470 never saw the RTX 3080's writes into its own video memory** while a kernel ran. The RX 400/500 have no
  cache type per page, and ROCm put every allocation of video memory in the process's cached address range, even one
  asked for as uncached. A patch to ROCm's runtime (`gfx8-coherent-vram-aperture` in the patch set) puts uncached video
  memory in the range the card does not cache. The bridge now checks at start: the AMD card's kernel watches the lane
  while the NVIDIA card writes into it, and `vram2` is refused when the write is not seen (as on stock ROCm).
- **With that fixed, `vram2` still stalled under steady traffic.** The bridge's new timeout report showed where: the
  RX 470 had acknowledged two pieces in its own memory, and the RTX 3080 kept reading the old value there. Now every
  "your data is here" and "this slot is free" flag lives in the memory of the card that waits for it, and the other
  card writes it across PCIe; DDP and vLLM then ran on `vram2`.
- **The machine froze** in a copy test after these runs: `xv_dmabuf` with the RX 470 copying 1 GiB into the RTX 3080's
  VRAM through Vulkan. The RX 470's command queue stopped (`ring gfx timeout` on `xv_dmabuf`), `amdgpu` reset the card
  and recovered it, then the whole machine stopped answering; a power cycle brought both cards back. The two 64 MiB runs
  before it were right. Behind the chipset (the first report) the same 1 GiB runs passed. Not known yet: why, and
  whether it repeats. The bridge, whose lanes are smaller, ran for an hour on this layout without trouble.
- Reading the other card's memory across PCIe stays the slow direction: `XCCL_N2A=vram` (the RX 470 reading the NVIDIA
  to AMD data out of the RTX 3080's VRAM) all-reduced at 1.6 GB/s at 64 MiB, below system RAM's 1.9.

### A model too big for vLLM on the RTX 3080, every way, measured

Yi-1.5-6B in fp16 (11.3 GB of weights) runs out of memory in vLLM on the RTX 3080 alone: the weights load, and 13 MiB
are left for vLLM's working memory. Other tools need less around the weights, and a smaller file of the same model
fits too, so here is every way of running it on this layout (quiet machine, greedy; llama.cpp `aace1f594` stock with
files converted from the same model, vLLM 0.35):

| Yi-1.5-6B | Generating, tokens per second | Generating with a 32K context allocated: after 512 / 4K / 16K / 32K tokens |
|---|---|---|
| llama.cpp fp16, RTX 3080 alone | **68.8** | does not fit with a 32K context; with 4 of its 32 layers on the CPU: 15.0 / 14.0 / 11.4 / 8.5 |
| llama.cpp 8-bit (Q8_0, 6.4 GB), RTX 3080 alone | **117.7** | **112.6 / 94.1 / 60.2 / 40.7** |
| llama.cpp fp16, stock split: RTX 3080 (CUDA) + RX 470 (Vulkan), no VRAMShare | 47.1 | 42.5 / 40.2 / 32.3 / 25.5 |
| vLLM fp16, RTX 3080 alone, 0.5 GB of the model in system RAM (CPU offload; 0.25 GB ran out of memory, 1 GB gave 2.9, 2 GB 1.2) | 5.1 | (1,024-token context) |
| **vLLM fp16, RTX 3080 + RX 470, pipeline parallel 28/4 through the NCCL bridge** | **37.5** (40.4 with graphs) | not measured |

Perplexity over 24 pieces of 512 tokens: 10.60 ± 0.37 for fp16, 10.63 ± 0.37 for the 8-bit file.

What this means:

- "Too big for the RTX 3080" is vLLM's limit, not the card's: llama.cpp runs this model in fp16 on the RTX 3080 alone,
  faster than any setup across both cards.
- The 8-bit file on the RTX 3080 alone is the fastest at every length, at a perplexity within the error of fp16.
- For vLLM, the RX 470 turns 5 tokens per second into 37-40: about 7x its best CPU offload. The earlier reports
  compared against 1.2, which was vLLM with 2 GB offloaded, more than it needs.
- For llama.cpp in fp16 with a long context the RX 470 helps 3x at 32K (25.5 against 8.5), with llama.cpp's own stock
  split, without VRAMShare.
- So the RX 470 helps programs that need vLLM or PyTorch's `nccl` backend with a model just past the NVIDIA card's
  memory. Training such a model across both cards was not measured.

### Training a model too big for the RTX 3080, every way, measured

**The job:** full fine-tuning (every weight trained, AdamW) of Qwen3-0.6B with its own output layer, a copy of its
embedding trained apart: 0.75 billion parameters, 12.0 GB of training state in the standard recipe (fp32 weights and
gradients, AdamW's two fp32 moments: 16 bytes per parameter). No common model sits just past the RTX 3080 in this
recipe: Qwen3-0.6B as shipped (9.5 GB of state) fits it, Qwen3-1.7B (27.5 GB) fits neither card nor both.

**The recipe, the same everywhere:** bf16 autocast over fp32 weights, gradient checkpointing per layer, cross-entropy
in 512-token chunks, one 2,048-token sequence per micro-batch, eight micro-batches per optimizer step (16,384 tokens),
AdamW at 1e-5, 12 steps, the median of steps 2-11. Text: 161,060 tokens of English prose, the same windows in every
run. PyTorch 2.14.1 (CUDA 12.6) on the RTX 3080, 2.14.0 in the RX 470's image. Every process on the RTX 3080 ran with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: its part sits at the card's limit, and without it, whether AdamW's
last 594 MiB tensor found room changed from run to run. The model code is plain PyTorch, the same on both cards; its
loss over the first 2,048 tokens was 2.9778 against 2.9786 from transformers. The script:
[`tools/amd/nccl-bridge/examples/train_big.py`](../tools/amd/nccl-bridge/examples/train_big.py).

| Setup | Training, tokens per second | Memory used | Loss at the 12th step |
|---|---|---|---|
| RTX 3080 alone, AdamW | out of memory: 10.98 GiB in use when AdamW asked for 594 MiB more | 11.63 GiB card | |
| RTX 3080, the embedding table in system RAM with PyTorch's FSDP2 CPU offload | out of memory: FSDP2 brings the table and its gradient onto the card for forward and backward | | |
| RTX 3080, the table in system RAM, plain code (lookup and AdamW on the CPU, dense gradient per micro-batch) | 3,224 | 11.12 GiB; the table's 2.5 GB in RAM | 2.3495 |
| RTX 3080, the table in system RAM, the best code I wrote (sparse gradient per micro-batch, PyTorch's fused CPU AdamW once per step) | 4,608 (default CPU AdamW: 4,190 / 4,204) | 11.12 GiB | 2.3493 |
| **RTX 3080 + RX 470, the table on the RX 470** (lookup, gradient and AdamW there; through the NCCL bridge) | **5,056 / 5,057** (`vram`), 5,058 (`host`), 5,051 (`vram2`) | 11.20 GiB; RX 470 3.00 of 4 GiB | 2.3499 |
| RTX 3080 + RX 470, the same, through PyTorch's own gloo backend instead of the library (`--backend gloo`: each hand-over through system RAM) | 4,965 / 4,969 (the library in the same session: 5,058) | 11.20 GiB; RX 470 3.00 GiB | (random token ids, as below) |
| RTX 3080 alone, Adafactor instead of AdamW | 5,055 | 7.84 GiB | 2.9702 (went up) |

- **The RX 470 gave the RTX 3080's full speed.** 5,056 tokens per second, the same as the RTX 3080 running the whole
  model itself (the Adafactor row, whose smaller state fits). The RTX 3080 waited 0.09 s per 3.24-second step for the
  RX 470, mostly its AdamW step over the table (0.08 s).
- **System RAM came close with care:** 4,608 tokens per second, 9 % slower, the CPU's AdamW over the 155.6 M-parameter
  table taking 0.33 s per step. The plain code ran at 3,224, 36 % slower. PyTorch's ready-made offload, FSDP2, did not
  fit at all.
- **The route between the cards made no difference:** about 64 MB per step crossed between them, so system RAM
  (`host`), one way into the RTX 3080's memory (`vram`, `auto`'s choice) and both ways card to card (`vram2`) all ran
  at 5,051-5,058. PyTorch's own gloo backend, without this repository's library, ran at 4,965-4,969, 2 % slower. Here
  the RX 470 serves as memory plus a little work, not as a fast link; what made it usable at all is a PyTorch for the
  RX 470, which AMD no longer ships (this project's build).
- **The same training:** the per-step losses of the pair and the system-RAM runs agree within 0.0015 at every step
  (2.91825 at step 0 in all). Adafactor is another optimizer: with the same settings its loss went up (2.97 against
  AdamW's 2.35 at the 12th step); it fits and is fast, but needs its own tuning.
- **Run as a reader would** (`run-pair.sh`, `XCCL_TRANSPORT=auto`, the RX 470's power level at its default, random token
  ids): 5,072 tokens per second on the pair, 4,558 with `--mode ram`, 3,197 with `--mode ram-plain`, 5,062 with
  `--mode adafactor`, `--mode alone` and `--mode fsdp-offload` out of memory; `--backend gloo` 4,965 and 4,969 around
  the library's 5,058.
- **Not measured:** an 8-bit optimizer (bitsandbytes) or LoRA, either of which would let the RTX 3080 train this model
  alone; a model needing more than the RX 470's 4 GB, which would put layers on the RX 470 at its pace.

My test rig, 2026-12-09, both cards on the CPU's lanes as above, the machine otherwise idle (2 x 4 GB DDR4-2667, dual
channel).
