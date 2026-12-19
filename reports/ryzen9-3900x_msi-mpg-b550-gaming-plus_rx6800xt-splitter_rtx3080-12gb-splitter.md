# Radeon RX 6800 XT + RTX 3080 12 GB, both on the CPU's lanes through a splitter (works)

**In short:** an RX 6800 XT in the RX 470's place on the same splitter. Everything that ran with the RX 470 ran, with
three fixes on the way. With this faster card VRAMShare's memory sharing made PyTorch's DDP training 20 % faster than
through system RAM, and in llama.cpp a 27B model too big for the RTX 3080 ran at 31 tokens/s across both, against 9 with
the rest on the CPU.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3080 12 GB and XFX Radeon RX 6800 XT 16 GB (Navi 21) on the splitter, PCIe 3.0 x4 each, the RX 6800 XT's 16 GB window (Re-Size BAR on); 8 GB of RAM |
| Switches, splitters, cables | a passive x16 to 4 x x4 bifurcation splitter (PCIe 3.0, cables to riser boards) in the CPU's x16 slot; BIOS: PCI_E1 Lanes Configuration x4x4x4x4, PCI_E1 Gen Switch Gen3 |
| Software | Ubuntu 26.04, kernel 7.0, NVIDIA's closed driver 580 with VRAMShare's `nvidia-drm`; `amdgpu_nv_peer` with the uncached mapping; AMD's ROCm PyTorch; the NCCL bridge; llama.cpp |
| Who, when | my test rig, 2026-12-09 and 2026-12-10 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes"></a>
## Radeon RX 6800 XT + RTX 3080 12 GB: both cards on the CPU's lanes, through a splitter (works)

**In short:** an RX 6800 XT in the RX 470's place, on the same splitter. Everything that ran with the RX 470 ran, with
three fixes on the way: `amdgpu_nv_peer` maps the NVIDIA card's memory uncached for this card (without it the NCCL
bridge gave wrong results card to card), the bridge answers `ncclAlltoAllv`, and `run-pair.sh` keeps PyTorch 2.15 on
its classic NCCL group. With this faster card VRAMShare's memory sharing made PyTorch's DDP training 20 % faster than
through system RAM. In llama.cpp a 27B model too big for the RTX 3080 ran at 31 tokens per second across both,
against 9 with the rest on the CPU. An idle card moves its video memory into system RAM: keep it awake.

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB behind root port 00:03.3; XFX Speedster MERC 319 Radeon RX 6800 XT 16 GB (Navi 21, gfx1030, 72 compute units) behind 00:03.4, its own PCIe switch in front of the GPU; both through the passive x16-to-4x4 splitter in PCI_E1, PCIe 3.0 x4 each (the RX 6800 XT drops to 2.5 GT/s x1 when idle); the chipset slot empty |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM (2 x 4 GB DDR4-2667). BIOS as in the fifth report: x4+x4+x4+x4, Gen3, Re-Size BAR on (the RX 6800 XT's 16 GB window, all of its memory), Above 4G on, ASPM for CPU PCIe off |
| Software | Ubuntu 26.04, kernel 7.0, NVIDIA's closed driver 580 (VRAMShare's `nvidia-drm` for the AMD-to-NVIDIA direction); `amdgpu_nv_peer` with the uncached mapping (built with pahole); AMD's `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0` on the AMD side (PyTorch 2.15.0, ROCm 10.2), PyTorch 2.14.1 (CUDA 12.6) on the NVIDIA side; llama.cpp `aace1f594` stock and llama.cpp-vramshare `c984f7b19` |
| Who, when | my test rig, 2026-12-09 |

**Bring-up.** One cold boot; the card came up on the split slot with the BIOS left as for the RX 470. `amdgpu` started
it without errors. Its PyTorch 2.15 multiplies 4096 x 4096 matrices at 18.4 TFLOPS in fp32, 36.2 in fp16 and 9.6 in
bf16 (RDNA 2 has no bf16 hardware).

**As storage** (`xv_lookup 1024`, the RTX 3080 gathering random rows, every row checked):

| Row | RX 6800 XT's VRAM, held at full speed (two runs) | at amdgpu's default | system RAM |
|---|---|---|---|
| 64 B | 2.69 / 2.71 GB/s (42.1 / 42.3 M rows/s) | 2.88 GB/s (45.0 M) | 2.93 GB/s (45.75 M) |
| 256 B | 2.86 / 3.25 | 3.32 | 3.36 |
| 4 KiB | 2.51 / 2.53 | 3.32 | 3.36 |
| one read alone | 10.0 us | 18.5 us | 1.49 us |

As fast as system RAM in bulk at the default, but a single dependent read takes 7 to 12 times as long (2.4 us on the
RX 470). Why is not known.

**Copies** (`xv_dmabuf`, 64 MiB, every word checked):

| Copy | Card to card | (RX 470) |
|---|---|---|
| RTX 3080 into the RX 6800 XT's VRAM | 3.30 GB/s | 3.30 |
| RTX 3080 reading the RX 6800 XT's VRAM | 1.86-2.11 GB/s | 3.33 |
| RX 6800 XT into the RTX 3080's VRAM | **3.58 GB/s** | 2.65 |
| RX 6800 XT reading the RTX 3080's VRAM | **3.56 GB/s** | 2.90 |
| through system RAM, one hop after the other / overlapped at best | 1.72 / 3.30-3.36 GB/s | 1.54 / 2.90 |

The test program's own copy through system RAM into the RX 6800 XT was wrong in 2 of 18 runs (240 and 320 words of 16.7
million); every card-to-card copy was right. **2026-12-19:** those wrong words were the test program's, not the card's:
it cleared the CPU's caches too early, and the RX 6800 XT's reads were answered from stale copies of zeroed lines while
system RAM held the right data. With the program fixed, 130 runs of 130 were right
([an X570 board with an RTX 3090](ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#copies-through-system-ram)).

**The NCCL bridge** (`xccl_test`, 1,106 checks per side, in place and out of place, every route: 0 failed with the
uncached mapping). All-reduce time per call, in place:

| Size | system RAM | `vram` (`auto`'s choice here) | `vram2` |
|---|---|---|---|
| 4 B | 14.7 us | 15.5 us | 16.3 us |
| 64 KiB | 53.7 us | 54.3 us | **46.2 us** |
| 1 MiB | 642 us | 596 us | **549 us** |
| 16 MiB | 10.05 ms | 9.37 ms | **8.94 ms** |
| 64 MiB | 33.6 ms | **27.9 ms** | 37.8 ms |
| 256 MiB | 128.0 ms | **91.4 ms** | 148.3 ms |

Per direction (PyTorch, 32 MiB): AMD to NVIDIA 3.26 GB/s through RAM, **3.55** into the RTX 3080's VRAM; NVIDIA to AMD
3.30 through RAM, 2.96 into the RX 6800 XT's VRAM; all-reduce 1.89 against **2.53**.

**PyTorch** (2.14.1 on the RTX 3080, 2.15.0 on the RX 6800 XT): `torch_check.py` 471 of 471 operations right on both
sides on every route. DDP (`train_check.py`, 42 M parameters, step time, two runs each): **70.9 and 71.0 ms with
`vram`**, 88.1 and 88.6 ms through system RAM, 94.2 and 94.3 ms with `vram2`; the parameters identical on both cards
every time. With the RX 470 all three routes ran at 118-121 ms. FSDP2 (`train_check.py --mode fsdp`, two runs each,
the median step on the RTX 3080's rank): **113.1 and 113.5 ms with `vram`**, 130.7 and 132.5 ms through system RAM,
137.5 and 139.2 ms with `vram2`; the gathered parameters identical on both cards. (`vram`: the RX 6800 XT writes
straight into the RTX 3080's memory, the other direction goes through system RAM; `vram2`: both directions card to
card, slower here because two card-to-card streams share the processor's I/O die.)

**llama.cpp** (Qwen3.8-27B, Unsloth's GGUFs; `llama-bench -p 512 -n 128 -r 3`; tokens per second, prompt / generating;
the card kept awake, its clocks at the default):

| Setup | File | Prompt / generating |
|---|---|---|
| RTX 3080 alone | UD-IQ3_XXS, 10.4 GB | 1,355 / 47.1 |
| RTX 3080, 50 layers, the rest on the CPU | UD-IQ4_XS, 13.7 GB | 383 / 8.6 |
| RX 6800 XT alone (Vulkan) | UD-IQ4_XS | 462 / 27.3 |
| RX 6800 XT, 52 layers, the rest on the CPU | UD-Q5_K_S, 17.9 GB | 183 / 6.3 |
| Both, stock layer split, CUDA + Vulkan, `-ts 3/4` | UD-IQ4_XS | **687 / 31.2** |
| Both, stock layer split, Vulkan for both | UD-IQ4_XS | 641 / 26.6 |
| Both, stock layer split, CUDA + Vulkan | UD-Q5_K_S | 563 / 26.9 |
| Both, stock layer split, Vulkan for both | Q8_0, 27.7 GB | 633 / 17.6 (CUDA + Vulkan ran out of CUDA memory) |
| Both, stock tensor parallel | UD-IQ4_XS | 507 / 31.4 |
| Both, VRAMShare's tensor parallel | UD-IQ4_XS | 585 / 32.3 |
| Both, stock tensor parallel / VRAMShare's | UD-Q5_K_S | 456 / 27.7 and 501 / 28.4 |

Long chats (`llama-batched-bench`, a 32,768-token context allocated, UD-IQ4_XS; tokens per second generating after
512 / 4,096 / 16,384 / 32,512 tokens, and reading the prompt at those lengths):

| Setup | Generating | Reading the prompt |
|---|---|---|
| Both, stock layer split, CUDA + Vulkan, `-ts 3,4` | 30.8 / 30.3 / 26.8 / 23.9 | 633 / 796 / 751 / 652 |
| Both, stock layer split, Vulkan for both | 28.1 / 27.0 / 26.2 / 23.3 | 592 / 788 / 745 / 648 |
| Both, stock tensor parallel (the sums through system RAM) | 7.3 / 7.4 / 7.4 / 7.5 | 317 / 498 / 459 / 411 |
| **Both, VRAMShare's tensor parallel** (the sums in each other's VRAM) | **25.6 / 31.1 / 30.1 / 29.0** | 544 / 572 / 522 / 461 |

After 32,500 tokens VRAMShare's tensor parallel generates 21 % faster than the stock split and four times as fast as
stock tensor parallel; it reads prompts about 30 % more slowly than the stock split. With the RX 470 the same mode gave
22.4 after 32,500 tokens against 7.3 for stock tensor parallel. **Correction (2026-12-10):** stock tensor parallel's 7.3
was a llama.cpp bug ([troubleshooting](../docs/troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)); with the fix, stock tensor parallel generated as fast as
VRAMShare's on Yi-1.5-6B (below), and on this 27B model, measured again in one session (2026-12-10, generating /
reading the prompt):

| Setup | Generating after 512 / 4K / 16K / 32.5K tokens | Reading the prompt |
|---|---|---|
| Stock layer split, CUDA + Vulkan, `-ts 3,4` | 30.9 / 30.3 / 26.7 / 23.9 | 630 / 817 / 755 / 654 |
| Stock tensor parallel, with the fix (`vulkan-allreduce-host-shrink`) | 30.4 / 30.1 / 29.6 / 28.6 | 463 / 498 / 459 / 411 |
| Stock tensor parallel, with llama.cpp's own fix (PR #34027) | 30.4 / 30.0 / 29.4 / 28.3 | 442 / 491 / 453 / 407 |
| **VRAMShare's tensor parallel** | **31.2 / 31.0 / 30.2 / 28.9** | 539 / 575 / 521 / 461 |

So the 21 % over the split by layer after 32,500 tokens is tensor parallel's own gain. VRAMShare adds 1-3 % to its
generation and 12-16 % to its prompt reading; the split by layer still reads prompts fastest.

**Training a model too big for the RTX 3080 with layers on the RX 6800 XT** (`train_big.py --mode pair --amd-layers K`,
Qwen3-0.6B with its own output layer, 0.75 B parameters, 12 GB of AdamW state; random token ids, 16,384 tokens a step,
the median of steps 2-11; each exchange carries one micro-batch's activations forward and the previous one's gradient
back):

| On the RX 6800 XT | Tokens per second | The RTX 3080 waits per step | RX 6800 XT memory |
|---|---|---|---|
| the embedding table only | 5,143 (again: 5,088) | 0.04 s | 3.0 GiB |
| the table and layers 0-1, fp32 | 5,262 | 0.15 s | 4.5 GiB |
| the table and layers 0-3, fp32 | 5,363 | 0.26 s | 4.8 GiB |
| **the table and layers 0-5, fp32** | **5,460** | 0.38 s | 5.3 GiB |
| the table and layers 0-5, fp16 | 5,493 | 0.35 s | 5.1 GiB |
| the table and layers 0-7, fp32 | 4,467 | 1.20 s | 5.8 GiB |
| the table and layers 0-11, fp32 | 3,108 | 3.18 s | 6.9 GiB |
| the table and layers 0-5, bf16 (emulated on RDNA 2) | 1,621 | 7.48 s | 5.1 GiB |

Six layers on the RX 6800 XT made the pair 6-7 % faster than the table alone, which ran at the RTX 3080's own speed;
with more the RX 6800 XT is the slower stage. fp16 hardly helped, so its time goes to attention, which runs PyTorch's
plain path on RDNA 2. With the moved layers in bf16, the precision the RTX 3080 trains in, the losses equal the
table-only run's within 0.001 at every step (12.08013 against 12.08039 after 12 steps); in fp32 they fall a little
faster (12.069 with six layers).

**Both vendors in one process** ([`examples/one_process.cpp`](../tools/amd/nccl-bridge/examples/one_process.cpp)):
one process loaded the bridge's CUDA build and its ROCm build side by side, with a thread per card and one communicator.
All-reduce was right on both cards at 1, 1,000, 262,144, 4 M and 16 M floats on every route, and as fast as two
processes: 16 M floats (64 MiB) took 34.0 ms through system RAM, 27.4 ms with `vram`, 37.5 ms with `vram2`.

**An MoE model across both** (Qwen3.6-35B-A3B Q4_K_M, 19.5 GB, 40 layers, 256 experts of which 8 run per token;
llama.cpp's Vulkan build for both cards, because its CUDA build stopped on this model with `CUDA error: invalid
argument` in `ggml_cuda_mul_mat_q`; `llama-bench -p 512 -n 128 -r 3`, tokens per second):

| Setup | Prompt / generating |
|---|---|
| Layer split, half the layers on each card (`-ts 1/1`) | **2,565 / 85.3** |
| Layer split, more on the RX 6800 XT (`-ts 3/4`) | 2,481 / 82.6 |
| Every layer on the RTX 3080, the experts of layers 0-22 on the RX 6800 XT (`-ts 1/0 -ot ...ffn_(up\|gate\|down)_exps=Vulkan1`) | 1,396 / 55.4 |
| ... the experts of layers 0-27 | 1,144 / 47.7 |
| ... the experts of layers 0-32 | 1,033 / 42.3 |

Parking experts on the AMD card was slower than a plain layer split, and slower the more were parked: each parked
layer sends every token's activations to the AMD card and back, through system RAM, against one crossing for the
layer split. llama.cpp keeps all of a layer's experts in one tensor, so it parks whole layers' experts. With a slower
AMD card, which a layer split gives whole layers, the result may differ; not tested. The experts in system RAM instead
(`--n-cpu-moe`), the usual way on a small card, needs more RAM than this 8 GB machine has: it ran the machine out of
memory, paging from the SSD.

**An hour under load** (the route `auto` takes, `vram`, and every fourth round `vram2` too): 96 rounds back to back of
the bridge's own checks, PyTorch's distributed operations (`torch_check.py`) and DDP training (`train_check.py`). All
177,936 checks were right on both cards, DDP's parameters were equal on both cards after every round, and a training
step took 69-73 ms from the first round to the last. No driver errors on either card and no PCIe errors; the RTX 3080
reached 64 °C, the RX 6800 XT 51 °C.

**On the way:**

- **Wrong results card to card.** The bridge's checks failed on `vram` (115-189 of 1,106) and `vram2` (23-63), from 4 MiB
  calls up; system RAM was right. The RX 6800 XT's L2 cache holds its writes into the imported NVIDIA memory and sends
  them on in its own order, some after the "data is here" flag: AMD's driver maps an import with the cache type for
  memory only this card uses. `amdgpu_nv_peer` now sets the uncached type in the page tables of buffers `nvidia-drm`
  exported, on RX 6000 and 7000 cards ([troubleshooting](../docs/troubleshooting.md#wrong-results-card-to-card-with-an-rx-6000-or-newer)).
  The RX 470 has no per-page cache type and never showed it.
- **PyTorch 2.15 and 2.14 did not meet.** 2.15 starts its NCCL group a new way; `TORCH_DIST_USE_NCCL2=0` keeps the
  classic one ([troubleshooting](../docs/troubleshooting.md#pytorch-215-beside-an-older-pytorch-both-sides-wait-at-the-start)).
  2.15's ROCm build also calls `ncclAlltoAllv` for an uneven all-to-all; the bridge now answers it.
- **AMD's image hides nothing, mine did.** My RX 470 image sets `HSA_OVERRIDE_GFX_VERSION=8.0.3`, which made ROCm see
  no usable card in the RX 6800 XT.
- **The machine ran out of memory twice** while llama.cpp had 10-14 GB on the card: the idle card suspended itself and
  `amdgpu` copied its video memory into the 8 GB of system RAM. A 0.6 GB model showed the move (687 MiB from VRAM to
  system RAM 5 seconds after going idle, and back on waking); with `power/control` at `on` nothing moved and every run
  went through ([troubleshooting](../docs/troubleshooting.md#the-machine-runs-out-of-memory-when-a-model-sits-idle-on-an-amd-card)).

**llama.cpp tensor parallel (2026-12-10).** Yi-1.5-6B f16, `-sm tensor -ts 1,1`, Vulkan on both cards, llama.cpp
`aace1f594` with the patch `vulkan-allreduce-host-shrink` (without it stock tensor parallel fell to 16 tokens per second
after a long prompt: a llama.cpp bug, [troubleshooting](../docs/troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)).
`llama-server`, chat requests, tokens per second:

| | Short prompt: generating | 3,013-token prompt: reading / generating |
|---|---|---|
| Stock split by layer (CUDA + Vulkan) | 45.3-45.4 | 2,483-2,567 / 42.3-43.5 |
| Stock tensor parallel, the sums through system RAM | 48.6-49.3 | 1,345-1,367 / 46.1-47.4 |
| **Tensor parallel, the sums in each other's VRAM (VRAMShare)** | **49.7-50.4** | 1,612-1,641 / **48.2-48.3** |

VRAMShare's memory sharing made tensor parallel's prompts about 20 % faster and its generation 2-4 % faster. Against
the stock split by layer, tensor parallel generated about 11 % faster and read prompts about 35 % slower: for a long
prompt with a short answer, the split by layer finished first.

**Measured again on llama.cpp's current code (2026-12-10, master `64aa64d1d`, with llama.cpp's own fix for AMD
cards; every row in one session).** Stock llama.cpp, and for VRAMShare's rows the patch `vulkan-allreduce-shared-vram`
of [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/vulkan-allreduce-shared-vram)
(card to card); the RX 6800 XT kept awake; tokens per second.

`llama-bench -p 512 -n 128 -r 5`, Qwen3.8-27B (Unsloth's GGUFs):

| Setup | File | Prompt / generating |
|---|---|---|
| RTX 3080 alone | UD-IQ3_XXS | 1,353 / 47.6 |
| RTX 3080, 50 layers, the rest on the CPU | UD-IQ4_XS | 386 / 8.6 |
| RX 6800 XT alone (Vulkan) | UD-IQ4_XS | 462 / 27.2 |
| RX 6800 XT, 52 layers, the rest on the CPU | UD-Q5_K_S | 183 / 6.3 |
| Both, stock layer split, CUDA + Vulkan, `-ts 3/4` | UD-IQ4_XS | **688 / 31.6** |
| Both, stock layer split, Vulkan for both | UD-IQ4_XS | 645 / 26.0 |
| Both, stock layer split, CUDA + Vulkan / Vulkan for both | UD-Q5_K_S | 563 / 26.9 and 537 / 22.8 |
| Both, stock layer split, CUDA + Vulkan / Vulkan for both | Q8_0 | 670 / 19.4 (it fits now) and 635 / 17.2 |
| Both, stock tensor parallel / **VRAMShare's** | UD-IQ4_XS | 496 / 31.3 and **588 / 32.5** |
| Both, stock tensor parallel / **VRAMShare's** | UD-Q5_K_S | 454 / 27.8 and **519 / 28.8** |

Long chats (`llama-batched-bench`, 32,768-token context, UD-IQ4_XS, `-ts 3,4`), after 512 / 4,096 / 16,384 / 32,512
tokens:

| Setup | Generating | Reading the prompt |
|---|---|---|
| Stock layer split, CUDA + Vulkan | 31.4 / 30.5 / 27.0 / 24.2 | 629 / 813 / 751 / 652 |
| Stock layer split, Vulkan for both | 25.1 / 27.4 / 26.0 / 25.1 | (its first pass) / 791 / 749 / 651 |
| Stock tensor parallel | 30.9 / 30.6 / 29.6 / 28.5 | 449 / 490 / 453 / 407 |
| **VRAMShare's tensor parallel** | **32.1 / 31.5 / 30.8 / 29.7** | **545 / 575 / 524 / 462** |

`llama-server`, Yi-1.5-6B f16, chat requests (the same answers in every row):

| | Short prompt: generating | 3,013-token prompt: reading / generating |
|---|---|---|
| Stock split by layer (CUDA + Vulkan) | 45.2-45.4 | 2,499-2,575 / 42.4-43.4 |
| Stock tensor parallel | 48.5-49.1 | 1,316-1,364 / 46.5-46.6 |
| **VRAMShare's tensor parallel** | **49.5-50.3** | **1,593-1,632 / 48.1-48.2** |

`llama-bench` with Yi-1.5-6B f16 (an earlier session the same day): stock tensor parallel 1,402 / 49.0, VRAMShare's
**1,701 / 50.1**; the patch with its switch off 1,386 / 48.9.

**What is VRAMShare's here:** tensor parallel reads prompts 14-22 % faster card to card than through system RAM (21 %
for Yi-1.5-6B) and generates 2-4 % faster. **What is llama.cpp's own:** tensor parallel itself, which in long chats
generates faster than the split by layer (28.5 and 29.7 against 24.2 after 32,500 tokens), and the split by layer, which
still reads prompts fastest (2,500 against 1,600 for a 3,000-token prompt). Perplexity was identical through VRAMShare
and llama.cpp's own path (5.7450 both, 4 x 512 tokens at `-b 512`). The Q8_0 file now fits across both with CUDA +
Vulkan, where it ran out of CUDA memory on the older llama.cpp. (An earlier run that day measured stock tensor parallel
at 364 after 32,500 tokens, which made the gain there look like 27 %; this session's 407 is the one to compare.)

**vLLM 0.35 (2026-12-10).** AMD's PyTorch image has no vLLM, and AMD's vLLM image is built for other AMD chips: its
own kernels skip `gfx1030`. On this card: vLLM 0.35.0 built for `gfx1030` on that image, with AMD's three `gfx1030`
PyTorch packages added ([how](../docs/amd/rx-6000.md#what-you-need-for-pytorch-and-vllm)). The RTX 3080 ran vLLM 0.35.0 (CUDA).
`vllm_pair.py`, fp16, eager, four prompts of 48 tokens; every rank's tokens were the same as the RX 6800 XT alone.

| Qwen3-0.6B | Generating, tokens per second | Reading a 768-token prompt, tokens per second |
|---|---|---|
| RTX 3080 alone | 77.6 | 14,104 |
| RX 6800 XT alone | 56.1 | 9,484 |
| Tensor parallel across both, through system RAM | 47.8 | 5,381 |
| Tensor parallel across both, VRAMShare's memory sharing | 48.2 | 5,936 |
| Pipeline parallel across both, through system RAM | 49.0 | 9,372 |
| Pipeline parallel across both, VRAMShare's memory sharing | 49.8 | 9,684 |

| Yi-1.5-6B (12 GB in fp16; too big for the RTX 3080 alone) | Generating, tokens per second | Reading a 768-token prompt, tokens per second |
|---|---|---|
| RX 6800 XT alone | 11.3 | 1,497 |
| Pipeline parallel across both (12 layers on the RTX 3080, 20 on the RX 6800 XT), VRAMShare's memory sharing | 16.1 | 2,018 |
| Tensor parallel across both, through system RAM | 28.9 | 1,052 |
| Tensor parallel across both, VRAMShare's memory sharing | 28.9 | 1,113 |
| RX 6800 XT alone, with TunableOp on the AMD side | **30.4** | 1,853 |
| Pipeline parallel across both, VRAMShare's memory sharing, with TunableOp | **39.6** | 2,396 |
| Tensor parallel across both, VRAMShare's memory sharing, with TunableOp | **49.0** | 2,203 |

vLLM works across the two vendors here. Without help it is slow on this card: Yi-1.5-6B generated 11 tokens per
second on the RX 6800 XT alone, where llama.cpp's Vulkan backend gives 35. A profile put 95 % of a generation step in
matrix multiplies, run with rocBLAS kernels made for big matrices (about 120 GB/s for one token's weights). PyTorch's
TunableOp, which times the kernels per shape and keeps the fastest, made it 30 alone and 49 across both
([troubleshooting](../docs/troubleshooting.md#vllm-on-a-radeon-rx-6000-generates-at-a-third-of-llamacpps-speed)); llama.cpp gives 46-50 across both. The run that tunes is slow (its 768-token
prompt took 32-62 s); later runs read the saved choices. The rows without TunableOp are the first runs above. A model this small gains nothing from two cards. VRAMShare's memory sharing changed prompt reading by up to
10 % and generation by up to 2 %. Two runs of the RTX 3080 alone differed in one of the four prompts' tokens, so fp16
greedy output is not stable from run to run even on one card.

**Qwen3-32B-AWQ** (Qwen's own 4-bit release, 19.3 GB), tensor parallel across both cards with TunableOp, VRAMShare's
memory sharing: generating 7.8 tokens per second, reading a 768-token prompt at 561. Both cards gave the same tokens;
each held about 11 GB. That is slow, and not profiled yet. vLLM runs AWQ on the RTX 3080 with its Marlin kernels and
on the RX 6800 XT with generic Triton kernels (vLLM's choice on ROCm), the likely brake. The first run tuned for 12
minutes without a message (start it with `XCCL_TIMEOUT=0`). Pipeline parallel with 42 of the 64 layers on the RX 6800
XT ran out of its memory, since the output layer alone is 1.6 GB; a split with fewer layers there is not tested yet.

**On the way, vLLM:**

- **`invalid kernel file` at the first kernel.** AMD's vLLM image keeps PyTorch's GPU code in one package per chip and
  ships none for `gfx1030`, although `torch.cuda.get_arch_list()` lists it. The three packages from AMD's index fixed it.
- **Tensor parallel stopped at the first logits** (pipeline parallel ran). vLLM built for ROCm gathers through a second
  communicator the CUDA side never joins; a one-line vLLM change behind `VLLM_ROCM_ALL_GATHER_PYNCCL=1`, which
  `run-pair.sh` sets ([troubleshooting](../docs/troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).

**Not tested:** the other RX 6000 cards, other boards, vLLM with CUDA and HIP graphs on this card.
