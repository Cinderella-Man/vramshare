# RTX 3060 + GTX 1070 Ti, the GTX 1070 Ti in the chipset slot (works)

**In short:** a GTX 10 card beside a newer one: with llama.cpp's `sched-offload-peer` patch the RTX 3060 does the prompt
work and copies the GTX 1070 Ti's weights over for each batch. Through VRAMShare's CUDA layer that copy goes card to
card, and prompts ran 3 to 5 % faster than with NVIDIA's own copy through system RAM, 6 to 35 % ahead of the plain layer
split, with the same answers.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3060 12 GB in the CPU slot (PCIe 4.0 x16); GTX 1070 Ti 8 GB (Pascal) in the chipset slot (PCIe 3.0 x4), fixed 256 MB window |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04, kernel 7.0.0-48, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; llama.cpp `0528f5a21` with sched-offload-peer, built with CUDA 12.9; the CUDA layer |
| Who, when | my test rig, 2026-12-12 |

**Result:** below.

**On the way:** llama.cpp aborted at the start through the first version of the layer, and copies into the GTX 1070 Ti
kept retrying a mapping that failed; both are fixed in the layer (below).

**Not tested:** both cards on CPU lanes; llama-server through the layer; hours of load.

The runs, as they were first written up:

## RTX 3060 + GTX 1070 Ti, B550, NVIDIA's closed driver 580: llama.cpp's prompts on the newer card (works)

**In short:** a GTX 10 card beside a newer one makes llama.cpp's answers much faster but its prompts slower. With
the [sched-offload-peer](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/sched-offload-peer)
patch the newer card does the prompt work, copying the older card's weights over for each batch. Through the layer
that copy goes card to card, and prompts ran 3-5 % faster than with NVIDIA's own copy through system RAM, 6-35 % ahead
of the plain layer split, with the same answers.

| | |
|---|---|
| Cards | RTX 3060 12 GB in the CPU slot (PCIe 4.0 x16); GTX 1070 Ti 8 GB (Pascal) in the chipset slot (PCIe 3.0 x4) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 32 GB RAM |
| Software | Ubuntu 26.04, kernel 7.0.0-48, NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; llama.cpp `0528f5a21` with sched-offload-peer, built with CUDA 12.9 for both cards; the layer with `VRAMSHARE_CUDA_IPC=1` |
| Who, when | my test machine, 2026-12-12 |

**Result**, Qwen3.8-27B UD-IQ4_XS (13.4 GiB, more than the RTX 3060 holds), `llama-bench`, layer split with
`GGML_SCHED_OFFLOAD_PEER=1`, prompt tokens per second, 3 repetitions each:

| Split, batches | Plain layer split | The patch, NVIDIA's copy | **The patch, through the layer** |
|---|---|---|---|
| `-ts 2/1`, 2,048 | 421 | 443 | **466** (+5 %) |
| `-ts 4/1`, 2,048 | 507 | 523 | **539** (+3 %) |
| `-ts 3/2`, 4,096 (`LLAMA_N_OUTPUTS_MAX=64`) | 382 | 499 | **517** (+4 %) |

- Generation is the same in every column (17.1 tokens/s at `-ts 2/1`, 18.5 at `-ts 4/1`). The RTX 3060 alone, with
  the rest of the model on the CPU: 591 prompt and 5.8 generation (`-ngl 44`).
- **Checks:** llama.cpp's perplexity (20 chunks of 2,048) 4.3771 through the layer, the same as with NVIDIA's copy
  (the plain split 4.3766, ± 0.067). The layer's `check.sh`: works, copies 3.2 GB/s against NVIDIA's 2.7-2.8. A test of
  every copy kind with the other card current (host to card, card to host, blocking, within a card, memsets), each
  byte compared: right. 0 driver errors.
- The weights cross from the GTX 1070 Ti into the RTX 3060's memory, written by the GTX 1070 Ti. Copies the other way
  are read by the GTX 1070 Ti (2.9 GB/s), because a GTX 10 card lets other cards map only a 256 MB window of its
  memory.
- The gain over NVIDIA's copy is small here because the GTX 1070 Ti's PCIe 3.0 x4 slot caps both routes.

**Result**, the same cards and model, llama.cpp's tensor split (`-sm tensor -ts 3/2`, 2,048-token batches) from the
[ready-to-run download with NCCL](https://github.com/Cinderella-Man/patches/blob/main/ggml-org/llama.cpp/NCCL.md), NVIDIA's NCCL 2.27.3:

| | prompt (pp2048) | generation (tg128) |
|---|---|---|
| llama.cpp's internal all-reduce (as its own Linux downloads, built without NCCL) | 261 | 21.1 |
| NCCL through system RAM (`via SHM`) | 385 | 22.7 |
| **NCCL through the layer** (`via P2P/CUMEM`) | **428** (+11 %) | **23.5** (+4 %) |

NCCL's log named the route in each run. With NCCL through the layer, the tensor split reads prompts as fast as the
layer split (421) and generates 37 % faster (17.1).

**On the way:** with `VRAMSHARE_CUDA_IPC=1`, llama.cpp aborted at the start: `CUDA error: invalid argument` in
`ggml_backend_cuda_set_tensor_async`. llama.cpp wrote a batch's input into one card while the other card was current.
CUDA allows that on its own memory but refused it on the layer's; the layer now makes the owning card current for such
copies and memsets. Then every copy into the GTX 1070 Ti tried to map 2 GB of its memory on the RTX 3060, failed, and
was retried (nearly 2,000 `Failed to map NvKmsKapiMemory` lines in the kernel log in a few minutes); the layer now
remembers a failed mapping and copies the other way. Building for the GTX 1070 Ti took CUDA 12 on Ubuntu 26.04
([troubleshooting](../docs/troubleshooting.md#cuda-12-on-ubuntu-2604-unsupported-gnu-version-or-exception-specification-is-incompatible)).

**Not tested:** both cards on CPU lanes, where NVIDIA's own copy is slower and the layer's gain larger; llama-server
through the layer (without it: [the patch's page](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/sched-offload-peer#two-nvidia-cards-rtx-3060--gtx-1070-ti));
hours of load.
