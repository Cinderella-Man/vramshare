# NCCL across an NVIDIA card and an AMD card

- **What you get:** PyTorch training and vLLM run one job across an NVIDIA card and an AMD card in one machine, with no
  change to them. On the test machine a model too big for vLLM on the RTX 3080 ran across it and a Radeon RX 470 at
  37-40 tokens per second, against 5 with vLLM's own CPU offload (llama.cpp runs that model on the RTX 3080 alone).
- **More than two cards:** any number of NVIDIA and AMD cards in one job, one process per card
  ([below](#more-than-two-cards)).
- **Who it is for:** you have an NVIDIA card and an AMD card (or more of either), and a program that uses NCCL on NVIDIA pairs
  (PyTorch's `nccl` backend, vLLM, DeepSpeed). The steps for people are on [docs/amd.md](../../../docs/amd.md#pytorch-and-vllm-across-both-cards);
  this page is the reference.
- **What you need first:** a CUDA PyTorch for the NVIDIA card and a ROCm PyTorch for the AMD card; `nvcc` and the
  Vulkan headers on the NVIDIA side, `hipcc` on the AMD side (in the ROCm environment or container).

## What it does

Each card runs its own copy of the program: the CUDA build on the NVIDIA card, the ROCm build on the AMD card. NCCL
cannot reach an AMD card, and AMD's RCCL cannot reach an NVIDIA card. This library answers NCCL's API on both sides
instead: `libnccl.so.2` for the CUDA side, `librccl.so.1` for the ROCm side. The programs load it in place of NCCL and
RCCL, and their calls meet in it.

The data moves in two one-way lanes between the cards. AMD to NVIDIA: the NVIDIA card's video memory, shared with
VRAMShare's `nvidia-drm` change, which the AMD card writes into; or system RAM when VRAMShare is not loaded. NVIDIA to
AMD: system RAM by default; with `XCCL_N2A=auto` also a second lane in the NVIDIA card's video memory, which the AMD
card reads, for calls of 1 MiB and more ([when it pays](#two-nvidia-to-amd-lanes)); with `XCCL_TRANSPORT=vram2` the AMD
card's own video memory, which the NVIDIA card writes into, so neither direction touches system RAM; with
`XCCL_N2A=vram` the NVIDIA card's video memory for every call. Every flag that says "your data is here" or "this slot is free again" lives in the memory of the card that
waits for it, and the other card writes it across PCIe. Both cards' kernels read and write the lanes directly; nothing
is copied through the CPU. The AMD side maps the lanes with the kernel driver's own calls (`kfd_direct.h`), because
ROCm's import functions refuse memory that another driver shared.

## Build

```bash
./build.sh cuda sm_86      # NVIDIA side (sm_86: RTX 30xx; sm_75 RTX 20xx, sm_89 RTX 40xx): build-cuda/libnccl.so.2
./build.sh hip gfx803      # AMD side, in the ROCm environment (gfx803: RX 470/480/570/580; gfx1030: RX 6800/6800 XT/6900 XT): build-hip/librccl.so.1
./build.sh cuda sm_50,sm_61,sm_70,sm_75,sm_86   # several card generations in one machine (CUDA 12.x: CUDA 13 builds sm_75 and up only)
./build.sh hip gfx803,gfx1030                    # two AMD chips
```

Expected: each prints its folder with the library and five test programs. The CUDA build includes
[`../vramshare_cuda.h`](../vramshare_cuda.h) and links `libvulkan.so.1`; set `VULKAN_INC=<dir>` when the Vulkan
headers are not installed.

**Two AMD cards of two families** (an RX 400/500 beside a newer card) run in two images whose ROCm libraries differ, so
the AMD side is built once in each: in this project's gfx803 image `./build.sh hip gfx803` and then
`mv build-hip build-hip-gfx803`; in AMD's image `./build.sh hip gfx1030`. `run-group.sh` gives each card the build of
its image (`AMD_BUILD_<i>` names another folder), and each card's container only that card: an image's ROCm counts only
the cards it supports, so with every card visible this project's gfx803 image found none beside the newer card.

## Use

[`examples/run-pair.sh`](examples/run-pair.sh) starts one Python script on both cards: the NVIDIA rank on the machine,
the AMD rank in a ROCm container (or a ROCm Python on the machine with `AMD_PY`), with the library preloaded on each
side and the settings below. Its header lists every setting.

```bash
CUDA_PY=~/venv-cuda/bin/python AMD_IMAGE=gfx803-next/rocm10.2-ours:latest examples/run-pair.sh examples/torch_check.py
```

Expected: `[nvidia] ... 471 checks, 0 failed` and `[amd] ... 471 checks, 0 failed`, then `exit: nvidia rank 0, amd
rank 0`.

By hand, start the two ranks like a two-machine job on one machine (`RANK`, `WORLD_SIZE=2`, `MASTER_ADDR=127.0.0.1`,
`MASTER_PORT`, `LOCAL_RANK=0`) with `LD_PRELOAD` and `VLLM_NCCL_SO_PATH` set to the library on each side. For vLLM:

- `distributed_executor_backend="external_launcher"`: each card runs its own vLLM engine;
- `disable_custom_all_reduce=True`;
- `VLLM_ENABLE_V1_MULTIPROCESSING=0`;
- `VLLM_RPC_BASE_PATH` set to the same folder on both sides. vLLM connects the two ranks through socket files there,
  and a container has its own `/tmp`;
- `VLLM_PP_TRANSPORT=nccl`. Otherwise vLLM picks the pipeline hand-over per vendor, the two sides pick differently, and
  both wait for ever;
- pipeline parallel on vLLM 0.35 needs the patch `vllm-project/vllm/next/patches/0002-...` of
  [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/vllm-project/vllm) on the NVIDIA side
  (`patch -p1 -d <site-packages> < 0002-...patch` on an installed vLLM 0.35.0). This project's RX 470 image has it;
- tensor parallel with a ROCm vLLM for another chip (an RX 6000): `VLLM_ROCM_ALL_GATHER_PYNCCL=1` on both sides and
  the patch `vllm-project/vllm/next/other-chips/0001-...` of the same repository on the AMD side. Otherwise the AMD
  side gathers through a second communicator the NVIDIA side never joins, and both wait at the first logits. That
  repository's `tools/vllm-rocm-build` builds such a vLLM image for an RX 6000;
- on an RX 6000, PyTorch's TunableOp on the AMD side (`AMD_TUNABLEOP=1` in `run-pair.sh` / `run-group.sh`): without
  it vLLM generates at about a third of the speed. The first run with a new model tunes for minutes without a message
  (Qwen3-32B-AWQ: 12): run it with `XCCL_TIMEOUT=0`, or the other side gives up after 300 seconds;
- a Tesla V100 among the cards: vLLM's CUDA 13 build has no code for it. Run that card's process under
  [volta-forever](https://github.com/nbald/volta-forever) (built from its `main`) with
  [`examples/vf-rank.sh`](examples/vf-rank.sh) as its python: `CUDA_PY_<i>=examples/vf-rank.sh` for `run-group.sh`
  (`VF` = volta-forever's `scripts/vf`). Tested in a pipeline across an RTX 2060, a V100, an RTX 3080 and an RX 6800 XT
  ([results](../../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060)).

## Examples

| File | What it checks or does |
|---|---|
| [`examples/torch_check.py`](examples/torch_check.py) | every `torch.distributed` operation through the `nccl` backend, against values computed on the CPU, on any number of ranks (about 470 checks on two, 515 on three) |
| [`examples/frameworks_check.py`](examples/frameworks_check.py) | DTensor tensor parallel, PyTorch's own pipelining, DeepSpeed ZeRO-1/2/3 and Hugging Face Accelerate across the cards, each against the same training on one device |
| [`examples/train_check.py`](examples/train_check.py) | a small training job with DDP or FSDP2 across the cards, against the same job on one card; `--rows` for cards of different speeds, `--compress bf16` (half the bytes on the link), `--accum` |
| [`examples/one_process.cpp`](examples/one_process.cpp) | both vendors in one process: the CUDA and the ROCm build of this library loaded side by side, a thread per card, one communicator; all-reduce checked on both cards |
| [`examples/train_pipe.py`](examples/train_pipe.py) | full fine-tuning of a model too big for any one card, as a pipeline across any number of cards: each card a stage (the two with the most free memory at the ends), its share of the layers by its measured speed within its free memory |
| [`examples/train_big.py`](examples/train_big.py) | full fine-tuning of a model too big for the NVIDIA card, its embedding table on the AMD card (`--mode pair`), or in system RAM, or on the NVIDIA card alone, for comparison ([results](../../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#training-a-model-too-big-for-the-rtx-3080-every-way-measured)) |
| [`examples/vllm_pair.py`](examples/vllm_pair.py) | one model in vLLM on one card, or across both (`--tp 2`, `--pp 2`); prints the token ids per prompt and the speed |
| [`examples/run-pair.sh`](examples/run-pair.sh) | starts a script on both cards with the library and the settings |
| [`examples/run-group.sh`](examples/run-group.sh) | the same for three or more cards, one rank per card |
| [`examples/vf-rank.sh`](examples/vf-rank.sh) | one NVIDIA rank under volta-forever, for a Tesla V100 (or another Volta card) |

<a id="both-vendors-in-one-process"></a>
## Both vendors in one process

PyTorch and vLLM run one process per card, because each of their builds is for one vendor. A program that drives both
cards itself can keep both in one process: load the CUDA build and the ROCm build of this library side by side with
`dlopen(..., RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND)`, so that each keeps its own `nccl*` functions, call each through
its own function pointers, and run one rank per card in its own thread. [`examples/one_process.cpp`](examples/one_process.cpp)
does exactly that:

```bash
g++ -O2 -std=c++17 examples/one_process.cpp -o one_process -ldl -lpthread
LD_LIBRARY_PATH=<ROCm lib folder> ./one_process build-cuda/libnccl.so.2 build-hip/librccl.so.1 <ROCm lib folder>/libamdhip64.so
```

Expected: `communicator up` from both sides, `0 wrong` at every size, then `ALL OK: both vendors in one process`. The
ROCm lib folder is `/opt/rocm/lib` with ROCm installed, or AMD's image's own runtime copied out
(`docker cp <container>:/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core <dir>`, then `<dir>/lib`). With an RX
6800 XT and an RTX 3080 it was right on every route and as fast as two processes (64 MiB: 27.4 ms over `vram`, 34.0 ms
through system RAM).

<a id="more-than-two-cards"></a>
## More than two cards

Three or more cards (or two of the same vendor) make one job the same way: one process per card, the library preloaded
in each. Inside, the cards of one vendor talk through that vendor's own library: NCCL among the NVIDIA cards (on
GeForce cards VRAMShare's NCCL fork moves their data card to card, stock NCCL through system RAM), RCCL among the AMD
cards. Between the vendors, every NVIDIA and AMD pair has this library's two-card link. Each call is made of the two:
an all-reduce is the NVIDIA cards' all-reduce and the AMD cards' all-reduce, then the two lowest ranks' all-reduce
across the vendors, then each vendor's broadcast. Every collective, send and receive (in groups too) and
`ncclCommSplit` work this way, with every rank's result checked against the CPU.

[`examples/run-group.sh`](examples/run-group.sh) starts one Python script on every card (NVIDIA cards first, then AMD
cards, or the list in `CARDS`), with the library preloaded:

```bash
CUDA_PY=~/venv-cuda/bin/python examples/run-group.sh examples/torch_check.py
CARDS="nvidia:0 nvidia:1 amd:0" MEM_TOTAL=6000M examples/run-group.sh examples/train_check.py --mode ddp --backend nccl --rows 64,32,16
```

Expected: each rank's lines with `[r<rank> nvidia:<i>]` or `[r<rank> amd:<i>]` in front, `... checks, 0 failed` on
every rank, then `exit: 0 0 0`. `--rows` gives each card its own share of every batch (a fast card more); the loss is
weighted so the training is the same as one card on all the rows. Each AMD card runs in the image for its chip (this
project's for an RX 400/500, AMD's PyTorch image for newer cards) unless `AMD_IMAGE` or `AMD_IMAGE_<i>` names one.
`MEM_TOTAL` keeps the whole job under one memory cap, for a machine with little RAM (the job is stopped, not the
machine; its peak and any out-of-memory kills are printed); five ranks of DDP fitted in 4.5 GB.

A rank that exits without ending the job (a crash, an out-of-memory kill) is noticed by the others within a second:
their waiting calls stop and every later call fails ("a rank of this communicator exited"; only a call whose data had
already arrived still completes), instead of waiting for
PyTorch's watchdog. The same during the start (every rank out within about two seconds). A rank that dies before the
library even starts (a container that doesn't start, an import error) can't be noticed that way: `run-group.sh` and
`run-pair.sh` stop the other ranks 30 seconds after one failed (`FAIL_GRACE`).

The vendor's own library: `XCCL_GROUP_LIB` (NVIDIA) or `AMD_GROUP_LIB` (AMD) in `run-group.sh`, or by default the one
that came with the rank's PyTorch. PyTorch loads that one itself at `import torch`, where its calls would meet this
library's; so the library loads a private copy of it, made once in `~/.cache/vramshare` (about 240 MB for NCCL) and
shared by every rank.

Cards of one vendor that can't all use one library talk among themselves through system RAM instead: each call
copies every card's data into memory the ranks share, combines it there and copies the result back. That happens on
its own when one of them is an RX 400/500 card (RCCL has no build for it), when one can't load the library, or when
their libraries are different versions (an older card with its own PyTorch); rank 0 prints which and why.
`XCCL_GROUP_LIB=host` (`AMD_GROUP_LIB=host` in `run-group.sh` for the AMD cards) asks for it. It is slower than a
vendor library (three RTX 3090s, two of them through system RAM: an all-reduce of 64 MiB 48 ms instead of 22, a DDP
step of train_check.py 122 ms instead of 60; every check right), and a job that uses it can't be captured in a CUDA
graph. It needs less system RAM: about 190 MB less a card than NCCL's own buffers. Giving every card the same library
(`XCCL_GROUP_LIB`, `AMD_GROUP_LIB`: one file for all of them) gets the faster path back.

`examples/frameworks_check.py` (DTensor, PyTorch's pipelining, DeepSpeed ZeRO-1/2/3, Accelerate) passed on three ranks:
each framework's result equal to the same training on one device (ZeRO and Accelerate within 1.2e-7).

Tested on three RTX 3090s (PCIe 4.0 x8 and x4), one of them playing the AMD card (the test mode below), in six
orders: every check of `group_test` and `torch_check.py` right on every rank (one skipped: PyTorch 2.13 passes a bf16
premul factor wrongly, and stock NCCL gives the same wrong result), DDP and FSDP2 losses the same as one card's at
every printed digit, with even and uneven batches. Also with five and six ranks on those three cards (two ranks
sharing a card, so through system RAM; one, two or three of them playing AMD cards, once as rank 0): every check
right, DDP parameters equal on every rank, FSDP2's too with five. With a real AMD card: an RTX 2060, a Tesla V100, an
RTX 3080 and a Radeon RX 6800 XT (each on PCIe 3.0 x4): every check right on all four, DDP and FSDP2 parameters equal
on every card, a Qwen3-1.7B fine-tune as a pipeline across them
([results](../../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060)); PyTorch's own pipelining too, with one PyTorch version on
every card.
Large all-reduces with one card of one vendor and several of the other (the usual mix) go in slices: the group
reduce-scatters, each of its cards all-reduces its own slice with the single card, the group all-gathers, in chunks
whose steps overlap. Speed on that machine: an all-reduce of 64 MiB took 22.4 ms across the three (3.0 GB/s; 27.8 ms
one step after another), against 11 ms for the two NVIDIA cards alone through NCCL; a DDP step of train_check.py 62.5
ms (73.3 before), 35.0 ms with `--compress bf16`. FSDP2's reduce-scatter and all-gather go the slice way too (every
card's own block over its own pair): an FSDP2 step 97.9 ms (139.6 before). `XCCL_MULTI_PIPE_KB` (8192) is the size
from which calls go this way, `XCCL_MULTI_CHUNK_KB` (4096) the chunk; rank 0's values count.

<a id="an-intel-card"></a>
## An Intel card with an NVIDIA card

PyTorch on an Intel Arc card (its XPU build) has no NCCL backend, and Intel's own (oneCCL) can't take a CUDA rank, so
stock PyTorch trains across an Arc card and an NVIDIA card only through gloo on the CPU. A third build of this library
puts the Intel card where the AMD card is: the NVIDIA rank still owns both lanes, and the Intel rank maps them through
Level Zero and runs the same kernels, compiled with SYCL ([`sycl_gpu.h`](sycl_gpu.h) answers the CUDA calls).

- **Build**, on the Intel side: `./build.sh sycl` (oneAPI's `icpx`, Level Zero's headers and loader). `./build.sh sycl
  bmg` compiles the kernels ahead for an Arc B580 / B570 / Pro B50 / B60; without it they compile when they first run.
  Use the oneAPI version of the XPU PyTorch's SYCL runtime (`pip show intel-sycl-rt`): the library runs on the one
  PyTorch has loaded. The NVIDIA side is the usual `./build.sh cuda <sm>`.
- **Use:** [`examples/run-pair-intel.sh`](examples/run-pair-intel.sh) starts a script on both cards. PyTorch's XPU
  build has no NCCL to preload, so both ranks use the process group in
  [`examples/vramshare_pg.py`](examples/vramshare_pg.py) ("vramshare"), which calls the library directly:

  ```bash
  CUDA_PY=~/venv-cuda/bin/python XPU_PY=~/venv-xpu/bin/python examples/run-pair-intel.sh examples/train_check.py --mode ddp --backend vramshare
  ```

  `train_check.py` and `tools/nccl-bench/train_gpt.py` (`TRAIN_BACKEND`, set by the script) run on either card type.
- **Lanes:** with VRAMShare's `nvidia-drm` loaded, the Intel card writes into the NVIDIA card's memory (Intel's `xe`
  driver imports it with peer-to-peer allowed) and reads the other lane from system RAM; without it, both go through
  system RAM. `XCCL_N2A=vram` puts the other lane in the NVIDIA card's memory too, so nothing goes through system RAM.
  `XCCL_TRANSPORT=vram2` puts each lane in the receiving card's memory: it needs `xe_nv_peer` loaded
  ([the Arc page](../../../docs/arc.md), step 4), so that the NVIDIA card can map the Intel card's memory, and a check
  at the start refuses it otherwise. A host lane reaches the Intel card through `/dev/udmabuf`, so the user needs read
  and write access to it (on Ubuntu: the group `kvm`).
- **Limits:** two ranks; DDP and FSDP2 (the process group answers all-reduce, broadcast, reduce, all-gather,
  reduce-scatter, all-to-all, gather, scatter, send and receive, under the names PyTorch 2.14 and newer call too; not
  `batch_isend_irecv`, which asks for a backend inside the group); no graph capture on the Intel side; no vLLM.
- **Without an Intel card:** `XCCL_SYCL_DEVICE=cpu` runs the Intel rank's kernels on the processor (Intel's OpenCL CPU
  runtime), against a real NVIDIA rank over host lanes: `RANK=0 build-cuda/xccl_test /tmp/id quick` beside
  `RANK=1 XCCL_SYCL_DEVICE=cpu build-sycl/xccl_test /tmp/id quick`. That runs everything but the Level Zero imports
  and the Arc card's caches; its speed means nothing. Blocks of 256 work-items, as on the card (`XCCL_SYCL_WG` sets
  another size).
- **Tested** on an Arc B580 with a Tesla P100 (PCIe 3.0 x8 each, an AMD Ryzen 5 5500; PyTorch 2.16 XPU and 2.14 CUDA
  in one job): `xccl_test` 1,106 checks right on both cards in every lane mode (host, vram, `XCCL_N2A=vram`, `vram2`),
  `split_test`, `torch_check.py` with `TORCH_CHECK_BACKEND=vramshare` 464 of 464 operations right on both cards (host
  and `vram2`), DDP and FSDP2 training with identical parameters on both cards. `train_check.py` at its defaults (168
  MB of gradients exchanged after every step): DDP 52.8 ms a step through system RAM, 52.9 with `vram`, 55.8 with
  `vram2`; FSDP2 71.1, 73.9 and 84.0 ms. On this machine (two PCIe 3.0 x8 slots) system RAM is the fastest route for
  training: `XCCL_TRANSPORT=host`. All-reduce, rank 0's timing:

  | lanes | 4 B | 64 KiB | 1 MiB | 4 MiB | 256 MiB |
  |---|---|---|---|---|---|
  | system RAM (`host`) | 19.7 us | 40.9 us | 2.59 GB/s | 2.66 GB/s | 3.76 GB/s |
  | the Intel card writes into the NVIDIA card (`vram`) | 18.7 us | 36.4 us | 2.59 GB/s | 2.66 GB/s | 3.80 GB/s |
  | both in the NVIDIA card (`XCCL_N2A=vram`) | 17.4 us | 34.9 us | 2.46 GB/s | 2.54 GB/s | 2.93 GB/s |
  | each in the receiving card (`vram2`, with `xe_nv_peer`) | 17.6 us | 32.7 us | 3.15 GB/s | 3.21 GB/s | 3.47 GB/s |

  Send / receive of 1 MiB: 2.77, 3.29, 3.86 and 3.39 GB/s in the same order. Also against an RTX 3090 with the CPU
  test device (`xccl_test quick`, `split_test`, every `abort_test` case, `probe_test`).
- **The Arc card's caches.** Its running kernels saw neither host memory nor another card's memory change with
  ordinary loads (atomic, volatile, fenced): this build reads what the other card writes with Intel's uncached read
  hint (`sycl_ext_intel_cache_controls`), about 1.7 us a load. A loop doing nothing but such a load needs a fence
  after it, or the compiler may read once. The block barrier before a slot's ready flag fences at system scope: at the
  default work-group scope the flag could arrive at the other card before the slot's data.

## Settings (environment; rank 0's value wins where both must agree)

| Variable | Default | Meaning |
|---|---|---|
| `XCCL_TRANSPORT` | `auto` | `auto`: the VRAMShare lane when VRAMShare's `nvidia-drm` is loaded, the layout suits it and (with an RX 6000 or newer) `amdgpu_nv_peer` maps the NVIDIA card's memory uncached, otherwise system RAM (below); `vram`, `host`: exactly that, failing otherwise; `vram2`: both lanes in the receiving card's video memory, so both directions go card to card. With an AMD card it needs `amdgpu_nv_peer` loaded and, on an RX 400/500, ROCm with the patch set's `gfx8-coherent-vram-aperture`; with an Intel card, `xe_nv_peer` loaded; a check at the start refuses it when the other card's kernels don't see the NVIDIA card's writes |
| `XCCL_N2A` | `host` | read on the NVIDIA rank: `host` puts the NVIDIA to AMD lane in system RAM; `auto` (on the `vram` route) keeps it and, with an AMD card, the NVIDIA card in a CPU slot and both slots at 16 GT/s (PCIe 4.0) or more, adds a second one in the NVIDIA card's video memory, which the AMD card reads across PCIe, for calls of `XCCL_N2A_VRAM_KB` and more: on an RTX 3090 + RX 6800 XT, DDP training 6 % faster and FSDP2 up to 5 % slower ([when it pays](#two-nvidia-to-amd-lanes)); `vram`: the NVIDIA card's video memory for every call (no patch needed) |
| `XCCL_N2A_VRAM_KB` | 1024 | with `XCCL_N2A=auto`: from how many KiB a call's NVIDIA to AMD part takes the lane in the NVIDIA card's memory; `0`: one lane, in system RAM |
| `XCCL_CE` | off | `1` on either rank: both sides move calls of `XCCL_CE_MIN_KB` and more with their cards' copy engines (the DMA engines that move memory on their own) instead of the transfer kernel, which leaves the compute units to the program's kernels beside the call; `0` on either keeps both off. Set it with `XCCL_SLOT_KB=4096`. On an RTX 3090 + RX 6800 XT, DDP training with larger batches 5-9 % faster, FSDP2 up to 12 % slower ([when it pays](#copy-engines)). Not for calls in CUDA graphs |
| `XCCL_CE_MIN_KB` | 4096 | with `XCCL_CE`: from how many KiB a call goes to the copy engines (the value of the rank that set `XCCL_CE=1`) |
| `XCCL_CE_HERE` | | for measuring: `0`, or the other side's vendor (`amd`, `nvidia`, `intel`), keeps this side on its transfer kernel while the other side uses its copy engines (slower than both on either) |
| `XCCL_CE_ENGINES` | the two highest free | AMD side, with `XCCL_CE`: the SDMA engines for sends and receives, as `s,r` (engine 0 is HIP's own) |
| `XCCL_CE_CHECK` | 0 | AMD side, for testing: `1` checks every flag the copy engines wait for against the protocol and reports the first that is out of order |
| `XCCL_CE_FLUSH` | 1 | NVIDIA side, with `XCCL_CE`: a receive's wait asks the card to make the peer's writes visible first, where the card can (the RTX 3090 can't); `0`: off |
| `XCCL_CHANNELS` | from the cards | parallel channels (one GPU block each); default: the smaller card's compute units / 4 (4-32): RX 470 8, RTX 3090 20 |
| `XCCL_SLOT_KB` | 1024 | slot size per channel (two slots a channel) |
| `XCCL_VRAM_CHUNK_KB` | 128 | on the `vram` route, a call of 1 MiB or more goes in two chunks per channel, at most this size, so the next chunk crosses while the card adds up the last ([below](#chunks-on-the-vram-route)); `0`: one chunk per channel, up to the slot, as on `host`, on `vram2` and with an Intel card. Both ranks need a build from 2026-12-20 or later: with an older build on either side, both chunk the old way |
| `XCCL_MIN_CHUNK_KB` | 64 / 4 | a call goes over as many channels as give each at least this much (64 above 8 channels, else 4) |
| `XCCL_TIMEOUT` | 300 | seconds a transfer waits for the other card's process before it fails (a process that exits is noticed at once); 0: no limit. `run-pair.sh` and `run-group.sh` pass it to every rank |
| `XCCL_INIT_TIMEOUT` | 1800 | seconds the start waits for the other side to connect (PyTorch creates its groups lazily, so one side can be minutes later); 0: no limit |
| `XCCL_SPLIT` | 1 | 1: from `XCCL_SPLIT_MIN_KB` up, separate GPU blocks send and receive, so both directions of the link run at once (a call whose result overwrites its input, as PyTorch's all-reduce: from two chunks per channel, 16 MiB on the test machine); 0: each block alternates |
| `XCCL_SPLIT_MIN_KB` | 1024 | the call size from which the split is used (below it the alternating schedule was faster) |
| `XCCL_DEBUG` | 0 | 1: one line per call |
| `XCCL_VERSION` | 22903 / 23007 | the NCCL / RCCL version reported |
| `XCCL_ROLE` | - | `peer`: test mode, a second NVIDIA card plays the AMD side |
| `XCCL_GROUP_LIB` | PyTorch's | more than two cards: the vendor's own library for the cards of that vendor (NCCL's `libnccl.so.2`, RCCL's `librccl.so.1`); `host`: through system RAM |
| `XCCL_CACHE_DIR` | `~/.cache/vramshare` | where the private copy of that library is kept |
| `XCCL_MULTI_PIPE_KB` | 8192 | more than two cards: all-reduces from this size on go in overlapped chunks (in slices when one vendor has a single card); 0: never |
| `XCCL_MULTI_CHUNK_KB` | 4096 | the chunk size for those (in slices: per slice, so each card's pair call moves this much) |

## What is supported

Every collective (all-reduce with sum / prod / max / min / avg / premul-sum, broadcast, reduce, all-gather,
reduce-scatter, all-to-all and all-to-allv, gather), send / receive in groups (on one or two streams), `ncclCommSplit`,
one-rank communicators, CUDA and HIP graph capture (not where the cards of one vendor talk through system RAM),
`ncclCommAbort` from another thread, every data type NCCL has except fp8 reductions. Results are bit-identical on both
sides: each combines its own operand with the other's in the same order, built without FMA contraction.

A process that exits on the other card (a crash, a kill) is noticed at once: the waiting call stops and the next one
fails, so PyTorch ends the job instead of hanging. A call that waits longer than `XCCL_TIMEOUT` is reported on the
screen when it happens ("a transfer timed out waiting for the peer"), with what each stopped GPU block waited for and
what it read ("block 0, channel 0, receiving: the peer's data: waited for 4, read 3").

## Tests

| Program | What it checks |
|---|---|
| `xccl_test` | every collective x data type x operation x size against values on the CPU, then a hash of every output compared across the two sides; timings without `quick` (the all-reduce in place; `XTEST_OUT_OF_PLACE=1`: into another buffer) |
| `graph_test` | calls captured in CUDA / HIP graphs and replayed with new inputs, the way vLLM decodes |
| `split_test` | `ncclCommSplit`, one-rank communicators, groups on two streams, destroyed streams |
| `abort_test` | `timeout`, `abort`, `exit`, `destroy`, `queued`, `abort2`, `splitabort`, `reinit`, `late`: what happens when the other side stops taking part |
| `group_test` | any number of ranks (`RANK`, `WORLD_SIZE`): every collective, seven data types, every root, send and receive rings, all-to-all, split, all-reduces captured in a CUDA / HIP graph and replayed (skipped where a vendor's cards talk through system RAM), against values on the CPU; then the time of an all-reduce |

Run each as two processes with the same id file: `RANK=0 build-cuda/xccl_test /tmp/id quick` on the NVIDIA side and
`RANK=1 build-hip/xccl_test /tmp/id quick` on the AMD side (in its container, with `/tmp` shared). Expected:
`correctness: ... 0 failed` and `ALL OK` on both. If one side never starts (a wrong path, a container that fails),
the other waits for it up to `XCCL_INIT_TIMEOUT`, 30 minutes: give both `XCCL_INIT_TIMEOUT=60` when you run the tests
by hand, or stop the waiting one with Ctrl-C. `examples/run-pair.sh` and `run-group.sh` stop it by themselves 30 s
after the other failed (`FAIL_GRACE`). The Intel build has `xccl_test`, `split_test` and `abort_test`
(`build-sycl/`); the other two capture graphs, which it doesn't do.

## Measured

On the test machine (RTX 3080 12 GB on PCIe 3.0 x4 behind the chipset, Radeon RX 470 4 GB on the CPU's x16 lanes):
the test suite 1,106 checks, 0 failed, through VRAMShare and through system RAM; 471 of 471 PyTorch operations right on
both sides; vLLM 0.35 tensor and pipeline parallel with every token the RTX 3080's own; a model too big for vLLM on the
RTX 3080 at 37-40 tokens per second across both. Details: [docs/results/amd.md](../../../docs/results/amd.md).

**Against stock PyTorch.** Without this library PyTorch joins an NVIDIA and an AMD card only through its `gloo`
backend, which copies every gradient through the CPU. On an RTX 3090 and an RX 6800 XT in PCIe 4.0 x8 slots, the DDP
job of `train_check.py` (42 M parameters, 64 rows per card) took 75 ms per step with gloo at its best (four connections,
`GLOO_SOCKET_IFNAME=lo,lo,lo,lo`; 86 with one) and 24 ms with this library, nothing set; with bf16 gradients 47 against
20 ms, and 19 with the copy engines as well (`XCCL_CE=1`)
([all rows](../../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#stock-pytorch-against-the-nccl-bridge)).

**Which lane `auto` takes.** The VRAMShare lane is the AMD card writing straight into the NVIDIA card's memory. The
system-RAM lane is the AMD card writing RAM and the NVIDIA card reading it from there. When the NVIDIA card sits
behind a chipset or PCIe switch that the AMD card is not under, the direct writes have to cross into that chipset.
Behind the test machine's B550 chipset, linked to the CPU at PCIe 3.0, that was the slower path: the RX 470 wrote into
the RTX 3080's memory at 1.95 GB/s, while the RTX 3080 read system RAM at 2.8 GB/s. Behind an X570 chipset, linked at
PCIe 4.0, it was the faster one at every size: an RX 6800 XT and an RTX 3090 all-reduced at 5.7-6.0 GB/s card to card
against 3.2-4.0 through system RAM from 16 to 256 MiB, and DDP's training steps took 36.6-36.7 against 51.5-52.2 ms
([results](../../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rx6800xt_rtx3090-chipset.md#the-nccl-bridge-behind-the-chipset)). So
behind a chipset or switch, `auto` takes system RAM when that chipset's link to the CPU runs below 16 GT/s (PCIe 4.0),
and says so on the screen. The two machines also differ in the AMD card (PCIe 3.0 against 4.0); which of the two
decides is not tested yet. With the NVIDIA card in a CPU slot, or both cards under one PCIe switch, it takes the
VRAMShare lane. (With two NVIDIA cards on CPU lanes in
the test mode, both lanes in video memory matched NCCL with direct P2P.)

**What limits a pair whose NVIDIA card is behind the chipset.** One direction alone reached the slot's full speed
(3.3 GB/s on PCIe 3.0 x4). Both directions at once shared about 3.6 GB/s between them, about 1.8 each way, and an
all-reduce needs both. So from 1 MiB up the library sends and receives with separate GPU blocks (`XCCL_SPLIT`). On the
test machine, all-reduces into another buffer (vLLM's) ran 8-12 % faster at 4-16 MiB (16 MiB: 1.71 against 1.53
GB/s). All-reduces in place (PyTorch's) must send each part before overwriting it, so they split from two chunks per
channel: 4-6 % faster at 16-64 MiB, and DDP training steps 5 % shorter (120 against 126 ms).

<a id="chunks-on-the-vram-route"></a>
**Chunks on the `vram` route.** A call is cut into chunks, one per channel up to the slot size until 2026-12-20. The
receiving card adds up a chunk only once all of it has arrived, so with one chunk per channel the link waits while
the card adds up. On the `vram` route a call of 1 MiB or more now goes in two or more chunks per channel, each at most
128 KiB (`XCCL_VRAM_CHUNK_KB`). An RTX 3090 and a Radeon RX 6800 XT on CPU lanes (PCIe 4.0 x8 each), all-reduce fp32
in place, GB/s, two runs each ([details](../../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#the-nccl-bridges-chunks)):

| Size | one chunk per channel (before) | two or more, at most 128 KiB (now) |
|---|---|---|
| 1 MiB | 6.51-6.54 | 6.74-6.75 |
| 4 MiB | 6.99-7.00 | **9.29** |
| 16 MiB | 7.09-7.11 | **10.55-10.60** |
| 64 MiB | 9.43-9.56 | **11.03-11.10** |
| 256 MiB | 10.67-10.79 | 11.08-11.12 |

DDP training steps 9-10 % shorter (23.5-23.8 against 26.0-26.2 ms), FSDP2's 10 % (29.6-29.8 against 33.1-33.2 ms),
the parameters equal on both cards. On system RAM
the large chunks stay faster (behind a chipset 256 MiB took 3.5-3.7 GB/s in 64-128 KiB chunks against 4.0 in 1 MiB
ones), and on `vram2` the smaller chunks gained nothing (1-4 MiB 3-4 % slower), so both keep one chunk per channel. So
does a pair with an Intel card, where this was not measured.

<a id="two-nvidia-to-amd-lanes"></a>
**Two NVIDIA to AMD lanes (`XCCL_N2A=auto`).** By default the NVIDIA card writes its data for the AMD card into system
RAM, and the AMD card reads it from there. With `XCCL_N2A=auto` the library also makes a second lane in the NVIDIA
card's video memory: the NVIDIA card writes it locally, the AMD card reads it across PCIe, and every call whose NVIDIA
to AMD part is 1 MiB or more (`XCCL_N2A_VRAM_KB`) takes it; smaller calls stay on system RAM, where each is about 1 us
faster. The same RTX 3090 and RX 6800 XT on CPU lanes, all-reduce fp32 in place, GB/s (4 B and 64 KiB: time per call),
two runs each ([details](../../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#two-nvidia-to-amd-lanes)):

| Size | system RAM (default) | the NVIDIA card's memory (`XCCL_N2A=vram`) | both, by size (`XCCL_N2A=auto`) |
|---|---|---|---|
| 4 B | 13.5 us | 14.4 us | 13.5-13.6 us |
| 64 KiB | 29.0 us | 31.2 us | 29.0-29.1 us |
| 1 MiB | 6.72-6.74 | 6.61-6.62 | 6.62 |
| 4 MiB | 9.16-9.18 | **9.98-10.00** | **9.97-10.01** |
| 16 MiB | 10.54-10.64 | **11.67-11.70** | **11.66** |
| 64 MiB | 11.14-11.24 | **12.32-12.36** | **12.34-12.39** |
| 256 MiB | 11.00-11.06 | **12.49-12.52** | **12.47-12.48** |

It is not the default because a call running beside the cards' own kernels was slower on it, though faster alone:
FSDP2's all-gather and reduce-scatter (33.5 MB each) and DDP's all-reduce, each launched with four matmuls of
2048 x 2048 on both cards, took 1 %, 5 % and 3.5 % longer than through system RAM. DDP training steps
(`train_check.py`) were 6 % shorter with `auto` (22.4-22.6 against 23.7-24.2 ms), FSDP2's 0.4-4.6 % longer (30.1-31.5
against 29.7-30.1 ms); the parameters equal on both cards every time. `auto` keeps one lane with the NVIDIA card
behind a chipset (the 3090 behind the X570 chipset: DDP 11-12 % slower with `XCCL_N2A=vram`) and with a slot below
PCIe 4.0 (an RX 470 reading an RTX 3080's memory, both at PCIe 3.0, all-reduced at 1.6 GB/s at 64 MiB, below system
RAM's 1.9).

<a id="copy-engines"></a>
**Copy engines (`XCCL_CE=1`).** The transfer kernel moves a call's data with the cards' compute units, and the
program's own kernels beside it slow down: in FSDP2 training on the RTX 3090 and RX 6800 XT above, the 3090's matrix
multiplications took 2-4 times as long beside the transfers. With `XCCL_CE=1` each card's copy engines move the chunks
instead, through the same slots and flags: on the NVIDIA side gated by CUDA's stream waits, on the AMD side by ROCm's
SDMA copies, which a one-thread kernel releases as the flags arrive. Beside the copy engines the 3090's matrix
multiplications ran at full speed, and a call launched with four matmuls of 2048 x 2048 on both cards took 15-17 %
less (FSDP2's all-gather of 33.5 MB: 4.88 against 5.86 ms). Alone, reductions are 5 % slower (the adding up is a pass
of its own after the copies) and all-gathers 10 % faster. Training (`train_check.py`, 42 M parameters), median step on
the 3090 in ms, `XCCL_SLOT_KB=4096`, two runs each in turn ([details](../../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#the-nccl-bridges-copy-engines)):

| Batch per card | DDP, transfer kernel | DDP, copy engines | FSDP2, transfer kernel | FSDP2, copy engines |
|---|---|---|---|---|
| 64 | 23.81 / 23.80 | 23.84 / 23.81 | 30.19 / 30.07 | 33.88 / 33.72 |
| 256 | 26.63 / 26.12 | **24.97 / 24.95** | 30.40 / 31.14 | 33.59 / 33.83 |
| 1024 | 37.91 / 37.97 | **34.23 / 34.75** | 39.19 / 39.41 | 38.73 / 39.60 |

DDP with more compute per step gains; this FSDP2 job is limited by the link (240 MiB cross each way per step, and the
3090's copy engine writes into system RAM at 10.4-11.2 GB/s while the Radeon writes into the 3090, about the link's
limit both ways at once), and each of its 12-13 calls per step takes longer to fill and drain with 1 MiB chunks than
the kernel's 128 KiB ones. So the copy engines are not the default. Both sides must use them: with one side's alone
every step was longer than with the kernel (DDP, batch 256: 27.4-27.9 ms with the Radeon's alone, 31.5-32.0 with the
3090's alone). Don't combine them with `XCCL_N2A=auto`: the Radeon's copy engines then read the 3090's memory across
PCIe, and DDP's steps took 14-15 % longer than with the copy engines over system RAM.

**Both cards on CPU lanes** (the same pair through a splitter in the CPU's x16 slot, PCIe 3.0 x4 each). The suite's
all-reduce, fp32 in place, time per call:

| Size | system RAM (`host`) | `vram` (`auto` here) | `vram2` (both ways card to card) |
|---|---|---|---|
| 4 B | 27.3 us | 28.1 us | 26.4 us |
| 1 MiB | 760 us | 753 us | **567 us** |
| 16 MiB | 9.59 ms | 9.72 ms | **8.91 ms** |
| 64 MiB | 34.8 ms | **32.4 ms** | 36.6 ms |

vLLM's generation and DDP training ran at the same speed on all three, within 4 %
([results](../../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).

**Soak tests, 2026-12-09 and 12-10: 175 minutes, 456 rounds back to back, 0 with a problem.** Each round runs the
test suite on every rank, DDP training (the parameters compared on every rank) and, every few rounds, PyTorch's
operations check.

| Machine | Ranks | Minutes | Rounds |
|---|---|---|---|
| RTX 3080 + Radeon RX 6800 XT | 2, `auto` (`vram`) | 60 | 96 ([details](../../../docs/results/amd.md)) |
| three RTX 3090s, one playing the AMD card | 3, the default path | 45, and 30 on later code | 177 and 119 |
| the same, the system-RAM group | 5 and 6, two ranks to a card | 30 and 10 | 48 and 16 |

## Related work

[HetCCL](https://github.com/mcrl/hetccl) ([paper](https://arxiv.org/abs/2601.22585), NeurIPS 2026) showed the way in:
one library with NCCL's API, preloaded under unchanged PyTorch on both vendors' ranks, lets CUDA and ROCm processes
form one `nccl` process group. HetCCL joins machines of one vendor each over InfiniBand and lists one machine with both
vendors as future work. This library does the same inside one machine, with the data going card to card or through
system RAM. Other NVIDIA + AMD training I found also joins separate machines over a network
([the list](../../../docs/amd.md#done-before)).

## Limits

- **One machine.** Two cards, or more ([above](#more-than-two-cards): tested with three NVIDIA cards and a real AMD
  card, with two real AMD cards (an RX 6800 XT and an RX 470) beside two NVIDIA cards, and with up to six ranks with
  NVIDIA cards playing AMD ones).
- **Two AMD cards tested, each with an RTX 3080:** a Radeon RX 470 (gfx803) and an RX 6800 XT (gfx1030). On an RX 6000
  or newer, `vram` and `vram2` need `amdgpu_nv_peer` built with `pahole` (it maps the NVIDIA card's memory uncached
  there; without it the checks fail from 4 MiB up, so the library checks for it at the start, and `auto` then takes
  system RAM). With the RX 6800 XT, DDP training ran 20 % faster over `vram` than
  through system RAM, FSDP2 14 %, and vLLM ran tensor and pipeline parallel across both cards (Yi-1.5-6B fp16 at 49
  tokens per second with TunableOp on the AMD side)
  ([results](../../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
- **NVIDIA to AMD card to card on an RX 400/500 needs a patched ROCm.** Stock ROCm keeps all of the card's video
  memory cached, and its running kernels then never see another card's writes into it. The patch set's
  `gfx8-coherent-vram-aperture` makes uncached memory uncached there; the RX 400/500 image built from that set has it.
  Without it, NVIDIA to AMD goes through system RAM (the default), or `XCCL_N2A=vram`.
- **fp8 reductions are refused.** NCCL itself refuses them below RTX 40xx-class hardware, so on RTX 30xx nothing changes.
- **NCCL's symmetric-memory registration is refused**; programs fall back to the ordinary path.
- An aborted group that ran calls keeps its memory until the next group starts or the process ends; destroying it
  frees everything (with `XCCL_CE`, see the next point).
- **Copy engines on the NVIDIA side (`XCCL_CE`)**: CUDA keeps memory its copy engines waited on or wrote flags into
  until the process ends, even after the memory is freed. So the library doesn't free such a lane in the NVIDIA card's
  video memory (about 20 MiB): it keeps it and gives it to the next group once the AMD side has let go of it, so a job
  that makes and aborts groups over and over holds its lanes once, not once more per group. On `vram2` the lane in the
  AMD card's memory, which the NVIDIA side maps, stays taken the same way until the NVIDIA process ends: about 20 MiB
  of the AMD card's memory per group. Over system RAM (`host`) nothing is kept. And a kernel of your program that CUDA
  loads for the first time while such a call waits for a peer that is gone waits with it (CUDA loads kernels at their
  first launch); `CUDA_MODULE_LOADING=EAGER` loads them all at the start.
