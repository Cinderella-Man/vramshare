# The CUDA layer: NVIDIA's own NCCL, PyTorch and vLLM card to card, without the fork

- **What you get:** PyTorch, vLLM and other programs that bring NVIDIA's own NCCL send their data straight from card
  to card, instead of [through system RAM](glossary.md#the-detour-through-system-ram). Nothing is rebuilt and no NCCL
  fork is needed: one library is put in front of NVIDIA's. On three RTX 3090s with NVIDIA's stock driver, GPT training
  ran 30 % faster, vLLM 10-39 % faster, and llama.cpp's prompts 26 % faster.
- **Who it is for:** NVIDIA cards whose exchanges go through system RAM: any two cards on an Intel Core CPU, GeForce
  cards on NVIDIA's stock driver, cards of different generations, a Tesla V100 beside an RTX 3090. Not for an AMD card: that
  is [amd.md](amd.md).
- **What you need first:** VRAMShare working on your cards, up to
  [the copy test of guide.md](guide.md#8-copy-between-the-two-cards); a C++ compiler, CUDA's toolkit and Vulkan's
  headers. Nothing is installed: it is one setting before you start a program, and gone when you leave it out.

This is experimental. It was tested on two machines (below), and its checks compare every word they move.

## What it does for you

Each number is against the same program on the same cards with NVIDIA's NCCL through system RAM. On the RTX 3090s,
vLLM and llama.cpp through the layer ran within 1 % of real CUDA P2P on the P2P guide's patched driver: the layer gives
a stock driver real P2P's speed. Three cards need one NCCL setting for it ([step 3](#three-or-more-cards)).

| Your program | Three RTX 3090s, NVIDIA's stock open driver 615 | Tesla V100 + RTX 3090, NVIDIA's closed driver 580 |
|---|---|---|
| **PyTorch training** (a GPT with DDP) | 10 % faster on two cards, 30 % on three | runs card to card, every check right (not timed) |
| **vLLM**, tensor parallel 2 | 10 % faster for one stream, 30-39 % for 32-128 streams (vLLM's own all-reduce turns on) | not measured |
| **llama.cpp** built with NCCL, `-sm tensor` | prompts 26 % faster, generation 8 % (three cards) | prompts 13 % faster, generation 6 % |
| **Moving a tensor to the other card** (PyTorch's `.to()`, `cudaMemcpyPeer`) | 2.2 times as fast between two CPU-lane slots, 1.6 times with a card behind the chipset | right in every mode |
| **NCCL itself** (one all-reduce) | 12-21 % less time on two CPU-lane cards, 23-38 % with the chipset card, 27-53 % on three | 15-28 % faster |
| **Video upscaling** (SeedVR2 7B, which runs in ComfyUI, with its model kept on the second card) | the upscaling in 12-34 % less time than with the model in system RAM, as over real P2P; the whole clip 3-13 % sooner ([two cards, stock driver 620](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works)). With [my SeedVR2 patches](https://github.com/Cinderella-Man/patches/tree/main/numz/ComfyUI-SeedVR2_VideoUpscaler) the upscaling at 720p takes 7.4 s from the second card (13.4 as released) and 8.4 from RAM | not measured |

What does not get faster:

- **llama.cpp's generation gains less than its prompts** (8 % against 26 % on three RTX 3090s): generating a token
  waits mostly on each card's own memory, not on the exchange.
- **llama.cpp's prompts on slow slots**: on the V100 + RTX 3090, each in a PCIe 3.0 x4 slot, the
  [NCCL fork](nccl.md) is 8-9 % faster on prompts than the layer. Its own route uses the cards' copy engines.
- **Video upscaling's encoding and decoding of the frames**: SeedVR2 runs them on the working card alone, so only its
  upscaling gains. A 33-frame clip finished 3-6 % sooner, a 99-frame clip 13 %.
- **Video upscaling with my SeedVR2 patches, on a machine with RAM to spare**: system RAM comes close to the second
  card (720p: 8.4 s against 7.4; on 99 frames with pinned RAM 22.1 against 22.3). Through the layer, start it with
  `PYTORCH_CUDA_ALLOC_CONF=backend:native`
  ([results](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works)).
- **Small messages**: the NCCL fork's kernels finish 4-256 KiB all-reduces 24-45 % sooner than NCCL over real P2P.
  The layer gives NVIDIA's NCCL real P2P's speed, not more.

## Will it work for you

| Your situation | The layer |
|---|---|
| GeForce cards of one generation on NVIDIA's stock driver | **works** on three RTX 3090s (driver 615 open); other GeForce cards of one generation should, not tested yet |
| Cards of different generations | **works**: a Tesla V100, an RTX 3090 and an RTX 2060, every pair and all three; an RTX 3060 with a GTX 1070 Ti (NVIDIA's closed driver 580) |
| Cards that already have CUDA P2P (the P2P guide's patched driver, two Tesla V100s) | not needed: the layer leaves those pairs to NVIDIA |
| Cards with CUDA P2P beside a card that needs the layer (two Tesla V100s and an RTX 3090) | **not tested yet**. Once a card pairs with any other card through the layer, the layer holds that card's memory for every pair, so the two V100s also go through the layer, across PCIe: an NVLink bridge between them sits idle. A job on the two V100s alone keeps NVLink when it sees only them (`CUDA_VISIBLE_DEVICES=<their two numbers>`) |
| An AMD Radeon card beside an NVIDIA card | not this page: [amd.md](amd.md) |
| Two cards behind the same chipset, or behind a mining board's switches | **does not work** where VRAMShare itself does not: behind the chipset of an AMD B550 (an Intel Z390 failed with CUDA P2P; an AMD X570 passed, with it and with VRAMShare), and behind a mining board's switches |
| Any two cards on an Intel Core CPU, which passes writes between its slots but not reads | **works, writes only**, in a layer built on 2026-12-15 or later: an RTX 3060 + RTX 3090 on a Core i9-10900KF, copies at 6.6 GB/s every word right, PyTorch's and llama.cpp's NCCL at the NCCL fork's speed with `NCCL_P2P_LEVEL=SYS`. A layer built before read across there and **copied wrong data**: rebuild it ([intel.md](intel.md)) |
| RTX 40, RTX 50 cards, four or more cards | not tested yet |

`tools/cuda-layer/check.sh` (step 2) answers this for your machine.

## 1. Build it

What it gets you: `tools/cuda-layer/lib/libcuda.so.1`, which programs load instead of NVIDIA's `libcuda.so.1`.

```bash
sudo apt install g++ libvulkan-dev
cd ~/vramshare/tools/cuda-layer
bash build.sh
```

CUDA's toolkit, 12.8 or newer, must be installed (`CUDA=` names its folder when it is not `/usr/local/cuda`).
Ubuntu's own `nvidia-cuda-toolkit` (12.4) is too old for the layer. Expected:

```
built lib/libcuda.so.1: 736 functions exported, 0 other symbols
built lib/libnvidia-ml.so.1: 431 functions exported, 0 other symbols
```

The function counts depend on your driver version. "0 other symbols" must stay 0. Build it again after every driver
update: the layer passes each call to the driver's own functions, and their list changes between versions.

## 2. Check it on your cards

What it gets you: a yes or no for every pair of cards, with every word checked, before your own program runs.

```bash
tools/cuda-layer/check.sh                     # all cards; or check.sh 0,1 for two of them
PYTHON=~/venv/bin/python tools/cuda-layer/check.sh   # with the NCCL check through your PyTorch
```

Expected, at the end: `VERDICT: the layer works on this machine`. For each pair it shows the copy speed with and
without the layer. With PyTorch it also runs NVIDIA's NCCL across all the cards and names the route NCCL took:
`P2P/CUMEM` is the layer's, `SHM` is system RAM.

With a Tesla V100, a Pascal or a Maxwell card, use CUDA 12.8 or 12.9: the check builds its test programs for your
cards, and CUDA 13 dropped those. On Ubuntu 26.04 CUDA 12.9 needs two
changes: [troubleshooting](troubleshooting.md#cuda-12-on-ubuntu-2604-unsupported-gnu-version-or-exception-specification-is-incompatible).

## 3. Run your program through it

Put the layer's folder first in `LD_LIBRARY_PATH` when you start the program. Nothing else changes.

```bash
export LD_LIBRARY_PATH=~/vramshare/tools/cuda-layer/lib
export VRAMSHARE_CUDA_IPC=1          # for PyTorch's copies and vLLM; NCCL alone does not need it
torchrun --nproc_per_node=2 train.py
```

**vLLM** also needs `VLLM_SKIP_P2P_CHECK=0`. Then vLLM tests the cards itself and turns its own all-reduce on, which
is where most of its gain comes from:

```bash
LD_LIBRARY_PATH=~/vramshare/tools/cuda-layer/lib VRAMSHARE_CUDA_IPC=1 VLLM_SKIP_P2P_CHECK=0 \
  vllm serve <model> --tensor-parallel-size 2
```

Expected: no line "Custom allreduce is disabled" in vLLM's log. vLLM remembers its card test in
`~/.cache/vllm/gpu_p2p_access_cache_for_*.json`; delete those files once, so it tests again.

**llama.cpp** built with NCCL (`-DGGML_CUDA_NCCL=ON`, [guide.md](guide.md#llamacpp)) runs with NVIDIA's own NCCL
too (2.32.7 was tested). Start it with the layer's folder first in `LD_LIBRARY_PATH` and the folder of NVIDIA's
`libnccl.so.2` after it.

<a id="three-or-more-cards"></a>
**Three or more cards** also need `NCCL_P2P_LEVEL=SYS` (on an Intel CPU, two cards need it too). That is NCCL's own
rule: it keeps cards on different CPU slots on system RAM unless told otherwise, with real P2P too. llama.cpp's
prompts on three RTX 3090s: 26 % faster with it, no change without it.

### Check that it is used

Start the program once with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT`. Expected: connections `via P2P/CUMEM`. `via SHM`
means system RAM: with three or more cards, set `NCCL_P2P_LEVEL=SYS`.

### Stop using it

Start the program without the layer in `LD_LIBRARY_PATH`. Nothing was installed and nothing stays behind.

## Limits

- **PyTorch is told "no peer access", on purpose.** A program told "peer access" may read the other card's memory by
  its address, and the layer cannot give that. So only NCCL hears that the cards are paired. PyTorch's copies and
  NCCL are faster all the same.
- **One address valid on two cards in one process is not possible.** Code written for that (rare in frameworks) gets
  NVIDIA's "not supported", as without the layer.
- **A copy between cards inside `torch.cuda.graph`** fails to capture, as it does over real P2P.
- **Atomics between cards** are exact at system scope and not at device scope, as over real P2P on PCIe.
- **Containers** work, two at once too. Each needs NVIDIA's container runtime with the graphics capability
  (`NVIDIA_DRIVER_CAPABILITIES=all`, for Vulkan), the layer's folder mounted, and in the image what NVIDIA's Vulkan
  driver loads: `apt install libvulkan1 libegl1 libglvnd0 libx11-6 libxext6`.
- **A `cudaIpc` buffer opens only in a program that was handed its handle.** Another program of the same user, a
  container included, cannot ask for it. The handle format changed on 2026-12-19: two programs that share memory need
  the same build of the layer.
- **A killed program** does not take the other down: when one of two programs that share memory is killed, the other
  goes on, and the memory comes back once both are done.

## When a check fails

| What you see | What to do |
|---|---|
| `VRAMShare's nvidia-drm option is off` | VRAMShare is not loaded yet: [guide.md](guide.md), steps 6 and 7 |
| `you are not in the render group`, or `[vscuda] card N's render node ... cannot be opened` | `sudo usermod -aG render $USER`, then log in again. Until then the layer pairs no card: NCCL goes through system RAM where CUDA has no P2P |
| `the layer does not carry this pair` | the two cards share one chipset slot path, or sit on two older Intel CPU sockets, where system RAM is faster. Run `VRAMSHARE_CUDA_DEBUG=1 tools/cuda-layer/tests/bin/vscuda_test 0 1 64 1` to see the reason |
| `via SHM` with three or more cards | `NCCL_P2P_LEVEL=SYS` ([above](#three-or-more-cards)) |
| vLLM: "Custom allreduce is disabled" | `VRAMSHARE_CUDA_IPC=1 VLLM_SKIP_P2P_CHECK=0`, and delete vLLM's cache files (step 3) |
| `build.sh`: `vulkan/vulkan.h: No such file` | `sudo apt install libvulkan-dev`, or `VKINC=<folder with vulkan/vulkan.h>` |
| `[vscuda] built for libcuda.so.X, running on libcuda.so.Y`, or a crash at start after a driver update | build the layer again (step 1): it passes calls to the driver's own list of functions, which changes between versions |

Anything else: [troubleshooting.md](troubleshooting.md), and an issue with the output of `check.sh`.

## Settings

| Setting | What it does |
|---|---|
| `VRAMSHARE_CUDA` | `1` (default): only pairs where CUDA reports no peer access; `0`: the layer does nothing; `2`: every pair, for tests on cards that have CUDA P2P |
| `VRAMSHARE_CUDA_IPC=1` | `cudaMalloc` memory becomes shareable: `cudaIpc` and copies between cards through VRAMShare (PyTorch, vLLM) |
| `VRAMSHARE_CUDA_FOR` | which callers hear that cards are paired, by part of their library's file name; default `nccl`; `all` for programs that share memory only through CUDA's VMM calls |
| `VRAMSHARE_CUDA_PEERCOPY=0` | copies between cards go through system RAM again, as NVIDIA does them |
| `VRAMSHARE_CUDA_PULL` | `1` (default): a card reads from the other only when both have their own CPU slot; `0` never; `2` always. Never on an Intel Core CPU, whatever the setting |
| `VRAMSHARE_CUDA_WRITE_ONLY` | `auto` (default): on an Intel Core CPU every pair on two of its root ports is write-only: copies always pushed, `NCCL_P2P_READ_ENABLE=0` set, and `cudaIpc` buffers of the other card opened only for NCCL (other programs, such as vLLM's own all-reduce, would read through them). `1`: every pair, for tests; `0`: never |
| `VRAMSHARE_CUDA_DEBUG=1` | one line per action on the error output |
| `VRAMSHARE_CUDA_REAL`, `VRAMSHARE_NVML_REAL` | where NVIDIA's `libcuda.so.1` and `libnvidia-ml.so.1` are, when not in `/usr/lib/x86_64-linux-gnu` |
| `VRAMSHARE_NVML=0` | `nvidia-smi topo -p2p` and other NVML callers get NVIDIA's own answers |

The layer sets two NCCL settings itself, only when it carries a pair: `NCCL_IGNORE_DISABLED_P2P=2` and
`NCCL_P2P_DIRECT_DISABLE=1`. A value you set wins.

## The NCCL fork or the layer?

- **The layer** when your program brings its own NCCL (PyTorch, vLLM) and you want nothing swapped in; for vLLM's own
  all-reduce and for copies between cards, which only the layer speeds up.
- **The [NCCL fork](nccl.md)** for llama.cpp's prompts on slow slots and for many small messages. Its own route is
  faster there.

The fork also runs through the layer, with its own route off. Then it is as fast as the fork over real CUDA P2P.

## Tested on

- **Three RTX 3090s** (one behind the X570 chipset at PCIe 4.0 x4, two on CPU lanes at x8), Ryzen 9 5900X, Ubuntu
  26.04, NVIDIA's stock open driver 615.71.09 with VRAMShare's option: NVIDIA's NCCL 2.32.7, PyTorch 2.14 and 2.15,
  vLLM 0.34, llama.cpp. Three hours of load: 64,320 vLLM requests with every answer the same, 4,000 training steps,
  2,000 steps with the weights bit for bit the same with and without the layer.
- **Tesla V100, RTX 3090 and RTX 2060** on a B550 board, NVIDIA's closed driver 580: NVIDIA's NCCL on every pair
  and on all three, PyTorch, llama.cpp's perplexity unchanged.
- **RTX 3060 and GTX 1070 Ti** on a B550 board (the GTX 1070 Ti in the chipset slot), NVIDIA's closed driver 580:
  llama.cpp's layer split with its prompts on the RTX 3060, 3-5 % faster than through system RAM, perplexity unchanged.
- **RTX 3060 and RTX 3090 on an Intel Core i9-10900KF** (a reader's machine, both in CPU slots at PCIe 3.0 x8), the P2P
  guide's patched driver 620.73.04 with VRAMShare's option: copies 6.6 GB/s against 3.0 through system RAM, every word
  right; NVIDIA's NCCL through the layer with `NCCL_P2P_LEVEL=SYS` at 6.0-6.1 GB/s in PyTorch; llama.cpp's tensor split
  11-13 % faster on prompts of a dense 27B model. The layer as released before 2026-12-15 did nothing there for a user
  without root, and once that was fixed it copied wrong data, because it read across: both fixed.

Every number, with how it was measured: [results/cuda-layer.md](results/cuda-layer.md).

## How it works

Programs reach NVIDIA's driver through `libcuda.so.1`. The layer is a library of that name, found first through
`LD_LIBRARY_PATH`. It passes every call on to NVIDIA's own library, except a few dozen that deal with sharing memory, copies and
peer access. For those it answers through VRAMShare: memory a program wants to share is allocated through
[Vulkan](glossary.md#cuda-and-vulkan) on its card (the same local video memory, at full speed). Another card maps it
through VRAMShare's [dma-buf](glossary.md#dma-buf) and reads and writes it across PCIe, as with real P2P. NCCL's own
P2P route then runs unchanged. The source and its tests are in [tools/cuda-layer](../tools/cuda-layer/README.md).
