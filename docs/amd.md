<a id="an-amd-card-as-extra-memory-for-your-nvidia-card"></a>
# NVIDIA and AMD cards in one PC, working as one

- **What you get:** an NVIDIA card and an AMD Radeon card train or run one model together. PyTorch and llama.cpp
  run across both, unchanged; vLLM too, with this project's build of it for the AMD card. With VRAMShare the AMD card
  writes straight into the NVIDIA card's memory, instead of going through system RAM.
- **Who it is for:** you have an NVIDIA card and an AMD Radeon card, RX 400 series or newer, in one Linux machine.
  Up to three NVIDIA cards beside one AMD card were tested, and two AMD cards together beside two NVIDIA cards.
- **What you need first:** Linux (tested on Ubuntu 26.04 with kernel 7.0), the AMD card in a slot wired to the CPU,
  NVIDIA's driver as it is, and one small kernel module from this repository for AMD's driver. For PyTorch and vLLM,
  a ROCm PyTorch for the AMD card (your card's page says where it comes from) and a small library from this
  repository that connects the two vendors' cards.

What it did on my test machine, an RTX 3080 beside a Radeon RX 6800 XT, each on a PCIe 3.0 x4 link:

| What | Result | Whose gain |
|---|---|---|
| Training a model in PyTorch across both cards | 20 % faster card to card than through system RAM | VRAMShare's |
| A 27B model too big for the RTX 3080, in llama.cpp | 31 tokens per second across both, against 9 with the rest on the CPU | stock llama.cpp: the AMD card's memory makes the room |
| The same model with llama.cpp's tensor parallel | prompts 14-22 % faster card to card than through system RAM, generation 2-4 % faster | VRAMShare's |
| vLLM with a model too big for vLLM on the RTX 3080 | 49 tokens per second across both, with this project's vLLM build for this AMD card | VRAMShare's library lets vLLM run across the two vendors |
| The RX 6800 XT with every mix of an RTX 2060, a Tesla V100 and an RTX 3080: seven mixes, up to four cards | every check right: training ends with identical weights on every card, vLLM runs one model across all of them | VRAMShare's library |

**Against stock PyTorch:** without VRAMShare's library, PyTorch joins the two cards only through the CPU (its `gloo`
backend). On an RTX 3090 and an RX 6800 XT in PCIe 4.0 x8 slots, a small DDP training job took 24 ms per step with
the library and 75 ms with stock PyTorch at its best (gloo over four connections), 3.2 times as long; with bf16
gradients on both, 20 against 47 ms, and 19 with
the cards' copy engines as well ([all rows](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#stock-pytorch-against-the-nccl-bridge)).

**What does not get faster:** VRAMShare adds only 2-4 % to llama.cpp's text generation. In llama.cpp, a model that
fits your NVIDIA card runs fastest on that card alone. Every number, with its settings: [the results](results/amd.md).

**A spare AMD card as storage.** A Radeon RX 470's memory served the NVIDIA card's small random reads as fast as
system RAM, and 30 to 55 times faster than an NVMe SSD ([what it gets you](#what-it-gets-you)). No lookup program
uses it yet: a program needs a few lines of code for it ([how](#for-program-authors)).

**A spare AMD card holding a model's weights.** A program that keeps part of a model off the NVIDIA card can keep it
on the AMD card instead of in system RAM: an RTX 3060 12 GB with 8 GB of RAM upscaled video with SeedVR2's 7B model
(15.6 GB of weights) in 19 s per batch with them on a Radeon RX 6800 XT, as fast as streaming them from a fast NVMe
([how](#park-a-models-weights-on-the-amd-card)).

<a id="which-amd-card"></a>
## Will it work with my AMD card?

The steps on this page are the same for every AMD card. What changes with the card: where its PyTorch comes from, a
few settings, how much of a model fits on it, and every number. Its family's page has those; the commands below carry
an RX 400/500's values, and the RX 6000 page gives its own.

| Your AMD card | Storage and llama.cpp | PyTorch and vLLM | Tested | Its page |
|---|---|---|---|---|
| Radeon RX 470, 480, 570, 580 (also RX 460, 550, 560, 590: AMD's chip code `gfx803`) | yes: Linux's `amdgpu` and Vulkan | this project's ROCm build: AMD no longer ships one | an RX 470 4 GB beside an RTX 3080, five reports; beside an RX 6800 XT, a Tesla V100 and an RTX 3080, one | [RX 400/500](amd/rx-400-500.md) |
| Radeon RX 6800, 6800 XT, 6900 XT (`gfx1030`) | yes: `amdgpu` and Vulkan | PyTorch: AMD's own ROCm image; vLLM: this project's build, one command | an RX 6800 XT 16 GB beside an RTX 3080; with every mix of an RTX 2060, a Tesla V100 and an RTX 3080; beside an RX 470; three reports | [RX 6000](amd/rx-6000.md) |
| Radeon RX 9060 XT, 9070, 9070 XT, Radeon AI PRO R9700 (`gfx1200`, `gfx1201`) | storage: yes, in a reader's report; llama.cpp not tested | HIP: AMD's own ROCm; PyTorch and vLLM not tested | a reader's Radeon AI PRO R9700 32 GB beside an RTX 3090 Ti, one report | [report](../reports/ryzen9-9950x_am5_radeon-ai-pro-r9700_rtx3090ti.md#r9700-rtx-3090-ti) |
| Other Radeon cards from the RX 400 series on | should | as far as AMD's ROCm supports the card | not tested | |

Tested another pair? [Open an issue](https://github.com/Cinderella-Man/vramshare/issues) with what you ran: every tested
pair gets a report and a row here.

<a id="what-it-gets-you"></a>
## What it gets you

The RTX 3080 reads random rows from a 1 GB table. The same table sits in three places: the Radeon RX 470's video
memory, system RAM, and a fast NVMe SSD (PCIe 4.0). Every row read was checked against what the table holds.

| Each row | From the AMD card | From system RAM | From the NVMe SSD |
|---|---|---|---|
| 64 bytes | 30 million rows a second | 30 million | 0.5-0.9 million |
| 256 bytes | 11 million | 11 million | 0.5-0.9 million |
| 1 KB | 2.8 million | 2.8 million | 0.5-0.9 million |
| 4 KB | 0.7 million (2.9 GB/s) | 0.7 million | 0.5-0.9 million (2-3.8 GB/s) |
| One read on its own | 3 microseconds | 2 microseconds | 43 microseconds |

- **As fast as system RAM**, row for row. On this machine both are limited by the same thing: the NVIDIA card's own
  slot (PCIe 3.0 x4). With the NVIDIA card in a wider slot, RAM may pull ahead; that was not measured.
- **Far faster than the SSD for small rows**: 30 to 55 times for 64 bytes, 12 to 21 times for 256 bytes. An SSD reads
  4 KB at a time, however little you need. At 4 KB rows the two are about even.
- **A single read takes 3 microseconds instead of 43.** That matters when each lookup depends on the one before.
- **The data stays on the card.** A row from the SSD lands in system RAM and still has to be copied to the GPU. The
  NVIDIA card's own code reads the AMD card's memory where it is.
- **Measured with the AMD card held at full speed** ([step 4](#try-it)). With its power saving at the default, reads
  came out about 13 % slower than from RAM (2.5 against 2.9 GB/s), and a single read took 5 microseconds: still nine
  times quicker than the SSD.

So the AMD card is the place for data that has outgrown your RAM. When the data fits in RAM, RAM is just as fast and
needs nothing from this page. Every number, the machine and the second slot layout:
[results/amd.md](results/amd.md).

<a id="will-it-work"></a>
## Will it work on your machine?

- **The AMD card belongs in a slot wired to the CPU.** Behind the chipset its memory is read five times more slowly
  (0.5 GB/s). [Chipset slot and CPU slot](glossary.md#cpu-slot-cpu-lanes-chipset-slot) explains the two kinds. The
  NVIDIA card can sit in either kind; its own slot then sets the speed.
  An RX 400/500 card also needs the CPU slot for PyTorch and vLLM: behind the chipset ROCm skips it
  ([troubleshooting](troubleshooting.md#an-rx-400500-card-is-missing-from-pytorch-and-rocm-pci-rejects-atomics)).
- **A split slot needs the BIOS's Re-Size BAR on.** On a slot that the BIOS divides into narrower ones (bifurcation,
  for a splitter card), the RX 470 started only with Re-Size BAR Support on; then it ran everything, beside the RTX
  3080 on the same splitter. Without it, it did not start, and on some boots its link did not come up at all
  ([troubleshooting](troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)). NVIDIA cards worked on the
  split slot either way.
- **The AMD card must run on Linux's own `amdgpu` driver**, the default for Radeon cards from the RX 400 series on.
- **A big model on the AMD card needs the card kept awake.** An idle AMD card suspends itself after about 5 seconds,
  and `amdgpu` first copies its video memory into system RAM. With more on the card than the RAM has free, the machine
  runs out of memory ([step 4](#try-it); [troubleshooting](troubleshooting.md#the-machine-runs-out-of-memory-when-a-model-sits-idle-on-an-amd-card)).
- **The kernel must allow it.** Ubuntu's kernels do: `CONFIG_PCI_P2PDMA` and `CONFIG_DMABUF_MOVE_NOTIFY` set.
- **NVIDIA's driver as it is.** Tested with NVIDIA's closed driver 580. Nothing of NVIDIA's is replaced for this
  direction: the NVIDIA card reading the AMD card.
- **Two vendors, two builds.** CUDA programs cannot run on the AMD card. For storage they do not need to: the NVIDIA
  card does the reading. PyTorch and vLLM run one copy per card, the CUDA build on the NVIDIA card and the
  [ROCm](glossary.md#rocm-hip) build on the AMD card ([below](#pytorch-and-vllm-across-both-cards)).

<a id="try-it"></a>
## Try it

These steps load the module until the next reboot and run the storage test. Nothing is installed for good.

1. **Both cards are seen.** Run `lspci | grep -E "VGA|3D"` and `vulkaninfo --summary`.
   Expected: both cards in both lists, the AMD card as `RADV`.
   If the AMD card is missing from `lspci`, the kernel log (`sudo dmesg | grep -i -E "amdgpu|retrain"`) usually says
   why: see [troubleshooting](troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot).
2. **The AMD card is on CPU lanes.** Run `lspci -tv`.
   Expected: the AMD card is **not** listed under the chipset's bridge. On an AMD board that is the branch with the
   chipset's USB and SATA controllers.
   If it is, move it to a CPU slot before going on; the test still runs, at a fifth of the speed.
3. **Build and load the module for AMD's driver.** It tells `amdgpu` that NVIDIA cards may have its video memory, and
   on an RX 6000 or newer it maps the NVIDIA card's memory uncached, so that card's writes arrive in order. `dwarves`
   brings `pahole`, which the build needs for that second part.
   ```bash
   sudo apt install build-essential linux-headers-$(uname -r) dwarves
   make -C tools/amd
   sudo insmod tools/amd/amdgpu_nv_peer.ko
   sudo dmesg | tail -4
   ```
   Expected: `amdgpu_nv_peer: NVIDIA importers of amdgpu dma-bufs get VRAM (peer2peer) where amdgpu allows P2P` and
   `imports of NVIDIA VRAM mapped uncached (gmc_v10_0_get_vm_pte)`, the same for `gmc_v11_0` and `gmc_v12_0`. If it
   says `built without BTF (pahole)`, an RX 400/500 is fine; an RX 6000 or newer needs `pahole`, then the build
   again. If it says `takes other arguments on this kernel`, the module does not know that kernel: on an RX 6000 or
   newer the NCCL bridge then sends that card's data through system RAM ([the limits](#limits)). After a kernel
   update, run `make -C tools/amd` again before loading it: each build reads the running kernel.
   If `insmod` says `Key was rejected by service`, Secure Boot is on and the module must be signed first
   ([Secure Boot, MOK](glossary.md#secure-boot-mok)). If the log says `cannot probe amdgpu_dma_buf_attach`, see
   [the limits](#limits).
4. **Keep the AMD card awake, and at full speed (optional).** By default an idle AMD card suspends itself after about 5
   seconds, and `amdgpu` first copies everything in its video memory into system RAM: with a big model on the card that
   can run the machine out of memory. Its clocks and slot also slow down, and reads from it come out about 13 % slower.
   The first line below keeps it awake (needed with a model bigger than your free RAM); the second holds it at full
   speed (optional); both until the next reboot:
   ```bash
   D=$(dirname $(grep -ls 0x1002 /sys/class/drm/card*/device/vendor | head -1))
   echo on | sudo tee $D/power/control
   echo high | sudo tee $D/power_dpm_force_performance_level
   ```
   Expected: `cat $D/power/runtime_status` says `active`, and `cat $D/current_link_speed` says `8.0 GT/s PCIe` (PCIe
   3.0) or more. To undo, write `auto` to both files; the kernel option `amdgpu.runpm=0` keeps it awake for good.
5. **Run the storage test.** It needs the CUDA toolkit and the Vulkan headers (`libvulkan-dev`).
   ```bash
   cd tools/amd
   nvcc -O2 -std=c++17 -arch=native xv_lookup.cu -o xv_lookup -lvulkan -lcuda
   sudo ./xv_lookup 1024
   ```
   It reads with CUDA device 0 and puts the table on the first AMD card; with several NVIDIA cards, choose one with
   `CUDA_VISIBLE_DEVICES`. `sudo` lets it show where `amdgpu` keeps the table.
   Expected: the line `[AMD table] amdgpu_gem_info: ... VRAM VISIBLE pin count 1`; a table with rows for
   `NVIDIA VRAM (local)`, `AMD VRAM (VRAMShare)` and `system RAM (pinned)`, the AMD rows near the system RAM rows; and
   `ALL OK` at the end.
   If the AMD rows show about 0.5 GB/s, the AMD card is behind the chipset (step 2). If the `[AMD table]` line says
   `GTT` instead of `VRAM`, the module is not loaded (step 3): the table went to system RAM without a word, and the
   AMD rows then show exactly the system RAM numbers
   ([troubleshooting](troubleshooting.md#the-nvidia-cards-copies-into-an-amd-cards-memory-run-at-system-ram-speed)).
6. **Compare with your SSD (optional).** `gcc -O2 -pthread xv_ssd.c -o xv_ssd`, then
   `./xv_ssd /path/on/the/ssd/test.bin 8 32 10`. It writes an 8 GB file there; delete it afterwards. Name a file that
   does not exist yet: `xv_ssd` overwrites the path it is given, an existing file or a disk device included.
7. **Undo.** `sudo rmmod amdgpu_nv_peer`. A reboot does the same.

<a id="the-other-direction"></a>
### The other direction: the AMD card using the NVIDIA card's memory

You need this for [VRAMShare's tensor parallel](#vramshares-tensor-parallel-for-long-chats), where each card writes
into the other's memory. The AMD card needs VRAMShare's `nvidia-drm` on the NVIDIA side.

1. **Load VRAMShare's `nvidia-drm`**: [the guide, steps 5 to 7](guide.md#5-install-the-driver). It replaces NVIDIA's
   until the next reboot.
   Expected: `sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` says `Y`.
2. **Copy both ways and check every word.** Keep `amdgpu_nv_peer` loaded (step 3 above).
   ```bash
   cd tools/amd
   g++ -O2 -std=c++17 xv_dmabuf.cpp -o xv_dmabuf -lvulkan
   ./xv_dmabuf 0 1 64
   ./xv_dmabuf 1 0 64
   ```
   The first number is the card that owns the memory, the second the card that copies into it. The program lists
   the cards first; pick their numbers from that list.
   Expected: both runs end with `ALL OK`.
   If the run with the AMD card copying ends in `VK_ERROR_DEVICE_LOST` and the kernel log says `Not enough memory for
   command submission`, NVIDIA's own `nvidia-drm` is loaded: after a reboot it is back
   ([troubleshooting](troubleshooting.md#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission)).

<a id="one-model-across-both-cards"></a>
## One model across both cards (llama.cpp)

When a model does not fit your NVIDIA card, llama.cpp runs the rest on the CPU, from system RAM. An old AMD card can
take that part instead. llama.cpp can drive the NVIDIA card through CUDA and the AMD card through Vulkan in one
program, with no change and no VRAMShare. VRAMShare speeds up one of llama.cpp's modes, tensor parallel.

<a id="what-each-option-gave"></a>
### What each option gives

Which option is fastest depends on the AMD card and the model file. On an RX 470 beside an RTX 3080, with a 14.4 GB
file of a 27B model: the NVIDIA card alone, with the rest on the CPU, generated 11 tokens per second; both cards with
stock llama.cpp 25; a smaller 10.9 GB file on the NVIDIA card alone 47, at some cost in quality. Prompts got slower
with the RX 470 in stock llama.cpp (200 against 440 tokens per second); the offload patch below made them faster than
on the NVIDIA card alone (860). Every option with its numbers: [on the RX 400/500 page](amd/rx-400-500.md#llamacpp).

- **Try a smaller file on the NVIDIA card alone first**, if its answers are good enough for you.
- **The AMD card pays off when the file you want does not fit.** Long chats then stay usable too.
- **The same model file gives the same answers** in every option.

<a id="both-cards-stock-llamacpp"></a>
### Both cards, stock llama.cpp

1. **Build llama.cpp with CUDA and Vulkan.**
   ```bash
   sudo apt install -y build-essential cmake libvulkan-dev libegl1 libdrm2 glslc nvidia-cuda-toolkit
   git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
   cmake -S ~/llama.cpp -B ~/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_VULKAN=ON
   cmake --build ~/llama.cpp/build -j8 --target llama-server llama-bench
   ~/llama.cpp/build/bin/llama-bench --list-devices
   ```
   Expected: `CUDA0` is your NVIDIA card, and the Vulkan list has your AMD card (`RADV`) and the NVIDIA card again.
2. **Let Vulkan drive only the AMD card.** Its number in the Vulkan list above, here `0`:
   ```bash
   export GGML_VK_VISIBLE_DEVICES=0
   ~/llama.cpp/build/bin/llama-bench --list-devices
   ```
   Expected: `CUDA0` (NVIDIA) and `Vulkan0` (AMD), nothing else.
3. **Run with the split set by hand.** `-ts 4,1` puts four fifths of the model on the NVIDIA card and one fifth on
   the AMD card: right for 12 GB beside 4 GB. Split by the two cards' memory and give the AMD card a bit less than its
   share; your card's page has the splits measured on it.
   ```bash
   ~/llama.cpp/build/bin/llama-server -m model.gguf -ngl 99 -sm layer -dev CUDA0,Vulkan0 -ts 4,1 \
     -c 32768 -ctk q8_0 -ctv q8_0
   ```
4. **Check that the AMD card did not overflow.** When it runs out of video memory, its driver quietly uses system
   RAM instead (GTT), and generation crawls: about 5 tokens per second on the test machine.
   ```bash
   D=$(dirname $(grep -ls 0x1002 /sys/class/drm/card*/device/vendor | head -1))
   cat $D/mem_info_gtt_used    # before starting llama.cpp, and again while it generates
   ```
   Expected: the number grows by less than about 250 MB. If it grows by more, give the AMD card less (`-ts 5,1`) or
   use a shorter context (`-c`) ([troubleshooting](troubleshooting.md#llamacpp-with-an-amd-card-generation-crawls-at-about-5-tokens-a-second)).

Leave out `-ts` only after checking step 4: llama.cpp then splits by free memory, and on the test machine that gave the
RX 470 too much. A build with Vulkan alone also works (`-DGGML_VULKAN=ON` only, no `-dev`), a little slower: 22 and
19 tokens per second.

<a id="both-cards-with-the-offload-patch"></a>
### Both cards, with the offload patch (faster prompts)

The AMD card speeds up generation as above, and prompts stop slowing down: the NVIDIA card does the prompt work for the
AMD card's layers too. On an RX 470 beside an RTX 3080, with the same file: prompts 860 tokens per second instead of
200 (1,090 with bigger batches), generation 25. The patch is `sched-offload-peer` from [my llama.cpp patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp),
applied to the newest llama.cpp. It is experimental and was measured on this machine only. It is for a slow second
card: beside a fast one (a Radeon RX 6800 XT) it made prompts slower (827 tokens per second against 1,096 without it),
so leave it off there.

1. **Get llama.cpp and the patches, and apply the patch.**
   ```bash
   git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
   git clone https://github.com/Cinderella-Man/patches ~/patches
   ~/patches/ggml-org/llama.cpp/apply.sh -C ~/llama.cpp --branch patched sched-offload-peer
   ```
   Expected: `Applied 2 patch(es) on ...` (the offload and `llama-outputs-cap`, which it needs). If it says a patch
   does not apply, it prints the llama.cpp commit the patches were last tested on and how to use them there.
2. **Build with CUDA and Vulkan** with step 1's `cmake` lines above, in `~/llama.cpp`.
3. **Run with the offload on and big prompt batches.**
   ```bash
   export GGML_VK_VISIBLE_DEVICES=0      # the AMD card's number, as in step 2 above
   GGML_SCHED_OFFLOAD_PEER=1 ~/llama.cpp/build/bin/llama-server -m model.gguf -ngl 99 -sm layer \
     -dev CUDA0,Vulkan0 -ts 4,1 -b 2048 -ub 2048 -c 32768 -ctk q8_0 -ctv q8_0 -np 1
   ```
   - `-b 2048 -ub 2048` matters: the NVIDIA card copies the AMD card's layers once per batch of prompt tokens, so big
     batches pay.
   - Keep `-ngl 99` and `-ts 4,1`: without them llama.cpp's automatic fit keeps a margin on each card and puts part
     of the model on the CPU (answers at 10 tokens per second instead of 24).
   - `-np 1` serves one chat at a time; llama-server's default of several at once needs more working memory than a
     12 GB card has left here, and it then stops at start with `cudaMalloc failed: out of memory`.
   - Without the patch, keep the default batches instead: on a 4 GB AMD card, at 2,048 tokens its working memory no
     longer fits, part of it moves to system RAM, and generation drops (24 to 21 tokens per second on the RX 470).
   - Check the AMD card for overflow as in step 4 above.

   Expected: the server starts and answers. Short messages and the answers run as fast as without the patch: prompts
   under 256 tokens stay on the AMD card.

   With a shorter context there is room for bigger batches, which read prompts faster; here 4,096 tokens beside a
   12,000-token context:
   ```bash
   GGML_SCHED_OFFLOAD_PEER=1 ~/llama.cpp/build/bin/llama-server -m model.gguf -ngl 99 -sm layer \
     -dev CUDA0,Vulkan0 -ts 4,1 -b 4096 -ub 4096 -c 12288 -ctk q8_0 -ctv q8_0 -np 1
   ```
   A shorter context also leaves the NVIDIA card room for more layers (a larger first number in `-ts`), which speeds
   up prompts and answers alike. What each of these gave on an RX 470:
   [the offload patch's numbers](amd/rx-400-500.md#llamacpp-offload-patch).

With VRAMShare's `amdgpu_nv_peer` loaded, a second patch, `offload-peer-vramshare`, lets the NVIDIA card read those
layers straight from the AMD card's memory, with no CPU and no system RAM in the copy. On the test machine it is as
fast as the copy through RAM, because the NVIDIA card's PCIe 3.0 x4 slot limits both. It is meant for faster links,
such as both cards behind a PCIe switch; that case is not tested yet.

<a id="vramshares-tensor-parallel-for-long-chats"></a>
### VRAMShare's tensor parallel: faster prompts

Since 2026-12-10 llama.cpp's own tensor parallel works well with an AMD card. VRAMShare's part is speed: on an RTX
3080 + Radeon RX 6800 XT it read prompts 14-22 % faster and generated 2-4 % faster than stock tensor parallel
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)). Tensor parallel itself (stock
too) generates faster than the split by layer in long chats; the split by layer still reads prompts fastest, so for a
long prompt with a short answer it finishes first.

[Tensor parallel](glossary.md#tensor-parallel-tensor-split-layer-split): both cards work on every layer and add up
their results after each one. VRAMShare lets them add straight into each other's memory instead of through system
RAM. It needs [both directions](#the-other-direction) working and one patch, `vulkan-allreduce-shared-vram` from
[my llama.cpp patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp), applied to the newest llama.cpp:

```bash
unset GGML_VK_VISIBLE_DEVICES      # if set for the stock split above: this mode needs both cards in Vulkan
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp                       # if not there yet
git clone https://github.com/Cinderella-Man/patches ~/patches # if not there yet
~/patches/ggml-org/llama.cpp/apply.sh -C ~/llama.cpp --branch patched vulkan-allreduce-shared-vram
cmake -S ~/llama.cpp -B ~/llama.cpp/build-vk -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build ~/llama.cpp/build-vk -j8 --target llama-server llama-bench
GGML_VK_ALLREDUCE_P2P=1 ~/llama.cpp/build-vk/bin/llama-server -m model.gguf -ngl 99 -sm tensor \
  -dev Vulkan1,Vulkan0 -ts 10,3 -c 32768 -ctk q8_0 -ctv q8_0 -np 1
```

`-np 1` serves one chat at a time. With llama-server's default of several, the same line started but ran at half
speed on the test machine (a 2,400-token prompt at 20 tokens per second, answers at 11, against 110 and 20 with
`-np 1`): the extra working memory did not fit the AMD card.

`-dev` names the NVIDIA card first: on the test machine the RX 470 was `Vulkan0` and the RTX 3080 `Vulkan1`
(`--list-devices` shows yours). `-ts 10,3` was the split that fit a 32,000-token context on 12 GB beside 4 GB; your
card's page has the splits measured on it.

Expected in the log: `all-reduce writes straight into peer VRAM (dma-buf P2P)` and `P2P all-reduce: ... MiB receive
buffer in each device's VRAM`. Check the AMD card for overflow as in step 4 above. If the log says `P2P all-reduce
needs nvidia-drm with peer_vidmem_dmabuf=1 (VRAMShare), using host memory`, VRAMShare's `nvidia-drm` is not loaded
(after a reboot NVIDIA's own is back), and llama.cpp adds up through system RAM at the stock speed. (Older copies of
this change stopped instead, with `device lost` after `Not enough memory for command submission`.)

<a id="pytorch-and-vllm-across-both-cards"></a>
## PyTorch and vLLM across both cards

- **What you get:** PyTorch training and vLLM run one job across your NVIDIA card and your AMD card, with no change to
  them, the way they run across two NVIDIA cards. The gain is memory: a model too big for vLLM or PyTorch on the
  NVIDIA card runs across both. With an AMD card that computes about as fast as the NVIDIA card, the gain is also
  speed: an RTX 3060 and a Radeon RX 6800 XT trained one LoRA in musubi-tuner 1.76 times as fast as the RTX 3060 alone
  ([below](#a-lora-in-musubi-tuner-on-both-cards)). With an RX 470 beside an RTX 3080: in vLLM 7 times faster than with part of it in
  system RAM; in training at the NVIDIA card's full speed, 10 % faster than the best I could do with system RAM
  ([step 3](#pytorch-and-vllm-step-3)).
- **Who it is for:** one NVIDIA card and one AMD card, and a model or a training job that does not fit the NVIDIA card.
- **What you need first:** Docker; a CUDA PyTorch on the machine (and vLLM 0.35.0 for step 4); `nvcc` and the Vulkan
  headers; a ROCm PyTorch for the AMD card, in an image or on the machine. For the Radeon RX 400/500 series AMD no
  longer ships one: build this project's, once ([RX 400/500: what you need](amd/rx-400-500.md#software)). VRAMShare's
  `nvidia-drm` change is optional: without it the data goes through system RAM. With both cards on CPU lanes, VRAMShare's routes were faster: the library's all-reduce up to a third faster; vLLM and training
  ran at the same speed either way ([details](#pytorch-and-vllm-limits)).

On an RX 470 beside an RTX 3080, a model too big for vLLM on the RTX 3080 (Yi-1.5-6B in fp16) generated 37-40 tokens
per second across both, against 5 with vLLM's own CPU offload, every token the same as on the RTX 3080 alone
([the table](amd/rx-400-500.md#vllm)). llama.cpp runs that model on the RTX 3080 alone, faster: the AMD card is for
programs that need vLLM or PyTorch. A model that fits the NVIDIA card gets slower across both: the pair runs at the
AMD card's pace.

**How it works, in one paragraph.** Each card runs its own copy of the program: the CUDA build on the NVIDIA card, the
ROCm build on the AMD card ([one process per card](glossary.md#one-process-for-all-cards-or-one-process-per-card)).
Both load a small library from this repository in place of [NCCL](glossary.md#nccl) (and AMD's RCCL), and their
calls meet in it. The data goes through system RAM, or straight into the NVIDIA card's memory when VRAMShare's
`nvidia-drm` change is loaded. Reference: [tools/amd/nccl-bridge](../tools/amd/nccl-bridge/README.md).

<a id="pytorch-and-vllm-step-1"></a>
### Step 1: build the library for both cards

What it gets you: the library each side loads instead of NCCL. Run in this repository's folder. `AMD_IMAGE` and
`GFX` are your AMD card's image and chip code, from its page; here an RX 400/500's. The last command builds the AMD
side inside that image, and the later steps read `AMD_IMAGE` too.

```bash
cd tools/amd/nccl-bridge
export AMD_IMAGE=gfx803-next/rocm10.2-ours:latest GFX=gfx803
./build.sh cuda sm_86
docker run --rm -v "$PWD/..:$PWD/.." -w "$PWD" --entrypoint ./build.sh $AMD_IMAGE hip $GFX
```

Expected: `build-cuda/libnccl.so.2` and `build-hip/librccl.so.1`, each with four test programs. `sm_86` is the RTX 30
series; use `sm_75` for the RTX 20 series and `sm_89` for the RTX 40 series. With a ROCm PyTorch installed on the
machine instead of an image, run `./build.sh hip $GFX` there and set `AMD_PY` to that Python for the later steps
(`run-pair.sh`'s header lists its settings).

<a id="pytorch-and-vllm-step-2"></a>
### Step 2: check that the two cards work together

What it gets you: every operation PyTorch uses between cards, checked against values computed on the CPU.
`run-pair.sh` starts a Python script on both cards: the NVIDIA side with `CUDA_PY`, the AMD side in its container.

```bash
CUDA_PY=~/venv-cuda/bin/python examples/run-pair.sh examples/torch_check.py
```

Expected: `[nvidia] ... 471 checks, 0 failed`, `[amd] ... 471 checks, 0 failed`, then `exit: nvidia rank 0, amd rank
0`. If it stops or fails: [troubleshooting](troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails).

<a id="pytorch-and-vllm-step-3"></a>
### Step 3: a training job

What it gets you: a small training job with PyTorch's DDP across both cards, compared with the same job on one card.

```bash
CUDA_PY=~/venv-cuda/bin/python examples/run-pair.sh examples/train_check.py --mode ddp --backend nccl
```

Expected: a `median step` line from each card and `exit: nvidia rank 0, amd rank 0`. Your own training script runs the
same way: `run-pair.sh your_script.py`, with `torch.distributed.init_process_group("nccl")` as on NVIDIA cards.
On an RTX 3090 and an RX 6800 XT a step took 24 ms; `--backend gloo` runs the same job as stock PyTorch would, through
the CPU, at 86 ms, and at 75 with four connections (`GLOO_SOCKET_IFNAME=lo,lo,lo,lo` in place of `run-pair.sh`'s
`lo`) ([numbers](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#stock-pytorch-against-the-nccl-bridge)).
`--mode fsdp` runs FSDP2. `--compress bf16` sends the gradients in bf16, half the bytes on the link: on an RTX 3090 and
an RX 6800 XT this job's steps took 17-20 % less, 28-29 % with the 3090 behind the chipset
([numbers](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rx6800xt_rtx3090-chipset.md#the-nccl-bridge-behind-the-chipset)).
In your own DDP script that is one line after wrapping the model:
`model.register_comm_hook(None, torch.distributed.algorithms.ddp_comm_hooks.default_hooks.bf16_compress_hook)`.
With FSDP2 the same is `fully_shard(..., mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.bfloat16))`: 8-16 % here,
less than DDP because the parameters still cross in fp32. With DDP and both cards in CPU slots at PCIe 4.0, `XCCL_N2A=auto`
before the command sends the large transfers to the AMD card out of the NVIDIA card's memory: DDP's steps took 6 %
less on an RTX 3090 and an RX 6800 XT, FSDP2's up to 5 % more
([numbers](../tools/amd/nccl-bridge/README.md#two-nvidia-to-amd-lanes)). With DDP and larger batches, `XCCL_CE=1 XCCL_SLOT_KB=4096`
moves the large transfers with the cards' copy engines and leaves their compute units to the model: on the same pair
DDP's steps took 5-9 % less with 256 and 1,024 rows per card, FSDP2's up to 12 % more
([numbers](../tools/amd/nccl-bridge/README.md#copy-engines)); not together with `XCCL_N2A=auto`.

<a id="training-a-model-too-big-for-the-nvidia-card"></a>
**A model too big for the NVIDIA card.** [`examples/train_big.py`](../tools/amd/nccl-bridge/examples/train_big.py)
fully fine-tunes a Qwen3 model with its embedding table (one vector for each of the 152,000 tokens it knows) and that
table's optimizer state on the AMD card, and everything else on the NVIDIA card. It uses Qwen3-0.6B with its own
output layer: 0.75 billion parameters, 12 GB of training state with AdamW, more than an RTX 3080 holds. Download the
model first (`hf download Qwen/Qwen3-0.6B`), then:

```bash
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ | head -1)
CUDA_PY=~/venv-cuda/bin/python examples/run-pair.sh examples/train_big.py --mode pair --model $M
```

Expected: a line per step with the loss and the tokens per second, then `RESULT pair: median ... tokens/s` and `exit:
nvidia rank 0, amd rank 0`. For comparison on the NVIDIA card alone: `~/venv-cuda/bin/python examples/train_big.py
--mode ram --model $M` keeps the table in system RAM, `--mode alone` shows the out-of-memory. It trains on random
token ids, which measure the speed just as well; `--text <file>` trains on your text (it needs the `tokenizers` package
on both sides). With a fast AMD card, `--amd-layers N` also puts the first N layers on it, so both cards compute; on an
RX 6800 XT `--amd-layers 6` was the fastest ([its page](amd/rx-6000.md#what-it-gave)).

On an RX 470 beside an RTX 3080 the RTX 3080 alone ran out of memory, and PyTorch's ready-made CPU offload (FSDP2)
too. With the table on the RX 470 the model trained at 5,060 tokens per second, the RTX 3080's full speed; with the
table in system RAM at 4,610 (`--mode ram`, the best code I wrote) and 3,220 (`--mode ram-plain`, the obvious code).
The loss was the same, step for step. PyTorch's own gloo backend, without this repository's library, did nearly as well
(`--backend gloo`: 4,970): here the AMD card's memory is what counts, not the link (in the small DDP job above,
where the link counts, gloo's steps took 3.2 times as long). The table and its optimizer state
took 3 GB of the RX 470's 4 GB; a model that needs more moved would put layers on the AMD card, at its pace (not
measured). All numbers, and what was not measured: [RX 400/500: training](amd/rx-400-500.md#training).

<a id="a-lora-in-musubi-tuner-on-both-cards"></a>
**A LoRA in musubi-tuner on both cards: faster than the NVIDIA card alone.** With an AMD card that computes about as
fast as the NVIDIA card, both can train one job and finish sooner. [musubi-tuner](https://github.com/kohya-ss/musubi-tuner)
(LoRA training for Wan, HunyuanVideo, FLUX and Qwen-Image) runs across the pair through `run-pair.sh`, with a small
wrapper and a patch that lets the faster card compute more images per update:
[the patch and the steps](https://github.com/Cinderella-Man/patches/tree/main/kohya-ss/musubi-tuner#train-on-an-nvidia-and-an-amd-card-together-0002).
On an RTX 3060 and a Radeon RX 6800 XT, a Wan 2.1 1.3B LoRA trained at 4.23 images per second, against 2.41 on the
RTX 3060 alone (1.76 times) and 2.02 on the RX 6800 XT alone. Both cards ended with the same weights, bit for bit. An
RX 6000 card trains in fp16: in bf16 it was 2.5 times slower. All numbers:
[the report](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060-splitter_rx6800xt-chipset.md#rtx-3060-rx-6800-xt-musubi).

<a id="more-than-two-cards"></a>
**More than two cards.** The library also makes one job of three or more cards, NVIDIA and AMD mixed, one process per
card ([how](../tools/amd/nccl-bridge/README.md#more-than-two-cards)). `examples/run-group.sh` starts a script on every
card (NVIDIA cards first, then AMD cards, or the order in `CARDS`), and
[`examples/train_pipe.py`](../tools/amd/nccl-bridge/examples/train_pipe.py) trains a model too big for any one of them
as a pipeline across all of them. The two cards with the most free memory take the ends (the embedding table and the
output layer); each card times one layer first, and the layers are shared so the slowest card holds the others up as
little as possible, each within its free memory:

```bash
CUDA_PY=~/venv-cuda/bin/python examples/run-group.sh examples/torch_check.py
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/*/ | head -1)
CUDA_PY=~/venv-cuda/bin/python examples/run-group.sh examples/train_pipe.py --model $M
```

Expected: `... checks, 0 failed` from every card, then the layers each card took and a line per step with the loss.
On a machine with little RAM, `MEM_TOTAL=6000M` (RAM minus a gigabyte or so) keeps the whole job under that cap, so it is
stopped rather than the machine; each AMD card runs in the image for its chip (an RX 470 the RX 400/500 image, an RX
6800 XT AMD's), or the one `AMD_IMAGE_0`, `AMD_IMAGE_1` name. Such a pair can't share AMD's RCCL (it has no RX 400/500
build), so the two talk to each other through system RAM, slower; the library chooses that by itself and prints
why. The same holds for NVIDIA cards whose Pythons bring different NCCL versions; `XCCL_GROUP_LIB` pointing every
NVIDIA card at one NCCL file keeps them on NCCL.
Tested so far on three RTX 3090s, one of them playing the AMD card: Qwen3-1.7B (2 billion parameters with its own
output layer, about 32 GB of training state) trained across the three at 4,960 tokens per second, and ran out of memory
on one alone. With a real AMD card: an RTX 2060, a Tesla V100, an RTX 3080 and a Radeon RX 6800 XT trained one job with
identical weights on all four, and the same Qwen3-1.7B fine-tune ran as a pipeline across them at 1,843 tokens per
second where the V100 alone ran out of memory ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060)).
Every mix of those cards works the same way: the RX 6800 XT with each combination of the three NVIDIA cards (seven
mixes) passed the same checks, PyTorch training and vLLM across all of a mix's cards
([every mix](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-every-mix)).

<a id="pytorch-and-vllm-step-4"></a>
### Step 4: one model in vLLM

What it gets you: a model split across both cards, most of it on the NVIDIA card. vLLM 0.35 needs one patch on the
NVIDIA side to split a model this way (pipeline parallel); the AMD image has it already.

```bash
git clone https://github.com/Cinderella-Man/patches.git ~/patches
patch -p1 -d "$(~/venv-cuda/bin/python -c 'import site; print(site.getsitepackages()[0])')" \
  < ~/patches/vllm-project/vllm/next/patches/0002-V1-Pipeline-parallelism-with-the-external_launcher-backend.patch
XMEM_NVIDIA=0.95 XMEM_AMD=0.92 VLLM_PP_LAYER_PARTITION=28,4 CUDA_PY=~/venv-cuda/bin/python \
  examples/run-pair.sh examples/vllm_pair.py --model <model folder> --pp 2 \
  --max-batched 1024 --blocks 128 --arch MistralForCausalLM
```

Expected: the patch prints `patching file ...` for each file; the run prints the same `ids-sha` for each prompt on
both cards, then `decode: 128 tokens in ... tok/s`.

The numbers in this command are for a 4 GB AMD card beside a 12 GB NVIDIA card; your card's page has its own
([RX 400/500's](amd/rx-400-500.md#values-for-a-4-gb-card)).

- `VLLM_PP_LAYER_PARTITION` gives the NVIDIA card (the first number) most of the layers. The AMD card's share must
  leave it room to work.
- `XMEM_NVIDIA` and `XMEM_AMD` are each card's share of its own memory.
- `--max-batched 1024 --blocks 128` keep a small AMD card from running out of memory on long prompts.
- `--arch MistralForCausalLM` is for Llama-architecture models (Llama, Yi): it runs them on vLLM's own code. Leave it
  out for Qwen models.
- `--graphs` captures CUDA and HIP graphs: faster generation, a slower start.
- `--tp 2` instead of `--pp 2` splits every layer across both cards (tensor parallel). It needs each card to hold half
  the model, so it suits models that fit both cards evenly.

Your own program: [`examples/vllm_pair.py`](../tools/amd/nccl-bridge/examples/vllm_pair.py) shows the settings vLLM
needs (`distributed_executor_backend="external_launcher"`, `disable_custom_all_reduce=True`), and `run-pair.sh` sets
the rest.

<a id="pytorch-and-vllm-limits"></a>
### Limits of this part

- **Tested with real cards in pairs and in larger mixes.** Three or more cards in one job work in the library
  ([above](#more-than-two-cards)): an RX 6800 XT with every mix of an RTX 2060, a Tesla V100 and an RTX 3080, and two
  AMD cards (an RX 6800 XT and an RX 470) with every mix of a V100 and an RTX 3080
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080)).
- **Tested pairs:** [which AMD card](#which-amd-card). Newer AMD cards would use AMD's own ROCm PyTorch instead of
  this project's image.
- **The pair runs at the slower card's pace.** Put most of the model on the NVIDIA card. In data-parallel training a
  count of images per card (musubi-tuner's `--ddp_rank_accumulation`, [above](#a-lora-in-musubi-tuner-on-both-cards))
  lets the faster card do more, so neither waits.
- **vLLM's Python API only.** vLLM's server (`vllm serve`) was not tested across the pair.
- **How much VRAMShare's memory sharing gains depends on the slots.** With the RTX 3080 behind a B550 chipset (linked
  to the CPU at PCIe 3.0), the RX 470 writes into its memory at about 2 GB/s while the RTX 3080 reads system RAM at
  about 2.8 GB/s; the library sees such a layout and takes system RAM by itself (it says so when it starts). Behind an
  X570 chipset (PCIe 4.0) it is the other way round: an RTX 3090 there and an RX 6800 XT trained with steps about 30 %
  shorter card to card than through system RAM, and the library takes that route by itself
  ([the report](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rx6800xt_rtx3090-chipset.md#the-nccl-bridge-behind-the-chipset)).
  With both cards on CPU lanes (a splitter
  in the CPU's x16 slot), VRAMShare's routes were faster: the library's all-reduce 31-34 % faster from 64 KiB to 4 MiB
  with `XCCL_TRANSPORT=vram2` (both directions card to card), 7 % faster at 64 MiB with `auto`'s choice there. vLLM's
  generation and DDP training ran at the same speed on every route, within 4 %
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
- **`XCCL_TRANSPORT=vram2` needs `amdgpu_nv_peer` loaded**, and on an RX 400/500 this project's image built after
  2026-12-09 ([its page](amd/rx-400-500.md#known-problems)). The library checks it at the start and refuses `vram2`
  otherwise, with the reason. On an RX 400/500 everything else works without it. On an RX 6000 or newer the other
  card-to-card routes need it too, loaded and built with `pahole`: without it that card's writes into the NVIDIA card's
  memory can arrive out of order. The library checks that at the start as well: without it `auto` sends that card's
  data through system RAM and says why, and a route named in `XCCL_TRANSPORT` stops with the reason.
- **Not tested on this pair:** Strata (it runs all cards in one process), SGLang, DeepSpeed (it ran only with two
  NVIDIA cards in the library's test mode), fp8.

<a id="park-a-models-weights-on-the-amd-card"></a>
## Park a model's weights on the AMD card

- **What you get:** a model too big for your NVIDIA card, and for your RAM, keeps the part that does not fit in the
  AMD card's memory. The NVIDIA card computes; before each part is needed, the AMD card writes it into the NVIDIA
  card. Measured with SeedVR2, ComfyUI's video upscaler: an RTX 3060 12 GB and a Radeon RX 6800 XT 16 GB, 8 GB of
  RAM, the 7B model (15.6 GB). The upscaling took 19.3 s per batch, the RTX 3060's own speed: 20.0 s with the weights
  streamed from a PCIe 4.0 NVMe, 29.2 s with them on an RTX 3090 on NVIDIA's own driver
  ([the report](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060-splitter_rx6800xt-chipset.md#rtx-3060-rx-6800-xt-seedvr2)). The AMD card pays where no fast NVMe streams the model:
  a SATA SSD reads about 0.5 GB/s, and this model needs 0.8 per second of computing (reasoned, not measured).
- **Who it is for:** you run a program that swaps a model's blocks in and out (SeedVR2's BlockSwap now; anything in
  PyTorch can use the same library), and you have a spare AMD card. An Intel Arc card can hold the parked memory too
  ([the Arc page](arc.md#a-model-too-big-for-the-nvidia-card-comfyui)).
- **What you need first:** [Try it](#try-it) steps 1 to 4 done (the module for AMD's driver loaded, the AMD card
  kept awake); VRAMShare's `nvidia-drm` option on ([guide.md](guide.md), steps 6 and 7) for the fast direction; CUDA's
  toolkit, the Vulkan headers and a CUDA PyTorch.

1. **Build the library.** One command, in the repository:
   ```bash
   g++ -O2 -std=c++17 -fPIC -shared tools/amd/park/vramshare_park.cpp -o tools/amd/park/libvramshare_park.so \
     -I/usr/local/cuda/include -lcuda -lvulkan
   ```
   Expected: no output, and `tools/amd/park/libvramshare_park.so` exists.
2. **Check it on your cards.** With the Python that has PyTorch:
   ```bash
   python3 tools/amd/park/park_test.py 0 2
   ```
   It parks tensors of odd sizes and 2 GiB on the first AMD card, reads them back on CUDA card 0 and compares every
   byte, then times both directions. Expected: `RESULT ALL OK` and a line `pushed by the AMD card` with its speed. If
   it says `push: not available`, VRAMShare's `nvidia-drm` option is off: parking still works, the NVIDIA card then
   reads the AMD card's memory itself, which is slow when either card sits behind the chipset (1.0 against 3.0 GiB/s
   on my machine).
3. **Use it in SeedVR2.** Apply the
   [SeedVR2 patches](https://github.com/Cinderella-Man/patches/tree/main/numz/ComfyUI-SeedVR2_VideoUpscaler) and start
   SeedVR2 with the offload device `cpu`, the parking switch and the library's folder:
   ```bash
   SEEDVR2_BLOCKSWAP_PARK=amd PYTHONPATH=~/vramshare/tools/amd/park \
     python custom_nodes/seedvr2_videoupscaler/inference_cli.py clip.mp4 --output out.mp4 \
     --dit_model seedvr2_ema_7b_fp16.safetensors --resolution 720 --batch_size 33 \
     --cuda_device 0 --dit_offload_device cpu --blocks_to_swap 36 \
     --vae_encode_tiled --vae_decode_tiled --vae_encode_tile_size 512 --vae_decode_tile_size 512
   ```
   Expected in SeedVR2's log: `15581MB parked on AMD Radeon RX 6800 XT (RADV NAVI21), pushed by it`. The 512 px tiles
   are for a 12 GB card at 720p: SeedVR2's default 1024 px decoding ran it out of memory.

**Limits:**
- **With less RAM and swap than the model file, Linux refuses to load the model at all** (`unable to mmap ... Cannot
  allocate memory`), with any offload device: SeedVR2 maps the whole file. `sudo sysctl vm.overcommit_memory=1` for
  the run, or more swap, lets it load; the file is only read.
- **On a machine with 8 GB of RAM, long clips end close to its limit**: about 640 MB were free at the end of a 99-frame
  run, 1 GB less than with an NVIDIA card holding the weights. The cause is not found yet.
- **The NVIDIA card's VAE stays the larger part of a run** (72 of 102 s here): parking speeds up only the part that
  swaps blocks.
- Parked memory stays until the program deletes the model: the park library can give single buffers back
  (`Park.free`), but this patch does not use it.

<a id="park-the-other-way-round"></a>
### The other way round: a program on the AMD card parks on an NVIDIA card

- **What you get:** ComfyUI (or any PyTorch program) running on the AMD card under ROCm keeps what does not fit in an
  NVIDIA card's memory; the NVIDIA card writes each part into the AMD card before it is needed. Measured with
  [ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload) 0.4.0 on a Radeon RX 6800 XT with an
  RTX 3090, both in slots wired to the CPU: 13.0 GB/s, as fast as RAM (14.0). With Qwen Image 2.1, level with
  ComfyUI alone at 16 and 8 GB of RAM, and 1.07x with a new prompt for each image, with nothing read from the disk
  instead of 11 GB per image ([the report](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md)).
  The Radeon's own computing (6 s a step) sets the pace there; a model that fits neither the Radeon nor RAM would gain
  more (not measured yet).
- **Who it is for:** your fast card is the AMD one, or your program runs on ROCm, and an NVIDIA card has free memory.
- **What you need first:** the same as above ([Try it](#try-it) steps 1 to 4, VRAMShare's `nvidia-drm` option, the
  library built), and PyTorch for ROCm (7.14 or later for ComfyUI's dynamic VRAM on AMD cards).

1. **Check it on your cards.** With the ROCm PyTorch:
   ```bash
   python3 tools/amd/park/nvpark_test.py
   ```
   It parks tensors of odd sizes and 2 GiB on the first NVIDIA card, copies them back into the AMD card and compares
   every byte, the way ComfyUI does it (two streams taking turns, compute between), then in PyTorch's inference mode,
   then lets the card go and parks on it again (steps 7 and 8).
   Expected: `RESULT ALL OK` and a line like `2 NVIDIA -> AMD, 2 GiB: 13.03 GB/s; the caller's thread held 0.2 ms`.
   `VRAMSHARE_PARK_NVIDIA=1` picks the second NVIDIA card. With two NVIDIA cards, `NVPARK_TEST_SECOND=1` also parks on
   the second one at the same time (step 6 of the test).
2. **Use it in ComfyUI.** ComfyUI-GPU-Offload 0.4.0 or later picks the NVIDIA card by itself when ComfyUI runs on
   ROCm (0.4.1 or later: every NVIDIA card, each timed on its own): `GPU_OFFLOAD_AMD=~/vramshare/tools/amd/park
   python main.py`. Expected in ComfyUI's log: `through VRAMShare: NVIDIA GeForce RTX 3090 (it writes into the
   working card) -> cuda:0 at 13.0 GB/s`.

<a id="done-before"></a>
## Has this been done before?

Training one job across NVIDIA and AMD cards has been done before, with code you can run. Every case I found joins
separate machines over a network, one vendor per machine:

| Project | Cards | How the two vendors connect |
|---|---|---|
| [HetCCL](https://github.com/mcrl/hetccl) ([paper](https://arxiv.org/abs/2601.22585), NeurIPS 2026) | machines of Tesla V100s and machines of Radeon PRO W7800s, under unchanged PyTorch and DeepSpeed | InfiniBand (a fast network) between the machines; one machine with both vendors is listed as future work |
| [gpubridge](https://github.com/whoisaldo/gpubridge) | one Tesla V100 and one Instinct MI50 | two machines over an ordinary network (TCP) |
| [HeteroShard](https://github.com/0xrushi/HeteroShard) | an RTX 5090 and an AMD Strix Halo | two machines over the network |
| [A PyTorch setup with UCC on AWS](https://github.com/RafalSiwek/distributed-mlops-overview) | Tesla T4 and Radeon V520 cloud machines | the network (TCP) |

Papers without published code did the same across machines: [Joint Training on AMD and NVIDIA
GPUs](https://arxiv.org/abs/2602.18007) (an H200 machine and an MI325X machine) and
[HETHUB](https://arxiv.org/abs/2405.16256). For vLLM, answers on [vLLM's
forum](https://discuss.vllm.ai/t/mixed-gpu-support/2506) say that mixing vendors is not supported.

What this page adds: both cards in one PC, with the data going card to card over PCIe (or through system RAM where
that is faster), PyTorch's usual `nccl` backend on both cards, and vLLM across the two. PyTorch's own `gloo` backend
also joins the two cards in one PC, through the CPU and system RAM: in the DDP job of [step 3](#pytorch-and-vllm-step-3)
its steps took 3.2 times as long as with this repository's library on an RTX 3090 and an RX 6800 XT, gloo tuned
([numbers](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#stock-pytorch-against-the-nccl-bridge)), and in the lookup-table training [above](#training-a-model-too-big-for-the-nvidia-card), where the
AMD card's memory counts and not the link, it ran 2 % slower. I found nobody who had published either. I searched in December
2026; if you know of earlier work, [tell me](https://github.com/Cinderella-Man/vramshare/issues) and it goes here.

<a id="for-program-authors"></a>
## For program authors

The AMD card exports a buffer of its video memory as a [dma-buf](glossary.md#dma-buf) through Vulkan
(`VK_EXT_external_memory_dma_buf`). The NVIDIA side maps it as an ordinary CUDA pointer with
[`vramshare_cuda.h`](../tools/amd/vramshare_cuda.h), a header of about 150 lines: the route the
[NCCL fork](glossary.md#nccl-fork) uses between NVIDIA cards. CUDA kernels and `cudaMemcpy` then read and write the
AMD card's memory. `tools/amd/xv_lookup.cu` does exactly this and is the example to start from.

From Python, [`tools/amd/park/vramshare_park.py`](../tools/amd/park/vramshare_park.py) hands out PyTorch tensors on the
NVIDIA card whose memory is the AMD card's (`Park(device).park(tensor)`), and copies them back with the AMD card
writing (`park.enable_push()`, `park.fetch(...)`). `park.vram_free()` says how much room is left on the parking card
(Vulkan's memory budget), for a program that sizes what it parks. SeedVR2's patch shows the use.
`park.fetch(dsts, srcs, stream, wait=...)` either holds the caller until the copies are done (`wait=True`, the default)
or queues them behind a wait on `stream` and returns at once (`wait=False`, `VRAMSHARE_PARK_ASYNC=1`); waiting was
faster while the caller had time to spare, queueing when the caller was busy (ComfyUI-GPU-Offload picks per moment).
The push's landing slots in the NVIDIA card are `VRAMSHARE_PARK_SLOTS` (2-8, default 2) of `VRAMSHARE_PARK_SLOT_MIB`
(default 64); more did not make ComfyUI faster.

Under ROCm, `NvPark(device)` does the same the other way round: `empty_like(t)` returns a placeholder (a `meta`
tensor) whose memory is on the NVIDIA card, `store(placeholder, tensor, stream)` fills it, `fetch(dsts, placeholders,
stream, wait=None)` copies back into the AMD card (queued by default, `VRAMSHARE_PARK_SYNC=1` waits), `free()` gives it
back. In `torch.inference_mode()` a slice of a placeholder forgets where it came from: pass `ptr(placeholder) + offset`
there instead. Two NVIDIA cards (or more): one `NvPark(device, nvidia_index=n)` each. The library keeps one NVIDIA card
per loaded copy, so `vramshare_park.py` loads a copy of `libvramshare_park.so` for each further card (192 MiB of
landing buffer each in the AMD card's video memory). `close()` lets a card go when the program will not use it after all
(a card behind the chipset that copies slower than system RAM): its buffers, the landing buffer and the library's CUDA
context on it. About 25 MiB stay with ROCm (HIP keeps a queue it made).

<a id="how-it-works"></a>
## How it works, briefly

Linux shares memory between devices with dma-bufs. AMD's driver gives an importing device its video memory only when
the device says it can take memory of another card (the kernel's `peer2peer` flag). NVIDIA's driver does not say so.
Its closed version is not allowed to: that part of the kernel is for GPL-licensed drivers only. So `amdgpu` moves the
buffer to system RAM for the NVIDIA card instead. The import works and the data is right, but every read crosses
system RAM, and the AMD card's own work on that buffer slows down too.

`amdgpu_nv_peer` is a small GPL module on the AMD side, about 190 lines with its comments. When an NVIDIA card
attaches to an AMD buffer, it sets that flag for the NVIDIA card, and `amdgpu`'s own checks still decide whether the
two cards can reach each other. It changes no part of NVIDIA's driver, and none of AMD's on disk: it hooks functions
of the running `amdgpu` (kprobes) until it is unloaded. One is the function that attaches a buffer. On an RX 6000 or
newer the others set how the card caches the NVIDIA card's memory. The same change as an option inside `amdgpu`
itself is a few lines.

<a id="limits"></a>
## Limits

- **Two AMD cards tested so far:** a Radeon RX 470 4 GB and a Radeon RX 6800 XT 16 GB, beside NVIDIA cards from a
  GTX 750 Ti to an RTX 3090, all on one AMD B550 board, kernel 7.0, NVIDIA's closed driver 580
  ([which AMD card](#which-amd-card), [every mix](results/amd.md)). Other AMD cards, other boards and other drivers
  are not tested.
- **No lookup program uses it yet.** The storage numbers come from the test programs above. llama.cpp's tensor parallel
  uses it ([one model across both cards](#one-model-across-both-cards)).
- **The module hooks functions of `amdgpu` by name.** A kernel that renames the attach function stops the module from
  loading (`cannot probe amdgpu_dma_buf_attach`); that function's arguments are fixed by the dma-buf interface it
  implements. The functions that set how an RX 6000 or newer caches the NVIDIA card's memory took other arguments
  before kernel 7.0, so the build reads theirs from the running kernel: where they differ, the module loads without
  that part and says `takes other arguments on this kernel`, and the NCCL bridge keeps such a card's data in system
  RAM. The module was tested on kernel 7.0 only. The same change inside `amdgpu` would not need any of this, but means
  building `amdgpu` yourself.
- **A shared buffer stays locked in the AMD card's video memory** while the NVIDIA card uses it.
- **An idle AMD card saves power** by slowing itself and its slot down. Left at the default, reads were about 13 %
  slower and a single read took 5 instead of 3 microseconds. Step 4 holds the card at full speed, at the cost of its
  idle power.
- **Several AMD cards add room, not speed** for one NVIDIA card: its own slot stays the limit.
- **NCCL programs: tested with real cards as pairs.** PyTorch and vLLM run across one NVIDIA and one AMD card with the
  library of [PyTorch and vLLM across both cards](#pytorch-and-vllm-across-both-cards). Three or more cards in one job
  work in the library ([more than two cards](#more-than-two-cards)): tested with three NVIDIA cards and an RX 6800 XT,
  in every mix of them (PyTorch training right; vLLM across all of a mix's cards, the V100 through volta-forever, with
  swap beside this machine's 8 GB of RAM).
- **Not needed to run one model across both cards.** Stock llama.cpp already splits a model across an NVIDIA and an
  AMD card. VRAMShare lets llama.cpp's tensor parallel exchange its sums through the cards' memory: on an RX 6800 XT
  pair that read prompts 14-22 % faster and generated 2-4 % faster than stock tensor parallel on llama.cpp's current
  code ([the comparison](#one-model-across-both-cards)). Older llama.cpp slowed down after long prompts with an AMD
  card ([the bug](troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)).
- **A small AMD card fills up quickly** ([RX 400/500](amd/rx-400-500.md#known-problems)).

<a id="moved-from-this-page"></a>
## Moved from this page

What was measured on one AMD card, and the values that only fit it, are on that card family's page:

| What | Where it is now |
|---|---|
| Every llama.cpp option on an RX 470 beside an RTX 3080, with its numbers | [RX 400/500: llama.cpp](amd/rx-400-500.md#llamacpp) |
| The offload patch's numbers, server runs and layer splits | [RX 400/500: with the offload patch](amd/rx-400-500.md#llamacpp-offload-patch) |
| The vLLM table for Yi-1.5-6B | [RX 400/500: vLLM](amd/rx-400-500.md#vllm) |
| The training table for a model too big for the RTX 3080 | [RX 400/500: training](amd/rx-400-500.md#training) |
| Building ROCm, PyTorch and vLLM for an RX 400/500, and its three settings | [RX 400/500: what you need](amd/rx-400-500.md#software) |
| Splits and vLLM settings for a 4 GB AMD card | [RX 400/500: values for a 4 GB card](amd/rx-400-500.md#values-for-a-4-gb-card) |
