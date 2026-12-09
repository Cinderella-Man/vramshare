# An AMD card as extra memory for your NVIDIA card

- **What you get:** your NVIDIA card reads and writes the video memory of an AMD Radeon card directly. A spare AMD
  card can then hold data that does not fit in your RAM. On the test machine the NVIDIA card read it as fast as
  system RAM (both were limited by the NVIDIA card's PCIe x4 slot), and 30 to 55 times faster than an NVMe SSD when
  each piece was 64 bytes. With pieces of 4 KB the AMD card and the SSD were even.
- **Who it is for:** you have an NVIDIA card, a spare AMD card, and data that your programs look up piece by piece
  and that is too big for VRAM and RAM. Big lookup tables, such as n-gram tables, are the example: they usually end
  up on an SSD. Tested: a Radeon RX 470 4 GB with an RTX 3080 12 GB.
- **What you need first:** Linux (tested on Ubuntu 26.04 with kernel 7.0), the AMD card in a slot wired to the CPU,
  NVIDIA's driver as it is, and one small kernel module from this repository for AMD's driver.
- **Running a model that is too big for your NVIDIA card?** An old AMD card can hold the part that would otherwise
  run on the CPU. On the test machine generation went from about 11 to 25 tokens per second, with slower prompts;
  a smaller model file on the NVIDIA card alone was faster still.
  That part is stock llama.cpp; VRAMShare adds a mode for long chats. All options, honestly compared:
  [one model across both cards](#one-model-across-both-cards).
- **Running PyTorch or vLLM?** A small library from this repository lets them run one job across the NVIDIA and the
  AMD card, unchanged. On the test machine a model too big for vLLM on the RTX 3080 generated 37 to 40 tokens per
  second across both cards, against 5 with vLLM's own CPU offload (llama.cpp, which needs less memory around the
  model, runs that one on the RTX 3080 alone, faster):
  [PyTorch and vLLM across both cards](#pytorch-and-vllm-across-both-cards).

**No lookup program uses it yet.** The storage numbers come from test programs. A program that keeps a table in the
AMD card's memory needs a few lines of code for it ([how](#for-program-authors)).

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
- **A split slot needs the BIOS's Re-Size BAR on.** On a slot that the BIOS divides into narrower ones (bifurcation,
  for a splitter card), the RX 470 started only with Re-Size BAR Support on; then it ran everything, beside the RTX
  3080 on the same splitter. Without it, it did not start, and on some boots its link did not come up at all
  ([troubleshooting](troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)). NVIDIA cards worked on the
  split slot either way.
- **The AMD card must run on Linux's own `amdgpu` driver**, the default for Radeon cards from the RX 400 series on.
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
3. **Build and load the module for AMD's driver.** It tells `amdgpu` that NVIDIA cards may have its video memory.
   ```bash
   sudo apt install build-essential linux-headers-$(uname -r)
   make -C tools/amd
   sudo insmod tools/amd/amdgpu_nv_peer.ko
   sudo dmesg | tail -2
   ```
   Expected: `amdgpu_nv_peer: NVIDIA importers of amdgpu dma-bufs get VRAM (peer2peer) where amdgpu allows P2P`.
   If `insmod` says `Key was rejected by service`, Secure Boot is on and the module must be signed first
   ([Secure Boot, MOK](glossary.md#secure-boot-mok)). If the log says `cannot probe amdgpu_dma_buf_attach`, see
   [the limits](#limits).
4. **Keep the AMD card at full speed (optional).** By default an idle AMD card slows itself and its slot down, and
   reads from it come out about 13 % slower. This holds it at full speed until the next reboot:
   ```bash
   D=$(dirname $(grep -ls 0x1002 /sys/class/drm/card*/device/vendor | head -1))
   echo on | sudo tee $D/power/control
   echo high | sudo tee $D/power_dpm_force_performance_level
   ```
   Expected: `cat $D/current_link_speed` says `8.0 GT/s PCIe` (PCIe 3.0) or more. To undo, write `auto` to both files.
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
   `./xv_ssd /path/on/the/ssd/test.bin 8 32 10`. It writes an 8 GB file there; delete it afterwards.
7. **Undo.** `sudo rmmod amdgpu_nv_peer`. A reboot does the same.

<a id="the-other-direction"></a>
### The other direction: the AMD card using the NVIDIA card's memory

You need this for [VRAMShare's tensor parallel](#vramshares-tensor-parallel-for-long-chats), where each card writes
into the other's memory. The AMD card needs VRAMShare's `nvidia-drm` on the NVIDIA side.

1. **Load VRAMShare's `nvidia-drm`**: [the guide, steps 5 to 7](guide.md#5-install-the-driver). It replaces NVIDIA's
   until the next reboot.
   Expected: `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` says `Y`.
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
program, with no change and no VRAMShare. VRAMShare adds one more mode, for long chats.

<a id="what-each-option-gave"></a>
### What each option gave on the test machine

RTX 3080 12 GB and Radeon RX 470 4 GB; Ryzen 9 3900X with 8 GB of DDR4-2667; Qwen3.8-27B, Unsloth's GGUF files.
Tokens per second, reading the prompt / generating:

| Option | Model file | Short chat | After a 32,000-token prompt |
|---|---|---|---|
| NVIDIA card alone, the rest on the CPU | IQ4_XS, 14.4 GB | 440 / 11 | 320 / 4 |
| NVIDIA card alone, a smaller file that fits | IQ3_XXS, 10.9 GB | 1,350 / 47 | 16,000 fit at most: 1,210 / 38 |
| Both cards, the smaller file (CUDA + Vulkan) | IQ3_XXS | 270 / 30 | 260 / 22 |
| **Both cards, stock llama.cpp** (CUDA + Vulkan, split by hand) | IQ4_XS | **200 / 25** | **180 / 19** |
| **Both cards, llama.cpp with the offload patch** ([below](#both-cards-with-the-offload-patch)) | IQ4_XS | **860 / 25** (1,090 with bigger batches) | **660 / 20** (after 30,700) |
| Both cards, VRAMShare's tensor parallel | IQ4_XS | 180 / 25 | **140 / 22** |
| Both cards, stock tensor parallel | IQ4_XS | 180 / 25 | 150 / 7 |
| Both cards, a bigger file | Q5_K_S, 18.8 GB | 120 / 7 | does not fit: prompts past about 4,000 tokens fill the AMD card |

- **The fastest was the smaller file on the NVIDIA card alone**, at a quality cost: on the same text its perplexity
  was 6.34 against IQ4_XS's 6.12 (lower is better). It also fit only 16,000 tokens of context; with the AMD card added
  it holds 32,000. Try it first if its answers are good enough for you.
- **The AMD card pays off when the file you want does not fit.** Generation more than doubles, and long chats stay
  usable instead of dropping to 4 tokens per second.
- **Prompts get slower** with the AMD card in stock llama.cpp: it is slow at the math. A patch moves that work to the
  NVIDIA card, which copies the AMD card's share of the model over for every prompt. Prompts then beat the NVIDIA card
  alone (860 tokens per second, 1,090 with bigger batches, against at most 880, and that only with generation at 8),
  and generation keeps its gain
  ([below](#both-cards-with-the-offload-patch)).
- **VRAMShare's tensor parallel generates about 15 % faster than the stock split after very long prompts**, and reads
  prompts about a quarter slower. For short chats it gives nothing over stock llama.cpp. Stock tensor parallel stays at 7 tokens per
  second once there is a prompt.
- **The gain depends on your RAM.** This machine has slow DDR4, which is what the CPU part waits for. With faster RAM
  the CPU part costs less and the gain shrinks; not measured.
- **The bigger Q5_K_S file is not worth it here.** On the NVIDIA card alone it froze the 8 GB machine until Linux
  stopped llama.cpp a quarter of an hour later. With the AMD card it runs, at 7 tokens per second.
- **The same model file gives the same answers** in every option (perplexity 6.12 for IQ4_XS on one card, two cards,
  tensor parallel). The RX 470 draws 70 to 90 W while it computes.

Every number with its settings: [results](results/amd.md#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp).

<a id="both-cards-stock-llamacpp"></a>
### Both cards, stock llama.cpp

1. **Build llama.cpp with CUDA and Vulkan.**
   ```bash
   sudo apt install -y build-essential cmake libvulkan-dev glslc nvidia-cuda-toolkit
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
   the AMD card: right for 12 GB beside 4 GB. Give the AMD card a bit less than its share of the memory.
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
AMD card's layers too. On the test machine, with the same file: prompts 860 tokens per second instead of 200 (1,090
with bigger batches), generation 25. The patch is `sched-offload-peer` from [our llama.cpp patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp),
applied to the newest llama.cpp. It is experimental and was measured on this machine only.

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
   - Without the patch, keep the default batches instead: at 2,048 tokens the AMD card's working memory no longer
     fits its 4 GB, part of it moves to system RAM, and generation drops (24 to 21 tokens per second here).
   - Check the AMD card for overflow as in step 4 above.

   Expected: the server starts and answers. On the test machine a 3,400-token prompt was read at about 670 tokens per
   second (a full 2,048-token batch and a smaller one, which still pays the whole copy) and the answer came at about 24.
   Short messages and the answers run as fast as without the patch: prompts under 256 tokens stay on the AMD card.

   With a 12,000-token context there is room for 4,096-token batches, which read prompts faster:
   ```bash
   GGML_SCHED_OFFLOAD_PEER=1 ~/llama.cpp/build/bin/llama-server -m model.gguf -ngl 99 -sm layer \
     -dev CUDA0,Vulkan0 -ts 4,1 -b 4096 -ub 4096 -c 12288 -ctk q8_0 -ctv q8_0 -np 1
   ```
   On the test machine the same prompt was read at about 910 tokens per second, the answer at 24. With 16,000 tokens
   of context this line started but stopped at the first long prompt with `CUDA error: out of memory`; with 32,000
   the NVIDIA card has no room for 4,096-token batches at all.

   A shorter context also leaves the NVIDIA card room for more layers, which speeds up prompts and answers alike: with
   the first line (2,048-token batches), `-c 16384 -ts 54,11` read the prompt at about 740 and answered at 25, and
   `-c 12288 -ts 55,10` at about 780 and 26. One layer more on the NVIDIA card stopped at the first long prompt.

What it gave on the test machine (tokens per second, reading the prompt / generating; Qwen3.8-27B UD-IQ4_XS):

| | Short chat | After a 30,700-token chat |
|---|---|---|
| NVIDIA card alone, set up for generation (55 layers) | 440 / 11 | 320 / 4 (50 layers, after 32,500) |
| NVIDIA card alone, set up for prompts (44 layers, `-ub 2048`) | 630 / 7 | 330 / not measured cleanly (40 layers) |
| NVIDIA card alone, set up for prompts as llama-server can run it (48 layers, `-ub 4096`) | 880 / 8 | not measured |
| Both cards, stock llama.cpp | 200 / 25 | 110 / 18 |
| **Both cards, with the patch** | **860 / 25** | **660 / 20** |
| **Both cards, with the patch, `-ub 4096`** | **1,090 / 25** | does not fit next to a 30,700-token chat |

`llama-bench`, which these rows come from, sets aside room for one result per prompt token that `llama-server` never
needs (2 GB at 2,048-token batches here). The rows with more layers or 4,096-token batches were measured with that
room capped (`LLAMA_N_OUTPUTS_MAX=64`, patch `llama-outputs-cap`), so they show what `llama-server` can run. llama.cpp
from 2026-12-08 on fits the NVIDIA card's 48-52 layers in `llama-bench` without the cap; the AMD card still needs it at
4,096-token batches.

The same file gave the same answers with and without the patch (perplexity 4.2714 against 4.2713 in 2,048-token
chunks).

With VRAMShare's `amdgpu_nv_peer` loaded, a second patch, `offload-peer-vramshare`, lets the NVIDIA card read those
layers straight from the AMD card's memory, with no CPU and no system RAM in the copy. On the test machine it is as
fast as the copy through RAM, because the NVIDIA card's PCIe 3.0 x4 slot limits both. It is meant for faster links,
such as both cards behind a PCIe switch; that case is not tested yet.

<a id="vramshares-tensor-parallel-for-long-chats"></a>
### VRAMShare's tensor parallel, for long chats

[Tensor parallel](glossary.md#tensor-parallel-tensor-split-layer-split): both cards work on every layer and add up
their results after each one. VRAMShare lets them add straight into each other's memory instead of through system
RAM. It needs [both directions](#the-other-direction) working and one patch, `vulkan-allreduce-shared-vram` from
[our llama.cpp patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp), applied to the newest llama.cpp:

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
(`--list-devices` shows yours). `-ts 10,3` was the split that fit a 32,000-token context on 12 GB beside 4 GB; `4,1`
is a little faster for short chats; `3,1` overflowed the RX 470.

Expected in the log: `all-reduce writes straight into peer VRAM (dma-buf P2P)` and `P2P all-reduce: ... MiB receive
buffer in each device's VRAM`. Check the AMD card for overflow as in step 4 above. If the log says `P2P all-reduce
needs nvidia-drm with peer_vidmem_dmabuf=1 (VRAMShare), using host memory`, VRAMShare's `nvidia-drm` is not loaded
(after a reboot NVIDIA's own is back), and llama.cpp adds up through system RAM at the stock speed. (Older copies of
this change stopped instead, with `device lost` after `Not enough memory for command submission`.)

<a id="pytorch-and-vllm-across-both-cards"></a>
## PyTorch and vLLM across both cards

- **What you get:** PyTorch training and vLLM run one job across your NVIDIA card and your AMD card, with no change to
  them, the way they run across two NVIDIA cards. The gain is memory: a model too big for vLLM or PyTorch on the
  NVIDIA card runs across both. In vLLM 7 times faster than with part of it in system RAM; in training at the NVIDIA
  card's full speed, 10 % faster than the best we could do with system RAM ([step 3](#pytorch-and-vllm-step-3)).
- **Who it is for:** one NVIDIA card and one AMD card, and a model or a training job that does not fit the NVIDIA card.
- **What you need first:** Docker; a CUDA PyTorch on the machine (and vLLM 0.35.0 for step 4); `nvcc` and the Vulkan
  headers; a ROCm PyTorch for the AMD card. AMD no longer ships one for the Radeon RX 400/500 series (RX 470, 480,
  570, 580): build ours, once, with
  [one command](https://github.com/Cinderella-Man/patches/tree/gfx803/tools/gfx803-build) (several hours of
  compiling). VRAMShare's `nvidia-drm` change is optional: without it the data goes through system RAM. With both
  cards on CPU lanes, VRAMShare's routes were faster: the library's all-reduce up to a third faster; vLLM and training
  ran at the same speed either way ([details](#pytorch-and-vllm-limits)).

| Yi-1.5-6B (12 GB in fp16), vLLM 0.35, on the test machine (both cards on the CPU's lanes) | Generating, tokens per second | Reading a 768-token prompt |
|---|---|---|
| RTX 3080 alone | does not fit (vLLM's working memory on top of the weights) | |
| RTX 3080, 0.5 GB of the model in system RAM (vLLM's CPU offload, the least that fits) | 5.1 | 688 tokens per second |
| **RTX 3080 + Radeon RX 470**, 28 of its 32 layers on the RTX 3080 | **37** (40 with graphs) | 725 tokens per second |

Every token was the same as on the RTX 3080 alone. To be fair to the other tools: llama.cpp needs less memory around
the model and runs this one on the RTX 3080 alone at 69 tokens per second, and an 8-bit file of it at 118 with nearly
the same quality; the RX 470 helps llama.cpp in fp16 only with a long context, with llama.cpp's own stock split
([every way, measured](results/amd.md#a-model-too-big-for-vllm-on-the-rtx-3080-every-way-measured)). The RX 470 is for
programs that need vLLM or PyTorch. A model that fits the NVIDIA card gets slower across both: the
pair runs at the AMD card's pace (Qwen3-0.6B: about 400 tokens per second on the RTX 3080 alone, 130 across both).
All numbers: [the report](results/amd.md#radeon-rx-470--rtx-3080-12-gb-pytorch-and-vllm-across-both-cards).

**How it works, in one paragraph.** Each card runs its own copy of the program: the CUDA build on the NVIDIA card, the
ROCm build on the AMD card ([one process per card](glossary.md#one-process-for-all-cards-or-one-process-per-card)).
Both load a small library from this repository in place of [NCCL](glossary.md#nccl) (and AMD's RCCL), and their
calls meet in it. The data goes through system RAM, or straight into the NVIDIA card's memory when VRAMShare's
`nvidia-drm` change is loaded. Reference: [tools/amd/nccl-bridge](../tools/amd/nccl-bridge/README.md).

<a id="pytorch-and-vllm-step-1"></a>
### Step 1: build the library for both cards

What it gets you: the library each side loads instead of NCCL. Run in this repository's folder. The second command
builds the AMD side inside the AMD card's image (`gfx803-next/rocm10.2-ours:latest` for an RX 400/500).

```bash
cd tools/amd/nccl-bridge
./build.sh cuda sm_86
docker run --rm -v "$PWD/..:$PWD/.." -w "$PWD" --entrypoint ./build.sh gfx803-next/rocm10.2-ours:latest hip gfx803
```

Expected: `build-cuda/libnccl.so.2` and `build-hip/librccl.so.1`, each with four test programs. `sm_86` is the RTX 30
series; use `sm_75` for the RTX 20 series and `sm_89` for the RTX 40 series.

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
`--mode fsdp` runs FSDP2.

<a id="training-a-model-too-big-for-the-nvidia-card"></a>
**A model too big for the NVIDIA card.** [`examples/train_big.py`](../tools/amd/nccl-bridge/examples/train_big.py)
fully fine-tunes a Qwen3 model with its embedding table (one vector for each of the 152,000 tokens it knows) and that
table's optimizer state on the AMD card, and everything else on the NVIDIA card. It uses Qwen3-0.6B with its own output layer: 0.75 billion
parameters, 12 GB of training state with AdamW, more than an RTX 3080 holds. Download the model first
(`hf download Qwen/Qwen3-0.6B`), then:

```bash
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ | head -1)
CUDA_PY=~/venv-cuda/bin/python examples/run-pair.sh examples/train_big.py --mode pair --model $M
```

Expected: a line per step with the loss and the tokens per second, then `RESULT pair: median ... tokens/s` and `exit:
nvidia rank 0, amd rank 0`. For comparison on the NVIDIA card alone: `~/venv-cuda/bin/python examples/train_big.py
--mode ram --model $M` keeps the table in system RAM, `--mode alone` shows the out-of-memory. It trains on random
token ids, which measure the speed just as well; `--text <file>` trains on your text (it needs the `tokenizers` package
on both sides).

| Qwen3-0.6B with its own output layer, training on the test machine | Tokens per second |
|---|---|
| RTX 3080 12 GB alone | out of memory |
| RTX 3080, the table in system RAM with PyTorch's ready-made CPU offload (FSDP2) | out of memory: it brings the table onto the card to use it |
| RTX 3080, the table in system RAM, the obvious code (`--mode ram-plain`) | 3,220 |
| RTX 3080, the table in system RAM, the best code we wrote (`--mode ram`) | 4,610 |
| **RTX 3080 + Radeon RX 470, the table on the RX 470** (`--mode pair`) | **5,060**, the RTX 3080's full speed |

The loss was the same, step for step, in every AdamW setup that ran. The RX 470 does little work here: it looks up the rows,
gets their gradient back and updates the table, so it keeps pace with the RTX 3080, and about 64 MB cross between the
cards per three-second step. Whether that went through system RAM or card to card made no difference, and PyTorch's
own gloo backend, without this repository's library, did nearly as well (`--backend gloo`: 4,970, 2 % slower): here
the AMD card's memory is what counts, and on an RX 400/500 a PyTorch for it (our image). Limits: the
table and its optimizer state took 3 GB of the RX 470's 4 GB; a model that needs more moved would put layers on the AMD
card, which then run at its pace (not measured). An 8-bit optimizer (bitsandbytes) or LoRA would let the RTX 3080
train this model alone; not measured. Adafactor fits the RTX 3080 alone and ran at 5,060 too, but with the same
settings its loss went up: another optimizer, to be tuned. All numbers:
[the report](results/amd.md#training-a-model-too-big-for-the-rtx-3080-every-way-measured).

<a id="pytorch-and-vllm-step-4"></a>
### Step 4: one model in vLLM

What it gets you: a model split across both cards, most of it on the NVIDIA card. vLLM 0.35 needs one patch on the
NVIDIA side to split a model this way (pipeline parallel); the AMD image has it already.

```bash
git clone -b gfx803 https://github.com/Cinderella-Man/patches.git ~/patches
patch -p1 -d "$(~/venv-cuda/bin/python -c 'import site; print(site.getsitepackages()[0])')" \
  < ~/patches/vllm-project/vllm/next/patches/0002-V1-Pipeline-parallelism-with-the-external_launcher-backend.patch
XMEM_NVIDIA=0.95 XMEM_AMD=0.92 VLLM_PP_LAYER_PARTITION=28,4 CUDA_PY=~/venv-cuda/bin/python \
  examples/run-pair.sh examples/vllm_pair.py --model <model folder> --pp 2 \
  --max-batched 1024 --blocks 128 --arch MistralForCausalLM
```

Expected: the patch prints `patching file ...` for each file; the run prints the same `ids-sha` for each prompt on
both cards, then `decode: 128 tokens in ... tok/s`.

- `VLLM_PP_LAYER_PARTITION` gives the NVIDIA card (the first number) most of the layers. The AMD card's share must
  leave it room to work: on a 4 GB card about 2 GB of the model. Yi-1.5-6B has 32 layers; 28,4 put 9.5 GB on the
  RTX 3080 and 1.8 GB on the RX 470.
- `XMEM_NVIDIA` and `XMEM_AMD` are each card's share of its own memory.
- `--max-batched 1024 --blocks 128` keep a 4 GB card from running out of memory on long prompts.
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

- **One NVIDIA card and one AMD card.** Three or more cards in one job are not supported.
- **One pair tested:** a Radeon RX 470 4 GB with an RTX 3080 12 GB. Newer AMD cards are not tested; they would use
  AMD's own ROCm PyTorch instead of our image.
- **The pair runs at the slower card's pace.** Put most of the model on the NVIDIA card.
- **vLLM's Python API only.** vLLM's server (`vllm serve`) was not tested across the pair.
- **How much VRAMShare's memory sharing gains depends on the slots.** With the RTX 3080 behind the chipset, the RX
  470 writes into its memory at about 2 GB/s while the RTX 3080 reads system RAM at about 2.8 GB/s; the library sees
  such a layout and takes system RAM by itself (it says so when it starts). With both cards on CPU lanes (a splitter
  in the CPU's x16 slot), VRAMShare's routes were faster: the library's all-reduce 31-34 % faster from 64 KiB to 4 MiB
  with `XCCL_TRANSPORT=vram2` (both directions card to card), 7 % faster at 64 MiB with `auto`'s choice there. vLLM's
  generation and DDP training ran at the same speed on every route, within 4 %
  ([results](results/amd.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
- **`XCCL_TRANSPORT=vram2` on an RX 400/500 needs our image built after 2026-12-09** (ROCm with
  `gfx8-coherent-vram-aperture`) and `amdgpu_nv_peer` loaded. The library checks it at the start and refuses `vram2`
  otherwise, with the reason; everything else works without it.
- **Not tested on this pair:** Strata (it runs all cards in one process), SGLang, DeepSpeed (it ran only with two
  NVIDIA cards in the library's test mode), fp8.

<a id="for-program-authors"></a>
## For program authors

The AMD card exports a buffer of its video memory as a [dma-buf](glossary.md#dma-buf) through Vulkan
(`VK_EXT_external_memory_dma_buf`). The NVIDIA side maps it as an ordinary CUDA pointer with
[`vramshare_cuda.h`](../tools/amd/vramshare_cuda.h), a header of about 150 lines: the route the
[NCCL fork](glossary.md#nccl-fork) uses between NVIDIA cards. CUDA kernels and `cudaMemcpy` then read and write the
AMD card's memory. `tools/amd/xv_lookup.cu` does exactly this and is the example to start from.

<a id="how-it-works"></a>
## How it works, briefly

Linux shares memory between devices with dma-bufs. AMD's driver gives an importing device its video memory only when
the device says it can take memory of another card (the kernel's `peer2peer` flag). NVIDIA's driver does not say so.
Its closed version is not allowed to: that part of the kernel is for GPL-licensed drivers only. So `amdgpu` moves the
buffer to system RAM for the NVIDIA card instead. The import works and the data is right, but every read crosses
system RAM, and the AMD card's own work on that buffer slows down too.

`amdgpu_nv_peer` is a GPL module of about 40 lines of code on the AMD side. When an NVIDIA card attaches to an AMD
buffer, it sets that flag for the NVIDIA card, and `amdgpu`'s own checks still decide whether the two cards can reach
each other. It changes no part of NVIDIA's driver, and none of AMD's on disk: it hooks one function of the running
`amdgpu` (a kprobe) until it is unloaded. The same change as an option inside `amdgpu` itself is a few lines.

<a id="limits"></a>
## Limits

- **One pair tested:** a Radeon RX 470 4 GB and an RTX 3080 12 GB, on one AMD B550 board, kernel 7.0, NVIDIA's closed
  driver 580. Newer AMD cards, other boards and other drivers are not tested.
- **No lookup program uses it yet.** The storage numbers come from the test programs above. llama.cpp's tensor parallel
  uses it ([one model across both cards](#one-model-across-both-cards)).
- **The module hooks one function of `amdgpu` by name.** A future kernel that renames that function, or changes what
  it takes, stops the module from loading (`cannot probe amdgpu_dma_buf_attach`). The same change inside `amdgpu`
  would not have that problem, but means building `amdgpu` yourself.
- **A shared buffer stays locked in the AMD card's video memory** while the NVIDIA card uses it.
- **An idle AMD card saves power** by slowing itself and its slot down. Left at the default, reads were about 13 %
  slower and a single read took 5 instead of 3 microseconds. Step 4 holds the card at full speed, at the cost of its
  idle power.
- **Several AMD cards add room, not speed** for one NVIDIA card: its own slot stays the limit.
- **NCCL programs in pairs only.** PyTorch and vLLM run across one NVIDIA and one AMD card with the library of
  [PyTorch and vLLM across both cards](#pytorch-and-vllm-across-both-cards); three or more cards are not supported.
- **Not needed to run one model across both cards.** Stock llama.cpp already splits a model across an NVIDIA and an
  AMD card. VRAMShare adds a tensor-parallel mode that is about 15 % faster at generating after very long prompts,
  and slower at reading them ([the comparison](#one-model-across-both-cards)).
- **A 4 GB AMD card fills up quickly.** On the test machine a model file larger than the two cards' memory left the
  AMD card no room for long prompts.
