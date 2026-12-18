# NVIDIA and Intel Arc cards in one PC, working as one

- **What you get:** an NVIDIA card and an Intel Arc card run or train one model together, and share their video
  memory in both directions instead of going through system RAM. In llama.cpp, a model too big for either card reads
  long prompts 2.5 to 2.8 times faster across both cards than through system RAM. PyTorch trains across both, which
  stock PyTorch cannot do at all; with the work split by the cards' speed, 10 % faster than the faster card alone.
  In ComfyUI, the Arc card's memory holds the part of a model that does not fit the NVIDIA card.
- **Who it is for:** you have an NVIDIA card and an Intel Arc B-series card (Arc B580, B570, Arc Pro B50, B60) in one
  Linux machine with an AMD Ryzen or Threadripper CPU.
- **What you need first:** Linux with the `xe` driver for the Arc card (Ubuntu 26.04, kernel 7.0 was tested),
  Resizable BAR on for the Arc card, VRAMShare's option for NVIDIA's `nvidia-drm` ([the guide](guide.md)), and one
  small kernel module from this repository for Intel's driver.

What it did on my test machine, an Arc B580 12 GB beside a Tesla P100 16 GB, each in a PCIe 3.0 x8 slot of an
AMD Ryzen 5 5500:

| What | Result | Whose gain |
|---|---|---|
| A 27B model too big for either card, in llama.cpp: a 3,700-token chat with a 200-token answer | 33 s across both cards, against 60 s on the Tesla P100 alone (with the rest in system RAM) and 60 s across both through system RAM | VRAMShare's |
| The same model with llama.cpp's tensor parallel | prompts 207-215 tokens per second card to card, against 75-82 through system RAM (2.5 to 2.8 times) | VRAMShare's |
| Text generation of that 27B | 18 tokens per second across both cards, against 14 on the Tesla P100 alone and 4 on the Arc B580 alone | both cards; through system RAM it is the same 18 |
| A 30B model too big for either card (Muse-Glimmer-30B, 16.8 GB) | a 3,400-token chat with a 200-token answer in 29 s across both cards, against 43 s on the Tesla P100 alone and 55 s across both through system RAM; 24 tokens per second of generation against 14 on the P100 alone | both cards; VRAMShare's for the prompts |
| A 20B model that fits only the Tesla P100 (gpt-oss-20b, 12.1 GB) | across both cards prompts 1.4-1.6 times and generation 1.26 times as fast as on the Tesla P100 alone (970 against 711, 77 against 62 tokens per second); through system RAM the pair reads prompts slower than the P100 alone | VRAMShare's |
| A 35B model (34 GB, more than both cards together) | 23 tokens per second across both cards and system RAM; one card alone would need about 24 GB of system RAM for the rest, and this machine has 18 | stock llama.cpp |
| Training a model in PyTorch across both cards | 10 % faster than on the Arc B580 alone (a GPT 125M, the work split by the cards' speed), identical weights on both cards, with DDP or FSDP2; stock PyTorch has no way to run this job | VRAMShare's library; card to card was no faster than through system RAM for training here |
| PyTorch's exchanges of 1 to 4 MB between the cards | 21 % faster card to card both ways than through system RAM | VRAMShare's |
| An image model too big for the Tesla P100, in ComfyUI (Chroma1-HD, 17.8 GB) | the Arc B580 holds 11 GB of it, every image the same as ComfyUI's own; 154 against 160 s an image, 206 against 239 s right after a prompt change | VRAMShare's, small here: the Tesla P100's own computing sets the pace |

**What does not get faster:** text generation stays at about 18 tokens per second, card to card or through system
RAM. Long prompts alone are read fastest by stock llama.cpp with two thirds of the model on the Arc B580 and the rest
on the Tesla P100 (420 tokens per second), at 13 tokens per second of generation. A model that fits the faster card
runs fastest on that card alone. In ComfyUI the Arc card saves reads from the disk, not time per step.
The settings behind the llama.cpp and ComfyUI numbers are in the sections below; the PyTorch numbers and their
settings are on [the library's page](../tools/amd/nccl-bridge/README.md#an-intel-card-with-an-nvidia-card).

## Will it work with my Intel card?

| Your Intel card | The Intel card using the NVIDIA card's memory | The NVIDIA card using the Intel card's memory |
|---|---|---|
| Arc B580 (tested), B570, Arc Pro B50 / B60 / B70 (Battlemage, `xe` driver) | yes, with VRAMShare's `nvidia-drm` option | yes, with `xe_nv_peer` loaded and Resizable BAR on |
| Arc A770, A750, A380 (Alchemist, `i915` driver) | should work, not tested | no: `i915` always hands out a copy in system RAM |

An Arc B580 was tested with a Tesla P100 (Pascal) and with a Tesla M40 (Maxwell; [the numbers](compatibility.md#arc-b580--tesla-m40)).
Other NVIDIA cards behave the same way with VRAMShare's option, as in [the guide](guide.md).

**Your CPU matters.** Linux lets one card read another card's memory through the CPU only on AMD's Zen CPUs (Ryzen,
Threadripper, EPYC). On an Intel Core CPU the NVIDIA card cannot use the Arc card's memory; the Arc card writing into
the NVIDIA card's memory was not tested there ([Intel CPUs](intel.md)).

**Your slots matter.** With both cards in PCIe 3.0 x8 CPU slots, card to card ran at 5 to 7 GB/s, the same as
system RAM in those slots. With the Arc B580 moved behind the board's chipset (an X470: PCIe 2.0 x4), it still worked
both ways but card to card fell to 1.6 GB/s, and the Tesla P100 read the Arc card's memory at 0.6 GB/s. llama.cpp's
tensor split then read prompts at a fifth of the speed, and the Tesla P100 alone answered a chat faster than both
cards ([the numbers](compatibility.md#arc-b580-behind-an-x470-chipset--tesla-p100)). Put both cards in CPU slots; if
one must go behind the chipset, use llama.cpp's layer split, which hardly noticed. With a Tesla M40 behind the chipset
instead it was the same: the M40 reached the other cards at 1.4-1.6 GB/s, and they read its memory at 0.9 GB/s (writes
1.66). Reading the memory of the card behind the chipset is the slow direction
([the numbers](compatibility.md#tesla-m40-behind-an-x470-chipset--tesla-p100--arc-b580)).

## Try it

These steps load two modules until the next reboot and copy data both ways. Nothing is installed for good.

1. **Both cards are seen.** Run `lspci | grep -E "VGA|3D|Display"` and `vulkaninfo --summary`.
   Expected: both cards in both lists, the Arc card as `Intel open-source Mesa driver`.
2. **Resizable BAR is on for the Arc card.** Run `sudo lspci -vv -d 8086: | grep -E "Region 2|BAR 2"`.
   Expected: a memory window at least as large as the card's memory (`[size=16G]` for a 12 GB Arc B580).
   If it says `[size=256M]`, turn on "Re-Size BAR Support" and "Above 4G Decoding" in the BIOS. Without it the
   Intel card still uses the NVIDIA card's memory, but not the other way.
3. **Load VRAMShare's `nvidia-drm`**: [the guide, steps 5 to 7](guide.md#5-install-the-driver).
   Expected: `sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` says `Y`.
4. **Build and load the module for Intel's driver.** It tells `xe` that NVIDIA cards may have its video memory.
   ```bash
   sudo apt install build-essential linux-headers-$(uname -r)
   make -C tools/intel
   sudo insmod tools/intel/xe_nv_peer.ko
   sudo dmesg | tail -2
   ```
   Expected: `xe_nv_peer: NVIDIA importers of xe dma-bufs get VRAM (peer2peer) where xe allows P2P`.
   If `insmod` says `Key was rejected by service`, Secure Boot is on and the module must be signed first
   ([Secure Boot, MOK](glossary.md#secure-boot-mok)). If the log says `cannot probe xe_dma_buf_attach`, the Arc card
   runs on `i915`, not `xe` (the table above).
5. **Copy both ways and check every word.** It needs the Vulkan headers (`libvulkan-dev`).
   ```bash
   cd tools/amd
   g++ -O2 -std=c++17 xv_dmabuf.cpp -o xv_dmabuf -lvulkan
   ./xv_dmabuf 0 1 64
   ./xv_dmabuf 1 0 64
   ```
   The first number is the card that owns the memory, the second the card that copies into it. The program lists
   the cards first; pick their numbers from that list.
   Expected: both runs end with `ALL OK`.
   If the run where the NVIDIA card copies into the Intel card's memory ends with `cannot import the dma-buf: no
   common memory type` and `FAIL`, `xe_nv_peer` is not loaded (step 4).
6. **Undo.** `sudo rmmod xe_nv_peer`. A reboot does the same, and also puts NVIDIA's own `nvidia-drm` back.

## One model across both cards (llama.cpp)

Build llama.cpp with Vulkan and add [the shared-VRAM patch](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/vulkan-allreduce-shared-vram)
([how to add a patch](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp)). Then run both cards
with llama.cpp's tensor parallel, `-sm tensor`:

```bash
GGML_VK_ALLREDUCE_P2P=1 build/bin/llama-server -m model.gguf -ngl 99 -sm tensor -dev Vulkan0,Vulkan1 \
  -c 8192 -ctk q8_0 -ctv q8_0 -np 1
```

Expected, in llama-server's log with `-lv 4`: `ggml_vulkan: all-reduce writes straight into peer VRAM`.
For generation, add `GGML_VK_ALLREDUCE_SPIN_US=2000`: 19 instead of 18 tokens per second on the test machine, prompts
unchanged (it keeps one CPU thread busy while the model runs). Without `xe_nv_peer` the patch still works one way:
the Intel card writes into the NVIDIA card's memory, and reads the NVIDIA card's results from there. Its log then
says `one-way imports`, and prompts were 3-5 % slower than both ways.

**A Tesla P100 on Vulkan.** llama.cpp's Vulkan backend uses an instruction the Tesla P100 does not have, and reads
prompts at a twelfth of the speed (40 instead of 503 tokens per second on an 8B model). Add the patch
[vulkan-gp100-no-intdot](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/vulkan-gp100-no-intdot),
which takes only the Tesla P100 off that path. Without it, `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` does the same for
every card in the process, and slows the Arc card's text generation by about a fifth.

## PyTorch across both cards

PyTorch has no common way to connect an Intel card and an NVIDIA card. VRAMShare's library does it for one NVIDIA
card and one Intel card: [its page](../tools/amd/nccl-bridge/README.md#an-intel-card-with-an-nvidia-card) has the
build, the check and a training example. With `xe_nv_peer` loaded, `XCCL_TRANSPORT=vram2` keeps each direction in
the receiving card's memory, the fastest mode for exchanges of 64 KB to 4 MB.

**Give the faster card more of the work.** Split evenly, both cards train at the slower card's pace: on this pair a
GPT 125M ran at 16,700 tokens per second across both, against 50,600 on the Arc B580 alone. The example trainer
[train_gpt.py](../tools/nccl-bench/train_gpt.py) takes `--accum-ranks`, one number of micro-batches per card in rank
order, and weights the losses so each step equals one over all of them. Pick the counts in the ratio of the cards'
speeds alone (here 1 : 6, the Tesla P100 first):

| tokens per step | Arc B580 alone | both cards (P100 : B580) |
|---|---|---|
| 172,032 | 50,618 tokens/s | 52,701 (6 : 36), +4 % |
| 344,064 | 51,060 tokens/s | 56,152 (12 : 72), +10 % |

Every step spends about 0.3 s exchanging the gradients, so larger batches gain more.

**FSDP2 works too**, with the same library: PyTorch's `fully_shard` across both cards trained with the gathered
weights identical on both cards and the same losses as DDP's.

**For training, card to card was no faster than system RAM on this machine.** In a test that exchanges 168 MB of
gradients after every step (the library's `train_check.py` at its defaults, a 42M-parameter model), so the route
between the cards sets the pace:

| route | DDP step | FSDP2 step |
|---|---|---|
| through system RAM (`XCCL_TRANSPORT=host`) | 52.8 ms | 71.1 ms |
| the Arc card writes into the NVIDIA card's memory (the default) | 52.9 ms | 73.9 ms |
| each card writes into the other's memory (`vram2`) | 55.8 ms | 84.0 ms |

Both cards sit in PCIe 3.0 x8 slots wired to the CPU, and the processor reaches system RAM as fast as the other card.
For training on a machine like this, set `XCCL_TRANSPORT=host`. (On an NVIDIA + AMD pair in PCIe 3.0 x4 slots the
same test ran 20 % faster card to card: [amd.md](amd.md).)

## A model too big for the NVIDIA card (ComfyUI)

- **What you get:** the part of a model that does not fit the NVIDIA card sits in the Arc card's memory instead of
  system RAM, and the Arc card writes each part into the NVIDIA card when it is needed. Every image is pixel for pixel
  the same as ComfyUI's own.
- **Who it is for:** you run ComfyUI on the NVIDIA card, your model is bigger than that card, and your RAM is short
  for the rest. Any PyTorch program that swaps a model's parts in and out can use the same library.
- **What you need first:** [Try it](#try-it) steps 3 and 4 (VRAMShare's `nvidia-drm` option and `xe_nv_peer`
  loaded), CUDA's toolkit, the Vulkan headers (`libvulkan-dev`), and ComfyUI with a CUDA PyTorch.

1. **Build VRAMShare's park library**, which lends the Arc card's memory to the NVIDIA card. In the repository:
   ```bash
   g++ -O2 -std=c++17 -fPIC -shared tools/amd/park/vramshare_park.cpp -o tools/amd/park/libvramshare_park.so \
     -I/usr/local/cuda/include -lcuda -lvulkan
   ```
   Expected: no output, and `tools/amd/park/libvramshare_park.so` exists.
2. **Check it on your cards.** With the Python that has PyTorch:
   ```bash
   python3 tools/amd/park/park_test.py 0 2
   ```
   It puts data of odd sizes and 2 GiB in the Arc card's memory, reads it back on CUDA card 0, compares every byte,
   and times both directions. Expected: the first line ends with `reads Intel(R) Arc(tm) B580 Graphics (BMG G21)`
   (your Arc card's name), and the last line is `RESULT ALL OK`. If it ends with `did not import the dma-buf
   (/dev/dri/renderD128: Operation not supported)`, `xe_nv_peer` is not loaded ([Try it](#try-it), step 4).
3. **Start ComfyUI with [ComfyUI-GPU-Offload](https://github.com/Cinderella-Man/ComfyUI-GPU-Offload)** (version 0.3.2
   or later; older ones take the Arc card for full). Install it as its page says, then give it the park library's
   folder:
   ```bash
   GPU_OFFLOAD_AMD=~/vramshare/tools/amd/park python main.py --fast-disk
   ```
   Expected in ComfyUI's log, the first time a model does not fit: `ComfyUI-GPU-Offload: amd Intel(R) Arc(tm) B580
   Graphics (BMG G21) (it writes into the working card) -> cuda:0 at 5.4 GB/s`. The package calls the Arc card "the
   AMD card" in its log. `--fast-disk` matters when the model file is on a hard disk: without it ComfyUI keeps the
   whole model in RAM, and on the test machine the kernel killed ComfyUI for lack of memory while it loaded, with
   or without the Arc card. On an NVMe disk ComfyUI does this by itself.

What it did on the test machine: Chroma1-HD (17.8 GB) on the Tesla P100 16 GB, the Arc B580 12 GB beside it, 18 GB
of RAM, the model on a laptop hard disk, ComfyUI v0.49.0 with `--fast-disk` on both sides, 768x768, 12 steps:

| Seconds per image | ComfyUI alone | With the Arc B580 |
|---|---|---|
| The same prompt again | 160 | **154** (4 % faster) |
| Right after a prompt change | 239 | **206** (14 % faster) |
| The image after that | 152 | 155 (level) |

The Arc B580 held 11 GB of the model. The Tesla P100 computes a step in 12.4 s either way, which hides the copies,
and once the model is loaded this machine's RAM keeps the rest in its disk cache. The Arc card helps after a prompt
change, when the text encoder pushes part of the model off the Tesla P100 and ComfyUI alone reads it again from the
disk. The first image after ComfyUI starts took 430-440 s alone and 440-530 s with the Arc card, which fills first.

## Limits

- One machine was tested: an Arc B580 with a Tesla P100 on an AMD Ryzen 5 5500, kernel 7.0, both cards in CPU slots
  ([the report](../reports/ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100.md)), then the Arc card behind the chipset ([the report](../reports/ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md)),
  then a Tesla M40 24GB in the Tesla P100's place ([the report](../reports/ryzen5-5500_msi-x470-gaming-plus_tesla-m40-24gb_arc-b580.md)), then the M40 behind the chipset with
  the Tesla P100 back ([the report](../reports/ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md)).
- `xe_nv_peer` was tested loaded for two soaks of 2 h 22 min together (224 chats, 263 runs of the library's test
  suite, 65 training runs, nothing wrong) and through a night of benchmarks; not yet for days.
- vLLM and Strata do not run on a Tesla P100, so they were not tried on this pair.
- ComfyUI was tried with one model, Chroma1-HD at 768x768, on a machine whose model disk is a laptop hard disk.
- The module hooks one function of `xe` by name. A kernel that renames it makes the module refuse to load, with a
  message; nothing else changes.

## How it works, briefly

Linux shares a card's video memory with another card through a dma-buf. Intel's `xe` hands its video memory only to
drivers that say they can take another card's memory, and only open-source drivers may say so. `xe_nv_peer` says it
for NVIDIA's driver, the same way `amdgpu_nv_peer` does for AMD's ([how it works](how-it-works.md)).
