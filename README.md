<a id="vramshare-share-video-memory-between-nvidia-gpus-of-different-generations"></a><a id="vramshare-nvidia-cards-share-vram-where-cuda-p2p-is-not-possible"></a><a id="vramshare-nvidia-and-amd-cards-share-vram-where-cuda-p2p-is-not-possible"></a><a id="vramshare-nvidia-and-amd-cards-share-vram-on-linux"></a><a id="vramshare-nvidia-amd-and-intel-arc-cards-share-vram-on-linux"></a>
# VRAMShare: NVIDIA, AMD and Intel cards share VRAM on Linux

You have two or more cards like these: NVIDIA cards of different generations, such as a Tesla V100
beside an RTX 3090, or an RTX 2060 with an RTX 3060, or an NVIDIA card beside an AMD Radeon or an Intel Arc card, or any
two cards in a PC with an Intel Core CPU. When one model runs across them, everything one card sends the other takes a detour through
system RAM.

VRAMShare lets the cards share video memory directly instead. On most pairs of two cards tested that was faster than
NCCL through system RAM, and your programs stay as they are: llama.cpp, PyTorch and vLLM. It is not faster on every
machine: [where it was level or slower](#where-it-was-not-faster).

**Linux only.** VRAMShare is a change to NVIDIA's Linux driver, and for a Radeon or an Arc card a small Linux module. It cannot
work on Windows, and not in [WSL2](docs/glossary.md#linux-only-wsl2-dual-boot) either: there Windows' own driver keeps
the cards. On a Windows PC, install Ubuntu 26.04 beside Windows (dual boot; a second SSD is the simplest) and run your models from Linux.

It was tested between NVIDIA cards of five generations in one machine: Maxwell, Pascal, Volta, Turing and Ampere, from
a GTX 750 Ti to an RTX 3090. Every answer was right. It also works across vendors: an NVIDIA card and an AMD Radeon
card train and run one model together. In a small training test across an RTX 3090 and a Radeon RX 6800 XT, a step
took 24 ms with the AMD card writing straight into the NVIDIA card's memory, against 75 ms with stock PyTorch at its
best, which joins the two cards only through the CPU. An Intel
Arc card works with an NVIDIA card too: across an Arc B580 and a Tesla P100, llama.cpp read prompts 2.5 to 2.8 times
faster card to card than through system RAM, and PyTorch trained across both, which stock PyTorch cannot do.

- **An NVIDIA card beside an AMD Radeon card?** Your page is [docs/amd.md](docs/amd.md): training, llama.cpp and
  vLLM across both, what each gains, which AMD cards work, and the steps.
- **An NVIDIA card beside an Intel Arc card?** Your page is [docs/arc.md](docs/arc.md): llama.cpp, PyTorch training
  and ComfyUI across both, which Arc cards work, and the steps. It needs an AMD CPU.
- **Two cards in a PC with an Intel Core CPU** (desktop or laptop)? CUDA P2P is impossible in its slots on any
  driver, whatever the cards, two RTX 3090s too: the CPU passes writes between them, not reads. VRAMShare works there
  by writing only. On an RTX 3060 + RTX 3090 llama.cpp read prompts 11-13 % faster and NCCL ran 1.5 times as fast as
  through system RAM. Your page is [docs/intel.md](docs/intel.md).
- **Two RTX 3090s, or other cards of one generation, on an AMD CPU or an Intel Xeon?** CUDA P2P is the simpler route for you:
  [the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus). The command
  [below](#ask-your-machine) tells you which of the two fits your cards.
- **A word you do not know** (P2P, NCCL, BAR1, chipset slot)? [The glossary](docs/glossary.md) explains each in a
  sentence or two.
- **Let your AI set it up.** Answer a few questions about your machine on [the setup page](https://cinderella-man.github.io/vramshare/) and paste the message it gives you into
  Claude Code, Codex or a similar agent on the machine. It checks your cards first, shows you the plan, and stops for
  the BIOS and every reboot. *AI agents: clone this repository and follow [SETUP-WITH-AI.md](SETUP-WITH-AI.md) from
  the clone.*

<a id="results"></a><a id="what-it-gains"></a>
## What you get

On the pairs in this table, one model across the cards ran faster than it does through system RAM. How much depends
on how much of its time your program spends moving data between the cards, and on the slots the cards sit in.
Rounded figures, each against the same program with stock NCCL through system RAM:

| Your program | What you gain |
|---|---|
| **PyTorch training** (a GPT model with DDP) | 20-26 % faster than stock NCCL on a Tesla V100 with an RTX 3090 or an RTX 2060, when the cards exchange after every step. 11 % when they exchange after every fourth |
| **vLLM** with tensor parallel 2 on a Tesla V100 + RTX 3090 | reading prompts (prefill) about 15 % faster, writing answers for 32 streams at once (decode at batch 32) about 7 %. A single stream gains nothing |
| **llama.cpp** | On a Tesla V100 + RTX 3090 with both cards on CPU lanes: prompts 22 % faster, generation 7 %. With the Tesla V100 behind the chipset the difference was a few percent either way: llama.cpp's newer tensor-parallel code hides most of the time it spends moving data. Its CUDA backend built with NCCL was faster than its Vulkan backend wherever both ran. llama.cpp's own Linux downloads leave NCCL out: [ready-to-run downloads with NCCL](https://github.com/Cinderella-Man/patches/blob/main/ggml-org/llama.cpp/NCCL.md); through the [CUDA layer](docs/cuda-layer.md) NCCL then goes card to card |

The answers stay the same: in the fork's default mode every checked result matched stock NCCL's, with one exception.
In Strata on three RTX 3090s the half-precision sums were added in another order than stock NCCL adds them, and the
model picked other words. Both orders are valid arithmetic, but the output was not identical.

**An NVIDIA card beside an AMD card:** in a small PyTorch training test across an RTX 3090 and a Radeon RX 6800 XT a
step took 24 ms, 3.2 times faster than stock PyTorch through the CPU tuned as well as I could (75 ms), and 19 ms with
bf16 gradients and the cards' copy engines (stock PyTorch with bf16: 47). Across an RTX 3080 and the same Radeon,
each on PCIe 3.0 x4, a step took 20 % less time than through system RAM, with one direction card to card. An RX 6800
XT worked with every mix of three NVIDIA cards. Everything else, with whose gain each number is: [docs/amd.md](docs/amd.md).

**An NVIDIA card beside an Intel card:** on an Arc B580 + Tesla P100, a 27B model too big for either card
answered a long chat in 33 s across both, against 60 s on the Tesla P100 alone, and llama.cpp's tensor parallel read
prompts 2.5 to 2.8 times faster card to card than through system RAM. PyTorch trained across both, 10 % faster than
the Arc B580 alone with the work split by the cards' speed. The Arc side needs a small module for Intel's driver.
Everything else: [docs/arc.md](docs/arc.md).

**Without swapping NCCL:** [the CUDA layer](docs/cuda-layer.md) lets programs keep NVIDIA's own NCCL and still go card
to card. On three RTX 3090s with NVIDIA's stock driver, GPT training ran 30 % faster, vLLM 10-39 % and llama.cpp's
prompts 26 %; vLLM and llama.cpp were as fast as with real CUDA P2P on the same cards. Owners of such cards get the
same speed from the P2P guide's driver; the layer is the route that leaves the driver's core as NVIDIA ships it. On a
Tesla V100 + RTX 3090 the layer made llama.cpp's prompts 13 % faster and generation 6 %. It is newer than the rest and
was tested on two machines.

The slot sets the ceiling, not the method: every route between two cards is capped by the slower card's link.

<a id="where-it-was-not-faster"></a>
**Where it was not faster:**

- **Three or more cards of different generations in one job.** Every answer was right, but llama.cpp read prompts
  8-19 % slower than with stock NCCL through system RAM, on all four sets tried. That was an early version of the
  fork, and the sets were not run again ([results](docs/results/three-generations.md)).
- **Two cards on two CPU sockets.** A reader's two Tesla P40s on a dual-socket X99 server read prompts 71 % slower
  ([the report](reports/2x-xeon_x99_2x-tesla-p40.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)).
- **An AMD card with both directions card to card.** The training test above then took longer than through system
  RAM. The library sends the NVIDIA card's data to the AMD card through system RAM unless you tell it otherwise.
- **Training across an Intel Arc card and an NVIDIA card.** On an Arc B580 + Tesla P100 in PCIe 3.0 x8 slots, DDP
  was as fast card to card as through system RAM and FSDP2 4-18 % slower; the gain there is that the job runs at all
  ([docs/arc.md](docs/arc.md#pytorch-across-both-cards)).
- **A card behind an AMD AM5 chipset.** A reader's RTX 4090 + RTX 3060 on a B650 board read prompts 19 % slower
  card to card: writing into the chipset card runs at a third of the other direction's speed. With
  `NCCL_VRAMSHARE_SPLIT_BYTES=auto` the fork kept system RAM and lost nothing
  ([the report](reports/ryzen5-7600_msi-b650-gaming-plus-wifi_rtx4090_rtx3060-chipset.md#rtx-4090--rtx-3060-behind-the-chipset-of-a-b650-board-works-slower-than-system-ram)).
- **One chat stream, and llama.cpp with a layer split.** The cards exchange too little for the route to matter.

**The data exchange itself**, for those who want the numbers behind the table:

- **Copies** run at the slower card's PCIe link speed. A Tesla V100 in a PCIe 3.0 x4 slot and an RTX 3090 copy 3.0-3.3
  GB/s each way, against 2.5-2.8 through system RAM. A 4-byte copy takes 2-3 µs instead of 17-20.
- **NCCL all-reduce** of 256 MiB, one process per GPU, in GB/s. This is the exchange that happens after every layer
  when a model is split across cards:

| Cards | Stock NCCL through system RAM | VRAMShare's NCCL fork | Stock NCCL over real CUDA P2P |
|---|---|---|---|
| Tesla V100 + RTX 3090, PCIe 3.0 x4 each | 1.9 | 2.7 | not possible |
| RTX 3090 behind the chipset + RTX 3090 on CPU lanes | 4.0 | 6.2 | 6.3 |
| two RTX 3090s on CPU lanes | 7.0 | 11.0 | 8.9 as it comes, 10.5 with NCCL's read setting |

On my two RTX 3090s on CPU lanes, NCCL's own setting `NCCL_P2P_READ_ENABLE=1` brought stock NCCL over CUDA P2P to
10.5, close to the fork. Behind a chipset, and on two readers' machines, the same setting made stock NCCL slower. The
fork chooses reading or writing for each pair by itself.

The exact numbers, with each machine and driver: [docs/results](docs/results/README.md). Every machine VRAMShare ran
on, success or failure, one file each named after its CPU, board and cards: [reports](reports/README.md).

<a id="which-page-is-yours"></a><a id="every-pair-so-far"></a>
## Will it work with your cards?

| Your cards | VRAMShare |
|---|---|
| Tesla V100 with an RTX 3090, RTX 3080 12 GB, RTX 2060, GTX 1070 Ti or GTX 1650 SUPER | **works** |
| GTX 750 Ti with an RTX 3090 | **works** |
| RTX 2060 with an RTX 3060 | **works** |
| Any two cards in two slots of an Intel Core CPU (tested: a reader's RTX 3060 + RTX 3090 on a Core i9-10900KF) | **works, writes only**: CUDA P2P is impossible there on any driver. NCCL 1.5x, llama.cpp prompts +7 to +13 %, PyTorch training +6.5 %, every result right; with the NCCL fork's release `.6` or newer ([docs/intel.md](docs/intel.md)) |
| Two Tesla V100s | **works** |
| Three RTX 3090s | **works**; CUDA P2P works for these too and is the simpler route, and the NCCL fork is faster than NVIDIA's NCCL over it ([nccl.md](docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)) |
| Five cards of five generations in one machine | **works, with limits**: every answer right, but one job across all of them read prompts slower than through system RAM ([results](docs/results/three-generations.md)) |
| An AMD Radeon card beside an NVIDIA card (tested: Radeon RX 470 and RX 6800 XT, each with an RTX 3080; a reader's Radeon AI PRO R9700 with an RTX 3090 Ti) | **works**. A 27B model too big for the RTX 3080 ran at 31 tokens per second across it and an RX 6800 XT, against 9 with the CPU: that is llama.cpp as it comes, and the RX 6800 XT alone ran the same file at 27. VRAMShare's own part: a small PyTorch training test took 20 % less time per step than through system RAM. llama.cpp, vLLM and storage numbers: [docs/amd.md](docs/amd.md) |
| One or two AMD Radeon cards with up to three NVIDIA cards in one job (tested: an RX 6800 XT, alone or with an RX 470, with mixes of a GTX 750 Ti, GTX 1070 Ti, GTX 1650 SUPER, RTX 2060, Tesla V100, RTX 3060, RTX 3080 and RTX 3090: 52 mixes) | **works**: PyTorch training across all the cards of each mix, every check right, and vLLM wherever the cards run it ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080)) |
| An Intel Arc B-series card beside an NVIDIA card (tested: an Arc B580 with a Tesla P100 and with a Tesla M40, on an AMD Ryzen CPU) | **works**, with a small module for Intel's driver. llama.cpp prompts 2.5-2.8x faster card to card than through system RAM; PyTorch trains across both (stock PyTorch cannot); in ComfyUI the Arc card holds what does not fit the NVIDIA card. On an Intel Core CPU the NVIDIA card cannot use the Arc card's memory ([docs/arc.md](docs/arc.md)) |
| RTX 4090 with an RTX 3060 behind the chipset (a reader's report) | **works**, every result right. On that AM5 board it was slower than system RAM: set `NCCL_VRAMSHARE_SPLIT_BYTES=auto` ([troubleshooting](docs/troubleshooting.md#a-card-behind-an-am5-chipset-slower-than-system-ram)) |
| Other RTX 40 cards, RTX 50 and H100 cards | not tested yet. The change builds for their driver, but no such card has run it |
| Two cards behind the same chipset | **failed on two of three boards**: on an AMD B550 (VRAMShare) and an Intel Z390 (CUDA P2P, a reader's report) nothing arrived, and nothing said so. On an AMD X570 two RTX 3060s passed, with CUDA P2P and with VRAMShare (a reader's report). Keep at most one card there unless your board is known to carry it |
| Cards behind the PCIe switches of a mining board | **does not work**: the board drops the traffic |

Beyond the card names, the motherboard decides: at least one card must sit in a slot wired to the CPU. Every pair
tried so far, with its numbers, and the pairs not tried yet: [docs/compatibility.md](docs/compatibility.md).

### Ask your machine

`tools/which-setup.py` looks at your NVIDIA cards and the slots they sit in. It tells you which setup fits each pair
of cards and lists the steps left. It changes nothing. It does not count AMD or Intel cards yet: with one NVIDIA
card beside one of them it says there is one GPU. Your page is then [docs/amd.md](docs/amd.md) or
[docs/arc.md](docs/arc.md).

```bash
curl -fsSO https://raw.githubusercontent.com/Cinderella-Man/vramshare/v2026.12.20.2/tools/which-setup.py && python3 which-setup.py
```

With `--test` it also copies 64 MiB each way between every pair the driver offers CUDA P2P for and compares every
byte. Some boards lose that data without an error, and NCCL uses P2P wherever the driver offers it: a pair that loses
data gets a `WRONG` line and what to do. For a pair that takes VRAMShare, once its option is loaded, run it from your
clone (`python3 ~/vramshare/tools/which-setup.py --test`): it builds VRAMShare's own copy test
([step 8](docs/guide.md#8-copy-between-the-two-cards); `g++` and `libvulkan-dev`) and writes 64 MiB each way through
VRAMShare, every word checked.

<a id="which-setup-for-your-cards"></a>
### Which setup for your cards, as a picture

The same questions as a picture, with each setup's results at the bottom. The first YES names the fastest setup.

[![Running or training LLMs on two or more NVIDIA GPUs: which setup?](docs/assets/which-setup/which-setup.png)](docs/assets/which-setup/which-setup.png)

## What it takes

- **Linux: Ubuntu 26.04, and a console or SSH.** Not Windows, not WSL2. The setup is ten steps on one page, with a check after each. It needs a few
  reboots, and the desktop stops once while a module is swapped by hand.
- **One module of NVIDIA's driver is rebuilt, nothing else.** VRAMShare replaces `nvidia-drm`, the part of the driver
  that ships as source, with a build that has one more option. The driver's core and `libcuda` stay as NVIDIA ships
  them.
- **There is a way back.** Loaded by hand, the module is gone after a reboot. Installed for every boot, one command
  removes it again.
- **It is experimental.** See [Status](#status) for the known problems before you start.

<a id="contents"></a><a id="bios"></a>
## Set it up

[docs/guide.md](docs/guide.md) takes you from the BIOS to llama.cpp, PyTorch or vLLM running across your cards, on one
page. It covers every card VRAMShare runs on: where a step differs by card, it says so.

If the script or the picture names CUDA P2P for your cards (two RTX 3090s, say), follow
[the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) instead.

## Status

- **The whole project is experimental.** It was tested on three machines of mine and three readers' machines, on
  drivers 580, 590, 595, 615 and 620, with every copied word checked.
- **Known problems** ([troubleshooting](docs/troubleshooting.md) has every one). The two to know before you start: a
  Tesla V100 in a chipset slot can freeze when another card reads its memory while a program starts or stops on it.
  Two cards behind one chipset got nothing through on an AMD B550 and an Intel Z390, and nothing said so (on an AMD
  X570 they passed, with CUDA P2P and with VRAMShare, in a reader's report). The NCCL fork is built to check
  every pair and send such a pair through system RAM; that check was tested with a simulated failure, not yet with
  two real cards behind one chipset.
- The changed module loads by hand until the next reboot, or at every boot through `scripts/vramshare-boot`.
- Every pair tested so far, and the ones not tested yet: [docs/compatibility.md](docs/compatibility.md).

## More documentation

- **Before you start**: [will it work with my cards](docs/compatibility.md), [the words used here](docs/glossary.md).
- **At the machine**: [the guide](docs/guide.md). Every detail of a step, for a machine that differs:
  [machine setup](docs/machine-setup.md), [driver 580](docs/volta-dmabuf.md) (Tesla V100, Pascal, Maxwell),
  [driver 615](docs/dmabuf-615.md) (Turing and newer), [other drivers](docs/dmabuf-drivers.md),
  [every boot](docs/boot-install.md), [the NCCL fork](docs/nccl.md) and [its settings](docs/nccl-reference.md),
  [the CUDA layer](docs/cuda-layer.md) (NVIDIA's own NCCL, no fork).
- **When something goes wrong**: [troubleshooting](docs/troubleshooting.md), by what you see on the screen.
- **Machines like yours**: [every measurement](docs/results/README.md), successes and failures, with the files in
  [tools](tools/README.md) and [scripts](scripts/README.md) that made them.
- **For the curious**: [how it works](docs/how-it-works.md), [what changed when](CHANGELOG.md).

## How it works, in short

You do not need this to use it. VRAMShare is one opt-in option in `nvidia-drm`, the part of NVIDIA's Linux driver
that ships as source. With it, Vulkan on one card can import the other card's video memory as a dma-buf. The change
adds 110 to 144 lines to three files. It runs on NVIDIA's own drivers 580, 590, 595, 615 and 620: the driver's core and
`libcuda` are not patched.

- **Vulkan programs** use it directly, such as llama.cpp's Vulkan backend with a small change.
- **CUDA programs that talk through NCCL** use it through an NCCL fork, a drop-in `libnccl.so.2`: llama.cpp's CUDA
  backend, PyTorch DDP and vLLM, unchanged.
- **Or with NVIDIA's own NCCL**, through the CUDA layer: a library in front of NVIDIA's `libcuda` that answers the
  calls for sharing memory through VRAMShare and passes every other call on ([docs/cuda-layer.md](docs/cuda-layer.md)).

It is memory sharing, not CUDA P2P: CUDA itself still sees no peer access ([how it works](docs/how-it-works.md)).

## Problems and reports

**Tell me how it went on your cards, working or not.** Every report gets a file in [reports/](reports/README.md) and a
row in the compatibility table, and a failure saves the next owner of the same board an evening. What to gather, and
the command for each: [reports/TEMPLATE.md](reports/TEMPLATE.md). Include the output of
`python3 tools/which-setup.py --test --report`: it ends with a report of your machine in that shape, with a file name.

VRAMShare, the NCCL fork (it has no tracker of its own) and llama.cpp-vramshare:
[this repository's issues](https://github.com/Cinderella-Man/vramshare/issues). CUDA P2P, the patched driver and the
patched `libcuda`: [the P2P guide's issues](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues).

## Credits

- Christian König and the [amdgpu](https://sources.debian.org/src/linux/6.19.6-2/drivers/gpu/drm/amd/amdgpu/amdgpu_dma_buf.c)
  developers: the dma-buf technique for sharing video memory between devices.
- [NVIDIA open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules): `nvidia-drm` and the driver's
  kernel interface as source, dual MIT/GPLv2.
- [HetCCL](https://github.com/mcrl/hetccl) (Seoul National University, Moreh, Samsung): the idea of one NCCL-shaped
  library under unchanged PyTorch on NVIDIA and AMD ranks, which the NVIDIA + AMD bridge follows inside one machine.
- [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803): the ROCm builds for the Radeon RX 400/500 that this
  project's RX 470 image starts from.
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp): tensor parallelism, and the Vulkan all-reduce by pwilkin
  ([PR #25051](https://github.com/ggml-org/llama.cpp/pull/25051)) that the shared-memory all-reduce builds on.
- [TheBlueMatt](https://github.com/TheBlueMatt/llama.cpp/commit/5eb904aaad6cc865bed2b30aad2559ef90558563): the first
  direct GPU-to-GPU Vulkan all-reduce for llama.cpp, on Intel Xe.
- [noon-at-cgn/geforce-bar1-resize](https://github.com/noon-at-cgn/geforce-bar1-resize): the larger memory window of the
  Turing cards (used now through [the fork](https://github.com/Cinderella-Man/geforce-bar1-resize)).

## License

VRAMShare is free to use, change and share under the [MIT license](LICENSE).

Two parts follow the code they belong to:

- `tools/amd/amdgpu_nv_peer.c`, the module on the AMD side, is under the [GPL, version 2](LICENSES/GPL-2.0.txt). It
  uses kernel functions that only GPL modules may use.
- The changes to NVIDIA's driver sources (`scripts/boot/*.diff`, `patches/*.diff`) are under the MIT license, like
  the NVIDIA files they change.

The projects under `tools/` that are separate repositories (llama.cpp, NVIDIA's kernel modules, the NCCL fork) keep
their own licenses.
