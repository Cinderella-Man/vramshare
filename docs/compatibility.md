<a id="compatibility"></a>
# Will VRAMShare work with your cards?

- **What you get:** a yes, a no or a "not tried yet" for your pair of cards, with what was measured on it.
- **Who it is for:** anyone deciding whether to set VRAMShare up. Find your cards in the first table. If they are
  not there, the second section tells you what decides it.
- **How to use it:** search this page for your card's name, such as `RTX 3060` or `V100`. At the machine,
  `python3 tools/which-setup.py` answers the same question for the cards and slots you really have.

Each pair is a short row here and a section [further down](#each-pair-in-detail) with its numbers. This table only
grows: a new pair, mine or a reader's, working or not, gets a row and a section here, and a file of its own in
[reports](../reports/README.md), named after its hardware. To add yours, see
[reports](../reports/README.md#add-your-machine).

## Find your answer

[![Will VRAMShare work on your machine? A decision tree: questions on an Intel GPU, the number of CPUs, cards behind the chipset or a PCIe switch, the CPU and the cards lead to a result (works, slower than system RAM, does not work, not tested yet), each with its source.](assets/will-it-work/will-it-work.png)](assets/will-it-work/will-it-work.png)

## Every pair so far

The goal is for VRAMShare to work on every pair, including those where [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access)
already works, so this table lists every pair from this repository and from the P2P guide, side by side. The
`not tested` cells are the to-do list.

| Cards | Generations | CUDA P2P | VRAMShare |
|---|---|---|---|
| [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090) | Volta + Ampere | not possible | **works** |
| [Tesla V100 + RTX 3080 12 GB](#tesla-v100--rtx-3080-12-gb) | Volta + Ampere | not possible | **works** |
| [Tesla V100 + RTX 2060](#tesla-v100--rtx-2060) | Volta + Turing | not possible | **works** |
| [Tesla V100 + GTX 1070 Ti](#tesla-v100--gtx-1070-ti) | Volta + Pascal | not possible | **works**, buffers up to 224 MiB |
| [RTX 3060 + GTX 1070 Ti](#rtx-3060--gtx-1070-ti) | Ampere + Pascal | not possible | **works**: llama.cpp's prompts on the RTX 3060 through the CUDA layer |
| [Tesla V100 + GTX 1650 SUPER](#tesla-v100--gtx-1650-super) | Volta + Turing | not possible | **works**, on an x1 riser |
| [GTX 750 Ti + RTX 3090](#gtx-750-ti--rtx-3090) | Maxwell + Ampere | not possible | **works**, buffers up to about 192 MiB |
| [Two Tesla V100s](#two-tesla-v100s) | Volta | works | **works** |
| [Two Tesla P40s on two CPU sockets](#two-tesla-p40s-on-two-cpu-sockets) | Pascal | not possible (two CPUs) | works, **slower than system RAM** |
| [RTX 4090 + RTX 3060 behind an AM5 chipset](#rtx-4090--rtx-3060-behind-an-am5-chipset) | Ada + Ampere | not on NVIDIA's own driver (two generations); aikitoria's patched driver and `libcuda` pair them, not tested | works, **slower than system RAM** on that board (a reader's report); `auto` keeps system RAM |
| [RTX 3060 + RTX 3090 behind a B550 chipset](#rtx-3060--rtx-3090-behind-a-b550-chipset) | Ampere | not tested | **works** on NVIDIA's own driver through the CUDA layer, 3.3 GB/s (system RAM 2.8); ComfyUI no faster on this board |
| [RTX 3060 + RTX 3090 on an Intel desktop CPU](#rtx-3060--rtx-3090-on-an-intel-desktop-cpu) (any two cards in two slots of an Intel Core CPU) | Ampere | **not possible** on any driver: the CPU passes writes between its slots, not reads | **works, writes only** (a reader's machine): NCCL 1.5x, llama.cpp prompts +7 to +13 %, training +6.5 %, every result right; needs the NCCL fork's release `.6` or newer ([intel.md](intel.md)) |
| [RTX 2060 + RTX 3060](#rtx-2060--rtx-3060) | Turing + Ampere | works with workarounds | **works** |
| [Three RTX 3090s](#three-rtx-3090s) | Ampere | works | **works** |
| [Radeon RX 470 + RTX 3080 12 GB](#radeon-rx-470--rtx-3080-12-gb) | AMD Polaris + NVIDIA Ampere | not possible (two vendors) | **works**: each card reads and writes the other's memory; PyTorch and vLLM run across both; the AMD card on CPU lanes, in a slot not split |
| [Radeon RX 6800 XT + RTX 3080 12 GB](#radeon-rx-6800-xt--rtx-3080-12-gb) | AMD RDNA 2 + NVIDIA Ampere | not possible (two vendors) | **works**: each card reads and writes the other's memory; PyTorch across both, DDP 20 % faster with VRAMShare; the AMD card kept awake with a big model on it |
| [Radeon RX 6800 XT + RTX 3080 + Tesla V100 + RTX 2060](#radeon-rx-6800-xt--rtx-3080--tesla-v100--rtx-2060) | AMD RDNA 2 + NVIDIA Ampere, Volta, Turing | not possible (two vendors) | **works with limits**: PyTorch training across all four with identical weights; a fine-tune too big for the V100 alone as a pipeline; llama.cpp a 42 GB model; vLLM across all four (the V100 through volta-forever) with swap beside the 8 GB of RAM |
| [Radeon AI PRO R9700 + RTX 3090 Ti](#radeon-ai-pro-r9700--rtx-3090-ti) | AMD RDNA 4 + NVIDIA Ampere | not possible (two vendors) | **works** (a reader's report): each card reads and writes the other's memory at 13-14 GB/s; needs `amdgpu_nv_peer` from 2026-12-11 on |
| [RTX 3090 + Radeon RX 6800 XT](#rtx-3090--radeon-rx-6800-xt) | NVIDIA Ampere + AMD RDNA 2 | not possible (two vendors) | **works**: each card writes into the other at 13 GB/s on CPU lanes (2.7-6.5 GB/s through a chipset); ComfyUI on either card with the other holding what does not fit in RAM: 4.0x per image with 12 GB of RAM (ComfyUI on the 3090), 1.9x (ComfyUI on the Radeon), level with RAM to spare |
| [Arc B580 + Tesla P100](#arc-b580--tesla-p100) | Intel Battlemage + NVIDIA Pascal | not possible (two vendors) | **works**: each card reads and writes the other's memory (the Tesla P100 with `xe_nv_peer`); llama.cpp prompts 2.5-2.8x faster card to card than through system RAM; PyTorch training across both |
| [Arc B580 behind an X470 chipset + Tesla P100](#arc-b580-behind-an-x470-chipset--tesla-p100) | Intel Battlemage + NVIDIA Pascal | not possible (two vendors) | works, **slow card to card** there (PCIe 2.0 x4): llama.cpp's tensor split only 5 % faster than through system RAM; put the Arc card in a CPU slot |
| [Arc B580 + Tesla M40](#arc-b580--tesla-m40) | Intel Battlemage + NVIDIA Maxwell | not possible (two vendors) | **works**: each card reads and writes the other's memory (the Tesla M40 with `xe_nv_peer`); llama.cpp across both, best with the M40 on CUDA and the Arc card on Vulkan; PyTorch training across both, slower than the Arc card alone |
| [Tesla M40 behind an X470 chipset + Tesla P100 + Arc B580](#tesla-m40-behind-an-x470-chipset--tesla-p100--arc-b580) | NVIDIA Maxwell + Pascal + Intel Battlemage | not offered between the two Teslas on that board (`NS`) | works between all three, **slow card to card** (PCIe 2.0 x4): reading the M40's memory is the slow direction (0.9 GB/s, writes 1.66); PyTorch DDP across the two Teslas with NCCL built for the M40 |
| [RTX 3080 12 GB + RTX 3080 10 GB](#pairs-vramshare-has-not-run-on) | Ampere | works | not tested |
| [RTX 2060 + GTX 1650 SUPER](#pairs-vramshare-has-not-run-on) | Turing | works | not tested |
| [Two P106-090s](#pairs-vramshare-has-not-run-on) | Pascal | works | not tested |
| [GTX 1070 Ti + RTX 2060](#pairs-vramshare-has-not-run-on) | Pascal + Turing | not possible | not tested |
| [RTX 3090 + GTX 1650 SUPER, both behind one chipset](#rtx-3090--gtx-1650-super-both-behind-one-amd-b550-chipset) | Ampere + Turing | not tested here | **does not work** there; works on CPU lanes |
| [Two RTX 3060s, both behind an X570 chipset](../reports/ryzen5-3600_gigabyte-x570-ud_2x-rtx3060-ga104-chipset.md) | Ampere | works (integrity test, a reader's report) | **works** there: every word right both ways; llama.cpp through the NCCL fork as fast as the fork over CUDA P2P; a reader's report |
| [P106-090s on a mining board](#p106-090s-behind-the-pcie-switches-of-a-mining-board) | Pascal | does not work | **does not work** |
| Any cards on Windows, or in Linux under Windows (WSL2) | any | not possible | **not possible**: VRAMShare is a change to NVIDIA's Linux driver; under WSL2 Windows' own driver keeps the cards. Ubuntu beside Windows (dual boot) works |
| [Other RTX 40 cards, H100, RTX 50](#pairs-vramshare-has-not-run-on) | Ada, Hopper, Blackwell | not tested | not tested |

The P2P guide keeps the same list:
[When P2P is not possible](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#when-p2p-is-not-possible-vramshare).

## What decides whether it works on your machine

Five things, beyond the names of the cards:

- **An Intel desktop or laptop CPU (Core) passes only writes between its slots**, not reads. CUDA P2P is then
  impossible on any driver, whatever the cards, and VRAMShare works by writing only, with the NCCL fork's release
  `.6` or newer: [intel.md](intel.md). AMD CPUs and Intel Xeon workstation and server CPUs pass both.

- **The board must carry traffic between the two slots**, as for CUDA P2P. On a mining board with PCIe switches
  nothing arrived, and nothing said so ([troubleshooting](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic);
  what is known per board: the P2P guide's
  [boards page](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/boards.md)).
  The same between two cards behind the [chipset](glossary.md#cpu-slot-cpu-lanes-chipset-slot) of an AMD B550 (and of
  an Intel Z390, with CUDA P2P; an AMD X570 passed, with it and with VRAMShare, in a reader's report): keep at most one card there, the
  others on CPU lanes
  ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
- **A card shares only what fits its [memory window](glossary.md#bar1-the-memory-window)** (BAR1), and that needs
  **Above 4G Decoding** on in the BIOS ([BIOS](machine-setup.md#1-bios)). RTX 30 cards and newer show all their memory
  with *Re-Size BAR Support* on; a card left at 256 MB (Turing, or a vBIOS or BIOS without Resizable BAR) shares
  buffers up to 224 MiB, and [machine-setup.md](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)
  enlarges it with geforce-bar1-resize. Pascal and Maxwell cards (a GTX 1070 Ti, a GTX 750 Ti) keep a fixed 256 MB
  window: buffers of up to about 192-224 MiB.
- **Programs that map a lot of video memory** (llama.cpp with Resizable BAR) need the driver's static BAR1 off,
  `RMForceStaticBar1=0`, for every card ([troubleshooting](troubleshooting.md)).
- **Where a Tesla V100 sits, if other cards read its memory.** In a slot wired through the board's chipset, a V100
  whose memory another card reads in large pieces can freeze when a program starts or stops on it. In a CPU slot it
  passed every run, and writing into it is safe in either slot: that is all llama.cpp does
  ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).

## Each pair in detail

Speeds are copies into the first card's memory / into the second card's, every word checked. "Soak 20/20" means
twenty runs in a row, each ending with `ALL OK`. The slots of each pair and every table: [results](results/README.md).

### Tesla V100 + RTX 3090

Volta + Ampere, on NVIDIA's closed driver 580.

- **VRAMShare: works.**
  - With llama.cpp's Vulkan backend, Qwen3.8-27B gives identical results, and prompts run +19 % with the V100 in the x4
    chipset slot (with it in x16, system RAM is faster). llama.cpp's CUDA backend is faster than both even through
    system RAM (719 against 412 tokens/s) ([volta-dmabuf.md](volta-dmabuf.md)).
  - NCCL through the fork: large all-reduces +44 %, llama.cpp's CUDA backend +29 % on prompts, 1,017-1,028 tokens/s
    with llama.cpp-vramshare's changes ([nccl.md](nccl.md)).
  - Copies: 2.96 / 3.26 GB/s, 5.62 GB/s both ways, soak 20/20.
  - Limit: a V100 in a chipset slot can freeze when read while a program starts or stops on it
    ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
- **CUDA P2P: not possible.** The V100 needs the closed driver 580, and CUDA refuses peer access between two
  architectures. NVIDIA's `ForceP2P` key makes the kernel driver agree, but CUDA still offers no peer access, also with
  a patched copy of `libcuda` for 580. Allowing P2P reads as well froze the machine with the V100 in a chipset slot
  ([how-it-works.md](how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

### Tesla V100 + RTX 3080 12 GB

Volta + Ampere, a Zotac RTX 3080 12 GB, on driver 580 (2026-11-28).

- **VRAMShare: works.** 2.96 / 3.26 GB/s, both ways at once 2.77 + 2.87 GB/s, soak 10/10, 0 wrong words. The RTX
  3080 sat behind the chipset, its window enlarged from 256 MB to 16 GB with geforce-bar1-resize (Resizable BAR off in
  the BIOS, [machine-setup.md](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)).
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### Tesla V100 + RTX 2060

Volta + Turing, on driver 580.

- **VRAMShare: works.** 2.91 / 3.28 GB/s, soak 20/20, with an 8 GB window on the RTX 2060. With its stock 256 MB
  window it shares buffers up to 224 MiB.
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### Tesla V100 + GTX 1070 Ti

Volta + Pascal, on driver 580.

- **VRAMShare: works.** 2.96 / 3.28 GB/s, soak 20/20. The 1070 Ti shares up to 224 MiB (256 MB window).
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### RTX 3060 + GTX 1070 Ti

Ampere + Pascal, on driver 580, the GTX 1070 Ti in a chipset slot (PCIe 3.0 x4).

- **VRAMShare: works.** Through the [CUDA layer](cuda-layer.md), llama.cpp's layer split with its prompts on the RTX
  3060 copied the GTX 1070 Ti's weights card to card, 3-5 % faster than through system RAM, perplexity unchanged
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_gtx1070ti-chipset.md#rtx-3060--gtx-1070-ti-b550-nvidias-closed-driver-580-llamacpps-prompts-on-the-newer-card-works)).
  The GTX 1070 Ti shares a 256 MB window, so the RTX 3060 cannot map its larger blocks; the GTX 1070 Ti reads the RTX
  3060's memory instead (2.9 GB/s).
- **CUDA P2P: not possible**: Pascal runs only on the closed driver 580, and CUDA refuses peer access between two
  architectures.

### Tesla V100 + GTX 1650 SUPER

Volta + Turing (TU116), on driver 580, the GTX 1650 SUPER on a USB-cable x1 riser held at 2.5 GT/s.

- **VRAMShare: works.** 0.21 / 0.21 GB/s (the riser's limit), 0 wrong, also with a V100 + RTX 3090 pair busy at the
  same time. NCCL through the fork runs with `readback`, its default ordering (the faster `release` let wrong data through
  here). llama.cpp's answers were identical to stock NCCL's
  ([copies](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine),
  [NCCL](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090)).
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### GTX 750 Ti + RTX 3090

Maxwell + Ampere, on driver 580.

- **VRAMShare: works.** 2.95 / 3.28 GB/s, 5.63 GB/s both ways, soak 20/20. The 750 Ti shares up to about 192 MiB
  (256 MB window). llama.cpp's Vulkan perplexity was identical. NCCL through the fork runs with `readback`, its default ordering (the
  faster `release` let wrong data through twice in about 50 runs)
  ([copies](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_gtx750ti-chipset.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100),
  [NCCL](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_gtx750ti-chipset.md#maxwell-a-gtx-750-ti-with-an-rtx-3090)).
- **CUDA P2P: not possible** on 580. With NVIDIA's `ForceP2P` key allowing reads and a patched `libcuda`, CUDA says
  it can, but enabling peer access fails in the driver both ways (no freeze with this card)
  ([how-it-works.md](how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

### Two Tesla V100s

Volta, on driver 580.

- **VRAMShare: works.** 1.67 / 1.63 GB/s, the same as CUDA P2P in that PCIe 2.0 x4 slot.
- **CUDA P2P: works** on the stock 580 with the IOMMU in passthrough
  ([P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md)).

### Two Tesla P40s on two CPU sockets

Pascal, on driver 580 (closed modules), a dual-socket X99 with one card on each CPU.

- **VRAMShare: works, but slower than system RAM.** Copies 0.30 GB/s written and 0.95 GB/s read, against 11.4 GB/s
  through system RAM; llama.cpp's prompts 71 % slower. The fork keeps such a pair on system RAM by itself from release
  `.4` ([troubleshooting](troubleshooting.md#two-cards-on-two-cpu-sockets-slower-than-system-ram),
  [the report](../reports/2x-xeon_x99_2x-tesla-p40.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)).
- **CUDA P2P: not possible.** NVIDIA's driver refuses cards on two CPUs of this generation (`TNS`).
- Both cards on one CPU of the same board: not tested.

### RTX 4090 + RTX 3060 behind an AM5 chipset

Ada + Ampere, on driver 590.48.01 (closed modules), an MSI B650 board with the RTX 3060 behind the chipset.

- **VRAMShare: works, but slower than system RAM on this board.** Every copy, all-reduce and llama.cpp answer was
  right. The RTX 4090 writes into the RTX 3060 at 2.3 GB/s, against 6.6 GB/s the other way, so llama.cpp's prompts
  ran 19 % slower card to card. With `NCCL_VRAMSHARE_SPLIT_BYTES=auto` the fork kept every call on system RAM and
  lost nothing ([troubleshooting](troubleshooting.md#a-card-behind-an-am5-chipset-slower-than-system-ram),
  [the report](../reports/ryzen5-7600_msi-b650-gaming-plus-wifi_rtx4090_rtx3060-chipset.md#rtx-4090--rtx-3060-behind-the-chipset-of-a-b650-board-works-slower-than-system-ram)).
- **CUDA P2P: not on NVIDIA's own driver.** Its `libcuda` refuses peer access between Ada and Ampere cards.
  [aikitoria's patched open kernel modules](https://github.com/aikitoria/open-gpu-kernel-modules) with its
  `patch-libcuda-p2p.py` pair RTX 30, 40 and 50 cards of different generations: not tested on this pair (a reader's
  RTX 5060 Ti + RTX 4060 Ti ran CUDA P2P with it).
- Both cards on CPU lanes, and the RTX 3060 fetching the RTX 4090's data itself: not tested.

### RTX 3060 + RTX 3090 behind a B550 chipset

Ampere, NVIDIA's own closed driver 580.178.04, an MSI B550 board with the RTX 3060 in the CPU slot and the RTX 3090 in
the chipset slot (PCIe 3.0 x4).

- **VRAMShare: works.** Through the CUDA layer, memory sharing and `cudaIpc` both ways and copies 3090 -> 3060 with
  every word right; copies at 3.3 GB/s against 2.8 GB/s through system RAM. ComfyUI on the RTX 3060 with the 3090
  holding what does not fit (ComfyUI-GPU-Offload): no gain, because while ComfyUI works the 3090's copies come at
  about 1.5 GB/s, slower than the NVMe; ComfyUI-GPU-Offload 0.4.2 then leaves the card out and is level with ComfyUI
  alone ([the report](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx3090-chipset.md)).
- **CUDA P2P: not tested** on this pair (the P2P guide's patched driver).
- NCCL, llama.cpp and vLLM on this pair: not tested.

### RTX 3060 + RTX 3090 on an Intel desktop CPU

Ampere, a reader's Core i9-10900KF with both cards in its CPU slots at PCIe 3.0 x8, the P2P guide's patched driver
620.73.04 with VRAMShare's `nvidia-drm` ([its issue 10](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/10)).

- **VRAMShare: works, writes only.** Each card writes into the other at 6.6 GB/s, every word right. Every read across
  comes back as `0xffffffff`, without an error. With the NCCL fork's release `.6` (commit `2be69edb`): NCCL's exchanges 1.5 times as
  fast as through system RAM, llama.cpp's tensor split 11-13 % faster on prompts of a dense 27B model and 7 % on a
  mixture of experts, PyTorch training 6.5 % faster, every result right
  ([the report](../reports/core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md#rtx-3060--rtx-3090-on-the-two-cpu-slots-of-a-core-i9-10900kf-works-writes-only)).
  Release `.5` and older send such a pair through system RAM.
- **CUDA P2P: not possible, on any driver.** CUDA's peer access needs reads. The patched driver refuses the pair, and
  forced to allow writes only it still gives no peer access. This holds for any two cards in two slots of an Intel Core
  CPU, identical ones too: [intel.md](intel.md).
- Three or more cards, vLLM, other Intel generations, a card behind the chipset: not tested.

### RTX 2060 + RTX 3060

Turing + Ampere, on driver 580 (open modules), 595 and 615.

- **VRAMShare: works** on all three drivers. 2.93-2.97 / 3.18-3.28 GB/s, 5.6 GB/s both ways, soaks 10/10 and 20/20.
  llama.cpp with Qwen3.8-27B gives identical results at the same speed
  ([benchmarks/llama](../benchmarks/llama/README.md)).
- **CUDA P2P: works with workarounds.** It needs the P2P guide's patched driver plus a patched copy of `libcuda`, or
  writes through the memory window as root
  ([P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md)).

### Three RTX 3090s

Ampere, on driver 615 (open modules).

- **VRAMShare: works.**
  - llama.cpp with Qwen3.8-27B gives identical results, prompts +45 %
    ([D5](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#d5-three-rtx-3090s)).
  - The NCCL fork ran on all three for four hours, every answer identical to stock NCCL, 6.37 trillion all-reduce
    elements checked, 0 wrong ([results](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#three-rtx-3090s-on-driver-615-a-four-hour-stress)).
  - Copies: 6.60 GB/s through a x4 chipset link, 13.1-13.2 GB/s between two x8 cards, all six directions at once for
    over an hour, 56 TB checked, 0 wrong.
- **CUDA P2P: works** with the patched driver 615. Also in an outside report on an EPYC 7302, every card on CPU
  lanes: 26.4 GB/s each way
  ([geforce-dynbar1-p2p#1](https://github.com/Cinderella-Man/geforce-dynbar1-p2p/issues/1)).

### RTX 3090 + GTX 1650 SUPER, both behind one AMD B550 chipset

Ampere + Turing.

- **VRAMShare: does not work behind one chipset.** Every word is lost both ways, with no error; the chipset answers
  with "Unsupported Request". Each card works with a card on CPU lanes
  ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
- **The same two cards on CPU lanes** (a bifurcation splitter): 3.30 GB/s both ways, 0 wrong, and the NCCL fork's
  ring over all three generations runs
  ([copies](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine)).
- **CUDA P2P: not tested here.** On an Intel Z390, CUDA P2P between two chipset cards lost every write (outside
  report, [P2P guide issue #5](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/5)). On an
  AMD X570, two RTX 3060s behind the chipset passed CUDA P2P's integrity test both ways (outside report,
  [the P2P guide's results](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen5-3600_gigabyte-x570-ud_rtx3060-ga104_rtx3060-ga106-chipset_rtx3060-ga104-chipset.md)),
  and VRAMShare's copy test passed on two of them both ways, every word right
  ([the report](../reports/ryzen5-3600_gigabyte-x570-ud_2x-rtx3060-ga104-chipset.md)).

### P106-090s behind the PCIe switches of a mining board

Pascal.

- **VRAMShare: does not work.** Nothing arrives, and there is no error
  ([troubleshooting](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic)).
- **CUDA P2P: does not work.** The board drops the traffic.

### Pairs VRAMShare has not run on

These are the to-do list. A report from a reader with one of them is welcome.

| Cards | Generations | CUDA P2P | VRAMShare |
|---|---|---|---|
| RTX 3080 12 GB + RTX 3080 10 GB | Ampere (one chip) | **works** with the patched driver 615 | not tested |
| RTX 2060 + GTX 1650 SUPER | Turing (two chips) | **works** with the patched driver and a chip-ID shim for CUDA | not tested |
| Two P106-090s, in the test rig | Pascal | **works** on the stock 580 | not tested |
| GTX 1070 Ti + RTX 2060 | Pascal + Turing | **not possible**: two architectures, and Pascal needs 580 | not tested (the V100 works with each of them) |
| Hopper and Blackwell cards, and Ada cards other than one reader's RTX 4090 | | not tested | not tested (595 and 615 run Ada, Hopper and Blackwell on the same driver code as the cards above) |

### Radeon RX 470 + RTX 3080 12 GB

An AMD card beside an NVIDIA card, on the test rig's B550 board, NVIDIA's closed driver 580 (2026-12-07 and
2026-12-09). The page for this: [amd.md](amd.md).

- **VRAMShare: works.**
  - The RTX 3080 reads and writes the RX 470's memory with `amdgpu_nv_peer` loaded, NVIDIA's driver unchanged. As
    storage for random lookups it was as fast as system RAM with the AMD card held at full speed (2.9 GB/s, 30 million
    64-byte rows a second, 3 µs a read; about 13 % slower at its default power saving), and 12-56x faster than an NVMe
    SSD for rows of 64-256 bytes.
  - The RX 470 reads and writes the RTX 3080's memory with VRAMShare's `nvidia-drm`.
  - Every copy checked word by word, 0 wrong.
  - llama.cpp's tensor parallel with VRAMShare ran Qwen3.8-27B across both: 22 tokens per second after a 32,000-token
    prompt, against 19 for stock llama.cpp split across the two and 4 for the RTX 3080 alone
    ([one model across both cards](amd.md#one-model-across-both-cards)). Stock tensor parallel's 7 was a stock bug
    (fixed by a patch); with the fix it was not measured on this pair, and on an RX 6800 XT it matched VRAMShare's.
  - PyTorch and vLLM 0.35 across both cards with this repository's NCCL bridge: 471 of 471 PyTorch operations right,
    DDP and FSDP2 training, vLLM tensor and pipeline parallel with the RTX 3080's own tokens. Yi-1.5-6B, too big for
    vLLM on the RTX 3080, generated 37-40 tokens per second across both, against 5 with vLLM's CPU offload (llama.cpp
    runs it on the RTX 3080 alone). A 0.75-billion-parameter model too big to train on the RTX 3080 alone trained at its
    full speed with its embedding table on the RX 470 (5,060 tokens per second; 4,610 with the table in system RAM).
    The RX 470 runs this project's gfx803 build of ROCm, PyTorch and vLLM ([PyTorch and vLLM across both cards](amd.md#pytorch-and-vllm-across-both-cards);
    what this card family needs: [RX 400/500](amd/rx-400-500.md)).
  - Both cards on one CPU slot through a splitter (PCIe 3.0 x4 each): both directions card to card with
    `XCCL_TRANSPORT=vram2`, the library's all-reduce up to a third faster than through system RAM, vLLM and training
    at the same speed either way ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
  - Limits: the RX 470 must sit on CPU lanes (behind the chipset its memory is read at 0.55 GB/s); on a split slot it
    started only with the BIOS's Re-Size BAR on. No lookup program uses it yet: only the test programs ran
    ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb)).
- **CUDA P2P: not possible.** CUDA does not run on AMD cards.

### Radeon RX 6800 XT + RTX 3080 12 GB

The same board and splitter as the RX 470's fifth report, NVIDIA's closed driver 580 (2026-12-09). The page for this
card family: [amd/rx-6000.md](amd/rx-6000.md).

- **VRAMShare: works.**
  - Each card reads and writes the other's memory, every word checked; the RX 6800 XT writes into the RTX 3080's at
    3.6 GB/s, the RTX 3080 reads the RX 6800 XT's at about 2 GB/s.
  - PyTorch across both with this repository's NCCL bridge (AMD's ROCm 10.2 / PyTorch 2.15 image on the RX 6800 XT):
    471 of 471 operations right; DDP training 20 % faster with VRAMShare than through system RAM (71 against 88 ms a
    step). It needs `amdgpu_nv_peer` built with `pahole`, which maps the NVIDIA card's memory uncached for this card.
  - llama.cpp across both (stock): Qwen3.8-27B IQ4_XS at 31 tokens per second, against 9 on the RTX 3080 with the rest
    on the CPU; Q8_0 (27.7 GB) at 19. VRAMShare's tensor parallel: prompts 14-22 % faster than stock tensor parallel,
    generation 2-4 %.
  - Limits: keep the card awake with a model on it (an idle card moves its video memory into system RAM; on this 8 GB
    machine that ran it out of memory); a single read of its memory from the RTX 3080 takes 10-18 µs. vLLM 0.35 runs
    across both (tensor and pipeline parallel, the same tokens as the RX 6800 XT alone) only in a build of your own for
    this chip: Yi-1.5-6B at 49 tokens per second across both with PyTorch's TunableOp on (29 without it; llama.cpp:
    46-50)
    ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
- **CUDA P2P: not possible.** CUDA does not run on AMD cards.

### Radeon RX 6800 XT + RTX 3080 + Tesla V100 + RTX 2060

The RX 6800 XT pair's board and splitter with all four ports used, each card on PCIe 3.0 x4, power-capped for the
850 W supply (2026-12-10).

- **VRAMShare's NCCL bridge across four cards: works.** One PyTorch job on all four, three NVIDIA generations and the
  AMD card: every check right, DDP and FSDP2 with identical weights on every card, a full fine-tune of Qwen3-1.7B as a
  pipeline across all four (the V100 alone ran out of memory). On a small model four cards are slower than one: the
  gain is room, not speed.
- **llama.cpp across all four (stock):** a 42 GB model (Flint Preview Q8_0) at 14 tokens per second; for a model that
  fits two cards, two are faster.
- **vLLM across all four:** pipeline parallel, the same tokens as one card; the V100's process under volta-forever.
- **Every mix: works.** The RX 6800 XT with each combination of the three NVIDIA cards (seven mixes, two to four
  cards) passed the same checks: the bridge's test suite, PyTorch's distributed operations, DDP and FSDP2 with
  identical weights on every card, vLLM pipeline parallel across all the mix's cards; in each the AMD card wrote
  straight into the NVIDIA cards' memory ([every mix](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-every-mix)).
- **Limits:** PyTorch's own pipelining needs one PyTorch version on every card; vLLM across the cards needs swap beside
  the machine's 8 GB of RAM
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060)).

### Radeon RX 6800 XT + Radeon RX 470 + Tesla V100 + RTX 3080

The same board with two AMD cards: the RX 6800 XT in the chipset's x4 slot, the RX 470, V100 and RTX 3080 on the
splitter (2026-12-10).

- **Two AMD cards in one job: works.** Every mix of the four with an AMD card in it (nine) passed the same checks:
  the bridge's test suite, PyTorch's distributed operations, DDP and FSDP2 (the RX 470's DDP weights one float32
  rounding step from the others'), vLLM pipeline parallel across all of a mix's cards. Each AMD card wrote straight
  into the NVIDIA cards' memory, the RX 6800 XT from behind the chipset too; the two AMD cards talk through system RAM.
- **Slots:** the RX 470 needs a CPU slot for PyTorch and vLLM (behind the chipset ROCm skips it); on the splitter it got
  no link on two of the four ports. The RX 6800 XT works behind the chipset.
- **Limits:** a DDP step with both AMD cards took three to four and a half times as long as with the RX 6800 XT alone;
  vLLM on the 4 GB RX 470 needs the small-card values
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080)).
- **A GTX 750 Ti (Maxwell) in place of the V100: works.** Its six mixes with the RTX 3080 and the two AMD cards passed
  the same checks (no vLLM: it doesn't run on Maxwell); the AMD cards wrote straight into the GTX 750 Ti's memory too
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx750ti-splitter_rtx3080-12gb-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-750-ti-rx-6800-xt-rx-470-rtx-3080)).
- **A GTX 1070 Ti (Pascal) in place of the RTX 3080: works.** Four chip generations in one job (Maxwell, Pascal,
  Polaris, RDNA 2), the six mixes with the GTX 1070 Ti passed the same checks (no vLLM on Pascal or Maxwell)
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-splitter_gtx750ti-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-1070-ti-gtx-750-ti-rx-6800-xt-rx-470)).
- **A GTX 1650 SUPER (Turing, GTX 16) in place of the GTX 750 Ti: works.** Its six mixes passed the same checks, and
  vLLM ran across it and the AMD cards in each, on 4 GB with the small-card values
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1650super-splitter_gtx1070ti-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-1650-super-gtx-1070-ti-rx-6800-xt-rx-470)).
- **An RTX 2060 in place of the GTX 1070 Ti: works.** Its six mixes passed the same checks, vLLM across all four cards
  in the last; every NVIDIA card of this machine has now run beside both AMD cards
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx2060-splitter_gtx1650super-splitter_rx6800xt-chipset_rx470-splitter.md#rtx-2060-gtx-1650-super-rx-6800-xt-rx-470)).
- **An RTX 3060 and an RTX 3090 beside both AMD cards: works.** All nine mixes of the four passed the same checks,
  vLLM across every card of each ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060-splitter_rtx3090-splitter_rx6800xt-chipset_rx470-splitter.md#rtx-3060-rtx-3090-rx-6800-xt-rx-470)).

### Radeon AI PRO R9700 + RTX 3090 Ti

A reader's machine: a Ryzen 9 9950X with both cards on CPU lanes, the R9700 at PCIe 5.0 x8 and the RTX 3090 Ti at
PCIe 4.0 x8; Ubuntu 26.04, NVIDIA's driver 620 open, Secure Boot on (2026-12-11).

- **VRAMShare: works.** Each card reads and writes the other's memory, every word checked, at 13-14 GB/s, the RTX 3090
  Ti's PCIe 4.0 x8 link being the limit; only the R9700's copy engine reads the RTX 3090 Ti's memory slowly (1.8 GB/s;
  its kernels read at 13). As storage for the RTX 3090 Ti's random reads the R9700's memory was as fast as system RAM.
  An RDNA 4 card needs `amdgpu_nv_peer` from 2026-12-11 on, which maps the NVIDIA card's memory uncached for it
  ([results](../reports/ryzen9-9950x_am5_radeon-ai-pro-r9700_rtx3090ti.md#r9700-rtx-3090-ti)).
- **Not tested:** PyTorch, vLLM and llama.cpp across the pair.
- **CUDA P2P: not possible.** CUDA does not run on AMD cards.

### RTX 3090 + Radeon RX 6800 XT

My machines, two boards and four layouts, ComfyUI with ComfyUI-GPU-Offload on either card (2026-12-16 to 2026-12-18).
The Radeon needs `amdgpu_nv_peer` and to be kept awake ([amd.md](amd.md)).

- **VRAMShare: works, both ways.** With both cards in CPU slots (Ryzen 9 5900X, X570, PCIe 4.0 x8 each) the Radeon
  writes into the RTX 3090 at 13.3 GB/s and the RTX 3090 into the Radeon at 13.0 GB/s, as fast as system RAM. ComfyUI
  on the RTX 3090 with the Radeon holding what does not fit in RAM ran MiniMax H3 4.0x faster per image with 12 GB of
  RAM and 3.2x with 8 GB, and 3 s videos 1.07-1.12x faster. ComfyUI on the Radeon with the RTX 3090 holding was
  level with a model that nearly fits (Qwen Image), the Radeon's computing setting the pace, and 1.9x faster
  with one that fits neither the Radeon nor RAM (MiniMax H3, 16 GB of RAM: 55 s per image against 104 s)
  ([results](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md)).
- **One card behind the chipset: works, the chipset's link sets the speed.** The Radeon writes into an RTX 3090 behind
  the X570 chipset (PCIe 4.0 x4) at 6.5 GB/s: 1.9x per image with 12 GB of RAM
  ([results](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rx6800xt_rtx3090-chipset.md)); behind the B550 chipset
  (PCIe 3.0 x4) at 2.7 GiB/s: 6-12 % faster
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt_rtx3090-chipset.md)). A Radeon behind the B550
  chipset writes into an RTX 3090 in a CPU slot at 3.2 GB/s, where system RAM gives it 25: no gain
  ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_rx6800xt-chipset.md)).
- **Not tested:** PyTorch, vLLM and llama.cpp across the pair.
- **CUDA P2P: not possible.** CUDA does not run on AMD cards.

### Arc B580 + Tesla P100

A reader's machine, lent to me ([issue 6](https://github.com/Cinderella-Man/vramshare/issues/6)): an AMD Ryzen 5 5500
with both cards in PCIe 3.0 x8 slots wired to the CPU, 18 GB of RAM; Ubuntu 26.04, NVIDIA's driver 580 with
VRAMShare's option, Intel's `xe` (2026-12-17 and 18). Every number and the machine in full:
[the report](../reports/ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100.md).

- **VRAMShare: works.** Each card reads and writes the other's memory, every word checked, at 5-7 GB/s. The Arc B580
  uses the Tesla P100's memory with VRAMShare's `nvidia-drm` option alone; the Tesla P100 uses the Arc B580's memory
  only with `xe_nv_peer` loaded. A 27B model too big for either card answered a 3,700-token chat in 33 s across both,
  against 60 s on the Tesla P100 alone; llama.cpp's tensor parallel read prompts at 207-215 tokens per second card to
  card, against 75-82 through system RAM. PyTorch trained across both through VRAMShare's library (DDP and FSDP2),
  10 % faster than the Arc B580 alone with the work split by the cards' speed; stock PyTorch cannot run that job. For
  training, card to card was no faster than system RAM on this pair (DDP level, FSDP2 4-18 % slower). In ComfyUI the Arc
  B580 held 11 GB of a model too big for the Tesla P100 ([docs/arc.md](arc.md)).
- **Not tested:** vLLM and Strata (neither runs on a Tesla P100), an Intel Core CPU, an Arc A-series card.
- **CUDA P2P: not possible.** CUDA does not run on Intel cards.

### Arc B580 behind an X470 chipset + Tesla P100

The same machine after its owner moved the Arc B580 into the long slot wired to the X470 chipset: PCIe 2.0 x4, about
2 GB/s, with the chipset's own PCIe 3.0 x4 link to the CPU; the Tesla P100 alone on the CPU's lanes, now at x16
(2026-12-18). Same software, `xe_nv_peer` loaded. Every number: [the report](../reports/ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md).

- **VRAMShare: works, slowly.** Each card still reads and writes the other's memory, every word checked, and
  llama.cpp's log shows each card writing into the other's memory. But card to card is slow: the Arc B580 copies to
  and from the Tesla P100's memory at 1.6 GB/s, the same as system RAM through that slot, and the Tesla P100 reads the
  Arc card's memory at only 0.6 GB/s (writes 1.7). In the CPU slots both ran at 5-7 GB/s.
- **What that means for a 27B model too big for either card:** split by tensors, llama.cpp read prompts at 42 tokens
  per second card to card and 40 through system RAM, a fifth of the 207 in the CPU slots. Split by layers it read them
  as fast as before (423 at 2,048 tokens). A 3,700-token chat took 103 s across both cards, and 41.5 s on the Tesla
  P100 alone, which now has 16 lanes to system RAM. PyTorch training split by the cards' speed was still 3-4 % faster
  than the Arc B580 alone with a large batch; card to card and system RAM were level.
- **On this board, put both cards in the CPU slots.** If one card must go behind the chipset, use llama.cpp's layer
  split, or the bigger card alone.
- **Not tested:** the Tesla P100 behind the chipset instead, other boards' chipsets.

### Arc B580 + Tesla M40

The same machine with a Tesla M40 24GB (Maxwell, 2015) in the Tesla P100's CPU slot, both cards on PCIe 3.0 x8
(2026-12-18). Same software, `xe_nv_peer` loaded. Every number: [the report](../reports/ryzen5-5500_msi-x470-gaming-plus_tesla-m40-24gb_arc-b580.md).

- **VRAMShare: works.** Each card reads and writes the other's memory, every word checked, at 5.3-5.6 GB/s, the
  speeds the Tesla P100 got in that slot; the Tesla M40 uses the Arc card's memory with `xe_nv_peer` loaded. An idle
  M40 drops its PCIe link, and the Arc card's copies into it then run at 1.5-1.8 GB/s: when the Arc card uses it as
  storage, keep the M40 busy (one thread block spinning on it is enough).
- **What that means for a 27B model:** the M40 holds it alone and is fastest on CUDA: a 3,700-token chat in 74 s,
  against 87 s across both cards with VRAMShare and 91 s through system RAM. llama.cpp's tensor split on Vulkan gained
  only 2-5 % card to card over system RAM: the M40's computing sets the pace. A llama.cpp build with both backends,
  the M40 on CUDA and the Arc card on Vulkan, split by layers, read prompts 35 % faster than the M40 alone at the same
  180 W power limit (89 against 66 tokens per second).
- **Training** runs across both through VRAMShare's library, but Maxwell has no fast fp16: the M40 alone trains 1,480
  tokens per second, the Arc card 50,618, so the pair is 20-35 % slower than the Arc card alone. PyTorch's own NCCL
  fails on the M40; NCCL 2.32 built for it works ([troubleshooting](troubleshooting.md#a-maxwell-card-tesla-m40-pytorchs-nccl-stops-at-the-start)).
- **Not tested:** ComfyUI, vLLM, Strata, FSDP2 with the M40.
- **CUDA P2P: not possible.** CUDA does not run on Intel cards.

### Tesla M40 behind an X470 chipset + Tesla P100 + Arc B580

The same machine's last layout: its owner moved the Tesla M40 into the slot wired to the X470 chipset (PCIe 2.0 x4,
about 2 GB/s) and put the Tesla P100 back beside the Arc B580 on the CPU's lanes (2026-12-18). Copy tests and a PyTorch check. Every
number: [the report](../reports/ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md).

- **VRAMShare: works between all three cards**, every word checked, the two Teslas included: NVIDIA's driver does not
  offer CUDA P2P between them on this board (`nvidia-smi topo -p2p r`: `NS`).
- **Slow card to card.** The M40 reaches the other cards' memory at 1.4-1.6 GB/s, as fast as system RAM through that
  slot. The Arc B580 and the Tesla P100 write into the M40's memory at 1.66 GB/s but read it at only 0.9. With the
  Arc card behind the chipset it was the same (read 0.6, write 1.7): on this board, reading the memory of the card
  behind the chipset is the slow direction, whichever card sits there. llama.cpp's all-reduce through VRAMShare
  writes, the fast direction.
- **Put the cards you pair in the CPU slots**, as in the section above.
- **PyTorch across the two Teslas:** DDP over NCCL ran with the weights identical on both, once NCCL 2.32.7 was built
  for the M40; PyTorch's own NCCL does not start on a Maxwell card ([troubleshooting](troubleshooting.md#a-maxwell-card-tesla-m40-pytorchs-nccl-stops-at-the-start)).
- **Not tested:** llama.cpp on this layout, PyTorch training beyond that check, the two Teslas together on the CPU's
  lanes.
- **CUDA P2P:** not offered between the two Teslas here (`NS`); not possible with the Arc card (CUDA does not run on
  Intel cards).

## Not tested yet

Driver 580 (Tesla V100, Pascal, Maxwell):

- Other GPU pairs on a board that carries peer traffic: any two NVIDIA GPUs with Vulkan on driver 580 should behave the
  same. Data crossed between two V100s, a V100 and an RTX 3090, a V100 and an RTX 2060, a V100 and a GTX 1070 Ti,
  a V100 and a GTX 1650 SUPER, and a GTX 750 Ti (Maxwell) and an RTX 3090 (and, on driver 615, an RTX 2060 and an RTX 3060:
  [dmabuf-615.md](dmabuf-615.md)); two P106-090s (Pascal) imported each other's memory, but on a board that carried
  nothing.

Driver 615:

- Ada, Hopper and Blackwell cards. 615 runs them on the same driver code, so they should behave the same.
- The boot install's reboot on 615 (the reload through `modprobe` was tested, [boot-install.md](boot-install.md)).

Other driver versions:

- The 580 version on 590.
- 610 and 620: NVIDIA's own installers, which do not carry Ubuntu's kernel 7.0 fixes.
- Ada, Hopper and Blackwell cards.

<a id="which-page-is-yours"></a>
## Which driver and which page for your cards

[The guide](guide.md) covers every card on one page. These are the pages with every detail of a step, by card:

| Your cards | Driver | Follow | Tested |
|---|---|---|---|
| Tesla V100 + a GeForce card (Volta + Ampere, Turing or Pascal), or two V100s; a Maxwell or Pascal card with a newer one | NVIDIA's driver 580 (the closed package: the open modules do not run Volta, Pascal or Maxwell) | [volta-dmabuf.md](volta-dmabuf.md) | **works**: V100 + RTX 3090, V100 + RTX 2060, V100 + GTX 1070 Ti, V100 + GTX 1650 SUPER ([three cards](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine)); two V100s; GTX 750 Ti + RTX 3090 ([Maxwell](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_gtx750ti-chipset.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)) |
| Two or more cards of Turing or newer, any generations | Ubuntu's driver 615 (or 595) | [dmabuf-615.md](dmabuf-615.md) | **works**: RTX 2060 + RTX 3060; three RTX 3090s ([D5](../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#d5-three-rtx-3090s)) |
| An Intel Arc B-series card beside an NVIDIA card | the NVIDIA card's row, plus `xe_nv_peer` for Intel's driver | [arc.md](arc.md) | **works**: Arc B580 + Tesla P100 |
| Another driver version (580 open modules, 590, 610, 620) | | [dmabuf-drivers.md](dmabuf-drivers.md) | 580 open modules **works**; 590, 610, 620: the change applies, not run |
| Any of the above, for CUDA programs that exchange data through NCCL: llama.cpp's CUDA backend, PyTorch DDP, vLLM | the same as your cards' row | [nccl.md](nccl.md): the NCCL fork, a drop-in `libnccl.so.2` | **works**: GPT training 20-26 % faster than stock NCCL through system RAM (V100 + RTX 3090, RTX 2060 + V100), vLLM prompts +15-17 % (RTX 2060 + RTX 3090; V100 + RTX 3090 through volta-forever), three RTX 3090s for four hours with every answer identical to stock NCCL; where real CUDA P2P works too, as fast as P2P or faster ([with real CUDA P2P too](nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)) |
| One model across both cards with llama.cpp | any of the above | [benchmarks/llama](../benchmarks/llama/README.md), [volta-dmabuf.md V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory) | **works**: Qwen3.8-27B on V100 + RTX 3090, on RTX 2060 + RTX 3060 and on three RTX 3090s |
