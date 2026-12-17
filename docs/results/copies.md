# Results: copies between two cards

- **What you find here:** one report for every set of cards VRAMShare's copy test ran on: the cards and their slots,
  the driver, the speeds, what went wrong on the way and what was not tested. Every word of every copy was checked.
- **In short:** every set below copies straight from card to card with 0 wrong words, at the speed of the slower
  card's [slot](../glossary.md#pcie-slot-lanes-x4-x8-x16). On three RTX 3090s that let llama.cpp's Vulkan backend
  read a 2048-token prompt 45 % faster, with generation unchanged. In copy speed, a Tesla V100 + RTX 3090 reach
  2.96 / 3.26 GB/s against 2.50 / 2.79 GB/s through [system RAM](../glossary.md#system-ram). The limits: the slot
  sets the top speed, not the method; a card whose [memory window](../glossary.md#bar1-the-memory-window) is 256 MB
  shares only buffers of up to 224 MiB; and two cards behind this board's B550 chipset cannot share with each other at
  all.
- **Who it is for:** you own cards like these and want to know what they would get, or you want to check the number
  behind a claim. To set up your own cards, follow [the guide](../guide.md). What a faster copy does for a model, in
  tokens per second, is in [llama-vulkan.md](llama-vulkan.md) and [nccl.md](nccl.md).
- **Where the reports are:** each report of this page is now a file of its own in [reports](../../reports/README.md), named after the machine's hardware (CPU, board, cards and their slots); the table below links them.

## The reports

One row per set of cards that was tested. A CPU slot is wired straight to the CPU. A
[chipset slot](../glossary.md#cpu-slot-cpu-lanes-chipset-slot) goes through the board's chipset and is narrower.
"Closed" and "open" are the two forms of NVIDIA's driver
([glossary](../glossary.md#closed-driver-open-kernel-modules)). If your cards are not here,
[compatibility.md](../compatibility.md) lists every pair, tested or not.

| Cards and their slots | Driver | Outcome | Report |
|---|---|---|---|
| Tesla V100 (chipset slot, PCIe 3.0 x4) + RTX 3090 (CPU slot, PCIe 4.0 x16) | 580.178.04, closed | works: as fast as CUDA P2P between two RTX 3090s in the same slots | [Tesla V100 + RTX 3090](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md#v5-results) |
| Two Tesla V100s (CPU slot, PCIe 3.0 x16, and chipset slot, PCIe 2.0 x4) | 580.178.04, closed | works: as fast as CUDA P2P, which this pair has | [Two Tesla V100s](../../reports/ryzen7-5700x_asus-tuf-gaming-b450-plus-ii_tesla-v100-32gb_tesla-v100-32gb-chipset.md#two-tesla-v100s-one-in-a-pcie-20-x4-chipset-slot-works) |
| Tesla V100 (chipset slot, PCIe 3.0 x4) + RTX 2060 (CPU slot, PCIe 3.0 x16) | 580.178.04, closed | works once the RTX 2060's memory window is enlarged; buffers of up to 224 MiB before that | [Tesla V100 + RTX 2060](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx2060_tesla-v100-32gb-chipset.md#v100--rtx-2060-volta--turing) |
| Tesla V100 (chipset slot, PCIe 3.0 x4) + GTX 1070 Ti (CPU slot, PCIe 3.0 x16) | 580.178.04, closed | works with limits: the GTX 1070 Ti shares buffers of up to 224 MiB | [Tesla V100 + GTX 1070 Ti](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti_tesla-v100-32gb-chipset.md#v100--gtx-1070-ti-volta--pascal) |
| GTX 750 Ti (chipset slot, PCIe 3.0 x4) + RTX 3090 (CPU slot, PCIe 4.0 x16) | 580.178.04, closed | works with limits: the GTX 750 Ti shares buffers of up to about 192-224 MiB, and it slows a model down | [GTX 750 Ti + RTX 3090](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_gtx750ti-chipset.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100) |
| Tesla V100 (CPU slot) + RTX 3090 (chipset slot) + GTX 1650 SUPER (x1 riser on the chipset); then all three on a splitter in the CPU slot | 580.178.04, closed | works with limits: the two cards behind the chipset cannot share with each other; on the splitter every direction works | [Tesla V100 + GTX 1650 SUPER + RTX 3090](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine) |
| RTX 2060 (chipset slot, PCIe 3.0 x4) + RTX 3060 (CPU slot, PCIe 4.0 x16) | 615.71.09, open; 580.178.04 and 595.99.02, open, in [the table below](#every-driver-one-table) | works: 2.93 / 3.28 GB/s against 2.48 / 2.77 GB/s through system RAM | [RTX 2060 + RTX 3060](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset.md#rtx-2060--rtx-3060-on-driver-615) |
| Three RTX 3090s (one behind the chipset at PCIe 4.0 x4, two on CPU lanes at x8 each) | 615.71.09, open | works: 0 wrong words in every test; llama.cpp's Vulkan backend reads 2048-token prompts 45 % faster | [Three RTX 3090s](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#d5-three-rtx-3090s) |
| The same three RTX 3090s with 256 MB windows | 615 | works: the setup steps run again from a fresh clone | [Three RTX 3090s, the steps run again](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#the-steps-run-again-on-three-rtx-3090s) |

<a id="every-driver-one-table"></a>
## Every pair and driver in one table

Copies of 1 GiB into the first card's memory / into the second card's memory, every word checked.
"[Memory sharing](../glossary.md#memory-sharing-vramshare)" is VRAMShare's route: one card copies straight into the
other card's memory. "Through system RAM" is CUDA's own copy between two cards, `cudaMemcpyPeer`, which goes through
system RAM for every pair here. "Soak" is the whole test repeated: 20/20 means that 20 runs of 20 ended without a
wrong word.

| Driver | Cards (slots) | Copy, memory sharing | Both ways at once | 4-byte copy | Through system RAM | Soak |
|---|---|---|---|---|---|---|
| 580.178.04, closed | Tesla V100 (chipset, PCIe 3.0 x4) + RTX 3090 (CPU slot) | 2.96 / 3.26 GB/s | 5.62 GB/s | 2.39 / 3.11 µs | 2.50 / 2.79 GB/s, 17.0 / 19.5 µs | 20/20 |
| 580.178.04, closed | Tesla V100 (chipset) + RTX 2060 (CPU slot) | 2.91 / 3.28 GB/s | 5.62 GB/s | 2.15 / 3.18 µs | 2.27 / 2.51 GB/s, 19.9 / 21.5 µs | 20/20 |
| 580.178.04, closed | Tesla V100 (chipset) + GTX 1070 Ti (CPU slot) | 2.96 / 3.28 GB/s | 5.63 GB/s | 1.51 / 2.17 µs | 2.82 / 3.22 GB/s, 18.4 / 20.4 µs | 20/20 |
| 580.178.04, closed | two Tesla V100s (another board, PCIe 2.0 x4 chipset slot) | 1.67 / 1.63 GB/s | | | (CUDA P2P works here: 1.62 / 1.67 GB/s) | 20/20 |
| 580.178.04, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.95 / 3.18 GB/s | 5.63 GB/s | 2.09 / 2.94 µs | 2.47 / 2.79 GB/s, 13.7 / 17.8 µs | 10/10 |
| 595.99.02, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.97 / 3.28 GB/s | 5.64 GB/s | 2.19 / 3.05 µs | 2.47 / 2.78 GB/s, 13.6 / 17.5 µs | 10/10 |
| 615.71.09, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.93 / 3.28 GB/s | 5.62 GB/s | 1.59 / 2.68 µs | 2.48 / 2.77 GB/s, 13.5 / 17.8 µs | 20/20 |

How to read it:

- **Every run:** the stock [`nvidia-drm`](../glossary.md#kernel-module-nvidia-drm), the part of NVIDIA's driver that
  VRAMShare changes, refuses the import (`no common memory type`). The changed one allows it, and the
  [kernel log](../glossary.md#kernel-log) has no line from the driver (apart from the expected refusal of a buffer
  larger than a card's window).
- **Both ways at once** is the same 5.6 GB/s for every pair on this board: its x4 chipset slot is the ceiling.
- **The 4-byte copy**, the time one small copy takes, varies between runs and buffer sizes (1.5-3.2 µs); through
  system RAM it takes 13.5-21.5 µs.
- **On the RTX 2060 + RTX 3060** one-way copies were timed with the receiving card kept busy
  ([why](../dmabuf-615.md#d3-test-each-card-writes-and-reads-the-others-memory)).
- **The memory window** limits what a card can share: a 256 MB window (GTX 1070 Ti; RTX 2060 before
  [machine-setup.md step 3](../machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)) shares buffers up
  to 224 MiB.
- **Software:** Ubuntu 26.04.1, kernel 7.0.0-44, Ubuntu's driver packages (DKMS), `iommu=pt`, B550 board with a
  Ryzen 9 3900X; the two V100s on Ubuntu 24.04.5, kernel 7.0.0-43, ASUS TUF GAMING B450-PLUS II with a Ryzen 7 5700X.

The GTX 750 Ti + RTX 3090, the three-card set and the three RTX 3090s are not in this table. Their numbers are in
their reports below.

## Moved from this page

Each report on this page is now a file of its own in [reports](../../reports/README.md), named after the hardware it ran on. Old links land on its row here.

| Report | Now in |
|---|---|
| <a id="tesla-v100-pairs-on-driver-580"></a><a id="v5-results"></a><a id="tesla-v100--rtx-3090-the-tesla-v100-in-a-chipset-slot-works"></a><a id="test-rigs"></a><a id="tesla-v100--rtx-3090-against-cuda-p2p"></a>Tesla V100 + RTX 3090, the Tesla V100 in a chipset slot (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md) |
| <a id="two-tesla-v100s-one-in-a-pcie-20-x4-chipset-slot-works"></a>Two Tesla V100s, one in a PCIe 2.0 x4 chipset slot (works) | [ryzen7-5700x_asus-tuf-gaming-b450-plus-ii_tesla-v100-32gb_tesla-v100-32gb-chipset](../../reports/ryzen7-5700x_asus-tuf-gaming-b450-plus-ii_tesla-v100-32gb_tesla-v100-32gb-chipset.md) |
| <a id="v100--rtx-2060-volta--turing"></a><a id="tesla-v100--rtx-2060-the-rtx-2060s-window-enlarged-to-8-gb-works"></a>Tesla V100 + RTX 2060, the RTX 2060's window enlarged to 8 GB (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx2060_tesla-v100-32gb-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx2060_tesla-v100-32gb-chipset.md) |
| <a id="v100--gtx-1070-ti-volta--pascal"></a><a id="tesla-v100--gtx-1070-ti-a-fixed-256-mb-window-works-with-limits"></a>Tesla V100 + GTX 1070 Ti, a fixed 256 MB window (works with limits) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti_tesla-v100-32gb-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti_tesla-v100-32gb-chipset.md) |
| <a id="gtx-750-ti--rtx-3090-maxwell--ampere-no-v100"></a><a id="gtx-750-ti--rtx-3090-the-oldest-generation-the-driver-runs-works-with-limits"></a>GTX 750 Ti + RTX 3090, the oldest generation the driver runs (works with limits) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_gtx750ti-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_gtx750ti-chipset.md) |
| <a id="v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine"></a><a id="tesla-v100--gtx-1650-super--rtx-3090-three-cards-in-one-machine-works-with-limits"></a>Tesla V100 + GTX 1650 SUPER + RTX 3090, three cards in one machine (works with limits) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md) |
| <a id="rtx-2060--rtx-3060-on-driver-615"></a><a id="rtx-2060--rtx-3060-on-driver-615-the-rtx-2060-in-a-chipset-slot-works"></a><a id="test-rig"></a><a id="copies-on-driver-615"></a>RTX 2060 + RTX 3060 on driver 615, the RTX 2060 in a chipset slot (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset.md) |
| <a id="d5-three-rtx-3090s"></a><a id="three-rtx-3090s-one-behind-the-chipset-works"></a>Three RTX 3090s, one behind the chipset (works) | [ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md) |
| <a id="the-steps-run-again-on-three-rtx-3090s"></a><a id="three-rtx-3090s-with-256-mb-windows-the-setup-steps-run-again-works"></a>Three RTX 3090s with 256 MB windows, the setup steps run again (works) | [ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md) |
