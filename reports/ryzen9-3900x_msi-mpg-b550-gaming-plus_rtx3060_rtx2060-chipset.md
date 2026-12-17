# RTX 2060 + RTX 3060, the RTX 2060 in the chipset slot (works)

**In short:** an RTX 2060 and an RTX 3060 (Turing and Ampere) copy into each other at 2.93-2.97 / 3.18-3.28 GB/s with
VRAMShare, against 2.47-2.48 / 2.77-2.79 GB/s through system RAM, on NVIDIA's stock drivers 580, 595 and 615 alike,
every word checked. In llama.cpp's Vulkan backend the shared all-reduce gave identical answers and no speed gain (within
1-4 %); tensor parallel itself generated about 40 % faster than layer split.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 3900X, one socket |
| Board | MSI MPG B550 GAMING PLUS (AMD B550 chipset) |
| Cards | RTX 3060 12 GB (GA106) in the CPU slot (PCIe 4.0 x16), 16 GB window (Resizable BAR); RTX 2060 6 GB (TU104) in the chipset slot (PCIe 3.0 x4), window enlarged to 8 GB |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44; Ubuntu's `nvidia-driver-580-open`, `-595-open` and `-615-open` with VRAMShare's change; llama.cpp's Vulkan backend |
| Who, when | my test rig, 2026-11-25 |

**Result:** two runs below: copies on driver 615 (and every driver in [one
table](../docs/results/copies.md#every-driver-one-table)), and llama.cpp on each driver. What happened that day, in
order: [test-rig-log.md](../docs/results/test-rig-log.md).

**On the way:** a copy into the RTX 2060 while it is idle is slower, 1.08 GB/s: its link drops to `Gen1 x4` (below).

**Not tested:** why the gain does not show on this pair
([benchmarks/llama](../benchmarks/llama/README.md#short-answer)).

**The same machine with CUDA P2P:** the P2P guide's report of these cards, [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx2060-chipset.md), for background.

The runs, as they were first written up:

<a id="rtx-2060--rtx-3060-on-driver-615"></a>
## RTX 2060 + RTX 3060 on driver 615, the RTX 2060 in a chipset slot (works)

**In short:** an RTX 2060 and an RTX 3060 copy into each other at 2.93 / 3.28 GB/s, against 2.48 / 2.77 GB/s through
system RAM, on NVIDIA's [stock driver](../docs/glossary.md#stock-driver-patched-driver), the driver as NVIDIA and Ubuntu
ship it. A copy into the RTX 2060 while that card is idle is slower, 1.08 GB/s: its link drops to `Gen1 x4`.

<a id="test-rig"></a>
The machine, my test rig, 2026-11-24:

| | |
|---|---|
| Board, CPU | B550 board, Ryzen 9 3900X |
| GPU in the CPU slot | RTX 3060, PCIe 4.0 x16, 16 GB window (Resizable BAR) |
| GPU in the chipset slot | RTX 2060, PCIe 3.0 x4, 8 GB window ([machine-setup.md step 3](../docs/machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)) |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44, `nvidia-driver-615-open` 615.71.09 (Ubuntu's packages, DKMS), `iommu=pt`, Ubuntu's CUDA 12.4 for the baseline |

**Result:**

| RTX 2060 (chipset slot, PCIe 3.0 x4) + RTX 3060 (PCIe 4.0 x16), driver 615 | Through system RAM (CUDA's `cudaMemcpyPeer`) | **Memory sharing** |
|---|---|---|
| Copy 3060 -> 2060 / 2060 -> 3060 | 2.48 / 2.77 GB/s | **2.93 / 3.28 GB/s** |
| Both ways at once (writes) | | **5.62 GB/s** |
| A small (4-byte) copy, 3060 -> 2060 / 2060 -> 3060 | 13.5 / 17.8 µs | **1.59 / 2.68 µs** |
| Byte-exact checks | | 20 runs x 1 GiB, 0 wrong words |

The same speeds as
[route 2 of mixed-generations.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md)
(writes through the other card's memory window with the P2P guide's patched driver, 2.93 / 3.28 GB/s): the same PCIe
path, here on NVIDIA's stock driver.

<a id="copies-on-driver-615"></a>
Every measurement on driver 615, 1 GiB in each direction, every word checked:

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 3060 -> 2060, the 2060 kept busy | 2.48 GB/s | **2.93 GB/s** |
| Copy 3060 -> 2060, the 2060 idle (link `Gen1 x4`) | | 1.08 GB/s |
| Copy 2060 -> 3060 | 2.77 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 1 GiB x 20 each, four rounds) | | **5.62 GB/s** (2.89 + 2.73) |
| A 4-byte copy, 3060 -> 2060 / 2060 -> 3060 | 13.5 / 17.8 µs | **1.59 / 2.68 µs** |
| Reads of the other card's memory, 3060 reads the 2060's / 2060 reads the 3060's | | 0.56 / 1.42 GB/s |

Soak, 20 runs at 1 GiB, writes and reads, 10 in each direction: 20/20 `ALL OK`, 0 wrong words, no line from the driver
in the kernel log. Both cards ran `keep_busy` through the soak, so its speeds are not comparable and not shown.

Both ways at once gives 5.62 GB/s, the same as every V100 pair on 580: the x4 chipset slot is the ceiling.

The same pair on drivers 580 and 595, open modules, is in [the table above](../docs/results/copies.md#every-driver-one-table). The same pair
with a model split across it is in [llama-vulkan.md](#rtx-2060--rtx-3060-on-driver-615-d4).

<a id="rtx-2060--rtx-3060-on-driver-615-d4"></a>
## RTX 2060 + RTX 3060 on drivers 580, 595 and 615, no faster with memory sharing (works)

**In short:** the results are identical and the speed is the same within 1-4 %: on this pair the shared all-reduce
does not make the model faster, unlike on a Tesla V100 + RTX 3090 (+18 % on prompts). The answer is the same on every
driver. Tensor parallel itself generates 40 % faster than layer split. Other pages call this report D4.

| | |
|---|---|
| Cards | RTX 2060 6 GB in the chipset slot (PCIe 3.0 x4), RTX 3060 12 GB in the CPU slot (PCIe 4.0 x16) |
| Board | the B550 board of the test rig; the full setup is in [benchmarks/llama](../benchmarks/llama/README.md#test-setup) |
| Software | drivers 580.178.04, 595.99.02 and 615.71.09, all with the open modules; llama.cpp's Vulkan backend |
| Who, when | my test rig, 2026-11-25 |

**Result on driver 615:** `-ts 1/2` gives the 6 GB card a third of every layer. Qwen3.8-27B UD-Q3_K_XL (12.2 GiB) on
driver 615, tokens per second ([benchmarks/llama](../benchmarks/llama/README.md) has 580 and 595 too, and how to
run it):

| | Prompt, 2048 | Generation, 128 | Perplexity |
|---|---|---|---|
| Layer split | 618 | 13.5 | |
| Tensor parallel, all-reduce through system RAM | 483 | 18.9 | 6.1305 |
| Tensor parallel, all-reduce through shared video memory | 466 | 19.0 | 6.1305 |

<a id="llamacpp-on-each-driver"></a>
**Result on each driver:** Qwen3.8-27B (UD-Q3_K_XL, 12.2 GiB) split across the RTX 2060 + RTX 3060 with llama.cpp's
tensor parallel, the all-reduce through system RAM vs through shared video memory, 2026-11-25
([benchmarks/llama](../benchmarks/llama/README.md)). Tokens per second, mean of two rounds:

| Driver | Generation, system RAM / shared | Prompt 2048, system RAM / shared | Perplexity (both the same) | Driver lines in the log |
|---|---|---|---|---|
| 580.178.04, open | 19.16 / 19.37 (+1.1 %) | 475 / 467 (-1.5 %) | 6.1281 | 0 |
| 595.99.02, open | 19.19 / 19.32 (+0.7 %) | 474 / 461 (-2.8 %) | 6.1309 | 0 |
| 615.71.09, open | 18.88 / 19.01 (+0.7 %) | 483 / 466 (-3.5 %) | 6.1305 | 0 |

The same answer on every driver: identical results, no meaningful speedup on this pair. Layer split generates 13.5
tokens/s on all three.

**On the way:**

- On 615 `llama-bench` sometimes crashes at exit, inside NVIDIA's Vulkan driver
  ([benchmarks/llama](../benchmarks/llama/README.md#llama-bench-crashes-at-exit-on-driver-615)).
- All three need `RMForceStaticBar1=0` for the RTX 3060, or the [kernel log](../docs/glossary.md#kernel-log) fills with
  driver lines while the model loads
  ([troubleshooting](../docs/troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)).
  The option turns off [static BAR1](../docs/glossary.md#static-and-dynamic-bar1), the driver keeping all of a card's
  memory mapped for good.
- **On 595 the per-card form of that key (`NVreg_RegistryDwordsPerDevice`, as in
  [troubleshooting](../docs/troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space))
  never reaches the last card the driver sets up**: 595 looks each card up in its device list before adding it there.
  580 and 615 apply it to every card. On 595 give the key to all cards
  (`NVreg_RegistryDwords="RMForceStaticBar1=0"`). The 595 numbers above ran with 595's `nvidia.ko` rebuilt with 615's
  version of that lookup (three files of `kernel-open`:
  [`patches/595-per-device-registry-keys.diff`](../patches/595-per-device-registry-keys.diff)); the same run
  without it, static BAR1 still on for the RTX 3060, gave the same speeds.

**Not tested:** why the gain does not show on this pair
([benchmarks/llama](../benchmarks/llama/README.md#short-answer)).
