# Two RTX 3060s behind the chipset of a Gigabyte X570 UD (works)

**In short:** two RTX 3060s, both in slots behind the board's AMD X570 chipset, shared memory both ways with every word
right. On an AMD B550 the same kind of pair got nothing through ([my test](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md)),
so it depends on the chipset: an X570 carries traffic between two of its own slots. Copies into the other card ran at
6.45 GB/s, as fast as CUDA P2P on the same pair; reads across the chipset ran at about 2 GB/s. Through the NCCL
fork, llama.cpp across the pair read prompts 14 % faster and generated 10 % faster than NVIDIA's NCCL through system
RAM: as fast as the fork over CUDA P2P on the same pair ([below](#llamacpp-and-vllm-through-the-nccl-fork)).

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 5 3600 |
| Board | Gigabyte X570 UD (AMD X570) |
| Cards | 2x RTX 3060 12 GB (GA104), both behind the X570 chipset, each at PCIe 4.0 x4, 16 GiB memory window each. A third RTX 3060 (GA104) on the CPU's lanes sat idle, not part of the run |
| Switches, splitters, cables | none |
| Software | Gentoo Linux, kernel 7.3.8; the CUDA P2P guide's patched driver 620.73.04 (the fork at `cfcccdc`) with VRAMShare's `peer-vidmem-dmabuf-615.diff` applied to a copy of its source, only `nvidia-drm.ko` loaded for the test with `peer_vidmem_dmabuf=1`; IOMMU in passthrough mode; no chip shim, no ACS changes |
| Who, when | [EmilienIT](https://github.com/EmilienIT), [geforce-dynbar1-p2p#3](https://github.com/Cinderella-Man/geforce-dynbar1-p2p/issues/3#issuecomment-7807198099), 2026-12-17; llama.cpp and vLLM [2026-12-17](https://github.com/Cinderella-Man/geforce-dynbar1-p2p/issues/3#issuecomment-7817054173) and [2026-12-18](https://github.com/Cinderella-Man/geforce-dynbar1-p2p/issues/3#issuecomment-7840312112); not reproduced here |

**Result:** the copy test ([guide step 8](../docs/guide.md#8-copy-between-the-two-cards)), 64 MiB, once in each
order:

| | GPU 1 into GPU 0's memory | GPU 0 into GPU 1's memory |
|---|---|---|
| Copy into the other card | 6.45 GB/s, 0 wrong words | 6.45 GB/s, 0 wrong words |
| Read from the other card | 2.00 GB/s, 0 wrong words | 2.01 GB/s, 0 wrong words |
| A 4-byte copy | 1.43 µs | 1.43 µs |

Both ended `ALL OK`, with `nvidia_drm` as the exporter. The 15 PCIe error (AER) counters of the three cards and the two
chipset bridges stayed at zero, and the kernel log had no `Xid` or PCIe bus error. On the same pair, CUDA P2P passed
its integrity test at 6.45 GB/s each way ([the CUDA P2P guide's report](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen5-3600_gigabyte-x570-ud_rtx3060-ga104_rtx3060-ga106-chipset_rtx3060-ga104-chipset.md)).
Reads across the chipset are a third as fast as writes: the NCCL fork writes on a pair with a chipset card, so its
sums use the fast direction.

**On the way:**

- On this machine without a desktop, Vulkan found all three cards but not the dma-buf extension
  (`VK_EXT_external_memory_dma_buf`), and `vkCreateDevice` returned `-7`, until libdrm (`libdrm.so.2`) was there for the
  test ([troubleshooting](../docs/troubleshooting.md#vkcreatedevice-returns--7-the-dma-buf-extension-is-missing-on-a-machine-without-a-desktop)).
- With the stock `nvidia-drm`, both orders stopped at `no common memory type`, as expected.
- Run as a normal user, the test cannot read the kernel's list of dma-bufs and prints `dma-buf exporter: ... not
  readable`; the reporter checked the exporter in the kernel separately.

**Not tested:** PyTorch on this pair through the NCCL fork; the fork's own pair check on two real chipset cards,
which so far ran only with a simulated failure (the llama.cpp runs below set the route by hand).

<a id="llamacpp-and-vllm-through-the-nccl-fork"></a>
## llama.cpp through the NCCL fork, and vLLM on all three cards (2026-12-17 and 12-18)

**In short:** on this pair, memory sharing through the NCCL fork read prompts 14 % faster and generated 10 % faster
than NVIDIA's NCCL through system RAM, and used 3.5 % less GPU energy per generated token. That is as fast as the fork
over CUDA P2P on the same pair. The 6-7 % the fork generates faster than NVIDIA's NCCL over CUDA P2P comes from the
fork's own sums, not from the route. So where two cards like these have CUDA P2P, the fork as it comes is enough: it
keeps P2P by itself. Where they do not, memory sharing gives the same speed.

The reader ran llama.cpp (the llama.cpp-vramshare build at `3d64e2f`) with Qwen3.6-35B-A3B Q4_K_M split across the
two chipset cards in tensor split, at a 170 W power limit per card, ten repetitions per row after a warm-up:
`llama-bench -ngl 99 -sm tensor -ts 1/1 -fa on -b 2048 -ub 512 -t 6 -p 2048 -n 128 -r 10 -o jsonl --progress -v`.
The CUDA P2P guide's patched driver gave CUDA P2P between the two cards
([its report](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen5-3600_gigabyte-x570-ud_rtx3060-ga104_2x-rtx3060-ga104-chipset.md)). The first three rows are one session. The last two are a later one, after a reboot, with
NVIDIA's NCCL over CUDA P2P measured again.

| NCCL 2.32.7 | Route between the cards, from NCCL's log | Prompts, 2,048 tokens (tokens/s) | Generation, 128 tokens (tokens/s) | GPU energy per 1,000 generated tokens |
|---|---|---:|---:|---:|
| NVIDIA's, `NCCL_P2P_DISABLE=1` | system RAM | 2,137.39 | 101.25 | 0.660 Wh |
| NVIDIA's | CUDA P2P | 2,442.61 | 104.99 | 0.646 Wh |
| **the fork `.7`, memory sharing (settings below)** | **VRAMShare** | **2,441.70** | **111.70** | **0.637 Wh** |
| *later session:* NVIDIA's | CUDA P2P | 2,444.48 | 104.65 | 0.629 Wh |
| the fork `.7`, nothing set | CUDA P2P, chosen by the fork | 2,459.57 | 111.81 | 0.601 Wh |

- **Memory sharing against system RAM:** prompts +14.2 %, generation +10.3 %, GPU energy per generated token -3.5 %.
- **Against NVIDIA's NCCL over CUDA P2P:** prompts level, generation +6.4 %. The slowest memory-sharing repetition
  beat the fastest CUDA P2P one.
- **The fork with nothing set** chose CUDA P2P on this pair and generated 111.81 tokens/s, within 0.1 % of memory
  sharing and 6.8 % above NVIDIA's NCCL over CUDA P2P in the same session. It set up 8 channels between the two
  cards, NVIDIA's NCCL 2. The gain is the fork's kernels for small all-reduces
  ([faster over CUDA P2P](../docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)), the only kind
  generation sends. Its three greedy answers matched the earlier token IDs and FP32 logits bit for bit.
- **Memory sharing as run:** VRAMShare's `nvidia-drm` loaded for the run with `peer_vidmem_dmabuf=1`, and
  `NCCL_P2P_DISABLE=1 NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_OVER_P2P=1 NCCL_VRAMSHARE_DIRECT=1
  NCCL_VRAMSHARE_SPLIT_BYTES=4194304 NCCL_VRAMSHARE_AUTO_PULL=0 NCCL_VRAMSHARE_ORDER=readback`. The fork with
  nothing set ran with the stock `nvidia-drm`.
- **Checks:** the reader checked each process's NCCL library and NCCL's connection log on every row. Energy covers
  the two cards during the measured repetitions only. One launch per row, in table order; in the later session the
  fork ran first, on cooler cards.

**vLLM on all three cards**, the CPU-slot RTX 3060 (GA104) included, in the reader's own experimental build of
HyperQwen: Qwen4-35B-A3B with tensor and expert parallel over three cards, MTP drafting of 1-3 tokens, all-reduces
through PyNCCL. Both runs used 94 % of each card's memory and the same KV cache. NCCL's log showed the ring
0 -> 1 -> 2 -> 0 over CUDA P2P with NVIDIA's NCCL, and over VRAMShare with the fork (16 MiB split). One batch per row,
8, 18 and 26 requests of 512 tokens each:

| Requests at once | NVIDIA's NCCL over CUDA P2P (tokens/s) | the fork, memory sharing (tokens/s) |
|---|---:|---:|
| 1 | 185.6 | 208.3 |
| 4 | 393.5 | 472.1 |
| 8 | 557.5 | 635.6 |
| all 26,624 tokens over the total time | 383.8 | **442.8 (+15.4 %)** |

- The whole run took 60.13 s instead of 69.37, and the cards used 5.999 Wh instead of 6.459.
- A different stack of the reader's, with its own CUDA IPC path for the sums, reached 479.1 tokens/s at 96 % of the
  cards' memory.
- The fork with nothing set was not run here, so how much of the 15 % the fork gives over CUDA P2P alone is not
  measured. These three-card runs did not check that both routes gave the same numbers.

**Not tested:** generation deep into a long chat (it was measured from an empty context); a chat through
llama-server; the kernel log during the llama.cpp and vLLM runs.
