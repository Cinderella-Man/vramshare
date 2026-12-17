# RTX 4090 + RTX 3060 on an MSI B650 GAMING PLUS WIFI, the RTX 3060 behind the chipset (works with limits)

**In short:** VRAMShare works between an RTX 4090 and an RTX 3060, and every result was right. But on this AM5 board the
card-to-card route was slower than NCCL through system RAM: llama.cpp read prompts 19 % more slowly. Writing into the
card behind the chipset runs at a third of the other direction's speed. With `NCCL_VRAMSHARE_SPLIT_BYTES=auto` the fork
measured that at the start and kept every call on system RAM.

| | |
|---|---|
| Result | works with limits |
| CPU | AMD Ryzen 5 7600, one socket |
| Board | MSI B650 GAMING PLUS WIFI (AMD B650 chipset) |
| Cards | RTX 4090 24 GB (Ada) in a CPU slot, PCIe 4.0 x16, BAR1 32 GiB; RTX 3060 12 GB (Ampere) in a chipset slot, PCIe 4.0 x4, BAR1 16 GiB |
| Switches, splitters, cables | none |
| Software | NVIDIA's driver 590.48.01 (closed modules), Ubuntu 24.04, kernel 6.8, the IOMMU translating; VRAMShare at `e7b2570`, its `nvidia-drm` loaded by hand; the NCCL fork |
| Who, when | an outside report, [issue 5](https://github.com/Cinderella-Man/vramshare/issues/5), 2026-12-14 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

## RTX 4090 + RTX 3060 behind the chipset of a B650 board (works, slower than system RAM)

**In short:** VRAMShare works between an RTX 4090 and an RTX 3060, and every result was right. But on this AM5 board
the card-to-card route was slower than NCCL through [system RAM](../docs/glossary.md#system-ram): llama.cpp read prompts
19 % more slowly. Writing into the card behind the chipset runs at a third of the other direction's speed. With
`NCCL_VRAMSHARE_SPLIT_BYTES=auto` the fork measured that at the start and kept every call on system RAM, at full speed
([troubleshooting](../docs/troubleshooting.md#a-card-behind-an-am5-chipset-slower-than-system-ram)).

| | |
|---|---|
| Cards | RTX 4090 24 GB (Ada) in a CPU slot, PCIe 4.0 x16, BAR1 32 GiB; RTX 3060 12 GB (Ampere) behind the chipset, PCIe 4.0 x4, BAR1 16 GiB |
| Board | MSI B650 GAMING PLUS WIFI, Ryzen 5 7600 (AMD AM5); the IOMMU translating (not in passthrough) |
| Software | NVIDIA's driver 590.48.01 (closed modules), Ubuntu 24.04, kernel 6.8; VRAMShare at `e7b2570`, its `nvidia-drm` loaded by hand and the stock one put back after each session; the NCCL fork, release `.5`; llama.cpp `0528f5a21` with NCCL, from Cinderella-Man/patches |
| Who, when | an outside report, [issue 5](https://github.com/Cinderella-Man/vramshare/issues/5), 2026-12-14 |

**Result:**

llama.cpp, Qwen3.8 27B Q8_0, `-sm tensor -ts 3/1`, the same 1,971-token prompt and 127 generated tokens each run, in
the order system RAM, card to card, card to card, system RAM, `auto`:

| Route | Prompt, tokens/s | Generation, tokens/s |
|---|---|---|
| system RAM (`NCCL_VRAMSHARE_TRANSPORT=0`), two runs | 1,241 and 1,242 | 36.87 and 36.87 |
| card to card (`NCCL_VRAMSHARE_TRANSPORT=1`, `NCCL_VRAMSHARE_SPLIT_BYTES=4194304`), two runs | 997 and 1,008: **-19 %** | 36.82 and 36.82 |
| `NCCL_VRAMSHARE_SPLIT_BYTES=auto` | 1,239 | 36.85 |

All five texts were byte-identical. NCCL all-reduce, 32-bit floats, two cards in one process, median time per call:

| Size | system RAM | card to card | `auto` |
|---|---|---|---|
| 4 MiB | 1.085 ms | 1.969 ms | 1.086 ms |
| 8 MiB | 2.139 ms | 3.878 ms | 2.137 ms |
| 16 MiB | 4.243 ms | 7.699 ms | 4.242 ms |
| 20 MiB | 5.300 ms | 9.608 ms | 5.294 ms |
| 40 MiB | 10.551 ms | 19.212 ms | 10.551 ms |

- Every all-reduce result was checked, and the back-to-back test found 0 wrong elements on both routes (32-bit and
  bf16 floats, 64 KiB to 16 MiB, 300 calls per size).
- The copy test (`p2p_dmabuf`, 64 MiB): 0 wrong words both ways. The RTX 3060 wrote into the RTX 4090 at 6.60 GB/s,
  the RTX 4090 into the RTX 3060 at 2.32 GB/s. It passed with the IOMMU translating too.
- `auto`'s choice in the log: `8 MiB 2138.5 us on the small lane, 3879.8 us on the copy engines; 32 MiB 8316.9 /
  13827.3 us (averages over the ranks): cut none`.
- The reporter's profile: the prompt's main all-reduce was 19.25 MiB of bf16 per card, its kernel 5.2 ms through system
  RAM against 7.7 ms card to card. A copy's start took 5-7 µs; until its fence was seen took 0.53 ms towards the RTX
  4090 and 3.4 ms towards the RTX 3060. `NCCL_VRAMSHARE_BATCH=4` changed nothing.

**Why:** with two cards, every all-reduce sends the whole buffer each way, so the slow direction sets the pace: 2.3 GB/s
into the card behind the chipset. System RAM does not take that path. An RTX 3090 Ti + RTX 3090 on an X870 board, the
same AMD chipset generation, showed the same split with CUDA P2P and the IOMMU in passthrough: 2.24 against 6.42 GB/s
([its report](https://github.com/noon-at-cgn/geforce-dynbar1-p2p/issues/10)). So it comes from the chipset, not from driver 590, the IOMMU or VRAMShare. On my X570 board an
RTX 3090 behind the chipset was faster card to card than through system RAM (a 256 MiB all-reduce at 6.2 against 4.0
GB/s).

**On the way:** the stock `nvidia-drm` failed the import check, as it should. Nothing else.

**Not tested:** the IOMMU in passthrough, direct mode, the CUDA layer, vLLM, other drivers, and the RTX 3060 fetching
the RTX 4090's data itself (`NCCL_VRAMSHARE_NOREAD` naming the RTX 3060) instead of the RTX 4090 writing into it.
