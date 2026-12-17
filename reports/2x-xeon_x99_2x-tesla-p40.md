# Two Tesla P40s on the two CPU sockets of an X99 board (works with limits)

**In short:** VRAMShare works between two cards on different CPUs of a dual-socket X99, and every result is right. But
it is much slower there than NCCL through system RAM: llama.cpp read prompts at less than a third of the speed. These
older Intel server CPUs pass data between a card on one CPU and a card on the other very slowly, so the fork now keeps
such a pair on system RAM by itself.

| | |
|---|---|
| Result | works with limits |
| CPU | two Xeon E5 v3 / v4 (model not given) |
| Board | a dual-socket X99 board (model not given) |
| Cards | two Tesla P40 24 GB, each in a CPU-wired PCIe 3.0 x16 slot of a different CPU |
| Switches, splitters, cables | none |
| Software | driver 580.178.04 (NVIDIA's closed modules), Ubuntu 26.04, kernel 7.0; VRAMShare's `nvidia-drm` loaded by hand; the NCCL fork |
| Who, when | an outside report, [issue 2](https://github.com/Cinderella-Man/vramshare/issues/2), 2026-12-03 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

## Two Tesla P40s on two CPU sockets of an X99 server (works, slower than system RAM)

**In short:** VRAMShare works between two cards on different CPUs of a dual-socket X99, and every result is right. But
it is much slower there than NCCL through [system RAM](../docs/glossary.md#system-ram): llama.cpp read prompts at less than a
third of the speed. These older Intel server CPUs pass data between a card on one CPU and a card on the other very
slowly, so the fork now keeps such a pair on system RAM by itself
([troubleshooting](../docs/troubleshooting.md#two-cards-on-two-cpu-sockets-slower-than-system-ram)).

| | |
|---|---|
| Cards | two Tesla P40 24 GB, each in a CPU-wired PCIe 3.0 x16 slot of a different CPU |
| Board | a dual-socket X99 board, two Xeon E5 v3 / v4 |
| Software | driver 580.178.04 (NVIDIA's closed modules), Ubuntu 26.04, kernel 7.0; VRAMShare's `nvidia-drm` loaded by hand, the stock one put back afterwards; the NCCL fork |
| Who, when | an outside report, [issue 2](https://github.com/Cinderella-Man/vramshare/issues/2), 2026-12-03 |

**Result** (two runs per setup):

| | stock NCCL (through system RAM) | the NCCL fork (VRAMShare) | |
|---|---|---|---|
| copy between the cards, 64 MiB | 11.4 GB/s | 0.30 GB/s written into the other card, 0.95 GB/s read from it | 12-38 times slower |
| copy of 4 bytes | 6.9-7.4 µs | 0.73-0.78 µs | 9 times faster |
| NCCL all-reduce, average bus bandwidth | 1.84 GB/s (4.4 at 256 MiB) | 0.19 GB/s in direct mode, 0.47 with the copy engine only (0.30 at 256 MiB) | 4-10 times slower |
| llama.cpp, Qwen3 8B Q4_K_M, `-sm tensor`, prompt of 2,048 tokens | 1,320 tokens/s | 384 tokens/s | **-71 %** |
| the same, generation of 128 tokens | 71.0 tokens/s | 46.8 tokens/s | **-34 %** |

Every copy and every all-reduce was checked, and the perplexity was identical (9.3823, every chunk). The dma-buf
import worked both ways, and a stale-buffer soak passed. No machine-check error, no Xid.

**Why:** CUDA P2P forced across four Xeon E7 v4 CPUs of an HP DL580, with the P2P guide's patched driver, measured the
same: 0.24 GB/s writing into the other card, 1.3 GB/s reading. NVIDIA's own driver refuses CUDA P2P between cards
under two different CPUs of these generations (`TNS` in `nvidia-smi topo -p2p r`). The fork's pair check now refuses
such a pair with the same test and names both cards' root ports in its log (release `.4`).
`NCCL_VRAMSHARE_CROSS_SOCKET=1` takes the pair anyway.

**On the way:** nothing failed; the slowness is the finding.

**Not tested:** both cards on the same CPU of this board (where VRAMShare should help, as on one-CPU boards), the
fork's refusal on a real two-socket machine (it was checked on a made-up two-socket layout around three RTX 3090s),
newer Xeons (Xeon Scalable, linked by UPI) and two-socket AMD EPYC boards.
