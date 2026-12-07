# An NVIDIA card and an AMD card: memory sharing, and AMD video memory as storage

- **What you find here:** every number behind [docs/amd.md](../amd.md), with the machine, the slots and the date.
- **In short:** an RTX 3080 and a Radeon RX 470 read and write each other's video memory directly, every word checked.
  As storage, the RX 470's memory served the RTX 3080's random reads as fast as system RAM and 12 to 56 times faster
  than an NVMe SSD for rows of 64 to 256 bytes. The AMD card has to sit on CPU lanes, in a slot that is not split.
- **Who it is for:** you own an NVIDIA card and an AMD card and want to know what to expect, or you want the number
  behind a claim.

<a id="radeon-rx-470--rtx-3080-12-gb"></a>
## Radeon RX 470 + RTX 3080 12 GB, AMD B550 board (works with limits)

**In short:** both cards reach each other's video memory, with nothing copied through system RAM. The RTX 3080 reads
the RX 470's memory as fast as system RAM once the RX 470 sits on CPU lanes. Behind the chipset it reads it five times
more slowly. On a split CPU slot the RX 470 did not start at all.

| | |
|---|---|
| Cards | NVIDIA GeForce RTX 3080 12 GB (BAR1 window 256 MB, Resizable BAR off); Sapphire Radeon RX 470 4 GB (Polaris; `amdgpu` gives it a 4 GB window, all of its video memory) |
| Board | MSI MPG B550 GAMING PLUS, Ryzen 9 3900X, 8 GB RAM; NVMe SSD Samsung PM9A1 class (PCIe 4.0 x4, CPU lanes). Two slot layouts, below |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44 (`CONFIG_PCI_P2PDMA=y`, `CONFIG_DMABUF_MOVE_NOTIFY=y`), `iommu=pt`; NVIDIA 580.178.04 closed, with NVIDIA's own `nvidia-drm` and with VRAMShare's; Mesa 26.0.8 (RADV) for the AMD card; `amdgpu_nv_peer` ([tools/amd](../../tools/amd)); CUDA 13.5 |
| Who, when | our test rig, 2026-12-07 |

| Layout | Radeon RX 470 | RTX 3080 |
|---|---|---|
| A | chipset slot (PCI_E3, PCIe 3.0 x4) | CPU slot through a splitter (PCIe 3.0 x4) |
| B | CPU slot (PCI_E1, PCIe 3.0 x16, BIOS lane setting "Auto") | chipset slot (PCI_E3, PCIe 3.0 x4) |

**Result.** Every copy and every gathered row checked word by word: all correct.

Storage, layout B: the RTX 3080's CUDA kernel gathers random rows from a 1 GiB table (256 MiB of rows per pass, three
passes timed; 4096 rows compared word by word), two runs, within 1 %. One thread chasing pointers gives the time of a
single read. The SSD: random 4 KiB reads (`O_DIRECT`, no page cache) from an 8 GiB file, 10 s each, with 1, 32 and
128 reads in flight. Tools: `xv_lookup.cu`, `xv_ssd.c` in [tools/amd](../../tools/amd).

| Row size | RTX 3080's own VRAM | **RX 470's VRAM** | system RAM | NVMe SSD, 32 in flight | NVMe SSD, 128 in flight |
|---|---|---|---|---|---|
| 64 B | 2,810-5,630 M rows/s | **29.8 M** (1.90 GB/s) | 29.8 M (1.90 GB/s) | 0.53 M | 0.93 M |
| 256 B | 3,234-3,237 M | **11.3-11.4 M** (2.89-2.91 GB/s) | 11.1-11.2 M (2.85-2.87 GB/s) | 0.53 M | 0.93 M |
| 1 KiB | 806-808 M | **2.81-2.82 M** (2.88-2.89 GB/s) | 2.78-2.79 M | 0.53 M | 0.93 M |
| 4 KiB | 205-206 M | **0.70 M** (2.87-2.88 GB/s) | 0.70 M (2.87-2.88 GB/s) | 0.53 M (2.16 GB/s) | 0.93 M (3.79 GB/s) |
| one read alone | 0.45 µs | **2.86-2.87 µs** | 2.12 µs | 43 µs (1 in flight); 60 / 138 µs under load | |

The same in layout A, with the RX 470 behind the chipset:

| Row size | RX 470's VRAM | system RAM (RTX 3080 on CPU lanes here) |
|---|---|---|
| 64 B | 8.7-9.8 M rows/s (0.56-0.63 GB/s) | 45.8 M (2.93 GB/s) |
| 256 B | 1.95-2.34 M (0.50-0.60 GB/s) | 13.1 M (3.36 GB/s) |
| 1 KiB | 0.49-0.56 M (0.50-0.57 GB/s) | 3.28 M (3.36 GB/s) |
| 4 KiB | 0.13 M (0.53-0.55 GB/s) | 0.82 M (3.36 GB/s) |
| one read alone | 4.4-4.7 µs | 1.5 µs |

Copies with `xv_dmabuf.cpp` (Vulkan on both cards, 64 MiB unless noted). "Through system RAM": both cards share one
buffer in system RAM, the sender copies in and the receiver copies out. "Overlapped" is the slower of the two hops,
the best a pipelined program could do.

| Who copies, into whose memory | What it needs | Layout A | Layout B |
|---|---|---|---|
| RX 470 into the RTX 3080's VRAM / reading it | VRAMShare's `nvidia-drm` | 1.07-1.78 / 1.46-1.88 GB/s (16 runs, 5 of 192 MiB) | not measured |
| RTX 3080 into the RX 470's VRAM / reading it | `amdgpu_nv_peer` | 2.75-2.92 / 0.47-0.93 GB/s (19 runs, 10 of 1 GiB) | **3.27-3.28 / 2.89-2.90 GB/s** |
| 4-byte copy | | 1.3-1.6 µs (RTX 3080 writing), 3.2-5.2 µs (RX 470 writing) | 2.29 µs (RTX 3080 writing) |
| Through system RAM, RTX 3080 → RX 470, one hop after the other / overlapped | | 1.18-1.19 / 1.84-1.86 GB/s | 2.54 / 3.28 GB/s |
| Through system RAM, RX 470 → RTX 3080 | | 1.10-1.13 / 1.63-1.70 GB/s | 2.11 / 2.88 GB/s |

Layout B again with the published tools, the RX 470's power saving at its default (`auto`): with `amdgpu_nv_peer`
the RX 470's memory gave 28.6 M 64-byte rows a second (1.83 GB/s), 2.49-2.51 GB/s for rows of 256 B to 4 KiB, and
4.85 µs for a single read, against system RAM's 29.7 M, 2.85-2.86 GB/s and 2.12 µs: about 13 % slower, a single
read 2.3 times longer, still 9 times quicker than the SSD's. Without the module the table lands in system RAM
(`amdgpu_gem_info` says `GTT`), and the "AMD" rows show exactly the system RAM numbers.

A CUDA pointer into the RX 470's memory (layout A, NVIDIA's own `nvidia-drm` and `amdgpu_nv_peer`): CUDA kernels store
at 2.76-2.80 GB/s, `cudaMemcpy` at 2.75-2.76 GB/s, kernels load at 0.49-0.51 GB/s, a one-word store kernel takes
2.38 µs. Checked by the AMD card (stores) and by CUDA (loads).

What the numbers say:

- In layout B the AMD card's memory and system RAM give the same rows per second at every size. Both cross the RTX
  3080's x4 chipset link, which is the limit. A single read takes 0.75 µs longer than from RAM.
- Against the SSD: 32-56x the rows per second at 64 B, 12-21x at 256 B, 3-5x at 1 KiB, about even at 4 KiB. A single
  read is 15 times faster.
- Reads aimed at a card behind the chipset come back at about 0.55 GB/s whatever their size (layout A). Writes into
  that card, and reads made by it, run at full speed. So the AMD card goes on CPU lanes; the NVIDIA card can sit
  behind the chipset.
- In layout A the RX 470's chipset slot capped its copies near 1.8 GB/s. On CPU lanes (layout B) it copies to and from
  system RAM at 7.9 and 11.3 GB/s.
- The direct route beats the plain route through system RAM by 1.3-2.5x, and equals a perfectly overlapped one or beats
  it by 1.6x (layout A, the RTX 3080 writing).
- After every run nothing was left behind: no shared buffer, no locked memory, the AMD card's VRAM use back to
  5 MiB. No kernel warning, no Xid.

**On the way:**

- **The RX 470 did not start on a split CPU slot.** On the board's x16 slot divided four ways (BIOS x4x4x4x4 at Gen3,
  for a passive splitter card), it fell off the bus as `amdgpu` started it on the first boot (`ring gfx test failed
  (-110)`, then the card's configuration reading all ones). Later boots, on two other ports of the splitter and straight
  in the slot without the splitter, stopped earlier: `broken device, retraining non-functional downstream link`. With
  the BIOS lane setting at "Auto" it started at x16 in the same slot. NVIDIA cards worked on the split slot
  ([troubleshooting](../troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)).
- **Without `amdgpu_nv_peer` the RTX 3080's import works but lands in system RAM**, with no message: `amdgpu` moves the
  buffer out of video memory, the copies run at system-RAM speed, and the AMD card's own speed on the buffer drops from
  60-190 GB/s to 1.0-1.5 GB/s
  ([troubleshooting](../troubleshooting.md#the-nvidia-cards-copies-into-an-amd-cards-memory-run-at-system-ram-speed)).
- **With NVIDIA's own `nvidia-drm`, the AMD card cannot use the RTX 3080's memory.** The import is accepted, then the
  first copy fails with `Not enough memory for command submission` and a lost Vulkan device
  ([troubleshooting](../troubleshooting.md#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission)).
- **Slow reads from a card behind the chipset**: layout A
  ([troubleshooting](../troubleshooting.md#reading-an-amd-card-behind-the-chipset-about-05-gbs)).
- **An idle RX 470 slows itself and its slot down** to save power: the first copies after a pause ran at 1.07 instead
  of about 1.5 GB/s, and the lookups at the default setting are in the paragraph above. The other numbers are with the
  card kept at full speed (`power/control` = `on`, `power_dpm_force_performance_level` = `high`), both set back to
  `auto` afterwards.

An NVIDIA-side alternative to `amdgpu_nv_peer` was also tested: NVIDIA's open kernel modules with a changed
`nvidia-drm` that asks `amdgpu` for video memory itself. It worked as well, with the RTX 3080 writing at 2.84-2.92 GB/s
in layout A. It is not in this repository.

**Not tested:**

- A program that keeps a table in the AMD card's memory: only the test programs ran.
- Both cards on CPU lanes at once, and the RTX 3080 at x16.
- The RX 470 copying from the RTX 3080's memory in layout B.
- Another AMD card, another board, NVIDIA driver 595 or 615, runs longer than a few minutes (the longest series: five
  runs of 1 GiB and five of 192 MiB).
- A Tesla V100, Pascal or Maxwell card with an AMD card. Nothing in `amdgpu_nv_peer` depends on the NVIDIA card.
