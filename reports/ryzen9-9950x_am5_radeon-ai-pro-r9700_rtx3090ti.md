# Radeon AI PRO R9700 + RTX 3090 Ti, a reader's RX 9000-family card (works)

**In short:** a reader's Radeon AI PRO R9700 (RDNA 4, the RX 9000 family) and RTX 3090 Ti read and write each other's
video memory at 13-14 GB/s, as fast as the RTX 3090 Ti's PCIe 4.0 x8 link carries, every word checked. As storage, the
R9700's memory served the RTX 3090 Ti's random reads as fast as system RAM. RDNA 4 needed one more hook in
`amdgpu_nv_peer`, which the reader wrote.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 9 9950X, one socket |
| Board | not named by the reader (an AM5 board) |
| Cards | AMD Radeon AI PRO R9700 32 GB (`gfx1201`), PCIe 5.0 x8 (x16 only to the switch on the card), CPU lanes; RTX 3090 Ti 24 GB, PCIe 4.0 x8, CPU lanes |
| Switches, splitters, cables | the PCIe switch on the R9700 card itself; none on the board |
| Software | Ubuntu 26.04, kernel 7.0.0-48, Secure Boot on (both modules signed with a MOK); NVIDIA 620.73.04 open (Ubuntu's packages) with VRAMShare's `nvidia-drm` change; `amdgpu_nv_peer` with the reader's RDNA 4 hook |
| Who, when | router0mail, [pull request 3](https://github.com/Cinderella-Man/vramshare/pull/3), 2026-12-11 |

**Result:** below.

**On the way:** below.

**Not tested:** below.

The runs, as they were first written up:

<a id="r9700-rtx-3090-ti"></a>
## Radeon AI PRO R9700 + RTX 3090 Ti: a reader's RX 9000-family card (works)

**In short:** a reader's Radeon AI PRO R9700 (RDNA 4, the RX 9000 family) and RTX 3090 Ti read and write each other's
video memory at 13-14 GB/s, as fast as the RTX 3090 Ti's PCIe 4.0 x8 link carries, every word checked. As storage, the
R9700's memory served the RTX 3090 Ti's random reads as fast as system RAM. RDNA 4 needed one more hook in
`amdgpu_nv_peer`, which the reader wrote: without it the AMD card's writes into the NVIDIA card arrived after the signal
that said they were there.

| | |
|---|---|
| Cards | AMD Radeon AI PRO R9700 32 GB (`gfx1201`), PCIe 5.0 x8 (x16 only to the switch on the card), CPU lanes; NVIDIA GeForce RTX 3090 Ti 24 GB, PCIe 4.0 x8, CPU lanes, its clock capped at 1,770 MHz |
| Board | Ryzen 9 9950X; the board was not named |
| Software | Ubuntu 26.04, kernel 7.0.0-48, Secure Boot on (both modules signed with a MOK); NVIDIA 620.73.04 open (Ubuntu's packages) with VRAMShare's `nvidia-drm` change applied to the installed source; ROCm 7.10 (HIP); `amdgpu_nv_peer` with the RDNA 4 hook |
| Who, when | router0mail, [pull request 3](https://github.com/Cinderella-Man/vramshare/pull/3); 2026-12-11 |

**Result:** every copy checked word for word.

| Route | GB/s |
|---|---|
| The RTX 3090 Ti reads a 1 GiB table in the R9700's memory, rows of 64 B / 256 B and larger (`xv_lookup`) | 4.8 / 13.4, the same as from pinned system RAM; one read alone 1.13 µs (system RAM 1.31) |
| The RTX 3090 Ti's copy engine into / out of the R9700's memory (`xv_dmabuf 1 0`) | 13.19 / 8.87 |
| The R9700's copy engine into / out of the RTX 3090 Ti's memory (`xv_dmabuf 0 1`) | 11.35 / 1.80 |
| CUDA copies into / out of the R9700's memory (`hipMalloc` memory exported as a dma-buf, imported with `vramshare_cuda.h`) | 13.19 / 13.31 |
| HIP kernels on the R9700 writing / reading the RTX 3090 Ti's memory, mapped uncached (needed: below) | 11.38 / 13.34 |
| The same, cached (gives wrong data) | 14.30 / 14.33 |
| HIP kernels on pinned system RAM, for comparison | 28.56 / 28.91 |

A small copy took 2.43 µs from the RTX 3090 Ti and 1.45 µs from the R9700. The RTX 3090 Ti's PCIe 4.0 x8 link caps every
route between the cards at about 13-14 GB/s.

**On the way:**

- The R9700 wrote stale data into the RTX 3090 Ti's memory. A HIP kernel filled 200 slots of 512 KiB, each followed by
  a device-wide fence and a flag, while the NVIDIA card copied each slot out as its flag arrived: every slot held old
  words, in three rounds of three. With the NVIDIA card's memory mapped uncached, none did. `amdgpu_nv_peer` did that
  for RX 6000 and 7000 cards only; the reader added RDNA 4
  ([troubleshooting](../docs/troubleshooting.md#wrong-results-card-to-card-with-an-rx-6000-or-newer)). Code that publishes
  with a system-wide fence was right either way.
- NVIDIA's Vulkan driver did not start on this machine with no desktop until `libegl1` was installed
  ([troubleshooting](../docs/troubleshooting.md#vulkan-finds-no-nvidia-card-on-a-machine-with-no-desktop)).
- CUDA's own dma-buf export is not offered on this GeForce card (`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` is 0), so the
  NVIDIA card's memory goes to the AMD card through VRAMShare's Vulkan export.

**Not tested:** PyTorch, vLLM and llama.cpp across the pair; the NCCL bridge; the RX 9060 and RX 9070 cards (the same
chip family). My test machines have no RDNA 4 card; the change still passes there on the RX 6800 XT.
