# Two RTX 3060s behind the chipset of a Gigabyte X570 UD (works)

**In short:** two RTX 3060s, both in slots behind the board's AMD X570 chipset, shared memory both ways with every word
right. On an AMD B550 the same kind of pair got nothing through ([my test](ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb_rtx3090-chipset_gtx1650super-chipset-x1-riser.md)),
so it depends on the chipset: an X570 carries traffic between two of its own slots. Copies into the other card ran at
6.45 GB/s, as fast as CUDA P2P on the same pair; reads across the chipset ran at about 2 GB/s.

| | |
|---|---|
| Result | works |
| CPU | AMD Ryzen 5 3600 |
| Board | Gigabyte X570 UD (AMD X570) |
| Cards | 2x RTX 3060 12 GB (GA104), both behind the X570 chipset, each at PCIe 4.0 x4, 16 GiB memory window each. A third RTX 3060 (GA104) on the CPU's lanes sat idle, not part of the run |
| Switches, splitters, cables | none |
| Software | Gentoo Linux, kernel 7.3.8; the CUDA P2P guide's patched driver 620.73.04 (the fork at `cfcccdc`) with VRAMShare's `peer-vidmem-dmabuf-615.diff` applied to a copy of its source, only `nvidia-drm.ko` loaded for the test with `peer_vidmem_dmabuf=1`; IOMMU in passthrough mode; no chip shim, no ACS changes |
| Who, when | [EmilienIT](https://github.com/EmilienIT), [geforce-dynbar1-p2p#3](https://github.com/Cinderella-Man/geforce-dynbar1-p2p/issues/3#issuecomment-7807198099), 2026-12-17; not reproduced here |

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

**Not tested:** a program on this pair through the NCCL fork (llama.cpp, PyTorch); the fork's own pair check on two
real chipset cards, which so far ran only with a simulated failure.
