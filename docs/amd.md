# An AMD card as extra memory for your NVIDIA card

- **What you get:** your NVIDIA card reads and writes the video memory of an AMD Radeon card directly. A spare AMD
  card can then hold data that does not fit in your RAM. On the test machine the NVIDIA card read it as fast as
  system RAM (both were limited by the NVIDIA card's PCIe x4 slot), and 30 to 55 times faster than an NVMe SSD when
  each piece was 64 bytes. With pieces of 4 KB the AMD card and the SSD were even.
- **Who it is for:** you have an NVIDIA card, a spare AMD card, and data that your programs look up piece by piece
  and that is too big for VRAM and RAM. Big lookup tables, such as n-gram tables, are the example: they usually end
  up on an SSD. Tested: a Radeon RX 470 4 GB with an RTX 3080 12 GB.
- **What you need first:** Linux (tested on Ubuntu 26.04 with kernel 7.0), the AMD card in a slot wired to the CPU,
  NVIDIA's driver as it is, and one small kernel module from this repository for AMD's driver.

**No program uses it yet.** This page shows the test programs and their numbers. A program that keeps a table in the
AMD card's memory needs a few lines of code for it ([how](#for-program-authors)).

<a id="what-it-gets-you"></a>
## What it gets you

The RTX 3080 reads random rows from a 1 GB table. The same table sits in three places: the Radeon RX 470's video
memory, system RAM, and a fast NVMe SSD (PCIe 4.0). Every row read was checked against what the table holds.

| Each row | From the AMD card | From system RAM | From the NVMe SSD |
|---|---|---|---|
| 64 bytes | 30 million rows a second | 30 million | 0.5-0.9 million |
| 256 bytes | 11 million | 11 million | 0.5-0.9 million |
| 1 KB | 2.8 million | 2.8 million | 0.5-0.9 million |
| 4 KB | 0.7 million (2.9 GB/s) | 0.7 million | 0.5-0.9 million (2-3.8 GB/s) |
| One read on its own | 3 microseconds | 2 microseconds | 43 microseconds |

- **As fast as system RAM**, row for row. On this machine both are limited by the same thing: the NVIDIA card's own
  slot (PCIe 3.0 x4). With the NVIDIA card in a wider slot, RAM may pull ahead; that was not measured.
- **Far faster than the SSD for small rows**: 30 to 55 times for 64 bytes, 12 to 21 times for 256 bytes. An SSD reads
  4 KB at a time, however little you need. At 4 KB rows the two are about even.
- **A single read takes 3 microseconds instead of 43.** That matters when each lookup depends on the one before.
- **The data stays on the card.** A row from the SSD lands in system RAM and still has to be copied to the GPU. The
  NVIDIA card's own code reads the AMD card's memory where it is.
- **Measured with the AMD card held at full speed** ([step 4](#try-it)). With its power saving at the default, reads
  came out about 13 % slower than from RAM (2.5 against 2.9 GB/s), and a single read took 5 microseconds: still nine
  times quicker than the SSD.

So the AMD card is the place for data that has outgrown your RAM. When the data fits in RAM, RAM is just as fast and
needs nothing from this page. Every number, the machine and the second slot layout:
[results/amd.md](results/amd.md).

<a id="will-it-work"></a>
## Will it work on your machine?

- **The AMD card belongs in a slot wired to the CPU.** Behind the chipset its memory is read five times more slowly
  (0.5 GB/s). [Chipset slot and CPU slot](glossary.md#cpu-slot-cpu-lanes-chipset-slot) explains the two kinds. The
  NVIDIA card can sit in either kind; its own slot then sets the speed.
- **The AMD card's slot should not be split.** On a slot that the BIOS divides into several narrower ones
  (bifurcation, for a splitter card), the RX 470 did not start at all. It worked in the same slot with the BIOS lane
  setting at "Auto". NVIDIA cards worked on the split slot.
- **The AMD card must run on Linux's own `amdgpu` driver**, the default for Radeon cards from the RX 400 series on.
- **The kernel must allow it.** Ubuntu's kernels do: `CONFIG_PCI_P2PDMA` and `CONFIG_DMABUF_MOVE_NOTIFY` set.
- **NVIDIA's driver as it is.** Tested with NVIDIA's closed driver 580. Nothing of NVIDIA's is replaced for this
  direction: the NVIDIA card reading the AMD card.
- **Two vendors, two programming models.** CUDA programs and NCCL cannot run on the AMD card. They do not need to: the
  NVIDIA card does the reading.

<a id="try-it"></a>
## Try it

These steps load the module until the next reboot and run the storage test. Nothing is installed for good.

1. **Both cards are seen.** Run `lspci | grep -E "VGA|3D"` and `vulkaninfo --summary`.
   Expected: both cards in both lists, the AMD card as `RADV`.
   If the AMD card is missing from `lspci`, the kernel log (`sudo dmesg | grep -i -E "amdgpu|retrain"`) usually says
   why: see [troubleshooting](troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot).
2. **The AMD card is on CPU lanes.** Run `lspci -tv`.
   Expected: the AMD card is **not** listed under the chipset's bridge. On an AMD board that is the branch with the
   chipset's USB and SATA controllers.
   If it is, move it to a CPU slot before going on; the test still runs, at a fifth of the speed.
3. **Build and load the module for AMD's driver.** It tells `amdgpu` that NVIDIA cards may have its video memory.
   ```bash
   sudo apt install build-essential linux-headers-$(uname -r)
   make -C tools/amd
   sudo insmod tools/amd/amdgpu_nv_peer.ko
   sudo dmesg | tail -2
   ```
   Expected: `amdgpu_nv_peer: NVIDIA importers of amdgpu dma-bufs get VRAM (peer2peer) where amdgpu allows P2P`.
   If `insmod` says `Key was rejected by service`, Secure Boot is on and the module must be signed first
   ([Secure Boot, MOK](glossary.md#secure-boot-mok)). If the log says `cannot probe amdgpu_dma_buf_attach`, see
   [the limits](#limits).
4. **Keep the AMD card at full speed (optional).** By default an idle AMD card slows itself and its slot down, and
   reads from it come out about 13 % slower. This holds it at full speed until the next reboot:
   ```bash
   D=$(dirname $(grep -ls 0x1002 /sys/class/drm/card*/device/vendor | head -1))
   echo on | sudo tee $D/power/control
   echo high | sudo tee $D/power_dpm_force_performance_level
   ```
   Expected: `cat $D/current_link_speed` says `8.0 GT/s PCIe` (PCIe 3.0) or more. To undo, write `auto` to both files.
5. **Run the storage test.** It needs the CUDA toolkit and the Vulkan headers (`libvulkan-dev`).
   ```bash
   cd tools/amd
   nvcc -O2 -std=c++17 -arch=native xv_lookup.cu -o xv_lookup -lvulkan -lcuda
   sudo ./xv_lookup 1024
   ```
   It reads with CUDA device 0 and puts the table on the first AMD card; with several NVIDIA cards, choose one with
   `CUDA_VISIBLE_DEVICES`. `sudo` lets it show where `amdgpu` keeps the table.
   Expected: the line `[AMD table] amdgpu_gem_info: ... VRAM VISIBLE pin count 1`; a table with rows for
   `NVIDIA VRAM (local)`, `AMD VRAM (VRAMShare)` and `system RAM (pinned)`, the AMD rows near the system RAM rows; and
   `ALL OK` at the end.
   If the AMD rows show about 0.5 GB/s, the AMD card is behind the chipset (step 2). If the `[AMD table]` line says
   `GTT` instead of `VRAM`, the module is not loaded (step 3): the table went to system RAM without a word, and the
   AMD rows then show exactly the system RAM numbers
   ([troubleshooting](troubleshooting.md#the-nvidia-cards-copies-into-an-amd-cards-memory-run-at-system-ram-speed)).
6. **Compare with your SSD (optional).** `gcc -O2 -pthread xv_ssd.c -o xv_ssd`, then
   `./xv_ssd /path/on/the/ssd/test.bin 8 32 10`. It writes an 8 GB file there; delete it afterwards.
7. **Undo.** `sudo rmmod amdgpu_nv_peer`. A reboot does the same.

The other direction, the AMD card writing into and reading the NVIDIA card's memory, needs VRAMShare's `nvidia-drm`
([the guide](guide.md)); `tools/amd/xv_dmabuf.cpp` tests both directions. That direction worked on the test machine
too ([results](results/amd.md)).

<a id="for-program-authors"></a>
## For program authors

The AMD card exports a buffer of its video memory as a [dma-buf](glossary.md#dma-buf) through Vulkan
(`VK_EXT_external_memory_dma_buf`). The NVIDIA side maps it as an ordinary CUDA pointer with
[`vramshare_cuda.h`](../tools/amd/vramshare_cuda.h), a header of about 150 lines: the route the
[NCCL fork](glossary.md#nccl-fork) uses between NVIDIA cards. CUDA kernels and `cudaMemcpy` then read and write the
AMD card's memory. `tools/amd/xv_lookup.cu` does exactly this and is the example to start from.

<a id="how-it-works"></a>
## How it works, briefly

Linux shares memory between devices with dma-bufs. AMD's driver gives an importing device its video memory only when
the device says it can take memory of another card (the kernel's `peer2peer` flag). NVIDIA's driver does not say so.
Its closed version is not allowed to: that part of the kernel is for GPL-licensed drivers only. So `amdgpu` moves the
buffer to system RAM for the NVIDIA card instead. The import works and the data is right, but every read crosses
system RAM, and the AMD card's own work on that buffer slows down too.

`amdgpu_nv_peer` is a GPL module of about 40 lines of code on the AMD side. When an NVIDIA card attaches to an AMD
buffer, it sets that flag for the NVIDIA card, and `amdgpu`'s own checks still decide whether the two cards can reach
each other. It changes no part of NVIDIA's driver, and none of AMD's on disk: it hooks one function of the running
`amdgpu` (a kprobe) until it is unloaded. The same change as an option inside `amdgpu` itself is a few lines.

<a id="limits"></a>
## Limits

- **One pair tested:** a Radeon RX 470 4 GB and an RTX 3080 12 GB, on one AMD B550 board, kernel 7.0, NVIDIA's closed
  driver 580. Newer AMD cards, other boards and other drivers are not tested.
- **No program uses it yet.** The numbers come from the test programs above.
- **The module hooks one function of `amdgpu` by name.** A future kernel that renames that function, or changes what
  it takes, stops the module from loading (`cannot probe amdgpu_dma_buf_attach`). The same change inside `amdgpu`
  would not have that problem, but means building `amdgpu` yourself.
- **A shared buffer stays locked in the AMD card's video memory** while the NVIDIA card uses it.
- **An idle AMD card saves power** by slowing itself and its slot down. Left at the default, reads were about 13 %
  slower and a single read took 5 instead of 3 microseconds. Step 4 holds the card at full speed, at the cost of its
  idle power.
- **Several AMD cards add room, not speed** for one NVIDIA card: its own slot stays the limit.
- **Not NCCL.** NCCL cannot include the AMD card in a group of cards. That would take a library on both sides, and
  this page does not provide one.
- **Not needed to run one model across both cards.** llama.cpp's Vulkan backend already splits a model across an
  NVIDIA and an AMD card without VRAMShare.
