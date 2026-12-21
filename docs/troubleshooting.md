# Troubleshooting

- **What you get:** every problem met so far with VRAMShare and the programs that use it. Each entry says what you
  see, what it means and what to do, then the cause where it is known and how it was found.
- **Who it is for:** you have an error line on the screen, a card or a machine that froze, a copy that did not
  arrive, or a setup that is not faster.
- **How to use it:** search this page for the line you see, or find it in the table. Words you do not know are in the
  [glossary](glossary.md).

| You see | Entry |
|---|---|
| A Tesla V100 stops answering and `nvidia-smi` hangs: `Xid 62`, in the kernel log `NVRM: Xid (PCI:...): 62` | [A Tesla V100 in a chipset slot freezes](#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory) |
| A card reads wrong data for a moment (`0xffffffff`), or a Tesla V100 logs `Xid 32` | [A Tesla V100 in a chipset slot freezes](#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory) |
| The copy test stops at `vkCreateDevice` with `-7`; `VK_EXT_external_memory_dma_buf` is not available | [The dma-buf extension is missing on a machine without a desktop](#vkcreatedevice-returns--7-the-dma-buf-extension-is-missing-on-a-machine-without-a-desktop) |
| A copy finishes without an error, but nothing arrived | [Two cards behind one chipset (AMD B550)](#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives), [a board that does not carry traffic between cards](#a-board-that-does-not-carry-traffic-between-cards-the-copy-finishes-nothing-arrives) |
| A card stops answering: `Xid 119`, `Timeout after 45s of waiting for RPC response from GPU GSP`, then `Xid 154`, `GPU Reset Required` | [Two cards behind one chipset (AMD B550)](#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives) |
| Two cards on two CPU sockets of a server (an X99, X79 or ProLiant with two Xeons): slower with VRAMShare than without it | [Two cards on two CPU sockets](#two-cards-on-two-cpu-sockets-slower-than-system-ram) |
| One card behind the chipset of an AMD AM5 board (B650, X670, X870): slower with VRAMShare than without it | [A card behind an AM5 chipset](#a-card-behind-an-am5-chipset-slower-than-system-ram) |
| Windows, or WSL2 under Windows: no `nvidia_drm`, `modprobe nvidia-drm` fails, `which-setup.py` says `Linux only` | [Windows, or WSL2](#windows-or-linux-under-windows-wsl2-nothing-to-install-nvidia_drm-missing) |
| An Intel Core CPU: the copy test's writes pass but every word read across is wrong (`0xffffffff`), with no error in the kernel log; `nvidia-smi topo -p2p r` says `TNS`, `NS` or `CNS` | [An Intel Core CPU: reads across come back wrong](#an-intel-core-cpu-reads-across-come-back-wrong-writes-pass) |
| An Intel Core CPU: the NCCL fork says `via SHM` for every pair, not faster than without it | [An Intel Core CPU: NCCL goes through system RAM](#an-intel-core-cpu-the-nccl-fork-goes-through-system-ram) |
| An Intel Core CPU: wrong results or wrong copies between the cards through the CUDA layer | [An Intel Core CPU: wrong data through the CUDA layer](#an-intel-core-cpu-wrong-data-through-an-older-cuda-layer) |
| The whole machine freezes and resets; the next boot logs `data fabric sync flood` | [The machine resets](#the-machine-resets-data-fabric-sync-flood) |
| A card on an x1 riser falls off the bus when the driver starts: `Xid 79`, `GPU has fallen off the bus`, `RmInitAdapter failed` | [A card on a PCIe x1 riser](#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it) |
| Copies between two cards at 1.7 GB/s (or 3.4, or 6.9) where the slot carries 13, changing from run to run; `nvidia-smi` shows a card in `P8`, link generation 1 | [A card that sat idle](#copies-between-cards-at-17-gbs-where-the-slot-carries-13-a-card-that-sat-idle) |
| `apt install nvidia-driver-620-open` stops with `Unable to satisfy dependencies` and `nvidia-kernel-common-620 Conflicts nvidia-kernel-common` | [Installing driver 620 over a held driver](#installing-driver-620-apt-stops-nvidia-kernel-common-620-conflicts-nvidia-kernel-common) |
| A Vulkan program finds no NVIDIA card, or `VK_ERROR_INITIALIZATION_FAILED`, on a machine with no desktop | [Vulkan finds no NVIDIA card](#vulkan-finds-no-nvidia-card-on-a-machine-with-no-desktop) |
| The kernel log fills with `dmaAllocMapping_GM107` lines while a model loads, or `VK_ERROR_OUT_OF_DEVICE_MEMORY` | [Static BAR1](#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space) |
| `peer_vidmem_dmabuf` is missing after a reboot with the boot install: `No such file or directory`, `unknown parameter 'peer_vidmem_dmabuf' ignored`, `no common memory type` | [Boot install](#boot-install-after-a-reboot-peer_vidmem_dmabuf-is-missing) |
| `nvidia-drm is already loaded (from the initramfs?)` | [Boot install](#boot-install-after-a-reboot-peer_vidmem_dmabuf-is-missing) |
| The NCCL fork goes through system RAM only when run as a service or in a container: not faster, and no message | [NCCL in a service](#nccl-every-pair-goes-through-system-ram-only-in-a-service) |
| vLLM or PyTorch is fast in one start and slower in the next, with nothing changed; small NCCL calls two to three times slower than in another run | [NCCL slower in some starts](#nccl-slower-in-some-starts-than-in-others-the-cards-were-idle-when-it-started) |
| Free memory shrinks after each start of an NCCL program; `/dev/shm` holds many `nccl-` files of about 70 MB | [NCCL: RAM shrinks after many restarts](#nccl-ram-shrinks-after-many-restarts-devshm-holds-nccl--files) |
| A process of an NCCL job died, and `ncclCommAbort`, a shrink or a revoke in the others never finishes | [NCCL: the others hang after a process died](#nccl-the-other-processes-hang-after-one-died) |
| One process drives several cards: a CUDA graph of a few hundred NCCL calls never finishes; `cudaGraphLaunch` does not return | [A CUDA graph of hundreds of NCCL calls never finishes](#one-process-several-cards-a-cuda-graph-of-hundreds-of-nccl-calls-never-finishes) |
| Three cards: llama.cpp's prompts slower with VRAMShare than with CUDA P2P (about 8 %), generation as fast | [Three cards: prompts behind CUDA P2P](#three-cards-prompts-behind-cuda-p2p-the-lanes-cut) |
| An AMD card is missing from `lspci` in a split CPU slot, or the kernel log shows `broken device, retraining non-functional downstream link` or `ring gfx test failed (-110)` | [An AMD card does not come up in a split CPU slot](#an-amd-card-does-not-come-up-in-a-split-cpu-slot) |
| An RX 400/500 card beside a newer AMD card in one job: `no ROCm-capable device is detected`, `No CUDA GPUs are available`, `device kernel image is invalid`, or `libamdhip64.so.7: cannot open shared object file` | [Two AMD cards of two families](#two-amd-cards-of-two-families-a-rank-finds-no-card-or-the-bridge-does-not-load) |
| An RX 470, 480, 570 or 580 works in Vulkan, but PyTorch, vLLM and `rocminfo` do not see it; the kernel log says `kfd kfd: skipped device 1002:67df, PCI rejects atomics` | [An RX 400/500 card is missing from PyTorch and ROCm](#an-rx-400500-card-is-missing-from-pytorch-and-rocm-pci-rejects-atomics) |
| An NVIDIA card reads or writes an AMD card's memory at system-RAM speed, and the AMD card got slow on that buffer; `amdgpu_gem_info` says `GTT` | [The NVIDIA card's copies into an AMD card's memory run at system-RAM speed](#the-nvidia-cards-copies-into-an-amd-cards-memory-run-at-system-ram-speed) |
| An AMD card imports an NVIDIA card's memory, then its first copy fails: `Not enough memory for command submission`, `VK_ERROR_DEVICE_LOST` | [An AMD card cannot use an NVIDIA card's memory](#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission) |
| An AMD card's big copy into or out of an NVIDIA card ends with `VK_ERROR_DEVICE_LOST`; the kernel log says `ring gfx_0.0.0 timeout` and `device wedged, but recovered through reset` | [An AMD card's big copy](#an-amd-cards-big-copy-into-or-out-of-an-nvidia-card-ring-gfx-timeout-device-wedged) |
| An NVIDIA card reads an AMD card's memory at about 0.5 GB/s, whatever the size | [Reading an AMD card behind the chipset](#reading-an-amd-card-behind-the-chipset-about-05-gbs) |
| llama.cpp across an NVIDIA and an AMD card generates at a few tokens per second; the AMD card's `mem_info_gtt_used` grew | [llama.cpp with an AMD card: generation crawls](#llamacpp-with-an-amd-card-generation-crawls-at-about-5-tokens-a-second) |
| llama.cpp `-sm tensor` with an AMD card generates at a third of its speed after a long prompt, and stays there | [llama.cpp tensor parallel with an AMD card: generation falls](#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt) |
| vLLM on a Radeon RX 6000 generates at about a third of llama.cpp's speed | [vLLM on a Radeon RX 6000 generates slowly](#vllm-on-a-radeon-rx-6000-generates-at-a-third-of-llamacpps-speed) |
| The machine slows down and stops answering while a model sits idle on an AMD card; the kernel log says `Out of memory: Killed process`; the AMD card's `mem_info_gtt_used` grows as `mem_info_vram_used` falls | [Out of memory with a model idle on an AMD card](#the-machine-runs-out-of-memory-when-a-model-sits-idle-on-an-amd-card) |
| PyTorch or the NCCL bridge across an NVIDIA card and an RX 6000 (or newer) card: wrong values from about 4 MB up with `XCCL_TRANSPORT=vram` or `vram2`, right through system RAM | [Wrong results card to card with an RX 6000](#wrong-results-card-to-card-with-an-rx-6000-or-newer) |
| PyTorch 2.15 on the AMD card and an older PyTorch on the NVIDIA card: both wait at the start, then `bootstrap socket ... Connection timed out` or `Failed to recv, got 0 bytes` from `ProcessGroupNCCL2` | [PyTorch 2.15 beside an older PyTorch](#pytorch-215-beside-an-older-pytorch-both-sides-wait-at-the-start) |
| A PyTorch job with the `nccl` backend on a Tesla M40 (Maxwell) stops at the start: `Cuda failure 'operation not supported'`, `init.cc:519`; or, with a newer NCCL, at the first exchange: `Cuda failure 'named symbol not found'` | [A Maxwell card: PyTorch's NCCL stops at the start](#a-maxwell-card-tesla-m40-pytorchs-nccl-stops-at-the-start) |
| PyTorch or vLLM across an NVIDIA and an AMD card: both sides wait without a message; `VRAMShare's nvidia-drm is not loaded`; `hipErrorLaunchOutOfResources` on a 4 GB AMD card; `a transfer timed out waiting for the peer` | [PyTorch or vLLM across an NVIDIA and an AMD card](#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails) |
| An NVIDIA card's Vulkan import of an AMD card's buffer fails: `VK_ERROR_OUT_OF_DEVICE_MEMORY` (`ErrorOutOfDeviceMemory`) | [The NVIDIA card cannot import an AMD buffer](#the-nvidia-card-cannot-import-an-amd-buffer-vk_error_out_of_device_memory) |
| llama.cpp's tensor parallel with VRAMShare: `radv/amdgpu: Not enough memory for command submission.`, then `device lost on Vulkan0` | [An AMD card cannot use an NVIDIA card's memory](#an-amd-card-cannot-use-an-nvidia-cards-memory-not-enough-memory-for-command-submission) |
| The machine stops answering for many minutes while llama.cpp loads a big model, then llama.cpp is killed (exit 137) | [The machine freezes while llama.cpp loads a model larger than the cards and RAM](#the-machine-freezes-while-llamacpp-loads-a-model-larger-than-the-cards-and-ram) |
| vLLM's first start fails with `nvcc fatal : Unknown option '--compress-mode=size'`; a CMake build stops at `ptxas fatal : Value 'sm_52'`; a build uses `libcudart.so.12` although CUDA 13 is installed | [A build or vLLM's first start picks Ubuntu's older CUDA 12.4](#a-build-or-vllms-first-start-picks-ubuntus-older-cuda-124) |
| An NVIDIA card beside an Intel Arc card: the copy test says `cannot import the dma-buf: no common memory type`; a CUDA program or the park library says `did not import the dma-buf (/dev/dri/renderD128: Operation not supported)`; llama.cpp's log says `one-way imports` | [The NVIDIA card cannot use an Intel Arc card's memory](#the-nvidia-card-cannot-use-an-intel-arc-cards-memory-no-common-memory-type-operation-not-supported) |
| `insmod xe_nv_peer.ko` loads, but the kernel log says `xe_nv_peer: cannot probe xe_dma_buf_attach (is xe loaded?)` | [`xe_nv_peer`: cannot probe xe_dma_buf_attach](#xe_nv_peer-cannot-probe-xe_dma_buf_attach) |

The problems on the hardware side are the same as for [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access), NVIDIA's
own way for one card to reach another card's memory: a board that does not carry traffic between cards, a chipset
that drops one card's reads of another, the machine reset under heavy reads in both directions. The P2P guide's
[troubleshooting](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/troubleshooting.md)
has the CUDA side.

## A Tesla V100 in a chipset slot freezes (Xid 62) while another card reads its memory

**You see:** the Tesla V100 stops answering. The [kernel log](glossary.md#kernel-log) shows
`NVRM: Xid (PCI:...): 62`, an internal micro-controller halt. An [Xid](glossary.md#xid) is a numbered error line of
NVIDIA's driver. `nvidia-smi` hangs, and programs on the V100 hang inside the driver. The milder form: the reading
card gets wrong data for a moment (every wrong word `0xffffffff`, or data from other places in the same buffer), and
the V100 may log `Xid 32`.

**What it means:** another card was reading the V100's memory through the board's chipset at the moment a program
started or stopped on the V100, and the V100 halted. The V100's memory itself stays correct: a second read straight
after is right.

**What to do:** put a V100 whose memory other cards read in a
[CPU slot](glossary.md#cpu-slot-cpu-lanes-chipset-slot), or only write across. With the
[NCCL fork](glossary.md#nccl-fork), VRAMShare's own build of [NCCL](glossary.md#nccl), `NCCL_VRAMSHARE_NOREAD` names
a card whose memory must not be read
([nccl-reference.md](nccl-reference.md#nccl_vramshare_noread-a-card-that-must-not-be-read)).

After a freeze a normal reboot can hang in the driver's shutdown. A power cycle brings the card back whole. So does
Linux's emergency reboot, which skips that shutdown: `sync`, then `echo b | sudo tee /proc/sysrq-trigger`. It restarts
at once, so save your work first.

**When it happens:** it takes three things at once.

1. The V100 sits in a slot wired through the board's chipset, not in one wired to the CPU.
2. Another card reads the V100's memory in large pieces (1 MiB per copy or more).
3. A program starts or stops on the V100 at that moment: a [Vulkan](glossary.md#cuda-and-vulkan) device or CUDA
   context created or destroyed, or a process ending, whether normally, by a crash or killed.

A loop that keeps starting programs on the V100 during such reads freezes it within seconds. A single program ending
at the wrong moment mostly gives the milder form, sometimes the freeze (7 of 20 killed programs did one or the other in
one test).

**Not affected**, tested:

- writes into the V100's memory: more than 300 runs, every write checked on the V100 during program starts, ends and
  kills. llama.cpp's [all-reduce](glossary.md#all-reduce), the exchange between the cards after every layer, only
  writes into the other card, so it is not affected;
- reads in pieces of 64 KiB or less, each copy on its own (10 runs each);
- the same V100 in a CPU slot (160 runs on two boards);
- RTX 3090s being read, in a CPU slot or behind a chipset (about 380 runs);
- CUDA P2P between two V100s with one of them in the chipset slot (60 runs).

**Cause:** not proven. In the test where it was measured, the frozen V100 logged a PCIe Completion Timeout of its own:
while it sets up or tears down a device it needs answers from [system RAM](glossary.md#system-ram), and the likely
explanation is that these queue behind the other card's read requests in the chipset's PCIe switch until the V100's
micro-controller gives up. It happens inside NVIDIA's closed driver and the card's firmware, so the
[`nvidia-drm`](glossary.md#kernel-module-nvidia-drm) change cannot fix it. Without
[memory sharing](glossary.md#memory-sharing-vramshare) nothing reads the V100's memory this way: CUDA P2P on these
cards did not trigger it.

**How it was found:** seen on [driver 580](glossary.md#driver-580-595-615)
([closed](glossary.md#closed-driver-open-kernel-modules)) with a Tesla V100 in the chipset slot of two AMD desktop
boards (B550 and B450), with an RTX 3090 or another V100 reading its memory through memory sharing.

<a id="two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives"></a>
## Two cards behind one chipset (AMD B550): the copy finishes, nothing arrives

**You see:** the import works and the [copy engine](glossary.md#copy-engine), the part of a card that does the
copying, reports the copy done. But nothing lands, with nothing in the kernel log. With the driver's GSP firmware on,
the card waiting for the reads can stop answering instead: `Xid 119`
(`Timeout after 45s of waiting for RPC response from GPU GSP`) three times, then `Xid 154` (`GPU Reset Required`); it
needs a reboot. GSP firmware runs on a processor on the card. It is the default for the RTX 20 series, the GTX 16
series and newer cards ([Turing](glossary.md#card-generations) and newer).

**What it means:** both cards sit in slots of the board's chipset, and the chipset does not pass data from one of its
slots to another. Every pair that goes through the CPU works. Not every chipset does this: on an AMD X570 two RTX 3060s
behind the chipset shared memory both ways, every word right, in a reader's report
([the report](../reports/ryzen5-3600_gigabyte-x570-ud_2x-rtx3060-ga104-chipset.md)).

**What to do:** at most one card behind such a chipset; the others on CPU lanes, in slots wired to the CPU. For more
cards than one CPU slot takes, use a [bifurcation splitter](glossary.md#riser-oculink-bifurcation-splitter) in the
CPU slot (one slot divided into several narrower ones), with the board's lane setting to match. Test every new pair with
[V4](volta-dmabuf.md#v4-test-each-card-writes-and-reads-the-others-memory)'s test, which checks every word: a program
that does not check would compute with wrong data.

**Cause:** the chipset's own ports refuse requests from one of its slots to another. The header of the logged packet
(`ECAP_AER+0x1c`) is a completion with status Unsupported Request, sent by the copying card's own chipset port. Reads
get that answer; writes, which get no answer, are dropped the same way. Requests that leave the chipset toward the CPU
are passed on, which is why every pair through the CPU works. The chipset's ports have no ACS (the PCIe feature that
controls how a port forwards traffic between devices), so there is no switch to turn this on. With the
[IOMMU](glossary.md#iommu-passthrough-iommupt) translating instead of in passthrough mode (`iommu=pt` dropped) the
request does leave the chipset, and the CPU sends it back down: the chipset then jammed for 2.5 minutes (network
included) until the RTX 3090 halted (`Xid 62`), and in the other direction the machine hung until a power cycle. Not
a route either.

**How it was found:** seen on the test rig's B550 board (driver 580, closed) with an RTX 3090 in the chipset's x16
slot (PCIe 3.0 x4) and a GTX 1650 SUPER in one of its x1 slots, a Tesla V100 in the CPU slot. V4's test, 1 MiB, every
word checked:

| Pair | Path between the cards | Writes | Reads |
|---|---|---|---|
| Tesla V100 and GTX 1650 SUPER, both ways | through the CPU | 0 wrong (0.21 GB/s, the x1 link's limit) | 0 wrong |
| Tesla V100 and RTX 3090, both ways | through the CPU | 0 wrong (2.9-3.4 GB/s) | 0 wrong |
| RTX 3090 and GTX 1650 SUPER, both ways | **both behind the chipset** | **every word wrong** | **every word wrong** (0.00 GB/s) |

On this AMD board the card that does the copying logs a PCIe Completion Timeout and a Malformed TLP in its error
registers (`lspci -vvv`, `UESta`). On an Intel Z390 (outside report, below) nothing is recorded at all: the firmware
keeps [AER](glossary.md#aer) (the reporting of PCIe errors) from Linux, and even the raw registers of the chipset's
ports and the cards latch nothing. Only a check of the data shows it.

CUDA P2P fails the same way: an outside report on an Intel Z390 with three RTX A2000s (CUDA P2P on the
[stock](glossary.md#stock-driver-patched-driver) driver) lost every write between the two cards on the chipset's root
ports. `nvidia-smi topo -p2p r` said `OK` there, so P2P was [offered](glossary.md#offered-and-verified), and every
pair with the CPU-port card was byte-exact
([the P2P guide's issue #5](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/5)).

<a id="on-a-board-that-does-not-carry-peer-traffic"></a>
## A board that does not carry traffic between cards: the copy finishes, nothing arrives

**You see:** the import works and the copy engine "finishes", but no word arrives. Nothing is logged: no IOMMU fault,
no PCIe error, no GPU error.

**What it means:** the board does not route data from one card to the other. VRAMShare removes NVIDIA's software
refusals, not the hardware's.

**What to do:** run [V4](volta-dmabuf.md#v4-test-each-card-writes-and-reads-the-others-memory)'s test, which checks
every word, on every new board before trusting it. At most one card behind a chipset; more cards need CPU lanes. What
is known per board:
[boards.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/boards.md).

**Cause:** the data still travels from one card to the other over PCIe, and the board has to route it. Some boards do
not.

**How it was found:** tested on the P106-090 mining board from
[pascal-and-volta.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/celeron-3865u_sunrise-point-lp_8x-p106-090-asm1184e_p106-090-chipset.md):
a Celeron 3865U (Intel Sunrise Point-LP chipset), nine P106-090 behind two ASMedia ASM1184e switches, the IOMMU
translated, driver 580.178.04, with `nvidia-drm` built from [V2](volta-dmabuf.md#v2-build-nvidia-drm-with-the-option)'s
steps. Writes only (`NO_READ=1`), 64 MiB, both directions:

| Path between the two cards | Import | Words that arrived |
|---|---|---|
| Same ASM1184e switch | works | **0 of 16,777,216** |
| Two different switches | works | **0 of 16,777,216** |
| Chipset root port and a card behind a switch | works | **0 of 16,777,216** |

The software side works on Pascal cards such as the P106-090 too: the stock module refused the import, the changed
one accepted it. Then the copy engine "finished" (0.21 GB/s) and nothing arrived, on every path.

Two cards behind an AMD B550's chipset fail the same silent way
([above](#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).

## Two cards on two CPU sockets: slower than system RAM

**You see:** on a server board with two CPUs (a dual-socket X99 or X79, an HP ProLiant), two cards that sit on
different CPUs run slower with VRAMShare than without it. Copies between them run at about 0.3 GB/s, and llama.cpp
reads prompts at less than a third of its speed. Every result is still right.

**What it means:** the older Intel server CPUs pass data between a card on one CPU and a card on the other very
slowly. System RAM is ten to forty times faster for that pair. NVIDIA's driver refuses
[CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access) there for the same reason: `nvidia-smi topo -p2p r` says `TNS`.

**What to do:**

- Put both cards in slots of the same CPU, if the board allows it. The board's manual says which slots belong to which
  CPU, and `nvidia-smi topo -m` then shows `PIX`, `PXB`, `NODE` or `PHB` between them instead of `SYS`.
- Otherwise leave that pair on system RAM. The NCCL fork does this by itself from release `.4`: its log says `the
  cards sit on two Intel CPU sockets`. With an older release, leave `NCCL_VRAMSHARE_TRANSPORT` unset on that machine.
- `NCCL_VRAMSHARE_CROSS_SOCKET=1` makes the fork use VRAMShare for such a pair anyway, for measuring.

**Cause:** the X58 and the Xeon E5 / E7 generations up to v4 (Sandy Bridge, Ivy Bridge, Haswell, Broadwell) link their
CPUs with QPI, and data between a card on one CPU and a card on the other crosses that link. Writes into the other
card's memory crawl there, and reads are only a little faster. Newer Xeons (UPI, from the Xeon Scalable generation on)
and two-socket AMD EPYC boards have not been measured.

**How it was found:** an outside report
([the results](../reports/2x-xeon_x99_2x-tesla-p40.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)): two
Tesla P40s, one on each CPU of a dual-socket X99. VRAMShare wrote into the other card at 0.30 GB/s and read at
0.95 GB/s, against 11.4 GB/s through system RAM. CUDA P2P forced across four Xeon E7 v4 CPUs of an HP DL580, with the
P2P guide's driver, moved the same: 0.24 GB/s writing, 1.3 GB/s reading. The fork's check now refuses a pair whose
cards sit under two different CPUs of these generations, with the same test as NVIDIA's driver.

## Windows, or Linux under Windows (WSL2): nothing to install, `nvidia_drm` missing

**You see:** on Windows there is no `nvidia-drm` and no `/sys`. In WSL2 (Ubuntu under Windows) `nvidia-smi` lists your
cards, but `/sys/module/nvidia_drm` does not exist, `modprobe nvidia-drm` fails, there is no `/usr/src/nvidia-*` to
build, and `tools/which-setup.py` prints `Linux only: this is Linux under Windows (WSL2)`.

**What it means:** VRAMShare is a change to NVIDIA's Linux driver. On Windows, and in WSL2, Windows' own closed NVIDIA
driver keeps the cards: WSL reaches them through a virtual device (`/dev/dxg`) and never loads NVIDIA's Linux kernel
modules. Windows also has no dma-buf, the way one card imports the other's memory on Linux.

**What to do:** install Ubuntu 26.04 beside Windows (dual boot; a second SSD is the simplest, and Windows stays as it
is), boot into it, and set VRAMShare up there from [guide.md](guide.md). Your models, the cards and their memory are the
same; only the system that runs them changes.

## An Intel Core CPU: reads across come back wrong, writes pass

**You see:** on a PC with an Intel Core CPU (desktop or laptop), VRAMShare's copy test (`p2p_dmabuf`) ends with wrong
words: every word one card read from the other is `0xffffffff`, at an impossible speed (about 10 GB/s on PCIe 3.0 x8).
The writes are right, and with `NO_READ=1` the test says `ALL OK`. Nothing appears in the kernel log. `nvidia-smi
topo -p2p r` says the cards cannot read each other (`TNS` with the P2P guide's patched driver).

**What it means:** nothing is broken. Intel's desktop and laptop CPUs pass writes from one of their slots to another,
not reads. NVIDIA says so for these CPUs
([NVIDIA/open-gpu-kernel-modules#1253](https://github.com/NVIDIA/open-gpu-kernel-modules/issues/1253)). CUDA's peer
access needs both, so CUDA P2P is impossible there on any driver.

**What to do:** use VRAMShare by writing only: the copy test with `NO_READ=1`, and the NCCL fork's release
`.6` or newer, which does that by itself. Everything is on [intel.md](intel.md). Never force reads on (`ForceP2P` with
reads, `NCCL_P2P_READ_ENABLE=1`): every read then returns wrong data, silently.

**Where it was found:** a reader's Core i9-10900KF with an RTX 3060 + RTX 3090 in its two CPU slots
([the report](../reports/core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md#rtx-3060--rtx-3090-on-the-two-cpu-slots-of-a-core-i9-10900kf-works-writes-only)), and
earlier an outside report on a Core i7-11700K.

## An Intel Core CPU: the NCCL fork goes through system RAM

**You see:** with `NCCL_VRAMSHARE_TRANSPORT=1` and `NCCL_DEBUG=INFO` on a PC with an Intel Core CPU, every connection
between the cards says `via SHM`, and the program is no faster than without the fork. The pair check's line names a
read-back that failed: release `.5` and older.

**What it means:** the fork is older than release `.6` (commit `2be69edb`). Its pair check
reads 16 bytes back across, which such a CPU does not pass, so it sends the pair through system RAM. That is safe,
not faster.

**What to do:** take release `.6` or newer ([intel.md step 3](intel.md#3-get-the-nccl-fork-release-6-or-newer)).
Expected then: `write mode, nothing read across (an Intel client CPU, ...)` and `via VRAM (CUDA stores into the peer's
memory, VRAMShare)`. If you set `NCCL_VRAMSHARE_WRITE_ONLY=0`, remove it.

## An Intel Core CPU: wrong data through an older CUDA layer

**You see:** with [the CUDA layer](cuda-layer.md) on a PC with an Intel Core CPU, copies between the cards come out
wrong, or `tools/cuda-layer/check.sh` reports wrong bytes. Or, as a user without root, the layer does nothing at all:
NCCL still says `via SHM`.

**What it means:** the layer was built before 2026-12-15. As your own user it could not read VRAMShare's root-only
option file and took the option for off. As root it had the receiving card read from the sender, and every such read
returns `0xffffffff` on these CPUs.

**What to do:** rebuild the layer from this repository ([cuda-layer.md step 1](cuda-layer.md#1-build-it)). It now
recognises an Intel Core CPU and only writes there. Run your program with `NCCL_P2P_LEVEL=SYS`: NVIDIA's NCCL keeps
cards on an Intel CPU on system RAM without it.

## A card behind an AM5 chipset: slower than system RAM

**You see:** on an AMD AM5 board (B650, X670, X870) with one card in a CPU slot and one behind the chipset, the NCCL
fork with VRAMShare's transport on (by itself from release `.7` once VRAMShare's option is loaded;
`NCCL_VRAMSHARE_TRANSPORT=1` before) runs slower than with it off. llama.cpp reads prompts about a fifth more slowly;
generation stays the same. Every result is still right.

**What it means:** writing into the card behind this chipset is slow: 2.3 GB/s, against 6.6 GB/s the other way, in a
reader's report. With two cards, every all-reduce sends the whole buffer each way, so the slow direction sets the pace.
System RAM does not take that path.

**What to do:**

- Set `NCCL_VRAMSHARE_SPLIT_BYTES=auto` (instead of the default `4194304`). The fork then times both routes when the
  program starts.
  On that board it chose system RAM for every call (`cut none` in its log) and ran at full speed.
- Or put the second card on CPU lanes, if the board can split the CPU's lanes between two slots (x8/x8).

**Cause:** an X870 board, the same chipset generation, showed the same split with CUDA P2P and the IOMMU in
passthrough: 2.24 against 6.42 GB/s ([its report](https://github.com/noon-at-cgn/geforce-dynbar1-p2p/issues/10)). So it comes from the chipset, not from the driver or
VRAMShare. On an X570 board the same layout ran faster card to card than through system RAM
([the report](../reports/ryzen5-7600_msi-b650-gaming-plus-wifi_rtx4090_rtx3060-chipset.md#rtx-4090--rtx-3060-behind-the-chipset-of-a-b650-board-works-slower-than-system-ram)).

## The machine resets: `data fabric sync flood`

**You see:** the whole machine freezes and resets. The kernel log just stops, with nothing from the kernel before it;
the machine came back by itself, the cards unharmed. The next boot logs:

```
x86/amd: Previous system reset reason [0x08000800]: an uncorrected error caused a data fabric sync flood event
mce: [Hardware Error]: CPU 1: Machine Check: 0 Bank 5: bea0000000000108
```

(After a normal reboot the first line reads `software wrote 0x6 to reset control register 0xCF9`, with no machine
check.) To look after a reset:

```bash
journalctl -k -b | grep -e "reset reason" -e "Machine Check"
```

**What it means:** two cards were reading each other's memory at the same time, through the board's chipset, and the
AMD CPU stopped on an error it could not recover from.

**What to do:** when one card of a pair is behind an AMD chipset, have each card write into the other's memory rather
than both read. Save your work before trying a new layout.

- With the [NCCL fork](nccl.md), never name both cards of such a pair in `NCCL_VRAMSHARE_NOREAD`: the value names
  every card whose bus id contains it, so use a part only one card's bus id has (`04:00`), not one every card shares
  (`0000:`).
- Naming one card, such as a Tesla V100 in a chipset slot
  ([above](#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)), keeps the large reads
  to one direction.
- The fork's own choice of read mode ([nccl.md](nccl.md#read-or-write-mode-chosen-by-the-fork)) never reads through a
  chipset: it times reads only between two cards that both sit directly on CPU
  [root ports](glossary.md#root-port-host-bridge-socket), and keeps every pair with a chipset card in write mode.
- Both reading through the chipset is slow as well (0.89 GB/s below); between two cards on CPU lanes, both reading
  ran clean and faster than writing in its one run.
- With CUDA P2P on as well (the P2P guide's patched driver), vLLM's own all-reduce has both cards' kernels read each
  other's memory. Pass `--disable-custom-all-reduce` when a card is behind the chipset or the two cards are different
  chips. Two identical RTX 3090s on an X570's CPU lanes ran it clean
  ([nccl.md](nccl.md#vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce)).

**When it happens:** two cards' copy engines read each other's memory at the same time, through the chipset. That is
what `NCCL_VRAMSHARE_NOREAD` does when it names both cards of a pair: each fetches its incoming data from the other's
memory, and neither writes.

**Cause:** not known. A sync flood is how an AMD CPU stops when an error on its internal interconnect (the data fabric)
cannot be recovered; a read whose answer never comes back is a typical way to get one. Both resets on this board had
reads in both directions through the B550 chipset at once, and both had the RTX 2060 in the pair, so either may be the
reason. One run is not enough to tell, and the RTX 3090 + Tesla V100 shows that not every such pair resets.

**How it was found:** seen once, on the test rig's B550 board (Ryzen 9 3900X, NVIDIA's closed 580 with VRAMShare's
`nvidia-drm`, 2026-11-29), with the NCCL fork and both cards of a pair named in `NCCL_VRAMSHARE_NOREAD`: an RTX 3090
behind the chipset (PCIe 3.0 x4) and an RTX 2060 (TU104) on CPU lanes. On the same board, one run each:

| Pair, both cards reading the other's memory at once | Result |
|---|---|
| RTX 3090 behind the chipset + RTX 2060 on CPU lanes | **the machine reset** |
| RTX 3090 behind the chipset + Tesla V100 on CPU lanes | ran its whole test (about 20 s), every result right, at 0.89 GB/s (writing instead: 2.71) |
| RTX 2060 + Tesla V100, both on CPU lanes (two ports of one split slot) | ran, every result right, at 2.74 GB/s (writing instead: 2.10) |

CUDA P2P reset this board the same way, with the same lines, when both cards' kernels read each other's memory at
once with many threads each: a pair of the same RTX 2060 (then behind the chipset) and a GTX 1650 SUPER. CUDA's copy
engines reading both ways at once did not
([the P2P guide's troubleshooting](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).

The fork has chosen its read mode by itself since 2026-11-29. Since then both cards reading ran on pairs of two cards
on CPU root ports in 59 test runs and in the training and vLLM runs of nccl.md (a Tesla V100 + RTX 3090 on two ports
of one split slot, two RTX 3090s on an X570's CPU lanes), without a reset. vLLM's own all-reduce, with CUDA P2P,
ran clean on those two RTX 3090s in about 30 vLLM starts on 2026-12-02, prompts of 1,024 tokens included.

## A card on a PCIe x1 riser falls off the bus (Xid 79) when the driver starts it

**You see:** the card shows up at boot, linked at 2.5 GT/s x1; about 4 seconds after the driver loads, the kernel log
says `NVRM: Xid (PCI:...): 79, GPU has fallen off the bus`, then `RmInitAdapter failed` over and over. Every access
to the dead card stalls a CPU core (`pci_pme_list_scan hogged CPU`, clock-watchdog warnings), `nvidia-smi` and `lspci`
hang, and about 90 seconds after boot the whole machine stops answering.

**What it means:** the [riser](glossary.md#riser-oculink-bifurcation-splitter), the cable that connects the card to a
short slot, does not carry the link speed the driver switches to when it starts the card. The card
[falls off the bus](glossary.md#falls-off-the-bus): it stops answering on its slot.

**What to do:** keep the link at 2.5 GT/s from the start. Some boards have a per-slot speed setting. Where the riser's
slot has none, a one-shot service does it: before the driver loads, it sets the Target Link Speed of the port above
every NVIDIA card on an x1 link to 2.5 GT/s and retrains the link. It is
[`scripts/x1-riser-gen1.sh`](../scripts/x1-riser-gen1.sh) with
[`scripts/x1-riser-gen1.service`](../scripts/x1-riser-gen1.service). Install:

```bash
sudo install -m 0755 scripts/x1-riser-gen1.sh /usr/local/sbin/x1-riser-gen1
sudo install -m 0644 scripts/x1-riser-gen1.service /etc/systemd/system/
sudo systemctl enable x1-riser-gen1.service
```

It only touches cards on an x1 link; undo with `sudo systemctl disable x1-riser-gen1.service`. The NVIDIA module must
not be in the initramfs, the small image the kernel starts from (a fresh Ubuntu 26.04 puts it there: check and fix as
in [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)), or it loads before
the service runs. The link cannot be fixed from Linux after the fact: once the card is gone, its port cannot be read
either.

**Is a riser close to its limit?** Look at the riser link's correctable errors under load: `lspci -vvv` (`CESta` on the
card and on the port above it) or `/sys/bus/pci/devices/<card>/aer_dev_correctable`. An outside report's USB-cable
riser ran an RTX A2000 at 8 GT/s for a whole run, but that link logged `RxErr` / `BadTLP` while every other link was
clean: it works with no margin. The test rig's riser looked the same at 5 GT/s and logged none at 2.5 GT/s (table
below).

**Cause:** cards idle at 2.5 GT/s and the driver raises the link speed when it starts the card; the riser does not
carry 8 GT/s. GT/s is the speed of a PCIe link: 2.5 GT/s is PCIe 1.0, 5 GT/s is PCIe 2.0 and 8 GT/s is PCIe 3.0.

**How it was found:** seen with a GTX 1650 SUPER on a USB-cable x1 riser (the mining kind) in a chipset x1 slot of the
test rig's B550 board, driver 580. The test rig's B550 only has a speed setting for the CPU slot and a "Chipset Gen
Switch", which set the CPU-to-chipset link to 2.5 GT/s instead (and the board then did not set up its chipset slots
at all: the cards behind it disappeared). What worked is the one-shot service. With it the card started cleanly at
every boot (2.5 GT/s x1, about 0.25 GB/s each way). The same riser at each speed (the cap set before the driver starts
the card: raised later, it is not used):

| Cap | Driver start | Copies, each way | Every word checked | The riser link's correctable errors |
|---|---|---|---|---|
| none (8 GT/s) | the card falls off the bus (`Xid 79`) | | | |
| 5 GT/s (`X1_RISER_SPEED=2`) | fine | 0.42 / 0.38 GB/s | 0 wrong, 32 GB in 60 s both ways | **many** (`RxErr`, `BadTLP`, `BadDLLP`, replay timeouts), from the driver start on |
| 2.5 GT/s (the default) | fine | 0.21 / 0.19 GB/s | 0 wrong, about an hour of traffic | **none** |

At 5 GT/s the link keeps resending damaged packets, which PCIe does by itself, so the data still arrives right, but
there is no margin left; 2.5 GT/s is the safe setting for this riser.

## Copies between cards at 1.7 GB/s where the slot carries 13: a card that sat idle

**You see:** copies into or out of another card's memory through VRAMShare run far slower than the slot allows, and
the speed changes from run to run: on a PCIe 4.0 x8 slot 1.7 GB/s, sometimes 3.4 or 6.9, other times 13. While the copy
runs, a card involved shows `P8` and link generation `1`:

```bash
nvidia-smi --query-gpu=index,pstate,pcie.link.gen.current --format=csv
```

**What it means:** a GeForce card that has had nothing to do for some seconds drops to its lowest power state, and its
PCIe link drops with it: generation 1 in `P8`, generation 2 in `P5`. Another card's copies into or out of its memory do
not count as work for it, and neither do its own copy engine's, so it stays down for the whole copy. A program that
keeps the card busy keeps it up; a card used only as storage, or only through Vulkan, goes down. An open CUDA context
holds the card up for about 18 seconds after its last work, no longer. Each link generation is half the next: on an x8
slot about 1.7, 3.4, 6.9 and 13.2 GB/s. Real CUDA P2P has the same.

**What to do:** hold the memory clock up on each NVIDIA card in the copy that has nothing else to do, while the job
runs, then let it go (`1` is the card's number in `nvidia-smi`):

```bash
sudo nvidia-smi -i 1 -lmc 9751,9751
# ... the job ...
sudo nvidia-smi -i 1 -rmc
```

Take the top `Memory` value of `nvidia-smi -i 1 -q -d SUPPORTED_CLOCKS`. Expected: the query above shows `P0` and the
slot's link generation (4 on PCIe 4.0) during the copy, and the copy runs at full speed. It costs power while held: an
idle RTX 3090 drew 100 W with its memory clock at the top (9751 MHz) against 10 W asleep; one step down (5001 MHz) it
kept full speed at 73 W (`P3`). Locking only the graphics clock (`-lgc`) is not enough: the card goes to `P5` and
generation 2. A driver reload or a reboot drops the lock. An AMD card kept awake as [the AMD guide](amd.md) says
(`power/control` set to `on`) keeps its link at full speed by itself.

**How it was found:** three RTX 3090s on PCIe 4.0 x8 slots, 2026-12-11: one card's copy engine into an idle card's
memory through VRAMShare at 1.68 GB/s (`P8`, generation 1), 3.35 with the idle card's graphics clock locked (`P5`,
generation 2), 13.2 with its memory clock locked; real CUDA P2P into a card idle for 30 seconds at 1.68, and 13.2 with
the memory clock locked. A Radeon RX 6800 XT copying out of an idle RTX 3090 on a PCIe 3.0 x4 port: 0.84 GB/s, 3.28 with
the 3090's memory clock locked; the RX 6800 XT's own link stayed at full speed. Every word right in every run.

## Vulkan finds no NVIDIA card on a machine with no desktop

**You see:** a Vulkan program (the copy test `p2p_dmabuf`, `xv_dmabuf`, llama.cpp's Vulkan backend) finds no NVIDIA
card, or the Vulkan loader says `vk_icdNegotiateLoaderICDInterfaceVersion` returned `VK_ERROR_INITIALIZATION_FAILED`.
The machine runs without a desktop.

**What it means:** NVIDIA's Vulkan driver needs `libegl1`. A desktop brings it along; NVIDIA's `libnvidia-gl` package
does not, so a machine without a desktop may lack it.

**What to do:**

```bash
sudo apt install libegl1
```

Expected: the program finds the NVIDIA card. The same holds in a container ([NCCL](nccl.md), "In a container").

**How it was found:** a reader's Radeon AI PRO R9700 + RTX 3090 Ti on Ubuntu 26.04 with driver 620 and no desktop,
2026-12-11: NVIDIA's Vulkan driver failed until `libegl1` was installed; `libnvidia-gl-620` does not pull it in
([report](../reports/ryzen9-9950x_am5_radeon-ai-pro-r9700_rtx3090ti.md#r9700-rtx-3090-ti)).

<a id="vkcreatedevice-returns--7-the-dma-buf-extension-is-missing-on-a-machine-without-a-desktop"></a>
## `vkCreateDevice` returns `-7`: the dma-buf extension is missing on a machine without a desktop

**You see:** Vulkan finds your NVIDIA cards, but the copy test (`p2p_dmabuf`) stops when it opens a card:
`vkCreateDevice` returns `-7` (`VK_ERROR_EXTENSION_NOT_PRESENT`), and the loader says that
`VK_EXT_external_memory_dma_buf` is not available. The machine runs without a desktop.

**What it means:** libdrm (`libdrm.so.2`) is missing. In a reader's report NVIDIA's Vulkan driver offered the dma-buf
extension only once libdrm was there. A desktop brings libdrm along; a machine without one may lack it.

**What to do:**

```bash
sudo apt install libdrm2
```

(On other distributions the package is called `libdrm` or `x11-libs/libdrm`.) Expected: the copy test gets past
`vkCreateDevice` and exports the buffer.

**How it was found:** a reader's two RTX 3060s on a Gentoo machine without a desktop, 2026-12-17: the extension was
missing until libdrm 2.4.134 was there for the test
([report](../reports/ryzen5-3600_gigabyte-x570-ud_2x-rtx3060-ga104-chipset.md)).

## Vulkan: the kernel log fills with `dmaAllocMapping_GM107: can't alloc VA space`

**You see:** while a model of more than about 4 GB loads onto a card whose
[memory window](glossary.md#bar1-the-memory-window) (BAR1) can hold all of its memory, here an RTX 3060 12 GB with a
16 GB window, the kernel log gets hundreds of `NVRM` lines (1182 for one load of Qwen3.8-27B split across two cards):

```
NVRM: dmaAllocMapping_GM107: can't alloc VA space for mapping.
NVRM: mmuWalkMap: Failed to map VA Range 0x1fd40000 to 0x1fd7ffff. Status = 0x00000040
NVRM: dmaAllocMapping_GM107: can't update VA space for mapping @vaddr=0x1fda0000
NVRM: nvAssertOkFailedNoLog: Assertion failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from reusemappingdbMap(&pBar1VaInfo->reuseDb, ...
```

The model still runs and gives the same results. A Vulkan program that allocates host-visible video memory
(`DEVICE_LOCAL | HOST_VISIBLE`) gets `VK_ERROR_OUT_OF_DEVICE_MEMORY` after 4 GiB, although the card has 12 GB:

```bash
g++ -O2 -std=c++17 tools/bar1_probe.cpp -o tools/bar1_probe -lvulkan
sudo tools/bar1_probe 1 1024 11
```

prints `block 4: vkAllocateMemory VkResult -2, stop` and `done: 4 blocks, 4.00 GiB mapped, NVRM lines +73` (the
first argument is the card, in `nvidia-smi` order).

**What it means:** nothing is wrong with the results. The driver keeps all of the card's memory mapped into its memory
window for good, which is called [static BAR1](glossary.md#static-and-dynamic-bar1). Only the rest of the window is
left for what Vulkan maps, and each attempt past it fails inside the driver.

**What to do:** turn static BAR1 off with the driver's per-card key `RMForceStaticBar1=0`, for **every** card, and
reboot. Which way depends on your setup.

**Without [geforce-bar1-resize](glossary.md#geforce-bar1-resize)**, the tool that enlarges a card's memory window at
every boot, write the line yourself (driver 580 and 615; on 595 the per-card form misses a card, use
`NVreg_RegistryDwords="RMForceStaticBar1=0"` there, [dmabuf-drivers.md](dmabuf-drivers.md)). The file name is the one
geforce-bar1-resize uses, so the two never write competing lines:

```bash
LINE=$(for g in $(lspci -D -d 10de::0300 | awk '{print $1}'); do printf 'pci=%s;RMForceStaticBar1=0;' "$g"; done)
echo "options nvidia NVreg_RegistryDwordsPerDevice=\"$LINE\"" | sudo tee /etc/modprobe.d/zz-geforce-bar1-resize.conf
```

If the initramfs carries the NVIDIA driver ([machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)
shows how to check), run `sudo update-initramfs -u` too, or the driver loads with the old options. After the
reboot, `grep Registry /proc/driver/nvidia/params` shows the options the driver read: `""` means it loaded without
the new line.

**If geforce-bar1-resize is installed**, it writes that file: its default `DRIVER_OPTION=auto` covers only the cards
it enlarged itself; a card with a large window of its own (most RTX 30 and newer with
[Resizable BAR](glossary.md#resizable-bar-above-4g-decoding) on) needs `DRIVER_OPTION=on` in
`/etc/geforce-bar1-resize.conf`, then:

```bash
sudo geforce-bar1-resize driver-option --write
sudo modprobe -c | grep NVreg_RegistryDwordsPerDevice
```

Expected: one `pci=...;RMForceStaticBar1=0;` group per card. After the reboot `tools/bar1_probe 1 1024 11` maps
`11.00 GiB` with `NVRM lines +0`, and the model loads without a line. Speeds in llama.cpp do not change (same numbers
within 1 % on 580 and 595).

**On driver 595 the per-card option misses one card** (why is under Cause, below). On 595, give the key to all cards
at once instead:

```bash
echo 'options nvidia NVreg_RegistryDwords="RMForceStaticBar1=0"' | sudo tee /etc/modprobe.d/zz-static-bar1-off.conf
```

or skip it for one program: `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` makes llama.cpp use plain video memory (no lines
in the log; its speed was not timed here).

**Or fix 595's per-card option** (tested on the RTX 2060 + RTX 3060): [`patches/595-per-device-registry-keys.diff`](../patches/595-per-device-registry-keys.diff)
puts 615's version of that lookup into 595's `nvidia.ko` (three files of the open part, `common/inc/nv-proto.h`,
`nvidia/nv-pci.c`, `nvidia/os-registry.c`; 38 changed lines). Build it from Ubuntu's copy of the source and load it by
hand; a reboot returns to Ubuntu's module:

```bash
cp -a /usr/src/nvidia-595.99.02 ~/nv595-reg
cd ~/nv595-reg
patch -p1 < ~/vramshare/patches/595-per-device-registry-keys.diff
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
sudo systemctl stop gdm nvidia-persistenced
sudo rmmod nvidia_drm nvidia_uvm nvidia_modeset nvidia
sudo insmod nvidia.ko NVreg_RegistryDwordsPerDevice="pci=0000:04:00.0;RMForceStaticBar1=0;pci=0000:2b:00.0;RMForceStaticBar1=0;"
sudo insmod nvidia-modeset.ko
sudo insmod nvidia-uvm.ko
```

Put your own cards' addresses in the `pci=` groups (`lspci -D -d 10de::0300`). `insmod` does not read
`/etc/modprobe.d`, so the keys go on its command line. Then load VRAMShare's `nvidia-drm` as usual (if the stock one
came back with `nvidia-modeset`, `rmmod nvidia_drm` first). The reload drops what `nvidia-smi` set since boot (power
limits, locked clocks, persistence mode): if your cards need those, set them again now (`sudo nvidia-smi -pm 1`, then
`-pl` / `-lgc`); several cards at their default limits can be more than the power supply gives. Expected:
`sudo tools/bar1_probe 1 1024 11` maps `11.00 GiB` on the RTX 3060 with `NVRM lines +0`, with only the per-card
keys; giving only the 3060 a key works too, and a per-card `RMForceStaticBar1=1` for the first card still reaches it
(2 GiB on the RTX 2060). Not published as a driver branch.

**Cause:** the driver's **static BAR1**. When a card's memory window can hold all of its memory (16 GB window, 12 GB
memory), the driver maps all the memory into the window once, at load, with 2 MB pages. Not every allocation may use
that mapping (`kbusIncreaseStaticBar1Refcount_TU102` in NVIDIA's source: on 580 and 595 only memory with 2 MB pages;
615 relaxes the rule, and Vulkan's memory still does not qualify), so the driver maps Vulkan's host-visible memory into
what is left of the window: 16 - 12 = 4 GB. llama.cpp puts every buffer in host-visible video memory when Resizable
BAR is on. Once those 4 GB are used, every further attempt fails inside the driver (the log lines) and llama.cpp
quietly falls back to plain video memory. A card whose window the driver does not map statically (here the RTX 2060
with its 8 GB window for 6 GB) maps all its memory without a line.

**Why driver 595's per-card option misses one card:** 595 reads `NVreg_RegistryDwordsPerDevice` while it sets up each
card, but looks the card up in its device list before the card is added to it. Each card gets its keys only when a
later card is set up, so the last card the driver finds (here the RTX 3060 at `2b:00.0`) never gets them, and on a
machine with one GPU no card does. 580 and 615 do not have this problem: 580 adds the card first, and 615 matches the
keys against the card being set up (the fix NVIDIA shipped).

**How it was found:** seen with llama.cpp's Vulkan backend on an RTX 3060 12 GB with Resizable BAR (16 GB window) on
driver 580 and 595, with or without memory sharing; measured on 615 too, which logs fewer lines (25 per failed
allocation instead of 73).

## Boot install: after a reboot `peer_vidmem_dmabuf` is missing

**You see:** with the [boot install](glossary.md#trial-load-boot-install) ([boot-install.md](boot-install.md)) in
place, `sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` says `No such file or directory`, and the kernel log
has `nvidia_drm: unknown parameter 'peer_vidmem_dmabuf' ignored`. The desktop works as before; memory sharing does not
(the import is refused: `no common memory type`).

**What it means:** the stock `nvidia-drm` is loaded. That kernel went back to it, on purpose.

**What to do:** rebuild for every kernel, then reboot:

```bash
sudo vramshare-boot sync
sudo vramshare-boot check
```

`check` must end in `BOOT INSTALL OK` (after `vramshare=off`: `sudo vramshare-boot install --yes`). If the build fails,
its log says why; a driver release the change does not apply to stays on the stock module until VRAMShare has a
version for it ([dmabuf-drivers.md](dmabuf-drivers.md)).

**`nvidia-drm` already loaded from the initramfs:** if `journalctl -b -u vramshare-guard` says
`nvidia-drm is already loaded (from the initramfs?)`, the initramfs carries the NVIDIA driver again (a dracut setting
removed). Leave it out as in
[machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory) and reboot.

**Cause:** `vramshare-boot check` names the reason why that kernel went back to the stock module; the usual ones:

- **The driver changed outside apt** (`dpkg -i`, a `dkms` command by hand, a `.run` installer), so VRAMShare's module no
  longer matched it: the boot check (`vramshare-guard.service`) set it aside before udev loaded the driver. Its line in
  `/etc/vramshare/fallbacks.log` and `journalctl -b -u vramshare-guard` say what did not match (`version`, `vermagic`,
  a symbol's version).
- **A rebuild failed** after a kernel or driver update through apt: the new driver's source is missing
  (`/usr/src/nvidia-<version>`), the kernel's headers are missing, or the VRAMShare change does not apply to a new
  driver release. The log is `/var/lib/vramshare/sync-<kernel>.log`.
- **`vramshare=off`** was on the kernel command line once: that kernel stays on the stock module until it is turned on
  again.
- **A new kernel booted before its build**: kernels installed outside apt and its kernel hooks.

<a id="nccl-every-pair-goes-through-host-memory-only-in-a-service"></a>
## NCCL: every pair goes through system RAM, only in a service

**You see:** the NCCL fork takes VRAMShare when you run a program yourself, but the
same program started as a systemd service (or in a container) is as slow as through system RAM, and says nothing:
services often leave `NCCL_DEBUG` unset, and the fork's warning is a WARN line.

**What it means:** the user the service runs as cannot open the cards' render nodes, so the fork gets no shared memory
and sends everything through system RAM.

**What to do:** `SupplementaryGroups=render` in the service's unit (or the user in the `render` group, or the render
nodes passed into the container), then restart it. Check while it runs:

```bash
sudo awk 'NR > 3 && /^[0-9]/ {print $1, $5}' /sys/kernel/debug/dma_buf/bufinfo | sort | uniq -c
```

Expected: the fork's buffers. They are exported by `nvidia_drm`, 16 MiB each (`16777216`), one per pair and direction.
From release `v2.32.7-drmshare.2` the fork also writes the first pair without VRAMShare to standard error, once, when
`NCCL_DEBUG` is off ([nccl.md, Check that it is used](nccl.md#4-check-that-it-is-used)).

**Cause:** NVIDIA's Vulkan, which the fork uses for the memory sharing, offers [dma-bufs](glossary.md#dma-buf) (the
shared buffers) only to a process that can open the card's render node, `/dev/dri/renderD*` (group `render`, mode
0660). A desktop login gets access to the cards of its seat; a service user gets none of that.

**How it was found:** seen on three RTX 3090s, 2026-11-30: a model server running as its own user held none of
`nvidia_drm`'s buffers.

## NCCL slower in some starts than in others: the cards were idle when it started

**You see:** the same vLLM or PyTorch run is fast one time and slower the next, with nothing changed. Or NCCL's
all-reduces of 2 KB to 128 KB take two to three times longer than in another run: on two RTX 3090s, 18.5 µs at 2 KB
instead of 7.9. Right before such a start, `nvidia-smi --query-gpu=pcie.link.gen.gpucurrent --format=csv` shows `1`
for the cards.

**What it means:** NCCL planned for slow slots. When a program starts NCCL, NCCL reads how fast each card's slot runs
at that moment. A GeForce card that has nothing to do runs its slot at the lowest speed, PCIe 1.0, to save power, and
speeds up as soon as data moves. NCCL does not read it again: it plans every later call for the slow speed, for as
long as the program runs. NVIDIA's NCCL 2.32.6 and 2.32.7 do this, and so did this fork before its release
`v2.32.7-vramshare.2`, with VRAMShare, over CUDA P2P and through system RAM. In vLLM through system RAM, one of two
starts generated a single stream 17 % slower (211 against 256 tokens/s). llama.cpp starts NCCL after loading the
model, when the cards are busy, and was not hit.

**What to do:** use the fork's release `v2.32.7-vramshare.2` or newer ([nccl.md, step 1](nccl.md#1-get-the-nccl-fork-download-it-or-build-it)).
It takes the fastest speed the card and its slot allow. Expected, with `NCCL_DEBUG=INFO`, in a start on idle cards:
one line per card like `VRAMShare: GPU 0000:0b:00.0 link at 2.5 GT/s PCIe now (idle), modeled at 16.0 GT/s PCIe (its
maximum)`. `NCCL_VRAMSHARE_CURRENT_LINK_SPEED=1` brings NCCL's own reading back.

**How to check which state a run got**, with any NCCL: `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING` prints the bandwidth
NCCL assumed for each algorithm. A start on idle cards shows about 0.1 GB/s for Ring; a start on busy cards several
GB/s.

**Cause:** `src/graph/xml.cc` takes a card's link speed from NVML's current PCIe generation, and the slot's maximum
only for devices NVML does not know.

**How it was found:** on three RTX 3090s, 2026-12-01, while comparing NCCL builds: the same build was slow in one
start and fast in the next ([results](results/nccl.md#every-route-release-2)).

## NCCL: RAM shrinks after many restarts, `/dev/shm` holds `nccl-*` files

**You see:** free memory shrinks each time a program that uses the NCCL fork starts and ends, and swap fills up over
days. `ls -la /dev/shm` lists `nccl-` files of about 70 MB (`73138860` bytes) while no NCCL program runs.

**What it means:** each start left NCCL's work files behind. NCCL keeps one 70 MB shared file for each card's helper
thread and deletes it when the program closes NCCL. A program that ends without closing NCCL (Strata does, and so does
any program that is killed) left them in `/dev/shm`, which lives in RAM.

**What to do:** use the fork's release `v2.32.7-vramshare.5` or newer ([nccl.md, step 1](nccl.md#1-get-the-nccl-fork-download-it-or-build-it)):
it deletes them itself. To get the memory back now, with no NCCL program running:

```bash
rm /dev/shm/nccl-*
```

Expected: `ls /dev/shm | grep -c nccl-` prints `0`, and `free -g` shows the memory back. A reboot does the same.

**Cause:** NVIDIA's NCCL 2.32.7 makes such a file for each route that has a helper thread doing the copies: VRAMShare's,
and CUDA P2P with copy engines (`NCCL_P2P_USE_CUDA_MEMCPY=1`). Plain CUDA P2P and NCCL's own route through system RAM
make none. NCCL deletes the file's name only when every card's rank has attached to it, and a rank attaches only to the
threads that serve its own connections: with three cards, each file got one of three. Release `.5` deletes the name
right after making the file; ranks in other processes get the file through NCCL's own Unix socket instead of its name.
So nothing is left however a program ends, also when vLLM stops its worker processes. Reported to NVIDIA as
[NVIDIA/nccl#2687](https://github.com/NVIDIA/nccl/issues/2687).

**How it was found:** on three RTX 3090s, 2026-12-08: a model server restarted many times a day had left 413 files in
three days, 29 GB of RAM, with swap full. A Strata start left 6 files with release `.4` and none with `.5`; a vLLM start on VRAMShare's route left 2 with `.4`.

## NCCL: the other processes hang after one died

**You see:** one process of a job died (killed, out of memory, a crash) during an all-reduce, and in the others
`ncclCommAbort` never returns, so they cannot end. Or the others drop the dead process and carry on: after
`ncclCommShrink(..., NCCL_SHRINK_ABORT)` the call that was waiting never finishes, or after `ncclCommRevoke`
`ncclCommDestroy` never returns.

**What it means:** the fork's own small-call kernels (the one-shots, on RTX 30 cards over CUDA P2P, and the INT8
all-reduce) waited for the dead process's data with no way out, and NCCL waits for its kernels before it lets go of a
communicator. With VRAMShare's transport on, calls under 4 MiB go through a second communicator, and letting go of it
waited for the first one's stuck call; shrink and revoke stopped waiting before the fork's kernels had noticed.

**What to do:** use the fork's release `v2.32.7-vramshare.8` or newer
([nccl.md, step 1](nccl.md#1-get-the-nccl-fork-download-it-or-build-it)). Its kernels check NCCL's abort flag as
NVIDIA's own kernels do. With an older release, `NCCL_VRAMSHARE_ONESHOT=0` turns those kernels off and
`NCCL_VRAMSHARE_SPLIT_BYTES=0` the second communicator.

**How it was found:** a code review, then on two RTX 3090s, 2026-12-19: one process killed itself before its 50th
all-reduce; the other called `ncclCommAbort` 3 s later. With release `.7` the abort still waited after 30 s at
16 KiB and 512 KiB (the one-shots) and with the INT8 all-reduce; at 8 MiB (NCCL's own ring) it returned in 0.5 s.
With the fix it returned in 0.5-0.7 s in every case. A second review found the rest, tested the same way on
2026-12-20: with VRAMShare's transport and its second communicator, an 8 MiB call's abort still waited after 30 s (now
0.7 s); after a shrink, the waiting call never finished at 16 KiB, 512 KiB and with INT8 (now at once, and the shrunk
communicator sums right); after a revoke, destroying the communicator waited more than 30 s (now 0.01 s).

## One process, several cards: a CUDA graph of hundreds of NCCL calls never finishes

**You see:** a program that drives several cards from one process (`ncclCommInitAll`, or one rank per card in
threads) records many NCCL calls into one CUDA graph per card. With a few calls it works; with several hundred the
first `cudaGraphLaunch` never returns.

**What it means:** the program launches the first card's graph and only then the second's. A graph of hundreds of
calls fills the first card's queue while its calls wait for the second card, so the launch waits for room that never
comes, and the second card's graph is never launched.

**What to do:** launch each card's graph from its own thread, or run one process per card, as PyTorch and vLLM do:

```cpp
std::vector<std::thread> t;
for (int i = 0; i < nCards; i++)
  t.emplace_back([&, i] { cudaSetDevice(i); cudaGraphLaunch(graph[i], stream[i]); });
for (auto& x : t) x.join();
```

Expected: the graphs finish; VRAMShare's `ncclmp --graph` launches them this way.

**Cause:** not the fork's. On two RTX 3090s, 2026-12-19, with all-reduces of 64 KiB and the graphs launched from one
thread, NVIDIA's NCCL 2.32.6 blocked at 2,000 calls in a graph (over CUDA P2P and through system RAM alike) and the
fork from 512 to 2,000. When the second graph was launched from another thread, every call finished with every result
right; launched from one thread per card, 2,000 calls never blocked.

## Three cards: prompts behind CUDA P2P (the lanes' cut)

**You see:** with three cards, llama.cpp's prompts are about 8 % slower with VRAMShare than with NVIDIA's NCCL over
CUDA P2P, while token generation is as fast. On three RTX 3090s (an X570 board, the third card in the slot behind the
chipset): 1,580 tokens/s against 1,720 for a 512-token prompt.

**What it means:** the lanes' cut sends the prompt's sums the slower way. With `NCCL_VRAMSHARE_SPLIT_BYTES=4194304`,
calls of 4 MiB and more go by [copy engine](glossary.md#copy-engine). With a card behind the chipset, the copy engines
were up to 15 % slower there than direct mode at 4 to 16 MiB, and llama.cpp's prompt sums are 5 to 10 MiB.

**What to do:** take release `.7` or newer: in direct mode (on by itself on drivers 580 closed, 615 and 620) it uses
the cut `16777216` for three or more cards with one behind a chipset by itself. With `.6`, set
`NCCL_VRAMSHARE_SPLIT_BYTES=16777216` (with `NCCL_VRAMSHARE_DIRECT=1`). Expected: prompts as fast as with CUDA P2P
(1,690-1,720 tokens/s on those three cards), generation unchanged. Two cards keep `4194304`, also with one behind a
chipset: there the copy engines leave the cards' cores to the program. If unsure, run `llama-bench` with each value.

**How it was found:** three RTX 3090s, 2026-12-02, both values and a run with every call direct, two rounds each
([results](results/nccl.md)).

## An AMD card does not come up in a split CPU slot

**You see:** in a CPU slot that the BIOS divides into narrower ones (bifurcation, such as x4x4x4x4 for a
[splitter card](glossary.md#riser-oculink-bifurcation-splitter)), the AMD card is missing from `lspci`, or `amdgpu`
fails to start it. The kernel log (`sudo dmesg`) shows `broken device, retraining non-functional downstream link at
2.5GT/s` and `retraining failed`, or `amdgpu` gets as far as `SMC address must be 4 byte aligned`, `Timeout wait for
RLC serdes`, `ring gfx test failed (-110)`, after which the card reads as all ones (`lspci -vvv`:
`Unknown header type 7f`).

**What it means:** the card's link to the CPU does not come up, or the card drops off the bus while `amdgpu` starts
it. The card itself is fine.

**What to do:**

1. Turn on **Re-Size BAR Support** in the BIOS (with Above 4G Decoding), keep the slot at Gen3, and power the machine
   off fully before starting it again. The BIOS then gives the card its large memory window at power-on, and `amdgpu`
   does not have to move it while it starts the card. Expected: `lspci` lists the card and `sudo dmesg | grep amdgpu`
   ends with `Initialized amdgpu`.
2. If it still does not come up: another full power-off and start.
3. Try another port of the splitter: an RX 470 that got no link on two ports came up at once on a third.
4. Otherwise put the AMD card in a slot that is not split, with the BIOS lane setting at "Auto" or x16. A chipset slot
   works for storage and llama.cpp, but its memory is then read slowly
   ([below](#reading-an-amd-card-behind-the-chipset-about-05-gbs)), and an RX 400/500 card gets no ROCm there: PyTorch
   and vLLM do not see it ([below](#an-rx-400500-card-is-missing-from-pytorch-and-rocm-pci-rejects-atomics)).

Once a card has dropped off, only a full power-off brings it back; a reset from Linux did not.

**Cause:** the BIOS's Re-Size BAR setting. Every boot with it off failed: the link did not come up (at Gen3 and at
Gen2, on two ports of the splitter and in the slot itself), or, the one time it did, the card stopped answering within
about 50 ms of `amdgpu` enlarging its memory window itself. With it on, every boot worked while one other card shared
the splitter. With three other cards on the splitter, the RX 470 got no link on two of its ports in four boots
(also after setting the slot to Gen2 and back to Gen3), and came up at once on the third. NVIDIA cards linked on the
same ports either way. Why the setting also decides whether the link comes up at power-on, and why those two ports
failed, is not known.

**How it was found:** a Radeon RX 470 on the test rig's B550 board, slot split x4x4x4x4: five boots in four places at
Gen3 and two at Gen2, all with Re-Size BAR off; then two with it on, both of which worked (2026-12-07 and 2026-12-09).
On 2026-12-10, beside a Tesla V100, an RTX 3080 and a Radeon RX 6800 XT on the same splitter: no link on ports 1 and
2 in four boots, the card itself fine (its fan ran, and it came up in the chipset slot and then on port 4). It came up at
x16 in the same slot with the lane setting at "Auto" ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb), and
[on the split slot](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).

<a id="two-amd-cards-of-two-families-a-rank-finds-no-card-or-the-bridge-does-not-load"></a>
## Two AMD cards of two families: a rank finds no card, or the bridge does not load

**You see:** a job with an RX 400/500 card beside a newer AMD card (an RX 6800 XT, say), each in its own image,
stops at the start. The RX 400/500 rank prints `no ROCm-capable device is detected` or PyTorch's
`No CUDA GPUs are available`; or a rank prints `device kernel image is invalid`; or `group_test: error while loading
shared libraries: libamdhip64.so.7: cannot open shared object file`.

**What it means:** each image's ROCm sees only the cards it supports, and each image needs the bridge built in it.

**What to do:** use `examples/run-group.sh` from this repository as it is now. It gives each card's container only
that card, and each card the bridge built in its image. Build the AMD side once in each image
([the bridge's build](../tools/amd/nccl-bridge/README.md#build)): `build-hip-gfx803` in the gfx803 image, `build-hip`
in AMD's. Expected: `... checks, 0 failed` from every rank, and rank 0 says the AMD cards talk among themselves through
system RAM.

**Cause:** with every card visible, AMD's ROCm image skips the RX 400/500 card, so the newer card becomes its device 0
whatever ROCm's order outside; this project's gfx803 image finds no card at all beside the newer one. A bridge built in
one image links that image's ROCm library, which the other image keeps elsewhere, and has code only for the chips it was
built for.

**How it was found:** the test rig, 2026-12-10, a Radeon RX 470 and an RX 6800 XT beside an RTX 3080: each message
in turn, then every check right on all three cards
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080)).

<a id="an-rx-400500-card-is-missing-from-pytorch-and-rocm-pci-rejects-atomics"></a>
## An RX 400/500 card is missing from PyTorch and ROCm: PCI rejects atomics

**You see:** a Radeon RX 470, 480, 570 or 580 works for Vulkan (`vulkaninfo` lists it, llama.cpp runs on it), but
PyTorch, vLLM and `rocminfo` do not see it. The kernel log (`sudo dmesg | grep -E "kfd|atomic"`) shows
`PCIE atomic ops is not supported` and `kfd kfd: skipped device 1002:67df, PCI rejects atomics`.

**What it means:** ROCm uses these cards only when the slot passes on PCIe atomic operations, and this slot does not.
The card is fine.

**What to do:** move the card to a slot wired to the CPU. Expected: `sudo dmesg | grep kfd` shows `added device` for
it, and `rocminfo` lists a `gfx803` agent. In a chipset slot the card still serves as storage and for llama.cpp.

**Cause:** an RX 400/500 card (`gfx803`) needs PCIe atomics for ROCm's compute side; the chipset slot of an AMD B550
board does not route them (`lspci -vv` on the chipset's port: `AtomicOpsCap: Routing-`). A Radeon RX 6000 card does
not need them and works in the same slot.

**How it was found:** the test rig's B550 board, 2026-12-10: an RX 470 in the chipset slot was skipped; on a CPU port
of the splitter in the next boot it was added. The RX 6800 XT in the same chipset slot was added
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080)).

## The NVIDIA card's copies into an AMD card's memory run at system-RAM speed

**You see:** an NVIDIA card imports an AMD card's memory without an error, and the data is right. But the copies run
at the speed of system RAM, and the AMD card's own work on that buffer becomes very slow (from about 190 GB/s to
1-1.5 GB/s on a Radeon RX 470). As root, `cat /sys/kernel/debug/dri/*/amdgpu_gem_info` lists the buffer as `GTT`, not
`VRAM`.

**What it means:** `amdgpu` moved the buffer from its video memory to system RAM, which it does for any device that
does not say it can take another card's memory. NVIDIA's driver does not say so.

**What to do:** load `amdgpu_nv_peer` before the program starts ([docs/amd.md](amd.md#try-it), step 3). The buffer
then stays in video memory (`VRAM VISIBLE pin count 1`).

**Cause:** `amdgpu` hands out video memory only to importers that set the kernel's `peer2peer` flag, and only a part
of the kernel reserved for GPL-licensed drivers can set it. NVIDIA's closed driver is not allowed to use that part.
`amdgpu_nv_peer` sets the flag for NVIDIA cards; `amdgpu` still checks that the two cards can reach each other.

**How it was found:** an RTX 3080 importing a Radeon RX 470's memory on NVIDIA's closed driver 580, 2026-12-07
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb)).

## An AMD card cannot use an NVIDIA card's memory: `Not enough memory for command submission`

**You see:** an AMD card imports an NVIDIA card's video memory through Vulkan without an error. Its first copy then
fails: the kernel log fills with `amdgpu ...: [drm] *ERROR* Not enough memory for command submission!`, and the
program ends with `VK_ERROR_DEVICE_LOST`. The AMD card works again for the next program.

**What it means:** NVIDIA's own `nvidia-drm` does not hand its video memory to another device.

**What to do:** load VRAMShare's `nvidia-drm` with `peer_vidmem_dmabuf=1` ([the guide](guide.md)). The AMD card then
reads and writes the NVIDIA card's memory. A reboot brings NVIDIA's own module back unless the
[boot install](guide.md#10-load-it-at-every-boot) is in place: check with `cat
/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` (expected: `Y`).

In llama.cpp's tensor parallel with VRAMShare the same shows as `radv/amdgpu: Not enough memory for command
submission.` and `device lost on Vulkan0` (the AMD card) at the first token.

**With VRAMShare's `nvidia-drm` loaded, one case still does it:** `llama-perplexity` with `GGML_VK_ALLREDUCE_P2P=1` at
its default 2,048-token batches, on an RTX 3080 + Radeon RX 6800 XT. The kernel log then also shows `[nvidia-drm] ...
Failed to map NvKmsKapiMemory` many times. The cause is not found yet. Run it with `-b 512`: it then finishes, with the
same perplexity as llama.cpp's own path. `llama-server`, `llama-bench` and `llama-batched-bench` did not hit it.

**With VRAMShare's `nvidia-drm` loaded, more NVIDIA memory than the AMD card's GTT does it too.** amdgpu counts memory
it imports from another card against its GTT, which Linux sizes from system RAM: `cat
/sys/class/drm/card*/device/mem_info_gtt_total` (bytes; 3,670 MiB on a machine with 8 GB). One program can use about
that much of the NVIDIA card's memory at once, a little less, since the AMD card's own work takes GTT too. Share less
at a time, or use a machine with more RAM. `amdgpu.gttsize` raises the limit, but GTT also holds real system RAM:
not on a small machine.

**How it was found:** a Radeon RX 470 importing an RTX 3080's memory on NVIDIA's closed driver 580, 2026-12-07
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb)); in llama.cpp the same day, after a reboot that brought
NVIDIA's module back ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp)). The
`llama-perplexity` case: an RTX 3080 + Radeon RX 6800 XT, Qwen3.8-27B, 2026-12-10, on both the current patch and the
older llama.cpp copy. The GTT case: a Radeon RX 6800 XT importing an RTX 3090's memory on a machine with 8 GB of RAM,
2026-12-11: 3 GiB worked, 3.5 and 4 GiB did not.

## An AMD card's big copy into or out of an NVIDIA card: `ring gfx timeout`, `device wedged`

**You see:** an AMD card copies a large amount into or out of an NVIDIA card's memory, and the program ends with
`VK_ERROR_DEVICE_LOST`. The kernel log says `amdgpu ...: ring gfx_0.0.0 timeout`, then `Ring gfx_0.0.0 reset succeeded`
and `device wedged, but recovered through reset`.

**What it means:** amdgpu resets any GPU job that runs longer than 10 seconds. Between two cards a copy can be slow (an
AMD card behind the chipset, for one), so a single job of tens of gigabytes passes that limit.

**What to do:** copy in smaller jobs: a few hundred megabytes each stays far below 10 seconds even at 1 GB/s.
`tools/amd/xv_dmabuf` does so since 2026-12-11. The card works again after the reset.

**How it was found:** a Radeon RX 6800 XT behind the chipset copying 2 GiB into an RTX 3090's memory eleven times in
one job (`xv_dmabuf` before that change), 2026-12-11. An RX 470 froze the whole machine in a 1 GiB copy into an RTX
3080 ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)): likely the same limit, not
retried.

## Reading an AMD card behind the chipset: about 0.5 GB/s

**You see:** an NVIDIA card on CPU lanes reads an AMD card's memory at about 0.5 GB/s, whatever the size of each
read, and a single read takes about 4.5 microseconds. Writes into the AMD card run at full speed.

**What it means:** the AMD card sits behind the board's chipset, and reads aimed at a card there come back slowly.

**What to do:** move the AMD card to a slot wired to the CPU. The NVIDIA card can go behind the chipset instead: reads
made by a card there run at full speed. On the test rig this took the RX 470's reads from 0.55 to 2.9 GB/s, the speed
of system RAM.

**Cause:** the chipset path limits how many reads can be on their way at once: about 2.4 KB at 4.5 microseconds each.

**How it was found:** a Radeon RX 470 in the test rig's chipset slot, an RTX 3080 on CPU lanes, then the two swapped,
2026-12-07 ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb)).

## llama.cpp with an AMD card: generation crawls at about 5 tokens a second

**You see:** llama.cpp runs a model across an NVIDIA card and an AMD card without an error, but generates at a few
tokens per second. The AMD card's `mem_info_gtt_used` (in `/sys/class/drm/card*/device/` of the AMD card) grew by
hundreds of MB or more after the start.

**What it means:** the AMD card ran out of video memory. Its driver then places the rest in system RAM (GTT) instead
of failing, and every use of that part crosses the slot.

**What to do:** give the AMD card less. Set the split by hand, the NVIDIA card first: `-ts 4,1` for 12 GB beside 4 GB,
`-ts 5,1` if it still grows. A shorter context (`-c`) or a quantized context cache (`-ctk q8_0 -ctv q8_0`) also leaves
it more room. [The check](amd.md#both-cards-stock-llamacpp), step 4.

**Cause:** without `-ts`, llama.cpp splits by the free memory each card reports. On the test machine CUDA reported
only about 6 GB free on the idle RTX 3080, so the RX 470 got about 40 % of the model. Why CUDA reported that is not
known yet.

**How it was found:** an RTX 3080 and a Radeon RX 470, Qwen3.8-27B, 2026-12-07: 5 tokens per second without `-ts`,
28 with `-ts 11,2` ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp)).

## llama.cpp tensor parallel with an AMD card: generation falls to a third after a long prompt

**You see:** llama.cpp with `-sm tensor` on Vulkan, an AMD card among the cards, generates at full speed after short
prompts. After one prompt of a few hundred tokens or more, generation drops (49 → 16 tokens per second on an RTX 3080 +
RX 6800 XT) and stays low, even for later short prompts. `llama-bench` does not show it: it generates without a prompt
first.

**What it means:** a bug in llama.cpp itself, not a limit of the cards or of system RAM. llama.cpp's tensor parallel
adds the cards' sums in a buffer in system RAM that grows to the largest exchange and never shrinks. On an AMD card
the kernel driver re-checks every page of that buffer each time llama.cpp sends the card work, a few hundred times per
generated token.

**What to do:** update llama.cpp. Its own fix is in since 2026-12-10
([PR #34027](https://github.com/ggml-org/llama.cpp/pull/34027): with an AMD card among the cards, the sums go through
memory each card allocates itself instead of system RAM imported into the cards). For a llama.cpp from before that
date: the patch `vulkan-allreduce-host-shrink` of
[Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp/patches/vulkan-allreduce-host-shrink)
shrinks the buffer back after the prompt, or split by layer (llama.cpp's default), which does not use the buffer. The
bug was [issue #33332](https://github.com/ggml-org/llama.cpp/issues/33332).

**How it was found:** an RTX 3080 and a Radeon RX 6800 XT, Yi-1.5-6B f16, 2026-12-10: after a 3,000-token prompt in
`llama-server`, 16 tokens per second without the patch, 47 with it, 47-48 with llama.cpp's fix; `bpftrace` showed the driver's page checks taking
over half of each second ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
Earlier comparisons with the Radeon RX 470 measured stock tensor parallel with this bug.

## vLLM on a Radeon RX 6000 generates at a third of llama.cpp's speed

**You see:** vLLM runs on a Radeon RX 6800, 6800 XT or 6900 XT (this project's build for `gfx1030`), the answers are
right, but it generates far slower than llama.cpp on the same card (Yi-1.5-6B f16: 11 tokens per second against 35).

**What it means:** almost all of each step goes to matrix multiplies, and the kernels rocBLAS picks for this chip are
made for big matrices, not for the single row of a generated token: about 120 GB/s of the card's 512.

**What to do:** turn on PyTorch's TunableOp, which times the available kernels for each matrix shape once and keeps
the fastest. With `run-pair.sh` or `run-group.sh`: `AMD_TUNABLEOP=1`. Elsewhere, in the AMD side's environment:
`PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 PYTORCH_TUNABLEOP_FILENAME=<a folder you keep>/tunableop.csv`.
The first run with a new model tunes (its first prompt took a minute here); later runs read the file. Lines like
`rocblaslt error: Cannot read ... TensileLibrary_lazy_gfx1030.dat` during tuning are harmless: hipBLASLt has no kernels
for this chip, and rocBLAS's are used.

**How it was found:** an RX 6800 XT, 2026-12-10: a profile put 95 % of the time in `aten::mm`; with TunableOp,
Yi-1.5-6B generated 30 tokens per second alone (11 before) and 49 across an RTX 3080 and this card (29 before), with
the same tokens ([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)).

## The machine runs out of memory when a model sits idle on an AMD card

**You see:** with a model loaded on an AMD card, the machine slows down and stops answering, often a few seconds after
the model finished loading (llama.cpp compiling its shaders) or during a pause between prompts. After a restart,
`journalctl -b -1 -k | grep -i "out of memory"` shows `Out of memory: Killed process`. While it happens, the AMD card's
`mem_info_gtt_used` (in `/sys/class/drm/card*/device/`) grows as its `mem_info_vram_used` falls.

**What it means:** an idle AMD card suspends itself after about 5 seconds to save power, and `amdgpu` first copies
everything in its video memory into system RAM (and back when it wakes). When the model on the card is bigger than the
free system RAM, the machine runs out of memory.

**What to do:** keep the card awake while a model is on it, until the next reboot:

```bash
D=$(dirname $(grep -ls 0x1002 /sys/class/drm/card*/device/vendor | head -1))
echo on | sudo tee $D/power/control
```

Expected: `cat $D/power/runtime_status` stays `active` when idle. The kernel option `amdgpu.runpm=0` does the same for
good. With enough free RAM the machine survives, but every pause still moves the whole model out and back: keep the
card awake there too.

**How it was found:** a Radeon RX 6800 XT 16 GB on a machine with 8 GB of RAM, Qwen3.8-27B (10-14 GB on the card) in
llama.cpp, 2026-12-09: the machine stopped answering twice; with the card awake the same runs went through, and a
0.6 GB model showed the move: 687 MiB from video memory to system RAM 5 seconds after it went idle
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)).

## Wrong results card to card with an RX 6000 or newer

**You see:** the NCCL bridge's test (`xccl_test`) or `examples/torch_check.py` reports wrong values, from calls of
about 4 MB up, with `XCCL_TRANSPORT=vram` or `vram2`; the same through system RAM (`host`) is right. The AMD card is a
Radeon RX 6000 or newer.

**What it means:** this AMD card caches its writes into the NVIDIA card's memory and sends them on later, out of order,
some after the signal that says the data is there. `amdgpu_nv_peer` maps that memory uncached for these cards, but
only when it was built with `pahole`; built without it, it says `built without BTF (pahole)` when it loads.

**What to do:** install `pahole` and rebuild the module:

```bash
sudo apt install dwarves
make -C tools/amd clean && make -C tools/amd
sudo rmmod amdgpu_nv_peer; sudo insmod tools/amd/amdgpu_nv_peer.ko
sudo dmesg | grep amdgpu_nv_peer | tail -3
```

Expected: `imports of NVIDIA VRAM mapped uncached (gmc_v10_0_get_vm_pte)` (or `gmc_v11_0`, or `gmc_v12_0` on an RX 9000
or Radeon AI PRO R9700). Then the test passes on every route.

**How it was found:** a Radeon RX 6800 XT with an RTX 3080, 2026-12-09: 61 to 189 of the test's 1,106 checks failed on
`vram` and `vram2`, 0 on `host`; with the uncached mapping 0 on every route
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)). An RX 400/500 does not need it.
A reader's Radeon AI PRO R9700 (RX 9000 family) showed the same until the module covered that family too
(2026-12-11, [report](../reports/ryzen9-9950x_am5_radeon-ai-pro-r9700_rtx3090ti.md#r9700-rtx-3090-ti)).

## PyTorch 2.15 beside an older PyTorch: both sides wait at the start

**You see:** PyTorch 2.15 on the AMD card (AMD's ROCm image) and PyTorch 2.14 on the NVIDIA card, `nccl` backend through
this repository's library: both sides wait at the first collective; then the NVIDIA side reports `bootstrap socket ...
Connection timed out` and the AMD side `Failed to recv, got 0 bytes` from `ProcessGroupNCCL2`.

**What it means:** PyTorch 2.15 starts its NCCL group a new way (`nccl2`), which 2.14 does not follow.

**What to do:** set `TORCH_DIST_USE_NCCL2=0` on both sides; `run-pair.sh` does. It keeps 2.15 on the classic group,
which both versions have. PyTorch 2.16 has only the new group and ignores the setting. With 2.16 on either side this
library was not run yet: keep both sides on 2.15 or older until it was.

**How it was found:** an RX 6800 XT with AMD's `rocm/pytorch` ROCm 10.2 / PyTorch 2.15 image beside PyTorch 2.14.1 on an
RTX 3080, 2026-12-09; with the setting, 471 of 471 operations right on both sides.

## A Maxwell card (Tesla M40): PyTorch's NCCL stops at the start

**You see:** a PyTorch job with the `nccl` backend on a Maxwell card such as a Tesla M40 stops before its first step:
`DistBackendError: NCCL error ... unhandled cuda error` and `Cuda failure 'operation not supported'`; with
`NCCL_DEBUG=INFO`, `init.cc:519 NCCL WARN Cuda failure 'operation not supported'`. With NVIDIA's newer NCCL (the
`nvidia-nccl-cu12` 2.32 package) it gets further and stops at the first exchange: `Cuda failure 'named symbol not
found'` from `ncclLaunchKernel`.

**What it means:** two things keep NCCL off the card. NCCL 2.23 to 2.31 (PyTorch 2.14 ships 2.29.3) set up a CUDA
memory pool when they start, and a Tesla M40 has none (its driver reports `MEMORY_POOLS_SUPPORTED = 0`); NCCL 2.32.3
and later check first and do without. And NVIDIA's own builds of NCCL carry code for Pascal and newer cards only.

**What to do:** build NCCL 2.32.3 or newer for your cards with a CUDA 12 toolkit (CUDA 13 no longer builds for
Maxwell), and start PyTorch with it in place of its own. Your cards' numbers (`5.2` for a Tesla M40, `6.0` for a Tesla
P100):

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

One `-gencode` for each number, here a Tesla M40 and a Tesla P100:

```bash
git clone --depth 1 -b v2.32.7-1 https://github.com/NVIDIA/nccl.git ~/nccl-maxwell
cd ~/nccl-maxwell
make -j8 src.build NVCC_GENCODE="-gencode=arch=compute_52,code=sm_52 -gencode=arch=compute_60,code=sm_60"
```

With Ubuntu's CUDA package (`nvidia-cuda-toolkit`) instead of NVIDIA's, add `CUDA_HOME=/usr
CUDA_LIB=/usr/lib/x86_64-linux-gnu` to the `make` line; if `nvcc` stops at the compiler, see
[CUDA 12 on Ubuntu 26.04](#cuda-12-on-ubuntu-2604-unsupported-gnu-version-or-exception-specification-is-incompatible).
Then start every process of the job with the new library loaded first:

```bash
LD_PRELOAD=~/nccl-maxwell/build/lib/libnccl.so.2 python3 train.py
```

Expected, with `NCCL_DEBUG=INFO`: `NCCL version 2.32.7` and `CUDA memory pools are not supported on device 0; using
synchronous allocations`, then the job runs. `torch.cuda.nccl.version()` keeps printing the version PyTorch was built
with. Without NCCL, a Maxwell card trains through PyTorch's `gloo` backend or VRAMShare's library.

**How it was found:** a Tesla M40 24GB beside a Tesla P100 on a reader's machine lent to me (NVIDIA 580.196.07,
PyTorch 2.14.1+cu126), 2026-12-18 ([the report](../reports/ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md)). The bundled NCCL 2.29.3 stopped at `init.cc:519`,
the line that creates the memory pool; NVIDIA's 2.32.7 got past it and stopped at the first all-reduce (its library
holds code for sm_60 to sm_120). NCCL v2.32.7-1 built for sm_52 alone (Ubuntu's CUDA 12.4, 282 s on 12 threads) ran
on the M40, with NVIDIA's 2.32.7 in the Tesla P100's process: a 64 MiB all-reduce came out right, and a small DDP job
left the weights identical on both cards. One build for both cards (two `-gencode`s) was not tried.

## The NVIDIA card cannot import an AMD buffer: `VK_ERROR_OUT_OF_DEVICE_MEMORY`

**You see:** a program shares an AMD card's video memory with an NVIDIA card through Vulkan (a dma-buf), and the
NVIDIA card's import fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY`, although its memory is far from full. In llama.cpp
the shared-memory sums then fall back to system RAM (`P2P all-reduce buffers failed, using host memory`).

**What it means:** NVIDIA's Vulkan driver imports an AMD card's buffer only when its size is a whole multiple of
64 KiB.

**What to do:** in llama.cpp, use this repository's copy at its newest commit
([how](amd.md#vramshares-tensor-parallel-for-long-chats)): it rounds the shared buffers up. In your own program,
round each exported buffer up to a multiple of 65,536 bytes.

**How it was found:** an RTX 3080 importing a Radeon RX 470's buffers on NVIDIA's closed driver 580, 2026-12-07:
16, 32, 80 and 132 KiB refused, 64, 128, 192 KiB and 2 MiB imported. The other way, the AMD card importing the NVIDIA
card's memory, took any size
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp)).

## The machine freezes while llama.cpp loads a model larger than the cards and RAM

**You see:** while llama.cpp loads or starts a model, the machine stops answering: the desktop and ssh hang for many
minutes. Then llama.cpp is gone (exit code 137, "Killed"), and the machine answers again.

**What it means:** the part of the model left for the CPU did not fit in RAM. llama.cpp copies that part into its
own memory by default ("repack"), so it must fit in RAM. The machine swapped until Linux's out-of-memory daemon
stopped llama.cpp.

**What to do:** keep the CPU's part smaller than your free RAM. Put more of the model on the cards (a second card
helps), or take a smaller model file. To look at the limit without freezing the machine, start llama.cpp inside a
memory cap: `sudo systemd-run --scope -p MemoryMax=6G -p MemorySwapMax=0 ...`; it is then stopped at once instead.

**How it was found:** Qwen3.8-27B UD-Q5_K_S (17.5 GiB) on an RTX 3080 alone with 8 GB of RAM, 2026-12-07: twice
unreachable for about 15 minutes. With a Radeon RX 470 holding part of it, it ran
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp)).

## PyTorch or vLLM across an NVIDIA and an AMD card stops or fails

**You see**, and what to do, for PyTorch or vLLM run across an NVIDIA and an AMD card with this repository's NCCL
bridge ([the steps](amd.md#pytorch-and-vllm-across-both-cards)):

- **vLLM starts on both cards, then both wait without a message.** The two sides look for each other in different
  places. vLLM keeps socket files in `/tmp`, and a container has its own `/tmp`. vLLM also picks the hand-over between
  pipeline stages per vendor, and the two sides pick differently. Start both with `examples/run-pair.sh`, which sets
  `VLLM_RPC_BASE_PATH` to one folder and `VLLM_PP_TRANSPORT=nccl` on both. In your own launcher, set both on both sides.
- **`VRAMShare's nvidia-drm is not loaded (no peer_vidmem_dmabuf=Y)`.** `XCCL_TRANSPORT=vram` asked for VRAMShare's
  lane, and VRAMShare's `nvidia-drm` change is not loaded. Leave `XCCL_TRANSPORT` at `auto`: the data then goes through
  system RAM. Or load VRAMShare's `nvidia-drm` first ([guide](guide.md)).
- **`hipErrorLaunchOutOfResources` on a 4 GB AMD card, on a long prompt.** vLLM filled the card, and the attention
  kernel found no room for its work space. Pass `--max-batched 1024 --blocks 128` to `vllm_pair.py`; in your own
  program, `max_num_batched_tokens=1024` and `num_gpu_blocks_override=128`.
- **`a transfer timed out waiting for the peer (XCCL_TIMEOUT)`.** One side waited 300 seconds for the other. Look at
  the other side's output first: on a Radeon RX 400/500 the first start compiles its kernels for minutes, and on an
  RX 6000 the first vLLM run of a big model with `AMD_TUNABLEOP=1` tunes without a message (Qwen3-32B-AWQ: 12
  minutes). `XCCL_TIMEOUT=0` waits for ever; `examples/run-pair.sh` and `run-group.sh` pass it to both sides.
- **`run-group.sh: the job's memory peak ... of MEM_TOTAL ..., out-of-memory kills: 1`, and the job's processes
  stopped.** The ranks together needed more system RAM than `MEM_TOTAL`. vLLM processes take most: three of them
  needed about 7 GB on a machine with 8 GB of RAM. Let the job use some swap beside its cap with `MEM_SWAP`, e.g.
  `MEM_SWAP=3G` (the machine needs that much free swap: `free -m`); the cap still stops a job that outgrows both.
- **PyTorch's own pipelining (`torch.distributed.pipelining`) waits at its first step, and ten minutes later the AMD
  side says `retrieving ncclUniqueId from [0] via c10d key-value store by key '0' ... wait timeout`.** The two sides
  run different PyTorch versions. From 2.15 on, pipelining starts with an all-reduce among the ranks that 2.14 never
  joins (AMD's PyTorch image has 2.15; the NVIDIA side may have 2.14). Run every card on one PyTorch version: on an
  RX 6000, the image that `tools/vllm-rocm-build` of [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/tools/vllm-rocm-build) makes has 2.14 with this card's kernels (`AMD_IMAGE=` it). On 2.14 the NVIDIA
  side's Python also needs NumPy (`Numpy is not available` otherwise). `examples/frameworks_check.py pipeline` compares
  the versions first and says so at once.
- **vLLM with tensor parallel: the NVIDIA side says `a transfer timed out waiting for the peer`, and ten minutes later
  the AMD side says `retrieving ncclUniqueId from [0] via c10d key-value store ... wait timeout`.** vLLM built for ROCm
  gathers results (first at the first logits) through PyTorch's own process group, which starts a second communicator;
  vLLM built for CUDA gathers through its own NCCL wrapper and never joins it. Pipeline parallel is not affected. The
  fix is one condition in vLLM's `vllm/distributed/device_communicators/cuda_communicator.py`, in `all_gather`: the
  line `if current_platform.is_rocm():` becomes
  `if current_platform.is_rocm() and os.environ.get("VLLM_ROCM_ALL_GATHER_PYNCCL", "0") != "1":` (with `import os` at
  the top), so the AMD side uses the wrapper too when that variable is 1. `examples/run-pair.sh` and `run-group.sh` set
  it on both sides; a vLLM without the change ignores it and stops as above. The change as a patch for vLLM 0.35.0,
  also for an installed one (`patch -p1 -d <site-packages> < 0001-...patch`):
  `vllm-project/vllm/next/other-chips/0001-...` of
  [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/vllm-project/vllm).
  This project's RX 400/500 image has the same change for its chip already.

**How it was found:** an RTX 3080 and a Radeon RX 470 on the test machine, 2026-12-09
([report](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb-pytorch-and-vllm-across-both-cards)); the tensor-parallel stop
with an RTX 3080 and a Radeon RX 6800 XT (vLLM 0.35 built for `gfx1030`), 2026-12-10.

## CUDA 12 on Ubuntu 26.04: `unsupported GNU version` or `exception specification is incompatible`

**You see:** building for a Tesla V100, a GTX 10 or an older card with CUDA 12.9 (CUDA 13 dropped those cards) on
Ubuntu 26.04 stops with `#error -- unsupported GNU version! gcc versions later than 14 are not supported`. Once that is
past, it stops again with `error: exception specification is incompatible with that of previous function "cospi"`
(also `cospif`, `sinpi`, `sinpif`, `rsqrt`, `rsqrtf`), in `/usr/include/x86_64-linux-gnu/bits/mathcalls.h`.

**What it means:** CUDA 12.9 is older than Ubuntu 26.04's compiler (gcc 15) and C library (glibc 2.43).

**What to do:** build CUDA's part with gcc 13, which Ubuntu 26.04 has (`sudo apt install g++-13`):

```bash
export NVCC_CCBIN=/usr/bin/g++-13
```

For CMake projects add `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13`. For the second error, mark those six functions
in CUDA's own header as the C library does, after a backup:

```bash
f=/usr/local/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h
sudo cp $f $f.orig
sudo sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(sinpi|sinpif|cospi|cospif|rsqrt|rsqrtf)\((double|float) x\));/\1 noexcept (true);/' $f
grep -c 'noexcept (true);' $f
```

Expected: `6`. The build then goes through. Found building llama.cpp for a GTX 1070 Ti
([results](../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_gtx1070ti-chipset.md#rtx-3060--gtx-1070-ti-b550-nvidias-closed-driver-580-llamacpps-prompts-on-the-newer-card-works)).

<a id="installing-driver-620-apt-stops-nvidia-kernel-common-620-conflicts-nvidia-kernel-common"></a>
## Installing driver 620: apt stops, `nvidia-kernel-common-620 Conflicts nvidia-kernel-common`

**You see:** `sudo apt install -y nvidia-driver-620-open` ([guide step 5](guide.md#5-install-the-driver)) stops with:

```
E: Unable to satisfy dependencies. Reached two conflicting assignments:
...
nvidia-kernel-common-620:amd64 Conflicts nvidia-kernel-common [selected nvidia-kernel-common-580:amd64=580.178.04-...]
```

(with `580` or the number of another driver branch).

**What it means:** another driver is installed and its packages are held (`apt-mark showhold` lists them). apt does
not replace a held package, and the 620 packages cannot sit beside the old ones.

**What to do:** release the old packages, then install 620 and remove them in one command, looking first with
`apt-get -s`. For `580` (put in the number `apt-mark showhold` printed):

```bash
dpkg -l | awk '/^(ii|hi)/ && $2 ~ /-580/ {print $2}' | xargs sudo apt-mark unhold
```

```bash
apt-get -s install nvidia-driver-620-open $(dpkg -l | awk '/^(ii|hi)/ && $2 ~ /-580/ {print $2 "-"}')
```

Every `Remv` line must name a 580 package, every `Inst` line a 620 one. Then the same line for real, with
`sudo apt install -y` in place of `apt-get -s install`. `dpkg -l` marks held packages `hi`, not `ii`: a pattern with
`/^ii/` alone finds none of them, and the install stops the same way again.

**How it was found:** an AI agent setting up my RTX 3060 + RTX 3090 test rig with the P2P guide, from NVIDIA's closed
580.178.04 with its 21 packages held.

<a id="a-build-or-vllms-first-start-picks-ubuntus-older-cuda-124"></a>
## A build or vLLM's first start picks Ubuntu's older CUDA 12.4

**You see:** one of these, on a machine with NVIDIA's CUDA 13 toolkit in `/usr/local/cuda-13.5`:

- vLLM's first start stops with `RuntimeError: Engine core initialization failed`. Further up its log, FlashInfer's
  build of its `sampling` code runs `/usr/bin/nvcc` and fails with `nvcc fatal   : Unknown option
  '--compress-mode=size'`.
- CMake stops while it checks the CUDA compiler: `ptxas fatal : Value 'sm_52' is not defined for option 'gpu-name'`,
  with `Compiler: /usr/bin/nvcc`.
- Or the build goes through, but `ldd` shows the program using `libcudart.so.12` and `libcublas.so.12` from
  `/usr/lib/x86_64-linux-gnu`, where CUDA 13.5's are `.so.13` in `/usr/local/cuda-13.5`.

**What it means:** Ubuntu's own `nvidia-cuda-toolkit` package (CUDA 12.4) is installed beside CUDA 13. Its `nvcc` sits
in `/usr/bin` and its libraries in the system's library folder, where builds look first. To check:

```bash
dpkg -l nvidia-cuda-toolkit | grep -E '^(ii|hi)'; /usr/bin/nvcc --version | tail -1
```

**What to do:** point everything at CUDA 13. For vLLM, in the shell that starts it:

```bash
export CUDA_HOME=/usr/local/cuda-13.5 PATH=/usr/local/cuda-13.5/bin:$PATH
```

For a CMake build (llama.cpp), start from an empty build folder and add both of these:

```bash
-DCUDAToolkit_ROOT=/usr/local/cuda-13.5 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc
```

Check: `ldd` on `libggml-cuda.so` lists `libcudart.so.13`. Or remove Ubuntu's 12.4 if nothing else needs it:
`sudo apt remove nvidia-cuda-toolkit`. (Building the NCCL fork with Ubuntu's toolkit on purpose is a different case:
[nccl.md](nccl.md) has its settings.)

**Over SSH, or under `sudo`:** a line in `~/.bashrc` that puts CUDA 13 first works only in a terminal you type in.
Commands sent one at a time over SSH (an AI agent on another computer) skip `~/.bashrc`, and `sudo` sets a `PATH` of
its own: in both, plain `nvcc` is Ubuntu's 12.4 again. Put `export PATH=/usr/local/cuda-13.5/bin:$PATH;` in front of
each SSH command, and name the compiler for `sudo` commands by its full path.

**How it was found:** on the test rig, building llama.cpp and starting vLLM 0.34.0 for an RTX 3060 + RTX 3090
measurement of CUDA P2P (the P2P guide's
[report](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx3090-chipset.md)).

## The NVIDIA card cannot use an Intel Arc card's memory: `no common memory type`, `Operation not supported`

**You see:** an NVIDIA card beside an Intel Arc card. The copy test (`xv_dmabuf`) with the NVIDIA card copying into
the Arc card's memory ends with `cannot import the dma-buf: no common memory type` and `FAIL`. A CUDA program or
VRAMShare's park library says `did not import the dma-buf (/dev/dri/renderD128: Operation not supported)`.
llama.cpp's shared-VRAM patch still runs, and its log says `one-way imports`. The other direction, the Arc card
using the NVIDIA card's memory, works.

**What it means:** Intel's driver `xe` refused to hand its video memory to the NVIDIA card.

**What to do:** load `xe_nv_peer` before the program starts ([docs/arc.md](arc.md#try-it), step 4). If it is
loaded and the import still fails, check that Resizable BAR is on for the Arc card (the same page, step 2). On an
Intel Core CPU this direction cannot work: Linux lets one card read another card's memory through the CPU only on
AMD's Zen CPUs.

**Cause:** like `amdgpu`, `xe` hands out video memory only to importers that set the kernel's `peer2peer` flag, and
NVIDIA's closed driver is not allowed to set it. `xe_nv_peer` sets it for NVIDIA cards; `xe` still checks that the two
cards can reach each other.

**How it was found:** an Arc B580 beside a Tesla P100 on an AMD Ryzen 5 5500, 2026-12-17 ([docs/arc.md](arc.md)).

## `xe_nv_peer`: cannot probe xe_dma_buf_attach

**You see:** `sudo insmod tools/intel/xe_nv_peer.ko` returns an error, and `sudo dmesg | tail` says
`xe_nv_peer: cannot probe xe_dma_buf_attach (is xe loaded?)`.

**What it means:** the module found no function of that name in the running kernel. Either the Arc card runs on the
older driver `i915` (Arc A770, A750, A380 and other Alchemist cards), or `xe` is not loaded, or a newer kernel renamed
the function.

**What to do:** check which driver the card uses: `lspci -k -d 8086: | grep -A3 -E "VGA|Display"` says `Kernel driver
in use: xe` or `i915`. With `i915` the NVIDIA card cannot use the Arc card's memory at all ([docs/arc.md](arc.md),
"Will it work with my Intel card?"); the Arc card using the NVIDIA card's memory needs no module. With `xe` loaded and
the message still there, open an issue with your kernel version (`uname -r`).

**Cause:** `xe_nv_peer` hooks one function of `xe` by its name. Nothing else changes when it refuses to load.
