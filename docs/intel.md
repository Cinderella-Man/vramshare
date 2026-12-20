# Two cards on an Intel desktop CPU: VRAMShare is how they reach each other

- **What you get:** on an Intel Core CPU, CUDA cannot connect two cards in its slots, on any driver. VRAMShare lets
  each card write straight into the other's memory. On an RTX 3060 + RTX 3090 that made llama.cpp's tensor split
  11-13 % faster on prompts of a 27B model, PyTorch training 6.5 % faster, and NCCL's exchanges 1.5 times as fast as
  through [system RAM](glossary.md#system-ram). Every result was checked and right.
- **Who it is for:** you have two or more NVIDIA cards in a PC with an Intel Core desktop or laptop CPU. Any cards:
  two identical RTX 3090s are in the same spot as an RTX 3060 beside an RTX 3090. Not for Intel Xeon workstation and
  server boards, cards joined by an NVLink bridge, or cards below one PCIe switch ([below](#who-this-is-not-for)).
- **What you need first:** VRAMShare set up as [guide.md](guide.md) says, up to its copy test, and the NCCL fork's
  release `.6` or newer ([step 3](#3-get-the-nccl-fork-release-6-or-newer)). About an evening, two reboots at most.

## Why CUDA cannot connect cards on these CPUs

A card in a slot wired to the CPU talks to the other card through the CPU. Intel's desktop and laptop CPUs pass a
card's **writes** into the other card's memory, but not its **reads** of it. NVIDIA says so for Intel's client CPUs
([NVIDIA/open-gpu-kernel-modules#1253](https://github.com/NVIDIA/open-gpu-kernel-modules/issues/1253)).

Measured on a reader's Core i9-10900KF, with an RTX 3060 and an RTX 3090 in its two CPU slots:

- **Writes cross:** each card wrote into the other at 6.6 GB/s, every word right, both ways.
- **Reads do not:** every word read from the other card came back as `0xffffffff`. No error appeared anywhere: not in
  the program, not in the kernel log.

CUDA's [peer access](glossary.md#p2p-peer-to-peer-peer-access), the "P2P" in CUDA P2P, needs reads and writes. So:

- **No driver gives CUDA P2P there.** The P2P guide's patched driver refuses such a pair (`TNS`), by design.
- **Forcing it on does not help.** With the patched driver told to allow writes only, `nvidia-smi` shows the writes
  as allowed, but CUDA still refuses peer access to every program.
- **Forcing reads on too gives wrong data with no error.** Never do it on these CPUs (the settings are
  [below](#do-not-set-these-on-an-intel-desktop-cpu)).

The cards do not matter: the limit is in the CPU. VRAMShare needs only the writes, so it works there.

### Which CPUs

Intel Core desktop and laptop CPUs from the 2nd generation (Sandy Bridge, 2011) on: Core i3, i5, i7 and i9 up to the
14th generation, and Core Ultra. The Xeon E3, Xeon E and Xeon W-1x00 are built on the same chips and count too. The
Core X-series for X299 boards (Core i7-7800X to i9-10980XE) does not: it is built on Intel's server chips. The NCCL
fork and `which-setup.py` recognise the CPUs by themselves.

Measured here: one CPU, a 10th-generation Core i9-10900KF. An outside report on an 11th-generation Core i7-11700K saw
the same reads fail. For the other generations it rests on NVIDIA's statement above, which covers Intel's client CPUs as a
whole.

### Who this is not for

- **Intel Xeon workstation and server boards** (X79, X99, Xeon W-2000/3000, Xeon Scalable): their CPUs pass reads
  between slots, and CUDA P2P can work there. Four RTX 2080 Ti on an X79 board with a Xeon E5 had it. Follow
  [the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) if your cards are of one
  generation.
- **Cards joined by an NVLink bridge** (two RTX 3090s, two RTX 2080 Ti, workstation cards): CUDA P2P goes over the
  bridge, not through the CPU. Not tested here.
- **Both cards below one PCIe switch** (a switch card in one CPU slot): the traffic stays inside the switch. That should
  give CUDA P2P, but it has not been tried on an Intel desktop CPU yet.

### A card behind the chipset

A chipset slot goes through a second chip on the board instead of straight to the CPU
([glossary](glossary.md#cpu-slot-cpu-lanes-chipset-slot)). Reports from Intel boards differ:

- **One card in a CPU slot, one behind the chipset:** on a B460 board with an i5-10400 (outside report) every read came
  back as `0xffffffff` and writes worked, as between two CPU slots. On a Z390 board three RTX A2000 cards had CUDA P2P
  between the CPU-slot card and each chipset card. The fork treats such a pair as write-only, which is safe either way.
- **Two cards behind the same chipset:** nothing arrived at all on an Intel Z390 (CUDA P2P), nor on an AMD B550
  (VRAMShare); an AMD X570 passed, with CUDA P2P and with VRAMShare, in a reader's report. Keep at most one card there
  ([troubleshooting](troubleshooting.md#a-board-that-does-not-carry-traffic-between-cards-the-copy-finishes-nothing-arrives)).

### Another CPU instead

An AMD Ryzen, Threadripper or EPYC, or an Intel Xeon workstation board, passes reads between its slots, so CUDA P2P
becomes possible there, with [the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus)'s
patched driver, and only for a pair that driver can pair: two cards on the same chip (two RTX 3090s), or two different
chips of one generation with its [chip shim](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/procedure.md#t5-cuda-and-the-integrity-test) (an RTX 3060 +
RTX 3090 on a Ryzen 9 3900X: [verified](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_rtx3090-chipset.md)).
An RTX 20 + RTX 30 pair is experimental there. A Tesla V100 or GTX 10 card with a card of another generation gets no
CUDA P2P on any CPU; VRAMShare connects such a pair on either CPU. Look your pair up in the P2P guide's
[compatibility](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/compatibility.md) before buying, and plan both cards on CPU lanes: with one behind the
chipset, llama.cpp gained 3-4 % over CUDA P2P.

## What you get, measured

One machine: a reader's Core i9-10900KF, an RTX 3060 12 GB and an RTX 3090 24 GB, each in a CPU slot at PCIe 3.0 x8,
Ubuntu 26.04, NVIDIA's driver 620.73.04. Each number against the same program with NVIDIA's own NCCL, which goes
through system RAM on this CPU:

| Your program | NVIDIA's NCCL | With VRAMShare |
|---|---|---|
| llama.cpp, tensor split, Qwen3.8-27B Q4_K_M (a dense model): reading a prompt | 1,025-1,060 tokens/s | 1,140-1,190 tokens/s: **+11-13 %** |
| the same: generating | 38.6 tokens/s | 40.0 tokens/s: +3.4 % |
| llama.cpp's server with that model: a 7,400-token prompt | 941 tokens/s | 1,056 tokens/s: **+12 %**, the same answers byte for byte |
| llama.cpp, tensor split, Qwen4-35B-A3B (a mixture of experts): reading a prompt | 2,510-3,015 tokens/s | **+7 %** |
| the same: generating | 92.8 tokens/s | 97.4 tokens/s: +5 % |
| PyTorch, training a GPT model of 350M parameters (DDP) | 7,311 tokens/s | 7,784 tokens/s: **+6.5 %** |
| NCCL's exchange between the cards (all-reduce), 8 MiB and up | 4.0 GB/s | 6.0 GB/s: **1.5x** |

Every result was checked element by element: 0 wrong. A 20-minute stress run through every kind of NCCL exchange was
clean, with no error in the kernel log.

**What does not get faster:**

- **llama.cpp's default split** (the layer split) does not move data through NCCL, so it is unchanged. On these cards
  it still read 8K-token prompts fastest (1,660 against 1,150 tokens/s), and on the mixture-of-experts model it was the
  fastest at everything. The tensor split with VRAMShare generated fastest on the dense model: 40 against 27 tokens/s.
- **Strata's split engine:** no gain. It streams most of a large model from system RAM during every prompt, and that
  traffic fills the same slots the cards would use to talk: VRAMShare was 6-8 % behind system RAM there.
- **Programs that read the other card's memory** cannot run card to card on these CPUs: vLLM's own all-reduce, for
  example, which reads. They use NCCL instead, which only writes through the fork. vLLM was not run on such a machine
  yet.
- **One chat stream** gains little: the cards exchange too little.

The full report: [results/nccl.md](../reports/core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md#rtx-3060--rtx-3090-on-the-two-cpu-slots-of-a-core-i9-10900kf-works-writes-only).

## Set it up

The steps are [guide.md](guide.md)'s, with three differences on an Intel desktop CPU: the copy test checks writes only,
the NCCL fork must be release `.6` or newer, and with release `.7` or newer nothing needs setting.

### 1. Check your machine

```bash
python3 ~/vramshare/tools/which-setup.py
```

Expected: under **Your setup**, `VRAMShare + the NCCL fork, card to card (writes only: this Intel desktop CPU passes
writes between the cards, not reads; ...)`. It lists the steps left. If it names CUDA P2P instead, your CPU is not one
of these: follow what it says.

### 2. VRAMShare's `nvidia-drm` and the copy test, writes only

Follow [guide.md](guide.md) steps 2 to 7: the BIOS, the IOMMU, the driver, VRAMShare's
[`nvidia-drm`](glossary.md#kernel-module-nvidia-drm). Nothing differs on an Intel CPU; the IOMMU line in the kernel
command line is `intel_iommu=on iommu=pt`.

Then the copy test of guide.md step 8, with `NO_READ=1` so that it copies by writing only:

```bash
cd ~/vramshare/tools
NO_READ=1 ./p2p_dmabuf 0 1 64
NO_READ=1 ./p2p_dmabuf 1 0 64
```

Expected: each run ends with `ALL OK`. Run as root (`sudo env NO_READ=1 ./p2p_dmabuf 0 1 64`), its
`dma-buf in the kernel` line says `nvidia_drm`. As your own user it says `bufinfo not readable` instead, which is fine.

Without `NO_READ=1` the test also reads across, and on these CPUs every word read comes back wrong. That is the CPU,
not a fault of your setup: the writes are what VRAMShare uses.

<a id="3-get-the-nccl-fork-from-commit-2be69edb-on"></a>
### 3. Get the NCCL fork, release `.6` or newer

The fork knows these CPUs from release `.6` on. Release `.5` and older check each pair by reading back across: on
these CPUs that check fails, and they send every pair through system RAM.

```bash
R=https://github.com/Cinderella-Man/nccl-vramshare/releases/download/v2.32.7-vramshare.8
A=nccl-vramshare-2.32.7-41ee28f-cuda13.5-x86_64       # with a GTX 10 card or a Tesla V100: ...-cuda12.9-x86_64
wget $R/$A.tar.xz $R/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar xf $A.tar.xz
export NCCL_DIR=$PWD/$A                              # lib/libnccl.so.2, include/nccl.h
```

Expected: `sha256sum` prints `OK` for the archive, and `$NCCL_DIR/lib/libnccl.so.2` exists. The CUDA 13.5 build runs
RTX 20 cards and newer on driver 580 or newer; the CUDA 12.9 build also runs GTX 900, GTX 10 and Tesla V100 cards
([nccl.md step 1](nccl.md#1-get-the-nccl-fork-download-it-or-build-it) has both).

**Or build it** from the fork's branch, for your cards only:

```bash
git clone --depth 1 --branch 2.32.7-vramshare https://github.com/Cinderella-Man/nccl-vramshare
make -C nccl-vramshare -j8 src.build NVCC_GENCODE="-gencode=arch=compute_86,code=sm_86"
export NCCL_DIR=$PWD/nccl-vramshare/build       # lib/libnccl.so.2, include/nccl.h
```

Put your cards' compute capabilities in `NVCC_GENCODE`: 7.5 for RTX 20, 8.6 for RTX 30, 8.9 for RTX 40, 12.0 for RTX
50 (CUDA 13), each as `-gencode=arch=compute_XY,code=sm_XY`. It needs the CUDA toolkit and Vulkan's headers
(`sudo apt install libvulkan-dev`); the rest is in [nccl.md](nccl.md#what-you-need).

<a id="4-run-your-program-with-one-setting"></a>
### 4. Run your program

Nothing to set with release `.7` or newer. The fork sees VRAMShare's option and turns itself on, sees the Intel CPU,
checks each pair by writing only, and has NCCL's own code write straight into the other card's memory, for small and
large exchanges alike ([direct mode](nccl.md#direct-mode-small-calls-card-to-card-too)). With release `.6`, set one
thing: `export NCCL_VRAMSHARE_TRANSPORT=1`. The other settings of [nccl.md](nccl.md) step 3 are not needed here.

- **llama.cpp:** built with NCCL ([nccl.md step 2](nccl.md#2-build-llamacpp-with-nccl)), then
  `LD_LIBRARY_PATH=$NCCL_DIR/lib llama-server -m <model.gguf> -ngl 99 -sm tensor`. With two cards of different memory
  sizes add `-ts`: `-ts 2/1` gave the 24 GB RTX 3090 twice the 12 GB RTX 3060's share.
- **PyTorch:** `LD_PRELOAD=$NCCL_DIR/lib/libnccl.so.2 torchrun --nproc_per_node=2 train.py`.
  PyTorch brings its own NCCL, so `LD_PRELOAD` puts the fork first.
- **Without swapping NCCL:** [the CUDA layer](cuda-layer.md), with `NCCL_P2P_LEVEL=SYS`. It reached the fork's speed
  in PyTorch and in llama.cpp's prompts. A layer built before 2026-12-15 reads across on these CPUs and copies wrong
  data between the cards: rebuild it.

### 5. Check that it is used

Run once with `NCCL_DEBUG=INFO`. Expected, among NCCL's lines:

- `VRAMShare: CUDA devices 0 and 1: write mode, nothing read across (an Intel client CPU, ...)`, or `rank 0 and rank
  1: write mode, ...` with one process per card;
- `via VRAM (CUDA stores into the peer's memory, VRAMShare)` for each connection between the cards.

`via SHM` means system RAM: the fork is older than release `.6`, or the transport is off (`NCCL_VRAMSHARE_TRANSPORT=0`,
or unset with release `.6`), or VRAMShare's option is not loaded, or the program cannot open the
cards' render nodes ([nccl.md](nccl.md#what-you-need)).

## Do not set these on an Intel desktop CPU

Each of these makes a card read the other's memory. Here every such read returns `0xffffffff`, silently: the model
then computes with wrong numbers and nothing says so.

| Setting | What happens on these CPUs |
|---|---|
| `NCCL_P2P_READ_ENABLE=1` | NCCL's P2P transport reads across. Only matters where CUDA P2P is on, which it is not here unless forced |
| `ForceP2P` in the driver's registry (`NVreg_RegistryDwords`) | forces CUDA P2P on. With reads forced on, every read returns wrong data |
| `NCCL_VRAMSHARE_WRITE_ONLY=0` | turns the fork's detection off. The pair check then reads back, fails, and the pair goes through system RAM: safe, but no gain |
| `NCCL_VRAMSHARE_ONESHOT_DIRECT=1` | the fork's one-shot all-reduce on the direct route. It hung on these hosts with both cards in one process inside CUDA graphs; it is off by default there |

`VRAMSHARE_CUDA_WRITE_ONLY=1` and `NCCL_VRAMSHARE_WRITE_ONLY=1` do the opposite: they treat every pair as write-only,
for testing on a machine that reads. Leave both unset here: the CPU is recognised by itself.

## Not tested yet

- Intel Core generations other than the 10th. Laptops.
- Three or more cards on such a CPU.
- vLLM.
- RTX 20, RTX 40 and RTX 50 cards on such a CPU (the fork's change does not depend on the card).
- Cards below one PCIe switch on an Intel desktop CPU.

A report from your machine is welcome, whatever the result:
[the issues](https://github.com/Cinderella-Man/vramshare/issues).
