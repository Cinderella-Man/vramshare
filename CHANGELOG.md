# Changelog

- **What you get:** what changed when, newest first: VRAMShare's `nvidia-drm` change, the NCCL fork,
  llama.cpp-vramshare, the boot install and these pages.
- **Who it is for:** you set VRAMShare up a while ago and want to know what is new, or you want the date of a change.
- **How to use it:** the guides describe the current state only; the dates live here.

## 2026-12-21

- **PyTorch 2.16 was not run with the NCCL bridge yet, and the pages say so.** PyTorch 2.16 has only its new NCCL
  group, so `TORCH_DIST_USE_NCCL2=0` does nothing there. `run-pair.sh` and `run-group.sh` set it so that PyTorch 2.15
  meets an older PyTorch. Until 2.16 was run, keep both sides on 2.15 or older:
  [troubleshooting](docs/troubleshooting.md#pytorch-215-beside-an-older-pytorch-both-sides-wait-at-the-start),
  docs/amd/rx-6000.md and the two scripts' comments.

- **`xv_ssd` overwrites the path it is given.** docs/amd.md's SSD comparison step now says to name a file that does
  not exist yet.

- **The README no longer says `which-setup.py` does not count AMD or Intel cards.** The script has listed them, each
  with its page, since `v2026.12.19.2`.

- **The look into the initramfs runs with `sudo`**, in machine-setup.md and boot-install.md. On a fresh Ubuntu 26.04 a
  normal user cannot read the initramfs, so the line printed `none` whatever was in it.

## 2026-12-20

- **Release `v2026.12.20.3`**: the two entries below (the NCCL bridge with `XCCL_CE=1` keeps its memory across
  groups; the comparison with stock PyTorch on the pages). The pages clone `v2026.12.20.3`; the NCCL fork's download
  stays release `.8`. A clone of `v2026.12.20.2` moves along with
  [Update to a newer release](docs/guide.md#update-to-a-newer-release); then build the NCCL bridge's NVIDIA side again
  if you use it with `XCCL_CE=1` (the AMD side's library is the same). The boot install, the CUDA layer and the park
  library are the same as in `v2026.12.20.2`.

- **The NCCL bridge with `XCCL_CE=1` no longer loses 20 MiB of the NVIDIA card's memory per group.** CUDA keeps
  memory that its copy engines waited on or wrote flags into until the process ends, even once it is freed (copies
  and kernels on the same memory don't do this). A job that made a group, aborted it and made another lost a lane in
  the NVIDIA card's video memory each time. Now such a lane is kept and given to the next group of the same size once
  the AMD side has let go of it (an RTX 3090 and an RX 6800 XT: six groups in a row reused one lane). With
  `XCCL_TRANSPORT=vram2` the lane in the AMD card's memory is still kept by the NVIDIA side until that process ends
  ([Limits](tools/amd/nccl-bridge/README.md#limits)).

- **The pages compare training across an NVIDIA and an AMD card with stock PyTorch.** Without this repository's
  library PyTorch joins the two cards only through its `gloo` backend, through the CPU. On an RTX 3090 and an RX 6800
  XT a small DDP job took 24 ms per step with the library against 75 with gloo at its best (four connections; 86 with
  its default), 3.2x, and with bf16 gradients and the copy engines 19 against gloo's 47 with bf16
  ([numbers](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#stock-pytorch-against-the-nccl-bridge)):
  the README, docs/amd.md (its first screen and step 3), the bridge's README. docs/amd.md said gloo ran 2 % slower;
  that was the lookup-table training on an RX 470, where the AMD card's memory counts and not the link, and it now says
  which test each number is.

- **Release `v2026.12.20.2`**: the three entries below, the two new NCCL bridge settings (`XCCL_N2A=auto`,
  `XCCL_CE=1`; nothing changes unless you set them) and the pages that name the cards. The pages clone
  `v2026.12.20.2`; the NCCL fork's download stays release `.8`. A clone of an earlier release moves along with
  [Update to a newer release](docs/guide.md#update-to-a-newer-release); then build both sides of the NCCL bridge again
  if you use it. The boot install, the CUDA layer and the park library are the same as in `v2026.12.20`.

- **The NCCL bridge: `XCCL_CE=1` moves large calls with the cards' copy engines, DDP 5-9 % faster with larger
  batches.** The transfer kernel uses the cards' compute units, and the program's kernels beside it slow down (on an
  RTX 3090 its matrix multiplications took 2-4 times as long). With `XCCL_CE=1` on either side, calls of 4 MiB and
  more go through both cards' copy engines, and the compute units stay with the program. On an RTX 3090 and an RX
  6800 XT, with `XCCL_SLOT_KB=4096`: DDP's training steps 5-9 % shorter with 256 and 1,024 rows per card (the same with
  64), FSDP2's up to 12 % longer, so it is not the default
  ([numbers](tools/amd/nccl-bridge/README.md#copy-engines)). Both sides need this version.

- **The NCCL bridge: `XCCL_N2A=auto` sends large calls out of the NVIDIA card's memory, DDP 6 % faster.** The NVIDIA
  card's data for the AMD card goes through system RAM. `XCCL_N2A=auto` adds a second lane in the NVIDIA card's video
  memory, which the AMD card reads, for calls of 1 MiB and more, with the NVIDIA card in a CPU slot and both slots at
  PCIe 4.0 or newer. On an RTX 3090 and an RX 6800 XT: all-reduces of 4-256 MiB 9-13 % faster, small calls as before,
  DDP's training steps 6 % shorter, FSDP2's up to 5 % longer (a call running beside the cards' own kernels was slower
  on the new lane, though faster alone), so the default stays system RAM
  ([numbers](tools/amd/nccl-bridge/README.md#two-nvidia-to-amd-lanes)). Both sides of the bridge need this version
  for the second lane; with an older build on either side the bridge keeps one lane.

- **Who VRAMShare is for, by case**: the README, docs/nccl.md (a new title; the old one's link still works),
  docs/guide.md, docs/cuda-layer.md, the results pages, the setup page and the README of the NCCL fork's archives name
  the cards (different generations, any two cards on an Intel Core CPU, GeForce cards on NVIDIA's stock driver) or say
  that their exchanges go through system RAM, instead of a phrase about pairing that left the Intel Core case out.
- **Release `v2026.12.20`**: everything below, and the CUDA layer and boot install fixes of 2026-12-19 listed above
  `v2026.12.19.2`. The pages clone `v2026.12.20` and download the NCCL fork's release `.8`; a clone of an earlier
  release moves along with [Update to a newer release](docs/guide.md#update-to-a-newer-release). Then build again
  what you use: the boot install (`sudo scripts/vramshare-boot install --yes`), the CUDA layer
  (`bash tools/cuda-layer/build.sh`) and both sides of the NCCL bridge.

- **The NCCL fork lets go after a process dies** (release `v2.32.7-vramshare.8`). Its own small-call kernels (the
  one-shots and the INT8 all-reduce) waited for a dead process's data with no way out, so `ncclCommAbort` in the others
  never returned. They now check NCCL's abort flag as NVIDIA's kernels do: on two RTX 3090s the abort returned in
  0.5-0.7 s where release `.7` still waited after 30 s. With VRAMShare's transport on, which sends calls under 4 MiB
  through a second communicator, the abort of a larger call hung as well; `ncclCommShrink` with `NCCL_SHRINK_ABORT`
  left the waiting call stuck, and a communicator could not be destroyed after `ncclCommRevoke`. All of these now
  return within a second ([troubleshooting](docs/troubleshooting.md#nccl-the-other-processes-hang-after-one-died)).

- **`NCCL_ALGO` and `NCCL_PROTO` turn the fork's one-shots off** (release `.8`), as does an algorithm chosen for one
  call: they ran before NCCL's choice, so the usual way to rule out a path left them running.
  `NCCL_VRAMSHARE_ONESHOT=1` keeps them.

- **`NCCL_VRAMSHARE=0`: NVIDIA's NCCL from the fork's library** (release `.8`). One switch gives every fork setting
  NVIDIA's value; a setting named beside it still wins
  ([settings](docs/nccl-reference.md#nccl_vramshare0)). The settings page said the fork with its transport off was
  NVIDIA's NCCL plus the small-call changes; it also kept the changes for cards over CUDA P2P, now listed there.

- **A CUDA graph of hundreds of NCCL calls in one process that drives several cards** never finished when one thread
  launched the cards' graphs one after the other: NVIDIA's NCCL does the same. `ncclmp --graph` now launches each card's
  graph from its own thread, and [troubleshooting](docs/troubleshooting.md#one-process-several-cards-a-cuda-graph-of-hundreds-of-nccl-calls-never-finishes)
  shows how.

- **The park library lets an NVIDIA card go.** A program on an AMD card that sets up an NVIDIA card and then finds it
  too slow to use (an RTX 3090 whose link ran at PCIe 1.0, copying into an RX 6800 XT at 1.7 GB/s against system RAM's
  13.7)
  kept the card's CUDA context in its process and 192 MiB of landing buffer in the AMD card's memory until it exited.
  `NvPark.close()` gives them back ([amd.md](docs/amd.md#for-program-authors)); `nvpark_test.py` checks it (steps 7 and 8). HIP left
  the landing buffer's dma-buf open after `hipDestroyExternalMemory`, so the library closes it itself.
  ComfyUI-GPU-Offload lets a card go this way when it copies below a fifth of system RAM's speed and no model file is
  on a hard disk.

- **The NCCL bridge: all-reduces of 4-64 MiB up to 1.5x faster card to card.** On the `vram` route a call of 1 MiB or
  more now goes in two or more chunks per channel, at most 128 KiB each, so the next chunk crosses while the receiving
  card adds up the last. An RTX 3090 and an RX 6800 XT all-reduced 16 MiB at 10.6 instead of 7.1 GB/s; DDP's training
  steps were 9-10 % shorter, FSDP2's 10 %. `XCCL_VRAM_CHUNK_KB=0` gives the old chunks. Both ranks need this build: with
  an older one on either side, both chunk the old way
  ([the bridge's page](tools/amd/nccl-bridge/README.md#chunks-on-the-vram-route)).
- **The NCCL bridge goes card to card behind a PCIe 4.0 chipset.** `auto` took system RAM whenever the NVIDIA card sat
  behind a chipset that the AMD card was not under. Behind an X570 chipset (PCIe 4.0 to the CPU) card to card was
  faster at every size, and DDP's steps 29-31 % shorter. `auto` now takes system RAM there only when the chipset's link
  to the CPU runs below 16 GT/s, as on a B550 board ([the bridge's page](tools/amd/nccl-bridge/README.md#measured)).
- **The NCCL bridge: a call whose data arrived before the other process exited now completes.** When one process
  finished its part and exited first, the other's next call failed ("the peer closed its connection") even with the
  data already there. The library's own test failed this way at its last check, on the AMD side, about 2 times in 5.
  Such a call now completes. A call that sends to the process that exited, or whose data never came, fails at once
  with `ncclRemoteError`, and so does every call after it on that communicator.
- **Training across an NVIDIA and an AMD card: gradients in bf16, steps up to 29 % shorter.** The AMD page's training
  step now shows `--compress bf16` and the one line that does the same in your own DDP script; on an RTX 3090 and an
  RX 6800 XT the steps took 17-20 % less, 28-29 % with the 3090 behind the chipset; FSDP2 with a bf16 reduce 8-16 %;
  a GPT model of 125M or 350M parameters 3-8 % (`train_gpt.py --compress bf16`, new)
  ([the AMD page](docs/amd.md#pytorch-and-vllm-step-3)).
- **`train_check.py --mode fsdp --accum N` syncs the gradients once per step, as DDP does.** It reduce-scattered
  after every micro-batch; FSDP2's steps of four micro-batches took 17-24 % less on the same pair. `--compress bf16`
  now works under FSDP2 too.

- **`which-setup.py --test` checks the pairs that take VRAMShare too.** Run from a clone of VRAMShare with the option
  loaded, it builds VRAMShare's copy test (`tools/p2p_dmabuf.cpp`) and has each card write 64 MiB into the other
  through VRAMShare, reading it back where the fork may read across, every word checked. A pair that loses data gets a
  `WRONG` line and what to do, and `--report` carries the lines. Before, `--test` checked only pairs with CUDA P2P.

- **`which-setup.py` says when VRAMShare has not run on your cards, and its report lists AMD and Intel cards.** A
  VRAMShare plan for an RTX 40, H100 or RTX 50 card now says it is not tested (one reader's RTX 4090 + RTX 3060 is
  the only such pair so far). `--report` puts an AMD or Intel card in the cards row, the title and the file name by its
  chip, with its model left to fill in; the report pages and the issue form said it listed NVIDIA cards only.

## 2026-12-19

- **The CUDA layer: a copy issued with another card current arrives before the program's wait returns.** A copy or
  memset of one card's `cudaMalloc` memory on the default or per-thread stream, issued while another card was
  current, ran on the owning card's stream, and the program's own stream did not wait for it: the data could arrive
  after the program read it (every word of a 64 MiB buffer in my tests, with the owning card busy). The program's
  stream now waits for it. Native CUDA refuses such a copy without peer access.
- **The CUDA layer lets go of memory as CUDA does.** `cudaFreeAsync` of `cudaMalloc` memory frees it (it stayed
  taken). `cudaDeviceReset` frees the card's memory, and copies work afterwards (the next copy between the cards
  crashed). Closing a `cudaIpc` buffer waits for the card that opened it (it waited for the current card, and a
  kernel still writing into the buffer faulted). A copy between cards that failed halfway is waited for instead of
  being run a second time beside the first.
- **The CUDA layer's `cudaIpc` buffers open only in a program that was handed the handle.** Any process of the same
  user could ask for every shared buffer by its number, a container on the host's network too. Each handle now
  carries a random secret. A child process forked from a program that shares memory no longer leaves other programs
  waiting once that program has exited: they waited until the child exited too. Two programs that share memory need
  the same build of the layer: after updating, build it again (`tools/cuda-layer/build.sh`).
- **The CUDA layer pairs no card it cannot reach.** For a user outside the `render` group, it still told NCCL that a
  pair without CUDA P2P works, though it could not set that pair up. NCCL would then fail where it can use system
  RAM. Now NCCL uses system RAM, and the layer says why in one line.

- **The boot install keeps the stock `nvidia-drm` on drivers the change was not tested on.** `vramshare-boot` built
  the change for any driver from 580 up, and its apt hook installed it for the next boot. It now installs only for the
  branches the change works on (580, 590, 595, 615 and 620), applies the change only where it fits exactly, and says in
  one line why a driver keeps the stock module; `--untested` tries one driver version anyway
  ([boot-install.md](docs/boot-install.md#install)).
- **The boot install checks every step.** It printed `INSTALLED` even when its hooks or its boot check could not be
  installed, and the module went live before them. The module now goes live last, and a failed step stops the install
  with `ABORT` and the reason.
- **`--option-off` can be undone**: `vramshare-boot install --yes` without it turns the option on again (it stayed
  off).
- **[SETUP-WITH-AI.md](SETUP-WITH-AI.md)**: the agent removes the temporary sudo rule whenever it ends, not only
  after a finished setup, and the plan it shows names everything steps 4 and 5 change (geforce-bar1-resize's installer,
  the old driver's removal, the apt holds).
- **Release `v2026.12.19.2`**: the five fixes below (`which-setup.py`, the NCCL bridge, `amdgpu_nv_peer`'s argument
  check and its build, `xv_dmabuf`). The pages clone `v2026.12.19.2`; a clone of an earlier release moves along with
  [Update to a newer release](docs/guide.md#update-to-a-newer-release). With an AMD card, build `amdgpu_nv_peer` and
  the bridge's AMD side again: the bridge goes card to card only with this release's module.
- **`which-setup.py` sees AMD and Intel cards.** With one NVIDIA card and an AMD card, the pair this project leads
  with, it said "One GPU: nothing to share". It now lists the AMD card (or an Intel Arc card) and points at
  [docs/amd.md](docs/amd.md) (or [docs/arc.md](docs/arc.md)); a processor's integrated graphics do not count.
  [SETUP-WITH-AI.md](SETUP-WITH-AI.md) has the row for it.
- **The NCCL bridge no longer gives wrong results on an RX 6000 or newer without `amdgpu_nv_peer`.** Its default
  (`auto`) had the AMD card write into the NVIDIA card's memory whether or not the module mapped that memory uncached,
  and without it some writes arrived after the flag that says they are there (53 and 24 of 1,106 checks wrong on an
  RTX 3090 + RX 6800 XT). It now checks at the start: without the module, or with one built from an earlier version, `auto`
  takes system RAM and says why, and a route named in `XCCL_TRANSPORT` stops with the reason
  ([report](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#the-nccl-bridge-without-amdgpu_nv_peer)).
  To keep the card-to-card route, build `amdgpu_nv_peer` again and load it again.
- **`amdgpu_nv_peer` checks the arguments of the functions it hooks.** Its uncached mapping read kernel 7.0's arguments
  on every kernel; older kernels take others, and there the hook would have followed wrong pointers. The build now
  reads them from the running kernel and leaves that part out where they differ (`takes other arguments on this
  kernel`). `/sys/module/amdgpu_nv_peer/parameters/uncached_hooks` says which generations have the mapping.
- **`make -C tools/amd` reads the running kernel at every build.** It kept the first build's `amdgpu_offsets.h`, so
  after a kernel update, or with `pahole` installed after the first build, the module was built with the old values.
- [`tools/amd/xv_dmabuf`](tools/amd/xv_dmabuf.cpp)'s copy through system RAM (`xv_dmabuf s <S> <D>`) no longer reports
  wrong words that are not there. It cleared the CPU's caches once, before it had mapped its buffer and long before the
  NVIDIA card wrote. The NVIDIA card writes system RAM past those caches, and an AMD card's reads were then answered
  from copies the caches still held: whole 64-byte lines read as 0 while RAM held the right data (an RX 6800 XT after
  an RTX 3090: 27 of 81 runs). It now maps the buffer first and clears the caches right before each card's turn: 130
  runs of 130 right, at the same speed ([report](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md#copies-through-system-ram)).
  Every check of the program now lists where its wrong words are: each 64-byte line with its offset, how many of its
  16 words are wrong, the value read and the value expected. VRAMShare's own copies, card to card, were never affected.
- **First release: `v2026.12.19`** ([releases](https://github.com/Cinderella-Man/vramshare/releases)). The pages now
  clone it (`git clone --branch v2026.12.19`) and fetch `which-setup.py` from it with `curl -f`, instead of whatever
  `main` held that minute; the setup page tells an AI agent to check out the newest release.
  [Update to a newer release](docs/guide.md#update-to-a-newer-release) moves a clone along. `vramshare-boot` records
  the release it installs: `check` names it in an `INFO` line, and the new `version` command prints it. The issue
  form asks for it. The daily check fails when a page clones `main` or names anything but the newest release.
- A daily [check](https://github.com/Cinderella-Man/vramshare/actions/workflows/check.yml) ([.github/workflows/check.yml](.github/workflows/check.yml)) beside the build check:
  `which-setup.py` on 14 made-up machines with what each must and must not be told, every link into this
  repository and into the P2P guide, and the NCCL fork release and the geforce-bar1-resize pin across the pages
  (the pin against the P2P guide's too). Both badges are on [tools/README.md](tools/README.md).
- A daily [build check](https://github.com/Cinderella-Man/vramshare/actions/workflows/build.yml)
  ([.github/workflows/build.yml](.github/workflows/build.yml), [tools/ci/build-check.sh](tools/ci/build-check.sh)), with
  no GPU: VRAMShare's `nvidia-drm` change applied to every NVIDIA driver Ubuntu 26.04 ships from 580 up (580, 595
  and 620 today, closed and open packages; a new branch joins the day Ubuntu ships it) and built against Ubuntu's
  current kernel, `amdgpu_nv_peer` against Ubuntu's and the newest mainline kernel headers, and the CUDA layer
  against CUDA 13.5. A driver or kernel update that breaks a build now shows the day it ships. Its badge is on
  [dmabuf-drivers.md](docs/dmabuf-drivers.md).
- [`tools/which-setup.py`](tools/which-setup.py) no longer calls CUDA P2P impossible for two generations of
  Turing or newer cards. A reader's RTX 5060 Ti + RTX 4060 Ti, on aikitoria's patched driver with its `libcuda`
  patch, had CUDA P2P working, and the script said so in one line and called it impossible in the next. Where CUDA
  offers P2P between two generations it now answers CUDA P2P (a patched `libcuda` is in place); where it does not,
  it names aikitoria's patched driver for RTX 30, 40 and 50 cards beside VRAMShare. The RTX 4090 + RTX 3060 entry of
  [compatibility.md](docs/compatibility.md#rtx-4090--rtx-3060-behind-an-am5-chipset) now says "not on NVIDIA's own
  driver" instead of "not possible".

## 2026-12-18

- [Two RTX 3060s behind the chipset of an AMD X570](reports/ryzen5-3600_gigabyte-x570-ud_2x-rtx3060-ga104-chipset.md#llamacpp-and-vllm-through-the-nccl-fork): a reader's llama.cpp and vLLM runs.
  Through the NCCL fork, memory sharing read prompts 14 % faster and generated 10 % faster than NVIDIA's NCCL through
  system RAM, the same as the fork over CUDA P2P on that pair. The fork as it comes kept CUDA P2P there and generated
  7 % faster than NVIDIA's NCCL over CUDA P2P, with 4 % less GPU energy per token: the first measurement of
  [faster over CUDA P2P](docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine) outside my machines. vLLM on
  three of those cards made 15 % more tokens/s with memory sharing than over CUDA P2P.
- [A Maxwell card: PyTorch's NCCL stops at the start](docs/troubleshooting.md#a-maxwell-card-tesla-m40-pytorchs-nccl-stops-at-the-start): a Tesla M40 has no
  CUDA memory pools, which NCCL 2.23 to 2.31 (PyTorch 2.14 ships 2.29.3) set up when they start, and NVIDIA's NCCL
  builds carry no Maxwell code. NCCL 2.32.7 built for the M40 with a CUDA 12 toolkit and loaded in PyTorch's place
  works: an M40 + Tesla P100 all-reduce came out right, and DDP across both left the weights identical. The M40
  reports say so.
- Two more reports from the reader's machine lent to me for issue 6: [a Tesla M40 24GB with the Arc
  B580](reports/ryzen5-5500_msi-x470-gaming-plus_tesla-m40-24gb_arc-b580.md), both in the CPU slots, and [the M40 behind the chipset with the Tesla P100
  back](reports/ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100_tesla-m40-24gb-chipset.md). The M40 (Maxwell) and the Arc card share memory both ways at the Tesla P100's speeds; for a
  27B model the M40 alone on CUDA is fastest, and the M40 on CUDA with the Arc card on Vulkan, split by layers, reads
  prompts 35 % faster than the M40 alone. Behind the chipset all three cards share memory, the two Teslas included,
  and reading the memory of the card behind the chipset is the slow direction (0.9 GB/s, writes 1.66).
  [compatibility.md](docs/compatibility.md#arc-b580--tesla-m40) has both as new pairs; arc.md links them.
- **The park library parks on two NVIDIA cards (or more) at once** for a program on an AMD card: one `NvPark` per
  card, `NvPark(dev, nvidia_index=n)`. The library keeps one NVIDIA card per process, so each further card gets its
  own copy of `libvramshare_park.so`, loaded from a temporary path. Checked with `nvpark_test.py`'s new step 6
  (`NVPARK_TEST_SECOND=<n>`) on an RX 6800 XT with two RTX 3090s: eight 256 MiB buffers on alternating cards, read
  back three times, right; 1 GiB from the 3090 on CPU lanes at 13.0 GB/s, from the one behind the chipset at 6.6,
  both at once 12.9 in all; ComfyUI-GPU-Offload kept weights on both. Its step 5 (by address in inference mode)
  failed on its own race: it made the data on one stream and told `store()` to wait on another; the test now passes
  the stream that made the data.
- Two new reports, the reader's machine lent to me for issue 6 (a Ryzen 5 5500 on an MSI X470 GAMING PLUS):
  [Arc B580 + Tesla P100 in the CPU slots](reports/ryzen5-5500_msi-x470-gaming-plus_arc-b580_tesla-p100.md) and
  [the Arc B580 behind the chipset](reports/ryzen5-5500_msi-x470-gaming-plus_tesla-p100_arc-b580-chipset.md): every
  number and the machine in full, FSDP2 included. compatibility.md and arc.md link them; the "run, report to follow"
  entry is gone.
- The patched driver's pin in [boot-install.md](docs/boot-install.md) is now `35e997e` (scripts only, the same driver
  code as `cfcccdc`): its integrity test builds with the newest CUDA toolkit the driver runs, from `/usr/local/cuda`
  even under `sudo`. geforce-bar1-resize's pin ([machine-setup.md](docs/machine-setup.md), boot-install.md) is now
  `0fe3e4b`: no note "RMForceStaticBar1=0 verified on 615.71.09 only" on driver 620.73.04.
- [Arc B580 behind an X470 chipset + Tesla P100](docs/compatibility.md#arc-b580-behind-an-x470-chipset--tesla-p100):
  the lent machine again with the Arc card in the chipset's slot (PCIe 2.0 x4). Both ways still works, every word
  right, but card to card falls to 1.6 GB/s (the Tesla P100 reads the Arc card at 0.6): llama.cpp's tensor split reads
  prompts at a fifth of the CPU slots' speed, the layer split as before, and the Tesla P100 alone answers a chat faster
  than both cards. The Arc page's "Your slots matter" and the decision tree's Intel leaf say so.
- [The other way round](docs/amd.md#park-the-other-way-round): a program on the AMD card (ROCm) parks what does not
  fit on an NVIDIA card, which writes each part into the AMD card (`NvPark`, `nvpark_test.py`). ComfyUI-GPU-Offload
  0.4.0 uses it: Radeon RX 6800 XT with an RTX 3090, 13.0 GB/s, level with ComfyUI alone, 1.07x with a new prompt for
  each image. The park library's `fetch` can return at once (`wait=False`, `VRAMSHARE_PARK_ASYNC=1`), with no GPU
  work from the library's own thread (that version deadlocked in ComfyUI); waiting stays the default. Landing slots
  configurable (`VRAMSHARE_PARK_SLOTS`, `VRAMSHARE_PARK_SLOT_MIB`). The library refuses a piece amdgpu would put in
  system RAM, and makes its pieces ahead in a thread.
- [The X570 report](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_rtx3090_rx6800xt.md): ComfyUI-GPU-Offload 0.3.1's
  numbers at 8 GB of RAM and with a new prompt for each image were wrong (14, 24 and 17 s): the Radeon's memory filled
  and amdgpu put further copies in system RAM, outside the test's RAM limit. Measured again with 0.4.0: 18.5 s (3.2x),
  43 s (1.2x), 33 s (1.25x); 12 and 16 GB stand (4.0x, 1.5x). Three cards, and ComfyUI on the Radeon, added.

- [Driver 620 over a held driver of another branch](docs/guide.md#5-install-the-driver) (580, 595, 615): step 5
  releases the holds with a pattern that takes held packages (`dpkg -l` marks them `hi`, not `ii`), looks first with
  `apt-get -s`, then installs 620 and removes the old branch in one command. The same fix in
  [dmabuf-615.md](docs/dmabuf-615.md) and [boot-install.md](docs/boot-install.md), whose release lines found no held
  package before; a troubleshooting entry for `nvidia-kernel-common-620 Conflicts nvidia-kernel-common`.
  `which-setup.py` prints the route when it sees held packages of another branch, and shows the P2P path's opt-in for
  an RTX 3060 and other cards that are not GA102.
- `SETUP-WITH-AI.md`: an agent on another computer sending commands over SSH, a root login, a machine set up before,
  reboots for a remote agent, what to do when no program is named, and the kernel-log check as one `grep` (boot lines
  such as `AER: enabled` are not errors). The glossary lists `NS` and `DR` from `nvidia-smi topo -p2p r`.

- README title: "NVIDIA, AMD and Intel cards share VRAM on Linux" (the three vendors alike; "Arc" stays where a line names
  the cards, beside "Radeon" or next to an Intel Core CPU). Links to the old heading still land.
- [docs/intel.md](docs/intel.md#another-cpu-instead): another CPU instead. An AMD CPU or an Intel Xeon workstation
  board makes CUDA P2P possible with the P2P guide's patched driver, only for a pair it can pair (two cards on the
  same chip, or two chips of one generation with its chip shim); a Tesla V100 or GTX 10 card with another generation
  still needs VRAMShare.
- [FSDP2 across an Intel Arc card and an NVIDIA card](docs/arc.md#pytorch-across-both-cards): the library's Python
  process group (`vramshare_pg.py`) keeps the name PyTorch gives it (FSDP2's device mesh asks for it), answers the
  names PyTorch 2.14 and newer call (`all_gather_single`, `reduce_scatter_single`, `all_to_all_single` and the
  coalesced pair), gather and scatter, and destroys its communicator when Python exits: before, a job whose group
  stayed referenced to the end (FSDP2) could crash at exit on the Intel side, after its results. On an Arc B580 +
  Tesla P100 FSDP2 trained with identical weights on both cards; `torch_check.py` runs on an Intel card
  (`TORCH_CHECK_BACKEND=vramshare`), 464 of 464 right. For training, card to card was no faster than system RAM on
  that machine (DDP level, FSDP2 4-18 % slower): the pages say so and name `XCCL_TRANSPORT=host`.
- [An Intel Arc card holds the part of a model that does not fit the NVIDIA card](docs/arc.md#a-model-too-big-for-the-nvidia-card-comfyui):
  the park library (`tools/amd/park`) takes a discrete Intel card as well as an AMD one, with `xe_nv_peer` loaded. In
  ComfyUI with ComfyUI-GPU-Offload 0.3.2, an Arc B580 held 11 GB of Chroma1-HD for a Tesla P100, every image the same
  as ComfyUI's own; on that machine 4-14 % faster or level, because the Tesla P100's computing sets the pace.
  `Park.vram_free()` gives the room left on the parking card, for cards without amdgpu's counters.
- The pages name Intel Arc cards beside NVIDIA cards, which worked on an Arc B580 + Tesla P100: the README (its title,
  a pointer to [docs/arc.md](docs/arc.md), the results and a row), [compatibility.md](docs/compatibility.md#arc-b580--tesla-p100)
  (a row, a section, the driver table), the setup page and the decision tree (an Intel GPU: works with an NVIDIA card
  on an AMD CPU; on an Intel Core CPU or with an Arc A-series card the NVIDIA card cannot use the Arc card's memory),
  SETUP-WITH-AI.md, the glossary, how-it-works and two troubleshooting entries.

## 2026-12-17

- [Two RTX 3060s behind the chipset of an AMD X570](reports/ryzen5-3600_gigabyte-x570-ud_2x-rtx3060-ga104-chipset.md):
  the copy test passed both ways, every word right, in a reader's report. Two cards behind one chipset failed on an
  AMD B550 and an Intel Z390; the pages, the decision tree, the setup page and `which-setup.py` now say the X570 passed
  with VRAMShare too. Guide step 8 installs `libdrm2`, and troubleshooting has
  [the dma-buf extension missing without a desktop](docs/troubleshooting.md#vkcreatedevice-returns--7-the-dma-buf-extension-is-missing-on-a-machine-without-a-desktop).
- [reports/TEMPLATE.md](reports/TEMPLATE.md): what to gather for a report, why each thing matters and the command
  that shows it (the CPU and its sockets, the board and its chipset, where each card sits, any PCIe switch, splitter,
  riser or cable), with the report to copy. The issue form asks for each of them, with a box to tick for a switch,
  a splitter, a riser or cable, a chipset slot and two sockets. `tools/which-setup.py --report` prints the new shape,
  CPU and switch rows included, and suggests the report's file name.
- `tools/which-setup.py` names the CUDA P2P guide's chip shim, with its values, for two different RTX 30 chips too
  (an RTX 3060 on the GA106 with one on the GA104, in a reader's report there), as it did for Turing and RTX 50. The
  README's picture adds the shim to the one-generation path of full CUDA P2P. The same files as the P2P guide's.
- The README's picture: the shim line says it worked on an RTX 3060 with an RTX 3090 too, on my test rig, where the
  pair passed the CUDA P2P guide's integrity test with `P2P_CHIP_IMPL_MAP=0x170:0x6:0x2` (the map `which-setup.py`
  prints for it).
- Troubleshooting: [a build or vLLM's first start picks Ubuntu's older CUDA 12.4](docs/troubleshooting.md#a-build-or-vllms-first-start-picks-ubuntus-older-cuda-124).
- [Reports](reports/README.md): every machine VRAMShare ran on, success or failure, is now a file of its own, named
  after its hardware (`<cpu>_<board>_<card>_<card>.md`, a card's slot as a suffix: `-chipset`, `-splitter`, a PCIe
  switch), 38 of them, with one index. The results pages keep their tables, now linking the files, and their old
  anchors; the series that compare releases across machines stay in docs/results/nccl.md.

## 2026-12-16

- [Machine setup](docs/machine-setup.md): the USB-C step for RTX 20 and GTX 16 cards links its own guide,
  [how-to-enable-resizable-bar-on-rtx-20-and-gtx-16-gpus](https://github.com/Cinderella-Man/how-to-enable-resizable-bar-on-rtx-20-and-gtx-16-gpus).
- **A setup page of its own:** [cinderella-man.github.io/vramshare](https://cinderella-man.github.io/vramshare/) asks
  the compatibility page's questions one by one (an Intel GPU, the CPUs, the chipset, a switch, the cards), shows the
  result with its source, and gives one message for your AI agent. The README pointed to the P2P guide's page before.
- **Two cards behind one chipset:** the pages that said it never works name the boards where it failed (an AMD B550,
  and with CUDA P2P an Intel Z390); on an AMD X570 two RTX 3060s passed with CUDA P2P, in a reader's report (the P2P
  guide's), and VRAMShare has not run there. The compatibility page's decision tree, the README's picture and
  `tools/which-setup.py` say the same.
- [Compatibility](docs/compatibility.md#find-your-answer): a decision tree from your machine to a result (works, slower
  than system RAM, does not work, not tested yet), each result with its source: my tests or a user's report.
- `tools/staged_baseline.cu` no longer prints `CUDA peer access` where CUDA only offers it. The tool never turns
  peer access on, so its copies always go through system RAM. The same file as the P2P guide's.
- [Troubleshooting](docs/troubleshooting.md): after writing `RMForceStaticBar1=0`, how to check that the driver read
  it (`grep Registry /proc/driver/nvidia/params`).
- [Glossary](docs/glossary.md#the-shim-the-patched-copy-of-libcuda): the P2P guide's chip shim also pairs two
  different Ampere chips (an RTX 3060 GA106 with a GA104, in a reader's report there), not only Turing.

## 2026-12-15: release .7 of the NCCL fork: nothing to set

- **`v2.32.7-vramshare.7`** (commit `78f9a014`): release `.6` plus five commits.
  - **On by itself.** Where VRAMShare's `nvidia-drm` option is loaded, the fork turns memory sharing on without
    `NCCL_VRAMSHARE_TRANSPORT` (its default is now `auto`); `0` turns it off and `1` forces it, as before. Without the
    option nothing changes. On two RTX 3090s on Ubuntu's stock driver, with no setting at all: large all-reduces 10.9
    against 7.0 GB/s through system RAM, vLLM 7 % more tokens per second, every result right.
  - **Cards that all have CUDA P2P keep NCCL's P2P**, also with VRAMShare's option in the P2P guide's driver: on two
    RTX 3090s P2P alone was 3-10 % faster from 2 MiB and up to 45 % faster at 32-128 KiB than with the transport added.
    A group with a card that NCCL reaches only through system RAM (a third card behind the chipset) gets the transport:
    3.9 to 6.1 GB/s there. `NCCL_VRAMSHARE_TRANSPORT=1` puts the transport into every group.
  - **The two lanes by default**: `NCCL_VRAMSHARE_SPLIT_BYTES` is `4194304` while the transport is on, also with
    `NCCL_VRAMSHARE_DIRECT=1`; not on an Intel Core CPU, where one lane in direct mode was measured best. `0` means one
    lane. `NCCL_VRAMSHARE_TRANSPORT=1` without the cut sent every call through system RAM on an AMD host, `.6` too.
  - **Direct mode by itself** on drivers 580 (closed), 615 and 620, where CUDA's import of the other card's memory had
    run: small calls card to card instead of through system RAM. llama.cpp's generation 49.5 against 45.7 tokens/s on
    an RTX 3090 behind a chipset + RTX 3060, prompts the same. `NCCL_VRAMSHARE_DIRECT=0` keeps the copy engines.
  - **The cut follows the board** in direct mode: 16 MiB for three or more cards with one behind a chipset (prompts
    8.7 % faster on three RTX 3090s), 4 MiB otherwise (two cards: 2.6 % faster with 4 MiB).
  - **Three or more cards on an AMD CPU over CUDA P2P**: NVIDIA's NCCL used P2P there only under a common PCIe switch,
    so the P2P guide had owners set `NCCL_P2P_LEVEL`; the fork now allows P2P up to the CPU wherever the driver offers
    it. Three RTX 3090s with the P2P guide's driver: llama.cpp's prompts 1,690-1,710 against 1,354-1,363 tokens/s,
    generation 63-64 against 56. `NCCL_VRAMSHARE_AMD_P2P=0` restores NVIDIA's rule.
- **Pages**: the lines that set `NCCL_VRAMSHARE_TRANSPORT=1` and `NCCL_VRAMSHARE_SPLIT_BYTES=4194304` are gone from
  [docs/nccl.md](docs/nccl.md), [docs/guide.md](docs/guide.md), [docs/intel.md](docs/intel.md), the reference,
  troubleshooting, the archive README, `which-setup.py` and `tools/vllm-volta`, each with a line for release `.6` and
  older. The settings the pages named for some machines (`NCCL_VRAMSHARE_DIRECT=1`, the cut `16777216`,
  `NCCL_P2P_LEVEL` for three cards) are now the fork's defaults there. The downloads name `.7`, and
  `tools/nccl-vramshare` is pinned at `78f9a014`.

## 2026-12-15: release .6 of the NCCL fork

- **`v2.32.7-vramshare.6`** (commit `2be69edb`): release `.5` plus the Intel Core CPU change. On such a CPU the fork
  checks each pair by writing only and runs it in direct mode, with only `NCCL_VRAMSHARE_TRANSPORT=1` set; everywhere
  else it behaves as `.5`. Downloads for CUDA 12.9 and 13.5 as before. The pages that told Intel owners to build the fork
  from its branch now name the download ([docs/intel.md](docs/intel.md), [docs/nccl.md](docs/nccl.md), guide.md step 9,
  `which-setup.py`), and `tools/nccl-vramshare` is pinned at `2be69edb`.

## 2026-12-15

- **Linux only, said up front.** The README's title and first screen, its "What it takes", the compatibility page, the
  glossary (Linux only, WSL2, dual boot) and the setup file for AI agents say that this runs on Linux only: not on
  Windows, and not in WSL2 under Windows, where Windows' own driver keeps the cards. On a Windows PC: Ubuntu beside
  Windows (dual boot). A troubleshooting entry covers what WSL2 shows. `tools/which-setup.py` (the same file in both
  projects) stops on Windows and in WSL2 with a line saying why and what works instead.
- **Intel Core CPUs: VRAMShare works, by writing only.** On a reader's Core i9-10900KF with an RTX 3060 and an RTX 3090
  in its CPU slots, each card wrote into the other at 6.6 GB/s, every word right, while every word read across came
  back as `0xffffffff`. CUDA P2P is impossible on such a CPU on any driver; VRAMShare needs only the writes. New page:
  [docs/intel.md](docs/intel.md). The report:
  [results/nccl.md](reports/core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md#rtx-3060--rtx-3090-on-the-two-cpu-slots-of-a-core-i9-10900kf-works-writes-only).
- **The NCCL fork from commit `2be69edb` on** recognises an Intel Core CPU, checks each pair by writing only and runs it
  in direct mode, with only `NCCL_VRAMSHARE_TRANSPORT=1` set: NCCL 1.5 times as fast as through system RAM,
  llama.cpp's tensor split 7-13 % faster on prompts, PyTorch training 6.5 %, every result right. Release `.5` and
  older send such a pair through system RAM. New settings `NCCL_VRAMSHARE_WRITE_ONLY` and, off on these CPUs,
  `NCCL_VRAMSHARE_ONESHOT_DIRECT` ([nccl-reference.md](docs/nccl-reference.md)).
- **The CUDA layer** works for users without root (it took VRAMShare's root-only option file for "off") and only
  writes on an Intel Core CPU: before, it read across there and copied wrong data. New setting
  `VRAMSHARE_CUDA_WRITE_ONLY`. Rebuild a layer built before this date.
- **VRAMShare's option is readable by every user** (`0444` in both `nvidia-drm` patches); the pages check it with
  `sudo cat`, which also works with modules built before.
- `which-setup.py`, the guide's copy test (`NO_READ=1` on an Intel Core CPU), nccl.md, cuda-layer.md, compatibility,
  troubleshooting (three entries), the glossary and the README name the Intel route.

## 2026-12-14

- **A reader's RTX 4090 + RTX 3060 on an AM5 board**
  ([issue 5](https://github.com/Cinderella-Man/vramshare/issues/5)): every result right, on driver 590 too, the first run on it. Card to card was
  slower than system RAM there (llama.cpp's prompts -19 %): writing into the card behind that chipset runs at a
  third of the other direction's speed. `NCCL_VRAMSHARE_SPLIT_BYTES=auto` kept system RAM and lost nothing. New: the
  report in results/nccl.md, a compatibility entry, a troubleshooting entry, a line in the README's "where it was
  not faster", driver 590 as "works" in dmabuf-drivers.md, and 590 in `which-setup.py`'s list of drivers.
- **`tools/which-setup.py` knows Intel desktop CPUs.** For two cards on two slots of an Intel desktop or laptop CPU
  (Core) it no longer names CUDA P2P: such a CPU passes writes between its slots but not reads, and no driver gives P2P
  there. It names VRAMShare's route instead, marked as not tested on such a CPU yet. The compatibility page lists
  these boards under [pairs VRAMShare has not run on](docs/compatibility.md#pairs-vramshare-has-not-run-on). A
  reader's Core i9-10900KF with an RTX 3060 and an RTX 3090 showed the gap
  ([the P2P guide's issue 10](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/10)).
- The front page says what the runs showed, after a review of every number on it against the results pages:
  - Faster than system RAM on most pairs of two cards, not everywhere. A new list,
    [where it was not faster](README.md#where-it-was-not-faster): three or more generations in one job, two CPU
    sockets, an AMD card with both directions card to card, one chat stream.
  - Two RTX 3090s on CPU lanes: stock NCCL over CUDA P2P gives 8.9 GB/s as it comes and 10.5 with its read setting.
    The table had only the 8.9 beside the fork's 11.0.
  - "Every checked result matched stock NCCL's" has one exception: in Strata on three RTX 3090s the half-precision
    sums are added in another order, and the model picked other words
    ([results](docs/results/nccl.md#three-rtx-3090s-release-4-as-released-against-nvidias-nccl-over-cuda-p2p-works-small-sums-a-third-to-almost-half-faster)).
    The same paragraph now gives Strata's prompts against stock NCCL through system RAM: 6-10 % ahead, beside the
    17-19 % against CUDA P2P.
  - An NVIDIA card beside an AMD card: the 20 % is one small training test with one direction card to card. The 31
    tokens per second against 9 is llama.cpp as it comes, and the page says so.
  - llama.cpp on a Tesla V100 + RTX 3090: the row gives the later result with both cards on CPU lanes (prompts 22 %
    faster, generation 7 %) beside the earlier "a few percent either way" with the Tesla V100 behind the chipset.
  - Five generations in one job: "works, with limits". RTX 40 and RTX 50: not tested, and the page no longer says
    why they should work. The pair check for two cards behind one chipset: tested with a simulated failure only.
  - Drivers 580, 595, 615 and 620; three machines of mine and two readers'. "One module of NVIDIA's driver is
    rebuilt" in place of "nothing is patched".
  - `which-setup.py` does not count AMD cards yet: the page says where to go with one NVIDIA and one AMD card.
- [amd.md](docs/amd.md): on an RX 6000 or newer every card-to-card route needs `amdgpu_nv_peer` built with `pahole`,
  not only `vram2`; after installing `pahole`, run `make -C tools/amd clean` before building again; the module is
  about 170 lines and hooks more than one function; it was written for kernel 7.0 and does not detect a kernel whose
  functions take other arguments.
- [guide.md](docs/guide.md): the PyTorch and vLLM lines say what the llama.cpp lines say about
  `NCCL_VRAMSHARE_DIRECT=1` (drivers 580 and 615 for now). [nccl.md](docs/nccl.md): with the transport off the fork
  is NCCL 2.32.7 with the changes that help every route, not stock NCCL.
- The same corrections as the P2P guide's review of the same day, where these pages carry the same facts:
  - vLLM's own all-reduce on two RTX 3090s with CUDA P2P: one chat 10 % faster and 32 or more chats at once 26 to
    36 % faster than with P2P off. The pages said 26-37 %, which compared with slow NCCL starts
    ([nccl.md](docs/nccl.md), a correction in [the report](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on)).
  - `NCCL_P2P_READ_ENABLE=1` for stock NCCL over CUDA P2P is one board's result: two readers of the P2P guide lost
    45 % and 15 % on llama.cpp's prompts with it. [guide.md](docs/guide.md) and [nccl.md](docs/nccl.md) say "time it".
  - The fork reads by itself only where every pair sits on one host bridge of an AMD CPU, not on every AMD machine
    with its cards on CPU lanes ([nccl-reference.md](docs/nccl-reference.md)).
  - `tools/which-setup.py`, the same change as the P2P guide's: the read tip as one board's result, and no "the copy
    check passed" when one pair of three failed.

## 2026-12-12

- The CUDA layer: with `VRAMSHARE_CUDA_IPC=1`, copies between system RAM and a card, copies within a card and memsets
  now work while another card is current. They failed with `invalid argument`, and llama.cpp aborted at the start. With
  a GTX 10 card, whose memory other cards map only through a 256 MB window, a copy now goes the other way when a block
  does not fit, instead of retrying at every copy. Results:
  [an RTX 3060 + GTX 1070 Ti](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_gtx1070ti-chipset.md#rtx-3060--gtx-1070-ti-b550-nvidias-closed-driver-580-llamacpps-prompts-on-the-newer-card-works),
  llama.cpp's prompts on the newer card 3-5 % faster than through system RAM. Rebuild the layer (`bash build.sh`).
- Troubleshooting: [CUDA 12 on Ubuntu 26.04](docs/troubleshooting.md#cuda-12-on-ubuntu-2604-unsupported-gnu-version-or-exception-specification-is-incompatible)
  (gcc 13, and six declarations in CUDA's math header).
- Results: [an NVIDIA and an AMD card train one LoRA together](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060-splitter_rx6800xt-chipset.md#rtx-3060-rx-6800-xt-musubi).
  musubi-tuner across an RTX 3060 and a Radeon RX 6800 XT, through this repository's library and `run-pair.sh`:
  1.76 times the RTX 3060 alone, the same weights on both cards. The patches and the steps are in
  [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/kohya-ss/musubi-tuner); amd.md says
  [when it pays](docs/amd.md#a-lora-in-musubi-tuner-on-both-cards).

## 2026-12-11

- Correction: the first version of the RTX 3060 + RX 6800 XT report had the Radeon at 32 % less time than the NVMe.
  My own SeedVR2 patch had slowed the NVMe row; measured again with it fixed, the two tie (19.3 against 20.0 s). The
  report says how it happened.
- `tools/amd/park`: a spare AMD card holds a model's weights for the NVIDIA card that runs it, and writes each part
  into the NVIDIA card when it is needed ([amd.md](docs/amd.md#park-a-models-weights-on-the-amd-card)). Results:
  [SeedVR2's 7B model on an RTX 3060 + RX 6800 XT with 8 GB of RAM](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060-splitter_rx6800xt-chipset.md#rtx-3060-rx-6800-xt-seedvr2),
  upscaling 19.3 s per batch, the card's own speed, as streamed from a fast NVMe (20.0).
- Results: SeedVR2 with two more patches (the model loaded while the VAE encodes; the VAE's tiles shared with the
  other cards): through the CUDA layer the upscaling at 720p in 7.4 s, 13.4 as released
  ([cuda-layer results](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works)).
- Results: [SeedVR2 with a faster BlockSwap](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works).
  A patch for SeedVR2 copies the next block in while the current one computes and drops the copy back: upscaling from
  system RAM in half the time, from the second card 18 % less (through the layer with `backend:native`, as over real
  P2P). With RAM to spare, RAM is then as fast as the second card.
- The CUDA layer's copies between cards no longer queue behind a program's computation on the receiving card: its copy
  streams run at the highest priority, and its buffer for copies of NVIDIA's own memory has four slots used in turn.
  A block of a model copied in while the card computes (SeedVR2 with a block-prefetch patch) arrives in about the
  time it takes alone. Such a program is fastest through the layer with `PYTORCH_CUDA_ALLOC_CONF=backend:native`: its
  copies then go straight into the layer's memory, as fast as over real P2P (SeedVR2: 10.8 s against 12.4).
- Results: [SeedVR2's video upscaling through the CUDA layer](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works),
  on two RTX 3090s with the stock driver. With the model's blocks kept on the second card, the upscaling took
  12-34 % less time than with them in system RAM, as over real P2P; the whole clip finished 3-13 % sooner.
- PyTorch programs on `cudaMallocAsync` (SeedVR2's command line chooses it) run at full speed through the CUDA
  layer, and their copies between cards still go through VRAMShare. The layer leaves that memory to NVIDIA's own pool
  and sends a copy between cards through a small buffer of its own on the receiving card. Before, it served
  `cudaMallocAsync` from a pool of its own, which made SeedVR2's VAE 45 % slower and could run it out of memory.
  Copies under 32 KiB go through system RAM, as NVIDIA does them: at that size it is a few microseconds quicker.
- Troubleshooting: [copies at 1.7 GB/s where the slot carries 13](docs/troubleshooting.md#copies-between-cards-at-17-gbs-where-the-slot-carries-13-a-card-that-sat-idle). An NVIDIA
  card with nothing to do drops its PCIe link to generation 1, and another card's copies into its memory do not wake
  it; holding its memory clock (`nvidia-smi -lmc`) for the job brings the full speed back.
- **Driver 580**: the manual build of `nvidia-drm` ([guide](docs/guide.md#6-build-vramshares-nvidia-drm) step 6,
  [volta-dmabuf.md](docs/volta-dmabuf.md#v2-build-nvidia-drm-with-the-option) V2) applies VRAMShare's change as a
  patch to a copy of the installed source, as the 620 route and `vramshare-boot` do, instead of copying three files
  written for 580.178.04. Ubuntu's archive now has 580.196.07; the change fits it as it is.
- `tools/amd/xv_dmabuf` copies any size: it shares the memory in pieces of 2 GiB (`PIECE_MIB` sets another size),
  one dma-buf each, because NVIDIA's driver imports only dma-bufs under 4 GiB. Every word of every piece is checked,
  and the copies go in jobs of at most 256 MiB, under amdgpu's 10-second limit for one GPU job. Troubleshooting: an
  AMD card's limit on imported NVIDIA memory (its GTT), and
  [big copies from an AMD card](docs/troubleshooting.md#an-amd-cards-big-copy-into-or-out-of-an-nvidia-card-ring-gfx-timeout-device-wedged).
- `amdgpu_nv_peer` maps the NVIDIA card's memory uncached on RDNA 4 cards too (Radeon RX 9000, Radeon AI PRO
  R9700), so their writes into it arrive in order; before, it did so on RX 6000 and 7000 cards only. From a reader's
  pull request ([#3](https://github.com/Cinderella-Man/vramshare/pull/3)), with their R9700 + RTX 3090 Ti as a new
  report ([results](reports/ryzen9-9950x_am5_radeon-ai-pro-r9700_rtx3090ti.md#r9700-rtx-3090-ti)).
- The Vulkan steps install `libegl1`: NVIDIA's Vulkan driver needs it, and a machine without a desktop may lack it
  ([troubleshooting](docs/troubleshooting.md#vulkan-finds-no-nvidia-card-on-a-machine-with-no-desktop)).
- `tools/which-setup.py` judges "VRAMShare's option at every boot" by what the next boot loads (the `nvidia-drm` that
  modprobe resolves, and the option in modprobe's configuration), so the P2P guide's boot install with VRAMShare's
  change counts; before, it said "loaded by hand (gone after a reboot)" there. Run as a normal user it says that the
  option's value needs root to read, instead of "not loaded".
- **Driver 620.73.04.** Ubuntu's archive no longer has 615.71.09, so the guide installs `nvidia-driver-620-open`. Its
  manual build of `nvidia-drm` (step 6) now applies VRAMShare's change as a patch to a copy of the installed source,
  as `vramshare-boot` does; the patch written for 615 fits 620 unchanged. The boot install with CUDA P2P
  ([boot-install.md](docs/boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install)) pins the patched driver's 620.73.04 version;
  there the CUDA layer's check passed on three RTX 3090s. `tools/which-setup.py` names driver 620.
- `tools/which-setup.py --test --report` prints a report of the machine in the shape the results pages use (cards,
  board, software, each pair), and the issue form "Report your machine" asks for it.
- **The CUDA layer** ([docs/cuda-layer.md](docs/cuda-layer.md), [tools/cuda-layer](tools/cuda-layer/README.md)):
  programs keep NVIDIA's own NCCL and still go card to card, with no NCCL fork. A library in front of NVIDIA's
  `libcuda` answers the calls for sharing memory through VRAMShare and passes every other call on. On three RTX 3090s
  with NVIDIA's stock driver 615: GPT training 30 % faster on three cards, vLLM 10-39 %, llama.cpp's prompts 26 %;
  vLLM and llama.cpp as fast as with real CUDA P2P; three hours of load with every answer the same
  ([results](docs/results/cuda-layer.md)). `tools/cuda-layer/check.sh` checks it on your cards, and
  `tools/which-setup.py` names it next to the NCCL fork. Experimental.
- **A license**: VRAMShare is under the MIT license ([LICENSE](LICENSE)). `tools/amd/amdgpu_nv_peer.c` stays under the
  GPL, version 2 ([LICENSES/GPL-2.0.txt](LICENSES/GPL-2.0.txt)). The changes to NVIDIA's driver sources are MIT, like
  the files they change ([README](README.md#license)).
- `tools/which-setup.py` warns about a Tesla V100 (or another Volta card) behind the chipset beside other cards: it
  can freeze when another card reads its memory ([troubleshooting](docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
  The same change as the P2P guide's copy of the script.
- `tools/which-setup.py --test` says what to do when a pair loses data: `NCCL_P2P_DISABLE=1` until it is fixed, the
  IOMMU in passthrough mode, both cards in CPU slots. The README names the command under "Ask your machine".

## 2026-12-10

- `tools/which-setup.py` names the CUDA P2P guide's chip shim, with its values, for two different chips of one
  generation (Turing, RTX 50): CUDA refuses them even where the driver offers P2P (an outside report with an RTX 5070
  Ti + RTX 5060 Ti).
- **Two AMD cards in one job**: a Radeon RX 6800 XT and a Radeon RX 470 with every mix of a Tesla V100 and an RTX 3080
  (nine mixes, two to four cards): the bridge's test suite, PyTorch's distributed operations, DDP, FSDP2 and vLLM
  pipeline parallel, every check right; the RX 6800 XT from a slot behind the chipset
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-chipset_rx470-splitter_tesla-v100-32gb-splitter_rtx3080-12gb-splitter.md#two-amd-cards-rx-6800-xt-rx-470-tesla-v100-rtx-3080)). A GTX 750 Ti (Maxwell, 2014)
  in place of the V100: its six mixes with the RTX 3080 and both AMD cards passed too
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx750ti-splitter_rtx3080-12gb-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-750-ti-rx-6800-xt-rx-470-rtx-3080)). Then a GTX 1070 Ti (Pascal) in place of the
  RTX 3080: four chip generations in one job (Maxwell, Pascal, Polaris, RDNA 2), its six mixes passed
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1070ti-splitter_gtx750ti-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-1070-ti-gtx-750-ti-rx-6800-xt-rx-470)). Then a GTX 1650 SUPER (Turing) in place
  of the GTX 750 Ti: its six mixes passed, vLLM across it and the AMD cards in each
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_gtx1650super-splitter_gtx1070ti-splitter_rx6800xt-chipset_rx470-splitter.md#gtx-1650-super-gtx-1070-ti-rx-6800-xt-rx-470)). Then an RTX 2060 in place of the GTX
  1070 Ti: its six mixes passed, vLLM across all four cards in the last
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx2060-splitter_gtx1650super-splitter_rx6800xt-chipset_rx470-splitter.md#rtx-2060-gtx-1650-super-rx-6800-xt-rx-470)). Every NVIDIA card of the test machine
  has now run beside both AMD cards: 40 mixes, every check right. Then the V100 and the RTX 2060 together beside the
  AMD cards, GSP on: three more ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx2060-splitter_rx6800xt-chipset_rx470-splitter.md#tesla-v100-rtx-2060-rx-6800-xt-rx-470)). Then an RTX 3060
  and an RTX 3090 beside both AMD cards: all nine mixes passed
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060-splitter_rtx3090-splitter_rx6800xt-chipset_rx470-splitter.md#rtx-3060-rtx-3090-rx-6800-xt-rx-470)). In all, 52 mixes of eight NVIDIA cards and two
  AMD cards on one machine, every check right.
- `examples/run-group.sh` and `run-pair.sh` give each AMD card's container only that card, and `run-group.sh` gives
  each AMD card the bridge built in its image (`build-hip-gfx803` for a card in the gfx803 image; `AMD_BUILD_<i>`):
  with every card visible, the gfx803 image found no card beside a newer AMD card, and a bridge built in one image did
  not load in the other. New: `XMEM_NVIDIA_<i>`, `XMEM_AMD_<i>` (one card's memory share for vLLM)
  ([troubleshooting](docs/troubleshooting.md#two-amd-cards-of-two-families-a-rank-finds-no-card-or-the-bridge-does-not-load)).
- An RX 400/500 card behind the chipset gets no ROCm ("PCI rejects atomics"): PyTorch and vLLM need it in a CPU slot
  ([troubleshooting](docs/troubleshooting.md#an-rx-400500-card-is-missing-from-pytorch-and-rocm-pci-rejects-atomics)).
  The split-slot entry no longer says every boot with Re-Size BAR on worked: with three other cards on the splitter,
  an RX 470 got no link on two of its ports.
- [docs/amd.md](docs/amd.md) opens with what an NVIDIA card and an AMD card do together (training, llama.cpp, vLLM,
  every mix of four cards), each result with whose gain it is: VRAMShare's or stock llama.cpp's. The AMD card as
  storage follows; nothing removed. The README's AMD sentence says the same.
- **Every mix of NVIDIA and AMD cards on one machine**: a Radeon RX 6800 XT with each combination of an RTX 2060, a
  Tesla V100 and an RTX 3080 (seven mixes, two to four cards), the same checks in each: the bridge's test suite,
  PyTorch's distributed operations, DDP and FSDP2 with identical weights on every card, vLLM pipeline parallel across
  all the mix's cards. All seven passed, the AMD card writing straight into the NVIDIA cards' memory in each
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-every-mix)).
- **The NCCL bridge takes more than two cards** ([tools/amd/nccl-bridge](tools/amd/nccl-bridge/README.md#more-than-two-cards)):
  any number of NVIDIA and AMD cards in one job, one process per card; the cards of one vendor talk through that
  vendor's own NCCL or RCCL, the two vendors through the bridge. `examples/run-group.sh` starts a script on every card;
  `tests/group_test.cpp` checks every collective on any number of ranks. Tested on three RTX 3090s, one playing the AMD
  card (a real AMD card among three or more: see "Four cards, both vendors, one job" below).
- Large calls across vendors in slices, overlapped: with several cards of one vendor and one of the other, an
  all-reduce of 64 MiB 22.4 ms instead of 27.8 on three cards, DDP steps 15 % shorter, FSDP2 steps 30 % shorter.
- `examples/train_pipe.py`: full fine-tuning of a model too big for any one card, as a pipeline across all of them
  (the layers shared by each card's measured speed, within its free memory).
- `examples/train_check.py`: any number of ranks, `--rows` (each card its own share of the batch, the training still
  the same as one card's), `--compress bf16`, `--accum`. `examples/torch_check.py`: any number of ranks.
- `build.sh` builds for several card generations at once (`cuda sm_50,sm_61,sm_70,sm_75,sm_86`, `hip gfx803,gfx1030`);
  the CUDA side now also builds for Maxwell and Pascal cards (sm_50-62; not yet run on one).
- The NCCL bridge, more than two cards: cards of one vendor that can't share that vendor's library (an RX 400/500 card
  beside another AMD card, or NVIDIA cards whose PyTorch builds bring different NCCL versions) talk among themselves
  through system RAM, chosen at the start, with the reason printed; `XCCL_GROUP_LIB=host` asks for it
  ([more than two cards](tools/amd/nccl-bridge/README.md#more-than-two-cards)). Slower than a vendor library (on
  three RTX 3090s an all-reduce of 64 MiB 48 ms instead of 22), no graph capture, about 190 MB less system RAM a card.
  Every check right on three RTX 3090s, and with five and six ranks (two ranks sharing a card, which only this path
  allows), one to three of them playing AMD cards.
- The NCCL bridge, more than two cards: a rank whose start fails (a card that can't map the other's memory, a process
  killed) now stops the other ranks' starts within seconds, instead of leaving them waiting for `XCCL_INIT_TIMEOUT`
  (30 minutes).
- `examples/run-group.sh`: when a rank fails, the others get 30 seconds to stop by themselves, then are stopped
  (`FAIL_GRACE`), so a rank that dies before the library starts no longer leaves the job waiting; with `MEM_TOTAL`, the
  job's out-of-memory kills are printed beside its memory peak. `examples/run-pair.sh` does the same for its two ranks
  (before, a rank that failed at its start, such as an AMD card the image has no kernels for, left the other one
  waiting for PyTorch's start-up timeout).
- vLLM with tensor parallel across an NVIDIA and an AMD card stopped at the first logits: vLLM built for ROCm gathers
  through a second communicator the CUDA side never joins. `examples/run-pair.sh` and `run-group.sh` set
  `VLLM_ROCM_ALL_GATHER_PYNCCL=1`, which a vLLM with a one-line change reads
  ([troubleshooting](docs/troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
- llama.cpp tensor parallel with an AMD card fell to a third of its generation speed after a long prompt: a llama.cpp
  bug (its system-RAM buffer never shrank, and AMD's driver re-checks it at every submission), fixed in llama.cpp
  itself the same day (PR #34027; for older builds the patch `vulkan-allreduce-host-shrink` of Cinderella-Man/patches)
  ([troubleshooting](docs/troubleshooting.md#llamacpp-tensor-parallel-with-an-amd-card-generation-falls-to-a-third-after-a-long-prompt)).
  Earlier pages credited VRAMShare with generation gains after long prompts on the RX 470 pair, measured against stock
  with this bug: with the fix, on an RX 6800 XT pair, VRAMShare's gain is prompts (+20 %), generation +2-4 %. The RX 470
  pages now say so beside their numbers. The RX 6800 XT's 27B long chats, measured again with the fix: tensor
  parallel's 21 % over the split by layer is its own; VRAMShare adds 1-3 % to generation, 12-16 % to prompts.
- vLLM on a Tesla V100 beside an AMD card: `examples/vf-rank.sh` runs that card's process under volta-forever (its
  `main`) as the card's `CUDA_PY_<i>`. vLLM pipeline parallel across an RTX 2060, a V100, an RTX 3080 and a Radeon
  RX 6800 XT gave every prompt the same tokens as one card
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060)).
- `examples/run-group.sh`: `MEM_SWAP` lets a job use that much swap beside `MEM_TOTAL` (default none, as before), and
  the job's swap peak is printed beside its memory peak. vLLM pipeline parallel across an RTX 2060, an RTX 3080 and a
  Radeon RX 6800 XT, which ran out of an 8 GB machine's RAM, ran with `MEM_SWAP=3G` (2.5 GB used at the peak)
  ([troubleshooting](docs/troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
- PyTorch's own pipelining across an NVIDIA and an AMD card: it needs one PyTorch version on every card (2.15 starts
  with an all-reduce 2.14 never joins: it waited for ever). `examples/frameworks_check.py pipeline` compares the
  versions first; with PyTorch 2.14 on all four cards (the RX 6800 XT in the RX 6000 vLLM image) it passed
  ([troubleshooting](docs/troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
- **Four cards, both vendors, one job**: an RTX 2060, a Tesla V100, an RTX 3080 and a Radeon RX 6800 XT trained
  together in PyTorch through the NCCL bridge, identical weights on all four, and fine-tuned Qwen3-1.7B as a pipeline
  across them, a job the V100 alone ran out of memory for
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter_tesla-v100-32gb-splitter_rtx2060-splitter.md#four-cards-rx-6800-xt-rtx-3080-tesla-v100-rtx-2060)). The first run with a real AMD
  card among three or more.
- llama.cpp on the RTX 3080 + Radeon RX 6800 XT measured again on llama.cpp's current code, which has its own fix
  for AMD cards: VRAMShare's tensor parallel reads prompts 14-22 % faster than stock tensor parallel and generates
  2-4 % faster; the Q8_0 file now fits across both with CUDA + Vulkan
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)). The AMD guide no
  longer calls it the mode for long chats: that gain is tensor parallel's own.
- vLLM across the same pair with Qwen3-32B-AWQ (19.3 GB): tensor parallel runs, the same tokens on both cards, but
  slowly (7.8 tokens per second; not profiled yet).
- `examples/run-pair.sh` and `run-group.sh` pass `XCCL_TIMEOUT` to every rank (the AMD side's container did not get
  it). The first vLLM run of a big model with `AMD_TUNABLEOP=1` tunes for minutes without a message (Qwen3-32B-AWQ:
  12); start it with `XCCL_TIMEOUT=0`
  ([troubleshooting](docs/troubleshooting.md#pytorch-or-vllm-across-an-nvidia-and-an-amd-card-stops-or-fails)).
- `examples/run-pair.sh` and `run-group.sh`: `AMD_TUNABLEOP=1` turns on PyTorch's TunableOp on the AMD side, its
  choices kept in the cache folder. vLLM on an RX 6800 XT generated 2.7 times faster with it (Yi-1.5-6B: 11 → 30 tokens
  per second alone, 29 → 49 across an RTX 3080 and the RX 6800 XT)
  ([troubleshooting](docs/troubleshooting.md#vllm-on-a-radeon-rx-6000-generates-at-a-third-of-llamacpps-speed)).
- vLLM for an RX 6000 card in one command: `tools/vllm-rocm-build` of Cinderella-Man/patches builds vLLM 0.35 for
  `gfx1030` on AMD's vLLM image ([RX 6000](docs/amd/rx-6000.md#what-you-need-for-pytorch-and-vllm)). Links to that
  repository now point at its `main` branch, which holds everything.
- `examples/run-pair.sh` and `run-group.sh` pick the AMD side's image by the card's chip when `AMD_IMAGE` isn't set: an
  RX 400/500 this project's gfx803 image, a newer card AMD's own PyTorch image.
- The bridge's path through system RAM (cards of one vendor without a shared library) overlaps its copies with its
  combining: two cards as one group, an all-reduce of 64 MiB 13.9 ms instead of 18.1 (both on CPU lanes) and 19.6
  instead of 27.6 (one behind the chipset); DDP across five ranks about 10 % faster. Where the link between the vendors
  sets the pace (three cards, one of each kind on its own), little changes.
- The path through system RAM, made safer after a review: a data type it can't combine (fp8) is refused on every rank
  before any rank waits; an error on one rank stops the others' calls instead of leaving them waiting; `XCCL_TIMEOUT=0`
  means no time limit at its start too; a too-small `/dev/shm` (a container without `--ipc host`) is an error at the
  start instead of a crash later; a start that fails frees what it had set up.
- `examples/train_pipe.py` starts its communicator at once (`device_id`), so the stages' sends go over it instead of a
  new two-rank communicator for every pair (PyTorch's lazy default): 5 communicators instead of 8 on three cards, 9
  instead of 14 on five ranks, a little less memory, the same losses (within their run-to-run variation). `--lazy` for
  the old way.

## 2026-12-09

- **An hour under load** on the RX 6800 XT + RTX 3080: 96 rounds of the bridge's checks, PyTorch's distributed
  operations and DDP, all 177,936 checks right on both cards, no driver or PCIe errors
  ([the sixth report](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
- **Radeon RX 6000 beside an NVIDIA card:** tested with an RX 6800 XT and an RTX 3080
  ([docs/amd/rx-6000.md](docs/amd/rx-6000.md), the [sixth report](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx6800xt-splitter_rtx3080-12gb-splitter.md#radeon-rx-6800-xt--rtx-3080-12-gb-both-cards-on-cpu-lanes)).
  Three fixes it needed: `amdgpu_nv_peer` maps the NVIDIA card's memory uncached on RX 6000/7000 cards (build it with
  `pahole`, from `dwarves`; without it the NCCL bridge gave wrong results card to card there); the bridge answers
  `ncclAlltoAllv` (PyTorch 2.15's ROCm build calls it); `run-pair.sh` sets `TORCH_DIST_USE_NCCL2=0` so PyTorch 2.15
  meets an older PyTorch. The AMD guide's step 4 now keeps the card awake: an idle AMD card copies its video memory into
  system RAM.
- **Both vendors in one process:** `tools/amd/nccl-bridge/examples/one_process.cpp` loads the bridge's CUDA and ROCm builds
  side by side in one process, a thread per card, one communicator; right on every route with an RX 6800 XT and an RTX
  3080, as fast as two processes. An MoE across that pair: a plain layer split was faster than parking experts on the
  AMD card (85 against 55 tokens per second), in the sixth AMD report.
- **`train_big.py --amd-layers N`**: the AMD card also trains the first N decoder layers (a two-stage pipeline). With an
  RX 6800 XT, six layers made the pair 6-7 % faster than the embedding table alone, the same losses in the same
  precision.
- **Has NVIDIA + AMD training been done before?** [docs/amd.md](docs/amd.md#done-before) lists the earlier work I
  found, with code (HetCCL, gpubridge, HeteroShard, a PyTorch + UCC setup on AWS) and without: all of it joins separate
  machines over a network, one vendor per machine. HetCCL and Schaka/rocm-gfx803 are in the README's credits.
- **The AMD pages, ready for more than one AMD card**: [docs/amd.md](docs/amd.md) is the guide for any AMD card, with
  a table "Will it work with my AMD card?" by card family; what the Radeon RX 400/500 series needs (this project's ROCm
  build, its settings, values for a 4 GB card) and what an RX 470 gave are on
  [docs/amd/rx-400-500.md](docs/amd/rx-400-500.md); the AMD results page has an index of its reports. Old links work.
- **PyTorch and vLLM across an NVIDIA and an AMD card**: `tools/amd/nccl-bridge`, a library that answers NCCL's calls
  on both cards, so PyTorch training and vLLM run one job across them unchanged; steps on
  [docs/amd.md](docs/amd.md#pytorch-and-vllm-across-both-cards). On the test machine a model too big for vLLM on the
  RTX 3080 generated 37-40 tokens per second across it and a Radeon RX 470. (Corrected the same day: against 5, not 1.2,
  with vLLM's own CPU offload at its smallest; llama.cpp runs that model on the RTX 3080 alone at 69, the fair
  comparison is [every way, measured](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#a-model-too-big-for-vllm-on-the-rtx-3080-every-way-measured).)
- **Training a model too big for the NVIDIA card**, with its embedding table on the AMD card:
  `tools/amd/nccl-bridge/examples/train_big.py`, steps on [docs/amd.md](docs/amd.md#training-a-model-too-big-for-the-nvidia-card).
  On the test machine a 0.75-billion-parameter model (12 GB of AdamW training state) ran out of memory on the RTX
  3080 alone and trained at its full speed with the RX 470 beside it, 5,060 tokens per second, against 4,610 with the
  table in system RAM (the best code I wrote) and 3,220 with plain code; PyTorch's own gloo backend instead of the
  library: 4,970 ([every way, measured](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#training-a-model-too-big-for-the-rtx-3080-every-way-measured)).
- **The Radeon RX 400/500 software** for it, ROCm, PyTorch and vLLM built from upstream sources with reviewed patches:
  [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches/tree/main/tools/gfx803-build).
- **The bridge, faster when the NVIDIA card sits behind the chipset**: `auto` reads the slot layout and takes system RAM
  where that is the faster path (it was on the test machine), and from 1 MiB up the library sends and receives at
  once. On the test machine all-reduces of 4-16 MiB ran 8-12 % faster (vLLM's) and DDP steps 5 % shorter
  ([tools/amd/nccl-bridge](tools/amd/nccl-bridge/README.md#measured)).
- **NVIDIA to AMD card to card**: `XCCL_TRANSPORT=vram2` now works with an AMD card: the NVIDIA card writes into the
  AMD card's video memory and the AMD card into the NVIDIA card's, so neither direction touches system RAM. An RX
  400/500 needs ROCm with the patch set's `gfx8-coherent-vram-aperture` (this project's image built from it); the
  library checks at the start that the AMD card sees the writes. `XCCL_N2A=vram` is the other way round (the AMD card
  reads the NVIDIA card's memory). A transfer that times out now says what each GPU block waited for.
- **Both cards on one CPU slot through a splitter**: the RX 470 starts there with the BIOS's Re-Size BAR on
  ([troubleshooting](docs/troubleshooting.md#an-amd-card-does-not-come-up-in-a-split-cpu-slot)); every route measured
  there, RAM against VRAMShare ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470-splitter_rtx3080-12gb-splitter.md#radeon-rx-470--rtx-3080-12-gb-both-cards-on-cpu-lanes)).

## 2026-12-08

- **My llama.cpp patches have a new address**: [Cinderella-Man/patches](https://github.com/Cinderella-Man/patches),
  one folder per project, the llama.cpp ones in `ggml-org/llama.cpp`. The commands on these pages say
  `~/patches/ggml-org/llama.cpp/apply.sh`. A clone made before still pulls (GitHub forwards the old address), and its
  old `apply.sh` forwards to the new one.
- **NCCL fork v2.32.7-vramshare.5** (`ddf53fb`, branch `2.32.7-vramshare`): programs no longer leave 70 MB files in
  `/dev/shm` at each start, whether one process drives every card (Strata) or each card has its own (vLLM); they piled
  up until RAM and swap ran out ([troubleshooting](docs/troubleshooting.md#nccl-ram-shrinks-after-many-restarts-devshm-holds-nccl--files)).
  Nothing is left however the program ends. Speed as with `.4`. New:
  `NCCL_VRAMSHARE_TIME_HOST=1` prints, for each pair of cards, how fast it is through VRAMShare and through system RAM;
  `=2` also sends a pair through system RAM where that measured at least twice as fast
  ([reference](docs/nccl-reference.md)).
- **Faster prompts with an old AMD card** ([docs/amd.md](docs/amd.md#both-cards-with-the-offload-patch)): a patch for
  llama.cpp, `sched-offload-peer` from [my llama.cpp patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp), lets
  the NVIDIA card do the prompt work for the AMD card's layers. RTX 3080 + Radeon RX 470, Qwen3.8-27B: prompts 200 →
  860 tokens per second (1,090 with 4,096-token batches), generation unchanged at 25; in `llama-server` short messages
  and generation as fast as without the patch
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb-the-offload-patch-faster-prompts)).
  A second patch, `offload-peer-vramshare`, copies the AMD card's layers through VRAMShare (no CPU, no system RAM):
  as fast as the copy through RAM on the test machine's slot.
- **VRAMShare's tensor parallel in llama.cpp now comes as a patch** (`vulkan-allreduce-shared-vram` in
  [my llama.cpp patches](https://github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp)), applied to the
  newest llama.cpp with one script, instead of llama.cpp-vramshare's branch. Without
  VRAMShare's `nvidia-drm` it now says so and adds up through system RAM, where the older copy stopped with
  `device lost`.

## 2026-12-07

- **An AMD card as memory for an NVIDIA card** ([docs/amd.md](docs/amd.md)). An RTX 3080 and a Radeon RX 470 read
  and write each other's video memory directly. As storage, the RX 470's memory served the RTX 3080's random reads as
  fast as system RAM and 12-56x faster than an NVMe SSD for rows of 64-256 bytes
  ([results](docs/results/amd.md)). New in `tools/amd`: `amdgpu_nv_peer`, a small GPL module that lets `amdgpu` hand
  its video memory to NVIDIA cards (otherwise it moves the buffer to system RAM without a word); `vramshare_cuda.h`,
  the CUDA pointer into another card's memory; the test programs `xv_dmabuf.cpp`, `xv_lookup.cu`, `xv_ssd.c`. Four
  troubleshooting entries, among them an AMD card that does not come up in a split CPU slot.
- **One model across an NVIDIA and an AMD card** ([docs/amd.md](docs/amd.md#one-model-across-both-cards)): every way
  to run Qwen3.8-27B across an RTX 3080 and a Radeon RX 470, compared on one machine with slow RAM. Stock llama.cpp
  (CUDA for the NVIDIA card, Vulkan for the AMD card, split by hand) took generation from 11 to 25 tokens per second
  for a model file that does not fit the RTX 3080, with prompts read more slowly; VRAMShare's tensor parallel added
  about 15 % after 32,000-token prompts; a smaller file on the RTX 3080 alone was the fastest, at a quality cost
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rx470_rtx3080-12gb-chipset.md#radeon-rx-470--rtx-3080-12-gb-one-model-across-both-cards-llamacpp)).
  llama.cpp-vramshare (`c984f7b19`, branch `vk-allreduce-shared-vram`) rounds its shared buffers up to 64 KiB: NVIDIA's
  Vulkan driver imports an AMD buffer only in those sizes. The steps for the AMD card using the NVIDIA card's memory,
  and three troubleshooting entries.

## 2026-12-04

- **NCCL fork v2.32.7-vramshare.4** (`8189a36`, branch `2.32.7-vramshare`): **small all-reduces a third to almost
  half faster on RTX 30 cards**, over CUDA P2P and on VRAMShare's direct mode, with nothing to set
  ([nccl.md](docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)). Two or three cards add sums of up to
  384 KiB with a new kernel of the fork's own (`NCCL_VRAMSHARE_ONESHOTN`). Against NVIDIA's NCCL 2.32.7 on two RTX
  3090s: the smallest sums 38-40 % faster, 32-128 KiB 43-46 %, llama.cpp generation 5 % faster; on three, 40-45 % and
  8 % ([results](docs/results/nccl.md#release-4-final)). vLLM: keep its own all-reduce on (the fork under it, up to 5 %
  faster generation than vLLM as installed, as with `.3`).
- **Fixed in `.4`: release `.3` gave wrong sums or hung** when one two-card communicator was called from two CUDA
  streams that do not wait on each other (its one-shot all-reduce ran outside NCCL's order). With `.3`,
  `NCCL_VRAMSHARE_ONESHOT=0` avoids it.
- **Fixed in `.4`: two cards on two CPUs of an older Intel server** (X58, Xeon E5 / E7 up to v4) now stay on system
  RAM, which is ten or more times faster there; the fork's log says why, and `NCCL_VRAMSHARE_CROSS_SOCKET=1` takes
  such a pair anyway ([troubleshooting](docs/troubleshooting.md#two-cards-on-two-cpu-sockets-slower-than-system-ram),
  [the report](reports/2x-xeon_x99_2x-tesla-p40.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)).
- **Fixed in `.4`: a file-descriptor leak in NVIDIA's NCCL** when a buffer registration fails: a process could run out
  of open files within a second. The fork releases everything on every failure.
- **`tools/which-setup.py` names release `.4` first** for a set of RTX 30 cards that CUDA pairs.

## 2026-12-03

- **NCCL fork v2.32.7-vramshare.3** (`00dfcb4`, branch `2.32.7-vramshare`): **faster over CUDA P2P between RTX 30
  cards**, with nothing to set ([nccl.md](docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)). Two cards
  add mid-sized all-reduces (12 KiB to 1 MiB) with a one-shot kernel of the fork's own (`NCCL_VRAMSHARE_ONESHOT`): up
  to 29 % faster than NVIDIA's NCCL. Two cards also run on 8 channels and send Simple calls in one message
  (`NCCL_VRAMSHARE_P2P_CHANNELS`, `NCCL_VRAMSHARE_ONE_MSG_BIG`); every RTX 30 job runs NCCL's ring on fewer threads
  (`NCCL_VRAMSHARE_P2P_THREADS`) and LL128 over PCIe on an AMD CPU (`NCCL_VRAMSHARE_LL128`); the cards read instead
  of write where every pair qualifies (`NCCL_VRAMSHARE_P2P_READ`: the P2P guide's `NCCL_P2P_READ_ENABLE=1` tip,
  automatic). Against NVIDIA's NCCL 2.32.7 on two RTX 3090s: llama.cpp generation 3 % faster, prompts 2 %, training
  2 %; on three, generation 2 %; vLLM with its own all-reduce on: up to 5 % faster generation than vLLM as installed
  ([results](docs/results/nccl.md#release-3-final)). Other cards and VRAMShare's routes run as with `.2`. New:
  `NCCL_VRAMSHARE_SPLIT_BYTES=auto` times both lanes at start and sets the cut for the machine (opt-in).
- **`tools/which-setup.py` names the fork's release `.3` first for a set of RTX 30 cards that CUDA pairs**; its
  `NCCL_P2P_READ_ENABLE=1` tip stays for stock NCCL, and for other cards or an Intel board it now says the tip was
  measured on RTX 3090s on an AMD board.

## 2026-12-02

- **vLLM where CUDA P2P works too: keep vLLM's own all-reduce.** On two RTX 3090s with the P2P guide's patched driver,
  vLLM's own all-reduce made it generate 26-37 % faster than with P2P off; the released fork under it changed
  nothing, and carrying every sum instead it was 5-21 % slower
  ([nccl.md](docs/nccl.md#vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce), [the report](reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on)).
  `--disable-custom-all-reduce` stays the advice with a card behind the chipset or two different chips.
- **Let your AI set it up.** [SETUP-WITH-AI.md](SETUP-WITH-AI.md) tells an AI agent (Claude Code, Codex and the like)
  how to set VRAMShare up on your machine: it checks your cards first, shows you the plan and waits for your yes, stops
  for the BIOS and every reboot, and times your own model before and after. [The setup page](https://cinderella-man.github.io/how-to-enable-p2p-on-nvidia-gpus/) picks the setup from
  your cards and gives you the message to paste. `AGENTS.md` and `CLAUDE.md` send agents to the file.

## 2026-12-01

- **These pages rewritten for a reader who knows their cards and little else.** Every page opens with what it gets
  you, who it is for and what you need first. New: [the glossary](docs/glossary.md), a section per pair in
  [compatibility.md](docs/compatibility.md), and one shape for every report in [docs/results](docs/results/README.md),
  with how to add your own machine. Nothing was removed; every old link still lands.
- **Every name says `vramshare` now.** This repository is `Cinderella-Man/vramshare`, the NCCL fork
  `Cinderella-Man/nccl-vramshare` (branch `2.32.7-vramshare`), llama.cpp's `Cinderella-Man/llama.cpp-vramshare`. The
  fork's settings are `NCCL_VRAMSHARE_*` and its log says `via VRAM`. The boot install is `scripts/vramshare-boot`
  (`vramshare=off` on the kernel command line). **A setup made before this day keeps working:** GitHub forwards the
  earlier addresses, settings named `NCCL_DRMSHARE_*` are still read, `drmshare=off` still works, and
  `vramshare-boot install` replaces an install made by `drmshare-boot`. The published `-drmshare` branches and release
  tags stay as they were. The `nvidia-drm` option is unchanged: `peer_vidmem_dmabuf`.
- **NCCL fork v2.32.7-vramshare.2** (`6092ec1`, branch `2.32.7-vramshare`): **faster on every route**
  ([nccl.md](docs/nccl.md#faster-on-every-route-small-calls-and-cards-that-were-idle-at-the-start)). Small
  all-reduces between two cards go as one message instead of two, the smallest between three cards as two instead of
  four (`NCCL_VRAMSHARE_ONE_MSG`, `NCCL_VRAMSHARE_ONE_MSG3`), on a short kernel of their own
  (`NCCL_VRAMSHARE_SMALL_KERNEL`), and two-card calls a little over the limit over two or more channels
  (`NCCL_VRAMSHARE_ONE_MSG_CHANNELS`); small calls through system RAM and with direct mode no longer wait for a read
  across the slot before they start (`NCCL_VRAMSHARE_HEAD_CACHE`); fewer CPU calls and less CPU work per call
  (`NCCL_VRAMSHARE_FAST_ORDER`, `NCCL_VRAMSHARE_TUNING_CACHE`); and a card that was idle when the program started no
  longer makes NCCL plan for its lowest link speed (`NCCL_VRAMSHARE_CURRENT_LINK_SPEED`; NVIDIA's NCCL 2.32.6 and
  2.32.7 do this, up to 2.4 times slower for calls of 2-128 KiB). All on by default, with VRAMShare, over CUDA P2P and
  through system RAM, each with a switch to turn it off. Direct mode now falls back to system RAM, with a warning, for
  a pair whose memory CUDA cannot map, instead of stopping. The docs now say to set `NCCL_VRAMSHARE_SPLIT_BYTES` to
  `16777216` with three cards and one behind the chipset: llama.cpp's prompts there as fast as with CUDA P2P. Against NVIDIA's NCCL 2.32.7 on a Tesla V100 + RTX 3090: llama.cpp prompts +22 %,
  generation +7 %; on three RTX 3090s over CUDA P2P the smallest calls 17-20 % quicker and whole programs level
  ([results](docs/results/nccl.md#every-route-release-2)).
- **NCCL fork v2.32.7-vramshare.1** (`8007f23`, branch `2.32.7-vramshare`): **direct mode**
  ([nccl.md](docs/nccl.md#direct-mode-small-calls-card-to-card-too)). With `NCCL_VRAMSHARE_DIRECT=1` NCCL's own kernels
  write straight into the other card's memory, through VRAMShare's import handed to CUDA, so small calls go card to card
  too instead of through system RAM. Together with `NCCL_VRAMSHARE_SPLIT_BYTES` (small calls direct, large ones by
  copy engine) it was the fastest route at every size on both test machines: on two RTX 3090s vLLM's prompts 7 %
  faster than with CUDA P2P and token generation as fast; on a V100 + RTX 3090 small calls 18-25 % faster than through
  system RAM ([results](docs/results/nccl.md#direct-mode-and-the-combined-mode)). Off by default; tested on drivers
  580 (closed) and 615. The same release carries the new names above.
- **vLLM on a Tesla V100 beside a newer card, in one process, with volta-forever's `main`**
  ([nccl.md](docs/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)): volta-forever fixed on its `main` (since
  `c37caa2`) the bug I reported, [nbald/volta-forever#27](https://github.com/nbald/volta-forever/issues/27) (v0.1.6
  broke cuBLAS on the newer card), so vLLM's own start runs every card through `vf`, with the NCCL given by
  `VF_AUDIT_MAP` alone. Tested at `2cd5e9b` on the V100 + RTX 3090 with stock NCCL: as fast as one process per card,
  prefill about 1 % faster, `vf vllm serve --tensor-parallel-size 2` too
  ([results](reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx3090-splitter_rtx2060-chipset.md#vllm-on-a-tesla-v100-through-volta-forever)). The fork in one process tree, the
  same day: +15.6 % on prompts, +7 % at batch-32 decode and in `vllm serve` against stock NCCL, the same answers.
  `tools/vllm-volta` stays for the release v0.1.6; it says so, and so do `which-setup.py` and the which-setup picture.

## 2026-11-30

- **These pages reorganised by reader**: a short README, one [setup guide](docs/guide.md) from the BIOS to the program
  running, the detail pages, reference pages, and every measurement in [docs/results](docs/results/README.md). Every old link still lands: moved sections
  are listed at the end of the page they left, with their old anchors.
- **NCCL fork on NVIDIA's NCCL 2.32.7**: the same commits replayed onto NVIDIA's `v2.32.7-1` tag. Release [v2.32.7-drmshare.1](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.7-drmshare.1)
  (`d7ad28e`). The older 2.32.6 branch and its releases stay as they were.
- **NCCL fork v2.32.7-drmshare.2** (`44bb010`): the first pair without VRAMShare is also said on standard error when
  `NCCL_DEBUG` is off. Before, only a WARN line said so, which NCCL prints only when `NCCL_DEBUG` asks for it. Seen on
  three RTX 3090s: a model server running as a systemd service, whose user was in no `render` group, sent every pair
  through system RAM without a word. Tested before release on both test machines.
- **The render group for every program that uses the fork**, services included:
  [nccl.md](docs/nccl.md#what-you-need) and [troubleshooting](docs/troubleshooting.md#nccl-every-pair-goes-through-host-memory-only-in-a-service).
- **The P2P guide's patched driver with VRAMShare's change, at every boot**: one build, one boot install
  ([boot-install.md](docs/boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install)). Tested over a
  reboot on three RTX 3090s, then with a new kernel, the rebuild and a kernel not yet booted, using a second installed
  kernel.

## 2026-11-29

- **The NCCL fork works with one process per GPU**: PyTorch DDP, vLLM, `torchrun`, `mpirun`
  ([nccl.md](docs/nccl.md#one-process-per-gpu-pytorch-vllm-torchrun-mpirun)). Before, it needed one process for all
  GPUs, as llama.cpp runs.
- **Prebuilt downloads** of the fork, for CUDA 12.9 and 13.5, from
  [v2.32.6-drmshare.1](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.6-drmshare.1) (`88ae22c`) on.
  Before, it had to be built.
- **16 MiB buffers for the fork's large lane** (`NCCL_VRAMSHARE_BUFFSIZE`), 4-10 % faster at large sizes than NCCL's
  4 MiB.
- **Every collective uses the two lanes** (`NCCL_VRAMSHARE_SPLIT_BYTES`): all-gather and reduce-scatter by their total
  size, broadcast, reduce, send/receive. Until then all-reduces only.
- **The fork chooses read or write mode** (`NCCL_VRAMSHARE_AUTO_PULL`, on by default). Before, every card wrote into the
  other. In the evening: **one mode for all the cards of a job**
  ([v2.32.6-drmshare.2](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.6-drmshare.2), `ca307b7`).
  The per-pair rule before that is `NCCL_VRAMSHARE_AUTO_PULL=2` now.
- **With real CUDA P2P too**: P2P for the small lane, VRAMShare in read mode for the large one
  (`NCCL_VRAMSHARE_OVER_P2P=auto`, fork commit `3695c41`,
  [v2.32.6-drmshare.3](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.6-drmshare.3)). Before, P2P
  came first everywhere, as `NCCL_VRAMSHARE_OVER_P2P=0` still does.
- **`NCCL_P2P_READ_ENABLE=1`** recommended for stock NCCL with real P2P and every card on CPU lanes.
- **vLLM on a Tesla V100** through volta-forever, with `tools/vllm-volta`.
- **Boot install**: [`scripts/vramshare-boot`](docs/boot-install.md), tested with four reboots on the closed 580 and on
  615 without a reboot.
- **The machine reset** with both cards of a pair named in `NCCL_VRAMSHARE_NOREAD`, one behind a B550's chipset
  ([troubleshooting](docs/troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).
- `tools/which-setup.py` and the which-setup picture; the benchmark tools in `tools/nccl-bench/`.
- "Experimental" said once, in the README, instead of on every page.

## 2026-11-28

- Tesla V100 + RTX 3080 12 GB on 580, the RTX 3080's window enlarged from 256 MB to 16 GB.
- [dmabuf-615.md](docs/dmabuf-615.md)'s D0 to D3 run again as written, from a fresh clone, on three RTX 3090s.
- Reports about VRAMShare, the NCCL fork and llama.cpp-vramshare go to this repository's issues; reports about CUDA P2P to
  the P2P guide's.

## 2026-11-27

- **The fork checks every pair before using it**: a pair that fails goes through system RAM.
- **`readback` became the fork's default ordering.** `release`, the default until then, is an opt-in for machines where
  every card's link is fast: a slow link breaks it, even on other pairs and in other programs.
- **`NCCL_VRAMSHARE_CHANNEL_MIX`**: part of the large lane's channels card to card, the rest through system RAM.
- The fork on a GTX 750 Ti (Maxwell), on three RTX 3090s for four hours on driver 615, and in rings over three, four and
  five GPU generations ([results](docs/results/README.md)).
- NVIDIA's `ForceP2P` key tried in the swapped slot layout and with a GTX 750 Ti
  ([how-it-works.md](docs/how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

## 2026-11-26

- **The NCCL fork** (on NCCL 2.32.6) with its VRAMShare transport, and its first results on the Tesla V100 + RTX 3090.
- **Four commits in llama.cpp-vramshare for llama.cpp's CUDA backend**: the tensor-parallel changes of
  [nccl.md](docs/nccl.md#faster-llamacpp-vramshares-tensor-parallel-changes).
- The V100 + RTX 3090 measured in both slot layouts; NVIDIA's `ForceP2P` key tried with the V100.

## 2026-11-25

- **These pages moved here from the P2P guide**, with their history, into their own repository.
- llama.cpp across an RTX 2060 + RTX 3060 on drivers 580, 595 and 615
  ([test-rig log](docs/results/test-rig-log.md)).
- llama.cpp-vramshare commit `4edab03`: ggml-vulkan's devices released at exit, against a crash at exit on driver 615.

## 2026-11-24

- **The `nvidia-drm` change**: the Tesla V100 pairs on NVIDIA's closed 580.178.04, verified on
  two machines.
- The port to driver 615 (Ubuntu's 615.71.09 open packages), verified on an RTX 2060 + RTX 3060; the same pair on 580
  (open modules) and 595.
