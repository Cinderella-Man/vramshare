# Set up VRAMShare, step by step

- **What you get:** llama.cpp, PyTorch or vLLM running one model across cards that CUDA will not connect, with the
  data going card to card instead of through [system RAM](glossary.md#the-detour-through-system-ram).
- **Who it is for:** two or more NVIDIA cards on Ubuntu 26.04, from a GTX 750 Ti (Maxwell) to an RTX 3090 (Ampere):
  of different generations, or any two cards, identical ones too, on an Intel Core CPU.
  An AMD Radeon card beside an NVIDIA card has its own page: [amd.md](amd.md).
  Step 1 tells you in a minute whether your cards need this page or [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access)
  instead.
- **What you need first:** at least one card in a [slot wired to the CPU](glossary.md#cpu-slot-cpu-lanes-chipset-slot)
  (two cards behind the same chipset could not share on two of the three boards tried), and a console or SSH (step 7
  stops the desktop until the next reboot).

This one page goes from the BIOS to your program running. Where a step differs by card, it says so. Each step ends
with a check, and links to a page with every detail for when your machine differs. Steps 2 to 8 make the cards share
memory, step 9 makes your program use it, and step 10 keeps it after a reboot. A word you do not know is in
[the glossary](glossary.md).

## 1. Check your machine

Get this repository at its newest release, then ask your machine:

```bash
git clone --branch v2026.12.19.2 https://github.com/Cinderella-Man/vramshare.git ~/vramshare
```

Git's note about a "detached HEAD" is expected: the clone holds the release.

```bash
python3 ~/vramshare/tools/which-setup.py
```

This tells you which setup fits your cards before you change anything. It looks at each card and slot and names the
setup for each pair of cards. It changes nothing.

- **It names CUDA P2P for every pair** (two RTX 3090s, say): follow
  [the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) instead. CUDA P2P works for every
  CUDA program, with no fork. Once P2P works, `NCCL_P2P_READ_ENABLE=1` is worth timing with two cards in the CPU slots
  of one board: each card then reads from the other instead of writing. It was about 6 % faster on two RTX 3090s on an
  AMD board, and slower on two readers' machines (llama.cpp's prompts by 45 % and 15 %). Leave it off when a card sits
  behind the chipset: there it was 43 % slower.
- **It names VRAMShare** (a Tesla V100 with an RTX 3090, say): go on here. It marks each step below as done or to
  do; run it again after each one.

## 2. Set the BIOS

Four settings let the cards show their memory to each other and let you load the module of step 6:

- **Above 4G Decoding: on.** Without it, nothing larger than 256 MB can be shared.
- **Resizable BAR: on**, if the BIOS has it.
- **IOMMU** (AMD-Vi or VT-d): on or auto.
- **Secure Boot: off.** The kernel refuses the module you build in step 6 otherwise.

Board makers name these differently. [machine-setup.md](machine-setup.md#1-bios) lists the names.

## 3. Put the IOMMU in passthrough mode

The [IOMMU](glossary.md#iommu-passthrough-iommupt) decides which device may touch which memory. One kernel option
lets one card's copies into the other. Every VRAMShare test ran with it.

AMD:

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 iommu=pt"/' /etc/default/grub
```

Intel:

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 intel_iommu=on iommu=pt"/' /etc/default/grub
```

Then:

```bash
sudo update-grub && sudo reboot
```

Check: `cat /proc/cmdline` contains `iommu=pt`.

## 4. Check each card's memory window

A card shares only what fits its [memory window](glossary.md#bar1-the-memory-window) (BAR1). This shows how large
each card's window is:

```bash
for d in $(lspci -D -d 10de::0300 | awk '{print $1}') $(lspci -D -d 10de::0302 | awk '{print $1}'); do echo "$d $(sudo lspci -vv -s $d | grep -oE 'Region 1:.*|BAR 1: current size.*' | tr '\n' ' ')"; done
```

- **At least the card's memory** (`[size=32G]` on an RTX 3090 or a Tesla V100): good.
- **`[size=256M]` on a Pascal or Maxwell card:** that window is fixed. Such a card shares buffers of up to about
  200 MB.
- **`[size=256M]` on a Turing or newer card:** enlarge the window first, as in
  [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory).

## 5. Install the driver

VRAMShare runs on NVIDIA's own driver, as Ubuntu packages it. Your oldest card decides which version.

**A Tesla V100, a Pascal or a Maxwell card in the machine:** NVIDIA's closed driver 580. If another NVIDIA driver is
installed, follow [volta-dmabuf.md V1](volta-dmabuf.md#v1-switch-to-nvidias-closed-580-driver) instead: it removes
that one first.

```bash
sudo apt install nvidia-driver-580 nvidia-kernel-source-580
sudo apt-mark hold $(dpkg -l | awk '/^(ii|hi)/ && /-580/ {print $2}')
sudo reboot
```

Check: `nvidia-smi` lists both cards with driver 580 (580.196.07 when this was written), and
`ls -d /usr/src/nvidia-$(modinfo -F version nvidia)` prints the folder of its source.

**Only Turing or newer cards:** Ubuntu's open driver 620 (the one `ubuntu-drivers` recommends). First see whether
another driver's packages are held:

```bash
apt-mark showhold
```

Nothing listed, or only packages with `620` in their names: install it by name.

```bash
sudo apt install -y nvidia-driver-620-open
```

Packages of another driver branch listed (`580`, `595`, `615`, ...): apt does not replace a held driver, and the
install above stops with `nvidia-kernel-common-620 Conflicts nvidia-kernel-common`. Release them, look at what apt
would do, then install 620 and remove them in one command. The lines below are for `580`; put in the number
`apt-mark showhold` printed:

```bash
apt-mark showhold | tee ~/holds-before-620.txt
dpkg -l | awk '/^(ii|hi)/ && $2 ~ /-580/ {print $2}' | xargs sudo apt-mark unhold
```

```bash
apt-get -s install nvidia-driver-620-open $(dpkg -l | awk '/^(ii|hi)/ && $2 ~ /-580/ {print $2 "-"}')
```

Every `Remv` line must name a package with `580` in it, every `Inst` line one with `620`. Then for real:

```bash
sudo apt install -y nvidia-driver-620-open $(dpkg -l | awk '/^(ii|hi)/ && $2 ~ /-580/ {print $2 "-"}')
```

`dpkg -l` marks held packages `hi`, so the pattern takes `hi` as well as `ii`. A line `dpkg:
nvidia-kernel-common-580: dependency problems, but removing anyway as you requested` is expected: its 620 replacement
comes in the same command. (On my test rig, from NVIDIA's closed 580.178.04 with its packages held: 21 packages out,
21 in.) A 615.71.09 build of this setup installed for every boot: first
[boot-install.md](boot-install.md), step 1.

```bash
sudo reboot
```

Then hold its packages, so that no update moves the driver away from the module you build next:

```bash
dpkg -l | awk '/^(ii|hi)/ && $2 ~ /620/ {print $2}' | xargs sudo apt-mark hold
```

Check: `cat /proc/driver/nvidia/version` shows `620.73.04`, and `/usr/src/nvidia-620.73.04` exists. (Ubuntu's archive
no longer has 615.71.09, which this guide used before: `nvidia-driver-615-open` now installs 620.73.04.)

<a id="6-build-drmshares-nvidia-drm"></a>
## 6. Build VRAMShare's nvidia-drm

This builds the one driver module that VRAMShare replaces, [`nvidia-drm`](glossary.md#kernel-module-nvidia-drm), with
the sharing option in it. It copies the driver's own source and applies VRAMShare's change to it as a patch. Only
`nvidia-drm.ko` is used. Nothing is installed yet.

Driver 580 (Ubuntu's 580 source builds on kernel 7.0 as it is; the patch is VRAMShare's change):

```bash
cp -a /usr/src/nvidia-$(modinfo -F version nvidia) ~/nv580-src
cd ~/nv580-src
patch -p2 < ~/vramshare/scripts/boot/peer-vidmem-dmabuf-580.diff
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm nvidia-drm.ko | grep peer
```

Driver 620 (the first patch is Ubuntu's own build fix for kernel 7.0, listed in the source's `dkms.conf`; the second is
VRAMShare's change, the file written for 615, which fits 620 as it is):

```bash
cp -a /usr/src/nvidia-620.73.04 ~/nv620-src
cd ~/nv620-src
patch -p1 < patches/buildfix_kernel_7.0-dma_buf_invalidate_mappings.patch
patch -p2 < ~/vramshare/scripts/boot/peer-vidmem-dmabuf-615.diff
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm nvidia-drm.ko | grep peer
```

Expected: a minute or two of build, then a line that starts with `peer_vidmem_dmabuf:`. On an older 615.71.09 install the
same way works with `/usr/src/nvidia-615.71.09`, its two fixes (`buildfix_kernel_7.0-dma_buf_invalidate_mappings.patch`
and `buildfix_kernel_7.0-cxl_structs.patch`) and `~/nv615-src`; a build that stops at `field 'cxlds' has incomplete
type` lacks the second one ([dmabuf-615.md D1](dmabuf-615.md#d1-build-nvidia-drm-with-the-option)).

## 7. Load it until the next reboot

This swaps the module in by hand, so you can test before anything is installed. A reboot undoes it.

The desktop holds `nvidia-drm`, so it has to stop. The first line makes the machine reboot by itself after a kernel
crash instead of hanging. Driver 620: `~/nv620-src` in place of `~/nv580-src`.

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager
sudo rmmod nvidia_drm
sudo insmod ~/nv580-src/nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1
sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`. A reboot brings the stock module and the desktop back. Step 10 keeps it for every boot.

## 8. Copy between the two cards

This is the proof that data really crosses between your two cards. The test shares one card's memory with the other,
copies both ways and checks every word:

```bash
sudo apt install -y libvulkan-dev libegl1 libdrm2
cd ~/vramshare/tools
g++ -O2 -std=c++17 p2p_dmabuf.cpp -o p2p_dmabuf -lvulkan
./p2p_dmabuf 0 1 64
./p2p_dmabuf 1 0 64
```

`libegl1` and `libdrm2` are for NVIDIA's Vulkan driver, which a machine without a desktop may lack
([troubleshooting](troubleshooting.md#vulkan-finds-no-nvidia-card-on-a-machine-with-no-desktop),
[`-7`](troubleshooting.md#vkcreatedevice-returns--7-the-dma-buf-extension-is-missing-on-a-machine-without-a-desktop)).

The GPU numbers are `nvidia-smi`'s. The first card owns the memory and the second copies into it.

Expected: each run ends with `ALL OK`, and its `dma-buf in the kernel` line says `nvidia_drm`. That line reads a
kernel list only root can read: run as your normal user, the test prints `dma-buf exporter: ... not readable`
instead, which is fine; run it once with `sudo` to see the line.

**On an Intel Core CPU** (desktop or laptop), run both with `NO_READ=1` in front (`NO_READ=1 ./p2p_dmabuf 0 1 64`).
Such a CPU passes writes between its slots but not reads, so without it every word read across comes back wrong.
VRAMShare uses only the writes there: [intel.md](intel.md).

With three or more cards, `python3 ~/vramshare/tools/which-setup.py --test` runs this test on every pair that takes
VRAMShare, both ways (writes only on an Intel Core CPU), and prints one line per direction.

- **`B cannot import A's dma-buf: no common memory type`:** the stock module is loaded. Repeat step 7.
- **Wrong words:** the board does not carry traffic between these two slots. See
  [troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives).

## 9. Run your program

Now your programs can use it. CUDA programs (llama.cpp, PyTorch, vLLM) move data between cards through
[NCCL](glossary.md#nccl), and they reach VRAMShare through an NCCL fork: a drop-in `libnccl.so.2` with one more
route. Programs need no change. Get it once:

```bash
R=https://github.com/Cinderella-Man/nccl-vramshare/releases/download/v2.32.7-vramshare.8
A=nccl-vramshare-2.32.7-41ee28f-cuda12.9-x86_64       # or nccl-vramshare-2.32.7-41ee28f-cuda13.5-x86_64
wget $R/$A.tar.xz $R/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar xf $A.tar.xz
export NCCL_DIR=$PWD/$A                              # lib/libnccl.so.2, include/nccl.h
```

With a Maxwell, Pascal or Volta card in the machine, keep the CUDA 12 build: CUDA 13 dropped them. With Turing or
newer cards only, either build works.

On an Intel Core CPU this download is all the fork needs: from release `.6` on it has the cards write only
([intel.md](intel.md)).

**Or keep NVIDIA's own NCCL** and use [the CUDA layer](cuda-layer.md) instead of the fork: one library put first in
`LD_LIBRARY_PATH`, nothing swapped. It is the simpler route for PyTorch and vLLM, and the only one that turns vLLM's own
all-reduce on. The fork stays faster for llama.cpp's prompts on slow slots. That page has its own steps and checks.

Every program that uses the fork must be able to open the cards' render nodes. Add your user to the `render` group,
then log in again:

```bash
sudo usermod -aG render $USER
```

A systemd service needs `SupplementaryGroups=render` in its unit instead.

### llama.cpp

Use llama.cpp's CUDA backend, built with NCCL. It was faster than the Vulkan backend on every pair where both ran.
Building it needs a CUDA toolkit. With a Tesla V100, a Pascal or a Maxwell card it must be CUDA 12: Ubuntu's
`nvidia-cuda-toolkit` package (12.4) works.

```bash
cd ~/vramshare
git submodule update --init --depth 1 tools/llama.cpp
cmake -S tools/llama.cpp -B tools/llama.cpp/build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON \
  -DNCCL_ROOT=$NCCL_DIR -DCMAKE_CUDA_ARCHITECTURES="70;86"
cmake --build tools/llama.cpp/build-cuda -j8 --target llama-bench llama-perplexity llama-server
```

Put your cards' compute capabilities in `CMAKE_CUDA_ARCHITECTURES`: 50 for a GTX 750 Ti, 70 for a V100, 75 Turing,
86 RTX 30, 89 RTX 40. CMake's output must say `Found NCCL`. Then run:

```bash
export LD_LIBRARY_PATH=$NCCL_DIR/lib
tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 128
```

Nothing else to set: from release `.7` on, the fork turns VRAMShare on by itself once VRAMShare's option is loaded.
On drivers 580 (closed), 615 and 620 it also sends the small calls card to card, by NCCL's own kernels instead of
system RAM: token generation as fast as with CUDA P2P ([direct mode](nccl.md#direct-mode-small-calls-card-to-card-too)).
With three cards and one of them in a slot behind the chipset (the third slot on most X570 and B550 boards) it moves
calls up to 16 MiB that way too. On three RTX 3090s that made prompts about 9 % faster, as fast as with
CUDA P2P.

With release `.6` or older, set `export NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304` as well, plus
`NCCL_VRAMSHARE_DIRECT=1` on drivers 580 (closed) and 615, and `NCCL_VRAMSHARE_SPLIT_BYTES=16777216` with three cards
and one behind the chipset.

Check that it is used: with `NCCL_DEBUG=INFO` the log has `VRAMShare:` lines and connections `via VRAM`.

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 16 -r 1 2>&1 | grep -E 'VRAMShare|via'
```

On cards with different amounts of memory, split by memory with `-ts`: without it, `-sm tensor` gives every card an
equal share and the smaller card runs out first. The faster settings, a server command and what each line of the log
means: [nccl.md](nccl.md#faster-llamacpp-vramshares-tensor-parallel-changes).

### PyTorch and vLLM

They bring their own NCCL. Point them at the fork:

```bash
export LD_PRELOAD=$NCCL_DIR/lib/libnccl.so.2
export VLLM_NCCL_SO_PATH=$LD_PRELOAD          # vLLM only: its own NCCL wrapper
torchrun --nproc_per_node=2 train.py
```

Check that it is used: `NCCL_DEBUG=INFO` prints `NCCL version 2.32.7`, not the wheel's, and `via VRAM` lines.

- **With a Tesla V100**, also set `CUDA_DEVICE_MAX_CONNECTIONS=1`. Without it the fork's copies on a V100 slow down.
- **vLLM on a Tesla V100** runs through volta-forever ([how](nccl.md#vllm-on-a-tesla-v100-through-volta-forever)).
  Built from its `main`, in one process: `VF_AUDIT_MAP=libnccl.so.2=$NCCL_DIR/lib/libnccl.so.2 vf vllm serve ...
  --tensor-parallel-size 2`. With its release v0.1.6, one process per card, which
  [tools/vllm-volta](../tools/vllm-volta) starts.
- **vLLM with a Turing card beside an Ampere one** needs `--dtype float16 --attention-backend TRITON_ATTN`.

Everything else these programs need, containers included:
[nccl.md](nccl.md#what-it-needs-beyond-the-one-process-setup).

### Vulkan programs

They use VRAMShare directly, with no fork. llama.cpp's Vulkan backend has a shared-memory all-reduce in the copy pinned
here: [volta-dmabuf.md V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory).

## 10. Load it at every boot

This makes the setup permanent, and removable with one command. Until now the module is gone after a reboot. `scripts/vramshare-boot` installs it for every boot, next to the stock
module, and rebuilds it after kernel and driver updates. It builds and checks first, and lists every file it would
write:

```bash
cd ~/vramshare   # this repository
sudo scripts/vramshare-boot install --dry-run
```

```bash
sudo scripts/vramshare-boot install --yes
```

```bash
sudo reboot
```

Check after the reboot, with the desktop running: `sudo cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` prints
`Y`, and `sudo vramshare-boot check` ends with `BOOT INSTALL OK`. With the P2P guide's patched driver on the same
machine, use its boot install instead: [boot-install.md](boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install).

To go back to the stock module: `sudo vramshare-boot uninstall --yes`, then reboot.

## Update to a newer release

Each release is on the [releases page](https://github.com/Cinderella-Man/vramshare/releases), with what it changes.
This moves your clone to the newest one:

```bash
cd ~/vramshare && git fetch --tags && git checkout "$(git tag -l 'v2*' --sort=-v:refname | head -1)"
```

With the boot install of step 10, install it again, then reboot:

```bash
sudo scripts/vramshare-boot install --yes
```

Expected after the reboot: `sudo vramshare-boot version` prints `installed:` with the release you checked out.
Without the boot install, run steps 6 and 7 again.

## When something goes wrong

[troubleshooting.md](troubleshooting.md) lists every problem seen so far, by what you see on the screen.

<a id="tell-us-how-it-went"></a>
## Tell me how it went

Working or not, your cards and board help the next reader: every report goes into
[the compatibility table](compatibility.md) and a file in [reports/](../reports/README.md). What to gather, and the command for
each: [reports/TEMPLATE.md](../reports/TEMPLATE.md). The quick way is `python3 ~/vramshare/tools/which-setup.py --test --report`;
send it and what happened as [a new issue](https://github.com/Cinderella-Man/vramshare/issues/new?template=report.yml).
