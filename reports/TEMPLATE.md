# Report template: what to gather from your machine

- **What you get:** a list of everything a report needs, why each thing matters for memory sharing between your
  cards, and the command that shows it. Then the report itself, to copy and fill in. A report like this saves the next
  owner of the same board or cards an evening, working or not.
- **The quick way:** most of it comes from one command, run in this repository's folder (it changes nothing):

  ```bash
  python3 tools/which-setup.py --test --report
  ```

  Its last part is a report in the shape below, with a file name. Fill in the lines in `[brackets]`, check the rest
  against the list, and paste it into [a new issue](https://github.com/Cinderella-Man/vramshare/issues/new?template=report.yml).
  An AMD or Intel card is listed by its chip (Navi 21, Battlemage G21): write its model, memory and slot.
- **Not on one machine yet?** The list below is also what to write down while you set up, so nothing has to be looked
  up later.

## What to gather

The machine. What matters most is where each card sits: in a slot wired to the CPU, behind the board's chipset, behind
a PCIe switch, or on a splitter, riser or cable. That decides whether the cards can reach each other's memory and how
fast.

| What | Why it matters | How to find it |
|---|---|---|
| **CPU**, and how many sockets | An Intel desktop CPU (Core) passes writes between its slots but not reads; between two sockets copies can be slower than system RAM | `lscpu \| grep -E 'Model name\|Socket'` |
| **Board**: maker, model and chipset (B550, X570, Z390, ...) | Two cards behind one chipset could not reach each other on an AMD B550 and an Intel Z390; on an AMD X570 they could. The BIOS options differ per board | `cat /sys/class/dmi/id/board_vendor /sys/class/dmi/id/board_name`; the chipset is on the maker's page for the board |
| **BIOS** version, and the settings you changed | Above 4G Decoding and Resizable BAR give the cards their memory windows; Secure Boot blocks unsigned modules; bifurcation splits a slot | `cat /sys/class/dmi/id/bios_version`; the settings: write down what you set |
| **Each card**: maker, model, memory, generation | Memory sharing works across generations and vendors, but each card's driver and window size differ | NVIDIA: `nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total --format=csv`; AMD and every card: `lspci -nn \| grep -E 'VGA\|3D\|Display'` |
| **Where each card sits**: CPU slot, chipset slot, or behind a PCIe switch | A chipset slot caps the speed; a Tesla V100 in a chipset slot froze while another card read it | `lspci -tv`, `nvidia-smi topo -m`, the board manual's slot table; `which-setup.py` names it for each NVIDIA card |
| **A PCIe switch card**, and its model (PEX8749, PEX88096, ...) | Cards behind one switch reach each other without the CPU; the switches of a mining board carried nothing | `lspci \| grep -i -E 'PLX\|PEX\|ASMedia\|switch'` |
| **A splitter, riser, OCuLink cable or M.2 adapter**, and which card is on it | They change the link, and some do not train at full speed. Software cannot see a splitter: write it down | by hand: what you plugged where |
| **Each card's link** under load (PCIe generation and width) | The slowest link sets every speed between two cards | `sudo lspci -vv -s <bus> \| grep LnkSta` while the card is busy; an idle card drops to 2.5 GT/s |
| **Memory window** of each card (BAR1 on NVIDIA, the large BAR on AMD) | The other card reaches this card's memory through it | NVIDIA: `nvidia-smi -q -d MEMORY \| grep -A3 BAR1`; any card: `sudo lspci -vv -s <bus> \| grep Region` |
| **IOMMU** mode | Translating instead of passthrough can drop the copies | `cat /proc/cmdline` (`iommu=pt`) |
| **Driver** of each card; VRAMShare's option loaded or not | VRAMShare's `nvidia-drm` must match the driver version | `cat /proc/driver/nvidia/version`; `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf`; AMD: the kernel (`uname -r`) and ROCm version |
| **OS and kernel** | Builds depend on them | `uname -r`; `grep PRETTY /etc/os-release` |

The result. A copy that "finishes" is not proof: on some boards nothing arrived and nothing was logged.

| What | How |
|---|---|
| **The copy test**, every word checked, both directions | [guide step 8](../docs/guide.md#8-copy-between-the-two-cards): `./p2p_dmabuf 0 1 64` and `./p2p_dmabuf 1 0 64`; their last lines (`ALL OK`, the speed, the `dma-buf in the kernel` line) |
| **Your program, with and without VRAMShare** | the same command and settings twice: once through system RAM (NVIDIA's NCCL as usual), once with VRAMShare (the NCCL fork, or the Vulkan program sharing memory). Tokens per second for a prompt and for generation, or ms per step. `NCCL_DEBUG=INFO` shows the route: `via VRAM` lines |
| **The kernel log** from the time of the run | `sudo dmesg \| tail -50`: `Xid`, `AER`, `DMAR`, `amdgpu` lines |
| **What went wrong on the way** | the error line from the screen, and what fixed it |

## The report, to copy

```markdown
# <Cards>, <board or what is special> (<works | works with limits | does not work>)

**In short:** what you ran and what you saw, in a sentence or two: faster, slower, the same, an error.

| | |
|---|---|
| Result | works, works with limits, or does not work |
| CPU | model; the number of sockets if more than one |
| Board | maker and model (its chipset); BIOS version; the settings you changed |
| Cards | each card: maker and model, memory, the slot (CPU lanes, behind the chipset, behind a switch), its link (PCIe 4.0 x16), its memory window |
| Switches, splitters, cables | a PCIe switch card and its model, a splitter, a riser, an OCuLink cable, an M.2 adapter, and which card is on it; or none |
| Software | OS, kernel, each card's driver, VRAMShare's `nvidia-drm` and the NCCL fork's release, IOMMU mode |
| Who, when | your GitHub name, or "anonymous"; the date |

**Result:** the copy test both ways, and your program's numbers with and without VRAMShare.

**On the way:** what went wrong before it worked, with the error line.

**Not tested:** what you did not try.
```

## The file name

Every report here is a file named after its hardware: `<cpu>_<board>_<card>_<card>.md`. Lowercase, `-` inside a part,
`_` between parts. `which-setup.py --report` suggests one for the NVIDIA cards.

- **CPU**: `ryzen9-3900x`, `core-i9-10900kf`, `xeon-e5-2690v4`, `epyc-7302`; two or more sockets `2x-xeon-e5-2699v3`.
- **Board**: maker and model, `msi-mpg-b550-gaming-plus`, `gigabyte-x570-aorus-ultra`; if you do not know the model,
  the chipset (`x99`, `am5`).
- **Cards**: one part each, equal cards counted: `rtx3090`, `2x-tesla-p40`, `rx6800xt`, `radeon-ai-pro-r9700`. Cards in
  slots wired to the CPU come first.
- **Where a card sits**, when it is not a CPU slot: `-chipset`, `-splitter`, `-riser`, `-oculink`, `-m2`, or the switch
  it is behind (`-pex8749`, `-asm1184e`).

Example: `ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3090_tesla-v100-32gb-chipset.md` is an RTX 3090 in the CPU slot
and a Tesla V100 behind the chipset of an MSI MPG B550 GAMING PLUS.

## What not to paste

Host names, user names, serial numbers, GPU UUIDs and IP addresses do not belong in a report. `which-setup.py`'s report
block leaves them out. Its main output, above the report, names folders on your machine, such as your home folder:
look it over before you paste it, or paste only the report block.
