# RTX 3060 + RTX 3090 on the two CPU slots of an Intel Core i9-10900KF (works with limits)

**In short:** on an Intel desktop CPU two cards can write into each other's memory but not read it, so CUDA P2P is
impossible there on any driver. VRAMShare uses only writes on such a CPU: NCCL's exchanges ran 1.5 times as fast as
through system RAM, llama.cpp's tensor split read prompts 7 to 13 % faster and PyTorch trained 6.5 % faster, every
result right. The CUDA layer as first released read across there and copied wrong data; it now only pushes too.

| | |
|---|---|
| Result | works with limits |
| CPU | Intel Core i9-10900KF (Comet Lake, 10th generation), one socket |
| Board | Alienware, board 0N43JM (its chipset not recorded) |
| Cards | RTX 3060 12 GB (GA106) and RTX 3090 24 GB (GA102), each in a CPU slot at PCIe 3.0 x8; 123 GiB of RAM |
| Switches, splitters, cables | none |
| Software | Ubuntu 26.04, kernel 7.0, `intel_iommu=on iommu=pt`; the P2P guide's patched driver 620.73.04 (built on the machine; the pair refused for CUDA P2P, `TNS`) with VRAMShare's `nvidia-drm`; the NCCL fork at `2be69edb`; NVIDIA's NCCL 2.32.7 through the CUDA layer |
| Who, when | a reader's machine ([the P2P guide's issue 10](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/10)), lent to me; I ran everything over SSH, 2026-12-15 |

**Result:** two runs below: the NCCL fork, then the CUDA layer. The page for such machines:
[intel.md](../docs/intel.md).

**On the way:** in each run below.

**Not tested:** in each run below.

**The same machine with CUDA P2P:** the P2P guide's report of these cards, [core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/reports/core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md), for background.

The runs, as they were first written up:

## RTX 3060 + RTX 3090 on the two CPU slots of a Core i9-10900KF (works, writes only)

**In short:** on an Intel desktop CPU two cards can write into each other's memory but not read it, so CUDA P2P is
impossible there on any driver. VRAMShare's NCCL fork, from commit `2be69edb` on, uses only writes on such a CPU: NCCL's
exchanges ran 1.5 times as fast as through [system RAM](../docs/glossary.md#system-ram), llama.cpp's tensor split read
prompts 7-13 % faster and PyTorch trained 6.5 % faster. Every result was right. The page for such machines:
[intel.md](../docs/intel.md).

| | |
|---|---|
| Cards | RTX 3060 12 GB (GA106) and RTX 3090 24 GB (GA102), Ampere, each in a CPU slot at PCIe 3.0 x8 (root ports `00:01.0` and `00:01.1`) |
| Board | Alienware, Intel Core i9-10900KF (Comet Lake, 10th generation), 123 GiB of RAM; IOMMU on in passthrough (`intel_iommu=on iommu=pt`) |
| Software | Ubuntu 26.04, kernel 7.0; the P2P guide's patched driver 620.73.04 (open modules, built on the machine), VRAMShare's `nvidia-drm` built from the same tree; the NCCL fork at `2be69edb` against NVIDIA's NCCL `v2.32.7-1`, both built there for sm_86 with CUDA 13.5; llama.cpp with NCCL |
| Who, when | the reader of [the P2P guide's issue 10](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/10) lent the machine; I ran everything over SSH, 2026-12-15 |

**Result:**

The copy test (`p2p_dmabuf`, VRAMShare's `nvidia-drm` loaded):

- `NO_READ=1`, writes only: the RTX 3090 into the RTX 3060 and back, 64 MiB and 4 MiB, 6.57-6.58 GB/s, 0 wrong words.
- With reads: every word read across wrong (1,048,576 of 1,048,576 at 4 MiB), each `0xffffffff`, at an impossible 10
  GB/s. No line in the kernel log, no PCIe error report.
- CUDA: the patched driver refused the pair (`TNS`, both ways), by design. Loaded with `NVreg_RegistryDwords=ForceP2P=0x10`
  (writes forced on, reads left off), `nvidia-smi topo -p2p w` said `OK`, but `cudaDeviceCanAccessPeer` stayed 0 both
  ways and NVIDIA's NCCL logged that P2P is disabled. Reads forced on too was not run: every read would be wrong.

NCCL all-reduce, 32-bit floats, two cards, NVIDIA's NCCL 2.32.7 (`via SHM`, system RAM) against the fork with only
`NCCL_VRAMSHARE_TRANSPORT=1` (`via VRAM`, direct mode on both lanes), taken in the order A, B, A, B:

| Size | NVIDIA's NCCL | The fork | |
|---|---|---|---|
| 8 B | 10.4 µs | 5.9 µs | 1.8x |
| 1 MiB | 293 µs | 198 µs | 1.5x |
| 8 MiB and up | 4.0-4.1 GB/s | 6.0 GB/s | 1.5x |

llama.cpp, `-sm tensor -ts 2/1` (the RTX 3090 first), `llama-bench -r 10`, tokens per second, two rounds averaged:

| Model, test | layer split | NVIDIA's NCCL | the CUDA layer | the fork |
|---|---|---|---|---|
| Qwen3.8-27B Q4_K_M (dense), prompt 512 | 1,103 | 1,028 | 1,160 | 1,162 (+13.0 %) |
| the same, prompt 2,048 | 1,120 | 1,057 | 1,189 | 1,191 (+12.6 %) |
| the same, prompt 8,192 | 1,663 | 1,031 | 1,146 | 1,146 (+11.2 %) |
| the same, generation | 27.1 | 38.6 | 39.7 | 40.0 (+3.4 %) |
| Qwen4-35B-A3B UD-Q3_K_XL (mixture of experts), prompt 512 | 3,008 | 2,512 | 2,699 | 2,701 (+7.5 %) |
| the same, prompt 2,048 | 3,795 | 3,015 | 3,237 | 3,232 (+7.2 %) |
| the same, prompt 8,192 | 5,623 | 2,936 | 3,153 | 3,151 (+7.3 %) |
| the same, generation | 99.1 | 92.8 | 94.5 | 97.4 (+5.0 %) |

- The layer split does not use NCCL. It read long prompts fastest on both models, and was fastest at everything on the
  mixture of experts. On the dense model the tensor split with the fork generated fastest: 40.0 against 27.1.
- llama.cpp's server, the dense model, a q8_0 cache, greedy, 128 tokens: a 7,396-token prompt at 1,056 against 941
  tokens/s (+12.3 %), generation 37.3 against 36.0, and the answers byte for byte the same with both libraries.
- "The CUDA layer" is NVIDIA's NCCL through [VRAMShare's CUDA layer](../docs/cuda-layer.md) with `NCCL_P2P_LEVEL=SYS`, in
  its version of 2026-12-15 ([On the way](#on-the-way-core-i9-10900kf)).

PyTorch, `torchrun --nproc_per_node=2`, the fork through `LD_PRELOAD`: all-reduce 6.06 against 4.05 GB/s from 128 KiB,
0 wrong; training a GPT model of 350M parameters with DDP, 7,784 tokens/s against 7,311 with PyTorch's own NCCL 2.27.5
(+6.5 %) and 7,431 with NVIDIA's 2.32.7 (+4.8 %).

Every result was checked: the back-to-back test (`ncclmp stale`) in 18 runs, one process for both cards and one per
card, 32-bit and bf16 floats, small and large sizes, in place, inside CUDA graphs, every collective, 0 wrong. Then 20
minutes of it through the write-only route: 224 rounds, every element right, nothing in the kernel log.

Strata's split engine (Qwen3.8-Flash-Next IQ3_S, 8K prompts): no gain. The fork stayed 2-8 % behind NVIDIA's NCCL through
system RAM in every setting tried (at best 703 against 715-721 tokens/s). Strata streams most of that model from system RAM in every prompt, and
while both cards take data from RAM at full speed, an all-reduce card to card drops from 6.0 to 2.8 GB/s, through system
RAM from 4.0 to 3.0.

<a id="on-the-way-core-i9-10900kf"></a>
**On the way:**

- Release `.5` checked the pair by reading 16 bytes back across, which fails on this CPU, and sent the pair through
  system RAM. The fork from `2be69edb` on checks such a pair by writing only and runs it in direct mode.
- The fork's one-shot all-reduce on the direct route hung on the 512th call recorded in one CUDA graph, with both cards
  in one process. It is off by default on these CPUs.
- The CUDA layer did nothing for a user without root (it took the root-only option file for "off"). Once that was fixed
  it copied wrong data between the cards on this CPU, because it read across. Both fixed on 2026-12-15: it now writes
  only on such a pair. VRAMShare's option in `nvidia-drm` is now readable by every user.
- llama.cpp built against Ubuntu's CUDA 12.4 runtime with CUDA 13.5's compiler failed with `CUDA error: invalid
  argument`: build with `-DCUDAToolkit_ROOT` pointing at the toolkit whose compiler you use.

**Not tested:** vLLM, three or more cards, a card behind the chipset, other Intel generations, the cards' own reads
forced on (`ForceP2P` with reads), the fork's copy-engine lane as a default here.

## RTX 3060 + RTX 3090, Intel Core i9-10900KF, the P2P guide's patched driver 620 (works, writes only)

**In short:** an Intel Core CPU passes writes between its slots but not reads. The layer as released did nothing there
for a user without root, and once that was fixed it read across and copied wrong data. Both are fixed (2026-12-15): on
such a CPU the layer now only pushes, and NVIDIA's own NCCL through it reaches the NCCL fork's speed.

| | |
|---|---|
| Cards | RTX 3060 12 GB and RTX 3090 24 GB, each in a CPU slot at PCIe 3.0 x8 |
| Board | Alienware, Intel Core i9-10900KF (10th generation), IOMMU in passthrough |
| Software | Ubuntu 26.04, kernel 7.0, the P2P guide's patched driver 620.73.04 with VRAMShare's `nvidia-drm` (the pair refused for CUDA P2P, `TNS`); NVIDIA's NCCL 2.32.7, PyTorch's own NCCL 2.27.5, llama.cpp built with NCCL |
| Who, when | a reader's machine ([the P2P guide's issue 10](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/10)), run by me over SSH, 2026-12-15 |

**Result:**

- `tools/cuda-layer/check.sh`: copies between the cards 6.6 GB/s through the layer against 3.0 through system RAM, every
  word right. A `cudaIpc` buffer of one card opened on the other by a program other than NCCL is refused (`peer access
  is not supported between these two devices`, NVIDIA's own answer without P2P): such a program would read across.
- PyTorch with its own NCCL through the layer, `NCCL_P2P_LEVEL=SYS`: all-reduce 6.0-6.14 GB/s, the NCCL fork's speed,
  against 4.05 through system RAM.
- llama.cpp, tensor split, NVIDIA's NCCL through the layer, Qwen3.8-27B Q4_K_M: prompts 1,146-1,189 tokens/s against
  1,028-1,057 without it (+11-13 %), generation 39.7 against 38.6; Qwen4-35B-A3B: prompts +7 %, generation 94.5 against
  92.8. The full table: [results/nccl.md](#rtx-3060--rtx-3090-on-the-two-cpu-slots-of-a-core-i9-10900kf-works-writes-only).

**On the way:**

- The option file `/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` is readable by root only in `nvidia-drm`
  builds before 2026-12-15. The layer took "cannot read it" for "off" and carried no pair for any other user. It now
  takes a root-only file as on, and VRAMShare's change makes the file readable by everyone.
- Then the layer's copies came out wrong: it had the receiving card read from the sender (it pulls where both cards
  have their own CPU slot), and every such read returns `0xffffffff` on this CPU. It now recognises an Intel Core CPU
  and pushes every copy there, sets `NCCL_P2P_READ_ENABLE=0`, and opens the other card's `cudaIpc` buffers only for
  NCCL.

**Not tested:** vLLM, three or more cards, other Intel generations.
