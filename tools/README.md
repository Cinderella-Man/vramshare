# tools

- **What you get:** the programs the guides run, and the pinned code they build.
- **Who it is for:** you are following [the guide](../docs/guide.md) and want to know what a tool does, or you want to
  repeat a measurement on your own cards.

**Ask your machine which setup fits**

- [`which-setup.py`](which-setup.py): which setup fits the cards in this machine. It asks the questions of the
  README's picture as one command.
- [`ci/`](ci): the checks that run on every change and every day, with no GPU:
  [![check](https://github.com/Cinderella-Man/vramshare/actions/workflows/check.yml/badge.svg)](https://github.com/Cinderella-Man/vramshare/actions/workflows/check.yml) for the pages and `which-setup.py`, and
  [![build](https://github.com/Cinderella-Man/vramshare/actions/workflows/build.yml/badge.svg)](https://github.com/Cinderella-Man/vramshare/actions/workflows/build.yml)
  for the code. `test_which_setup.py` runs `which-setup.py` on made-up machines and checks what each is told;
  `check-links.py` checks every link into this repository and into the P2P guide; `check-versions.py` checks that
  the NCCL fork release and the geforce-bar1-resize pin agree across the pages; `build-check.sh` builds
  `nvidia-drm` with VRAMShare's change on every driver Ubuntu ships, `amdgpu_nv_peer` and the CUDA layer.

**Check that the cards share memory**

- [`p2p_dmabuf.cpp`](p2p_dmabuf.cpp): the Vulkan test. It shares memory, copies both ways and checks every word.
- [`staged_baseline.cu`](staged_baseline.cu): CUDA through system RAM, the baseline.
- [`keep_busy.cu`](keep_busy.cu): keeps a receiving card out of its idle state.
- [`bar1_probe.cpp`](bar1_probe.cpp): how much host-visible video memory Vulkan can map.
- [`p2p_iomem.cu`](p2p_iomem.cu): the P2P guide's I/O-memory route, compared in volta-dmabuf.md.

**An AMD card beside an NVIDIA card** ([docs/amd.md](../docs/amd.md))

- [`amd/amdgpu_nv_peer.c`](amd/amdgpu_nv_peer.c): a small GPL module that lets `amdgpu` hand its video memory to
  NVIDIA cards; `make -C amd`, then `sudo insmod amd/amdgpu_nv_peer.ko`.
- [`amd/xv_lookup.cu`](amd/xv_lookup.cu): random lookups by an NVIDIA card in a table held in its own VRAM, an AMD
  card's VRAM and system RAM.
- [`amd/xv_ssd.c`](amd/xv_ssd.c): the same lookups from an SSD, for comparison.
- [`amd/xv_dmabuf.cpp`](amd/xv_dmabuf.cpp): the copy test of `p2p_dmabuf.cpp` for any two cards, NVIDIA or AMD, and
  the same copy through system RAM.
- [`amd/vramshare_cuda.h`](amd/vramshare_cuda.h): a CUDA pointer into another card's memory from its dma-buf.
- [`amd/nccl-bridge/`](amd/nccl-bridge/README.md): PyTorch and vLLM across an NVIDIA and an AMD card: a library that
  answers NCCL's calls on both, its tests, and `examples/run-pair.sh` to start a job on both cards.

**Run your program**

- [`cuda-layer/`](cuda-layer/README.md): VRAMShare's CUDA layer, a library in front of NVIDIA's `libcuda` that lets
  NVIDIA's own NCCL, PyTorch and vLLM go card to card without the NCCL fork; `check.sh` checks it on your cards
  ([docs/cuda-layer.md](../docs/cuda-layer.md)).

- [`vllm-volta`](vllm-volta): vLLM tensor parallelism with a Tesla V100 beside newer cards, for volta-forever's
  release v0.1.6. It starts a process per card, the V100's through volta-forever, for `vllm serve` or your own
  program. volta-forever's `main` needs no script: vLLM's own start, every card through `vf`
  ([nccl.md](../docs/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)).

**Measure the NCCL fork**

- [`stale_test.cu`](stale_test.cu): thousands of NCCL all-reduces back to back, every element checked
  ([nccl.md](../docs/nccl.md)).
- [`nccl-bench/`](nccl-bench/README.md): the tools behind the NCCL fork's numbers with one process per GPU: `ncclmp`
  (NCCL speed and correctness without MPI), PyTorch DDP and GPT training benchmarks, vLLM tensor parallelism with
  answer hashes, the wrappers that log each run, the suites, and the scripts that make the tables; with the command
  behind each published table.
- [`nccl-release/`](nccl-release/build.sh): how the NCCL fork's prebuilt libraries on its releases are made.
  `build.sh` builds both (CUDA 12.9 for Maxwell to Ada, CUDA 13.5 for Turing to Blackwell, every collective) in
  NVIDIA's CUDA images on Ubuntu 22.04 (pinned by digest). It packs each with its headers, licenses, a README,
  BUILDINFO and SHA256SUMS.

**Pinned code**

Pinned submodules: the changed `nvidia-drm` for 580 and 615 (`open-gpu-kernel-modules-580`, `-615`), the changed
llama.cpp (`llama.cpp`) and the NCCL fork (`nccl-vramshare`).
