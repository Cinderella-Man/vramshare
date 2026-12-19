# tools/cuda-layer

- **What you get:** the source of VRAMShare's CUDA layer, how to build it, and the tests behind its numbers.
- **Who it is for:** you want to build the layer, check it on your cards, or change it. To use it, read
  [docs/cuda-layer.md](../../docs/cuda-layer.md) first.

## Files

| File | What it is |
|---|---|
| [`vscuda.cpp`](vscuda.cpp) | the layer: a stand-in `libcuda.so.1`. Its first comment lists every call it changes and every setting |
| [`vsnvml.cpp`](vsnvml.cpp) | the NVML stand-in: `nvidia-smi topo -p2p` and other NVML callers hear "OK" for the pairs the layer carries (with `VRAMSHARE_CUDA_IPC=1`) |
| [`gen_stubs.sh`](gen_stubs.sh) | writes the jumps that pass every other call on to NVIDIA's library, from its symbol list |
| [`build.sh`](build.sh) | builds both into `lib/` |
| [`check.sh`](check.sh) | the reader's check: every pair of cards, every word compared, and NVIDIA's NCCL through PyTorch |
| [`tests/`](tests) | the test programs, below |

## Build

```bash
sudo apt install g++ libvulkan-dev
bash build.sh                          # CUDA=<CUDA folder> (default /usr/local/cuda), VKINC=<Vulkan headers> (default /usr/include)
```

It needs CUDA's headers from 12.8 on (the layer handles the batched copies that came with 12.8) and NVIDIA's driver
installed: the stand-ins are generated from its `libcuda.so.1` and `libnvidia-ml.so.1`
(`VRAMSHARE_CUDA_REAL`, `VRAMSHARE_NVML_REAL` when they are elsewhere). Build again after a driver update. Only the
API's names are exported (`cu*`, `nvml*`); build.sh prints "0 other symbols" when that holds.

## Tests

Each test checks every word it moves, prints `RESULT` with the count of wrong ones, and exits non-zero when one is
wrong. Build one with
`nvcc -O2 -arch=native -o <name> tests/<name>.cu`, adding `-lcuda` for `vscuda_test`, `ipc_test` and `bigcopy_test`,
and `-lnccl` for `churn`. `nvml_test.c` builds with `gcc -I<CUDA folder>/include -o nvml_test tests/nvml_test.c -ldl`.
Run them with `LD_LIBRARY_PATH=<this folder>/lib`.

| Test | What it checks | Run with |
|---|---|---|
| `vscuda_test E W [MiB] [rounds]` | CUDA's memory sharing (`cuMemCreate`, export, import) from card E to card W, the calls NCCL makes | `VRAMSHARE_CUDA_FOR=all` |
| `ipc_test E W [MiB] [rounds]` | a `cudaMalloc` buffer of card E opened on card W through `cudaIpc`, in a second process; open descriptors before and after | `VRAMSHARE_CUDA_IPC=1` |
| `peertest A B [--quick]` | copies from card A to card B in six ways, odd sizes and offsets, then their speed | `VRAMSHARE_CUDA_IPC=1` |
| `peercopy_test E W [MiB]` | every kind of copy call between the cards | `VRAMSHARE_CUDA_IPC=1` |
| `copy2d_test A B [C]` | 2D, 3D, 3D peer and batched copies, on either card's stream and on a third card's | `VRAMSHARE_CUDA_IPC=1` |
| `graphcopy_test src dst [MiB]` | copies between the cards captured into a CUDA graph and replayed | `VRAMSHARE_CUDA_IPC=1` |
| `pool_test E W [MiB]` | unified memory and `cudaMallocAsync` memory between the cards | `VRAMSHARE_CUDA_IPC=1` |
| `atomic_test E W [--p2p]` | atomics on one card's memory from both cards at once (device-scope atomics from both cards are not exact across PCIe, over real P2P too: it then exits 1; system scope must be exact) | `VRAMSHARE_CUDA_IPC=1` |
| `othercard_test A B [MiB]` | copies and memsets of card A's memory issued with card B current, on the default and per-thread streams, while card A is busy: the data is there when the program's wait returns | `VRAMSHARE_CUDA_IPC=1` |
| `lifetime_test freeasync card rounds` / `ipcclose E W` / `reset A B` | `cudaFreeAsync` gives the memory back; closing a `cudaIpc` buffer with another card current waits for the card that opened it; `cudaDeviceReset` frees the card's memory and copies work afterwards | `VRAMSHARE_CUDA_IPC=1` |
| `ipcsecret_test forge E W` / `orphan E W` | a process never handed a `cudaIpc` handle gets nothing with made-up ones; an exporter's forked child does not leave openers waiting | `VRAMSHARE_CUDA_IPC=1` |
| `bigcopy_test card MiB...` | large copies on one card by kind of memory (Vulkan, VMM, `cudaMalloc`) | |
| `churn iterations every cards...` | NCCL communicators made and destroyed in a loop: open descriptors and free memory stay flat | `VRAMSHARE_CUDA_IPC=1` |
| `forkfd A B` | what a program started from a CUDA process inherits (nothing beyond 0-2) | `VRAMSHARE_CUDA_IPC=1` |
| `killtest export card` / `import card hex go-file` | one of two sharing processes killed: the other goes on, the memory comes back (its first comment has the order) | `VRAMSHARE_CUDA_IPC=1` |
| `manyproc processes cards rounds dir` | many processes opening each other's memory at once | `VRAMSHARE_CUDA_IPC=1` |
| `nvml_test` | what NVML answers for every pair | `VRAMSHARE_CUDA_IPC=1` |
| `torch_layer_test.py <step> [cards]` | PyTorch: `peer`, `copy`, `ddp`, `ipc`, `xspeed`, ... (its first comment lists them) | `VRAMSHARE_CUDA_IPC=1` |

On cards that have CUDA P2P, `VRAMSHARE_CUDA=2` makes the layer carry them anyway, to compare it with real P2P on the
same cards.

## License

MIT, as the rest of the repository ([LICENSE](../../LICENSE)).
