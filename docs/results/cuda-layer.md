# Results: the CUDA layer

- **What you find here:** every measurement behind [cuda-layer.md](../cuda-layer.md): NVIDIA's own NCCL, PyTorch,
  vLLM and llama.cpp through VRAMShare's CUDA layer, against the same programs through system RAM and over real CUDA
  P2P. Each machine is one report.
- **In short:** on GeForce cards with NVIDIA's stock driver the layer gave programs real P2P's speed: GPT training
  10 % faster on two RTX 3090s and 30 % on three, vLLM 10-39 %, llama.cpp's prompts 26 %, with every checked answer
  the same. On a Tesla V100 + RTX 3090 with the closed driver 580, NVIDIA's NCCL ran 15-28 % faster and llama.cpp's
  prompts 13 %. SeedVR2's video upscaling, with its model kept on the second card, took 12-34 % less time than with
  the model in system RAM, as over real P2P.
- **Who it is for:** you own cards like these and want to know what to expect, or you want the number behind a claim.
- **Where the reports are:** each report of this page is now a file of its own in [reports](../../reports/README.md), named after the machine's hardware (CPU, board, cards and their slots); the table below links them.

| Cards | Driver | Result |
|---|---|---|
| [Three RTX 3090s, X570](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md#three-rtx-3090s-x570-nvidias-stock-driver-615-works) | NVIDIA's stock open 615 | **works**: real P2P's speed, three hours of load |
| [Tesla V100, RTX 3090 and RTX 2060, B550](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx3090-splitter_rtx2060-chipset.md#tesla-v100-rtx-3090-and-rtx-2060-b550-nvidias-closed-driver-580-works) | NVIDIA's closed 580 | **works**: 15-28 % faster than system RAM |
| [Two RTX 3090s, X570: SeedVR2](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md#two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works) | NVIDIA's stock open 620 | **works**: video upscaling in 12-34 % less time than with the model in system RAM |
| [RTX 3060 + GTX 1070 Ti, B550: llama.cpp's prompts on the newer card](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_gtx1070ti-chipset.md#rtx-3060--gtx-1070-ti-b550-nvidias-closed-driver-580-llamacpps-prompts-on-the-newer-card-works) | NVIDIA's closed 580 | **works**: prompts 3-5 % faster than through system RAM, 6-35 % ahead of the plain layer split |
| [RTX 3060 + RTX 3090, Intel Core i9-10900KF: writes only](../../reports/core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md#rtx-3060--rtx-3090-intel-core-i9-10900kf-the-p2p-guides-patched-driver-620-works-writes-only) | the P2P guide's patched 620 | **works, writes only**, after two fixes: NVIDIA's NCCL through the layer at the NCCL fork's speed, every result right |

## Moved from this page

Each report on this page is now a file of its own in [reports](../../reports/README.md), named after the hardware it ran on. Old links land on its row here.

| Report | Now in |
|---|---|
| <a id="three-rtx-3090s-x570-nvidias-stock-driver-615-works"></a>Three RTX 3090s, X570, NVIDIA's stock driver 615 (works) | [ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090_rtx3090-chipset.md) |
| <a id="tesla-v100-rtx-3090-and-rtx-2060-b550-nvidias-closed-driver-580-works"></a>Tesla V100, RTX 3090 and RTX 2060, B550, NVIDIA's closed driver 580 (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx3090-splitter_rtx2060-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_tesla-v100-32gb-splitter_rtx3090-splitter_rtx2060-chipset.md) |
| <a id="two-rtx-3090s-x570-nvidias-stock-driver-620-seedvr2-with-its-blocks-on-the-second-card-works"></a>Two RTX 3090s, X570, NVIDIA's stock driver 620: SeedVR2 with its blocks on the second card (works) | [ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090](../../reports/ryzen9-5900x_gigabyte-x570-aorus-ultra_2x-rtx3090.md) |
| <a id="rtx-3060--gtx-1070-ti-b550-nvidias-closed-driver-580-llamacpps-prompts-on-the-newer-card-works"></a>RTX 3060 + GTX 1070 Ti, B550, NVIDIA's closed driver 580: llama.cpp's prompts on the newer card (works) | [ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_gtx1070ti-chipset](../../reports/ryzen9-3900x_msi-mpg-b550-gaming-plus_rtx3060_gtx1070ti-chipset.md) |
| <a id="rtx-3060--rtx-3090-intel-core-i9-10900kf-the-p2p-guides-patched-driver-620-works-writes-only"></a>RTX 3060 + RTX 3090, Intel Core i9-10900KF, the P2P guide's patched driver 620 (works, writes only) | [core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090](../../reports/core-i9-10900kf_alienware-0n43jm_rtx3060_rtx3090.md) |
