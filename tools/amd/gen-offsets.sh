#!/bin/sh
# gen-offsets.sh: amdgpu_offsets.h from the running kernel's BTF (pahole, from the dwarves package): the offset of
# amdgpu_bo.tbo, a private struct of amdgpu that amdgpu_nv_peer needs to see which buffers nvidia_drm exported.
# Without BTF or pahole it writes -1: the module then builds without the uncached mapping (an RX 400/500 card does
# not need it) and says so when it loads.
B=/sys/kernel/btf/amdgpu
none() { echo "gen-offsets.sh: $1; building without the uncached mapping of NVIDIA VRAM (needed for RX 6000 and newer)" >&2
  printf '/* made by gen-offsets.sh for %s: %s */\n#define AMDGPU_BO_TBO_OFFSET -1\n' "$(uname -r)" "$1"; exit 0; }
[ -r $B ] || none "$B missing (amdgpu not loaded, or the kernel has no BTF)"
command -v pahole >/dev/null || none "pahole missing (sudo apt install dwarves)"
OFF=$(pahole --btf_base /sys/kernel/btf/vmlinux -C amdgpu_bo $B | awk '/struct ttm_buffer_object +tbo;/ { for (i = 1; i <= NF; i++) if ($i == "/*") { print $(i + 1); exit } }')
[ -n "$OFF" ] || none "amdgpu_bo.tbo not found in $B"
printf '/* made by gen-offsets.sh for %s */\n#define AMDGPU_BO_TBO_OFFSET %s\n' "$(uname -r)" "$OFF"
