#!/bin/bash
# run-pair.sh: one Python script as a two-rank job across the NVIDIA card (rank 0, a CUDA PyTorch) and the AMD card
# (rank 1, a ROCm PyTorch), with the bridge preloaded on both sides. The NVIDIA rank runs on this machine; the AMD rank
# runs in a ROCm container (AMD_IMAGE) or, with AMD_PY set, on this machine too.
#
# usage: run-pair.sh <script.py> [args...]
#   Paths given in args (a model folder) must be the same on both sides: the container sees MODELS, this folder and
#   the script's folder at their own paths.
#
# Settings (environment):
#   CUDA_PY          the NVIDIA side's python, with CUDA PyTorch (and vLLM)          default: python3
#   AMD_IMAGE        the AMD side's container image                                  default: gfx803-next/rocm10.2-ours:latest
#   AMD_PY           instead of a container: the AMD side's python on this machine (a ROCm PyTorch)
#   MODELS           the folder models are read from (Hugging Face cache)            default: ~/.cache/huggingface
#   XCCL_TRANSPORT   auto: VRAMShare when it is loaded and the slots suit it, else system RAM; vram; host  default: auto
#   XMEM_NVIDIA, XMEM_AMD   each card's GPU memory share for vllm_pair.py (the cards differ in size)
#   VLLM_PP_LAYER_PARTITION layers per stage for vLLM's pipeline parallel, NVIDIA card first (e.g. 28,4)
#   GFX8             1: the three settings an RX 400/500 card needs    default: 1 when AMD_IMAGE is a gfx803 image
#   MASTER_PORT      default: 29513
#   TORCH_DIST_USE_NCCL2  PyTorch 2.15+: 0 (default here) keeps the classic process group, so a 2.15 side and a 2.14
#                    side can meet
#
# Output: each rank's lines, prefixed [nvidia] / [amd]; the exit code is non-zero when either rank failed.
set -u
[ $# -ge 1 ] || { sed -n 2,22p "$0"; exit 1; }
HERE=$(cd "$(dirname "$0")/.." && pwd)                 # tools/amd/nccl-bridge
SCRIPT=$(realpath "$1"); shift
SDIR=$(dirname "$SCRIPT")
CUDA_PY=${CUDA_PY:-python3}
AMD_IMAGE=${AMD_IMAGE:-gfx803-next/rocm10.2-ours:latest}
AMD_PY=${AMD_PY:-}
MODELS=${MODELS:-$HOME/.cache/huggingface}
CACHE=${PAIR_CACHE:-$HOME/.cache/vramshare-pair}
if [ -z "${GFX8:-}" ]; then GFX8=0; [ -z "$AMD_PY" ] && [[ $AMD_IMAGE == *gfx803* ]] && GFX8=1; fi

for f in "$HERE/build-cuda/libnccl.so.2" "$HERE/build-hip/librccl.so.1"; do
  [ -f "$f" ] || { echo "missing $f: build the bridge first (build.sh cuda ..., build.sh hip ...)"; exit 1; }
done
# vLLM's shared-memory broadcast connects the two ranks through socket files: one folder at the same path on both sides
mkdir -p /tmp/vllm-ipc "$CACHE/nvidia" "$CACHE/amd"

COMMON=(MASTER_ADDR=127.0.0.1 "MASTER_PORT=${MASTER_PORT:-29513}" WORLD_SIZE=2 LOCAL_RANK=0 GLOO_SOCKET_IFNAME=lo
        PYTHONUNBUFFERED=1 "HF_HOME=$MODELS" "XCCL_TRANSPORT=${XCCL_TRANSPORT:-auto}"
        VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_RPC_BASE_PATH=/tmp/vllm-ipc
        VLLM_PP_TRANSPORT=nccl    # the stages' hand-over through NCCL on both sides (vLLM picks per vendor otherwise)
        "TORCH_DIST_USE_NCCL2=${TORCH_DIST_USE_NCCL2:-0}")  # PyTorch 2.15's new process group ("nccl2") does not
        # meet 2.14's at the start; the classic one, which both versions have, does (older versions ignore this)
[ -n "${VLLM_PP_LAYER_PARTITION:-}" ] && COMMON+=("VLLM_PP_LAYER_PARTITION=$VLLM_PP_LAYER_PARTITION")
G8=(); [ "$GFX8" = 1 ] && G8=(GPU_PINNED_MIN_XFER_SIZE=100000 HSA_ENABLE_SDMA=0 HSA_ENABLE_INTERRUPT=0)

# rank 0: the NVIDIA card. Its own compile cache: vLLM keys the cache without the device (a launcher rank's artifact
# breaks a normal vLLM run on another card of this machine).
X0=$(mktemp)
( env "${COMMON[@]}" RANK=0 ${XMEM_NVIDIA:+XMEM=$XMEM_NVIDIA} "VLLM_CACHE_ROOT=$CACHE/nvidia/vllm" \
    "LD_PRELOAD=$HERE/build-cuda/libnccl.so.2" "VLLM_NCCL_SO_PATH=$HERE/build-cuda/libnccl.so.2" \
    "$CUDA_PY" -W ignore "$SCRIPT" "$@" 2>&1; echo $? > "$X0" ) | sed -u 's/^/[nvidia] /' &
P0=$!

# rank 1: the AMD card
AMD_ENV=("${COMMON[@]}" "${G8[@]}" RANK=1 ${XMEM_AMD:+XMEM=$XMEM_AMD}
         "LD_PRELOAD=$HERE/build-hip/librccl.so.1" "VLLM_NCCL_SO_PATH=$HERE/build-hip/librccl.so.1"
         "TRITON_CACHE_DIR=$CACHE/amd/triton" "VLLM_CACHE_ROOT=$CACHE/amd/vllm")
if [ -n "$AMD_PY" ]; then
  env "${AMD_ENV[@]}" "$AMD_PY" -W ignore "$SCRIPT" "$@" 2>&1 | sed -u 's/^/[amd] /'
  E1=${PIPESTATUS[0]}
else
  EV=(); for v in "${AMD_ENV[@]}"; do EV+=(-e "$v"); done
  MOUNTS=(-v "$HERE:$HERE:ro" -v "$SDIR:$SDIR:ro" -v "$MODELS:$MODELS" -v /tmp/vllm-ipc:/tmp/vllm-ipc -v "$CACHE/amd:$CACHE/amd")
  docker run --rm --network host --ipc host --device=/dev/kfd --device=/dev/dri --group-add video \
    --security-opt seccomp=unconfined "${EV[@]}" "${MOUNTS[@]}" "$AMD_IMAGE" \
    python3 -W ignore "$SCRIPT" "$@" 2>&1 | sed -u 's/^/[amd] /'
  E1=${PIPESTATUS[0]}
fi
wait $P0; E0=$(cat "$X0" 2>/dev/null); E0=${E0:-1}; rm -f "$X0"
echo "exit: nvidia rank $E0, amd rank $E1"
[ "$E0" = 0 ] && [ "$E1" = 0 ]
