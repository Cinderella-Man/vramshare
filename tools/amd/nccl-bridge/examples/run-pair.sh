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
#   AMD_IMAGE        the AMD side's container image          default: by the card's chip (an RX 400/500: gfx803-next/
#                    rocm10.2-ours:latest; newer: AMD's rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0)
#   AMD_PY           instead of a container: the AMD side's python on this machine (a ROCm PyTorch)
#   MODELS           the folder models are read from (Hugging Face cache)            default: ~/.cache/huggingface
#   XCCL_TRANSPORT   auto: VRAMShare when it is loaded and the slots suit it, else system RAM; vram; host  default: auto
#   XMEM_NVIDIA, XMEM_AMD   each card's GPU memory share for vllm_pair.py (the cards differ in size)
#   VLLM_PP_LAYER_PARTITION layers per stage for vLLM's pipeline parallel, NVIDIA card first (e.g. 28,4)
#   GFX8             1: the three settings an RX 400/500 card needs    default: 1 when AMD_IMAGE is a gfx803 image
#   AMD_TUNABLEOP    1: PyTorch's TunableOp on the AMD side: it times the matrix-multiply kernels per shape and keeps
#                    the fastest (vLLM on an RX 6800 XT: 2.7x faster generation). The first run with a new model tunes
#                    (minutes); the results are kept in PAIR_CACHE/amd/tunableop for later runs.
#   MASTER_PORT      default: 29513
#   FAIL_GRACE       seconds the other rank gets to stop by itself after one failed, then it is stopped   default: 30
#   XCCL_TIMEOUT     seconds a rank waits for the other inside a transfer (the bridge's setting, passed to both ranks;
#                    0: no limit, for a first run that compiles or tunes for longer than that)   default: 300
#   TORCH_DIST_USE_NCCL2  PyTorch 2.15: 0 (default here) keeps the classic process group, so a 2.15 side and a 2.14
#                    side can meet. PyTorch 2.16 ignores it (only the new group is left); 2.16 was not run here yet
#
# Output: each rank's lines, prefixed [nvidia] / [amd]; the exit code is non-zero when either rank failed.
set -u
[ $# -ge 1 ] || { sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 1; }
HERE=$(cd "$(dirname "$0")/.." && pwd)                 # tools/amd/nccl-bridge
SCRIPT=$(realpath "$1"); shift
SDIR=$(dirname "$SCRIPT")
CUDA_PY=${CUDA_PY:-python3}
# The AMD side's image when none is set: by the card's chip, read from the kernel's KFD topology (ROCm's order of the
# AMD cards): an RX 400/500 (gfx8) needs this project's gfx803 image, newer cards AMD's own PyTorch image; a chip that
# can't be read keeps the gfx803 image. KFD_TOPOLOGY: another topology folder (tests).
amd_chip() {  # gfx_target_version of AMD card $1 (gfx803 = 80003, gfx1030 = 100300), empty if unknown
  local k=0 n
  for n in $(ls -d "${KFD_TOPOLOGY:-/sys/class/kfd/kfd/topology}"/nodes/* 2>/dev/null | sort -V); do
    [ -f "$n/gpu_id" ] && [ "$(cat "$n/gpu_id")" != 0 ] || continue
    [ $k = "$1" ] && { awk '$1 == "gfx_target_version" {print $2}' "$n/properties" 2>/dev/null; return; }
    k=$((k + 1))
  done
}
amd_render() {  # the render node (/dev/dri/renderD<n>) of AMD card $1 in ROCm's order, from the KFD topology; empty if unknown
  local k=0 n
  for n in $(ls -d "${KFD_TOPOLOGY:-/sys/class/kfd/kfd/topology}"/nodes/* 2>/dev/null | sort -V); do
    [ -f "$n/gpu_id" ] && [ "$(cat "$n/gpu_id")" != 0 ] || continue
    [ $k = "$1" ] && { awk '$1 == "drm_render_minor" {print $2}' "$n/properties" 2>/dev/null; return; }
    k=$((k + 1))
  done
}
# Each AMD container sees only its own card's render node, so the card is device 0 inside whatever the image's ROCm
# supports. With all of /dev/dri, an image counts only the cards it knows: AMD's skips an RX 400/500, so an RX 6800 XT
# moves to index 0, and this project's gfx803 image found no card at all beside a newer one ("no ROCm-capable device";
# 2026-12-10, an RX 470 beside an RX 6800 XT).
amd_dri() {  # docker --device arguments for AMD card $1
  local m; m=$(amd_render "$1")
  if [ -n "$m" ] && [ -e "/dev/dri/renderD$m" ]; then echo "--device=/dev/dri/renderD$m"; else echo "--device=/dev/dri"; fi
}
image_for() {
  local v; v=$(amd_chip "$1")
  if [ -n "$v" ] && [ "$v" -ge 90000 ] 2>/dev/null; then echo rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0
  else echo gfx803-next/rocm10.2-ours:latest; fi
}
if [ -z "${AMD_IMAGE:-}" ] && [ -z "${AMD_PY:-}" ]; then
  AMD_IMAGE=$(image_for 0); echo "run-pair.sh: AMD_IMAGE $AMD_IMAGE (by the AMD card's chip, gfx_target_version $(amd_chip 0))"
fi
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
        PYTHONUNBUFFERED=1 "HF_HOME=$MODELS" "XCCL_TRANSPORT=${XCCL_TRANSPORT:-auto}" ${XCCL_TIMEOUT:+XCCL_TIMEOUT=$XCCL_TIMEOUT}
        VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_RPC_BASE_PATH=/tmp/vllm-ipc
        VLLM_PP_TRANSPORT=nccl    # the stages' hand-over through NCCL on both sides (vLLM picks per vendor otherwise)
        VLLM_ROCM_ALL_GATHER_PYNCCL=1  # a ROCm vLLM build gathers through vLLM's NCCL wrapper like the CUDA side
        # (with a build that reads it; otherwise tensor parallel stops at the first gather: docs/troubleshooting.md)
        "TORCH_DIST_USE_NCCL2=${TORCH_DIST_USE_NCCL2:-0}")  # PyTorch 2.15's new process group ("nccl2") does not
        # meet 2.14's at the start; the classic one, which both versions have, does (older versions ignore this)
[ -n "${VLLM_PP_LAYER_PARTITION:-}" ] && COMMON+=("VLLM_PP_LAYER_PARTITION=$VLLM_PP_LAYER_PARTITION")
G8=(); [ "$GFX8" = 1 ] && G8=(GPU_PINNED_MIN_XFER_SIZE=100000 HSA_ENABLE_SDMA=0 HSA_ENABLE_INTERRUPT=0)

# rank 0: the NVIDIA card. Its own compile cache: vLLM keys the cache without the device (a launcher rank's artifact
# breaks a normal vLLM run on another card of this machine).
X0=$(mktemp); X1=$(mktemp)
( env "${COMMON[@]}" RUNPAIR_ID=rp$$ RANK=0 ${XMEM_NVIDIA:+XMEM=$XMEM_NVIDIA} "VLLM_CACHE_ROOT=$CACHE/nvidia/vllm" \
    "LD_PRELOAD=$HERE/build-cuda/libnccl.so.2" "VLLM_NCCL_SO_PATH=$HERE/build-cuda/libnccl.so.2" \
    "$CUDA_PY" -W ignore "$SCRIPT" "$@" 2>&1; echo $? > "$X0" ) | sed -u 's/^/[nvidia] /' &
P0=$!

# rank 1: the AMD card
AMD_ENV=("${COMMON[@]}" "${G8[@]}" RUNPAIR_ID=rp$$ RANK=1 ${XMEM_AMD:+XMEM=$XMEM_AMD}
         "LD_PRELOAD=$HERE/build-hip/librccl.so.1" "VLLM_NCCL_SO_PATH=$HERE/build-hip/librccl.so.1"
         "TRITON_CACHE_DIR=$CACHE/amd/triton" "VLLM_CACHE_ROOT=$CACHE/amd/vllm")
if [ "${AMD_TUNABLEOP:-0}" = 1 ]; then
  mkdir -p "$CACHE/amd/tunableop"
  AMD_ENV+=(PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 "PYTORCH_TUNABLEOP_FILENAME=$CACHE/amd/tunableop/tunableop.csv")
fi
if [ -n "$AMD_PY" ]; then
  ( env "${AMD_ENV[@]}" "$AMD_PY" -W ignore "$SCRIPT" "$@" 2>&1; echo $? > "$X1" ) | sed -u 's/^/[amd] /' &
else
  EV=(); for v in "${AMD_ENV[@]}"; do EV+=(-e "$v"); done
  MOUNTS=(-v "$HERE:$HERE:ro" -v "$SDIR:$SDIR:ro" -v "$MODELS:$MODELS" -v /tmp/vllm-ipc:/tmp/vllm-ipc -v "$CACHE/amd:$CACHE/amd")
  ( docker run --rm --name rp$$-amd --network host --ipc host --device=/dev/kfd $(amd_dri 0) --group-add video \
      --security-opt seccomp=unconfined "${EV[@]}" "${MOUNTS[@]}" "$AMD_IMAGE" \
      python3 -W ignore "$SCRIPT" "$@" 2>&1; echo $? > "$X1" ) | sed -u 's/^/[amd] /' &
fi
P1=$!
# Fail fast: once a rank has exited with an error, the other gets FAIL_GRACE seconds (30) to stop by itself (the
# library stops it within a second once its communicator has started), then it is stopped. Without this, a rank that
# dies before the library starts (an import error, a card that can't run the image's kernels, a wrong CUDA_PY) left the
# other waiting for a start-up timeout (PyTorch's, or the library's XCCL_INIT_TIMEOUT of 30 minutes).
GRACE=${FAIL_GRACE:-30}; failedAt=-1; stopped=0
while :; do
  left=0; anyBad=0
  for x in "$X0" "$X1"; do e=$(cat "$x" 2>/dev/null); if [ -z "$e" ]; then left=$((left + 1)); elif [ "$e" != 0 ]; then anyBad=1; fi; done
  [ $left = 0 ] && break
  [ $anyBad = 1 ] && [ $failedAt -lt 0 ] && failedAt=$SECONDS
  if [ $failedAt -ge 0 ] && [ $((SECONDS - failedAt)) -ge $GRACE ] && [ $stopped -lt 2 ]; then
    [ $stopped = 0 ] && echo "run-pair.sh: a rank failed and the other still runs after ${GRACE} s: stopping it"
    sig=$([ $stopped = 0 ] && echo TERM || echo KILL)
    for p in $(grep -l -s -z -x "RUNPAIR_ID=rp$$" /proc/[0-9]*/environ | cut -d/ -f3); do kill -$sig $p 2>/dev/null; done
    docker ps -q --filter "name=^rp$$-" | xargs -r docker kill > /dev/null 2>&1
    stopped=$((stopped + 1)); failedAt=$((SECONDS - GRACE + 10))  # the KILL 10 s after the TERM
  fi
  sleep 1
done
wait $P0 $P1
E0=$(cat "$X0" 2>/dev/null); E0=${E0:-1}; E1=$(cat "$X1" 2>/dev/null); E1=${E1:-1}; rm -f "$X0" "$X1"
echo "exit: nvidia rank $E0, amd rank $E1"
[ "$E0" = 0 ] && [ "$E1" = 0 ]
