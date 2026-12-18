#!/bin/bash
# run-pair-intel.sh: one Python script as a two-rank job across the NVIDIA card (rank 0, a CUDA PyTorch) and the Intel
# card (rank 1, PyTorch's XPU build), both on this machine. Each rank loads the bridge built for its card and reaches
# it through the "vramshare" process group (vramshare_pg.py): PyTorch's XPU build has no NCCL backend to preload.
#
# usage: run-pair-intel.sh <script.py> [args...]
#   train_check.py takes --backend vramshare; train_gpt.py reads TRAIN_BACKEND (set here). Both find the card's device
#   type themselves (XCCL_DEVICE_TYPE, set here per rank).
#
# Settings (environment):
#   CUDA_PY      the NVIDIA side's python (CUDA PyTorch)                  default: python3
#   XPU_PY       the Intel side's python (PyTorch for XPU)                default: ~/venv-xpu/bin/python
#   CUDA_LIB     the bridge for the NVIDIA card                           default: build-cuda/libnccl.so.2
#   XPU_LIB      the bridge for the Intel card                            default: build-sycl/libxccl.so
#   MASTER_PORT  default: 29515
#   FAIL_GRACE   seconds the other rank gets to stop by itself after one failed, then it is stopped   default: 30
#   XCCL_TRANSPORT, XCCL_TIMEOUT, XCCL_DEBUG, XCCL_CHANNELS, ...: the bridge's settings, seen by both ranks
#
# Output: each rank's lines, prefixed [nvidia] / [intel]; the exit code is non-zero when either rank failed.
set -u
[ $# -ge 1 ] || { sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 1; }
HERE=$(cd "$(dirname "$0")/.." && pwd)                 # tools/amd/nccl-bridge
SCRIPT=$(realpath "$1"); shift
CUDA_PY=${CUDA_PY:-python3}
XPU_PY=${XPU_PY:-$HOME/venv-xpu/bin/python}
CUDA_LIB=$(realpath "${CUDA_LIB:-$HERE/build-cuda/libnccl.so.2}")
XPU_LIB=$(realpath "${XPU_LIB:-$HERE/build-sycl/libxccl.so}")
for f in "$CUDA_LIB" "$XPU_LIB"; do [ -f "$f" ] || { echo "missing $f (./build.sh cuda <sm> / ./build.sh sycl)"; exit 1; }; done
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29515} WORLD_SIZE=2 LOCAL_RANK=0
export PYTHONPATH="$HERE/examples${PYTHONPATH:+:$PYTHONPATH}"
export TRAIN_BACKEND=vramshare

rank() {  # tag rank lib device-type python script args...
  local tag=$1 r=$2 lib=$3 type=$4 py=$5
  shift 5
  RANK=$r XCCL_LIB=$lib XCCL_DEVICE_TYPE=$type "$py" -u "$@" > >(sed -u "s/^/[$tag] /") 2>&1
}
rank nvidia 0 "$CUDA_LIB" cuda "$CUDA_PY" "$SCRIPT" "$@" &
P0=$!
rank intel 1 "$XPU_LIB" xpu "$XPU_PY" "$SCRIPT" "$@" &
P1=$!

# Wait for both; when one fails, the other gets FAIL_GRACE seconds to notice (the bridge stops it within a second
# once its communicator exists), then it is stopped.
R0= R1= FAILED_AT=
while [ -z "$R0" ] || [ -z "$R1" ]; do
  if [ -z "$R0" ] && ! kill -0 $P0 2>/dev/null; then wait $P0; R0=$?; fi
  if [ -z "$R1" ] && ! kill -0 $P1 2>/dev/null; then wait $P1; R1=$?; fi
  if [ -z "$FAILED_AT" ] && { [ "${R0:-0}" != 0 ] || [ "${R1:-0}" != 0 ]; }; then FAILED_AT=$SECONDS; fi
  if [ -n "$FAILED_AT" ] && [ $((SECONDS - FAILED_AT)) -ge "${FAIL_GRACE:-30}" ]; then
    [ -z "$R0" ] && { echo "[run-pair-intel] stopping the nvidia rank: the intel rank failed"; kill $P0; }
    [ -z "$R1" ] && { echo "[run-pair-intel] stopping the intel rank: the nvidia rank failed"; kill $P1; }
    FAILED_AT=$((SECONDS + 1000000))
  fi
  sleep 0.5
done
echo "exit: nvidia rank $R0, intel rank $R1"
[ "$R0" = 0 ] && [ "$R1" = 0 ]
