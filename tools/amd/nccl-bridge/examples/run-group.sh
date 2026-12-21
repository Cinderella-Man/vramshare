#!/bin/bash
# run-group.sh: one Python script as a job over several cards, one rank per card, NVIDIA and AMD mixed, with the
# bridge preloaded on every rank. NVIDIA ranks run on this machine (CUDA_PY); AMD ranks run in a ROCm container
# (AMD_IMAGE) or, with AMD_PY set, on this machine too. Two cards: run-pair.sh does the same.
#
# usage: run-group.sh <script.py> [args...]
#   Paths given in args (a model folder) must be the same everywhere: a container sees MODELS, this folder and the
#   script's folder at their own paths.
#
# Settings (environment):
#   CARDS            the ranks in order, as vendor:index, e.g. "nvidia:0 nvidia:1 amd:0" (the index among that vendor's
#                    cards: nvidia-smi's for NVIDIA, ROCm's for AMD)          default: every NVIDIA card, then every AMD card
#                    (nvidia-peer:<i>: an NVIDIA card in the bridge's test mode, playing an AMD card, for testing)
#   CUDA_PY          the NVIDIA ranks' python (CUDA PyTorch)                    default: python3
#   CUDA_PY_<i>      for NVIDIA card i only (an older card may need a PyTorch built for it)
#   AMD_IMAGE        the AMD ranks' container image   default: by each card's chip (an RX 400/500: gfx803-next/
#                    rocm10.2-ours:latest; newer: AMD's rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0)
#   AMD_IMAGE_<i>    for AMD card i only (an RX 470 needs the gfx803 image, an RX 6800 XT AMD's own); the RX 400/500
#                    settings (GFX8) follow each card's image
#   AMD_PY           instead of a container: the AMD ranks' python on this machine (a ROCm PyTorch)
#   MODELS           the folder models are read from (Hugging Face cache)       default: ~/.cache/huggingface
#   XCCL_TRANSPORT   auto: VRAMShare when it is loaded and the slots suit it, else system RAM; vram; host  default: auto
#   XCCL_GROUP_LIB   the NCCL the NVIDIA cards use among themselves             default: the one CUDA_PY's PyTorch came with
#                    (host: through system RAM instead, as for cards whose libraries differ)
#   AMD_GROUP_LIB    the RCCL two or more AMD cards use among themselves        default: the one in the AMD ranks' PyTorch
#                    (host: through system RAM; automatic for RX 400/500 cards and for cards whose RCCLs differ)
#   MEM_TOTAL        a cap on the whole job's system memory, e.g. 6500M: every rank in one systemd slice (the AMD
#                    containers through --cgroup-parent), so the ranks share what they need and a job that outgrows the
#                    machine is stopped instead of freezing it (a machine with little RAM; needs root and systemd)
#   MEM_CAP          a cap on each rank's system memory instead, e.g. 2500M: NVIDIA ranks in a systemd scope each, AMD
#                    containers with --memory
#   MEM_SWAP         how much swap the job may use beside MEM_TOTAL, e.g. 3G (default 0: none). Three vLLM ranks needed
#                    about 7 GB on a machine with 8 GB of RAM: with MEM_SWAP=3G they ran (2.5 GB of swap at the peak)
#   GFX8             1: the three settings an RX 400/500 card needs, for every AMD card; 0: for none  default: for each card whose image is a gfx803 image
#   XMEM_NVIDIA_<i>, XMEM_AMD_<i>   card i's share of its own memory for vllm_pair.py (XMEM in that rank), e.g.
#                    XMEM_AMD_1=0.92 for a 4 GB AMD card: at vLLM's 0.6 an RX 470 had no room left for the cache
#   AMD_BUILD_<i>    the folder of the bridge's AMD build for AMD card i     default: build-hip-gfx803 for a card in a
#                    gfx803 image when that folder exists, else build-hip. Each image needs a build made in it (their
#                    ROCm libraries differ): an RX 400/500 beside a newer AMD card needs both folders
#                    (`build.sh hip gfx803` in the gfx803 image, output moved to build-hip-gfx803)
#   AMD_TUNABLEOP    1: PyTorch's TunableOp on the AMD cards (the fastest matrix-multiply kernel per shape; the first
#                    run with a new model tunes, the results stay in the cache folder; run-pair.sh)
#   MASTER_PORT      default: 29513
#   FAIL_GRACE       seconds the other ranks get to stop by themselves after one failed, then they are stopped   default: 30
#   XCCL_TIMEOUT     seconds a rank waits for another inside a transfer (the bridge's setting, passed to every rank;
#                    0: no limit, for a first run that compiles or tunes for longer than that)   default: 300
#   TORCH_DIST_USE_NCCL2  PyTorch 2.15: 0 (default here) keeps the classic process group, so 2.15 and 2.14 can meet.
#                    PyTorch 2.16 ignores it (only the new group is left); 2.16 was not run here yet
#
# Output: each rank's lines, prefixed [r<rank> nvidia:<i>] / [r<rank> amd:<i>]; the exit code is non-zero when any
# rank failed.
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
AMD_IMAGE=${AMD_IMAGE:-}
AMD_PY=${AMD_PY:-}
MODELS=${MODELS:-$HOME/.cache/huggingface}
CACHE=${PAIR_CACHE:-$HOME/.cache/vramshare-pair}
VCACHE=${XCCL_CACHE_DIR:-$HOME/.cache/vramshare}  # private copies of a vendor's library (the bridge makes them)
GFX8_SET_BY_USER=0; [ -n "${GFX8:-}" ] && GFX8_SET_BY_USER=1  # set: for every AMD card; unset: by each card's image

if [ -z "${CARDS:-}" ]; then
  CARDS=""
  n=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  for ((i = 0; i < n; i++)); do CARDS+="nvidia:$i "; done
  a=0
  for f in /sys/class/kfd/kfd/topology/nodes/*/gpu_id; do [ -f "$f" ] && [ "$(cat "$f")" != 0 ] && a=$((a + 1)); done
  for ((i = 0; i < a; i++)); do CARDS+="amd:$i "; done
fi
N=$(echo $CARDS | wc -w)
[ "$N" -ge 2 ] || { echo "run-group.sh: $N card(s) in CARDS ('$CARDS'): two or more are needed"; exit 1; }
for c in $CARDS; do
  case ${c%%:*} in
    nvidia|nvidia-peer) f=$HERE/build-cuda/libnccl.so.2 ;;
    amd) f=$HERE/build-hip/librccl.so.1 ;;
    *) echo "run-group.sh: '$c' in CARDS: nvidia:<i>, amd:<i> (or nvidia-peer:<i>)"; exit 1 ;;
  esac
  [ -f "$f" ] || { echo "missing $f: build the bridge first (build.sh cuda ..., build.sh hip ...)"; exit 1; }
done
mkdir -p /tmp/vllm-ipc "$CACHE" "$VCACHE"
echo "run-group.sh: $N ranks: $CARDS"

COMMON=(MASTER_ADDR=127.0.0.1 "MASTER_PORT=${MASTER_PORT:-29513}" "WORLD_SIZE=$N" LOCAL_RANK=0 GLOO_SOCKET_IFNAME=lo
        PYTHONUNBUFFERED=1 "HF_HOME=$MODELS" "XCCL_TRANSPORT=${XCCL_TRANSPORT:-auto}" "XCCL_CACHE_DIR=$VCACHE"
        ${XCCL_TIMEOUT:+XCCL_TIMEOUT=$XCCL_TIMEOUT}
        VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_RPC_BASE_PATH=/tmp/vllm-ipc VLLM_PP_TRANSPORT=nccl
        VLLM_ROCM_ALL_GATHER_PYNCCL=1  # ROCm vLLM gathers like CUDA vLLM (a build that reads it; run-pair.sh)
        "TORCH_DIST_USE_NCCL2=${TORCH_DIST_USE_NCCL2:-0}" "RUNGROUP_ID=rg$$")
[ -n "${VLLM_PP_LAYER_PARTITION:-}" ] && COMMON+=("VLLM_PP_LAYER_PARTITION=$VLLM_PP_LAYER_PARTITION")
[ -n "${XCCL_TIMEOUT:-}" ] && COMMON+=("XCCL_TIMEOUT=$XCCL_TIMEOUT")
G8SET=(GPU_PINNED_MIN_XFER_SIZE=100000 HSA_ENABLE_SDMA=0 HSA_ENABLE_INTERRUPT=0)
CAP=(); [ -n "${MEM_CAP:-}" ] && CAP=(systemd-run --scope --quiet -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0)
SLICE=""
if [ -n "${MEM_TOTAL:-}" ]; then  # one slice for every rank, its cap set as soon as it exists
  SLICE=rungroup$$.slice
  CAP=(systemd-run --scope --quiet --slice=$SLICE)
  ( for i in $(seq 1 100); do
      systemctl set-property --runtime $SLICE MemoryMax=$MEM_TOTAL MemorySwapMax=${MEM_SWAP:-0} 2>/dev/null && exit 0; sleep 0.1
    done; echo "run-group.sh: could not cap $SLICE" ) &
  PEAK=$(mktemp); OOMS=$(mktemp); SWPEAK=$(mktemp)
  ( while :; do p=$(cat /sys/fs/cgroup/$SLICE/memory.peak 2>/dev/null) && echo $p > $PEAK
      q=$(cat /sys/fs/cgroup/$SLICE/memory.swap.peak 2>/dev/null) && echo $q > $SWPEAK
      k=$(awk '/^oom_kill / {print $2}' /sys/fs/cgroup/$SLICE/memory.events 2>/dev/null) && [ -n "$k" ] && echo $k > $OOMS
      sleep 1; done ) &
  SAMPLER=$!
fi

r=0; pids=(); xs=()
for c in $CARDS; do
  v=${c%%:*}; i=${c##*:}; x=$(mktemp); xs+=("$x"); tag="[r$r $v:$i] "
  if [ $v != amd ]; then
    py=CUDA_PY_$i; py=${!py:-$CUDA_PY}
    role=(); [ $v = nvidia-peer ] && role=(XCCL_ROLE=peer)
    xm=XMEM_NVIDIA_$i; [ -n "${!xm:-}" ] && role+=("XMEM=${!xm}")
    ( env "${COMMON[@]}" "${role[@]}" RANK=$r CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$i \
        ${XCCL_GROUP_LIB:+XCCL_GROUP_LIB=$XCCL_GROUP_LIB} "VLLM_CACHE_ROOT=$CACHE/nvidia$i/vllm" \
        "LD_PRELOAD=$HERE/build-cuda/libnccl.so.2" "VLLM_NCCL_SO_PATH=$HERE/build-cuda/libnccl.so.2" \
        "${CAP[@]}" $py -W ignore "$SCRIPT" "$@" 2>&1; echo $? > "$x" ) | sed -u "s/^/$tag/" &
  else
    img=AMD_IMAGE_$i; img=${!img:-$AMD_IMAGE}
    if [ -z "$img" ] && [ -z "$AMD_PY" ]; then
      img=$(image_for $i); echo "run-group.sh: amd:$i in $img (by its chip, gfx_target_version $(amd_chip $i))"
    fi
    G8=(); if [ -n "${GFX8:-}" ] && [ "$GFX8" = 1 ]; then G8=("${G8SET[@]}"); elif [ -z "$AMD_PY" ] && [[ $img == *gfx803* ]] && [ "${GFX8_SET_BY_USER:-0}" = 0 ]; then G8=("${G8SET[@]}"); fi
    DRI=$(amd_dri $i); hv=$i; [ -z "$AMD_PY" ] && [ "$DRI" != --device=/dev/dri ] && hv=0  # its own node: device 0
    hb=AMD_BUILD_$i; hb=${!hb:-}  # the bridge build made in this card's image (each image's ROCm libraries differ)
    if [ -z "$hb" ]; then
      hb=$HERE/build-hip
      [ -z "$AMD_PY" ] && [[ $img == *gfx803* ]] && [ -f "$HERE/build-hip-gfx803/librccl.so.1" ] && hb=$HERE/build-hip-gfx803
    fi
    xm=XMEM_AMD_$i; xm=${!xm:-}
    AE=("${COMMON[@]}" "${G8[@]}" RANK=$r HIP_VISIBLE_DEVICES=$hv ${AMD_GROUP_LIB:+XCCL_GROUP_LIB=$AMD_GROUP_LIB} ${xm:+XMEM=$xm}
        "LD_PRELOAD=$hb/librccl.so.1" "VLLM_NCCL_SO_PATH=$hb/librccl.so.1"
        "TRITON_CACHE_DIR=$CACHE/amd$i/triton" "VLLM_CACHE_ROOT=$CACHE/amd$i/vllm")
    if [ "${AMD_TUNABLEOP:-0}" = 1 ]; then
      mkdir -p "$CACHE/amd$i/tunableop"
      AE+=(PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 "PYTORCH_TUNABLEOP_FILENAME=$CACHE/amd$i/tunableop/tunableop.csv")
    fi
    if [ -n "$AMD_PY" ]; then
      ( env "${AE[@]}" "${CAP[@]}" "$AMD_PY" -W ignore "$SCRIPT" "$@" 2>&1; echo $? > "$x" ) | sed -u "s/^/$tag/" &
    else
      EV=(); for e in "${AE[@]}"; do EV+=(-e "$e"); done
      DM=(); [ -n "${MEM_CAP:-}" ] && DM=(--memory "$MEM_CAP" --memory-swap "$MEM_CAP")
      [ -n "$SLICE" ] && DM=(--cgroup-parent=$SLICE)
      MOUNTS=(-v "$HERE:$HERE:ro" -v "$SDIR:$SDIR:ro" -v "$MODELS:$MODELS" -v /tmp/vllm-ipc:/tmp/vllm-ipc -v "$CACHE:$CACHE"
              -v "$VCACHE:$VCACHE")
      [[ "${AMD_GROUP_LIB:-}" == /* ]] && MOUNTS+=(-v "$(dirname "$AMD_GROUP_LIB"):$(dirname "$AMD_GROUP_LIB"):ro")
      [[ "$hb" == "$HERE"/* ]] || MOUNTS+=(-v "$hb:$hb:ro")
      ( docker run --rm --name rg$$-r$r --network host --ipc host --device=/dev/kfd $DRI --group-add video \
          --security-opt seccomp=unconfined "${DM[@]}" "${EV[@]}" "${MOUNTS[@]}" "$img" \
          python3 -W ignore "$SCRIPT" "$@" 2>&1; echo $? > "$x" ) | sed -u "s/^/$tag/" &
    fi
  fi
  pids+=($!); r=$((r + 1))
done
# Fail fast: once a rank has exited with an error, the others get FAIL_GRACE seconds (30) to stop by themselves (the
# library stops them within a second once its communicator has started), then they are stopped. Without this, a rank
# that dies before the library starts (a container that doesn't start, an import error, a card that won't come up) left
# the others waiting for a start-up timeout (PyTorch's, or the library's XCCL_INIT_TIMEOUT of 30 minutes).
GRACE=${FAIL_GRACE:-30}; failedAt=-1; stopped=0
while :; do
  left=0; anyBad=0
  for x in "${xs[@]}"; do e=$(cat "$x" 2>/dev/null); if [ -z "$e" ]; then left=$((left + 1)); elif [ "$e" != 0 ]; then anyBad=1; fi; done
  [ $left = 0 ] && break
  [ $anyBad = 1 ] && [ $failedAt -lt 0 ] && failedAt=$SECONDS
  if [ $failedAt -ge 0 ] && [ $((SECONDS - failedAt)) -ge $GRACE ] && [ $stopped -lt 2 ]; then
    [ $stopped = 0 ] && echo "run-group.sh: a rank failed and $left still run after ${GRACE} s: stopping them"
    sig=$([ $stopped = 0 ] && echo TERM || echo KILL)
    for p in $(grep -l -s -z -x "RUNGROUP_ID=rg$$" /proc/[0-9]*/environ | cut -d/ -f3); do kill -$sig $p 2>/dev/null; done
    docker ps -q --filter "name=^rg$$-" | xargs -r docker kill > /dev/null 2>&1
    stopped=$((stopped + 1)); failedAt=$((SECONDS - GRACE + 10))  # the KILL 10 s after the TERM
  fi
  sleep 1
done
for p in "${pids[@]}"; do wait $p; done
if [ -n "$SLICE" ]; then
  sleep 1; kill $SAMPLER 2>/dev/null
  echo "run-group.sh: the job's memory peak $(( $(cat $PEAK 2>/dev/null || echo 0) >> 20 )) MiB of MEM_TOTAL $MEM_TOTAL, swap peak $(( $(cat $SWPEAK 2>/dev/null || echo 0) >> 20 )) MiB of MEM_SWAP ${MEM_SWAP:-0}, out-of-memory kills: $(cat $OOMS 2>/dev/null || echo 0)"
  rm -f $PEAK $OOMS $SWPEAK
fi
codes=""; bad=0
for x in "${xs[@]}"; do e=$(cat "$x" 2>/dev/null); e=${e:-1}; codes+="$e "; [ "$e" = 0 ] || bad=1; rm -f "$x"; done
echo "exit: $codes(rank 0 first)"
[ $bad = 0 ]
