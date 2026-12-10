#!/bin/bash
# vf-rank.sh: one NVIDIA rank of run-group.sh (or run-pair.sh's NVIDIA side) under volta-forever
# (https://github.com/nbald/volta-forever), for a Tesla V100 or another Volta card: vLLM's and PyTorch's CUDA 13 builds
# have no code for it, and volta-forever adapts that code when it loads. Set it as that card's python, e.g. with the V100
# as NVIDIA card 1:   CUDA_PY_1=examples/vf-rank.sh run-group.sh examples/vllm_pair.py --model ... --pp 4
#
# Settings: VF       volta-forever's launcher (its scripts/vf, built from its main)    default: vf in PATH
#           VF_PY    the python to run under it                                        default: CUDA_PY, else python3
# Under vf, LD_PRELOAD is not used: the bridge goes in through VF_AUDIT_MAP (libnccl.so.2 = the bridge). vf's map matches
# by file name, so the bridge's own NVIDIA group library (XCCL_GROUP_LIB, also called libnccl.so.2) gets a link under
# another name; otherwise the map would hand the bridge itself back. vllm_pair.py gets Triton attention on this card
# (--attn TRITON_ATTN unless one is given: FlashAttention needs a newer card). CUDA_DEVICE_MAX_CONNECTIONS=1 as the
# V100 needs it for the NCCL path (docs/nccl.md).
set -u
VF=${VF:-vf}; PY=${VF_PY:-${CUDA_PY:-python3}}
B=${LD_PRELOAD:-}; unset LD_PRELOAD
if [ -n "${XCCL_GROUP_LIB:-}" ] && [ -f "$XCCL_GROUP_LIB" ]; then
  d=$(mktemp -d "${TMPDIR:-/tmp}/vf-group.XXXXXX"); ln -s "$(readlink -f "$XCCL_GROUP_LIB")" "$d/libnccl-group.so.2"
  export XCCL_GROUP_LIB=$d/libnccl-group.so.2
fi
[ -n "$B" ] && export VF_AUDIT_MAP="libnccl.so.2=$B${VF_AUDIT_MAP:+:$VF_AUDIT_MAP}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
extra=(); case "$*" in *vllm_pair.py*) case "$*" in *--attn*) ;; *) extra=(--attn TRITON_ATTN) ;; esac ;; esac
exec "$VF" "$PY" "$@" "${extra[@]}"
