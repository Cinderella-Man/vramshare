#!/bin/bash
# check.sh: does VRAMShare's CUDA layer work on this machine? For every pair of cards it checks, with every word compared:
#   sharing    CUDA's memory sharing through the layer (what NCCL uses), both ways
#   cudaIpc    a cudaMalloc buffer of one card opened on the other (what vLLM's own all-reduce and PyTorch use)
#   copies     copies between the cards, and their speed against NVIDIA's own copy through system RAM
# and then NVIDIA's own NCCL inside PyTorch across all the cards, if PyTorch is installed: every element of 1 KiB-16 MiB
# all-reduces checked, and the route NCCL took ("P2P/CUMEM" is the layer's; "SHM" is system RAM).
# It builds the layer (build.sh) if lib/ is empty and its test programs into tests/bin (needs CUDA's nvcc).
#   usage: tools/cuda-layer/check.sh [cards, e.g. 0,1; default all]
#   PYTHON=<a python with torch> for the NCCL check (default: python3); CUDA=<CUDA directory> (default /usr/local/cuda)
set -u
cd "$(dirname "$(readlink -f "$0")")"
D=$PWD; L=$D/lib; B=$D/tests/bin; CUDA=${CUDA:-/usr/local/cuda}; PY=${PYTHON:-python3}
NVCC=$(command -v nvcc || echo "$CUDA/bin/nvcc")
export CUDA_DEVICE_ORDER=PCI_BUS_ID
fail=0; ok() { echo "  ok    $*"; }; bad() { echo "  FAIL  $*"; fail=$((fail + 1)); }

echo "== what this machine has"
# The option's file is root-only (the module declares it 0400): a normal user reads it through sudo when sudo needs no
# password, and otherwise knows only that the option exists (the sharing test below shows whether it is on).
P=/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
if [ -r $P ]; then opt=$(cat $P 2>/dev/null); elif [ -e $P ]; then opt=$(sudo -n cat $P 2>/dev/null || echo root-only); else opt=""; fi
case "$opt" in
  Y) ok "VRAMShare's nvidia-drm option is on" ;;
  root-only) ok "VRAMShare's nvidia-drm is loaded (its option's value is root-only: the sharing test below shows it)" ;;
  *) bad "VRAMShare's nvidia-drm option is off (peer_vidmem_dmabuf: '${opt:-no such option}'): docs/guide.md first"; exit 1 ;;
esac
[ "$(id -u)" = 0 ] || id -nG | grep -qw render && ok "access to the cards' render nodes" || { bad "you are not in the render group: sudo usermod -aG render \$USER, then log in again"; exit 1; }
[ -x "$NVCC" ] || { bad "no nvcc (CUDA's compiler): install CUDA's toolkit or set CUDA="; exit 1; }
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
CARDS=${1:-$(seq -s, 0 $((n - 1)))}; IFS=, read -r -a C <<< "$CARDS"
[ ${#C[@]} -ge 2 ] || { bad "needs two cards (found $n)"; exit 1; }
nvidia-smi --query-gpu=index,name,pci.bus_id --format=csv,noheader | sed 's/^/        card /'

if [ ! -e "$L/libcuda.so.1" ]; then echo "== building the layer (build.sh)"; CUDA=$CUDA bash build.sh > build.log 2>&1 || { bad "build.sh failed: see $D/build.log"; exit 1; }; fi
echo "== building the test programs into tests/bin"
mkdir -p $B
for p in vscuda_test ipc_test peertest; do
  lc=""; [ $p = peertest ] || lc=-lcuda
  [ $B/$p -nt tests/$p.cu ] || "$NVCC" -O2 -arch=native -o $B/$p tests/$p.cu $lc > $B/$p.log 2>&1 || { bad "building $p failed: see $B/$p.log"; exit 1; }
done
ok "built"

for ((i = 0; i < ${#C[@]}; i++)); do for ((j = i + 1; j < ${#C[@]}; j++)); do a=${C[$i]}; b=${C[$j]}
  echo "== cards $a and $b"
  without=$(env -u LD_LIBRARY_PATH timeout 600 $B/peertest $a $b --quick 2>&1)
  nv=$(echo "$without" | grep -oE 'cudaDeviceCanAccessPeer\([0-9]+, [0-9]+\) = [01]' | grep -o '[01]$')
  if [ "$nv" = 1 ]; then ok "NVIDIA's own CUDA P2P works for this pair: the layer leaves it to NVIDIA (nothing to do)"; continue; fi
  probe=$(LD_LIBRARY_PATH=$L VRAMSHARE_CUDA_DEBUG=1 VRAMSHARE_CUDA_FOR=all timeout 300 $B/vscuda_test $a $b 64 1 2>&1)
  carried=$(echo "$probe" | grep -c 'through VRAMShare')
  [ "$carried" -gt 0 ] || { bad "the layer does not carry this pair (two cards behind one chipset, or across two Intel sockets?): run with VRAMSHARE_CUDA_DEBUG=1 to see why"; continue; }
  # An Intel desktop CPU between the two cards (the layer's write-only pair): writes cross, reads come back wrong. The
  # sharing test then counts its writes only, and cudaIpc must be refused (the layer gives it to NCCL alone).
  wo=$(echo "$probe" | grep -c 'Intel client CPU')
  [ "$wo" -gt 0 ] && { WO_ANY=1; echo "        an Intel desktop CPU between these cards: writes cross, reads do not; the layer only writes across"; }
  for d in "$a $b" "$b $a"; do
    out=$(LD_LIBRARY_PATH=$L VRAMSHARE_CUDA_FOR=all timeout 600 $B/vscuda_test $d 64 10 2>&1)
    r=$(echo "$out" | grep -E '^(RESULT|FAIL)')
    if [ "$wo" -gt 0 ]; then
      n=$(echo "$out" | grep -E "^round " | grep -E "E reads W's writes 0 wrong" | grep -cE "W writes [0-9.]+ GB/s, E reads 0 wrong")
      [ "$n" = 10 ] && ok "sharing ${d/ / -> }: writes across, 10 rounds of 64 MiB, 0 wrong (the test's reads across are wrong on this CPU, as expected)" || bad "sharing ${d/ / -> }: writes right in $n of 10 rounds; ${r:-no result}"
      r=$(LD_LIBRARY_PATH=$L VRAMSHARE_CUDA_IPC=1 timeout 600 $B/ipc_test $d 64 10 2>&1 | grep -E '^(RESULT|FAIL)')
      [[ $r == *"peer access is not supported"* ]] && ok "cudaIpc ${d/ / -> }: refused here for programs other than NCCL, as NVIDIA refuses it (their kernels would read across)" || bad "cudaIpc ${d/ / -> }: should be refused on this CPU: ${r:-no result}"
    else
      [[ $r == "RESULT"*" 0 wrong"* ]] && ok "sharing ${d/ / -> }: 10 rounds of 64 MiB, 0 wrong" || bad "sharing ${d/ / -> }: ${r:-no result}"
      r=$(LD_LIBRARY_PATH=$L VRAMSHARE_CUDA_IPC=1 timeout 600 $B/ipc_test $d 64 10 2>&1 | grep -E '^(RESULT|FAIL)')
      [[ $r == "RESULT"*": 0 wrong"* ]] && ok "cudaIpc ${d/ / -> }: 10 rounds, 0 wrong" || bad "cudaIpc ${d/ / -> }: ${r:-no result}"
    fi
  done
  with=$(LD_LIBRARY_PATH=$L VRAMSHARE_CUDA_IPC=1 timeout 600 $B/peertest $a $b --quick 2>&1)
  w=$(echo "$with" | grep -oE 'correctness: [0-9]+ bytes checked, [0-9]+ wrong')
  [[ $w == *" 0 wrong" ]] && ok "copies $a -> $b: ${w#correctness: }" || bad "copies $a -> $b: ${w:-no result}"
  big() { echo "$1" | awk '$1 ~ /^[0-9]+$/ {s = $1; g = $3} END {printf "%.1f GB/s at %d MiB", g, s / 1048576}'; }
  echo "        copy speed $a -> $b: NVIDIA's own $(big "$without"), through the layer $(big "$with")"
done; done

echo "== NVIDIA's NCCL inside PyTorch, cards $CARDS"
if ! $PY -c 'import torch' 2>/dev/null; then echo "  skipped: no PyTorch in $PY (PYTHON=<a python with torch>)"
else
  log=$(mktemp -d)
  # NVIDIA's NCCL keeps P2P off through an Intel CPU unless NCCL_P2P_LEVEL=SYS (its own rule): set it for the check
  # when a pair sits on an Intel desktop CPU (a value already set wins)
  lvl=(); [ "${WO_ANY:-0}" = 1 ] && [ -z "${NCCL_P2P_LEVEL:-}" ] && { lvl=(NCCL_P2P_LEVEL=SYS); echo "        with NCCL_P2P_LEVEL=SYS (an Intel CPU: NCCL needs it for P2P)"; }
  r=$(env "${lvl[@]}" LD_LIBRARY_PATH=$L VRAMSHARE_CUDA_IPC=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT NCCL_DEBUG_FILE=$log/nccl.%p \
      timeout 900 $PY tests/torch_layer_test.py ddp $CARDS 2>&1 | grep -E '^ddp rank|Error' )
  via=$(cat $log/nccl.* 2>/dev/null | grep -o 'via [A-Za-z0-9/]*' | sort | uniq -c | awk '{printf "%s%s %s", sep, $3, "(" $1 ")"; sep=", "}')
  echo "$r" | grep -q 'Error' && bad "PyTorch: $(echo "$r" | grep Error | head -1)"
  nw=$(echo "$r" | grep -c ' 0 wrong elements'); nr=$(echo "$r" | grep -c '^ddp rank')
  [ $nr -gt 0 ] && [ $nw = $nr ] && ok "all-reduce, broadcast, all-gather on every card: 0 wrong elements" || bad "PyTorch's NCCL check: $nw of $nr ranks right"
  echo "        NCCL's routes: ${via:-none logged}"
  [ ${#C[@]} -gt 2 ] && [[ $via == *SHM* ]] && echo "        three or more cards through SHM: set NCCL_P2P_LEVEL=SYS (docs/cuda-layer.md, \"Three or more cards\")"
  rm -rf $log
fi
echo
[ $fail = 0 ] && echo "VERDICT: the layer works on this machine" || echo "VERDICT: $fail check(s) failed: docs/cuda-layer.md, \"When a check fails\""
exit $((fail > 0))
