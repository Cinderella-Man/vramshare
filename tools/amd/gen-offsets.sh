#!/bin/sh
# gen-offsets.sh: amdgpu_offsets.h from the running kernel's BTF, for amdgpu_nv_peer's uncached mapping of NVIDIA VRAM
# (needed for RX 6000 and newer). Two facts that amdgpu keeps private:
# - the offset of amdgpu_bo.tbo (pahole, from the dwarves package), to see which buffers nvidia_drm exported;
# - whether each gmc_v1x_0_get_vm_pte takes the buffer as its 3rd argument and the PTE flags as its 5th, as kernel 7.0's
#   (adev, vm, bo, vm_flags, flags) does. Older kernels took (adev, mapping, flags): a hook reading those the new way
#   would follow wrong pointers. A function gets its hook only with the expected arguments (python3 reads them).
# Without BTF, pahole or python3 it writes -1: the module then builds without the uncached mapping (an RX 400/500 card
# does not need it) and says so when it loads. The Makefile runs this at every build, so a kernel update or a pahole
# installed since the last build takes effect.
B=/sys/kernel/btf/amdgpu
none() { echo "gen-offsets.sh: $1; building without the uncached mapping of NVIDIA VRAM (needed for RX 6000 and newer)" >&2
  printf '/* made by gen-offsets.sh for %s: %s */\n#define AMDGPU_BO_TBO_OFFSET -1\n' "$(uname -r)" "$1"
  printf '#define AMDGPU_PTE_HOOK_V10 0\n#define AMDGPU_PTE_HOOK_V11 0\n#define AMDGPU_PTE_HOOK_V12 0\n'; exit 0; }
[ -r $B ] || none "$B missing (amdgpu not loaded, or the kernel has no BTF)"
command -v pahole >/dev/null || none "pahole missing (sudo apt install dwarves)"
command -v python3 >/dev/null || none "python3 missing (sudo apt install python3)"
OFF=$(pahole --btf_base /sys/kernel/btf/vmlinux -C amdgpu_bo $B | awk '/struct ttm_buffer_object +tbo;/ { for (i = 1; i <= NF; i++) if ($i == "/*") { print $(i + 1); exit } }')
[ -n "$OFF" ] || none "amdgpu_bo.tbo not found in $B"
HOOKS=$(python3 -I - $B gmc_v10_0_get_vm_pte gmc_v11_0_get_vm_pte gmc_v12_0_get_vm_pte <<'EOF'
# Per function named: 1 when amdgpu's BTF gives it 5 arguments with 'bo' 3rd and 'flags' 5th, 0 when the kernel has no
# such function, -1 when it has one with other arguments (or one BTF does not describe). A module's BTF is split BTF:
# its type ids and string offsets continue those of vmlinux's.
import struct, sys
FIXED = {1: 4, 3: 12, 14: 4, 17: 4}                 # bytes after the 12-byte header, by kind (INT, ARRAY, VAR, DECL_TAG)
EACH = {4: 12, 5: 12, 6: 8, 13: 8, 15: 12, 19: 12}  # bytes per member (STRUCT, UNION, ENUM, FUNC_PROTO, DATASEC, ENUM64)


def load(path):
    d = open(path, 'rb').read()
    magic, _, _, hlen, toff, tlen, soff, slen = struct.unpack_from('<HBBIIIII', d)
    if magic != 0xeb9f:
        raise ValueError(f'{path} is not BTF')
    types, p, end = [], hlen + toff, hlen + toff + tlen
    while p < end:
        name, info, ref = struct.unpack_from('<III', d, p)
        kind, vlen = (info >> 24) & 0x1f, info & 0xffff
        if not 1 <= kind <= 19:
            raise ValueError(f'BTF kind {kind}, newer than this script')
        types.append((name, kind, vlen, ref, p + 12))
        p += 12 + FIXED.get(kind, 0) + EACH.get(kind, 0) * vlen
    return d, types, d[hlen + soff:hlen + soff + slen]


try:
    _, btypes, bstrs = load('/sys/kernel/btf/vmlinux')
    data, types, strs = load(sys.argv[1])
    syms = {f[2] for f in (line.split() for line in open('/proc/kallsyms')) if len(f) > 2}
except (OSError, ValueError, struct.error) as e:
    print(f'gen-offsets.sh: the BTF could not be read ({e})', file=sys.stderr)
    sys.exit(1)


def text(off):
    s, off = (bstrs, off) if off < len(bstrs) else (strs, off - len(bstrs))
    return s[off:s.index(b'\0', off)].decode()


for fn in sys.argv[2:]:
    found = [t for t in types if t[1] == 12 and text(t[0]) == fn]   # FUNC
    args = []
    for t in found:
        i = t[3] - len(btypes) - 1                                   # its FUNC_PROTO, a type of the module
        _, kind, vlen, _, at = types[i] if 0 <= i < len(types) else (0, 0, 0, 0, 0)
        args.append([text(struct.unpack_from('<I', data, at + 8 * k)[0]) for k in range(vlen)] if kind == 13 else None)
    if not found and fn not in syms:
        state = 0
    elif args and all(a and len(a) == 5 and a[2] == 'bo' and a[4] == 'flags' for a in args):
        state = 1
    else:
        state = -1
        took = ', '.join(args[0]) if args and args[0] else 'arguments BTF does not describe'
        print(f'gen-offsets.sh: {fn} takes ({took}) on this kernel, not (adev, vm, bo, vm_flags, flags): no uncached '
              f'mapping through it', file=sys.stderr)
    print(f'#define AMDGPU_PTE_HOOK_{fn.split("_")[1].upper()} {state}')
EOF
) || none "the arguments of gmc_v1x_0_get_vm_pte could not be read from $B"
printf '/* made by gen-offsets.sh for %s */\n#define AMDGPU_BO_TBO_OFFSET %s\n%s\n' "$(uname -r)" "$OFF" "$HOOKS"
