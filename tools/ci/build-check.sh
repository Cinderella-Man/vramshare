#!/bin/bash
# build-check.sh: VRAMShare's compile checks, with no GPU: what .github/workflows/build.yml runs every day, so a driver
# or kernel update that breaks a build shows the day it ships. Run as root in a fresh container; it installs what it
# needs with apt and builds in a temporary folder (the checkout is not touched).
#   list                   the driver source packages to check, as a JSON list: every nvidia-kernel-source-<N> and
#                          -<N>-open that Ubuntu ships from 580 up (not -server, not the transitional ones: 590
#                          installs 595, 610 installs 615), so a new driver branch is checked the day it appears
#                          (in ubuntu:26.04)
#   nvidia-drm <package>   VRAMShare's change applied to an Ubuntu driver source package (nvidia-kernel-source-580,
#                          nvidia-kernel-source-580-open, -595-open, -620-open, ...) and nvidia-drm built against
#                          Ubuntu's current kernel headers, as scripts/vramshare-boot builds it (in ubuntu:26.04)
#   amd                    tools/amd/amdgpu_nv_peer.c against Ubuntu's current kernel headers (in ubuntu:26.04)
#   amd-mainline           the same against the newest mainline kernel's headers from kernel.ubuntu.com/mainline
#                          (rc kernels included): amdgpu changes land there first, and the module follows amdgpu
#   cuda-layer             tools/cuda-layer built against CUDA's headers and stub libraries (in NVIDIA's CUDA
#                          image): it must export only the API's names
# Locally: docker run --rm -v "$PWD:/src:ro" ubuntu:26.04 /src/tools/ci/build-check.sh nvidia-drm nvidia-kernel-source-620-open
set -eu
R=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
export DEBIAN_FRONTEND=noninteractive
W=$(mktemp -d)
apt_in() { apt-get update -qq > "$W/apt.log" 2>&1 && apt-get install -y -qq --no-install-recommends "$@" >> "$W/apt.log" 2>&1 ||
  { tail -n 30 "$W/apt.log"; exit 1; }; }
headers() { ls -d /lib/modules/*/build 2>/dev/null | sed 's|^/lib/modules/||; s|/build$||' | sort -V | tail -n 1; }
fail() { echo "FAILED: $*"; exit 1; }

case ${1:?usage: build-check.sh list | nvidia-drm PACKAGE | amd | amd-mainline | cuda-layer} in
list)
  apt-get update -qq > "$W/apt.log" 2>&1 || { tail -n 30 "$W/apt.log" >&2; exit 1; }
  L=$(apt-cache pkgnames nvidia-kernel-source- | grep -E '^nvidia-kernel-source-[0-9]+(-open)?$' |
    awk -F- '$4 >= 580' | sort -V | while read -r p; do
      apt-cache show --no-all-versions "$p" | grep -q '^Description:.*transitional package' || echo "$p"; done)
  [ -n "$L" ] || fail "no nvidia-kernel-source packages from 580 up"
  echo "$L" | sed 's/.*/"&"/' | paste -s -d, | sed 's/.*/[&]/'
  ;;
nvidia-drm)
  P=${2:?the driver source package}
  apt_in build-essential linux-headers-generic patch kmod ca-certificates "$P"
  K=$(headers); [ -n "$K" ] || fail "no kernel headers"
  S=$(ls -d /usr/src/nvidia-[0-9]* | head -n 1); [ -d "$S/nvidia-drm" ] || fail "no driver source from $P"
  # Ubuntu keeps the source's fixes for its kernels (dkms.conf, patches/) in the DKMS package, which a reader's driver
  # install brings; unpacked here without installing it (installing would start a DKMS build of the whole driver)
  D=${P/kernel-source/dkms}
  (cd "$W" && apt-get download -qq "$D" > /dev/null 2>&1 && dpkg -x "$D"_*.deb "$W/dkms") || fail "cannot get $D"
  cp -a "$W/dkms/usr/src/${S##*/}/." "$S/"
  V=${S##*/nvidia-}; M=${V%%.*}
  D=$R/scripts/boot/peer-vidmem-dmabuf-615.diff; [ "$M" -lt 595 ] && D=$R/scripts/boot/peer-vidmem-dmabuf-580.diff
  echo "driver $V ($P), kernel headers $K, change ${D##*/}"
  cp -a "$S" "$W/src"; cd "$W/src"
  [ -f dkms.conf ] || : > dkms.conf
  # the distribution's own fixes for this kernel, as dkms.conf lists them (scripts/vramshare-boot, build())
  for i in $(grep -o -E '^PATCH\[[0-9]+\]' dkms.conf | grep -o -E '[0-9]+'); do
    p=$(sed -n "s/^PATCH\[$i\]=[\"']\(.*\)[\"']$/\1/p" dkms.conf)
    m=$(sed -n "s/^PATCH_MATCH\[$i\]=[\"']\(.*\)[\"']$/\1/p" dkms.conf)
    if [ -z "$m" ] || [[ $K =~ $m ]]; then patch -p1 -s < "patches/$p" && echo "distribution fix: $p" || fail "distribution fix $p"; fi
  done
  # exactly, as scripts/vramshare-boot applies it (--fuzz=0)
  patch -p2 --fuzz=0 --dry-run < "$D" > "$W/patch.txt" 2>&1 || { cat "$W/patch.txt"; fail "the VRAMShare change does not apply exactly to $V"; }
  patch -p2 -s --fuzz=0 < "$D"
  grep -hE '^[[:space:]]*NV_CONFTEST_[A-Z]+_COMPILE_TESTS[[:space:]]*\+=' ./*/*.Kbuild ./*/*.mk 2>/dev/null | sort -u >> nvidia-drm/nvidia-drm.Kbuild
  # nvidia-modeset's symbols are not here (no driver installed): modpost warns about them instead of stopping
  KBUILD_MODPOST_WARN=1 make -j"$(nproc)" SYSSRC="/lib/modules/$K/build" NV_KERNEL_MODULES=nvidia-drm modules > "$W/build.log" 2>&1 ||
    { grep -E 'error|Error' "$W/build.log" | head -n 20; tail -n 20 "$W/build.log"; fail "nvidia-drm of $V does not build against $K"; }
  modinfo -F parm nvidia-drm.ko | grep -q '^peer_vidmem_dmabuf' || fail "the module has no peer_vidmem_dmabuf option"
  echo "OK: nvidia-drm with peer_vidmem_dmabuf, driver $V, kernel $K"
  # shellcheck disable=SC2016  # the $ and { } are the script's own text, matched literally
  T=$(sed -n 's/^TESTED_BRANCHES=${VRAMSHARE_TESTED:-\(.*\)}$/\1/p' "$R/scripts/vramshare-boot")
  [ -n "$T" ] || fail "no TESTED_BRANCHES line in scripts/vramshare-boot"
  echo " $T " | grep -q " $M " ||
    echo "::notice::driver $V builds with the change, but its branch $M is not on vramshare-boot's tested list ($T): the boot install keeps the stock nvidia-drm for it until it is tested and added"
  ;;
amd|amd-mainline)
  if [ "$1" = amd ]; then
    apt_in build-essential linux-headers-generic kmod ca-certificates
  else
    apt_in build-essential kmod ca-certificates curl libelf-dev libssl-dev
    M=https://kernel.ubuntu.com/mainline
    # the newest version whose amd64 build has header packages (a failed build has none)
    for v in $(curl -fsSL $M/ | grep -oE 'href="v[0-9][^"/]*/"' | sed 's/href="//; s#/"##' | sort -V -r | head -n 8); do
      list=$(curl -fsSL "$M/$v/amd64/" 2>/dev/null | grep -oE 'linux-headers-[^"]+\.deb' | sort -u) || continue
      all=$(grep -E '_all\.deb$' <<<"$list" | head -n 1); gen=$(grep -E -- '-generic_.*_amd64\.deb$' <<<"$list" | head -n 1)
      [ -n "$all" ] && [ -n "$gen" ] && break; all=; gen=
    done
    [ -n "${gen:-}" ] || fail "no mainline header packages found at $M"
    echo "mainline $v: $gen"
    (cd "$W" && curl -fsSLO "$M/$v/amd64/$all" && curl -fsSLO "$M/$v/amd64/$gen" &&
      dpkg -i --force-depends "$all" "$gen" > "$W/dpkg.log" 2>&1) || { tail -n 20 "$W/dpkg.log" 2>/dev/null; fail "mainline headers $v"; }
  fi
  K=$(headers); [ -n "$K" ] || fail "no kernel headers"
  cp -a "$R/tools/amd" "$W/amd"; cd "$W/amd"
  # no amdgpu BTF here: gen-offsets.sh writes the header without the uncached mapping, as on a machine without BTF
  ./gen-offsets.sh > amdgpu_offsets.h || fail "gen-offsets.sh failed"
  grep -q 'AMDGPU_PTE_HOOK_V10 0' amdgpu_offsets.h || fail "gen-offsets.sh without BTF: $(cat amdgpu_offsets.h)"
  make -C "/lib/modules/$K/build" M="$PWD" modules > "$W/build.log" 2>&1 || { tail -n 30 "$W/build.log"; fail "amdgpu_nv_peer does not build against $K"; }
  echo "OK: amdgpu_nv_peer.ko, kernel $K ($(modinfo -F license amdgpu_nv_peer.ko))"
  ;;
cuda-layer)
  apt_in g++ libvulkan-dev binutils
  C=${CUDA:-/usr/local/cuda}
  cp -a "$R/tools/cuda-layer" "$W/layer"; cd "$W/layer"
  VRAMSHARE_CUDA_REAL=$C/lib64/stubs/libcuda.so VRAMSHARE_NVML_REAL=$C/lib64/stubs/libnvidia-ml.so CUDA=$C VKINC=/usr/include \
    bash build.sh | tee "$W/build.txt"
  grep -q 'libcuda.so.1: .* 0 other symbols' "$W/build.txt" || fail "libcuda.so.1 exports more than the API's names"
  grep -q 'libnvidia-ml.so.1: .* 0 other symbols' "$W/build.txt" || fail "libnvidia-ml.so.1 exports more than the API's names"
  echo "OK: the CUDA layer and the NVML stand-in, CUDA $(grep -m1 -o 'CUDA_VERSION [0-9]*' $C/include/cuda.h | grep -o '[0-9]*$')"
  ;;
*) fail "unknown check: $1" ;;
esac
