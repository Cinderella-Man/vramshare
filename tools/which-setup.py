#!/usr/bin/env python3
"""which-setup: which multi-GPU setup fits the NVIDIA cards in this machine, and what is left to install.

The same questions as the which-setup pictures (CUDA P2P, VRAMShare with its NCCL fork, or plain NCCL through system
RAM), answered from the machine itself: every NVIDIA card on the PCI bus (also those the driver does not run), each
card's generation, where it sits on PCIe (CPU lanes, the chipset, a switch), its BAR1 window, the IOMMU, the driver
branch and its kernel modules, the CUDA toolkits installed, PyTorch, what CUDA offers between each pair right now and
whether VRAMShare's option is loaded (by hand, or at every boot). Then the setup that fits, step by step, with what is
already done, and the commands (Ubuntu's) for what is left. It prints the commands; it never runs them.

  python3 which-setup.py                            looks only: changes nothing, installs nothing
  python3 which-setup.py --python ~/venv/bin/python  also checks the PyTorch (and vLLM) in that Python; repeatable
  python3 which-setup.py --test                     also copies 64 MiB each way between every pair CUDA offers P2P
                                                    for (one direction at a time, as CUDA's own bandwidth test does)
                                                    and checks every byte: CUDA saying "OK" is not proof; for a
                                                    pair that takes VRAMShare, VRAMShare's own copy test
                                                    (p2p_dmabuf, built from tools/p2p_dmabuf.cpp beside this script
                                                    in a clone of VRAMShare) writes 64 MiB each way through a
                                                    dma-buf and checks every word
  python3 which-setup.py --test --report            at the end also prints a report of this machine in the shape of
                                                    the reports/ folder (reports/TEMPLATE.md: CPU, board, cards and
                                                    their slots, switches, software, each pair) and its file name:
                                                    paste it into an issue and fill in the lines in [brackets]

Linux only (both setups change NVIDIA's Linux driver; on Windows and in WSL2 it says so and stops), Python 3.8 or
newer, nothing to install. CUDA's answers come from the driver's libcuda.so.1, no CUDA toolkit
needed. GPU numbers are nvidia-smi's (PCI order); set CUDA_DEVICE_ORDER=PCI_BUS_ID to get the same numbers in CUDA
programs.

From https://github.com/Cinderella-Man/vramshare and https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus
(the same file in both).
"""
import argparse
import atexit
import ctypes
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

P2P_GUIDE = 'https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus'
VRAMSHARE = 'https://github.com/Cinderella-Man/vramshare'
# A patched driver and libcuda that give CUDA P2P between RTX 30, 40 and 50 cards of different generations (its
# patch-libcuda-p2p.py lifts libcuda's same-generation check). Not tested by these projects; a reader's RTX 5060 Ti +
# RTX 4060 Ti ran CUDA P2P and llama.cpp's tensor split on it (2026-12-14).
AIKITORIA = 'https://github.com/aikitoria/open-gpu-kernel-modules'
OLD = ('Maxwell', 'Pascal', 'Volta')  # NVIDIA's closed driver only; its 580 branch is their last
BDF = re.compile(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]')
GT_S = {'2.5': '1.0', '5.0': '2.0', '8.0': '3.0', '16.0': '4.0', '32.0': '5.0', '64.0': '6.0'}
CHIPS = (('GM', 'Maxwell'), ('GP', 'Pascal'), ('GV', 'Volta'), ('TU', 'Turing'), ('GA', 'Ampere'), ('AD', 'Ada'),
         ('GH', 'Hopper'), ('GB', 'Blackwell'))
DEVICE_IDS = ((0x1340, 0x143f, 'Maxwell'), (0x17c0, 0x17ff, 'Maxwell'), (0x15f0, 0x15ff, 'Pascal'),
              (0x1b00, 0x1d3f, 'Pascal'), (0x1d80, 0x1dbf, 'Volta'), (0x1e00, 0x1fff, 'Turing'),
              (0x2180, 0x21ff, 'Turing'), (0x20b0, 0x20ff, 'Ampere'), (0x2200, 0x22ff, 'Ampere'),
              (0x2300, 0x233f, 'Hopper'), (0x2400, 0x25ff, 'Ampere'), (0x2680, 0x28ff, 'Ada'),
              (0x2900, 0x2fff, 'Blackwell'))
# The lowest compute capability of each generation, for cards the driver does not run (CUDA cannot tell theirs).
ARCH_CC = {'Maxwell': (5, 0), 'Pascal': (6, 0), 'Volta': (7, 0), 'Turing': (7, 5), 'Ampere': (8, 0), 'Ada': (8, 9),
           'Hopper': (9, 0), 'Blackwell': (12, 0)}
# The oldest CUDA toolkit that builds for each generation, and the first that cannot.
CUDA_FROM = {'Ampere': (11, 1), 'Ada': (11, 8), 'Hopper': (11, 8), 'Blackwell': (12, 8)}
CUDA_UNTIL = {'Maxwell': (13, 0), 'Pascal': (13, 0), 'Volta': (13, 0)}
# libcuda pairs only two cards of one chip: two different chips of one generation (TU104 + TU116, GB203 + GB206) get no
# CUDA P2P even where the driver offers it, until the chip shim (tools/turing/chipid-shim.c) makes them look alike. Its
# map is ARCH:FROM:TO: the generation's architecture number and the chips' implementation numbers, which are the chip
# number's last digit except where listed. Seen with Turing (the test rig), with RTX 50 and with RTX 30 (GA106 + GA104;
# outside reports).
SHIM_ARCH = {'Turing': 0x160, 'Ampere': 0x170, 'Blackwell': 0x1b0}
CHIP_IMPL = {'TU116': 0x8}
# Intel's desktop and laptop CPUs (Core, and the Xeon E3, E and W-1x00 on the same dies) from Sandy Bridge on, as
# (family, model): the patched driver's own list (geforce-dynbar1-p2p: p2p_caps.c, and contrib/chips.sh). Such a CPU
# passes writes from one of its root ports to another but not reads (NVIDIA: Intel client CPUs support only P2P writes,
# NVIDIA/open-gpu-kernel-modules#1253), and CUDA's peer access needs both. So the driver refuses two cards on two of its
# root ports (TNS); cards below one PCIe switch keep P2P. Server dies with their HEDT and workstation parts (X99 with a
# Xeon E5 v4 is family 6, model 0x4f), Atom parts and newer models are not in it.
INTEL_CLIENT = {(6, m) for m in (0x2a, 0x3a, 0x3c, 0x45, 0x46, 0x3d, 0x47, 0x4e, 0x5e, 0x8e, 0x9e, 0xa5, 0xa6, 0x66,
                                 0x7d, 0x7e, 0xa7, 0x8c, 0x8d, 0x8a, 0x97, 0x9a, 0xb7, 0xba, 0xbf, 0xd7, 0xac, 0xaa,
                                 0xc5, 0xc6, 0xb5, 0xbd, 0xcc, 0xd5)} | {(18, 0x01), (18, 0x03)}


# ---------------------------------------------------------------------------------------------------------- reading
def arch_of(cc):
    major, minor = cc
    if major == 5:
        return 'Maxwell'
    if major == 6:
        return 'Pascal'
    if major == 7:
        return 'Turing' if minor >= 5 else 'Volta'
    if major == 8:
        return 'Ada' if minor == 9 else 'Ampere'
    if major == 9:
        return 'Hopper'
    if major >= 10:
        return 'Blackwell'
    return 'Kepler or older'


def sysread(path, default=''):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def intel_client_cpu(cpuinfo):
    """'family F, model 0xMM' when /proc/cpuinfo names an Intel CPU of INTEL_CLIENT, else ''."""
    first = dict((k.strip(), v.strip()) for k, _, v in
                 (l.partition(':') for l in cpuinfo.split('\n\n', 1)[0].splitlines()))
    try:
        key = (int(first.get('cpu family', '')), int(first.get('model', '')))
    except ValueError:
        return ''
    return f'family {key[0]}, model 0x{key[1]:02x}' \
        if first.get('vendor_id') == 'GenuineIntel' and key in INTEL_CLIENT else ''


def vramshare_boot():
    """VRAMShare's boot install (its scripts/vramshare-boot): None if it is not installed, else whether the running kernel
    has its line in /etc/depmod.d/zz-vramshare.conf with the option on in /etc/modprobe.d/vramshare.conf. An install
    from before the rename (drmshare-boot: zz-drmshare.conf, drmshare.conf, updates/drmshare) counts the same."""
    for name in ('vramshare', 'drmshare'):
        conf, opt = sysread(f'/etc/depmod.d/zz-{name}.conf'), sysread(f'/etc/modprobe.d/{name}.conf')
        if conf or opt:
            break
    else:
        return None
    field = '^' + re.sub(r'([.+*?(){}|$])', r'[\1]', os.uname().release) + '$'
    line = any(l.split() == ['override', 'nvidia-drm', field, f'updates/{name}'] for l in conf.splitlines())
    return line and 'options nvidia-drm peer_vidmem_dmabuf=1' in opt.splitlines()


def mib(n):
    return f'{n // (1 << 30)} GiB' if n >= 1 << 30 and n % (1 << 30) == 0 else f'{n // (1 << 20)} MiB'


def run(cmd, timeout=60):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ''


def boot_option():
    """What the next boot of this kernel does about VRAMShare's option, whichever install put the module there: the
    nvidia-drm that modprobe resolves (modinfo -n) and whether it has peer_vidmem_dmabuf, and whether modprobe's
    configuration (modprobe -c: every /etc/modprobe.d file) sets it. 'how' is 'p2p' for the P2P guide's boot install
    (updates/p2p: its build with VRAMShare's change, procedure step 16c), 'vramshare-boot' for VRAMShare's own (updates/
    vramshare, or updates/drmshare from before the rename), '' for anything else (the stock module, or none found)."""
    path = run(['modinfo', '-n', 'nvidia-drm']).strip()
    has = bool(path) and 'peer_vidmem_dmabuf' in run(['modinfo', '-F', 'parm', path])
    sets = any(re.match(r'options\s+nvidia[-_]drm\s.*\bpeer_vidmem_dmabuf=(1|y|Y)\b', l)
               for l in run(['modprobe', '-c']).splitlines())
    how = 'p2p' if '/updates/p2p/' in path else \
        'vramshare-boot' if re.search(r'/updates/(vramshare|drmshare)/', path) else ''
    return {'on': has and sets, 'has': has, 'sets': sets, 'how': how}


def pci_name(bdf):
    out = run(['lspci', '-s', bdf])
    return out.split(': ', 1)[1].strip() if ': ' in out else ''


class Gpu:
    pass


def read_gpus():
    q = 'index,name,pci.bus_id,memory.total,driver_version,compute_cap'
    out = run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'])
    if not out.strip():  # older nvidia-smi without compute_cap: CUDA tells it below
        out = run(['nvidia-smi', f'--query-gpu={q.rsplit(",", 1)[0]}', '--format=csv,noheader,nounits'])
    gpus = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) < 5 or not f[0].isdigit():
            continue
        g = Gpu()
        g.index, g.name, g.vram, g.driver = int(f[0]), f[1], int(f[3]) << 20, f[4]
        g.bdf = f[2][-12:].lower()
        g.cc = tuple(int(x) for x in f[5].split('.')) if len(f) > 5 and re.match(r'^\d+\.\d+$', f[5]) else None
        g.listed, g.label = True, f'GPU {g.index}'
        gpus.append(g)
    return gpus


def read_unlisted(listed):
    """NVIDIA display controllers on the PCI bus that nvidia-smi does not list: the driver does not run them."""
    out = []
    have = {g.bdf for g in listed}
    for d in sorted(glob.glob('/sys/bus/pci/devices/*')):
        bdf = os.path.basename(d)
        cls = sysread(f'{d}/class')
        if sysread(f'{d}/vendor') != '0x10de' or not (cls.startswith('0x0300') or cls.startswith('0x0302')) \
                or bdf in have:
            continue
        g = Gpu()
        g.bdf, g.index, g.vram, g.cc, g.driver = bdf, None, 0, None, ''
        g.listed, g.label = False, f'card {bdf[5:]}'
        full = pci_name(bdf)
        g.name = re.sub(r'^NVIDIA Corporation ', '', full) or f'NVIDIA device {sysread(f"{d}/device")}'
        g.arch = ''
        chip = re.search(r'\b(G[MPVAHB]|TU|AD)\d{2,3}', full)
        if chip:
            g.arch = dict(CHIPS).get(chip.group(1), '')
        if not g.arch:
            dev = int(sysread(f'{d}/device', '0'), 16)
            g.arch = next((a for lo, hi, a in DEVICE_IDS if lo <= dev <= hi), 'unknown')
        drv = os.path.realpath(f'{d}/driver') if os.path.exists(f'{d}/driver') else ''
        g.bound = os.path.basename(drv) if drv else ''
        out.append(g)
    return out


def read_others():
    """Graphics cards of other makers on the PCI bus, as (bdf, 'AMD' or 'Intel', name): VRAMShare shares VRAM between
    an NVIDIA card and an AMD or Intel card. Integrated graphics left out: Intel's sits on bus 00, an AMD processor's
    shares its PCI slot with functions of the processor itself (vendor 1022: its security processor, USB)."""
    devs = {os.path.basename(d): (sysread(f'{d}/vendor'), sysread(f'{d}/class'))
            for d in sorted(glob.glob('/sys/bus/pci/devices/*'))}
    out = []
    for bdf, (ven, cls) in devs.items():
        if not cls.startswith(('0x0300', '0x0302', '0x0380')):
            continue
        slot = bdf.rsplit('.', 1)[0]
        if ven == '0x1002' and not any(v == '0x1022' and b.rsplit('.', 1)[0] == slot for b, (v, _) in devs.items()):
            who = 'AMD'
        elif ven == '0x8086' and bdf.split(':')[1] != '00':
            who = 'Intel'
        else:
            continue
        name = re.sub(r'^(Advanced Micro Devices, Inc\. \[AMD/ATI\]|Intel Corporation) | \(rev \w+\)$', '', pci_name(bdf))
        out.append((bdf, who, name or f'{who} device {sysread(f"/sys/bus/pci/devices/{bdf}/device")}'))
    return out


OTHER_DOCS = {'AMD': 'docs/amd.md', 'Intel': 'docs/arc.md'}


def read_pci(g):
    dev = f'/sys/bus/pci/devices/{g.bdf}'
    comps = BDF.findall(os.path.realpath(dev))
    g.root = comps[0] if len(comps) > 1 else None
    between = comps[1:-1]
    vendor = lambda b: int(sysread(f'/sys/bus/pci/devices/{b}/vendor', '0'), 16)
    if not g.root:
        g.place, g.via = 'cpu', ''
    elif not between:
        dev_no = int(g.root.split(':')[2].split('.')[0], 16)
        if vendor(g.root) == 0x8086 and dev_no in (0x1b, 0x1c, 0x1d):  # Intel's chipset (PCH) root ports
            g.place, g.via = 'chipset', 'Intel chipset (PCH) root port'
        else:
            g.place, g.via = 'cpu', ''
    else:
        v = vendor(between[0])
        g.place = 'chipset' if v in (0x1022, 0x8086) else 'asmedia' if v == 0x1b21 else 'switch'
        g.via = pci_name(between[0]) or f'bridge {between[0]} (vendor {v:04x})'
    g.root_vendor = vendor(g.root) if g.root else 0
    g.group = (g.root, between[0]) if between else None
    if g.place == 'chipset' and not between:  # all of Intel's PCH root ports are one chipset
        g.group = ('intel-pch',)
    width = sysread(f'{dev}/current_link_width')
    speeds = [sysread(f'{dev}/max_link_speed')]
    if len(comps) > 1:
        speeds.append(sysread(f'/sys/bus/pci/devices/{comps[-2]}/max_link_speed'))
    nums = [float(s.split()[0]) for s in speeds if s and s[0].isdigit()]
    top = f'{min(nums):.1f}' if nums else ''
    g.link = f'PCIe {GT_S.get(top, "?")} x{width}' if top and width else ''
    res = sysread(f'{dev}/resource').splitlines()
    g.bar1 = 0
    if len(res) > 1:
        a, b = (int(x, 16) for x in res[1].split()[:2])
        g.bar1 = b - a + 1 if b > a else 0
    t = sysread(f'{dev}/iommu_group/type')
    g.iommu = 'off' if not os.path.exists(f'{dev}/iommu_group') else ('passthrough' if t == 'identity' else
                                                                     f'translated ({t or "DMA"})')
    g.usbc = []
    for s in sorted(glob.glob(f'/sys/bus/pci/devices/{g.bdf[:-1]}[1-7]')):
        cls = sysread(f'{s}/class')
        if sysread(f'{s}/vendor') == '0x10de' and (cls.startswith('0x0c03') or cls.startswith('0x0c80')):
            g.usbc.append(os.path.basename(s))
    g.geforce = bool(re.search(r'GeForce|TITAN', g.name, re.I))
    g.render = None
    for r in glob.glob('/sys/class/drm/renderD*'):
        b = BDF.findall(os.path.realpath(f'{r}/device'))
        if b and b[-1] == g.bdf:
            g.render = os.access(f'/dev/dri/{os.path.basename(r)}', os.R_OK | os.W_OK)


def topo_p2p():
    """nvidia-smi's own answer per pair: OK, NS (not supported), CNS (chipset), GNS (GPU), TNS (topology)."""
    m = {}
    for kind in ('r', 'w'):
        text = re.sub(r'\x1b\[[0-9;]*m', '', run(['nvidia-smi', 'topo', '-p2p', kind]))  # the header is underlined
        lines = [l.split() for l in text.splitlines() if l.strip()]
        if not lines:
            continue
        head = [x for x in lines[0] if x.startswith('GPU')]
        for row in lines[1:]:
            if row and row[0].startswith('GPU') and row[0][3:].isdigit():
                for j, v in enumerate(row[1:1 + len(head)]):
                    m.setdefault((int(row[0][3:]), int(head[j][3:])), {})[kind] = v
    return m


def find_fork():
    """A libnccl.so.2 named in LD_PRELOAD or found in LD_LIBRARY_PATH that carries the fork's transport."""
    cands = [p for p in re.split(r'[: ]', os.environ.get('LD_PRELOAD', '')) if p.endswith('libnccl.so.2')]
    cands += [os.path.join(d, 'libnccl.so.2') for d in os.environ.get('LD_LIBRARY_PATH', '').split(':') if d]
    for c in cands:
        try:
            with open(c, 'rb') as f:
                if b'VRAMShare: ' in f.read():
                    return os.path.realpath(c)
        except OSError:
            pass
    return ''


def find_toolkits():
    """Every nvcc found: on PATH, Ubuntu's /usr/bin/nvcc, NVIDIA's /usr/local/cuda*; (version, path)."""
    paths = [shutil.which('nvcc') or '', '/usr/bin/nvcc'] + sorted(glob.glob('/usr/local/cuda*/bin/nvcc'))
    seen, out = set(), []
    for p in paths:
        if not p or not os.path.exists(p) or os.path.realpath(p) in seen:
            continue
        seen.add(os.path.realpath(p))
        m = re.search(r'release (\d+)\.(\d+)', run([p, '--version']))
        if m:
            out.append(((int(m.group(1)), int(m.group(2))), p))
    return out


TORCH_PROBE = r'''
import json, importlib.metadata as md
out = {}
try:
    import torch
    out['torch'] = torch.__version__
    out['cuda'] = torch.version.cuda
    f = getattr(torch._C, '_cuda_getArchFlags', None)
    out['arch'] = (f() or '').split() if f else []
    try:
        out['available'] = torch.cuda.is_available()
    except Exception:
        out['available'] = False
except Exception as e:
    out['error'] = '%s: %s' % (type(e).__name__, e)
try:
    out['vllm'] = md.version('vllm')
except Exception:
    pass
print('WHICHSETUP' + json.dumps(out))
'''


def probe_torch(python):
    for line in run([python, '-c', TORCH_PROBE], timeout=300).splitlines():
        if line.startswith('WHICHSETUP'):
            return json.loads(line[10:])
    return {'error': 'could not run it'}


def arch_covered(flags, cc):
    """Does a build with these -gencode targets run on a card of compute capability cc?"""
    for f in flags:
        m = re.match(r'^(sm|compute)_(\d+)(\d)$', f)
        if not m:
            continue
        kind, major, minor = m.group(1), int(m.group(2)), int(m.group(3))
        if kind == 'sm' and major == cc[0] and minor <= cc[1]:
            return True
        if kind == 'compute' and (major, minor) <= cc:
            return True
    return False


# ------------------------------------------------------------------------------------------------------------- CUDA
class Cuda:
    def __init__(self):
        self.lib = ctypes.CDLL('libcuda.so.1')
        self.ok(self.lib.cuInit(0), 'cuInit')

    def ok(self, r, what):
        if r != 0:
            s = ctypes.c_char_p()
            self.lib.cuGetErrorName(r, ctypes.byref(s))
            raise RuntimeError(f'{what}: {s.value.decode() if s.value else r}')

    def driver_cuda(self):
        v = ctypes.c_int()
        self.ok(self.lib.cuDriverGetVersion(ctypes.byref(v)), 'cuDriverGetVersion')
        return (v.value // 1000, v.value % 1000 // 10)

    def devices(self):
        n = ctypes.c_int()
        self.ok(self.lib.cuDeviceGetCount(ctypes.byref(n)), 'cuDeviceGetCount')
        out = {}
        for i in range(n.value):
            d = ctypes.c_int()
            self.ok(self.lib.cuDeviceGet(ctypes.byref(d), i), 'cuDeviceGet')
            buf = ctypes.create_string_buffer(32)
            self.ok(self.lib.cuDeviceGetPCIBusId(buf, 32, d), 'cuDeviceGetPCIBusId')
            mj, mn = ctypes.c_int(), ctypes.c_int()
            self.lib.cuDeviceGetAttribute(ctypes.byref(mj), 75, d)
            self.lib.cuDeviceGetAttribute(ctypes.byref(mn), 76, d)
            out[buf.value.decode()[-12:].lower()] = (d.value, (mj.value, mn.value))
        return out

    def can_access(self, a, b):
        v = ctypes.c_int()
        self.ok(self.lib.cuDeviceCanAccessPeer(ctypes.byref(v), a, b), 'cuDeviceCanAccessPeer')
        return bool(v.value)

    def copy_check(self, a, b, nbytes=64 << 20, rounds=5):
        """Peer copies a -> b and b -> a, one direction at a time; every byte checked; GB/s of each direction."""
        L = self.lib
        L.cuMemcpyPeer.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        L.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        L.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        L.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        L.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        L.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        L.cuCtxEnablePeerAccess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        L.cuCtxDisablePeerAccess.argtypes = [ctypes.c_void_p]
        ctx = {}
        for d in (a, b):
            c = ctypes.c_void_p()
            self.ok(L.cuDevicePrimaryCtxRetain(ctypes.byref(c), d), 'cuDevicePrimaryCtxRetain')
            ctx[d] = c
        bufs = []
        try:
            def alloc(d):
                L.cuCtxSetCurrent(ctx[d])
                p = ctypes.c_uint64()
                self.ok(L.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(nbytes)), 'cuMemAlloc')
                bufs.append((d, p.value))
                return p.value
            for x, y in ((a, b), (b, a)):
                L.cuCtxSetCurrent(ctx[x])
                r = L.cuCtxEnablePeerAccess(ctx[y], 0)
                if r not in (0, 704):  # 704: already enabled
                    self.ok(r, 'cuCtxEnablePeerAccess')
            result = {}
            for src, dst in ((a, b), (b, a)):
                s, t = alloc(src), alloc(dst)
                data = os.urandom(nbytes)
                L.cuCtxSetCurrent(ctx[src])
                self.ok(L.cuMemcpyHtoD_v2(s, data, nbytes), 'cuMemcpyHtoD')
                L.cuCtxSetCurrent(ctx[dst])
                self.ok(L.cuMemsetD8_v2(t, 0x5A, nbytes), 'cuMemsetD8')
                self.ok(L.cuCtxSynchronize(), 'cuCtxSynchronize')
                self.ok(L.cuMemcpyPeer(t, ctx[dst], s, ctx[src], nbytes), 'cuMemcpyPeer')
                self.ok(L.cuCtxSynchronize(), 'cuCtxSynchronize')
                back = ctypes.create_string_buffer(nbytes)
                self.ok(L.cuMemcpyDtoH_v2(back, t, nbytes), 'cuMemcpyDtoH')
                got = back.raw
                wrong = 0 if got == data else sum(1 for i in range(0, nbytes, 4096) if got[i:i + 4096] != data[i:i + 4096])
                t0 = time.perf_counter()
                for _ in range(rounds):
                    self.ok(L.cuMemcpyPeer(t, ctx[dst], s, ctx[src], nbytes), 'cuMemcpyPeer')
                for d in (src, dst):
                    L.cuCtxSetCurrent(ctx[d])
                    self.ok(L.cuCtxSynchronize(), 'cuCtxSynchronize')
                result[(src, dst)] = (wrong, rounds * nbytes / (time.perf_counter() - t0) / 1e9)
            return result
        finally:
            for d, p in bufs:
                L.cuCtxSetCurrent(ctx[d])
                L.cuMemFree_v2(p)
            for x, y in ((a, b), (b, a)):
                L.cuCtxSetCurrent(ctx[x])
                L.cuCtxDisablePeerAccess(ctx[y])
            for d in (a, b):
                L.cuDevicePrimaryCtxRelease_v2(d)


class DmabufCheck:
    """VRAMShare's copy check for a pair without CUDA P2P: VRAMShare's own copy test, p2p_dmabuf (tools/p2p_dmabuf.cpp in
    VRAMShare's repository), in which one card's copy engine writes 64 MiB into the other card's memory through a
    dma-buf, the owner checks every word, and (where the fork may read across) the writer reads it back. The program is
    the one beside this script or on PATH, or built from p2p_dmabuf.cpp beside this script into a temporary folder."""

    def __init__(self):
        self.exe, self.why = None, None

    def find(self):
        here = os.path.dirname(os.path.abspath(__file__))
        for exe in (os.path.join(here, 'p2p_dmabuf'), shutil.which('p2p_dmabuf')):
            if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
                return exe, None
        src = os.path.join(here, 'p2p_dmabuf.cpp')
        if not os.path.isfile(src):
            return None, (f'VRAMShare\'s copy test (tools/p2p_dmabuf.cpp) is not beside this script; in a clone of '
                          f'VRAMShare ({VRAMSHARE}) run python3 tools/which-setup.py --test')
        need = 'it needs g++ and the Vulkan headers: sudo apt install g++ libvulkan-dev'
        if not shutil.which('g++'):
            return None, f'VRAMShare\'s copy test is not built, and {need}'
        folder = tempfile.mkdtemp(prefix='which-setup-')
        atexit.register(shutil.rmtree, folder, True)
        exe = os.path.join(folder, 'p2p_dmabuf')
        try:
            r = subprocess.run(['g++', '-O2', '-std=c++17', src, '-o', exe, '-lvulkan'], capture_output=True, text=True,
                               timeout=300)
        except (OSError, subprocess.SubprocessError) as e:
            return None, f'building VRAMShare\'s copy test failed ({e}); {need}'
        if r.returncode != 0:
            last = (r.stderr.strip().splitlines() or ['no message'])[-1][:160]
            return None, f'building VRAMShare\'s copy test failed ({last}); {need}'
        return exe, None

    def one_way(self, owner, writer, number, reads):
        """`writer` writes 64 MiB into `owner`'s memory (and with `reads` reads it back across). number: a card's place
        in p2p_dmabuf's numbering (the NVIDIA cards Vulkan sees, in PCI bus order). {'write': (wrong words, GB/s),
        'read': ...} or why it did not run."""
        if self.exe is None and self.why is None:
            self.exe, self.why = self.find()
        if self.why:
            return self.why
        env = dict(os.environ, REPS='3')
        if not reads:
            env['NO_READ'] = '1'
        try:
            r = subprocess.run([self.exe, str(number[owner.bdf]), str(number[writer.bdf]), '64'], capture_output=True,
                               text=True, timeout=180, env=env)
        except (OSError, subprocess.SubprocessError) as e:
            return f'it did not run ({e})'
        out = r.stdout
        m = re.search(r'^A = .*\((\w\w):(\w\w)\), B = .*\((\w\w):(\w\w)\)$', out, re.M)
        want = (owner.bdf[5:7], owner.bdf[8:10], writer.bdf[5:7], writer.bdf[8:10])
        if m and m.groups() != want:
            return (f'the copy test opened other cards ({m.group(1)}:{m.group(2)} and {m.group(3)}:{m.group(4)}) than '
                    f'{owner.bdf} and {writer.bdf}: Vulkan does not see every NVIDIA card (docs/troubleshooting.md)')
        if 'cannot import' in out:
            return ('the card could not import the other card\'s memory: VRAMShare\'s option is not on in the loaded '
                    'nvidia-drm (peer_vidmem_dmabuf=1)')
        res = {}
        for kind, what in (('write', 'B copies into A'), ('read', 'B reads from A')):
            hit = re.search(what + r':\s+([\d.]+) GB/s.*\((\d+) wrong words\)', out)
            if hit:
                res[kind] = (int(hit.group(2)), float(hit.group(1)))
        if 'write' not in res:
            last = ((r.stderr.strip() or out.strip()).splitlines() or ['no output'])[-1][:200]
            return f'it stopped: {last}' + (
                '; Vulkan does not see both cards: on a machine without a desktop, sudo apt install libegl1 libdrm2 '
                f'({VRAMSHARE}/blob/main/docs/troubleshooting.md#vulkan-finds-no-nvidia-card-on-a-machine-with-no-desktop)'
                if 'need two different NVIDIA GPUs' in last else '')
        return res


# ---------------------------------------------------------------------------------------------------------- helpers
def pair_link(a, b):
    """'cpu' (both on CPU root ports), 'same-chipset', 'same-switch', 'same-asmedia', or 'mixed'."""
    if a.place == 'cpu' and b.place == 'cpu':
        return 'cpu'
    if a.group and a.group == b.group:
        return {'chipset': 'same-chipset', 'asmedia': 'same-asmedia'}.get(a.place, 'same-switch')
    return 'mixed'


def intel_split(a, b):
    """The two cards below two different Intel root ports, so no PCIe switch in common: on an Intel desktop CPU, a pair
    whose reads of each other the CPU does not pass (the patched driver's rule, contrib/chips.sh intel_client_split)."""
    return bool(a.root and b.root and a.root != b.root and a.root_vendor == b.root_vendor == 0x8086)


def where(g):
    if g.place == 'cpu':
        return 'on CPU lanes (directly on a CPU root port)'
    if g.place == 'chipset':
        return f'behind the chipset ({g.via})'
    if g.place == 'asmedia':
        return f'behind an ASMedia chip ({g.via}): a chipset or a cheap switch'
    return f'behind a PCIe switch ({g.via})'


def mark(done):
    return {True: '[done]', False: '[to do]', None: '[check]'}[done]


def names(cards):
    return ', '.join(g.label for g in cards)


def chip_of(bdf):
    """The chip in lspci's name of the card (GB203, TU116), or ''."""
    m = re.search(r'\b((?:G[MPVAHB]|TU|AD)\d{3})', pci_name(bdf))
    return m.group(1) if m else ''


def chip_impl(chip):
    return CHIP_IMPL.get(chip, int(chip[-1]))


def held_branches():
    """Driver branches (580, 595, ...) whose NVIDIA packages are held: apt will not replace them by itself."""
    held = run(['apt-mark', 'showhold']).split()
    return sorted({m.group(1) for pkg in held if 'nvidia' in pkg
                   for m in [re.search(r'-(\d{3})(?:[-:]|$)', pkg)] if m})


def opt_in_set(text, bdf):
    """RMDynBar1P2PEnable=1 for this card in a RegistryDwordsPerDevice string (driver params or modprobe.d)."""
    for card, keys in re.findall(r'pci=([0-9a-fA-F:.]+);([^"\n]*?)(?=pci=|"|\n|$)', text):
        if card.lower() == bdf.lower() and 'RMDynBar1P2PEnable=1' in keys:
            return True
    return False


def other_chips(p):
    """Two different chips of a generation where CUDA is known to refuse them without the chip shim."""
    a, b = p.a, p.b
    return a.arch == b.arch and a.arch in SHIM_ARCH and a.chip and b.chip and a.chip != b.chip


def ver(v):
    return f'{v[0]}.{v[1]}'


def nccl_tip_lines(gpus, intel):
    """The NCCL lines for a set CUDA pairs over P2P: with RTX 30 cards only (compute capability 8.6), VRAMShare's NCCL
    fork first (release v2.32.7-vramshare.7: reads where every pair is on one host bridge of an AMD CPU, all-reduce
    kernels of its own); then the read setting for stock NCCL as what it is: one board's gain, and a loss on both
    readers' machines that tried it, so something to time and not a setting to take over."""
    lines = []
    if len(gpus) < 2:
        return lines
    rtx30 = all(getattr(g, 'cc', None) == (8, 6) for g in gpus)
    if rtx30:
        lines.append('  with RTX 30 cards only, better than stock NCCL: VRAMShare\'s NCCL fork, release '
                     'v2.32.7-vramshare.7, a drop-in libnccl.so.2 that is faster over P2P with nothing to set. '
                     + ('It reads instead of writing where every pair of cards is on one host bridge of an AMD CPU '
                        '(two cards in a desktop board\'s CPU slots; it decides that by itself) and adds'
                        if not intel else 'It adds')
                     + ' small and mid-sized all-reduces with kernels of its own (two RTX 3090s: 38-46 % faster up to '
                     '128 KiB, llama.cpp generation 5 % faster; measured on two and three cards): '
                     f'{P2P_GUIDE}/blob/main/docs/procedure.md#rtx-30-cards-an-nccl-that-is-faster-over-p2p')
    if all(g.place == 'cpu' for g in gpus):
        lines.append(('  with stock NCCL and every card on CPU lanes' if rtx30 else '  with every card on CPU lanes')
                     + ', NCCL_P2P_READ_ENABLE=1 (each card reads from the other instead of writing into it) is worth '
                     'timing with your own program, not a setting to take over. Two RTX 3090s in the CPU slots of an '
                     'AMD X570 gained with it (prompts and training about 6 %, large all-reduces +19 %). Both readers '
                     'who set it with every card on CPU lanes lost on llama.cpp\'s prompts: 45 % on three RTX 3090s on '
                     'an EPYC board, 15 % on an RTX 5070 Ti + RTX 5060 Ti')
    else:
        lines.append(('  with stock NCCL, leave' if rtx30 else '  leave') + ' NCCL_P2P_READ_ENABLE off on this machine: '
                     'with a card behind a chipset or switch in the job it made large all-reduces 43 % slower (it '
                     'applies to every pair)' + ('; the fork leaves it off here by itself' if rtx30 else ''))
    return lines


def not_linux():
    """Why this machine cannot run either setup at all, or None: both change NVIDIA's Linux kernel driver, which neither
    Windows nor WSL2 (Linux under Windows, where Windows' own driver keeps the cards) loads."""
    if sys.platform != 'linux':
        return (f'this is {sys.platform}, not Linux. Both setups change NVIDIA\'s Linux driver (P2P: its kernel modules; '
                'VRAMShare: one option in nvidia-drm), and there is no Windows or macOS version: Windows\' own driver is '
                'closed, and Windows has no dma-buf.')
    try:
        ver = open('/proc/version').read().lower()
    except OSError:
        ver = ''
    if 'microsoft' in ver or 'wsl' in ver or os.path.exists('/dev/dxg'):
        return ('this is Linux under Windows (WSL2). Windows\' own NVIDIA driver keeps the cards there; WSL reaches them '
                'through a virtual device and never loads NVIDIA\'s Linux kernel modules, so there is nothing for either '
                'setup to change.')
    return None


def main():
    why = not_linux()
    if why:
        print('Linux only: ' + why)
        print('What works: Ubuntu 26.04 installed beside Windows (dual boot; a second SSD is the simplest), with the cards '
              'run from there. Then run this script again on that Linux.')
        print(f'  P2P guide: {P2P_GUIDE}   VRAMShare: {VRAMSHARE}')
        sys.exit(2)
    ap = argparse.ArgumentParser(description='Which multi-GPU setup fits the NVIDIA cards in this machine, and what '
                                             'is left to install.')
    ap.add_argument('--test', action='store_true', help='copy 64 MiB each way between pairs CUDA offers P2P for and '
                    'check every byte (one direction at a time); between pairs that take VRAMShare, through a dma-buf '
                    'with VRAMShare\'s copy test')
    ap.add_argument('--report', action='store_true', help='at the end, a report of this machine for an issue (the '
                    'shape of reports/TEMPLATE.md, with a file name); with --test it carries the copy checks')
    ap.add_argument('--python', action='append', default=[], metavar='PYTHON',
                    help='a Python (e.g. ~/venv/bin/python) whose PyTorch and vLLM to check; repeatable')
    args = ap.parse_args()

    listed = read_gpus()
    unlisted = read_unlisted(listed)
    gpus = listed + unlisted
    others = read_others()
    if not gpus:
        print('No NVIDIA graphics card on the PCI bus.')
        return 2
    for g in gpus:
        read_pci(g)
    version = sysread('/proc/driver/nvidia/version').splitlines()
    loaded = bool(version)
    open_modules = loaded and 'Open Kernel Module' in version[0]
    m = re.search(r'(\d+)\.(\d+)(\.\d+)?', version[0]) if loaded else None
    driver = m.group(0) if m else ''
    branch = int(m.group(1)) if m else None
    # The option's file is root-only (mode 0400): None when it exists and cannot be read (the loaded nvidia-drm has the
    # option; its value needs root), else whether it says Y.
    optfile = '/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf'
    vramshare = (sysread(optfile) == 'Y') if os.access(optfile, os.R_OK) or not os.path.exists(optfile) else None
    boot = vramshare_boot()
    bootopt = boot_option()
    if bootopt['on']:  # the P2P guide's boot install with VRAMShare's change counts as much as vramshare-boot's
        boot = True
    cpuinfo = sysread('/proc/cpuinfo')[:2000]
    intel = 'GenuineIntel' in cpuinfo
    client = intel_client_cpu(cpuinfo)  # an Intel desktop or laptop CPU: no peer reads between its root ports
    ubuntu = 'ubuntu' in sysread('/etc/os-release').lower()
    topo = topo_p2p() if listed else {}
    cuda, cuda_err, cudev, drv_cuda = None, '', {}, None
    if listed:
        try:
            cuda = Cuda()
            cudev = cuda.devices()
            drv_cuda = cuda.driver_cuda()
        except (OSError, RuntimeError) as e:
            cuda_err = str(e)
    for g in listed:
        g.cudev = cudev.get(g.bdf, (None, None))[0]
        if g.cc is None:
            g.cc = cudev.get(g.bdf, (None, (0, 0)))[1]
        g.arch = arch_of(g.cc)
    for g in unlisted:
        g.cudev = None
    for g in listed + unlisted:
        g.chip = chip_of(g.bdf)

    # ------------------------------------------------------------------------------------------------ the cards
    print('which-setup: the NVIDIA cards in this machine, the setup that fits them, and what is left to install\n')
    mods = 'open' if open_modules else 'closed'
    print((f'Driver {driver}, NVIDIA\'s {mods} kernel modules' +
           (f' (CUDA {ver(drv_cuda)} and older)' if drv_cuda else '') if loaded else 'No NVIDIA driver loaded') +
          f'. VRAMShare\'s option (peer_vidmem_dmabuf): ' +
          ((('in the loaded nvidia-drm; whether it is on needs root (sudo cat ' + optfile + ')') +
            (', installed for every boot' if boot else '')) if vramshare is None else
           'loaded, installed for every boot' if vramshare and boot else 'loaded by hand (gone after a reboot)'
           if vramshare else 'not loaded, installed for the next boot' if boot else 'not loaded') + '. '
          f'CPU: {"Intel" if intel else "AMD" if "AuthenticAMD" in cpuinfo else "other"}.\n')
    for g in gpus:
        if g.listed:
            bar = (f'BAR1 {mib(g.bar1)}' + ('' if g.bar1 >= g.vram else ' (smaller than its memory)')) if g.bar1 \
                else 'BAR1 ?'
            print(f'{g.label}  {g.name}  {g.arch} ({g.cc[0]}.{g.cc[1]})  {g.bdf}  {mib(g.vram)}, {bar}')
        else:
            print(f'{g.label}  {g.name}  {g.arch}  {g.bdf}  NOT RUNNING: the NVIDIA driver does not run this card '
                  f'(kernel driver: {g.bound or "none"})' + (f', BAR1 {mib(g.bar1)}' if g.bar1 else ''))
        extra = f'; USB-C functions present: {", ".join(g.usbc)}' if g.usbc else ''
        print(f'       {where(g)}{", " + g.link if g.link else ""}; IOMMU {g.iommu}{extra}')
    for bdf, who, name in others:
        print(f'{who} card  {name}  {bdf}\n       VRAMShare shares VRAM between it and an NVIDIA card: '
              f'{VRAMSHARE}/blob/main/{OTHER_DOCS[who]}')
    if cuda_err:
        print(f'\nCUDA could not be asked ({cuda_err}): the "CUDA P2P now" answers below are unknown.')

    gens = {g.arch for g in gpus}
    old = sorted(a for a in gens if a in OLD)
    cmds = []  # (title, lines) printed at the end

    # ------------------------------------------------------------------------------------------------ software
    print('\nDriver and software')
    if old and 'Blackwell' in gens:
        print(f'  [!] No NVIDIA driver runs these cards together: {"/".join(old)} cards need the closed kernel '
              f'modules (580 is their last branch), Blackwell cards need the open ones. Split them over two machines.')
    if old:
        ok = loaded and not open_modules and branch == 580
        why = ('no NVIDIA driver is loaded' if not loaded else
               'the open modules do not run them' if open_modules else
               f'branch {branch} no longer runs them' if branch and branch > 580 else
               f'branch {branch} is older than the tested 580' if branch and branch < 580 else '')
        print(f'  {mark(ok)} NVIDIA\'s driver 580 with its closed kernel modules: the last branch for '
              f'{"/".join(old)} cards ({names([g for g in gpus if g.arch in OLD])})' + ('' if ok else f'; {why}'))
        if not ok:
            lines = []
            if loaded and branch and branch != 580:
                lines += [f'# from VRAMShare\'s docs/volta-dmabuf.md: driver {branch} out, the closed 580 in',
                          f'apt-mark showhold > ~/holds-before-580.txt',
                          f'sudo apt-mark unhold $(cat ~/holds-before-580.txt)',
                          f'sudo apt purge $(dpkg -l | awk \'/^(ii|hi)/ && /-{branch}/ {{print $2}}\')']
            elif open_modules:
                lines += ['# the open 580 modules out first: sudo apt purge the nvidia-*-580-open packages']
            lines += ['sudo apt install nvidia-driver-580 nvidia-kernel-source-580',
                      'sudo apt-mark hold $(dpkg -l | awk \'/^(ii|hi)/ && /-580/ {print $2}\')',
                      'sudo reboot']
            cmds.append(('NVIDIA\'s closed driver 580 (not -open; Ubuntu\'s installer picks 595-open)', lines))
    elif 'Blackwell' in gens and loaded and not open_modules:
        print('  [to do] the open kernel modules: NVIDIA\'s closed modules do not run Blackwell cards')
    elif loaded:
        print(f'  [done] driver {driver} ({mods} modules) runs every card')
    else:
        print('  [to do] NVIDIA\'s driver: none is loaded')
    for g in unlisted:
        if g.arch in OLD and old and (open_modules or (branch or 0) > 580):
            continue  # said above
        reason = {'nouveau': 'nouveau (the kernel\'s own driver) holds it: NVIDIA\'s driver is not installed or '
                             'not loaded', 'vfio-pci': 'it is given to a virtual machine (vfio-pci)'}.get(
            g.bound, 'NVIDIA\'s driver did not take it: see `sudo dmesg | grep -i nvrm`')
        print(f'  [to do] {g.label} ({g.name}) is not running: {reason}')

    toolkits = find_toolkits()
    needs = [g for g in gpus if g.arch in CUDA_FROM or g.arch in CUDA_UNTIL]

    def tk_fits(v):
        bad = [g for g in gpus if (g.arch in CUDA_FROM and v < CUDA_FROM[g.arch]) or
               (g.arch in CUDA_UNTIL and v >= CUDA_UNTIL[g.arch])]
        too_new = drv_cuda is not None and v[0] > drv_cuda[0]
        return bad, too_new

    good = []
    for v, p in toolkits:
        bad, too_new = tk_fits(v)
        if not bad and not too_new:
            good.append((v, p))
    if not toolkits:
        print('  [check] CUDA toolkit: none found (needed only to build: the NCCL fork, llama.cpp, test programs)')
    else:
        print(f'  {mark(bool(good))} CUDA toolkit, to build for these cards:')
        for v, p in toolkits:
            bad, too_new = tk_fits(v)
            what = []
            if bad:
                arches = sorted({g.arch for g in bad})
                what.append(f'cannot build for {"/".join(arches)} ({names(bad)}): ' +
                            ('CUDA 13 dropped Maxwell, Pascal and Volta' if any(a in OLD for a in arches) else
                             f'needs CUDA {ver(max(CUDA_FROM[a] for a in arches if a in CUDA_FROM))} or newer'))
            if too_new:
                what.append(f'what it builds needs a driver for CUDA {v[0]}, this one is for {ver(drv_cuda)}')
            print(f'          CUDA {ver(v)} ({p}): ' + ('; '.join(what) if what else 'builds for every card'))
    if not good and (toolkits or needs):
        if old:
            cmds.append(('a CUDA 12 toolkit (CUDA 13 cannot build for Maxwell, Pascal or Volta)',
                         ['sudo apt install nvidia-cuda-toolkit   # Ubuntu 26.04: CUDA 12.4, as /usr/bin/nvcc']))
        elif toolkits:
            cmds.append(('a newer CUDA toolkit', [f'# NVIDIA\'s CUDA 13: {P2P_GUIDE}/blob/main/docs/procedure.md, step 5']))

    pythons = list(args.python)
    if importlib.util.find_spec('torch') is not None:
        pythons.insert(0, sys.executable)
    torch_any, torch_cmd = False, None
    for py in pythons:
        t = probe_torch(os.path.expanduser(py))
        if 'error' in t:
            print(f'  [check] PyTorch in {py}: {t["error"]}')
            continue
        flags = t.get('arch') or []
        missing = [g for g in gpus if (g.cc or ARCH_CC.get(g.arch)) and
                   not arch_covered(flags, g.cc or ARCH_CC[g.arch])]
        tcuda = tuple(int(x) for x in (t.get('cuda') or '0.0').split('.')[:2])
        too_new = drv_cuda is not None and tcuda[0] > drv_cuda[0]
        ok = not missing and not too_new and bool(flags)
        torch_any = torch_any or ok
        what = []
        if not flags:
            what.append('a build without CUDA' if not t.get('cuda') else 'its kernel list could not be read')
        if missing:
            what.append(f'no kernels for {names(missing)} ({"/".join(sorted({g.arch for g in missing}))}): '
                        '"no kernel image is available" at the first CUDA call on ' +
                        ('it' if len(missing) == 1 else 'them') +
                        ('' if len(missing) == len(gpus) else '; fine for the other cards'))
        if too_new:
            what.append(f'built for CUDA {t["cuda"]}, newer than this driver ({ver(drv_cuda)})')
        print(f'  {mark(ok)} PyTorch {t["torch"]} in {py}: ' + ('; '.join(what) if what else
                                                                'kernels for every card, runs on this driver'))
        if t.get('vllm') and 'Volta' in gens:
            print(f'  [!] vLLM {t["vllm"]} in {py}: vLLM\'s own builds have no Volta code; on the V100 it runs '
                  'through volta-forever (github.com/nbald/volta-forever)' +
                  (': built from its main, every card in one process (vf vllm serve ...); with its v0.1.6, one '
                   'process per card, which tools/vllm-volta (next to this script) starts'
                   if len(gens) > 1 else '') + '; or use llama.cpp')
        if not ok and torch_cmd is None:
            idx = 'cu126' if old else None
            torch_cmd = (f'PyTorch for every card (the one in {py} cannot run on all of them)',
                         ['sudo apt install python3-venv', 'python3 -m venv ~/venv',
                          'mkdir -p ~/pip-tmp   # /tmp is in RAM on Ubuntu 26.04: too small for PyTorch',
                          'TMPDIR=~/pip-tmp ~/venv/bin/pip install torch' +
                          (f' --index-url https://download.pytorch.org/whl/{idx}   # its CUDA 12.6 build still '
                           'has Maxwell, Pascal and Volta kernels' if idx else '')])
    if torch_cmd and not torch_any:
        cmds.append(torch_cmd)
    if not pythons:
        print(f'  [check] PyTorch: not in this Python ({sys.executable}); to check yours: '
              f'--python <venv>/bin/python')

    if len(gpus) < 2 and others:
        whos = sorted({who for _, who, _ in others})
        print(f'\nOne NVIDIA card{"," if len(whos) > 1 else " and"} {" and ".join(f"an {w} card" for w in whos)}: '
              f'VRAMShare shares VRAM between them. Its {"pages" if len(whos) > 1 else "page"} for this: ' +
              ', '.join(f'{VRAMSHARE}/blob/main/{OTHER_DOCS[w]}' for w in whos))
        print_cmds(cmds, ubuntu)
        return 0
    if len(gpus) < 2:
        print('\nOne GPU: nothing to share between cards. With two or more, run this again.')
        print_cmds(cmds, ubuntu)
        return 0

    # ------------------------------------------------------------------------------------------------ the pairs
    if gens == {'Turing', 'Ampere'}:
        box = 'p2p-mix'
    elif len(gens) == 1:
        box = 'p2p-one'
    else:
        box = 'none'
    pairs = []
    print('\nPairs')
    for i, a in enumerate(gpus):
        for b in gpus[i + 1:]:
            p = Gpu()
            p.a, p.b, p.link = a, b, pair_link(a, b)
            p.cuda = (cuda.can_access(a.cudev, b.cudev) and cuda.can_access(b.cudev, a.cudev)
                      if cuda and a.cudev is not None and b.cudev is not None else None)
            t = topo.get((a.index, b.index), {}) if a.listed and b.listed else {}
            p.topo = f'read {t.get("r", "?")}, write {t.get("w", "?")}' if t else ''
            if p.link in ('same-chipset', 'same-asmedia'):
                p.route = 'ram'
            elif box != 'none':
                p.route = 'p2p'
            elif a.arch == b.arch and a.arch in ('Pascal', 'Volta'):
                p.route = 'p2p-580'
            else:
                p.route = 'drm'
            # Two root ports of an Intel desktop CPU: no CUDA P2P on any driver (the CPU does not pass the reads), so
            # VRAMShare's route, which the fork checks pair by pair.
            p.intel = bool(client) and intel_split(a, b)
            if p.intel and p.route in ('p2p', 'p2p-580'):
                p.route = 'drm'
            # CUDA offers peer access both ways in a set of two or more generations: that is CUDA P2P (a patched
            # driver). Between two generations NVIDIA's own libcuda refuses it, so a patched one is in place
            # (aikitoria's, AIKITORIA above). Not between two root ports of an Intel desktop CPU, where reads across
            # come back wrong whatever CUDA says (above).
            p.patched = p.route == 'drm' and not p.intel and p.cuda is True and a.arch != b.arch
            if p.route == 'drm' and not p.intel and p.cuda is True:
                p.route = 'p2p'
            p.test = p.vtest = None
            pairs.append(p)
    # Every pair that would have had CUDA P2P sits on two root ports of an Intel desktop CPU: the VRAMShare answer.
    intel_box = box != 'none' and not any(p.route == 'p2p' for p in pairs) and any(p.intel for p in pairs)
    if intel_box:
        box = 'none'
    # Every pair that is not through system RAM has CUDA P2P now across two generations: the patched-libcuda answer.
    if box == 'none' and any(p.patched for p in pairs) and all(p.route in ('p2p', 'ram') for p in pairs):
        box = 'p2p-patched'

    if args.test:
        dmabuf = DmabufCheck()
        number = {g.bdf: i for i, g in enumerate(sorted(listed, key=lambda g: g.bdf))}  # p2p_dmabuf's numbering
        for p in pairs:
            if p.cuda:
                try:
                    p.test = cuda.copy_check(p.a.cudev, p.b.cudev)
                except RuntimeError as e:
                    p.test = str(e)
            if p.route != 'drm' or not (p.a.listed and p.b.listed):
                continue
            if vramshare is False:
                p.vtest = 'VRAMShare\'s option is not loaded yet (below); run --test again once it is'
                continue
            # reads only where the fork may read across: two cards on CPU lanes, not an Intel desktop CPU
            reads = p.link == 'cpu' and not p.intel
            p.vtest = {}
            for owner, writer in ((p.a, p.b), (p.b, p.a)):
                r = dmabuf.one_way(owner, writer, number, reads)
                if isinstance(r, str):
                    p.vtest = r
                    break
                p.vtest[(writer, owner)] = r

    by_cudev = {g.cudev: g for g in listed}
    for p in pairs:
        a, b = p.a, p.b
        rel = 'same generation' if a.arch == b.arch else f'{a.arch} + {b.arch}'
        link = {'cpu': 'both on CPU lanes', 'same-chipset': 'both behind one chipset',
                'same-asmedia': 'both behind one ASMedia chip', 'same-switch': 'both behind one PCIe switch',
                'mixed': 'not both on CPU lanes'}[p.link]
        now = {True: 'yes', False: 'no', None: 'unknown'}[p.cuda]
        print(f'{a.label} + {b.label}: {rel}, {link}; CUDA P2P now: {now}' + (f' (nvidia-smi: {p.topo})' if p.topo else ''))
        if isinstance(p.test, str):
            print(f'    copy check failed to run: {p.test}')
        elif p.test:
            for (s, d), (wrong, gbs) in p.test.items():
                verdict = 'every byte right' if wrong == 0 else f'**{wrong} of {(64 << 20) // 4096} 4 KiB blocks WRONG**'
                print(f'    copy check {by_cudev[s].label} -> {by_cudev[d].label}: 64 MiB, {verdict}, {gbs:.2f} GB/s')
        words = (64 << 20) // 4
        if isinstance(p.vtest, str):
            print(f'    VRAMShare copy check not run: {p.vtest}')
        elif p.vtest:
            for (w, o), r in p.vtest.items():
                wrong, gbs = r['write']
                line = (f'    VRAMShare copy check {w.label} writes into {o.label}: 64 MiB, ' +
                        ('every word right' if not wrong else f'**{wrong} of {words} words WRONG**') + f', {gbs:.2f} GB/s')
                if 'read' in r:
                    wrong, gbs = r['read']
                    line += (f'; {w.label} reads it back: ' +
                             ('every word right' if not wrong else f'**{wrong} of {words} words WRONG**') +
                             f', {gbs:.2f} GB/s')
                print(line)
        vbad = isinstance(p.vtest, dict) and any(r['write'][0] for r in p.vtest.values())
        vread = isinstance(p.vtest, dict) and not vbad and any(r.get('read', (0, 0))[0] for r in p.vtest.values())
        if vbad:
            p.route = 'ram'
            print('    !! VRAMShare\'s copies between these two cards lose data. The NCCL fork checks every pair with '
                  'writes when it starts and sends a pair that fails through system RAM, so NCCL programs stay right, '
                  'at system RAM\'s speed.')
            fixes = []
            if any(g.iommu not in ('passthrough', 'off') for g in (a, b)):
                fixes.append('the IOMMU in passthrough mode (iommu=pt, below)')
            if p.link != 'cpu':
                fixes.append('both cards in slots wired to the CPU')
            print('    What to do: ' + ('; '.join(fixes) + '; run --test again after each change; still wrong: '
                                         if fixes else '') + 'open an issue with this output.')
        if vread:
            print('    !! Writes arrive, but reads across come back wrong. The fork may read across between two cards '
                  'on CPU lanes: start NCCL programs with NCCL_VRAMSHARE_AUTO_PULL=0 (every card writes), and open an '
                  'issue with this output.')
        bad = isinstance(p.test, dict) and any(w for w, _ in p.test.values())
        if bad:
            p.route = 'ram'
            print('    !! these two cards lose data between them, and nothing says so: NCCL takes CUDA P2P wherever the '
                  'driver offers it, so a program split across them can give wrong results without an error. Until it '
                  'is fixed, start such programs with NCCL_P2P_DISABLE=1 (through system RAM: slower, right).')
            fixes = []
            if any(g.iommu not in ('passthrough', 'off') for g in (a, b)):
                fixes.append('the IOMMU in passthrough mode (iommu=pt, below; it fixed this on Tesla P40s)')
            if p.link != 'cpu':
                fixes.append('both cards in slots wired to the CPU (two cards behind one chipset lost every word on '
                             'one board while nvidia-smi said OK)')
            fixes.append('run --test again after each change; still wrong: open an issue with this output')
            print('    What to do: ' + '; '.join(fixes) + '.')
        route = {
            'p2p': 'CUDA P2P (stock NCCL through VRAM)',
            'p2p-580': 'CUDA P2P on NVIDIA\'s driver 580 (two cards of one older generation)',
            'drm': 'VRAMShare + the NCCL fork, card to card' + (
                ' (writes only: this Intel desktop CPU passes writes between the cards, not reads; the fork from '
                'release .6 on checks the pair with writes and has each card write into the other; release .5 '
                'and older send this pair through system RAM)' if p.intel else
                ' (the fork will time both directions and most likely read across: both cards on CPU lanes;'
                ' in a job with a card behind a chipset every pair writes)'
                if p.link == 'cpu' else ' (write mode: a card is behind a chipset or switch)'),
            'ram': 'plain NCCL through system RAM' + (
                ': the data did not arrive, so neither P2P nor VRAMShare between these two' if bad or vbad else
                ': two cards behind one chipset got nothing through on an Intel Z390 and an AMD B550, with P2P or with '
                'VRAMShare (an AMD X570 passed, with P2P and with VRAMShare)'
                if p.link == 'same-chipset' else ': mining-board ASMedia switches carried no peer traffic'),
        }[p.route]
        print(f'    -> {route}')
        if p.patched:
            print('       (two generations, and CUDA offers peer access between them all the same: NVIDIA\'s own libcuda '
                  'refuses that, so a patched one is in place, such as aikitoria\'s patch-libcuda-p2p.py' +
                  ('' if isinstance(p.test, dict) else '; run with --test to check that the data arrives') + ')')
        if p.intel:
            print(f'       (no CUDA P2P here, on any driver: an Intel desktop CPU ({client}) passes writes from {a.root} to '
                  f'{b.root} but not reads, and CUDA\'s peer access needs both; the P2P guide\'s patched driver refuses '
                  f'the pair, TNS)')
            if p.cuda:
                print('    !! CUDA offers P2P between these two all the same (an older patched driver, or ForceP2P): '
                      'programs that read the other card\'s memory get wrong data without an error, and the copy check '
                      'does not see it. Start programs with NCCL_P2P_DISABLE=1 until the driver refuses the pair.')
        if p.route == 'p2p' and other_chips(p):
            print(f'       (two different chips, {a.chip} and {b.chip}: CUDA refuses peer access between them even where '
                  f'the driver offers it; the chip shim under "Your setup" makes them look alike to CUDA)')
        if p.route == 'drm' and not p.intel and old and a.arch not in OLD and b.arch not in OLD and (
                a.arch == b.arch or {a.arch, b.arch} == {'Turing', 'Ampere'}) and a.geforce and b.geforce:
            print(f'       (alone in a machine these two could have CUDA P2P with the P2P guide\'s patched driver; '
                  f'the {"/".join(old)} card here needs NVIDIA\'s closed driver)')

    # ------------------------------------------------------------------------------------------------ the answer
    routes = {p.route for p in pairs}
    known = [g for g in gpus if g.listed]
    small = [g for g in known if g.bar1 < g.vram]
    turing = [g for g in gpus if g.arch == 'Turing' and g.geforce]
    iommu_ok = all(g.iommu in ('passthrough', 'off') for g in gpus)
    iommu_line = (f'{mark(iommu_ok)} the IOMMU off or in passthrough mode (iommu=pt' +
                  (', with intel_iommu=on' if intel else '') + ')' +
                  ('' if iommu_ok else ': ' + ', '.join(f'{g.label} {g.iommu}' for g in gpus
                                                       if g.iommu not in ('passthrough', 'off'))))
    if not iommu_ok:
        opt = 'intel_iommu=on iommu=pt' if intel else 'iommu=pt'
        cmds.append(('the IOMMU in passthrough mode (the P2P guide, docs/procedure.md step 4)',
                     [f'sudo sed -i \'s/^GRUB_CMDLINE_LINUX_DEFAULT="\\(.*\\)"/GRUB_CMDLINE_LINUX_DEFAULT="\\1 {opt}"/\' '
                      '/etc/default/grub', 'sudo update-grub && sudo reboot']))
    bar_cmd = ('a BAR1 window as large as each card\'s memory',
               [f'# geforce-bar1-resize at every boot: {P2P_GUIDE}/blob/main/docs/procedure.md step 4b, or '
                f'{VRAMSHARE}/blob/main/docs/machine-setup.md step 3' +
                ('; the RTX 20 cards\' USB-C functions out first (scripts/gpu-usbc-off)' if turing else '')])
    p2p_pairs = [p for p in pairs if p.route in ('p2p', 'p2p-580')]
    all_p2p_now = all(p.cuda for p in p2p_pairs) if p2p_pairs else False
    print('\nYour setup')

    if box in ('p2p-mix', 'p2p-one', 'p2p-patched'):
        title = 'Full CUDA P2P across two generations' if box in ('p2p-mix', 'p2p-patched') else 'Full CUDA P2P'
        print(f'  {title}: CUDA reaches the other card\'s memory directly; every CUDA program (NCCL, PyTorch, '
              f'vLLM, llama.cpp) uses it.')
        lost = [p for p in pairs if isinstance(p.test, dict) and any(w for w, _ in p.test.values())]
        if lost:
            print(f'  The copy check found wrong data on {len(lost)} pair{"s" if len(lost) > 1 else ""}, marked !! above: '
                  f'that comes first.')
        elif all_p2p_now:
            print('  CUDA offers P2P between every pair already' +
                  (' and the copy check passed. It checks copies; the reads and writes that programs on the cards '
                   'make themselves (NCCL\'s way) are checked by tools/p2p_patterns r01 and r10.'
                   if args.test and all(isinstance(p.test, dict) for p in p2p_pairs)
                   else ', but the copy check could not run on every pair (above).'
                   if args.test and any(isinstance(p.test, str) for p in p2p_pairs)
                   else '. Run with --test to check that the data arrives.'))
        arch = next(iter(gens))
        if box == 'p2p-one' and arch in ('Pascal', 'Volta'):
            print(f'  {mark(loaded and not open_modules and branch == 580)} NVIDIA\'s own driver 580 (closed '
                  f'modules): nothing to patch, it does P2P for {arch} cards')
            print('  ' + iommu_line)
            print(f'  Guide: {P2P_GUIDE}/blob/main/docs/pascal-and-volta.md')
        elif box == 'p2p-one' and arch == 'Maxwell':
            print('  Two Maxwell cards: NVIDIA\'s closed driver; P2P between them was not tested by these projects. '
                  'Run with --test.')
        elif box == 'p2p-patched':
            print(f'  [done] a patched driver and libcuda: NVIDIA\'s own libcuda refuses peer access between two '
                  f'generations, and CUDA offers it here (aikitoria\'s open kernel modules with its '
                  f'patch-libcuda-p2p.py pair RTX 30, 40 and 50 cards: {AIKITORIA}). Not tested by these projects; '
                  f'a reader\'s RTX 5060 Ti + RTX 4060 Ti ran CUDA P2P and llama.cpp\'s tensor split on it.')
            print('  ' + iommu_line)
        else:
            print(f'  {mark(not small)} unlock BAR1 (each card\'s window at least as large as its memory): ' +
                  ('every card' if not small else ', '.join(f'{g.label} has {mib(g.bar1)}' for g in small)) +
                  f' ({P2P_GUIDE}/blob/main/docs/procedure.md, step 4b)')
            if small:
                cmds.append(bar_cmd)
            if turing:
                usb = [g for g in turing if g.usbc]
                print(f'  {mark(False if usb else (True if all(g.bar1 >= g.vram for g in turing) else None))} the '
                      f'USB-C hack for the RTX 20 card{"s" if len(turing) > 1 else ""} ({names(turing)}): remove the '
                      f'card\'s USB-C functions before the resize ({P2P_GUIDE}/blob/main/docs/turing.md)' +
                      (f'; still present on {names(usb)}' if usb else ''))
            pro = not any(g.geforce for g in gpus)
            same = [p for p in pairs if p.a.arch == p.b.arch and p.route == 'p2p']
            drv = all(p.cuda or (other_chips(p) and p.topo == 'read OK, write OK') for p in same) \
                if same and cuda else None
            if pro:
                print(f'  {mark(drv)} NVIDIA\'s own driver often offers P2P on these cards already; if not, the P2P '
                      f'guide\'s patched driver ({P2P_GUIDE})')
            elif arch == 'Blackwell':
                print(f'  {mark(drv)} NVIDIA\'s own driver (open modules) for RTX 50 P2P; 16 GB cards need static BAR1 '
                      f'({P2P_GUIDE}#which-path-is-yours)')
            else:
                base = loaded and open_modules and branch == 620
                print(f'  {mark(drv)} the P2P guide\'s patched driver, built on driver 620 with the open modules: '
                      f'{P2P_GUIDE}/blob/main/docs/procedure.md' +
                      ('' if drv or base else f'; driver {driver or "none"} ({mods} modules) is loaded now'))
                if not drv and not base:
                    other = [b for b in held_branches() if b != '620']
                    if other:
                        pat = other[0] if len(other) == 1 else '(' + '|'.join(other) + ')'
                        sel = f"dpkg -l | awk '/^(ii|hi)/ && $2 ~ /-{pat}/ {{print $2}}'"
                        out = f"$(dpkg -l | awk '/^(ii|hi)/ && $2 ~ /-{pat}/ {{print $2 \"-\"}}')"
                        lines = [f'# driver {"/".join(other)} is held: apt does not replace it by itself (step 3, '
                                 f'"Coming from another driver branch")'] + \
                                (['# a 615 boot install of this guide: step 17 first (p2p-fallback.sh --yes)']
                                 if '615' in other else []) + \
                                ['apt-mark showhold | tee ~/holds-before-620.txt',
                                 f'{sel} | xargs sudo apt-mark unhold',
                                 f'apt-get -s install nvidia-driver-620-open {out}   # look first: only -{pat} out, '
                                 f'only -620 in',
                                 f'sudo apt install -y nvidia-driver-620-open {out}',
                                 'sudo reboot']
                    else:
                        lines = ['sudo apt install -y nvidia-driver-620-open   # 620.73.04; from a held 615 see step 17',
                                 'sudo reboot']
                    cmds.append(('driver 620 with the open modules, the base of the P2P guide\'s patched driver '
                                 '(docs/procedure.md step 3; then its steps 4-16)', lines))
                optin = [g for g in gpus if getattr(g, 'geforce', False) and
                         (g.arch == 'Turing' or (g.arch == 'Ampere' and g.chip and g.chip != 'GA102'))]
                if optin:
                    params = sysread('/proc/driver/nvidia/params')
                    conf = '\n'.join(sysread(f) for f in sorted(glob.glob('/etc/modprobe.d/*.conf')))
                    done = all(opt_in_set(params, g.bdf) and opt_in_set(conf, g.bdf) for g in optin)
                    chips_in = ', '.join(sorted({g.chip or g.arch for g in optin}))
                    print(f'  {mark(done)} the opt-in for {names(optin)} ({chips_in}): RMDynBar1P2PEnable=1 switches '
                          f'P2P on for {"these cards" if len(optin) > 1 else "this card"}; P2P_ENABLE=1 sets it for the '
                          f'trial load (step 13), p2p-enable.sh for every boot after the integrity test '
                          f'({P2P_GUIDE}/blob/main/docs/procedure.md#cards-that-need-the-opt-in)')
            shim = [p for p in pairs if p.route == 'p2p' and other_chips(p)]
            if box == 'p2p-one' and shim:
                chips = sorted({g.chip for p in shim for g in (p.a, p.b)})
                if len(chips) == 2:  # the shim maps one chip: the one fewer cards carry, onto the other
                    have = [g.chip for g in gpus]
                    to = sorted(chips, key=lambda c: (-have.count(c), c))[0]  # a tie: onto the larger chip, as tested
                    fr = chips[0] if to == chips[1] else chips[1]
                    how = (f'P2P_CHIP_IMPL_MAP=0x{SHIM_ARCH[arch]:x}:0x{chip_impl(fr):x}:0x{chip_impl(to):x} '
                           f'LD_PRELOAD=/path/to/libchipid-shim.so in front of each CUDA program ({fr} seen as {to})')
                else:
                    how = ('it maps one chip onto another, and this set has three; P2P_CHIP_IMPL_VERBOSE=1 shows the '
                           'numbers')
                print(f'  {mark(all(p.cuda for p in shim) if cuda else None)} the chip shim for two different '
                      f'{arch} chips ({" + ".join(chips)}): CUDA pairs a chip only with itself; {how} '
                      f'({P2P_GUIDE}/blob/main/docs/procedure.md#t5-cuda-and-the-integrity-test); then check the data '
                      f'with the integrity test')
            if box == 'p2p-mix':
                mixp = [p for p in pairs if p.a.arch != p.b.arch and p.route == 'p2p']
                print(f'  {mark(all(p.cuda for p in mixp) if mixp and cuda else None)} the shim: a patched copy of '
                      f'libcuda so CUDA pairs a Turing card with an Ampere one ({P2P_GUIDE}/blob/main/docs/'
                      f'mixed-generations.md)')
            print('  ' + iommu_line)
            if arch in ('Ada', 'Hopper'):
                print(f'  {arch}: see the P2P guide\'s table for these cards (RTX 40: P2P opt-in per card).')
        print('  then stock NCCL, through VRAM: PyTorch\'s and vLLM\'s own NCCL use P2P by themselves '
              '(NCCL_DEBUG=INFO says "via P2P").' + (' On an Intel CPU set NCCL_P2P_LEVEL=PHB.' if intel else
                                                   ' With three or more cards on an AMD CPU set NCCL_P2P_LEVEL=PHB '
                                                   '(one socket; SYS across sockets), or NCCL stays in host memory.'
                                                   if len(gpus) >= 3 else ''))
        for line in nccl_tip_lines(gpus, intel):
            print(line)
        for p in pairs:
            if p.intel and p.route == 'drm':
                print(f'  [!] {p.a.label} + {p.b.label}: no CUDA P2P in these slots (an Intel desktop CPU, above): NCCL '
                      f'goes through system RAM between them, or VRAMShare\'s route ({VRAMSHARE})')
    else:
        if intel_box:
            print(f'  No CUDA P2P in these slots, on any driver: this Intel desktop CPU does not pass reads between its '
                  f'root ports (above). The driver does not refuse cards below one PCIe switch, the switch in a CPU slot '
                  f'(not tried on an Intel desktop CPU yet; {P2P_GUIDE}/blob/main/docs/boards.md).')
        else:
            pair_names = lambda ps: ', '.join(f'{p.a.label} + {p.b.label}' for p in ps)
            p2p_now = [p for p in pairs if p.route == 'p2p']  # CUDA offers P2P now (above)
            split = [p for p in pairs if p.intel and p.route == 'drm']  # two root ports of an Intel desktop CPU
            gens2 = [p for p in pairs if p.route == 'drm' and not p.intel and p.a.arch != p.b.arch]
            if p2p_now:
                print(f'  CUDA P2P now between {pair_names(p2p_now)}' +
                      (' (two generations: through a patched libcuda, above)' if any(p.patched for p in p2p_now)
                       else '') + '; stock NCCL uses it by itself.')
            if old:
                print(f'  CUDA P2P is impossible for {"the other pairs" if p2p_now else "these cards"} (a Volta, '
                      f'Pascal or Maxwell card next to a newer one: those need NVIDIA\'s closed driver, which the P2P '
                      f'patch cannot change).')
            elif gens2:
                rest = 'these cards' if not p2p_now and not split else pair_names(gens2)
                rtx20 = [g for g in gpus if g.arch == 'Turing' and any(g in (p.a, p.b) for p in gens2)]
                print(f'  No CUDA P2P between {rest} now: NVIDIA\'s own libcuda refuses peer access between two '
                      f'generations. A patched driver and libcuda lift that for RTX 30, 40 and 50 cards: aikitoria\'s '
                      f'open kernel modules with its patch-libcuda-p2p.py ({AIKITORIA}; not tested by these projects, a '
                      f'reader\'s RTX 5060 Ti + RTX 4060 Ti ran CUDA P2P on it).' +
                      (f' It does not cover RTX 20 cards ({names(rtx20)}).' if rtx20 else '') +
                      (' Or VRAMShare, below, which leaves libcuda as NVIDIA ships it.' if 'drm' in routes else ''))
            if split:
                print(f'  No CUDA P2P between {"these cards" if not (p2p_now or gens2 or old) else pair_names(split)}, '
                      f'on any driver: this Intel desktop CPU does not pass reads between its root ports (above).')
        intel_drm = any(p.intel and p.route == 'drm' for p in pairs)
        if 'drm' in routes:
            print('  VRAMShare + the NCCL fork: each card copies straight into (or reads straight from) the other\'s '
                  'memory through a dma-buf; NCCL programs use it through the fork, a drop-in libnccl.so.2.')
            drm = [p for p in pairs if p.route == 'drm']
            if args.test and drm and all(isinstance(p.vtest, dict) for p in drm):
                print('  VRAMShare\'s copy check passed on ' + ('the pair' if len(drm) == 1 else f'all {len(drm)} pairs') +
                      ' (above).')
            elif args.test and any(isinstance(p.vtest, str) for p in drm):
                print('  VRAMShare\'s copy check did not run on every pair (above).')
            elif not args.test and vramshare is not False:
                print('  Run with --test to check that the data arrives through VRAMShare.')
            # Ada, Hopper and Blackwell cards: VRAMShare ran on one Ada card only (docs/compatibility.md)
            new = [arch for arch in ('Ada', 'Hopper', 'Blackwell')
                   if any(arch in (p.a.arch, p.b.arch) for p in pairs if p.route == 'drm')]
            if new:
                print(f'  Not tested by these projects: VRAMShare has not run on {" or ".join(new)} cards' +
                      (', except one reader\'s RTX 4090 + RTX 3060 (it worked; behind an AM5 chipset, slower than '
                       'system RAM)' if 'Ada' in new else '') +
                      f'. How it goes on yours helps the next owner: {VRAMSHARE}/issues')
            if intel_drm:
                print('  On this Intel desktop CPU the cards only write into each other (reads across come back wrong); '
                      'the NCCL fork does that by itself from release .6 on. Measured on a Core i9-10900KF with an '
                      'RTX 3060 + RTX 3090 (PCIe 3.0 x8 each): NCCL all-reduce 1.5x faster than through system RAM '
                      '(6.0 against 4.0 GB/s), llama.cpp\'s tensor split +7 % on prompts and +5 % on generation, GPT '
                      f'training +6.5 %. The steps for such a machine: {VRAMSHARE}/blob/main/docs/intel.md; how it '
                      f'went on yours: {VRAMSHARE}/issues')
            print(f'  {mark(not small and not unlisted)} unlock BAR1 where the card allows it (each card\'s window at '
                  f'least as large as its memory): ' +
                  ('every card' if not small and not unlisted else ', '.join(
                      [f'{g.label} has {mib(g.bar1)}' for g in small] + [f'{g.label} unknown (not running)'
                                                                         for g in unlisted])) +
                  f' ({VRAMSHARE}/blob/main/docs/machine-setup.md, step 3; the fork also ran with 256 MiB windows)')
            if small:
                cmds.append(bar_cmd)
            usb = [g for g in turing if g.usbc]
            if [g for g in turing if not g.listed or g.bar1 < g.vram]:
                print(f'  {mark(False if usb else None)} before that, the USB-C hack for the RTX 20 card'
                      f'{"s" if len(turing) > 1 else ""} ({names(turing)}): VRAMShare\'s scripts/gpu-usbc-off removes '
                      f'the USB-C functions that block the resize' + (f'; still present on {names(usb)}' if usb else ''))
            print('  ' + iommu_line + f' ({VRAMSHARE}/blob/main/docs/machine-setup.md, step 2)')
            page = 'volta-dmabuf.md' if old else 'dmabuf-drivers.md' if branch == 590 else 'dmabuf-615.md'
            branch_ok = (loaded and not open_modules and branch == 580) if old else (branch in (580, 590, 595, 615, 620))
            print(f'  {mark(vramshare)} VRAMShare: one nvidia-drm option, peer_vidmem_dmabuf=1, on NVIDIA\'s ' +
                  ('closed driver 580 (Volta, Pascal and Maxwell need it)' if old else 'driver 580, 590, 595, 615 or 620') +
                  f' ({VRAMSHARE}/blob/main/docs/{page})' +
                  ('' if branch_ok else f'; driver {driver or "none"} ({mods} modules) is loaded now'))
            if bootopt['how'] == 'p2p':  # VRAMShare rides on the P2P guide's boot install; vramshare-boot must not go beside it
                print(f'  {"[done]" if bootopt["on"] else "[optional]"} VRAMShare\'s nvidia-drm at every boot: through the '
                      f'P2P guide\'s boot install, its build with VRAMShare\'s change '
                      f'({P2P_GUIDE}/blob/main/docs/procedure.md, step 16c; not vramshare-boot beside it)' +
                      ('; installed but not loaded yet: reboot' if bootopt['on'] and vramshare is False else
                       '; the option is not set: echo \'options nvidia-drm peer_vidmem_dmabuf=1\' | sudo tee '
                       '/etc/modprobe.d/vramshare.conf' if bootopt['has'] and not bootopt['sets'] else
                       '; its nvidia-drm has no VRAMShare change: rebuild it with the change (step 16c)'
                       if not bootopt['has'] else ''))
            else:
                print(f'  {"[done]" if boot else "[optional]"} VRAMShare\'s nvidia-drm at every boot: its scripts/vramshare-boot '
                      f'builds it, installs it next to the stock one and keeps it in step with kernel and driver updates '
                      f'({VRAMSHARE}/blob/main/docs/boot-install.md)' +
                      ('; installed but not loaded yet: reboot' if boot and vramshare is False else
                       '; installed, but not for this kernel: sudo vramshare-boot check' if boot is False else ''))
            noaccess = [g for g in gpus if g.render is False]
            render_ok = False if noaccess else (True if all(g.render for g in known) else None)
            root = os.geteuid() == 0
            print(f'  {mark(None if root else render_ok)} every process can open its card\'s render node '
                  f'(/dev/dri/renderD*): the user in the render group' +
                  (f'; this user cannot open {names(noaccess)}\'s' if noaccess and not root else '') +
                  ('; run this as the user who runs the programs to check' if root else ''))
            if noaccess and not root:
                cmds.append(('the render group (the NCCL fork needs each process to open its card\'s render node)',
                             ['sudo usermod -aG render $USER   # then log out and in again']))
            fork = find_fork()
            print(f'  {mark(bool(fork))} the NCCL fork, built for your cards (' +
                  (f'release .6 or newer: {VRAMSHARE}/blob/main/docs/intel.md, step 3; release .5 and older send '
                   f'this pair through system RAM' if intel_drm else f'{VRAMSHARE}/blob/main/docs/nccl.md, step 1') +
                  ')' + (f': {fork} (from LD_PRELOAD / LD_LIBRARY_PATH)' if fork else '') + ', then:')
            print('            # release .7 and newer: nothing to set, the fork turns VRAMShare on by itself where '
                  'VRAMShare\'s option is loaded' + (' and writes card to card (direct mode) on this Intel desktop CPU'
                                                     if intel_drm else ', with direct mode on drivers 580 (closed), 615 '
                                                                       'and 620'))
            if intel_drm:
                print('            export NCCL_VRAMSHARE_TRANSPORT=1   # release .6 only')
            else:
                print('            export NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304   # release .6 and older')
                print('            export NCCL_VRAMSHARE_DIRECT=1     # release .6 and older, drivers 580 (closed) and 615: small calls card to card too')
            print('            export LD_PRELOAD=<fork>/build/lib/libnccl.so.2   # PyTorch and vLLM bring their own NCCL')
            print('            export VLLM_NCCL_SO_PATH=$LD_PRELOAD                # vLLM only')
            print('  The fork checks every pair before using it (a pair that fails goes through system RAM) and picks '
                  'read or write mode by itself (read mode only when every pair of the job\'s cards reads faster); '
                  'NCCL_DEBUG=INFO says "via VRAM" and what it chose.')
            print(f'  Or, for PyTorch and vLLM with NVIDIA\'s own NCCL (no fork): VRAMShare\'s CUDA layer, one library '
                  f'first in LD_LIBRARY_PATH ({VRAMSHARE}/blob/main/docs/cuda-layer.md); NCCL_DEBUG=INFO says '
                  f'"via P2P/CUMEM". The fork stays faster for llama.cpp\'s prompts on slow slots.' +
                  (' On this Intel desktop CPU: only the layer from 2026-12-15 on (older ones read across here and '
                   'copied wrong data between the cards), and NCCL_P2P_LEVEL=SYS (NVIDIA\'s NCCL keeps P2P off through '
                   'an Intel CPU by itself).' if intel_drm else ''))
        for p in pairs:
            if p.route == 'p2p-580':
                print(f'  {p.a.label} + {p.b.label} ({p.a.arch}): CUDA P2P on NVIDIA\'s 580 with the IOMMU in '
                      f'passthrough mode; NCCL takes P2P there by itself, the fork\'s transport for the rest.')
        if routes == {'ram'}:
            print('  Plain NCCL through system RAM: no faster route between these cards.')
    for p in pairs:
        if p.route == 'ram' and len(routes) > 1:
            print(f'  {p.a.label} + {p.b.label}: through system RAM (above).')

    # ------------------------------------------------------------------------------------------------ notes
    notes = []
    if 'Volta' in gens and 'drm' in routes:
        notes.append('Training with a Tesla V100 (PyTorch DDP) through the fork: set CUDA_DEVICE_MAX_CONNECTIONS=1.')
    if 'Volta' in gens:
        notes.append('vLLM on a V100: its own builds have no Volta code; it runs through volta-forever '
                     '(github.com/nbald/volta-forever)' +
                     (' beside a newer card: built from its main (since c37caa2), every card in one process '
                      '(VF_AUDIT_MAP=libnccl.so.2=<the NCCL> vf vllm serve ... --tensor-parallel-size N); its release '
                      'v0.1.6 breaks cuBLAS on the newer card, so with it one process per card: tools/vllm-volta '
                      '(next to this script) starts them, for vllm serve or your own program.'
                      if len(gens) > 1 else ': vf vllm serve ...'))
    if [a for a in gens if a in ('Pascal', 'Maxwell')]:
        notes.append('No vLLM on Pascal or Maxwell cards (not even through volta-forever, which is for Volta): llama.cpp.')
    if {'Turing', 'Ampere'} <= gens:
        notes.append('vLLM on an RTX 20 + RTX 30 pair: --attention-backend TRITON_ATTN --dtype float16 (FlashAttention '
                     'needs Ampere; Turing has no bf16).')
    chip = [g for g in gpus if g.place == 'chipset']
    if len(chip) == 1:
        notes.append(f'{chip[0].label} is behind the chipset: fine on its own, but a second card behind the same '
                     f'chipset could not reach it (with P2P or with VRAMShare): put more cards on CPU lanes.')
    for g in gpus:
        if g.arch == 'Volta' and g.place == 'chipset' and len(gpus) > 1:
            notes.append(f'{g.label} ({g.name}) is a Volta card behind the chipset: a Tesla V100 there can freeze '
                         f'(Xid 62) when another card reads its memory through VRAMShare while a program starts or stops '
                         f'on it. Put it in a CPU slot, or let the other cards only write into it '
                         f'({VRAMSHARE}/blob/main/docs/troubleshooting.md'
                         f'#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory).')
    if any(g.bar1 and g.bar1 < 256 << 20 for g in gpus):
        notes.append('A BAR1 window below 256 MiB: check Above 4G Decoding in the BIOS.')
    if notes:
        print('\nNotes')
        for n in notes:
            print(f'  - {n}')
    print_cmds(cmds, ubuntu)
    if args.report:
        print_report(gpus, pairs, driver, open_modules, drv_cuda, vramshare, boot, args.test, others)
    print(f'\nThe same questions as a picture: {VRAMSHARE}#which-setup-for-your-cards. Something wrong with VRAMShare? '
          f'{VRAMSHARE}/issues, and plain NCCL through system RAM meanwhile: slower, never wrong.')
    return 1 if any(isinstance(p.test, dict) and any(w for w, _ in p.test.values()) for p in pairs) else 0


VENDORS = (('micro-star', 'msi'), ('asustek', 'asus'), ('gigabyte', 'gigabyte'), ('asrock', 'asrock'),
           ('supermicro', 'supermicro'), ('dell', 'dell'), ('hewlett', 'hp'), ('hp', 'hp'), ('lenovo', 'lenovo'),
           ('biostar', 'biostar'), ('evga', 'evga'), ('huananzhi', 'huananzhi'), ('jginyue', 'jginyue'))


def slug(text):
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def cpu_slug(model, sockets):
    """'AMD Ryzen 9 3900X 12-Core Processor' -> ryzen9-3900x, 'Intel(R) Xeon(R) CPU E5-2690 v4 @ 2.60GHz' with two
    sockets -> 2x-xeon-e5-2690v4: the reports/ folder's naming (reports/TEMPLATE.md)."""
    m = re.sub(r'\((R|TM)\)|@.*|\b\d+-Cores?\b|\bProcessor\b|\bCPU\b|\b\d+th Gen\b|\bAMD\b|\bIntel\b', ' ', model)
    m = re.sub(r'\bRyzen (\d)\b', r'Ryzen\1', m)
    m = re.sub(r'\bRyzen Threadripper\b', 'Threadripper', m)
    m = re.sub(r'\s+v(\d)\b', r'v\1', m)
    s = slug(m) or 'cpu'
    return f'{sockets}x-{s}' if sockets > 1 else s


def board_slug(vendor, name):
    v = next((short for key, short in VENDORS if key in vendor.lower()), slug(vendor.split()[0]) if vendor else '')
    n = re.sub(r'\(MS-\w+\)|\bInc\b|\bCo\b|\bLtd\b', ' ', name)
    return '-'.join(x for x in (v, slug(n)) if x) or 'board'


def card_slug(g):
    """'GA102 [GeForce RTX 3090]' -> rtx3090, with where it sits when that is not a CPU-lane slot."""
    m = re.search(r'\[([^\]]+)\]', g.name)
    s = re.sub(r'\b(GeForce|NVIDIA|Lite Hash Rate|PCIe|Rev\. \w+)\b', ' ', m.group(1) if m else g.name)
    s = re.sub(r'\b(RTX|GTX|GT)\s+(\d{3,4})\s*(Ti|SUPER)?\b',
               lambda x: (x.group(1) + x.group(2) + (x.group(3) or '')).lower(), s, flags=re.I)
    s = slug(s) or 'gpu'
    if g.place == 'chipset':
        return s + '-chipset'
    if g.place in ('switch', 'asmedia'):
        sw = re.search(r'\b(PEX\s*\d{4,5}|ASM\d{4}\w?|PM\d{4}|PCI\d{4})', g.via or '', re.I)
        return s + '-' + (slug(sw.group(1)).replace('-', '') if sw else 'switch')
    return s


def print_report(gpus, pairs, driver, open_modules, drv_cuda, vramshare, boot, tested, others=()):
    """The machine as a report in the reports/ folder's shape (reports/TEMPLATE.md), for an issue. Only what the
    machine says about itself: card models, slots, board model, CPU model, versions. No serial numbers, host names or
    user names. Other makers' cards (read_others) by their chip, with their model left to fill in."""
    dmi = lambda f: sysread(f'/sys/class/dmi/id/{f}')
    info = sysread('/proc/cpuinfo')
    cpu = next((l.split(':', 1)[1].strip() for l in info.splitlines() if l.startswith('model name')), 'CPU ?')
    sockets = len({l.split(':', 1)[1].strip() for l in info.splitlines() if l.startswith('physical id')}) or 1
    mem = re.search(r'MemTotal:\s+(\d+)', sysread('/proc/meminfo'))
    osname = next((l.split('=', 1)[1].strip('"') for l in sysread('/etc/os-release').splitlines()
                   if l.startswith('PRETTY_NAME=')), 'Linux')
    board = ' '.join(x for x in (dmi('board_vendor'), dmi('board_name')) if x) or 'board ?'
    bios = ' '.join(x for x in (dmi('bios_version'), dmi('bios_date')) if x)
    cards = '; '.join(f'{g.label} {g.name} {mib(g.vram) if g.vram else ""}, {where(g)}'
                      f'{", " + g.link if g.link else ""}' for g in gpus) + \
        ''.join(f'; {who} {name} at {bdf} [its model, memory and slot]' for bdf, who, name in others)
    behind = [f'{g.label} {where(g)}' for g in gpus if g.place in ('switch', 'asmedia')]
    order = sorted(gpus, key=lambda g: g.place != 'cpu')          # CPU-lane cards first
    fields, seen = [], []
    for g in order:
        c = card_slug(g)
        if c in seen:
            continue
        seen.append(c)
        n = sum(1 for h in gpus if card_slug(h) == c)
        fields.append(f'{n}x-{c}' if n > 1 else c)
    fields += [f'[{who.lower()}-card]' for _, who, _ in others]
    fname = '_'.join([cpu_slug(cpu, sockets), board_slug(dmi('board_vendor'), dmi('board_name'))] + fields) + '.md'
    print('\nReport for an issue (paste everything below; fill in the lines in [brackets]):\n')
    print(f'Suggested file name: reports/{fname} (check the board\'s name, and add -splitter, -riser, -oculink or -m2 '
          f'to a card that sits on one' + (', and write each [...-card] as its model, e.g. rx6800xt or arc-b580'
                                          if others else '') + ')\n')
    print(f'# {", ".join(sorted({g.name.replace("NVIDIA ", "") for g in gpus}) + [f"[the {who} card]" for _, who, _ in others])}, {board} '
          f'([works | works with limits | does not work])\n')
    print('**In short:** [what you ran, and what you saw: faster, slower, the same, an error]\n')
    print('| | |\n|---|---|')
    print('| Result | [works | works with limits | does not work] |')
    print(f'| CPU | {cpu}{f", {sockets} sockets" if sockets > 1 else ""} |')
    print(f'| Board | {board}{" (BIOS " + bios + ")" if bios else ""}, [its chipset, e.g. B550], '
          f'{round(int(mem.group(1)) / 1048576) if mem else "?"} GB RAM; IOMMU '
          f'{", ".join(sorted({g.iommu for g in gpus}))} |')
    print(f'| Cards | {cards} |')
    print(f'| Switches, splitters, cables | {"; ".join(behind) + "; " if behind else ""}'
          f'[none, or which card sits on a PCIe splitter (bifurcation), a riser, an OCuLink cable or an M.2 adapter] |')
    print(f'| Software | {osname}, kernel {os.uname().release}, NVIDIA driver {driver or "not loaded"}'
          f'{" (open kernel modules)" if open_modules else " (closed kernel modules)" if driver else ""}'
          f'{", CUDA " + ver(drv_cuda) if drv_cuda else ""}; VRAMShare\'s option '
          f'{"loaded" if vramshare else "not known (run as root)" if vramshare is None else "not loaded"}'
          f'{", installed for every boot" if boot else ""}; [BIOS settings you changed: Above 4G Decoding, '
          f'Resizable BAR, the slot\'s bifurcation] |')
    print(f'| Who, when | [your GitHub name, or "anonymous"], {time.strftime("%Y-%m-%d")} |\n')
    print('**Result:**\n')
    for p in pairs:
        now = {True: 'yes', False: 'no', None: 'unknown'}[p.cuda]
        line = f'- {p.a.label} + {p.b.label}: CUDA P2P now {now}' + (f' (nvidia-smi: {p.topo})' if p.topo else '')
        if isinstance(p.test, dict):
            line += '; copy check ' + ', '.join(
                f'{"every byte right" if w == 0 else str(w) + " 4 KiB blocks WRONG"} at {gbs:.2f} GB/s'
                for (w, gbs) in p.test.values())
        elif isinstance(p.test, str):
            line += f'; copy check failed to run: {p.test}'
        elif not tested and p.cuda:
            line += '; copy check not run (--test)'
        if isinstance(p.vtest, dict):
            line += '; VRAMShare copy check ' + ', '.join(
                f'{w.label} into {o.label} ' + ' and back '.join(
                    f'{"every word right" if r[k][0] == 0 else str(r[k][0]) + " words WRONG"} at {r[k][1]:.2f} GB/s'
                    for k in ('write', 'read') if k in r) for (w, o), r in p.vtest.items())
        elif isinstance(p.vtest, str):
            line += f'; VRAMShare copy check not run: {p.vtest}'
        print(line)
    print('- [your program, its settings, and its numbers: tokens per second, ms per step, with and without]\n')
    print('**On the way:** [what went wrong before it worked, with the error line]\n')
    print('**Not tested:** [what you did not try]')


def print_cmds(cmds, ubuntu):
    if not cmds:
        return
    print('\nCommands for what is left' + (' (Ubuntu; run them yourself, one at a time)' if ubuntu else
                                          ' (Ubuntu\'s package names: use your distribution\'s)'))
    seen = set()
    for title, lines in cmds:
        if title in seen:
            continue
        seen.add(title)
        print(f'  # {title}')
        for line in lines:
            print(f'    {line}')


if __name__ == '__main__':
    sys.exit(main())
