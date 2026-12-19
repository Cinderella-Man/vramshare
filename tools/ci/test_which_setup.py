#!/usr/bin/env python3
"""which-setup.py on made-up machines, with assertions: what each machine must be told, and what it must not be told.

Nothing is read from the machine the test runs on. The cards, sysfs, /proc, nvidia-smi and libcuda are fakes, and every
file, directory listing, command and library that which-setup.py would open goes through a guard instead: a read that no
fake answers fails the test. So it runs the same on a laptop, a GPU machine or GitHub's runners.

  python3 tools/ci/test_which_setup.py            (or: python3 -m unittest discover -s tools/ci)
  python3 tools/ci/test_which_setup.py --show     prints what each machine is told, to read or to write a new case
"""
import contextlib
import importlib.util
import io
import os
import sys
import unittest

# WHICH_SETUP=path runs the cases on another copy of the script (an older one, to see a case fail)
SCRIPT = os.environ.get('WHICH_SETUP') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                                                       'which-setup.py')

AMD = 'vendor_id\t: AuthenticAMD\ncpu family\t: 25\nmodel\t\t: 33\nmodel name\t: AMD Ryzen 9 5900X'
INTEL = 'vendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 165\nmodel name\t: Intel Core i9-10900KF'
XEON = 'vendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 79\nmodel name\t: Intel Xeon E5-2699 v4'
OPEN620 = 'NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.73.04  Release Build'
CLOSED580 = 'NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.105.08  Release Build'

# model: (name, compute capability, MiB, chip)
MODELS = {
    '5060ti': ('NVIDIA GeForce RTX 5060 Ti', (12, 0), 16311, 'GB206'),
    '4060ti': ('NVIDIA GeForce RTX 4060 Ti', (8, 9), 16380, 'AD106'),
    '4090': ('NVIDIA GeForce RTX 4090', (8, 9), 24564, 'AD102'),
    '3090': ('NVIDIA GeForce RTX 3090', (8, 6), 24576, 'GA102'),
    '3060': ('NVIDIA GeForce RTX 3060', (8, 6), 12288, 'GA106'),
    '2060': ('NVIDIA GeForce RTX 2060', (7, 5), 6144, 'TU106'),
    '1070ti': ('NVIDIA GeForce GTX 1070 Ti', (6, 1), 8192, 'GP104'),
}


OPT = {'/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf': 'Y'}  # VRAMShare's option loaded


def machine(models, cpu=AMD, driver=OPEN620, peer=True, switch=(), copy_bad=(), files=None, others=(), vcheck=None):
    """A made-up machine: the cards in CPU slots of their own root ports, except the indexes in `switch`, which sit
    below one PCIe switch in one root port. `peer`: what CUDA answers for every pair. `copy_bad`: pairs (a, b) whose
    copy check comes back with wrong bytes. `files`: more files the machine has (path: text), such as modprobe.d's.
    `others`: graphics of other makers, (kind, bdf, what lspci names it) with kind amd, intel, amd-igpu (an AMD
    processor's integrated graphics: a processor function, vendor 1022, in the same slot) or intel-igpu. `vcheck`:
    what VRAMShare's copy check (p2p_dmabuf) gives, {'write': pairs (writer, owner) with wrong words, 'read': ...},
    or a string: why it did not run."""
    cards = []
    for i, m in enumerate(models):
        name, cc, mb, chip = MODELS[m]
        c = {'name': name, 'cc': cc, 'mib': mb, 'chip': chip, 'bdf': f'0000:{0x10 + i:02x}:00.0'}
        if i in switch:
            c.update(root='0000:00:01.0', place='switch', via='PLX Technology PEX 8747', bridge='0000:0f:00.0')
        else:
            c.update(root=f'0000:00:{i + 2:02x}.0', place='cpu', via='', bridge=None)
        cards.append(c)
    pci = {c['bdf']: ('0x10de', '0x030000', '0x2204', c['name']) for c in cards}
    for kind, bdf, name in others:
        pci[bdf] = ('0x1002' if kind.startswith('amd') else '0x8086', '0x030000', '0x73bf', name)
        if kind == 'amd-igpu':
            pci[bdf[:-1] + '2'] = ('0x1022', '0x108000', '0x1649', 'Advanced Micro Devices, Inc. [AMD] PSP/CCP')
    return {'cards': cards, 'cpu': cpu, 'driver': driver, 'peer': peer, 'copy_bad': set(copy_bad),
            'files': dict(files or {}), 'pci': pci, 'vcheck': {} if vcheck is None else vcheck}


class Guarded:
    """Stands in for a module of the standard library inside which-setup.py: names listed in `fakes` answer as given,
    every other attribute is the real one."""
    def __init__(self, real, **fakes):
        self._real, self._fakes = real, fakes

    def __getattr__(self, name):
        return self._fakes[name] if name in self._fakes else getattr(self._real, name)


def run(m, argv=()):
    """which-setup.py's main() on machine m: (what it printed, its exit code, the reads no fake answered)."""
    spec = importlib.util.spec_from_file_location('which_setup', SCRIPT)
    ws = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ws)
    cards, unfaked = m['cards'], []
    vendor = 0x8086 if 'Intel' in m['cpu'] else 0x1022

    def miss(what, default):
        def f(*a, **k):
            unfaked.append((what, a[:1]))
            return default
        return f

    def guarded_open(path, *a, **k):
        unfaked.append(('open', (path,)))
        raise FileNotFoundError(path)

    def raise_os(*a, **k):
        unfaked.append(('exec', a[:1]))
        raise OSError('not on a test run')

    def glob(pattern):
        if pattern == '/etc/modprobe.d/*.conf':
            return sorted(f for f in m['files'] if f.startswith('/etc/modprobe.d/') and f.endswith('.conf'))
        if pattern == '/sys/bus/pci/devices/*':
            return sorted(f'/sys/bus/pci/devices/{b}' for b in m['pci'])
        return miss('glob', [])(pattern)

    ws.open = guarded_open
    ws.glob = Guarded(ws.glob, glob=glob)
    ws.shutil = Guarded(ws.shutil, which=miss('which', None))
    ws.subprocess = Guarded(ws.subprocess, run=raise_os, Popen=raise_os, check_output=raise_os)
    ws.ctypes = Guarded(ws.ctypes, CDLL=raise_os)
    path = Guarded(os.path, exists=miss('exists', False), isdir=miss('isdir', False), isfile=miss('isfile', False),
                   realpath=lambda p, *a, **k: p, islink=miss('islink', False))
    ws.os = Guarded(os, path=path, environ={}, access=lambda p, mode: True, geteuid=lambda: 1000,
                    listdir=miss('listdir', []), readlink=miss('readlink', ''))

    def read_gpus():
        out = []
        for i, c in enumerate(cards):
            g = ws.Gpu()
            g.index, g.name, g.vram, g.driver = i, c['name'], c['mib'] << 20, m['driver'].split()[-3]
            g.bdf, g.cc, g.listed, g.label = c['bdf'], c['cc'], True, f'GPU {i}'
            out.append(g)
        return out

    def read_pci(g):
        c = cards[g.index]
        g.root, g.place, g.via, g.root_vendor = c['root'], c['place'], c['via'], vendor
        g.group = (c['root'], c['bridge']) if c['bridge'] else None
        g.link = 'PCIe 4.0 x8'
        g.bar1 = 256 << 20 if g.cc < (7, 5) else g.vram
        g.iommu, g.usbc, g.geforce, g.render = 'passthrough', [], True, True

    def peer(a, b):
        p = m['peer']
        return p(cards[a]['bdf'], cards[b]['bdf']) if callable(p) else p

    class FakeCuda:
        def devices(self):
            return {c['bdf']: (i, c['cc']) for i, c in enumerate(cards)}

        def driver_cuda(self):
            return (13, 5) if '620' in m['driver'] else (13, 0)

        def can_access(self, a, b):
            return peer(a, b)

        def copy_check(self, a, b, nbytes=64 << 20, rounds=5):
            bad = (a, b) in m['copy_bad'] or (b, a) in m['copy_bad']
            return {(a, b): (4096 if bad else 0, 13.2), (b, a): (0, 14.3)}

    class FakeDmabuf:
        def one_way(self, owner, writer, number, reads):
            v = m['vcheck']
            if isinstance(v, str):
                return v
            key = (number[writer.bdf], number[owner.bdf])
            r = {'write': (16777216 if key in v.get('write', ()) else 0, 9.81)}
            if reads:
                r['read'] = (16777216 if key in v.get('read', ()) else 0, 12.04)
            return r

    sysfs = {'/proc/driver/nvidia/version': m['driver'], '/proc/cpuinfo': m['cpu'], '/etc/os-release': 'ID=ubuntu',
             **m['files']}
    for b, (ven, cls, dev, _) in m['pci'].items():
        sysfs.update({f'/sys/bus/pci/devices/{b}/vendor': ven, f'/sys/bus/pci/devices/{b}/class': cls,
                      f'/sys/bus/pci/devices/{b}/device': dev})
    ws.not_linux = lambda: ''
    ws.read_gpus = read_gpus
    ws.read_unlisted = lambda listed: []
    ws.read_pci = read_pci
    ws.sysread = lambda p, default='': sysfs.get(p, default)
    ws.vramshare_boot = lambda: None
    ws.boot_option = lambda: {'on': False, 'has': False, 'sets': False, 'how': ''}
    ws.topo_p2p = lambda: {(i, j): {'r': 'OK' if peer(i, j) else 'NS', 'w': 'OK' if peer(i, j) else 'NS'}
                           for i in range(len(cards)) for j in range(len(cards)) if i != j}
    ws.Cuda = FakeCuda
    ws.DmabufCheck = FakeDmabuf
    ws.chip_of = lambda bdf: next(c['chip'] for c in cards if c['bdf'] == bdf)
    ws.find_toolkits = lambda: []
    ws.held_branches = lambda: []
    ws.find_fork = lambda: ''
    ws.run = lambda cmd, timeout=60: (f'{cmd[2][5:]} VGA compatible controller: {m["pci"][cmd[2]][3]}'
                                      if cmd[:2] == ['lspci', '-s'] and cmd[2] in m['pci'] else '')

    saved = sys.argv
    sys.argv = ['which-setup.py', *argv]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            try:
                rc = ws.main()
            except SystemExit as e:
                rc = e.code
    finally:
        sys.argv = saved
    return buf.getvalue(), rc or 0, unfaked


# Each case: the machine, the arguments, what the output must contain and must not contain.
CASES = {
    # a reader's RTX 5060 Ti + RTX 4060 Ti on aikitoria's patched driver and libcuda: CUDA P2P works between the two
    # generations (r/LocalLLaMA, 2026-12-14); the script once called it impossible in the next line
    'two generations, patched libcuda': (
        machine(['5060ti', '4060ti']), [],
        ['Full CUDA P2P across two generations', 'patched one is in place', 'aikitoria'],
        ['impossible', 'No CUDA P2P']),
    'two generations, NVIDIA\'s libcuda': (
        machine(['5060ti', '4060ti'], peer=False), [],
        ['No CUDA P2P between', "NVIDIA's own libcuda refuses peer access between two generations", 'aikitoria',
         'VRAMShare'],
        ['impossible', 'Full CUDA P2P']),
    'three generations, patched libcuda': (
        machine(['5060ti', '4060ti', '3060']), [],
        ['Full CUDA P2P across two generations'],
        ['impossible', 'No CUDA P2P']),
    'RTX 20 + RTX 40, NVIDIA\'s libcuda': (
        machine(['2060', '4090'], peer=False), [],
        ['No CUDA P2P between', 'It does not cover RTX 20 cards'],
        ['impossible', 'Full CUDA P2P']),
    'two RTX 3060s beside an RTX 4060 Ti': (
        machine(['3060', '3060', '4060ti']), [],
        ['Full CUDA P2P across two generations'],
        ['impossible', 'No CUDA P2P']),
    'RTX 20 + RTX 30, the guide\'s libcuda patch': (
        machine(['2060', '3060']), [],
        ['Full CUDA P2P across two generations', '[done] the shim', '[to do] the opt-in for GPU 0, GPU 1'],
        ['impossible']),
    # the opt-in set for both cards, in the loaded driver and in modprobe.d (procedure.md, cards that need the opt-in)
    'RTX 20 + RTX 30, the opt-in set': (
        machine(['2060', '3060'], files={
            '/proc/driver/nvidia/params': 'RegistryDwordsPerDevice: "pci=0000:10:00.0;RMDynBar1P2PEnable=1;'
                                          'pci=0000:11:00.0;RMDynBar1P2PEnable=1"',
            '/etc/modprobe.d/nvidia-p2p.conf': 'options nvidia NVreg_RegistryDwordsPerDevice="pci=0000:10:00.0;'
                                               'RMDynBar1P2PEnable=1;pci=0000:11:00.0;RMDynBar1P2PEnable=1"'}), [],
        ['[done] the opt-in for GPU 0, GPU 1'],
        ['[to do] the opt-in']),
    'Pascal + Ampere on the closed 580': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False), [],
        ['impossible', 'VRAMShare'],
        ['Full CUDA P2P', 'aikitoria']),
    # an Intel desktop CPU passes writes between its root ports, not reads: no CUDA P2P on any driver, even when CUDA
    # offers it (issue 10; TNS in the driver)
    'Intel desktop CPU, two CPU slots, CUDA offering P2P': (
        machine(['5060ti', '4060ti'], cpu=INTEL), [],
        ['on any driver', 'does not pass reads', 'VRAMShare'],
        ['Full CUDA P2P', 'aikitoria']),
    'Intel desktop CPU, two RTX 3090s in CPU slots': (
        machine(['3090', '3090'], cpu=INTEL, peer=False), [],
        ['on any driver', 'VRAMShare'],
        ['Full CUDA P2P']),
    # below one PCIe switch the pair never crosses the CPU's root ports: the Intel rule does not apply
    'Intel desktop CPU, two RTX 3090s below one switch': (
        machine(['3090', '3090'], cpu=INTEL, switch=(0, 1)), [],
        ['behind a PCIe switch'],
        ['on any driver', 'does not pass reads']),
    # a Xeon E5 v4 is not one of the desktop CPUs of the rule
    'Xeon E5 v4, two RTX 3090s in CPU slots': (
        machine(['3090', '3090'], cpu=XEON), [],
        [],
        ['on any driver', 'does not pass reads', 'impossible']),
    # --test: one pair of three loses data; the summary must say so, not "the copy check passed" (queue 352 b)
    'three RTX 3090s, one pair losing data in --test': (
        machine(['3090', '3090', '3090'], copy_bad={(0, 2)}), ['--test'],
        ['wrong data on 1 pair'],
        ['the copy check passed']),
    'two RTX 3090s, --test passing': (
        machine(['3090', '3090']), ['--test'],
        [],
        ['wrong data', 'Run with --test', 'run with --test']),
    # one NVIDIA card and an AMD card, the pair VRAMShare's README leads with: once told "One GPU: nothing to share"
    # (code review 2026-12-14, queue 377 a)
    'one RTX 3090 and an RX 6800 XT': (
        machine(['3090'], others=[('amd', '0000:0d:00.0', 'Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 [Radeon RX '
                                   '6800/6800 XT / 6900 XT] (rev c1)')]), [],
        ['AMD card  Navi 21 [Radeon RX 6800/6800 XT / 6900 XT]  0000:0d:00.0', 'One NVIDIA card and an AMD card',
         'vramshare/blob/main/docs/amd.md'],
        ['One GPU', 'nothing to share', '(rev c1)', 'Advanced Micro Devices']),
    'one RTX 3090 and an Arc B580': (
        machine(['3090'], cpu=INTEL, others=[('intel', '0000:03:00.0', 'Intel Corporation Battlemage G21 [Arc B580]'),
                                             ('intel-igpu', '0000:00:02.0', 'Intel Corporation CometLake-S GT2 '
                                              '[UHD Graphics 630] (rev 05)')]), [],
        ['Intel card  Battlemage G21 [Arc B580]  0000:03:00.0', 'One NVIDIA card and an Intel card',
         'vramshare/blob/main/docs/arc.md'],
        ['One GPU', 'UHD Graphics 630', 'an AMD card']),
    # integrated graphics are no card to share with: an AMD processor's (a processor function in its slot), Intel's
    'one RTX 3090 beside an AMD processor\'s integrated graphics': (
        machine(['3090'], others=[('amd-igpu', '0000:0e:00.0', 'Advanced Micro Devices, Inc. [AMD/ATI] Raphael '
                                   '(rev c5)')]), [],
        ['One GPU: nothing to share'],
        ['AMD card', 'Raphael', 'One NVIDIA card']),
    'one RTX 3090 beside Intel\'s integrated graphics': (
        machine(['3090'], cpu=INTEL, others=[('intel-igpu', '0000:00:02.0', 'Intel Corporation CometLake-S GT2 '
                                              '[UHD Graphics 630] (rev 05)')]), [],
        ['One GPU: nothing to share'],
        ['Intel card', 'One NVIDIA card']),
    'two RTX 3090s and an RX 6800 XT': (
        machine(['3090', '3090'], others=[('amd', '0000:0d:00.0', 'Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 '
                                           '[Radeon RX 6800/6800 XT / 6900 XT] (rev c1)')]), [],
        ['AMD card  Navi 21', 'GPU 0 + GPU 1', 'vramshare/blob/main/docs/amd.md'],
        ['One GPU', 'One NVIDIA card']),
    # the report lists other makers' cards by their chip, their model left to fill in (it said nothing of them before)
    'report with an RX 6800 XT beside two RTX 3090s': (
        machine(['3090', '3090'], others=[('amd', '0000:0d:00.0', 'Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 '
                                           '[Radeon RX 6800/6800 XT / 6900 XT] (rev c1)')]), ['--report'],
        ['AMD Navi 21 [Radeon RX 6800/6800 XT / 6900 XT] at 0000:0d:00.0 [its model, memory and slot]',
         '_[amd-card].md', 'write each [...-card] as its model', '[the AMD card]'],
        []),
    # VRAMShare has run on one Ada card (a reader's RTX 4090 + RTX 3060), on no Hopper or Blackwell card
    'RTX 40 + RTX 50 on VRAMShare: not tested': (
        machine(['5060ti', '4060ti'], peer=False), [],
        ['Not tested by these projects: VRAMShare has not run on Ada or Blackwell cards',
         "except one reader's RTX 4090 + RTX 3060"],
        []),
    'Pascal + Ampere on VRAMShare: tested': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False), [],
        ['VRAMShare + the NCCL fork'],
        ['has not run on']),
    # --test on a VRAMShare pair: VRAMShare's own copy test through a dma-buf, each way, every word checked; it ran on
    # CUDA P2P pairs only before (code review 2026-12-14, queue 377 e)
    'VRAMShare pair, --test passing': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False, files=OPT), ['--test'],
        ['VRAMShare copy check GPU 1 writes into GPU 0: 64 MiB, every word right, 9.81 GB/s; GPU 1 reads it back: '
         'every word right, 12.04 GB/s', 'VRAMShare copy check GPU 0 writes into GPU 1',
         "VRAMShare's copy check passed on the pair"],
        ['WRONG', 'not run', 'Run with --test']),
    'VRAMShare pair losing writes in --test': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False, files=OPT, vcheck={'write': {(1, 0)}}), ['--test'],
        ['GPU 1 writes into GPU 0: 64 MiB, **16777216 of 16777216 words WRONG**', "!! VRAMShare's copies",
         'plain NCCL through system RAM: the data did not arrive'],
        ['copy check passed', '-> VRAMShare']),
    'VRAMShare pair whose reads come back wrong': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False, files=OPT, vcheck={'read': {(0, 1)}}), ['--test'],
        ['GPU 0 reads it back: **16777216 of 16777216 words WRONG**', 'NCCL_VRAMSHARE_AUTO_PULL=0'],
        ['through system RAM: the data did not arrive']),
    # an Intel desktop CPU does not pass reads between its root ports: the check writes only
    'VRAMShare pair on an Intel desktop CPU, --test': (
        machine(['3090', '3090'], cpu=INTEL, peer=False, files=OPT), ['--test'],
        ['VRAMShare copy check GPU 1 writes into GPU 0: 64 MiB, every word right'],
        ['reads it back', 'WRONG']),
    'VRAMShare pair, --test without the option loaded': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False), ['--test'],
        ["VRAMShare copy check not run: VRAMShare's option is not loaded yet",
         "VRAMShare's copy check did not run on every pair"],
        ['copy check passed', 'writes into']),
    'VRAMShare pair, --test without the copy test beside the script': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False, files=OPT,
                vcheck="VRAMShare's copy test (tools/p2p_dmabuf.cpp) is not beside this script"), ['--test'],
        ["VRAMShare copy check not run: VRAMShare's copy test (tools/p2p_dmabuf.cpp) is not beside this script"],
        ['copy check passed']),
    'VRAMShare pair, --test --report': (
        machine(['1070ti', '3060'], driver=CLOSED580, peer=False, files=OPT), ['--test', '--report'],
        ['VRAMShare copy check GPU 1 into GPU 0 every word right at 9.81 GB/s and back every word right at 12.04 GB/s'],
        []),
}


class WhichSetup(unittest.TestCase):
    pass


def make(name, case):
    m, argv, must, must_not = case

    def test(self):
        out, rc, unfaked = run(m, argv)
        self.assertEqual(unfaked, [], 'which-setup.py read something no fake answers')
        self.assertIn(rc, (0, 1), out)
        for s in must:
            self.assertIn(s, out, f'missing {s!r}')
        for s in must_not:
            self.assertNotIn(s, out, f'should not say {s!r}')
    return test


for _name, _case in CASES.items():
    setattr(WhichSetup, 'test_' + ''.join(ch if ch.isalnum() else '_' for ch in _name.lower()), make(_name, _case))


if __name__ == '__main__':
    if '--show' in sys.argv:
        for name, (m, argv, _, _) in CASES.items():
            out, rc, unfaked = run(m, argv)
            print(f'=== {name} {" ".join(argv)}\n{out}[exit {rc}] unfaked: {unfaked}\n')
    else:
        unittest.main()
