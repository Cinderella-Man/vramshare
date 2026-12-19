#!/usr/bin/env python3
"""The versions a reader acts on agree across VRAMShare's pages:

- the NCCL fork release that docs/nccl.md and docs/guide.md download is one release, and tools/which-setup.py names
  that one;
- every geforce-bar1-resize clone (docs/machine-setup.md, docs/boot-install.md) checks out the same commit, and with
  P2P_GUIDE=DIR (a checkout of the P2P guide) the guide's procedure pins that commit too: the two projects move that
  pin together.

  tools/ci/check-versions.py [ROOT]          exit 1 on a mismatch
"""
import os
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
problems = []
TAG = re.compile(r'v\d+\.\d+\.\d+-vramshare\.\d+')
BAR1 = re.compile(r'git clone https://github\.com/[\w.-]+/geforce-bar1-resize(?:\.git)?(?:[ \t][^\n]*)?\n\s*(?:cd [^\n]*\n\s*)?'
                  r'git checkout ([0-9a-f]{40})')


def text(*path):
    return open(os.path.join(*path), encoding='utf-8').read()


downloads = {p: set(re.findall(r'releases/download/(' + TAG.pattern + ')', text(root, p)))
             for p in ('docs/nccl.md', 'docs/guide.md')}
release = set().union(*downloads.values())
if len(release) != 1:
    problems.append('the fork release downloaded: ' + '; '.join(f'{p} {sorted(v)}' for p, v in downloads.items()))
named = set(TAG.findall(text(root, 'tools/which-setup.py')))
if release and named and named != release:
    problems.append(f'tools/which-setup.py names {sorted(named)}, the pages download {sorted(release)}')

pins = {p: set(BAR1.findall(text(root, p))) for p in ('docs/machine-setup.md', 'docs/boot-install.md')}
pin = set().union(*pins.values())
if len(pin) != 1:
    problems.append('geforce-bar1-resize pins: ' + '; '.join(f'{p} {sorted(v)}' for p, v in pins.items()))
guide = os.environ.get('P2P_GUIDE')
if guide and len(pin) == 1:
    theirs = set(BAR1.findall(text(guide, 'docs', 'procedure.md')))
    if theirs != pin:
        problems.append(f'geforce-bar1-resize: VRAMShare pins {pin.pop()}, the P2P guide\'s procedure '
                        f'{sorted(theirs)}: the two projects move that pin together')

print(f'fork release {", ".join(sorted(release)) or "?"}; geforce-bar1-resize {", ".join(c[:7] for c in pin) or "?"}')
for p in problems:
    print('MISMATCH', p)
print(f'{len(problems)} mismatches')
sys.exit(1 if problems else 0)
