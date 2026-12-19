#!/usr/bin/env python3
"""The versions a reader acts on agree across VRAMShare's pages:

- the NCCL fork release that docs/nccl.md and docs/guide.md download is one release, and tools/which-setup.py names
  that one;
- every geforce-bar1-resize clone (docs/machine-setup.md, docs/boot-install.md) checks out the same commit, and with
  P2P_GUIDE=DIR (a checkout of the P2P guide) the guide's procedure pins that commit too: the two projects move that
  pin together;
- every clone of this repository and every curl of its files names one release tag (vYYYY.MM.DD), with `curl -f`,
  and that tag is the newest one when the checkout has tags.

  tools/ci/check-versions.py [ROOT]          exit 1 on a mismatch
"""
import os
import re
import subprocess
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
problems = []
TAG = re.compile(r'v\d+\.\d+\.\d+-vramshare\.\d+')
BAR1 = re.compile(r'git clone https://github\.com/[\w.-]+/geforce-bar1-resize(?:\.git)?(?:[ \t][^\n]*)?\n\s*(?:cd [^\n]*\n\s*)?'
                  r'git checkout ([0-9a-f]{40})')


def text(*path):
    return open(os.path.join(*path), encoding='utf-8').read()


def bad(path, no, line, why):
    problems.append(f'{path}:{no}: {why}\n    {line.strip()[:200]}')


# The release the pages hand out: every `git clone` of this repository names it with --branch, every fetch of a file
# from raw.githubusercontent.com names it as the ref and uses `curl -f`, all of them name one tag, and it is the newest
# release tag when the checkout has tags (CI fetches them first). CHANGELOG.md and reports/ keep history: not checked.
TAG_RE = re.compile(r'^v\d{4}\.\d{2}\.\d{2}(?:\.\d+)?$')


def release_tag(repo):
    files = subprocess.run(['git', '-C', root, 'ls-files', '*.md', '*.yml', '*.html'], capture_output=True, text=True,
                           check=True).stdout.split()
    clone = re.compile(r'git clone\b([^\n]*?)https://github\.com/' + re.escape(repo) + r'(?:\.git)?(?![\w.-])')
    raw = re.compile(r'raw\.githubusercontent\.com/' + re.escape(repo) + r'/([^/\s]+)/')
    named = {}
    for path in files:
        if path == 'CHANGELOG.md' or path.startswith('reports/'):
            continue
        for no, line in enumerate(text(root, path).split('\n'), 1):
            for m in clone.finditer(line):
                b = re.search(r'--branch[ =](\S+)', m.group(1))
                if not b:
                    bad(path, no, line, 'clones main: give the release with --branch <tag>')
                else:
                    named.setdefault(b.group(1), []).append(f'{path}:{no}')
            for m in raw.finditer(line):
                named.setdefault(m.group(1), []).append(f'{path}:{no}')
                if 'curl' in line and not re.search(r'curl\s+-[a-zA-Z]*f', line):
                    bad(path, no, line, 'curl without -f saves an error page as the file')
    for ref, where in sorted(named.items()):
        if not TAG_RE.match(ref):
            problems.append(f'{", ".join(where)}: {ref} is not a release tag (vYYYY.MM.DD)')
    if len(named) > 1:
        problems.append('the pages name more than one release: ' +
                        '; '.join(f'{r} ({", ".join(w)})' for r, w in sorted(named.items())))
    tags = subprocess.run(['git', '-C', root, 'tag', '-l', 'v2*'], capture_output=True, text=True).stdout.split()
    tags = sorted((t for t in tags if TAG_RE.match(t)), key=lambda t: [int(x) for x in t[1:].split('.')])
    mine = sorted(named)[0] if len(named) == 1 else None
    # a release commit names its tag before the tag exists (the tag goes on the merged commit): allowed on pull requests
    # and pushes (RELEASE_PENDING=1, set by check.yml) when it sorts after every tag; the daily run needs the tag
    ahead = bool(tags and mine and TAG_RE.match(mine) and mine not in tags and
                 [int(x) for x in mine[1:].split('.')] > [int(x) for x in tags[-1][1:].split('.')])
    if ahead and os.environ.get('RELEASE_PENDING') == '1':
        print(f'release: {mine} is not tagged yet: once merged, git tag -a {mine} on the merged commit and push the tag')
    elif tags and mine and mine != tags[-1]:
        problems.append(f'the pages name {mine}, the newest release tag is {tags[-1]}' +
                        ('' if mine in tags else f' ({mine} does not exist)'))
    print(f'release: the pages name {", ".join(sorted(named)) or "none"}; newest tag here: '
          f'{tags[-1] if tags else "none (no tags in this checkout: only checked that the pages agree)"}')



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
release_tag('Cinderella-Man/vramshare')
for p in problems:
    print('MISMATCH', p)
print(f'{len(problems)} mismatches')
sys.exit(1 if problems else 0)
