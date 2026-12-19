#!/usr/bin/env python3
"""Every link of this repository's Markdown pages that points into a repository: the file exists, and its #fragment is
a heading or an <a id> there, the way GitHub makes heading anchors. Relative links, same-page #links and absolute
github.com links to this repository's main branch are checked in this checkout; absolute links to another repository
only when its checkout is given. Links inside fenced code blocks are skipped. Exit 1 when one is broken.

  tools/ci/check-links.py ROOT --as OWNER/NAME [--other OWNER/NAME=DIR ...]

The same file is in VRAMShare and in the P2P guide.
"""
import os
import re
import subprocess
import sys

FENCE = re.compile(r'^\s*(```|~~~)')
HEADING = re.compile(r'^(#{1,6})\s+(.*?)\s*#*\s*$')
AID = re.compile(r'<a\s+(?:id|name)="([^"]+)"')
LINK = re.compile(r'\]\(([^)\s]+)\)')
GH = re.compile(r'https://github\.com/([\w.-]+/[\w.-]+)(?:/(?:blob|tree)/main/([^\s)#>"\'`]+))?(?:#([^\s)>"\'`]+))?')


def gh_slug(text):
    """GitHub's heading anchor: tags and punctuation dropped (letters, digits, '_', '-' and spaces kept), lower case,
    spaces to hyphens."""
    s = re.sub(r'<[^>]+>', '', text).strip().lower()
    s = re.sub(r'[^\w\- ]', '', s)
    return s.replace(' ', '-')


def code_mask(lines):
    mask, inside = [], False
    for ln in lines:
        if FENCE.match(ln):
            mask.append(True)
            inside = not inside
        else:
            mask.append(inside)
    return mask


_anchors = {}


def anchors(path):
    """The anchors of one Markdown file, GitHub's -1, -2 suffixes for repeated headings included."""
    if path not in _anchors:
        lines = open(path, encoding='utf-8').read().split('\n')
        out, seen = set(), {}
        for ln, code in zip(lines, code_mask(lines)):
            if code:
                continue
            out.update(m.group(1) for m in AID.finditer(ln))
            m = HEADING.match(ln)
            if m:
                base = gh_slug(m.group(2).replace('`', ''))
                n = seen.get(base, 0)
                seen[base] = n + 1
                out.add(base if n == 0 else f'{base}-{n}')
        _anchors[path] = out
    return _anchors[path]


def markdown_files(root):
    out = subprocess.run(['git', '-C', root, 'ls-files', '--cached', '--others', '--exclude-standard', '*.md'],
                         check=True, capture_output=True, text=True).stdout.split('\n')
    return [p for p in out if p and os.path.isfile(os.path.join(root, p))]


def check(root, path, frag, where, problems):
    """One link target, a path inside a checkout (a file or a folder) and an optional fragment."""
    full = os.path.normpath(os.path.join(root, path))
    if os.path.isdir(full):
        if not frag:
            return
        full = os.path.join(full, 'README.md')
    if not os.path.exists(full):
        problems.append(f'{where}: no such file')
    elif frag and full.endswith('.md') and frag not in anchors(full):
        problems.append(f'{where}: no anchor #{frag}')


def main(argv):
    root, me, others = argv[0], None, {}
    i = 1
    while i < len(argv):
        if argv[i] == '--as':
            me = argv[i + 1].lower()
        elif argv[i] == '--other':
            name, _, d = argv[i + 1].partition('=')
            others[name.lower()] = d
        i += 2
    checkouts = {me: root, **others} if me else others
    problems, n = [], 0
    for f in markdown_files(root):
        lines = open(os.path.join(root, f), encoding='utf-8').read().split('\n')
        for no, (ln, code) in enumerate(zip(lines, code_mask(lines)), 1):
            if code:
                continue
            for m in LINK.finditer(ln):
                t = m.group(1).strip('<>')
                if re.match(r'^[a-z][a-z0-9+.-]*:', t) or t.startswith('//'):
                    continue
                path, _, frag = t.partition('#')
                n += 1
                where = f'{f}:{no}: ({t})'
                if not path:
                    if frag and frag not in anchors(os.path.join(root, f)):
                        problems.append(f'{where}: no anchor #{frag}')
                    continue
                check(root, os.path.join(os.path.dirname(f), path), frag, where, problems)
            for m in GH.finditer(ln):
                repo, path, frag = m.group(1).lower(), m.group(2), m.group(3)
                if repo not in checkouts or (path is None and frag is None):
                    continue
                n += 1
                path = (path or 'README.md').rstrip('.,;:')
                check(checkouts[repo], path, frag.rstrip('.,;:') if frag else None,
                      f'{f}:{no}: ({m.group(0)})', problems)
    for p in problems:
        print('BROKEN', p)
    print(f'{n} links checked in {root}, {len(problems)} broken')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
