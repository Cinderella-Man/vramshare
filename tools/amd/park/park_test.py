"""park_test.py: does parking on the AMD card work, and how fast does the NVIDIA card read it back?

  1 tensors of odd sizes (1 byte to 300 MiB) parked and read back, every byte compared
  2 enough tensors to fill several pieces (GiB, default 3), every byte of the last of each compared
  3 a model block's worth (30 tensors, ~465 MiB) copied from the AMD card into the NVIDIA card: PyTorch's copy and the
    library's copy-engine copy, GB/s; and into the AMD card
  4 the same copies while the NVIDIA card computes (fp16 matmuls): do they run beside its kernels?
  5 single frees (a library that has them): every other buffer of step 2 given back, new buffers in their room (the
    room reused, not new pieces), the neighbours and the new ones compared byte by byte
  6 pushed fetches that wait and fetches that do not, in turn (a library that has both): the landing slots pass
    between the two ways, every byte compared

usage: python park_test.py [cuda device, default 0] [GiB for step 2, default 3]
"""
import statistics
import sys
import time

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from vramshare_park import Park  # noqa: E402

dev = torch.device(f"cuda:{sys.argv[1] if len(sys.argv) > 1 else 0}")
fill_gib = float(sys.argv[2]) if len(sys.argv) > 2 else 3
park = Park(dev)
print(f"park: {torch.cuda.get_device_name(dev)} reads {park.card}", flush=True)
torch.manual_seed(0)
bad = 0

for n in [1, 3, 255, 257, 4097, (1 << 20) + 7, (32 << 20) - 1, (300 << 20) + 5]:
    t = torch.randint(0, 256, (n,), dtype=torch.uint8, device=dev)
    p = park.park(t)
    w = (p.cpu() != t.cpu()).sum().item()
    bad += w
    if w:
        print(f"WRONG step 1, {n} bytes: {w}", flush=True)
print(f"1 odd sizes: {bad} wrong; reserved on the AMD card {park.reserved() >> 20} MiB", flush=True)

kept, k = [], 0
while park.reserved() < fill_gib * (1 << 30):
    t = torch.full((96 << 20,), k % 251, dtype=torch.uint8, device=dev)
    kept.append((k % 251, park.park(t)))
    k += 1
for v, p in kept[::8] + kept[-1:]:
    u = torch.unique(p).tolist()
    if u != [v]:
        bad += 1
        print(f"WRONG step 2, a 96 MiB tensor of {v}: {u[:4]}", flush=True)
print(f"2 filled {park.reserved() / (1 << 30):.1f} GiB in {len(kept)} tensors: {bad} wrong so far", flush=True)

sizes = [(4 + (i * 7) % 25) << 19 for i in range(30)]  # fp16 elements: 4-28 MiB each
srcs = [park.park(torch.randn(n, device=dev, dtype=torch.float16)) for n in sizes]
mib = sum(sizes) * 2 / 2**20
side = torch.cuda.Stream(device=dev)
main = torch.cuda.current_stream(dev)
x = torch.randn(8192, 8192, device=dev, dtype=torch.float16)
y = torch.empty_like(x)


def fetch(engine):
    with torch.cuda.stream(side):
        outs = [torch.empty_like(s) for s in srcs]
        for o, s in zip(outs, srcs):
            park.copy_(o, s, side) if engine else o.copy_(s, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(side)
    return outs, ev


def compute(k=12):
    with torch.cuda.stream(main):
        for _ in range(k):
            torch.matmul(x, x, out=y)


def timed(f, reps=5):
    ts = []
    for _ in range(reps + 1):
        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        r = f()
        torch.cuda.synchronize(dev)
        ts.append(time.perf_counter() - t)
        del r
    return statistics.median(ts[1:]) * 1e3


for engine in (False, True):
    name = "copy engine" if engine else "PyTorch copy_"
    tc = timed(lambda: fetch(engine))
    tm = timed(compute)

    def span():
        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        outs, ev = fetch(engine)
        compute()
        ev.synchronize()
        return (time.perf_counter() - t) * 1e3

    sp = statistics.median([span() for _ in range(5)])
    outs, ev = fetch(engine)
    torch.cuda.synchronize(dev)
    ok = all(torch.equal(o, s) for o, s in zip(outs, srcs))
    bad += 0 if ok else 1
    print(f"3/4 AMD -> NVIDIA, {name}: {mib:.0f} MiB in {tc:.1f} ms ({mib / 1024 / tc * 1e3:.2f} GiB/s); matmuls alone "
          f"{tm:.1f} ms; the copies' span under the matmuls {sp:.1f} ms; {'right' if ok else 'WRONG'}", flush=True)

import os
from concurrent.futures import ThreadPoolExecutor
try:
    park.enable_push()
    pool = ThreadPoolExecutor(1)

    def fetch_push():
        with torch.cuda.stream(side):
            outs = [torch.empty_like(t) for t in srcs]
        pool.submit(park.fetch, outs, srcs, side).result()
        ev = torch.cuda.Event()
        ev.record(side)
        return outs, ev

    tp = timed(fetch_push)

    def span_push():
        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        fut_outs = []
        with torch.cuda.stream(side):
            outs = [torch.empty_like(t) for t in srcs]
        fut = pool.submit(park.fetch, outs, srcs, side)
        compute()
        fut.result()
        ev = torch.cuda.Event()
        ev.record(side)
        ev.synchronize()
        return (time.perf_counter() - t) * 1e3

    spp = statistics.median([span_push() for _ in range(5)])
    outs, ev = fetch_push()
    torch.cuda.synchronize(dev)
    ok = all(torch.equal(o, s) for o, s in zip(outs, srcs))
    bad += 0 if ok else 1
    print(f"3/4 AMD -> NVIDIA, pushed by the AMD card: {mib:.0f} MiB in {tp:.1f} ms ({mib / 1024 / tp * 1e3:.2f} GiB/s); "
          f"the copies' span under the matmuls {spp:.1f} ms; {'right' if ok else 'WRONG'}", flush=True)
except RuntimeError as e:
    print(f"3/4 push: not available ({e})", flush=True)

local = [torch.randn(n, device=dev, dtype=torch.float16) for n in sizes]
dsts = [park.empty_like(t) for t in local]
tw = timed(lambda: [d.copy_(s, non_blocking=True) for d, s in zip(dsts, local)])
torch.cuda.synchronize(dev)
ok = all(torch.equal(d, s) for d, s in zip(dsts, local))
bad += 0 if ok else 1
print(f"3 NVIDIA -> AMD, PyTorch copy_: {mib:.0f} MiB in {tw:.1f} ms ({mib / 1024 / tw * 1e3:.2f} GiB/s); {'right' if ok else 'WRONG'}",
      flush=True)
if park.can_free:
    torch.cuda.synchronize(dev)
    before, live = park.reserved(), park.live()
    gone = kept[1::2]
    for _, p in gone:
        park.free(p)
    kept = kept[0::2]
    after_free = park.live()
    fresh = []
    for i in range(len(gone)):
        t = torch.full(((96 << 20) - 4096 * i,), 200 + i % 50, dtype=torch.uint8, device=dev)
        fresh.append((200 + i % 50, park.park(t)))
    torch.cuda.synchronize(dev)
    for v, p in kept + fresh:
        u = torch.unique(p).tolist()
        if u != [v]:
            bad += 1
            print(f"WRONG step 5, a tensor of {v}: {u[:4]}", flush=True)
    grew = park.reserved() - before
    if grew:
        bad += 1
    try:
        park.free(12345)
        bad += 1
        print("WRONG step 5: a pointer the library never handed out was accepted", flush=True)
    except RuntimeError:
        pass
    print(f"5 freed {len(gone)} of {len(gone) * 2} buffers ({(live - after_free) >> 20} MiB), {len(fresh)} new ones in "
          f"their room: pieces grew by {grew >> 20} MiB (0 expected); {bad} wrong so far", flush=True)
else:
    print("5 single frees: not in this library build", flush=True)
if park.push and getattr(park, "can_fetch_async", False):
    side = torch.cuda.Stream(device=dev)
    srcs, vals = [p for _, p in kept[:6]], [v for v, _ in kept[:6]]
    outs = [torch.empty_like(p) for p in srcs]
    for i in range(36):
        k = i % len(srcs)
        with torch.cuda.stream(side):
            outs[k].zero_()
        park.fetch([outs[k]], [srcs[k]], side, wait=(i % 3 == 0))
    side.synchronize()
    w6 = sum(torch.unique(o).tolist() != [v] for o, v in zip(outs, vals))
    bad += w6
    print(f"6 36 pushed fetches, every third one waiting: {'right' if w6 == 0 else 'WRONG'}", flush=True)
print(f"RESULT {'ALL OK' if bad == 0 else 'WRONG'}: {bad} wrong; reserved {park.reserved() / (1 << 30):.1f} GiB", flush=True)
