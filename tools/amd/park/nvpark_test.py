# nvpark_test.py: the other way round, checked: PyTorch on an AMD card (ROCm) parks data on an NVIDIA card and copies
# it back. Run with ROCm PyTorch and libvramshare_park.so next to vramshare_park.py:
#     python nvpark_test.py            (the first NVIDIA card; VRAMSHARE_PARK_NVIDIA=<n> another;
#                                       NVPARK_TEST_SECOND=<m>: also a second NVIDIA card at once)
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vramshare_park import NvPark  # noqa: E402

dev = torch.device("cuda", 0)
park = NvPark(dev)
print("working card:", torch.cuda.get_device_name(dev), "| parking card:", park.card,
      "| free on it: %.1f GiB" % (park.vram_free() / 2**30))
wrong = 0

# 1. store and fetch, sizes that do and do not fill the 64 MiB slots
for n in (1, 4096, 64 << 20, (64 << 20) + 1, 300 << 20):
    t = torch.randint(0, 255, (n,), dtype=torch.uint8, device=dev)
    p = park.empty_like(t)
    s = torch.cuda.Stream(device=dev)
    w = torch.zeros_like(t)
    s.wait_stream(torch.cuda.current_stream(dev))  # t made and w zeroed before the copies on s
    park.store(p, t, s)
    park.fetch([w], [p], s)
    s.synchronize()
    ok = torch.equal(w, t)
    wrong += not ok
    park.free(p)
    print("1 store + fetch %d bytes: %s" % (n, "right" if ok else "WRONG"))

# 2. speed, and how long the caller's thread is held (it should not wait for the copies)
N, piece = 2 << 30, 128 << 20
src = torch.randint(0, 255, (piece,), dtype=torch.uint8, device=dev)
parked = []
for _ in range(N // piece):
    p = park.empty_like(src)
    park.store(p, src)
    parked.append(p)
dst = torch.empty(N, dtype=torch.uint8, device=dev)
s = torch.cuda.Stream(device=dev)
for rep in range(2):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i, p in enumerate(parked):
        park.fetch([dst[i * piece:(i + 1) * piece]], [p], s)
    t1 = time.perf_counter()
    s.synchronize()
    t2 = time.perf_counter()
print("2 NVIDIA -> AMD, %d GiB: %.2f GB/s; the caller's thread held %.1f ms of %.0f ms" %
      (N >> 30, N / (t2 - t0) / 1e9, (t1 - t0) * 1e3, (t2 - t0) * 1e3))
ok = all(torch.equal(dst[i * piece:(i + 1) * piece], src) for i in range(len(parked)))
wrong += not ok
print("   contents:", "right" if ok else "WRONG")
for p in parked:
    park.free(p)

# 3. as ComfyUI does it: two offload streams take turns, the compute stream waits for each and computes, buffers reused
compute = torch.cuda.current_stream(dev)
streams = [torch.cuda.Stream(device=dev) for _ in range(2)]
weights = [torch.randint(0, 255, (int(m) << 20,), dtype=torch.uint8, device=dev) for m in (37, 74, 110, 55, 18, 130)]
parked = [park.empty_like(w) for w in weights]
for p, w in zip(parked, weights):
    park.store(p, w)
bufs = [torch.empty(max(w.numel() for w in weights), dtype=torch.uint8, device=dev) for _ in range(2)]
a = torch.randn(2048, 2048, device=dev)
sums = []
t0 = time.perf_counter()
for step in range(120):
    k = step % len(weights)
    st, buf = streams[step % 2], bufs[step % 2]
    st.wait_stream(compute)                     # the buffer's last user is done
    park.fetch([buf[:weights[k].numel()]], [parked[k]], st)
    compute.wait_stream(st)
    a = torch.tanh(a @ a) * 0.5                 # some work on the compute stream
    sums.append(buf[:weights[k].numel()].sum())
torch.cuda.synchronize()
ok = all(int(sums[i]) == int(weights[i % len(weights)].sum()) for i in range(len(sums)))
wrong += not ok
print("3 120 fetches over two streams with compute between: %.2f s, %s" % (time.perf_counter() - t0,
                                                                         "right" if ok else "WRONG"))
# 4. waiting and not waiting in turn (a program may choose per call): the landing slots pass between the two ways
mixed = []
for step in range(60):
    k = step % len(weights)
    st, buf = streams[step % 2], bufs[step % 2]
    st.wait_stream(compute)
    park.fetch([buf[:weights[k].numel()]], [parked[k]], st, wait=(step % 3 == 0))
    compute.wait_stream(st)
    mixed.append(buf[:weights[k].numel()].sum())
torch.cuda.synchronize()
ok = all(int(mixed[i]) == int(weights[i % len(weights)].sum()) for i in range(len(mixed)))
wrong += not ok
print("4 60 fetches, every third one waiting: %s" % ("right" if ok else "WRONG"))
# 5. as ComfyUI runs it, in inference mode, where a slice forgets its placeholder: parts passed by address
with torch.inference_mode():
    half = parked[0].numel() // 2
    made_here = park.empty_like(weights[0])       # a placeholder made in inference mode, as ComfyUI makes them
    try:
        park.fetch([bufs[0][:half]], [made_here[:half]], streams[0])
        print("5 a slice in inference mode: accepted (this PyTorch keeps its base)")
    except ValueError:
        print("5 a slice in inference mode: refused, as expected (pass its address)")
    park.free(made_here)
    dst = torch.empty(half, dtype=weights[0].dtype, device=dev)
    part = weights[0][:half].clone()               # made on the current stream: store() waits for that stream
    park.store(park.ptr(parked[0]) + half * weights[0].element_size(), part, torch.cuda.current_stream(dev))
    park.fetch([dst], [park.ptr(parked[0]) + half * weights[0].element_size()], streams[0], wait=True)
    torch.cuda.synchronize()
    ok = torch.equal(dst, weights[0][:half])
wrong += not ok
print("5 store and fetch by address in inference mode: %s" % ("right" if ok else "WRONG"))
for p in parked:
    park.free(p)
print("left on the NVIDIA card: %d bytes" % park.live())

# 6. a second NVIDIA card at once (NVPARK_TEST_SECOND=<n>): each park holds its own buffers on its own card, the two
# used in turn on two streams, then side by side (both cards write into the AMD card at the same time)
second = os.environ.get("NVPARK_TEST_SECOND")
if second is not None:
    park2 = NvPark(dev, nvidia_index=int(second))
    print("6 second parking card:", park2.card, "| free on it: %.1f GiB" % (park2.vram_free() / 2**30))
    parks = (park, park2)
    piece = 256 << 20
    free0 = [q.vram_free() for q in parks]
    ts = [torch.randint(0, 255, (piece,), dtype=torch.uint8, device=dev) for _ in range(8)]
    ps = [parks[i % 2].empty_like(t) for i, t in enumerate(ts)]
    for i, (p, t) in enumerate(zip(ps, ts)):
        parks[i % 2].store(p, t)
    took = [f - q.vram_free() for f, q in zip(free0, parks)]
    outs = [torch.zeros_like(t) for t in ts]
    for rep in range(3):
        for i, (p, o) in enumerate(zip(ps, outs)):
            parks[i % 2].fetch([o], [p], streams[i % 2], wait=(rep == 1))
    torch.cuda.synchronize()
    ok = all(torch.equal(o, t) for o, t in zip(outs, ts)) and min(took) >= 4 * piece
    wrong += not ok
    print("6 eight 256 MiB buffers, every other one on each card, fetched three times: %s (each card took %s MiB)"
          % ("right" if ok else "WRONG", "/".join(str(x >> 20) for x in took)))
    big = torch.empty(4 * piece, dtype=torch.uint8, device=dev)
    big2 = torch.empty(4 * piece, dtype=torch.uint8, device=dev)

    def timed(which):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in which:
            dst_, mine = (big, ps[0::2]) if k == 0 else (big2, ps[1::2])
            for j, p in enumerate(mine):
                parks[k].fetch([dst_[j * piece:(j + 1) * piece]], [p], streams[k])
        torch.cuda.synchronize()
        return len(which) * 4 * piece / (time.perf_counter() - t0) / 1e9
    for _ in range(2):
        g0, g1, g01 = timed([0]), timed([1]), timed([0, 1])
    ok = torch.equal(big[:piece], ts[0]) and torch.equal(big2[:piece], ts[1])
    wrong += not ok
    print("6 1 GiB from each: the first card %.2f GB/s, the second %.2f, both at once %.2f in all: %s"
          % (g0, g1, g01, "right" if ok else "WRONG"))
    for i, p in enumerate(ps):
        parks[i % 2].free(p)
    print("left on the second NVIDIA card: %d bytes" % park2.live())

# 7. close(): the NVIDIA card let go (landing buffer, streams, CUDA context), then a new NvPark on it works again
def amd_vram_used():
    """Used video memory of the AMD card with the most of it (not an integrated Radeon)."""
    import glob
    best = None
    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        try:
            if open(d + "/vendor").read().strip() == "0x1002":
                total = int(open(d + "/mem_info_vram_total").read())
                if best is None or total > best[0]:
                    best = (total, int(open(d + "/mem_info_vram_used").read()))
        except (OSError, ValueError):
            pass
    return best[1] if best else None


if hasattr(park, "close"):
    torch.cuda.synchronize(dev)
    before = amd_vram_used()
    closed = park.close()
    after = amd_vram_used()
    freed = (before - after) if before is not None and after is not None else None
    again = NvPark(dev, nvidia_index=park.index)
    t = torch.randint(0, 255, (4096,), dtype=torch.uint8, device=dev)
    p = again.empty_like(t)
    s = torch.cuda.Stream(device=dev)
    again.store(p, t, s)
    w = torch.zeros_like(t)
    again.fetch([w], [p], s, wait=True)
    torch.cuda.synchronize(dev)
    ok = closed and torch.equal(w, t) and (freed is None or freed >= 150 << 20)
    wrong += not ok
    print("7 close(): %s, the AMD card's memory %s; a new NvPark on the card afterwards: %s"
          % ("done" if closed else "NOT DONE (an old library)",
             "%d MiB less used" % (freed >> 20) if freed is not None else "not readable",
             "right" if torch.equal(w, t) else "WRONG"))
    again.free(p)
    # 8. two NvParks on one card share its library: close() of the older one leaves the newer one working
    newer = NvPark(dev, nvidia_index=park.index)
    skipped = again.close()
    p = newer.empty_like(t)
    newer.store(p, t, s)
    w = torch.zeros_like(t)
    newer.fetch([w], [p], s, wait=True)
    torch.cuda.synchronize(dev)
    ok = skipped and torch.equal(w, t)
    wrong += not ok
    print("8 close() of an older NvPark on the same card: the newer one %s" % ("still right" if ok else "WRONG"))
    newer.free(p)
    newer.close()
print("RESULT", "ALL OK" if wrong == 0 else "%d WRONG" % wrong)
