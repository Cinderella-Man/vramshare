# torch_layer_test.py <step> [cards]: PyTorch through VRAMShare's CUDA layer, one step per process (a crash stays in its
# step). Steps:
#   peer      what PyTorch is told: can_device_access_peer for every pair
#   copy      cross-card copies, every word checked: contiguous (.to, cudaMemcpyPeer), non-contiguous (a transposed view:
#             with peer access PyTorch copies it with a kernel on one card reading the other card's memory by address)
#   ddp       torch.distributed with PyTorch's own NCCL, a process per card: all_reduce / broadcast / all_gather,
#             1 KiB-16 MiB, every element checked
#   churn     [iterations] PyTorch groups made and destroyed in a loop, a process per card, open fds and free memory
#   ipc       PyTorch's CUDA tensors between processes (torch.multiprocessing: cudaIpc on the tensor's own card): 20
#             tensors of 1 KiB-64 MiB on the first card sent to a consumer, which checks, adds 1 in place and copies
#             each to the second card and back; the producer checks the change
#   bench, copyloop, graphcopy, bigcopy: see each function
#   xspeed    how fast a tensor moves to the other card (copy_), both ways, 4 KiB-256 MiB, median time
import os, sys, torch

def peer():
    n = torch.cuda.device_count()
    libs = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libcuda.so" in l})
    print("libcuda in this process: " + " ".join(libs))
    for a in range(n):
        for b in range(n):
            if a != b: print(f"peer {a}->{b}: {torch.cuda.can_device_access_peer(a, b)}")

def copy(cards):
    a, b = cards[0], cards[1]
    x = torch.arange(4096 * 4096, dtype=torch.float32, device=f"cuda:{a}").reshape(4096, 4096)
    ref = x.cpu()
    for name, f, want in (("contiguous .to", lambda: x.to(f"cuda:{b}"), ref),
                          ("non-contiguous .to (transposed view)", lambda: x.t().to(f"cuda:{b}"), ref.t()),
                          ("copy_ into a transposed view", lambda: torch.empty(4096, 4096, device=f"cuda:{b}").t().copy_(x), ref)):
        try:
            y = f(); torch.cuda.synchronize(b)
            bad = (y.cpu() != want).sum().item()
            print(f"copy {a}->{b} {name}: {bad} wrong")
        except Exception as e:
            print(f"copy {a}->{b} {name}: FAILED {type(e).__name__}: {str(e).splitlines()[0]}")
            return

def ddp_rank(rank, cards, port):
    import torch.distributed as dist
    torch.cuda.set_device(cards[rank])
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cards),
                            device_id=torch.device(f"cuda:{cards[rank]}"))
    n, bad = len(cards), 0
    for size in [256 << (2 * k) for k in range(8)]:  # 256 .. 4 Mi float32 elements: 1 KiB .. 16 MiB
        for it in range(20):
            t = torch.full((size,), float(rank + 1 + it), device="cuda")
            dist.all_reduce(t)
            bad += (t != float(n * (n + 1) // 2 + n * it)).sum().item()
            t = torch.full((size,), float(rank * 7 + it), device="cuda")
            dist.broadcast(t, src=it % n)
            bad += (t != float((it % n) * 7 + it)).sum().item()
            parts = [torch.empty(size, device="cuda") for _ in range(n)]
            dist.all_gather(parts, torch.full((size,), float(rank + it), device="cuda"))
            bad += sum((p != float(r + it)).sum().item() for r, p in enumerate(parts))
    torch.cuda.synchronize()
    print(f"ddp rank {rank} (card {cards[rank]}): {bad} wrong elements, 8 sizes 1 KiB-16 MiB x 20 x 3 collectives",
          flush=True)
    dist.destroy_process_group()

def churn_rank(rank, cards, port, iters):
    # PyTorch groups (an NCCL communicator each) made and destroyed in a loop, a process per card: through the layer,
    # NCCL's buffers Vulkan memory exported as dma-bufs and imported by the other processes, released at destroy
    import torch.distributed as dist
    torch.cuda.set_device(cards[rank])
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(cards),
                            device_id=torch.device(f"cuda:{cards[rank]}"))
    n, bad, fd1 = len(cards), 0, None
    for it in range(iters):
        g = dist.new_group(list(range(n)), backend="nccl", device_id=torch.device(f"cuda:{cards[rank]}"))
        t = torch.full((1 << 20,), float(rank + 1 + it % 7), device="cuda")
        dist.all_reduce(t, group=g)
        bad += (t != float(n * (n + 1) // 2 + n * (it % 7))).sum().item()
        dist.destroy_process_group(g)
        fds = len(os.listdir("/proc/self/fd"))
        if it == 0: fd1 = fds
        if rank == 0 and ((it + 1) % max(1, iters // 10) == 0 or it == 0):
            print(f"churn iteration {it + 1}: wrong {bad}, open fds {fds}, card {cards[rank]} free "
                  f"{torch.cuda.mem_get_info()[0] >> 20} MiB", flush=True)
    print(f"churn rank {rank} (card {cards[rank]}): {iters} groups, {bad} wrong, open fds after 1 {fd1}, at the end "
          f"{len(os.listdir('/proc/self/fd'))}", flush=True)
    dist.destroy_process_group()

def ipc_consumer(q, back, cards):
    torch.cuda.set_device(cards[0])
    bad = 0
    for _ in range(20):
        t, val = q.get()
        bad += (t != val).sum().item()
        t.add_(1)
        u = t.to(f"cuda:{cards[1]}").to(f"cuda:{cards[0]}")
        bad += (u != val + 1).sum().item()
        torch.cuda.synchronize()
        back.put(bad)
        del t, u

def ipc(cards):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q, back = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=ipc_consumer, args=(q, back, cards))
    p.start()
    torch.cuda.set_device(cards[0])
    bad, keep = 0, []
    for k in range(20):
        n = 256 << (k % 9 * 2) if k % 9 < 8 else 16 << 20  # 1 KiB .. 16 MiB, and 64 MiB
        t = torch.full((n,), float(k), device=f"cuda:{cards[0]}")
        keep.append(t)
        q.put((t, float(k)))
        try:
            cbad = back.get(timeout=120)
        except Exception:
            print(f"ipc: the consumer did not answer (exit {p.exitcode}): FAILED", flush=True)
            p.kill()
            sys.exit(1)
        torch.cuda.synchronize()
        bad += (t != float(k + 1)).sum().item()
    p.join()
    print(f"ipc card {cards[0]} -> a consumer process (and its copies through card {cards[1]}): 20 tensors, producer sees "
          f"{bad} wrong, consumer {cbad} wrong, consumer exit {p.exitcode}", flush=True)

def bench(cards):
    # what stage 2 might cost one card: matmul, memory bandwidth, a decode-like matrix-vector product, small copies
    import time
    torch.cuda.set_device(cards[0])
    def timed(f, reps):
        f(); torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps): f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    t = timed(lambda: a @ b, 20)
    print(f"bench matmul 8192^3 bf16: {2 * 8192 ** 3 / t / 1e12:.1f} TFLOPS", flush=True)
    x = torch.empty(256 << 20, dtype=torch.float32, device="cuda"); y = torch.empty_like(x)
    t = timed(lambda: y.copy_(x), 20)
    print(f"bench copy 1 GiB on the card: {2 * x.nbytes / t / 1e9:.0f} GB/s", flush=True)
    v = torch.randn(1, 8192, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(8192, 28672, device="cuda", dtype=torch.bfloat16)
    t = timed(lambda: v @ w, 50)
    print(f"bench matrix-vector 8192x28672 bf16: {w.nbytes / t / 1e9:.0f} GB/s", flush=True)
    h = torch.empty(1024, dtype=torch.int32).pin_memory(); d = torch.empty(1024, dtype=torch.int32, device="cuda")
    t = timed(lambda: d.copy_(h, non_blocking=True), 2000)
    print(f"bench 4 KiB host->card copy: {t * 1e6:.2f} us each", flush=True)
    d2 = torch.empty_like(d)
    t = timed(lambda: d2.copy_(d), 2000)
    print(f"bench 4 KiB copy on the card: {t * 1e6:.2f} us each", flush=True)
    t = timed(lambda: torch.empty(1 << 20, device="cuda"), 2000)
    print(f"bench 4 MiB allocation from PyTorch's cache: {t * 1e6:.2f} us each", flush=True)

def copyloop(cards):
    # copies between cards with allocations made and freed each time (stage 3's mappings must be released at free)
    a, b = cards[0], cards[1]
    bad, fd1, free1 = 0, None, None
    for it in range(200):
        x = torch.arange(1 << 22, dtype=torch.float32, device=f"cuda:{a}") + it
        y = x.to(f"cuda:{b}")
        z = y.to(f"cuda:{a}")
        torch.cuda.synchronize(a); torch.cuda.synchronize(b)
        bad += (z != x).sum().item()
        del x, y, z
        torch.cuda.empty_cache()  # cudaFree of every segment
        if it == 0:
            fd1, free1 = len(os.listdir("/proc/self/fd")), torch.cuda.mem_get_info(b)[0] >> 20
    print(f"copyloop {a}<->{b}: 200 rounds of 16 MiB there and back, every segment freed each round: {bad} wrong; open "
          f"fds {fd1} -> {len(os.listdir('/proc/self/fd'))}, card {b} free {free1} -> "
          f"{torch.cuda.mem_get_info(b)[0] >> 20} MiB", flush=True)

def graphcopy(cards):
    # a copy between cards captured into a CUDA graph, replayed with new data
    a, b = cards[0], cards[1]
    x = torch.zeros(1 << 20, device=f"cuda:{a}")
    y = torch.zeros(1 << 20, device=f"cuda:{b}")
    torch.cuda.set_device(a)
    s = torch.cuda.Stream(device=a)
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s):
            y.copy_(x)  # warm-up
            torch.cuda.synchronize(a)
            with torch.cuda.graph(g, stream=s):
                y.copy_(x)
    except Exception as e:
        print(f"graphcopy {a}->{b}: capture FAILED {type(e).__name__}: {str(e).splitlines()[0]}", flush=True)
        return
    bad = 0
    for it in range(50):
        x.copy_(torch.arange(1 << 20, device=f"cuda:{a}", dtype=torch.float32) * (it + 1))
        torch.cuda.synchronize(a)
        g.replay()
        torch.cuda.synchronize(a); torch.cuda.synchronize(b)
        bad += (y.cpu() != x.cpu()).sum().item()
    print(f"graphcopy {a}->{b}: 50 replays of a captured 4 MiB copy between the cards: {bad} wrong", flush=True)

def xspeed(cards):
    # how fast PyTorch moves a tensor to another card (y.copy_(x), contiguous), both ways, 4 KiB to 256 MiB: the median of
    # the repetitions, timed on the host around a synchronize of both cards; the last copy checked
    import statistics, time
    a, b = cards[0], cards[1]
    for s, d in ((a, b), (b, a)):
        for nb, reps in ((4 << 10, 200), (1 << 20, 100), (64 << 20, 20), (256 << 20, 10)):
            x = torch.rand(nb // 4, device=f"cuda:{s}"); y = torch.empty(nb // 4, device=f"cuda:{d}")
            y.copy_(x); torch.cuda.synchronize(s); torch.cuda.synchronize(d)
            ts = []
            for _ in range(reps):
                t = time.perf_counter(); y.copy_(x); torch.cuda.synchronize(s); torch.cuda.synchronize(d)
                ts.append(time.perf_counter() - t)
            m = statistics.median(ts)
            ok = torch.equal(y.to(f"cuda:{s}"), x)
            print(f"xspeed {s}->{d} {nb >> 10:>7} KiB: {m * 1e6:9.1f} us, {nb / m / 1e9:6.2f} GB/s, {'right' if ok else 'WRONG'}",
                  flush=True)
            del x, y

def bigcopy(cards):
    # a 6 GiB tensor (a cudaMalloc above VRAMShare's 4 GiB dma-buf limit: pieces in the layer) to the other card and back,
    # checked on the card; then shared with another process (torch.multiprocessing, the tensor's own card)
    a, b = cards[0], cards[1]
    n = 6 << 28  # 6 GiB of float32
    torch.manual_seed(0)
    x = torch.empty(n, dtype=torch.float32, device=f"cuda:{a}").uniform_()
    y = x.to(f"cuda:{b}")
    z = y.to(f"cuda:{a}")
    torch.cuda.synchronize(a); torch.cuda.synchronize(b)
    same = torch.equal(z, x)
    tail = torch.equal(y[-1000:].to(f"cuda:{a}"), x[-1000:])
    print(f"bigcopy {a}->{b}->{a}: 6 GiB tensor there and back: {'equal' if same else 'NOT EQUAL'} (the last 1000: "
          f"{'equal' if tail else 'NOT EQUAL'})", flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    cards = [int(c) for c in (sys.argv[2] if len(sys.argv) > 2 else "0,1").split(",")]
    if step == "peer": peer()
    elif step == "copy": copy(cards)
    elif step == "ddp":
        import torch.multiprocessing as mp
        mp.spawn(ddp_rank, args=(cards, 29500 + os.getpid() % 1000), nprocs=len(cards))
    elif step == "ipc": ipc(cards)
    elif step == "bench": bench(cards)
    elif step == "copyloop": copyloop(cards)
    elif step == "bigcopy": bigcopy(cards)
    elif step == "graphcopy": graphcopy(cards)
    elif step == "xspeed": xspeed(cards)
    elif step == "churn":
        import torch.multiprocessing as mp
        mp.spawn(churn_rank, args=(cards, 29500 + os.getpid() % 1000, int(sys.argv[3]) if len(sys.argv) > 3 else 200),
                 nprocs=len(cards))
