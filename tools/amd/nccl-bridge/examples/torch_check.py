"""torch_check.py: every torch.distributed operation through backend "nccl" (= the bridge when it is preloaded),
against values computed on the host. Any number of ranks (one process per card, NVIDIA and AMD mixed); inputs are small
integers, so every dtype's expected result is exact (fp16/bf16 included; an average over a rank count that isn't a
power of two is compared to within one rounding). Run under the same launcher as train_check.py (run-pair.sh, or
run-group.sh for more than two cards) (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT). Prints one line per failed check
and a summary; exit code 1 on any failure. TORCH_CHECK_BACKEND=vramshare checks the process group in vramshare_pg.py
instead (an Intel card with an NVIDIA card: run-pair-intel.sh); NCCL's PREMUL_SUM is then skipped.
"""
import os
import sys
import time

import torch
import torch.distributed as dist

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
assert world >= 2
import accel  # noqa: E402  (the card type: cuda, or xpu for an Intel card)

BACKEND = os.environ.get("TORCH_CHECK_BACKEND", "nccl")
dev = accel.device(0)
accel.mod.set_device(dev)
dist.init_process_group(accel.backend(BACKEND), rank=rank, world_size=world, device_id=dev if os.environ.get("DEVICE_ID") else None)
fails, checks = [], 0
R = range(world)


def check(name, got, want, close=False):
    global checks
    checks += 1
    got = got.detach().cpu()
    want = want.to(got.dtype).cpu() if isinstance(want, torch.Tensor) else torch.tensor(want, dtype=got.dtype)
    if got.shape != want.shape:
        ok, diff = False, "shape"
    elif close:  # one rounding of the result's dtype
        tol = {torch.float16: 1e-3, torch.bfloat16: 8e-3}.get(got.dtype, 1e-6)
        ok = torch.allclose(got.double(), want.double(), rtol=tol, atol=0)
        diff = f"{(~torch.isclose(got.double(), want.double(), rtol=tol, atol=0)).sum().item()} of {got.numel()} differ"
    else:
        ok = torch.equal(got, want)
        diff = f"{(got != want).sum().item()} of {got.numel()} differ"
    if not ok:
        fails.append(f"{name}: {diff}")
        print(f"[rank {rank}] FAIL {name}: {diff}", flush=True)


def inp(n, dtype, r, salt=0):  # rank r's input: small integers
    v = (torch.arange(n) * 3 + salt) % 11 + 1 + 2 * r
    return v.to(dtype)


def inp_prod(n, dtype, r):  # 1s and 2s: a product over the ranks stays exact
    return (1 + (torch.arange(n) + r) % 2).to(dtype)


def wrap8(w, dt):  # 8-bit sums wrap
    if dt in (torch.uint8, torch.int8):
        w = w % 256
        w = w.to(torch.uint8).to(dt) if dt == torch.int8 else w
    return w


DT = [torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int32, torch.int64, torch.uint8, torch.int8]
SIZES = [1, 7, 4096, 65537, 1 << 20]
t0 = time.time()
for dt in DT:
    for n in SIZES:
        xs = [inp(n, dt, r) for r in R]
        mine = xs[rank].to(dev)
        tot = sum(x.long() for x in xs)
        ops = [("SUM", dist.ReduceOp.SUM, wrap8(tot, dt)),
               ("MAX", dist.ReduceOp.MAX, torch.stack(xs).max(0).values),
               ("MIN", dist.ReduceOp.MIN, torch.stack(xs).min(0).values)]
        for nm, op, want in ops:
            x = mine.clone()
            dist.all_reduce(x, op=op)
            check(f"all_reduce {nm} {dt} n={n}", x, want)
        if n <= 4096:
            ps = [inp_prod(n, dt, r) for r in R]
            x = ps[rank].to(dev)
            dist.all_reduce(x, op=dist.ReduceOp.PRODUCT)
            want = ps[0].long()
            for q in ps[1:]:
                want = want * q.long()
            check(f"all_reduce PRODUCT {dt} n={n}", x, want)
        if dt.is_floating_point:
            x = mine.clone()
            dist.all_reduce(x, op=dist.ReduceOp.AVG)
            check(f"all_reduce AVG {dt} n={n}", x, tot.double() / world, close=world & (world - 1) != 0)
        for root in R:  # reduce to each root
            x = mine.clone()
            dist.reduce(x, dst=root, op=dist.ReduceOp.SUM)
            if rank == root:
                check(f"reduce SUM root={root} {dt} n={n}", x, wrap8(tot, dt))
        for root in R:  # broadcast from each root
            x = mine.clone()
            dist.broadcast(x, src=root)
            check(f"broadcast root={root} {dt} n={n}", x, xs[root])
        outs = [torch.empty_like(mine) for _ in R]  # all_gather (list) and all_gather_into_tensor
        dist.all_gather(outs, mine)
        check(f"all_gather {dt} n={n}", torch.cat(outs), torch.cat(xs))
        flat = torch.empty(world * n, dtype=dt, device=dev)
        dist.all_gather_into_tensor(flat, mine)
        check(f"all_gather_into_tensor {dt} n={n}", flat, torch.cat(xs))
        # reduce_scatter_tensor: rank r gets block r of the sum of every rank's input of length world * n
        bigs = [inp(world * n, dt, r, 5) for r in R]
        out = torch.empty(n, dtype=dt, device=dev)
        dist.reduce_scatter_tensor(out, bigs[rank].to(dev), op=dist.ReduceOp.SUM)
        w = wrap8(sum(b.long() for b in bigs), dt)
        check(f"reduce_scatter_tensor SUM {dt} n={n}", out, w[rank * n:(rank + 1) * n])
    for n in (4, 4097, 100000):  # all_to_all_single, even and uneven splits
        src = [inp(world * n, dt, r, 9) for r in R]
        out = torch.empty(world * n, dtype=dt, device=dev)
        dist.all_to_all_single(out, src[rank].to(dev))
        check(f"all_to_all_single even {dt} n={n}", out, torch.cat([src[r][rank * n:(rank + 1) * n] for r in R]))
        k = n  # uneven: rank r sends (r + p + 1) * k elements to rank p
        sends = [[(r + p + 1) * k for p in R] for r in R]
        srcu = [inp(sum(sends[r]), dt, r, 13) for r in R]
        recv_sizes = [sends[r][rank] for r in R]
        out = torch.empty(sum(recv_sizes), dtype=dt, device=dev)
        dist.all_to_all_single(out, srcu[rank].to(dev), output_split_sizes=recv_sizes, input_split_sizes=sends[rank])
        parts = []
        for r in R:
            off = sum(sends[r][:rank])
            parts.append(srcu[r][off:off + sends[r][rank]])
        check(f"all_to_all_single uneven {dt} n={n}", out, torch.cat(parts))

# premul sum (FSDP's gradient pre-division), float types. PyTorch 2.13 passes the bf16 factor as a float32 (bytes
# 00 00 00 3f for 0.5) while naming the type bf16, so NCCL reads 0 and the result is 0 (stock NCCL 2.29.3 too,
# 2026-12-10); 2.14 passes it right. That check is skipped there, with a line.
_v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if BACKEND != "nccl":
    print(f"[rank {rank}] skipped: PREMUL_SUM (NCCL's own reduce op)", flush=True)
for dt in (torch.float32, torch.float16, torch.bfloat16) if BACKEND == "nccl" else ():
    if dt == torch.bfloat16 and _v < (2, 14):
        print(f"[rank {rank}] skipped: PREMUL_SUM in bf16 (PyTorch {torch.__version__} passes the factor as a float32; NCCL gives 0 too)", flush=True)
        continue
    xs = [inp(1024 * world, dt, r) for r in R]
    want = sum(x.double() for x in xs) * 0.5
    x = xs[rank].to(dev)
    op = dist._make_nccl_premul_sum(0.5)
    dist.all_reduce(x, op=op)
    check(f"all_reduce PREMUL_SUM 0.5 {dt}", x, want)
    out = torch.empty(1024, dtype=dt, device=dev)
    dist.reduce_scatter_tensor(out, xs[rank].to(dev), op=op)
    check(f"reduce_scatter_tensor PREMUL_SUM 0.5 {dt}", out, want[rank * 1024:(rank + 1) * 1024])

# gather / scatter / send / recv / batch_isend_irecv / barrier
for dt in (torch.float32, torch.int64):
    xs = [inp(5000, dt, r) for r in R]
    mine = xs[rank].to(dev)
    for root in R:
        gl = [torch.empty_like(mine) for _ in R] if rank == root else None
        dist.gather(mine, gather_list=gl, dst=root)
        if rank == root:
            check(f"gather root={root} {dt}", torch.cat(gl), torch.cat(xs))
        out = torch.empty_like(mine)
        sl = [inp(5000, dt, r, 21).to(dev) for r in R] if rank == root else None
        dist.scatter(out, scatter_list=sl, src=root)
        check(f"scatter root={root} {dt}", out, inp(5000, dt, rank, 21))
    for p in R[1:]:  # rank 0 and each other rank, there and back
        out = torch.empty_like(mine)
        if rank == 0:
            dist.send(mine, dst=p)
            dist.recv(out, src=p)
            check(f"send/recv 0<->{p} {dt}", out, xs[p])
        elif rank == p:
            dist.recv(out, src=0)
            dist.send(mine, dst=0)
            check(f"send/recv 0<->{p} {dt}", out, xs[0])
    if BACKEND != "nccl" and dt == torch.float32:
        print(f"[rank {rank}] skipped: batch_isend_irecv (PyTorch asks the group's inner backend whether it can "
              "coalesce, and a Python group has none)", flush=True)
    for shift in R[1:] if BACKEND == "nccl" else ():  # a ring in one batch: to rank + shift, from rank - shift
        out = torch.empty_like(mine)
        to, frm = (rank + shift) % world, (rank - shift) % world
        reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, mine, to), dist.P2POp(dist.irecv, out, frm)])
        for q in reqs:
            q.wait()
        check(f"batch_isend_irecv ring +{shift} {dt}", out, xs[frm])
dist.barrier()
# async work handles and a second stream
s = accel.mod.Stream()
with accel.mod.stream(s):
    x = inp(1 << 16, torch.float32, rank).to(dev)
    w = dist.all_reduce(x, async_op=True)
w.wait()
accel.mod.synchronize()
check("all_reduce async on a side stream", x, sum(inp(1 << 16, torch.float32, r) for r in R))
# new groups: all ranks, every pair with rank 0, the first half, and one-rank groups
subsets = [list(R)] + [[0, p] for p in R[1:]] + ([list(R)[:(world + 1) // 2]] if world > 2 else [])
for sub in subsets:
    g = dist.new_group(sub)  # every rank must take part in creating each group
    if rank in sub:
        x = inp(1000, torch.float32, rank).to(dev)
        dist.all_reduce(x, group=g)
        check(f"all_reduce on new_group({sub})", x, sum(inp(1000, torch.float32, r) for r in sub))
for r in R:
    gr = dist.new_group([r])
    if rank == r:
        x = inp(1000, torch.float32, rank).to(dev)
        dist.all_reduce(x, group=gr)
        check(f"all_reduce on new_group([{r}])", x, inp(1000, torch.float32, rank))
dist.barrier()
print(f"[rank {rank}] torch {torch.__version__}: {checks} checks, {len(fails)} failed, {time.time() - t0:.1f} s", flush=True)
dist.destroy_process_group()
sys.exit(1 if fails else 0)
