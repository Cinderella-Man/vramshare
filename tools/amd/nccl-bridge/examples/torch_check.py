"""torch_check.py: every torch.distributed operation through backend "nccl" (= the bridge when it is preloaded),
against values computed on the host. Two ranks; inputs are small integers, so every dtype's expected
result is exact (fp16/bf16 included). Run under the same launcher as train_check.py (run-pair.sh) (RANK, WORLD_SIZE, MASTER_ADDR,
MASTER_PORT). Prints one line per failed check and a summary; exit code 1 on any failure.
"""
import os
import sys
import time

import torch
import torch.distributed as dist

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
assert world == 2
dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev if os.environ.get("DEVICE_ID") else None)
fails, checks = [], 0
peer = 1 - rank


def check(name, got, want):
    global checks
    checks += 1
    got = got.detach().cpu()
    want = want.to(got.dtype).cpu() if isinstance(want, torch.Tensor) else torch.tensor(want, dtype=got.dtype)
    if got.shape != want.shape or not torch.equal(got, want):
        diff = "shape" if got.shape != want.shape else f"{(got != want).sum().item()} of {got.numel()} differ"
        fails.append(f"{name}: {diff}")
        print(f"[rank {rank}] FAIL {name}: {diff}", flush=True)


def inp(n, dtype, r, salt=0):  # rank r's input: small integers
    v = (torch.arange(n) * 3 + salt) % 11 + 1 + 2 * r
    return v.to(dtype)


DT = [torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int32, torch.int64, torch.uint8, torch.int8]
SIZES = [1, 7, 4096, 65537, 1 << 20]
t0 = time.time()
for dt in DT:
    for n in SIZES:
        a, b = inp(n, dt, 0), inp(n, dt, 1)
        mine = (a if rank == 0 else b).to(dev)
        ops = [("SUM", dist.ReduceOp.SUM, a.long() + b.long()), ("MAX", dist.ReduceOp.MAX, torch.maximum(a, b)),
               ("MIN", dist.ReduceOp.MIN, torch.minimum(a, b))]
        if n <= 4096:
            ops.append(("PRODUCT", dist.ReduceOp.PRODUCT, a.long() * b.long()))
        if dt.is_floating_point:
            ops.append(("AVG", dist.ReduceOp.AVG, (a.double() + b.double()) / 2))
        for nm, op, want in ops:
            if dt in (torch.uint8, torch.int8) and nm in ("SUM", "PRODUCT"):
                want = want.to(torch.int64) % 256
                want = want.to(torch.uint8).to(dt) if dt == torch.int8 else want
            x = mine.clone()
            dist.all_reduce(x, op=op)
            check(f"all_reduce {nm} {dt} n={n}", x, want)
        # reduce to each root
        for root in (0, 1):
            x = mine.clone()
            dist.reduce(x, dst=root, op=dist.ReduceOp.SUM)
            if rank == root:
                w = (a.long() + b.long())
                if dt in (torch.uint8, torch.int8):
                    w = w % 256
                    w = w.to(torch.uint8).to(dt) if dt == torch.int8 else w
                check(f"reduce SUM root={root} {dt} n={n}", x, w)
        # broadcast from each root
        for root in (0, 1):
            x = mine.clone()
            dist.broadcast(x, src=root)
            check(f"broadcast root={root} {dt} n={n}", x, a if root == 0 else b)
        # all_gather (list) and all_gather_into_tensor
        outs = [torch.empty_like(mine) for _ in range(2)]
        dist.all_gather(outs, mine)
        check(f"all_gather {dt} n={n}", torch.cat(outs), torch.cat([a, b]))
        flat = torch.empty(2 * n, dtype=dt, device=dev)
        dist.all_gather_into_tensor(flat, mine)
        check(f"all_gather_into_tensor {dt} n={n}", flat, torch.cat([a, b]))
        # reduce_scatter_tensor: rank r gets block r of the sum of both inputs of length 2n
        big_a, big_b = inp(2 * n, dt, 0, 5), inp(2 * n, dt, 1, 5)
        out = torch.empty(n, dtype=dt, device=dev)
        dist.reduce_scatter_tensor(out, (big_a if rank == 0 else big_b).to(dev), op=dist.ReduceOp.SUM)
        w = big_a.long() + big_b.long()
        if dt in (torch.uint8, torch.int8):
            w = w % 256
            w = w.to(torch.uint8).to(dt) if dt == torch.int8 else w
        check(f"reduce_scatter_tensor SUM {dt} n={n}", out, w[rank * n:(rank + 1) * n])
    # all_to_all_single, even and uneven splits
    for n in (4, 4097, 100000):
        src = [inp(2 * n, dt, r, 9) for r in range(2)]
        out = torch.empty(2 * n, dtype=dt, device=dev)
        dist.all_to_all_single(out, src[rank].to(dev))
        check(f"all_to_all_single even {dt} n={n}", out, torch.cat([src[0][rank * n:(rank + 1) * n], src[1][rank * n:(rank + 1) * n]]))
        # uneven: rank r sends (r+1)*k to rank 0 and the rest of its 3k elements to rank 1
        k = n
        sends = [[k, 2 * k], [2 * k, k]]  # sends[r] = what rank r sends to ranks 0, 1
        srcu = [inp(3 * k, dt, r, 13) for r in range(2)]
        recv_sizes = [sends[0][rank], sends[1][rank]]
        out = torch.empty(sum(recv_sizes), dtype=dt, device=dev)
        dist.all_to_all_single(out, srcu[rank].to(dev), output_split_sizes=recv_sizes, input_split_sizes=sends[rank])
        parts = []
        for r in range(2):
            off = sum(sends[r][:rank])
            parts.append(srcu[r][off:off + sends[r][rank]])
        check(f"all_to_all_single uneven {dt} n={n}", out, torch.cat(parts))

# premul sum (FSDP's gradient pre-division), float types
for dt in (torch.float32, torch.float16, torch.bfloat16):
    a, b = inp(4096, dt, 0), inp(4096, dt, 1)
    x = (a if rank == 0 else b).to(dev)
    op = dist._make_nccl_premul_sum(0.5)
    dist.all_reduce(x, op=op)
    check(f"all_reduce PREMUL_SUM 0.5 {dt}", x, (a.double() + b.double()) * 0.5)
    out = torch.empty(2048, dtype=dt, device=dev)
    dist.reduce_scatter_tensor(out, (a if rank == 0 else b).to(dev), op=op)
    check(f"reduce_scatter_tensor PREMUL_SUM 0.5 {dt}", out, ((a.double() + b.double()) * 0.5)[rank * 2048:(rank + 1) * 2048])

# gather / scatter / send / recv / batch_isend_irecv / barrier
for dt in (torch.float32, torch.int64):
    a, b = inp(5000, dt, 0), inp(5000, dt, 1)
    mine = (a if rank == 0 else b).to(dev)
    for root in (0, 1):
        gl = [torch.empty_like(mine) for _ in range(2)] if rank == root else None
        dist.gather(mine, gather_list=gl, dst=root)
        if rank == root:
            check(f"gather root={root} {dt}", torch.cat(gl), torch.cat([a, b]))
        out = torch.empty_like(mine)
        sl = [inp(5000, dt, 0, 21).to(dev), inp(5000, dt, 1, 21).to(dev)] if rank == root else None
        dist.scatter(out, scatter_list=sl, src=root)
        check(f"scatter root={root} {dt}", out, inp(5000, dt, rank, 21))
    out = torch.empty_like(mine)
    if rank == 0:
        dist.send(mine, dst=1)
        dist.recv(out, src=1)
    else:
        dist.recv(out, src=0)
        dist.send(mine, dst=0)
    check(f"send/recv {dt}", out, b if rank == 0 else a)
    out = torch.empty_like(mine)
    reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, mine, peer), dist.P2POp(dist.irecv, out, peer)])
    for r in reqs:
        r.wait()
    check(f"batch_isend_irecv {dt}", out, b if rank == 0 else a)
dist.barrier()
# async work handles and a second stream
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    x = inp(1 << 16, torch.float32, rank).to(dev)
    w = dist.all_reduce(x, async_op=True)
w.wait()
torch.cuda.synchronize()
check("all_reduce async on a side stream", x, inp(1 << 16, torch.float32, 0) + inp(1 << 16, torch.float32, 1))
# a new group of both ranks and a one-rank group
g2 = dist.new_group([0, 1])
g1 = dist.new_group([rank]) if False else None
x = inp(1000, torch.float32, rank).to(dev)
dist.all_reduce(x, group=g2)
check("all_reduce on new_group([0, 1])", x, inp(1000, torch.float32, 0) + inp(1000, torch.float32, 1))
for r in (0, 1):  # every rank must take part in creating each group
    gr = dist.new_group([r])
    if rank == r:
        x = inp(1000, torch.float32, rank).to(dev)
        dist.all_reduce(x, group=gr)
        check(f"all_reduce on new_group([{r}])", x, inp(1000, torch.float32, rank))
dist.barrier()
print(f"[rank {rank}] torch {torch.__version__}: {checks} checks, {len(fails)} failed, {time.time() - t0:.1f} s", flush=True)
dist.destroy_process_group()
sys.exit(1 if fails else 0)
