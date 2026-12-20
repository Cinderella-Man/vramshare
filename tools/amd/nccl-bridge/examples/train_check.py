"""train_check.py: one training job across cards of any vendor, one process per card (two or more).

A student MLP learns a fixed teacher MLP (MSE). Every step draws a global batch on the CPU from a seed (identical on
every rank and build); rank r trains on its own rows of it (--batch each, or --rows per rank for cards of different
speeds: each rank's loss is then weighted by its share, so the gradient is still the mean over all rows). The
single-card run trains on all the rows and prints the loss of each rank's part, so its numbers line up with the
ranks' numbers line by line.

  python train_check.py --mode single [--ranks N] [--rows ...]      # one card, all rows
  RANK=.. WORLD_SIZE=.. MASTER_ADDR=.. MASTER_PORT=.. python train_check.py --mode ddp --backend gloo|nccl
  ... --backend vramshare  the bridge called directly (vramshare_pg.py): an Intel card with an NVIDIA card
  ... --mode fsdp --backend nccl                                    # FSDP2 (fully_shard)
  ... --compress bf16      the gradients go in bf16 (DDP: PyTorch's own hook; FSDP2: reduce_dtype): half their bytes
  ... --accum 4            4 micro-batches a step, one gradient sync (DDP's no_sync, FSDP2's set_requires_gradient_sync)

Prints one line per step (loss of each part, step time) and at the end the median step time and rows per second and,
for DDP, the largest parameter difference between the ranks (compared on the CPU over a gloo group).
"""
import argparse
import os
import statistics
import time

import torch
import torch.nn as nn

import accel  # the card's device type: cuda (NVIDIA, AMD through ROCm) or xpu (Intel)

if os.environ.get("XDEBUG"):
    import faulthandler

    faulthandler.dump_traceback_later(int(os.environ["XDEBUG"]), repeat=True)

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["single", "ddp", "fsdp"], default="single")
p.add_argument("--backend", default="gloo")
p.add_argument("--steps", type=int, default=30)
p.add_argument("--batch", type=int, default=64, help="rows per rank (the single run uses 2x)")
p.add_argument("--width", type=int, default=4096)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--din", type=int, default=1024)
p.add_argument("--lr", type=float, default=0.02)
p.add_argument("--dtype", default="float32", choices=["float32", "float16"])
p.add_argument("--bucket-mb", type=float, default=25.0)
p.add_argument("--device-id", action="store_true",
               help="init_process_group(device_id=...): eager NCCL init, so new groups are made by ncclCommSplit")
p.add_argument("--compress", choices=["none", "bf16", "fp16"], default="none",
               help="send the gradients in bf16 / fp16, half their bytes on the link (ddp: PyTorch's own DDP comm hook; "
                    "fsdp: MixedPrecisionPolicy(reduce_dtype=...), the parameters still gathered in their own dtype)")
p.add_argument("--rows", default="",
               help="rows per rank, comma-separated (e.g. 64,32,16 for a fast, a middle and a slow card); each rank's "
                    "loss is weighted by its share, so the gradient is still the mean over all rows (default: --batch each)")
p.add_argument("--ranks", type=int, default=2, help="single: how many ranks' data the one-card run stands for")
p.add_argument("--accum", type=int, default=1,
               help="micro-batches per optimizer step; the gradients are synced only on the last one (ddp: no_sync on "
                    "the others; fsdp: set_requires_gradient_sync(False) on the others)")
p.add_argument("--hsdp", action="store_true",
               help="fsdp on a 2-D mesh (1 x world: replicate x shard), so PyTorch makes a one-rank group too")
args = p.parse_args()

dev = accel.device(0)
accel.mod.set_device(dev)
build = accel.build()
name = accel.mod.get_device_name(0)


def mlp(seed):
    g = torch.Generator().manual_seed(seed)
    layers, d = [], args.din
    for _ in range(args.depth):
        lin = nn.Linear(d, args.width)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) / d**0.5)
            lin.bias.zero_()
        layers += [lin, nn.ReLU()]
        d = args.width
    out = nn.Linear(d, args.din)
    with torch.no_grad():
        out.weight.copy_(torch.randn(out.weight.shape, generator=g) / d**0.5)
        out.bias.zero_()
    layers.append(out)
    return nn.Sequential(*layers)


teacher = mlp(1).to(dev).eval()
student = mlp(2).to(dev)
nparams = sum(q.numel() for q in student.parameters())

rank, world = 0, 1
if args.mode != "single":
    import torch.distributed as dist

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    kw = {"device_id": dev} if args.device_id else {}
    dist.init_process_group(backend=accel.backend(args.backend), rank=rank, world_size=world, **kw)
    cpu_group = dist.new_group(backend="gloo")
    if args.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(student, device_ids=[0], bucket_cap_mb=args.bucket_mb)
        if args.compress != "none":
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as dh
            model.register_comm_hook(None, dh.bf16_compress_hook if args.compress == "bf16" else dh.fp16_compress_hook)
    else:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh(accel.TYPE, (1, world), mesh_dim_names=("replicate", "shard")) if args.hsdp \
            else init_device_mesh(accel.TYPE, (world,))
        rdt = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.compress]
        mp = {"mp_policy": MixedPrecisionPolicy(reduce_dtype=rdt)} if rdt is not None else {}
        for m in student:
            if isinstance(m, nn.Linear):
                fully_shard(m, mesh=mesh, **mp)
        fully_shard(student, mesh=mesh, **mp)
        model = student
else:
    model = student

opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
B = args.batch
W = world if world > 1 else args.ranks
rows = [int(v) for v in args.rows.split(",")] if args.rows else [B] * W
assert len(rows) == W, f"--rows lists {len(rows)} ranks, the run has {W}"
off = [sum(rows[:r]) for r in range(W)]
total = sum(rows)
weight = rows[rank] * world / total if world > 1 else 1.0  # DDP / FSDP average over ranks: this makes it the row mean
print(f"[rank {rank}] {name}, {build}, mode {args.mode}, backend {args.backend if world > 1 else '-'}, "
      f"{nparams/1e6:.1f} M parameters, rows per rank {rows}", flush=True)

import contextlib

A = args.accum
times = []
for step in range(args.steps):
    batches = []
    for k in range(A):
        g = torch.Generator().manual_seed(1000 + step * A + k)
        x = torch.randn(total, args.din, generator=g)
        with torch.no_grad():
            y = teacher(x.to(dev))
        if world > 1:
            a, b = off[rank], off[rank] + rows[rank]
            batches.append((x[a:b].to(dev), y[a:b]))
        else:
            batches.append((x.to(dev), y))
    accel.mod.synchronize()
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    for k, (xs, ys) in enumerate(batches):
        last = k == A - 1
        ctx = model.no_sync() if (args.mode == "ddp" and not last) else contextlib.nullcontext()
        if args.mode == "fsdp" and A > 1:
            model.set_requires_gradient_sync(last)  # reduce-scatter only after the last micro-batch
        with ctx:
            out = model(xs)
            loss = nn.functional.mse_loss(out, ys)  # this rank's rows (one card: all of them)
            if world > 1:
                halves = [loss.detach()]
            else:
                with torch.no_grad():  # each rank's part, to compare with the ranks' own losses
                    halves = [nn.functional.mse_loss(out[o:o + n], ys[o:o + n]) for o, n in zip(off, rows)]
            (loss * weight / A).backward()
    opt.step()
    accel.mod.synchronize()
    dt = time.perf_counter() - t0
    if step >= 3:
        times.append(dt)
    print(f"[rank {rank}] step {step:3d} loss " + " ".join(f"{h.item():.6f}" for h in halves) + f"  {dt*1e3:8.2f} ms",
          flush=True)

med = statistics.median(times) if times else float("nan")
print(f"[rank {rank}] median step {med*1e3:.2f} ms over steps 3-{args.steps-1}; {total * A / med:.0f} rows/s "
      f"(both ranks; accum {A}, compress {args.compress})", flush=True)

# The parameters compared a million elements at a time, straight from the card (rank 0's piece broadcast over the
# gloo group, not the library under test), in their own dtype: exact (a - b is 0 only when a == b), and each rank's CPU
# holds two pieces at a time (all of them at once in float64 was ~1 GB a rank, and five ranks of an 8 GB machine were
# killed for it after their training had passed). The sum is accumulated in float64.
def compare(tensors, piece=1 << 20):
    diff, psum = 0.0, 0.0
    for t in tensors:
        flat = t.detach().reshape(-1)
        for i in range(0, flat.numel(), piece):
            mine = flat[i:i + piece].cpu()
            psum += mine.double().sum().item()
            if world > 1:
                other = mine.clone()
                dist.broadcast(other, src=0, group=cpu_group)
                diff = max(diff, (mine - other).abs().max().item())
    return diff, psum


if args.mode == "ddp":
    diff, psum = compare(model.module.parameters())
    print(f"[rank {rank}] parameters: max |rank{rank} - rank0| = {diff:.3e}, sum {psum:.9e}", flush=True)
elif args.mode == "fsdp":
    diff, _ = compare(v.full_tensor() for v in model.state_dict().values())
    print(f"[rank {rank}] gathered parameters: max |rank{rank} - rank0| = {diff:.3e}", flush=True)
else:
    _, psum = compare(model.parameters())
    print(f"[rank 0] parameters: sum {psum:.9e}", flush=True)

if world > 1:
    dist.barrier(group=cpu_group)
    dist.destroy_process_group()
