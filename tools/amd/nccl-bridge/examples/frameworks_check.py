"""frameworks_check.py: training frameworks over backend "nccl" (= the bridge when it is preloaded) on any number of
ranks (one process per card, NVIDIA and AMD mixed), each result checked against a computation that needs no
communication.

  run-group.sh frameworks_check.py dtensor      # tensor parallel (DTensor ColwiseParallel + RowwiseParallel MLP) vs the full MLP
  run-group.sh frameworks_check.py pipeline     # torch.distributed.pipelining, one stage per rank, GPipe, 4 micro-batches vs one device
  run-group.sh frameworks_check.py zero1|zero2|zero3   # DeepSpeed ZeRO: every rank's parameters equal, and equal to one device's
  run-group.sh frameworks_check.py accelerate   # Hugging Face Accelerate data parallel: the same

The rank's python needs the framework (DeepSpeed, Accelerate). fp32 throughout; a check passes within 1e-5 relative
(sums in a different order) or exactly where the bits must match. Prints "<mode>: PASS" or the failed checks.
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn

mode = sys.argv[1]
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(0)
dev = torch.device("cuda:0")
fails = []


def close(name, a, b, tol=1e-5):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    err = ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()
    ok = err <= tol
    print(f"[rank {rank}] {'ok  ' if ok else 'FAIL'} {name}: rel err {err:.2e}", flush=True)
    if not ok:
        fails.append(name)


def same_on_both(name, t):
    t = t.detach().double().reshape(-1)
    other = t.clone()
    dist.broadcast(other, src=0)
    d = (t - other).abs().max().item()
    ok = d == 0.0
    print(f"[rank {rank}] {'ok  ' if ok else 'FAIL'} {name}: max |rank{rank} - rank0| = {d:.3e}", flush=True)
    if not ok:
        fails.append(name)


def mlp(d=256, h=None, seed=0):  # the hidden size divides by the rank count (tensor parallel splits it)
    h = h or (1024 if 1024 % world == 0 else 256 * world)
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))


def batch(step, n=None, d=256):  # 16 rows per rank
    n = n or 16 * world
    g = torch.Generator().manual_seed(100 + step)
    return torch.randn(n, d, generator=g), torch.randn(n, d, generator=g)


if mode == "dtensor":
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    dist.init_process_group("nccl", rank=rank, world_size=world)
    mesh = init_device_mesh("cuda", (world,))
    ref, tp = mlp().to(dev), mlp().to(dev)
    tp = parallelize_module(tp, mesh, {"0": ColwiseParallel(), "2": RowwiseParallel()})
    o_ref, o_tp = torch.optim.SGD(ref.parameters(), lr=0.05), torch.optim.SGD(tp.parameters(), lr=0.05)
    for step in range(5):
        x, y = (t.to(dev) for t in batch(step))
        for m, o in ((ref, o_ref), (tp, o_tp)):
            o.zero_grad()
            loss = nn.functional.mse_loss(m(x), y)
            loss.backward()
            o.step()
            if m is ref:
                l_ref = loss
            else:
                l_tp = loss
        close(f"step {step} loss (TP vs full)", l_tp, l_ref)
    full = tp[0].weight.full_tensor()
    close("first layer's weight after 5 steps (TP vs full)", full, ref[0].weight)

elif mode == "pipeline":
    from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

    dist.init_process_group("nccl", rank=rank, world_size=world)
    # PyTorch 2.15 changed how pipelining starts (an all-reduce among the ranks and a pre-connection before the first
    # step); 2.14 sends the shapes between stages straight away. Ranks on different versions wait for each other for
    # ever, so the versions are compared first.
    # (major, minor) as a tensor: all_gather_object needs NumPy on 2.14
    mine = torch.tensor([int(x) for x in torch.__version__.split("+")[0].split(".")[:2]], device=dev)
    got = [torch.zeros_like(mine) for _ in range(world)]
    dist.all_gather(got, mine)
    vers = [".".join(str(n) for n in t.tolist()) for t in got]
    if len(set(vers)) > 1:
        print(f"[rank {rank}] pipeline: FAIL PyTorch versions differ across the ranks ({', '.join(vers)}): pipelining "
              "starts differently from 2.15 on, and mixed versions would wait for each other. Run every rank on one "
              "PyTorch version (for an AMD card in a container: an image with the NVIDIA side's version).", flush=True)
        dist.destroy_process_group()
        sys.exit(1)
    torch.manual_seed(0)
    layers = []  # world linear layers with a GELU between: one stage (a Linear and its GELU) per rank
    for i in range(world):
        layers.append(nn.Linear(256 if i == 0 else 1024, 256 if i == world - 1 else 1024))
        if i < world - 1:
            layers.append(nn.GELU())
    full = nn.Sequential(*layers).to(dev)
    ref = nn.Sequential(*[type(m)(*([m.in_features, m.out_features] if isinstance(m, nn.Linear) else [])) for m in full]).to(dev)
    ref.load_state_dict(full.state_dict())
    kids = list(full.children())
    part = nn.Sequential(*kids[2 * rank:2 * rank + 2])
    stage = PipelineStage(part, rank, world, dev)
    loss_fn = nn.MSELoss()
    sched = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)
    opt, o_ref = torch.optim.SGD(part.parameters(), lr=0.05), torch.optim.SGD(ref.parameters(), lr=0.05)
    for step in range(5):
        x, y = (t.to(dev) for t in batch(step))
        opt.zero_grad()
        losses = []
        if rank == 0:
            sched.step(x)
        elif rank == world - 1:
            sched.step(target=y, losses=losses)
        else:
            sched.step()
        opt.step()
        o_ref.zero_grad()
        # the reference: the mean of the 4 micro-batch losses (the schedule averages their gradients: scale_grads)
        lr_ = sum(loss_fn(ref(xm), ym) for xm, ym in zip(x.chunk(4), y.chunk(4))) / 4
        lr_.backward()
        o_ref.step()
        if rank == world - 1:
            close(f"step {step} loss (pipeline vs one device)", sum(losses) / 4, lr_)
    mine = [p for p in part.parameters()]
    refs = list(ref.parameters())[2 * rank:2 * rank + 2]  # this stage's Linear: weight, bias
    close(f"stage {rank}'s parameters after 5 steps", torch.cat([p.reshape(-1) for p in mine]), torch.cat([p.reshape(-1) for p in refs]), 1e-4)

elif mode.startswith("zero"):
    import deepspeed

    stage = int(mode[-1])
    deepspeed.init_distributed(dist_backend="nccl")
    model = mlp()
    cfg = {"train_micro_batch_size_per_gpu": 16, "gradient_accumulation_steps": 1,
           "optimizer": {"type": "SGD", "params": {"lr": 0.05}},
           "zero_optimization": {"stage": stage}, "fp16": {"enabled": False}, "bf16": {"enabled": False},
           "zero_allow_untested_optimizer": True,  # plain SGD: DeepSpeed's own Adam would build CUDA extensions
           "steps_per_print": 1000000}
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=cfg)
    first = last = None
    for step in range(8):
        x, y = batch(step)
        x, y = x[rank * 16:(rank + 1) * 16].to(dev), y[rank * 16:(rank + 1) * 16].to(dev)
        loss = nn.functional.mse_loss(engine(x), y)
        engine.backward(loss)
        engine.step()
        lt = loss.detach().clone()
        dist.all_reduce(lt)
        first = lt.item() / world if first is None else first
        last = lt.item() / world
    print(f"[rank {rank}] ZeRO-{stage}: mean loss {first:.6f} -> {last:.6f}", flush=True)
    if stage == 3:
        try:
            from deepspeed.runtime.zero.partition_parameters import GatheredParameters
        except ImportError:
            from deepspeed.zero import GatheredParameters
        with GatheredParameters(list(engine.module.parameters())):
            flat = torch.cat([p.detach().reshape(-1).clone() for p in engine.module.parameters()])
    else:
        flat = torch.cat([p.detach().reshape(-1) for p in engine.module.parameters()])
    same_on_both(f"ZeRO-{stage} parameters after 8 steps", flat)
    # the reference: the same SGD on one device over every rank's rows (the mean loss of equal shares = the mean of all)
    ref = mlp().to(dev)
    o_ref = torch.optim.SGD(ref.parameters(), lr=0.05)
    for step in range(8):
        x, y = (t.to(dev) for t in batch(step))
        o_ref.zero_grad()
        nn.functional.mse_loss(ref(x), y).backward()
        o_ref.step()
    close(f"ZeRO-{stage} parameters after 8 steps (vs one device)", flat, torch.cat([p.detach().reshape(-1) for p in ref.parameters()]))

elif mode == "accelerate":
    from accelerate import Accelerator

    acc = Accelerator()
    model = mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    model, opt = acc.prepare(model, opt)
    for step in range(8):
        x, y = batch(step)
        x, y = x[rank * 16:(rank + 1) * 16].to(acc.device), y[rank * 16:(rank + 1) * 16].to(acc.device)
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        acc.backward(loss)
        opt.step()
    flat = torch.cat([p.detach().reshape(-1) for p in acc.unwrap_model(model).parameters()])
    same_on_both("Accelerate DDP parameters after 8 steps", flat)
    ref = mlp().to(dev)
    o_ref = torch.optim.SGD(ref.parameters(), lr=0.05)
    for step in range(8):
        x, y = (t.to(dev) for t in batch(step))
        o_ref.zero_grad()
        nn.functional.mse_loss(ref(x), y).backward()
        o_ref.step()
    close("Accelerate parameters after 8 steps (vs one device)", flat, torch.cat([p.detach().reshape(-1) for p in ref.parameters()]))
    print(f"[rank {rank}] accelerate: {acc.distributed_type}, {acc.num_processes} processes", flush=True)

print(f"[rank {rank}] {mode}: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}", flush=True)
dist.barrier()
dist.destroy_process_group()
sys.exit(1 if fails else 0)
