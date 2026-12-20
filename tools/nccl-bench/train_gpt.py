#!/usr/bin/env python3
"""GPT training under torchrun (PyTorch DDP), for timing NCCL builds on real LLM training.

A GPT-2-style decoder in plain PyTorch (no downloads): token + position embeddings, pre-norm blocks of causal
self-attention (scaled_dot_product_attention) and a 4x MLP, tied output head. Mixed precision in float16 with a
GradScaler (Tesla V100 and RTX 20xx have no bf16), fp32 master weights, AdamW. Each rank trains on its own fixed
synthetic token stream (seeded per rank). DDP all-reduces the fp32 gradients every optimizer step (25 MiB buckets).

Prints per step loss, then: ms per optimizer step, training tokens per second (all ranks), peak memory per rank, the
final weights' sha256 and whether every rank holds the same weights.

  torchrun --nproc_per_node=2 train_gpt.py [--model 350m|760m|125m] [--micro 4] [--seq 1024] [--accum 1]
          [--accum-ranks 4,22] [--steps 30] [--warmup 5] [--deterministic]
  TRAIN_GPUS=1,2 picks the GPUs (PCI bus order with CUDA_DEVICE_ORDER=PCI_BUS_ID).
  TRAIN_BACKEND=vramshare: the NVIDIA-Intel bridge called directly (tools/amd/nccl-bridge/examples/vramshare_pg.py,
  XCCL_LIB per rank), for an Intel card with an NVIDIA card; the Intel rank runs on PyTorch's XPU build (the device
  type is cuda or xpu, whichever this PyTorch has; XCCL_DEVICE_TYPE overrides).

--compress bf16: DDP sends the gradients in bf16 (PyTorch's own hook), half the bytes on the link.
--accum N: N micro-batches per optimizer step, gradients synced only on the last (DDP no_sync), as real training
does to amortise communication. --accum-ranks A0,A1,...: each rank its own number of micro-batches per step (more
for a faster card), every micro-batch's loss weighted so the step's gradient is the mean over all of them, as with
an even split (equal counts weight the losses as --accum does). --deterministic: exact (math) attention and deterministic kernels, for comparing
weights between NCCL builds bit for bit; slower, use for correctness, not speed.
"""
import argparse
import hashlib
import math
import os
import time
from contextlib import nullcontext

import sys

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# the card's device type: cuda (NVIDIA, or AMD through ROCm) or xpu (Intel)
DT = os.environ.get('XCCL_DEVICE_TYPE') or (
    'cuda' if torch.cuda.is_available() else
    'xpu' if getattr(torch, 'xpu', None) is not None and torch.xpu.is_available() else 'cuda')
ACC = getattr(torch, DT)

SIZES = {  # layers, width, heads: parameters with a 32k vocabulary
    '125m': (12, 768, 12),
    '350m': (24, 1024, 16),
    '760m': (24, 1536, 16),
}


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q, k, v = (z.view(b, t, self.h, d // self.h).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, layers, d, h, vocab, seq):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='350m', choices=sorted(SIZES))
    ap.add_argument('--vocab', type=int, default=32000)
    ap.add_argument('--seq', type=int, default=1024)
    ap.add_argument('--micro', type=int, default=4, help='sequences per micro-batch per rank')
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--accum-ranks', default='', help='micro-batches per step for each rank, e.g. 4,22 (overrides --accum)')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--deterministic', action='store_true')
    ap.add_argument('--opt', default='adamw', choices=['adamw', 'sgd'],
                    help='sgd: plain SGD without gradient clipping (whose arithmetic every card does the same way)')
    ap.add_argument('--compress', default='none', choices=['none', 'bf16'],
                    help='bf16: DDP sends the gradients in bf16 (PyTorch\'s own bf16_compress_hook), half the bytes')
    a = ap.parse_args()

    rank, world, local = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
    accs = [int(x) for x in a.accum_ranks.split(',')] if a.accum_ranks else [a.accum] * world
    assert len(accs) == world and min(accs) >= 1, f'--accum-ranks needs {world} counts of at least 1'
    acc, total = accs[rank], sum(accs)
    gpus = [int(x) for x in os.environ.get('TRAIN_GPUS', ','.join(map(str, range(world)))).split(',')]
    dev = torch.device(DT, gpus[local])
    ACC.set_device(dev)
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    backend = os.environ.get('TRAIN_BACKEND', 'nccl')
    if backend == 'vramshare':
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'amd', 'nccl-bridge', 'examples'))
        import vramshare_pg  # noqa: F401  (registers the backend)
    dist.init_process_group(backend, **({'device_id': dev} if backend == 'nccl' else {}))

    torch.manual_seed(1234)
    layers, d, h = SIZES[a.model]
    model = GPT(layers, d, h, a.vocab, a.seq).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index], gradient_as_bucket_view=True)
    if a.compress == 'bf16':
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        ddp.register_comm_hook(None, default_hooks.bf16_compress_hook)
    if a.opt == 'sgd':
        opt = torch.optim.SGD(ddp.parameters(), lr=1e-3, foreach=False)
    else:
        opt = torch.optim.AdamW(ddp.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=False, foreach=True)
    scaler = torch.amp.GradScaler(DT)
    g = torch.Generator(device=dev)
    g.manual_seed(1000 + rank)
    if rank == 0:
        cap = torch.cuda.get_device_capability(dev) if DT == 'cuda' else None
        card = f'sm_{cap[0]}{cap[1]}' if cap else ACC.get_device_name(dev)
        print(f'# GPT {a.model}: {layers} layers x {d}, {h} heads, vocab {a.vocab}, {nparams / 1e6:.0f} M parameters '
              f'({nparams * 4 / 2**20:.0f} MiB of fp32 gradients per step); {world} ranks on GPUs {gpus[:world]}; '
              f'micro {a.micro} x {a.seq} tokens, accum {"/".join(map(str, accs))}: {a.micro * a.seq * total} tokens per step; '
              f'float16 autocast; deterministic {a.deterministic}; rank 0 {card}; backend {backend}', flush=True)

    tokens_per_step = a.micro * a.seq * total
    t0 = None
    for step in range(a.warmup + a.steps):
        if step == a.warmup:
            ACC.synchronize()
            dist.barrier()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for m in range(acc):
            x = torch.randint(0, a.vocab, (a.micro, a.seq + 1), device=dev, generator=g)
            ctx = ddp.no_sync() if m < acc - 1 else nullcontext()
            with ctx:
                with torch.autocast(DT, dtype=torch.float16):
                    logits = ddp(x[:, :-1])
                    # DDP averages over ranks: world / total makes it the mean over every rank's micro-batches
                    loss = F.cross_entropy(logits.float().view(-1, a.vocab), x[:, 1:].reshape(-1)) * world / total
                scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if a.opt == 'adamw':
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 5 == 0 or step == a.warmup + a.steps - 1:
            lv = loss.detach() * total / world
            dist.all_reduce(lv)
            if rank == 0:
                print(f'step {step:3d} loss {lv.item() / world:.6f}', flush=True)
    ACC.synchronize()
    dt = time.time() - t0
    ms = dt * 1000 / a.steps
    tps = tokens_per_step * a.steps / dt
    peak = torch.tensor([ACC.max_memory_allocated(dev) / 2**30], device=dev)
    peaks = [torch.zeros_like(peak) for _ in range(world)]
    dist.all_gather(peaks, peak)
    hsh = hashlib.sha256()
    for p in model.parameters():
        hsh.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    digest = hsh.hexdigest()[:16]
    dv = torch.tensor([int(digest, 16) & 0x7fffffffffffffff], device=dev, dtype=torch.int64)
    lo, hi = dv.clone(), dv.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    # how far apart the ranks' weights are (not bit-identical when two kinds of card do the optimizer's arithmetic)
    flat = torch.cat([p.detach().float().reshape(-1) for p in model.parameters()])
    ref = flat.clone()
    dist.broadcast(ref, 0)
    md = (flat - ref).abs().max()
    rel = md / ref.abs().max().clamp_min(1e-30)
    dist.all_reduce(md, op=dist.ReduceOp.MAX)
    dist.all_reduce(rel, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f'# weights: max |rank - rank 0| {md.item():.3e} ({rel.item():.2e} of the largest weight); optimizer {a.opt}', flush=True)
    if rank == 0:
        print(f'# {ms:.1f} ms per step, {tps:,.0f} training tokens/s (steps {a.warmup}-{a.warmup + a.steps - 1}); '
              f'peak GiB per rank {" ".join(f"{p.item():.1f}" for p in peaks)}; final weights sha256 {digest}; '
              f'ranks agree: {lo.item() == hi.item()}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
