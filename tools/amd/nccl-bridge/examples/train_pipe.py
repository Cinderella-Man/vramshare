# train_pipe.py: full fine-tuning of a model too big for any one of your cards, split across all of them as a pipeline:
# one stage per card, NVIDIA and AMD mixed, any number of cards. Start it with run-group.sh (one rank per card, in the
# order the stages should go) or run-pair.sh (two cards).
#
# The model: a Qwen3 model folder (config.json, model.safetensors or its shards) read with plain PyTorch, so the same
# code runs on every card. Stage 0 holds the embedding table, the last stage the final norm and the output layer (a
# copy of the table, trained apart, when the model ties them); the card with the most free memory is stage 0, the next
# the last stage (--order auto; --order ranks: rank order). The decoder layers in between are shared out by each card's
# measured speed within its free memory (--split speed, the default; --split memory; or --layers). Standard recipe: fp32 weights, gradients and AdamW's two moments (16 bytes per parameter),
# autocast to bf16 on cards that have it (fp32 on the others: V100 and older), gradient checkpointing per layer,
# cross-entropy in chunks. The pipeline: GPipe (every micro-batch forward, then every one backward), activations and
# their gradients handed on with send / receive in fp32.
#
#   run-group.sh train_pipe.py --model <Qwen3 folder> [--layers 6,10,12] [--accum 8] [--seq 1024] [--steps 12]
#   python train_pipe.py --model <folder>        # one card alone (world size 1): the reference for the losses
#
# Each step prints the loss (on the last stage), the time and tokens per second; the end prints "RESULT ... tokens/s"
# and each stage's memory. Data: --text FILE (needs the tokenizers package), otherwise random token ids (seeded, the
# same on every rank).
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse, json, mmap, struct, sys, time, warnings
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="a Qwen3 model folder (config.json, model.safetensors or shards)")
p.add_argument("--layers", default="", help="decoder layers per stage, comma-separated (default: --split)")
p.add_argument("--split", default="speed", choices=["speed", "memory"],
               help="without --layers: speed = each card times one layer (and the last card the output layer), the "
                    "layers go so that the slowest stage is as fast as it can be, within each card's memory; memory = "
                    "in proportion to free memory")
p.add_argument("--text", help="a text file to train on (default: random token ids)")
p.add_argument("--seq", type=int, default=1024)
p.add_argument("--accum", type=int, default=8, help="micro-batches per optimizer step (the pipeline's depth)")
p.add_argument("--steps", type=int, default=12)
p.add_argument("--warm", type=int, default=2, help="steps left out of the median")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--chunk", type=int, default=512, help="cross-entropy chunk, tokens")
p.add_argument("--reserve", type=float, default=1.5, help="GiB per card kept free when splitting by memory")
p.add_argument("--order", default="auto", choices=["auto", "ranks"],
               help="which card is which stage: auto = the card with the most free memory first (it holds the embedding "
                    "table), the next most last (the output layer), the rest in rank order; ranks = rank order")
p.add_argument("--backend", default="nccl", choices=["nccl", "gloo"],
               help="nccl = this repository's library (card to card, or through system RAM when the slots need it); "
                    "gloo = PyTorch's own CPU backend: every hand-over copied through system RAM, slower, and works "
                    "for any mix of cards without the library")
p.add_argument("--lazy", action="store_true",
               help="nccl: PyTorch's lazy start (a new two-rank communicator for each pair that sends) instead of device_id")
p.add_argument("--compute", default="auto", choices=["auto", "bf16", "fp32"],
               help="each card's compute: auto = bf16 autocast where the card has bf16, fp32 elsewhere")
a = p.parse_args()
torch.manual_seed(0)

world = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
name = torch.cuda.get_device_name(0)
if world > 1:
    # device_id: the communicator starts at once and the stages' sends and receives go over it. Without it (lazy, as
    # PyTorch defaults) PyTorch makes a new two-rank communicator for every pair that sends: through the library each
    # is its own start-up and, between an NVIDIA and an AMD card, its own memory-sharing lanes (VRAM and system RAM).
    kw = {"device_id": dev} if a.backend == "nccl" and not a.lazy else {}
    dist.init_process_group(a.backend, rank=rank, world_size=world, **kw)
cdev = dev if a.backend == "nccl" else torch.device("cpu")  # where the tensors of collective calls live


def log(*x):
    st = f"stage {globals()['stage']}/{world}" if "stage" in globals() else f"rank {rank}/{world}"
    print(f"[{st} {name} {time.strftime('%H:%M:%S')}]", *x, flush=True)


def gib(x):
    return f"{x / 2**30:.2f} GiB"


cfg = json.load(open(os.path.join(a.model, "config.json")))
H, I, V, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
NH, NKV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
HD = cfg.get("head_dim", H // NH)
EPS, THETA = cfg["rms_norm_eps"], cfg.get("rope_theta", 1e6)
idx_file = os.path.join(a.model, "model.safetensors.index.json")
WMAP = json.load(open(idx_file))["weight_map"] if os.path.exists(idx_file) else None


_maps = {}


def st_tensor(k):  # one tensor, read in place from the mapped model file (no copy in RAM: page cache, shared)
    fn = WMAP[k] if WMAP else "model.safetensors"
    if fn not in _maps:
        f = open(os.path.join(a.model, fn), "rb")
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        _maps[fn] = (mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), hdr, 8 + n)
    mm, hdr, base = _maps[fn]
    dts = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    s0, e0 = hdr[k]["data_offsets"]
    dt = dts[hdr[k]["dtype"]]
    with warnings.catch_warnings():  # a read-only buffer: we only read it
        warnings.simplefilter("ignore")
        t = torch.frombuffer(mm, dtype=dt, count=(e0 - s0) // dt.itemsize, offset=base + s0)
    return t.view(hdr[k]["shape"])


class RMSNorm(nn.Module):
    def __init__(s, d):
        super().__init__(); s.weight = nn.Parameter(torch.ones(d))

    def forward(s, x):
        xf = x.float()
        return s.weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)


def rot_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Layer(nn.Module):  # Qwen3's decoder layer
    def __init__(s):
        super().__init__()
        s.q_proj = nn.Linear(H, NH * HD, bias=False); s.k_proj = nn.Linear(H, NKV * HD, bias=False)
        s.v_proj = nn.Linear(H, NKV * HD, bias=False); s.o_proj = nn.Linear(NH * HD, H, bias=False)
        s.q_norm = RMSNorm(HD); s.k_norm = RMSNorm(HD)
        s.gate_proj = nn.Linear(H, I, bias=False); s.up_proj = nn.Linear(H, I, bias=False)
        s.down_proj = nn.Linear(I, H, bias=False)
        s.input_layernorm = RMSNorm(H); s.post_attention_layernorm = RMSNorm(H)

    def forward(s, x, cos, sin):
        b, t, _ = x.shape
        h = s.input_layernorm(x)
        q = s.q_norm(s.q_proj(h).view(b, t, NH, HD)).transpose(1, 2)
        k = s.k_norm(s.k_proj(h).view(b, t, NKV, HD)).transpose(1, 2)
        v = s.v_proj(h).view(b, t, NKV, HD).transpose(1, 2)
        q, k = q.to(v.dtype), k.to(v.dtype)
        c, sn = cos.to(q.dtype), sin.to(q.dtype)
        q, k = q * c + rot_half(q) * sn, k * c + rot_half(k) * sn
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + s.o_proj(o.transpose(1, 2).reshape(b, t, NH * HD))
        h = s.post_attention_layernorm(x)
        return x + s.down_proj(F.silu(s.gate_proj(h)) * s.up_proj(h))


LAYER_NAMES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm",
               "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm",
               "post_attention_layernorm")
per_layer = H * NH * HD + 2 * H * NKV * HD + NH * HD * H + 3 * H * I + 2 * HD + 2 * H  # parameters of one layer
per_table = V * H


# ---- the split: which layers each stage holds
def measure():  # this card's time for one decoder layer (and, on the last card, the output layer), forward + backward
    with torch.device(dev):
        l = Layer()
    x = torch.randn(1, a.seq, H, device=dev, requires_grad=True)
    cos, sin = rope(a.seq, dev)

    def layer():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=adt is not None):
            y = checkpoint(l, x, cos, sin, use_reentrant=False)
        y.float().sum().backward()

    def timed(f, n=3):
        f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n
    tl, th = timed(layer), 0.0
    del l
    if is_last:
        with torch.device(dev):
            norm, head = RMSNorm(H), nn.Linear(H, V, bias=False)
        y = torch.randint(0, V, (1, a.seq), device=dev)

        def out():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=adt is not None):
                tot = 0
                for i in range(0, a.seq, a.chunk):
                    tot = tot + F.cross_entropy(head(norm(x[:, i:i + a.chunk])).float().view(-1, V),
                                                y[:, i:i + a.chunk].reshape(-1), reduction="sum")
            tot.backward()
        th = timed(out)
        del norm, head
    x.grad = None
    del x
    torch.cuda.empty_cache()
    return tl, th


def split_by_memory():
    free = [free_rank[order[st]] - a.reserve for st in range(world)]  # stage order
    act = a.accum * a.seq * H * 4 / 2**30  # each layer's checkpointed input, every micro-batch, fp32
    lay = per_layer * 16 / 2**30 + act      # a layer's training state + its checkpoints
    fixed = [0.0] * world
    fixed[0] += per_table * 16 / 2**30                                   # the embedding table
    fixed[-1] += per_table * 16 / 2**30 + a.chunk * V * 4 * 3 / 2**30   # the output layer, its logits in chunks
    for st in (0, world - 1):
        if free[st] < fixed[st]:
            sys.exit(f"stage {st} (rank {order[st]}) has {free[st] + a.reserve:.1f} GiB free; its "
                     f"{'embedding table' if st == 0 else 'output layer'} alone needs {fixed[st]:.1f} GiB with "
                     f"{a.reserve} kept free: order the cards so bigger ones are first and last (--order), or a smaller model")
    room = [max(0.0, f - x) for f, x in zip(free, fixed)]
    if sum(room) < L * lay:
        sys.exit(f"the model needs about {L * lay + sum(fixed):.1f} GiB across the cards; they have {sum(free):.1f} GiB "
                 f"free (each keeps {a.reserve} GiB): use more cards, a smaller --seq or --accum, or a smaller model")
    cap = [int(r // lay) for r in room]
    if a.split == "speed":
        tl, th = measure()
        t = torch.tensor([tl, th], dtype=torch.float64, device=cdev)
        allt = [torch.zeros_like(t) for _ in range(world)]
        dist.all_gather(allt, t)
        tls, thead = [allt[order[st]][0].item() for st in range(world)], allt[order[-1]][1].item()
        fixed_t = [0.0] * world
        fixed_t[-1] = thead

        def fits(T):  # layers each stage can take within time T and its memory
            return [max(0, min(c, int((T - f) / tl))) for c, f, tl in zip(cap, fixed_t, tls)]
        lo, hi = 0.0, max(fixed_t) + L * max(tls)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if sum(fits(mid)) >= L else (mid, hi)
        n = fits(hi)
        while sum(n) > L:  # the extra layers off the stages that take longest
            i = max((j for j in range(world) if n[j] > 0), key=lambda j: n[j] * tls[j] + fixed_t[j])
            n[i] -= 1
        if rank == 0:
            log("one layer forward + backward, ms per stage: " + ", ".join(f"{x * 1e3:.1f}" for x in tls) +
                f"; the output layer on the last card {thead * 1e3:.1f} ms; stage times "
                + ", ".join(f"{(k * x + f) * 1e3:.0f}" for k, x, f in zip(n, tls, fixed_t)) + " ms")
        return n, free
    want = [L * r / sum(room) for r in room]
    n = [min(int(w), c) for w, c in zip(want, cap)]
    while sum(n) < L:  # the rest to the cards with the most room left
        i = max(range(world), key=lambda j: room[j] - n[j] * lay)
        n[i] += 1
    return n, free


if world > 1:  # which card is which stage
    t = torch.tensor([torch.cuda.mem_get_info()[0] / 2**30], dtype=torch.float64, device=cdev)
    allf = [torch.zeros_like(t) for _ in range(world)]
    dist.all_gather(allf, t)
    free_rank = [x.item() for x in allf]
    order = list(range(world))
    if a.order == "auto":
        big = sorted(range(world), key=lambda r: -free_rank[r])
        order = [big[0]] + [r for r in range(world) if r not in (big[0], big[1])] + [big[1]]
else:
    free_rank, order = [torch.cuda.mem_get_info()[0] / 2**30], [0]
stage = order.index(rank)
is_first, is_last = stage == 0, stage == world - 1
prev_rank = order[stage - 1] if stage > 0 else None
next_rank = order[stage + 1] if stage < world - 1 else None
if a.compute == "auto":  # bf16 where the chip computes it natively; elsewhere fp32 (emulated bf16 was slower than fp32
    # on an RX 6800 XT, RDNA 2; V100 and the GTX 16xx / RTX 20xx Turing cards have no bf16)
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip:
        arch = getattr(props, "gcnArchName", "")
        bf16 = arch.startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12"))
    else:
        bf16 = props.major >= 8
else:
    bf16 = a.compute == "bf16"
adt = torch.bfloat16 if bf16 else None


def rope(t, device):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=device, dtype=torch.float32) / HD))
    fr = torch.arange(t, device=device, dtype=torch.float32)[:, None] * inv[None]
    emb = torch.cat((fr, fr), -1)
    return emb.cos()[None, None], emb.sin()[None, None]


if world > 1:
    if a.layers:
        counts = [int(x) for x in a.layers.split(",")]
        if len(counts) != world or sum(counts) != L:
            sys.exit(f"--layers lists {len(counts)} stages with {sum(counts)} layers; the run has {world} stages and "
                     f"the model {L} layers")
        frees = None
    else:
        counts, frees = split_by_memory()
else:
    counts, frees = [L], None
first = sum(counts[:stage])
mine = range(first, first + counts[stage])
if rank == 0:
    log(f"model {os.path.basename(a.model.rstrip('/'))}: {L} layers, hidden {H}, vocab {V}; layers per stage {counts}, "
        f"stages on ranks {order}" + (f" (free GiB per stage {[round(f + a.reserve, 1) for f in frees]})" if frees else ""))


class Stage(nn.Module):
    def __init__(s):
        super().__init__()
        s.embed = nn.Embedding(V, H) if is_first else None
        s.layers = nn.ModuleList(Layer() for _ in mine)
        s.norm = RMSNorm(H) if is_last else None
        s.lm_head = nn.Linear(H, V, bias=False) if is_last else None

    def load(s):  # each tensor straight from the mapped file to the card, converted there
        def put(prm, k):
            prm.data.copy_(st_tensor(k).to(dev))
        for j, l in enumerate(s.layers):
            for n, prm in l.named_parameters():
                top = n.split(".")[0]
                pre = "mlp." if top in ("gate_proj", "up_proj", "down_proj") else (
                    "self_attn." if top in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm") else "")
                put(prm, f"model.layers.{first + j}.{pre}{n}")
        if is_first:
            put(s.embed.weight, "model.embed_tokens.weight")
        if is_last:
            put(s.norm.weight, "model.norm.weight")
            has_head = "lm_head.weight" in (WMAP or {}) or "lm_head.weight" in _maps.get("model.safetensors", (0, {}, 0))[1]
            put(s.lm_head.weight, "lm_head.weight" if has_head else "model.embed_tokens.weight")

    def forward(s, x, y=None):  # x: token ids (first stage) or the previous stage's activations
        if is_first:
            x = s.embed(x)
        t = x.shape[1]
        cos, sin = rope(t, x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=adt is not None):
            for l in s.layers:
                x = checkpoint(l, x, cos, sin, use_reentrant=False)
            if not is_last:
                return x.float()

            def ce(hc, yc):
                return F.cross_entropy(s.lm_head(s.norm(hc)).float().view(-1, V), yc.reshape(-1), reduction="sum")
            tot = 0
            for i in range(0, t, a.chunk):
                tot = tot + checkpoint(ce, x[:, i:i + a.chunk], y[:, i:i + a.chunk], use_reentrant=False)
            return tot




with torch.device(dev):  # built on the card: no copy of the stage's fp32 weights in system RAM
    model = Stage()
model.load()
_maps.clear()
nparams = sum(q.numel() for q in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, fused=True)
log(f"layers {mine.start}-{mine.stop - 1}{' + embedding' if is_first else ''}{' + norm and output layer' if is_last else ''}: "
    f"{nparams / 1e9:.3f} B parameters, {'bf16' if adt else 'fp32'} compute")

if a.text:
    from tokenizers import Tokenizer
    ids = torch.tensor(Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")).encode(
        open(a.text, encoding="utf-8").read()).ids)
else:
    ids = torch.randint(0, V, (1 << 20,), generator=torch.Generator().manual_seed(1))
NTOK = ids.numel()


def batch(step, mb):  # the same tokens on every rank
    idx = (torch.arange(a.seq + 1) + (step * a.accum + mb) * a.seq) % NTOK
    t = ids[idx][None]
    return t[:, :-1].to(dev), t[:, 1:].to(dev)


times, peak = [], 0
for step in range(a.steps):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ins, outs = [], []
    for mb in range(a.accum):  # every micro-batch forward
        x, y = batch(step, mb)
        if not is_first:
            x = torch.empty(1, a.seq, H, device=cdev)
            dist.recv(x, src=prev_rank)
            x = x.to(dev).requires_grad_()
        o = model(x, y if is_last else None)
        if is_last:
            o = o / (a.accum * a.seq)
        else:
            dist.send(o.detach().to(cdev), dst=next_rank)
        ins.append(x)
        outs.append(o)
    for mb in reversed(range(a.accum)):  # every micro-batch backward, the last first
        if is_last:
            outs[mb].backward()
        else:
            g = torch.empty(1, a.seq, H, device=cdev)
            dist.recv(g, src=next_rank)
            outs[mb].backward(g.to(dev))
        if not is_first:
            dist.send(ins[mb].grad.to(cdev), dst=prev_rank)
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss = (sum(o.detach() for o in outs) if is_last else torch.zeros((), device=dev)).to(cdev)
    if world > 1:
        dist.broadcast(loss, src=order[-1])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if step >= a.warm:
        times.append(dt)
    peak = max(peak, torch.cuda.max_memory_allocated())
    if rank == 0:
        log(f"step {step:3d} loss {loss.item():.5f}  {dt:6.2f} s  {a.accum * a.seq / dt:7.0f} tokens/s")

if times:
    med = sorted(times)[len(times) // 2]
    if rank == 0:
        log(f"RESULT {world} stage(s): median {med:.2f} s a step, {a.accum * a.seq / med:.0f} tokens/s")
log(f"peak memory {gib(peak)} of {gib(torch.cuda.get_device_properties(0).total_memory)}")
if world > 1:
    dist.barrier()
    dist.destroy_process_group()
