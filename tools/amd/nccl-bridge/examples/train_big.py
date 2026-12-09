# train_big.py: full fine-tuning of a model whose training state does not fit the NVIDIA card, with its embedding
# table (and the table's optimizer state) on the AMD card, or in system RAM, or nowhere else (to see it fail).
#
# The model: a Qwen3 model folder (config.json, model.safetensors) read with plain PyTorch, so the same code runs on
# both cards. Its output layer is untied from the embedding (a copy, trained apart, when the model ties them): for
# Qwen3-0.6B that is 0.75 B parameters and 12 GB of training state in the standard recipe (fp32 weights and gradients,
# AdamW's two fp32 moments: 16 bytes per parameter), more than a 12 GB card holds. Recipe: bf16 autocast, gradient
# checkpointing per layer, cross-entropy in chunks, micro-batches of one sequence, gradient accumulation, AdamW.
#
# --mode
#   pair          the NVIDIA card trains the layers and the output layer; the AMD card holds the embedding table, looks
#                 up each micro-batch's rows, receives their gradient and runs the table's AdamW step. Start it on both
#                 cards with run-pair.sh (the NVIDIA rank is rank 0). --backend gloo: the same through PyTorch's own
#                 gloo backend, without this repository's library
#   ram           one process on the NVIDIA card, the table in system RAM: lookup and AdamW on the CPU (sparse gradient
#                 per micro-batch, PyTorch's fused CPU AdamW once per step)
#   ram-plain     as ram, but a dense table gradient and the default CPU AdamW (what the obvious code does)
#   fsdp-offload  one process, PyTorch's FSDP2 with CPU offload on the table (it brings the table onto the GPU for
#                 forward and backward)
#   alone         everything on the NVIDIA card
#   adafactor     everything on the NVIDIA card with torch.optim.Adafactor (a different optimizer, less state)
#
# Each step prints the loss, the time and tokens per second; the end prints "RESULT <mode>: median ... tokens/s".
# Data: --text FILE (needs the tokenizers package on both sides), otherwise random token ids (seeded, the same on both
# sides): enough to measure the speed and to compare the losses of two modes.
import os
if os.environ.get("RANK", "0") == "0":  # the NVIDIA side: the layers fill the card, fragmentation must not decide
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse, json, struct, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

p = argparse.ArgumentParser()
p.add_argument("--mode", required=True,
               choices=["pair", "ram", "ram-plain", "fsdp-offload", "alone", "adafactor"])
p.add_argument("--model", required=True, help="a Qwen3 model folder (config.json, model.safetensors)")
p.add_argument("--text", help="a text file to train on (default: random token ids)")
p.add_argument("--seq", type=int, default=2048)
p.add_argument("--accum", type=int, default=8, help="micro-batches per optimizer step")
p.add_argument("--steps", type=int, default=12)
p.add_argument("--warm", type=int, default=2, help="steps left out of the median")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--chunk", type=int, default=512, help="cross-entropy chunk, tokens")
p.add_argument("--backend", default="nccl", choices=["nccl", "gloo"],
               help="pair: nccl = this repository's library on both sides (GPU tensors); gloo = PyTorch's own CPU "
                    "backend (each hand-over copied through system RAM, no library needed)")
a = p.parse_args()
torch.manual_seed(0)
rank = int(os.environ.get("RANK", "0"))
side = "amd" if a.mode == "pair" and rank == 1 else "nvidia"


def log(*x):
    print(f"[{a.mode} {side} {time.strftime('%H:%M:%S')}]", *x, flush=True)


def gib(x):
    return f"{x / 2**30:.2f} GiB"


def st_load(path, want):  # the tensors asked for, from a .safetensors file
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        dts = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        for k in want:
            s, e = hdr[k]["data_offsets"]
            f.seek(8 + n + s)
            raw = bytearray(f.read(e - s))
            out[k] = torch.frombuffer(raw, dtype=dts[hdr[k]["dtype"]]).view(hdr[k]["shape"]).clone()
    return out


cfg = json.load(open(os.path.join(a.model, "config.json")))
H, I, V, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
NH, NKV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
HD = cfg.get("head_dim", H // NH)
EPS, THETA = cfg["rms_norm_eps"], cfg.get("rope_theta", 1e6)
WFILE = os.path.join(a.model, "model.safetensors")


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


class Trunk(nn.Module):  # the layers, the final norm and the output layer: the NVIDIA card's part
    def __init__(s):
        super().__init__()
        s.layers = nn.ModuleList(Layer() for _ in range(L))
        s.norm = RMSNorm(H)
        s.lm_head = nn.Linear(H, V, bias=False)

    def load(s, sd):
        for i, l in enumerate(s.layers):
            for n, prm in l.named_parameters():
                top = n.split(".")[0]
                pre = "mlp." if top in ("gate_proj", "up_proj", "down_proj") else (
                    "self_attn." if top in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm") else "")
                prm.data.copy_(sd[f"model.layers.{i}.{pre}{n}"].float())
        s.norm.weight.data.copy_(sd["model.norm.weight"].float())
        s.lm_head.weight.data.copy_(sd.get("lm_head.weight", sd["model.embed_tokens.weight"]).float())

    def forward(s, x, y):
        t = x.shape[1]
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=x.device, dtype=torch.float32) / HD))
        fr = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * inv[None]
        emb = torch.cat((fr, fr), -1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        for l in s.layers:
            x = checkpoint(l, x, cos, sin, use_reentrant=False)

        def ce(hc, yc):
            return F.cross_entropy(s.lm_head(s.norm(hc)).float().view(-1, V), yc.reshape(-1), reduction="sum")
        tot = 0
        for i in range(0, t, a.chunk):
            tot = tot + checkpoint(ce, x[:, i:i + a.chunk], y[:, i:i + a.chunk], use_reentrant=False)
        return tot


def nparams(m):
    return sum(q.numel() for q in m.parameters())


def trunk_keys():
    ks = ["model.norm.weight", "model.embed_tokens.weight"]
    for i in range(L):
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm",
                  "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm",
                  "post_attention_layernorm"):
            ks.append(f"model.layers.{i}.{n}.weight")
    return ks


if a.text:
    from tokenizers import Tokenizer
    ids = torch.tensor(Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")).encode(
        open(a.text, encoding="utf-8").read()).ids)
else:
    ids = torch.randint(0, V, (1 << 20,), generator=torch.Generator().manual_seed(1))
NTOK = ids.numel()
TOKSTEP = a.accum * a.seq


def batch(step, mb):  # the same tokens on both sides
    idx = (torch.arange(a.seq + 1) + (step * a.accum + mb) * a.seq) % NTOK
    t = ids[idx][None]
    return t[:, :-1], t[:, 1:]


pair = a.mode == "pair"
if pair or a.mode == "fsdp-offload":
    import torch.distributed as dist
    torch.cuda.set_device(0)
    if pair:
        dist.init_process_group(a.backend, rank=rank, world_size=2)
    else:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29531")
        dist.init_process_group("cpu:gloo,cuda:nccl", rank=0, world_size=1, device_id=torch.device("cuda", 0))
dev = torch.device("cuda", 0)


def send(x, dst):  # gloo takes CPU tensors only
    dist.send(x.contiguous() if a.backend == "nccl" else x.cpu(), dst)


def recv(buf, src):
    if a.backend == "nccl":
        dist.recv(buf, src)
    else:
        c = torch.empty(buf.shape, dtype=buf.dtype)
        dist.recv(c, src)
        buf.copy_(c)


log(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}; {a.seq} x {a.accum} = {TOKSTEP} tokens per step")

if side == "amd":  # the embedding table, its lookup, its backward and its AdamW step
    emb = nn.Embedding(V, H).to(dev)
    emb.weight.data.copy_(st_load(WFILE, ["model.embed_tokens.weight"])["model.embed_tokens.weight"].float())
    opt = torch.optim.AdamW(emb.parameters(), lr=a.lr, weight_decay=0.0)
    log(f"the embedding table: {nparams(emb) / 1e6:.1f} M parameters")
    g = torch.empty(1, a.seq, H, device=dev)
    for step in range(a.steps):
        t0 = time.time()
        es = [emb(batch(step, mb)[0].to(dev)) for mb in range(a.accum)]  # the table does not change within a step
        for e in es:
            send(e.detach(), 0)
        for e in es:
            recv(g, 0)
            e.backward(g)
        del es
        torch.cuda.synchronize()
        ts = time.time(); opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize()
        log(f"step {step}: {time.time() - t0:.2f} s, AdamW {time.time() - ts:.3f} s, "
            f"peak {gib(torch.cuda.max_memory_reserved())} of {gib(torch.cuda.get_device_properties(0).total_memory)}")
    dist.barrier(); dist.destroy_process_group()
    sys.exit(0)

sd = st_load(WFILE, trunk_keys() + (["lm_head.weight"] if not cfg.get("tie_word_embeddings", True) else []))
try:
    tr = Trunk().to(dev); tr.load(sd)
    emb = None
    if not pair:
        emb = nn.Embedding(V, H, sparse=a.mode == "ram")
        emb.weight.data.copy_(sd["model.embed_tokens.weight"].float())
        if a.mode in ("alone", "adafactor", "fsdp-offload"):
            emb = emb.to(dev)
        if a.mode == "fsdp-offload":
            from torch.distributed.fsdp import fully_shard, CPUOffloadPolicy
            fully_shard(emb, offload_policy=CPUOffloadPolicy(pin_memory=True))
    del sd
    n_all = nparams(tr) + V * H
    log(f"model: {n_all / 1e6:.1f} M parameters, {gib(16 * n_all)} of training state; on this card after loading "
        f"{gib(torch.cuda.memory_allocated())} of {gib(torch.cuda.get_device_properties(0).total_memory)}")
    gpu_params = list(tr.parameters()) + (list(emb.parameters()) if a.mode in ("alone", "adafactor") else [])
    if a.mode == "adafactor":
        opts = [torch.optim.Adafactor(gpu_params, lr=a.lr)]
    else:
        opts = [torch.optim.AdamW(gpu_params, lr=a.lr, weight_decay=0.0, fused=True)]
        if a.mode in ("ram", "ram-plain", "fsdp-offload"):
            opts.append(torch.optim.AdamW(emb.parameters(), lr=a.lr, weight_decay=0.0,
                                          **({"fused": True} if a.mode == "ram" else {})))
    hs = [torch.empty(1, a.seq, H, device=dev) for _ in range(a.accum)] if pair else []
    rates = []
    for step in range(a.steps):
        torch.cuda.synchronize(); t0 = time.time(); ltot = 0.0; tw = 0.0
        if pair:  # the step's activations from the AMD card, all at once
            for hb in hs:
                recv(hb, 1)
            torch.cuda.synchronize(); tw = time.time() - t0
        for mb in range(a.accum):
            x, y = batch(step, mb)
            y = y.to(dev, non_blocking=True)
            if pair:
                xin = hs[mb].detach().requires_grad_(True)
            elif a.mode in ("ram", "ram-plain"):
                xin = emb(x).to(dev, non_blocking=True)
            else:
                xin = emb(x.to(dev))
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss = tr(xin, y)
            (loss / TOKSTEP).backward()
            ltot += loss.item()
            if pair:
                send(xin.grad, 1)
        ts = time.time()
        if a.mode == "ram":  # the summed sparse gradient made dense once, for the same AdamW over the whole table
            emb.weight.grad = emb.weight.grad.coalesce().to_dense()
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); t1 = time.time()
        r = TOKSTEP / (t1 - t0)
        if step >= a.warm:
            rates.append(r)
        log(f"step {step}: loss {ltot / TOKSTEP:.5f}, {t1 - t0:.2f} s, {r:.0f} tokens/s, optimizer {t1 - ts:.3f} s"
            + (f", waiting for the AMD card {tw:.2f} s" if pair else "")
            + f", peak {gib(torch.cuda.max_memory_reserved())}")
    rs = sorted(rates)
    log(f"RESULT {a.mode}: median {rs[len(rs) // 2]:.0f} tokens/s "
        f"(steps {a.warm}-{a.steps - 1}: {rs[0]:.0f}-{rs[-1]:.0f}); "
        f"peak {gib(torch.cuda.max_memory_reserved())} of {gib(torch.cuda.get_device_properties(0).total_memory)}")
except torch.OutOfMemoryError as e:
    log(f"RESULT {a.mode}: OUT OF MEMORY ({str(e).splitlines()[0][:160]})")
    sys.exit(3)
if pair:
    dist.barrier()
if pair or a.mode == "fsdp-offload":
    dist.destroy_process_group()
