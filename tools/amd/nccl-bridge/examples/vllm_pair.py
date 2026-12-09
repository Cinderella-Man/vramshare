"""vllm_pair.py: vLLM offline generation on one card, or one model across a CUDA rank and a ROCm rank (tensor or
pipeline parallel) through the bridge.

  python vllm_pair.py --model DIR                                  # one card: the reference
  run-pair.sh vllm_pair.py --model DIR --tp 2                      # tensor parallel across both cards
  run-pair.sh vllm_pair.py --model DIR --pp 2                      # pipeline parallel (vLLM 0.35 needs the PP patch)
  VLLM_PP_LAYER_PARTITION=28,4 run-pair.sh vllm_pair.py ... --pp 2 # more layers on the NVIDIA card (rank 0)

vLLM's external_launcher: every rank runs the whole engine on the same inputs; the sums and hand-overs between the
cards go through NCCL's API (run-pair.sh points VLLM_NCCL_SO_PATH and LD_PRELOAD at the bridge on both ranks).
Greedy decoding (temperature 0), so every rank samples the same tokens and a one-card run of the same model is the
reference. fp16 (some AMD cards have no bf16), max_model_len 1024, eager unless --graphs, the same block size and KV
block count on every rank (each rank's scheduler must make the same decisions). Prints the generated text and the
token ids per prompt, then the time of a long greedy decode (tokens/s) and of a long prompt (prefill tokens/s).
Per-rank memory share: XMEM in the environment (the cards differ in size). On a 4 GB card pass
--max-batched 1024 --blocks 128. --arch MistralForCausalLM runs a Llama-architecture model on vLLM's own code
(vLLM 0.35 sends LlamaForCausalLM to its Transformers backend).
"""
import argparse
import faulthandler
import hashlib
import json
import os
import signal
import time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tp", type=int, default=1)
p.add_argument("--pp", type=int, default=1, help="pipeline stages (send/receive between the ranks)")
p.add_argument("--max-tokens", type=int, default=48)
p.add_argument("--decode-tokens", type=int, default=128)
p.add_argument("--prefill-tokens", type=int, default=768)
p.add_argument("--blocks", type=int, default=256, help="KV cache blocks (the same on every rank); 0: vLLM decides")
p.add_argument("--prefix-caching", action="store_true", help="vLLM's prefix caching on (off by default)")
p.add_argument("--mem", type=float, default=0.6,
               help="GPU memory share (XMEM in the environment overrides it for this rank: the cards differ in size)")
p.add_argument("--arch", default="",
               help="load the checkpoint as this architecture (hf_overrides), e.g. MistralForCausalLM for a Llama model: "
                    "vLLM 0.35 runs LlamaForCausalLM only through its Transformers backend")
p.add_argument("--model-impl", default="", help="vLLM's model_impl: auto, vllm or transformers (default: vLLM decides)")
p.add_argument("--cpu-offload-gb", type=float, default=0,
               help="vLLM's cpu_offload_gb: this many GB of weights stay in pinned host memory (one card, big model)")
p.add_argument("--graphs", action="store_true", help="CUDA/HIP graphs for batch 1 instead of eager")
p.add_argument("--batch", type=int, default=0,
               help="also a throughput run: this many prompts at once, --decode-tokens each (use --blocks 0)")
p.add_argument("--executor", default="external_launcher",
               help="external_launcher (one process per rank, the cross-vendor way) or mp (vLLM starts the workers "
                    "itself from one process: the same-vendor comparison, no RANK environment)")
p.add_argument("--async-scheduling", choices=["default", "on", "off"], default="default",
               help="vLLM's async scheduling (default: vLLM decides; PP under external_launcher turns it off)")
p.add_argument("--async-depth", type=int, default=0, help="vLLM's async_scheduling_depth (0: its default)")
p.add_argument("--attn", default="", help="vLLM attention backend (e.g. TRITON_ATTN; default: vLLM decides)")
p.add_argument("--max-batched", type=int, default=0, help="max_num_batched_tokens (0: vLLM's default)")
p.add_argument("--logprobs", type=int, default=0,
               help="ask for this many logprobs per token in the 4-prompt test (prints a hash of them)")
args = p.parse_args()
faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: every thread's stack to stderr (a hang)

if args.tp * args.pp > 1 and args.executor == "external_launcher":
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams  # noqa: E402

kw = dict(
    model=args.model,
    dtype="float16",
    max_model_len=1024,
    gpu_memory_utilization=float(os.environ.get("XMEM", args.mem)),
    seed=0,
    block_size=16,
    enable_prefix_caching=args.prefix_caching,
)
if args.blocks:
    kw["num_gpu_blocks_override"] = args.blocks
if args.attn:
    kw["attention_backend"] = args.attn
if args.max_batched:
    kw["max_num_batched_tokens"] = args.max_batched
if args.cpu_offload_gb:
    kw["cpu_offload_gb"] = args.cpu_offload_gb
if args.arch:
    kw["hf_overrides"] = {"architectures": [args.arch]}
if args.model_impl:
    kw["model_impl"] = args.model_impl
if args.async_scheduling != "default":
    kw["async_scheduling"] = args.async_scheduling == "on"
if args.async_depth:
    kw["async_scheduling_depth"] = args.async_depth
if args.graphs:
    kw["compilation_config"] = {"cudagraph_capture_sizes": sorted({1, args.batch} - {0})}
else:
    kw["enforce_eager"] = True
if args.tp * args.pp > 1:
    kw.update(tensor_parallel_size=args.tp, pipeline_parallel_size=args.pp,
              distributed_executor_backend=args.executor, disable_custom_all_reduce=True)

rank = int(os.environ.get("RANK", "0"))
t0 = time.time()
llm = LLM(**kw)
print(f"[rank {rank}] engine up in {time.time()-t0:.1f} s", flush=True)
try:
    import torch
    fr, tot = torch.cuda.mem_get_info()
    print(f"[rank {rank}] device memory: {(tot - fr) / 2**20:.0f} of {tot / 2**20:.0f} MB used, torch reserves "
          f"{torch.cuda.memory_reserved() / 2**20:.0f} MB", flush=True)
except Exception as e:  # a report only
    print(f"[rank {rank}] device memory: {e}", flush=True)

prompts = [
    "The capital of France is",
    "Write one sentence about graphics cards:",
    "1, 1, 2, 3, 5, 8, 13,",
    "In a small village by the sea there lived",
]
sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=args.logprobs or None)
outs = llm.generate(prompts, sp, use_tqdm=False)
for i, o in enumerate(outs):
    ids = list(o.outputs[0].token_ids)
    h = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12]
    print(f"[rank {rank}] prompt {i} ids-sha {h} n={len(ids)} text={o.outputs[0].text!r}", flush=True)
    if args.logprobs:
        lp = [sorted((k, round(v.logprob, 3)) for k, v in step.items()) for step in (o.outputs[0].logprobs or [])]
        lh = hashlib.sha256(json.dumps(lp).encode()).hexdigest()[:12]
        print(f"[rank {rank}] prompt {i} logprobs-sha {lh} steps={len(lp)}", flush=True)
    print(f"[rank {rank}] prompt {i} ids {ids}", flush=True)

# decode speed: one prompt, a long greedy answer
sp = SamplingParams(temperature=0.0, max_tokens=args.decode_tokens, ignore_eos=True)
llm.generate(["Count from one to ten:"], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)  # warm-up
t = time.time()
o = llm.generate(["Tell me a long story about a robot:"], sp, use_tqdm=False)[0]
dt = time.time() - t
n = len(o.outputs[0].token_ids)
print(f"[rank {rank}] decode: {n} tokens in {dt:.2f} s = {n/dt:.1f} tok/s", flush=True)

# prefill speed: a long prompt, one token out
words = ("the quick brown fox jumps over the lazy dog " * 200).split()
long_prompt = " ".join(words[: args.prefill_tokens])
t = time.time()
o = llm.generate([long_prompt], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)[0]
dt = time.time() - t
npt = len(o.prompt_token_ids)
print(f"[rank {rank}] prefill: {npt} prompt tokens in {dt:.3f} s = {npt/dt:.0f} tok/s", flush=True)

if args.batch:
    # throughput: many requests at once (pipeline parallel fills its stages only with several in flight)
    sp = SamplingParams(temperature=0.0, max_tokens=args.decode_tokens, ignore_eos=True)
    bp = [f"Story number {i}: once upon a time" for i in range(args.batch)]
    llm.generate(bp[:2], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)  # warm-up
    t = time.time()
    outs = llm.generate(bp, sp, use_tqdm=False)
    dt = time.time() - t
    n = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"[rank {rank}] batch {args.batch}: {n} tokens in {dt:.2f} s = {n/dt:.0f} tok/s", flush=True)
print(f"[rank {rank}] DONE", flush=True)
