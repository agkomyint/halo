"""Evaluate a model on the held-out set: shift scheduling (in-distribution and out-of-distribution) and puzzles.

Every answer is checked by code (rota.grade, puzzles.grade); no LLM judge. Runs on the public Halo image with
nothing installed: torch + transformers (+ peft for --adapter).

  python competition/sched_transfer/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 0 1 2 --out results/base
  python competition/sched_transfer/eval.py --model aungkomyint/<tuned> --seeds 0 1 2 --out results/tuned

--data is a local JSONL or a Hub dataset ID (default: the published eval set).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import puzzles  # noqa: E402
import rota  # noqa: E402

DEFAULT_DATA = "aungkomyint/deepseek-reasoning-rota-sudoku"


def load_rows(path, limit_per_split=None, splits=None):
    if os.path.exists(path):
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    else:
        from datasets import load_dataset
        rows = list(load_dataset(path, "eval", split="test"))
    if splits:
        rows = [r for r in rows if r["split"] in splits]
    if limit_per_split:
        seen, out = {}, []
        for r in rows:
            seen[r["split"]] = seen.get(r["split"], 0) + 1
            if seen[r["split"]] <= limit_per_split:
                out.append(r)
        rows = out
    return rows


def grade(row, text):
    meta = json.loads(row["meta"])
    if row["task"] == "rota":
        return rota.grade(meta, text)
    return puzzles.grade(meta, text)


def generate(model, tok, prompts, seed, args):
    import torch
    torch.manual_seed(seed)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    outs = [None] * len(prompts)
    for b in range(0, len(order), args.batch_size):
        idx = order[b:b + args.batch_size]
        texts = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], tokenize=False,
                                         add_generation_prompt=True) for i in idx]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
                                 temperature=args.temperature or None, top_p=args.top_p if args.temperature else None,
                                 top_k=20 if args.temperature else None, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            outs[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  seed {seed}: {min(b + args.batch_size, len(order))}/{len(order)}", flush=True)
    return outs


def load_vllm(args):
    from vllm import LLM
    kw = {}
    if args.adapter:
        kw = {"enable_lora": True, "max_lora_rank": 64}
    return LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_new_tokens + 4096, seed=0,
               gpu_memory_utilization=0.90, **kw)


def generate_vllm(llm, prompts, seed, args):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=20 if args.temperature else -1,
                        max_tokens=args.max_new_tokens, seed=seed)
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, args.adapter)
    convs = [[{"role": "user", "content": p}] for p in prompts]
    outs = llm.chat(convs, sp, lora_request=lora, use_tqdm=False)
    return [o.outputs[0].text for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--limit_per_split", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--engine", choices=["auto", "transformers", "vllm"], default="auto",
                    help="auto: vLLM when it is installed, else transformers. Same prompts, sampling and grading.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.engine == "auto":
        try:
            import vllm  # noqa: F401
            args.engine = "vllm"
        except ImportError:
            args.engine = "transformers"
    print("engine:", args.engine, flush=True)

    if args.engine == "vllm":
        model, tok = load_vllm(args), None
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.adapter or args.model)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda",
                                                     attn_implementation="sdpa")
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        model.eval()

    rows = load_rows(args.data, args.limit_per_split, args.splits)
    os.makedirs(args.out, exist_ok=True)
    prompts = [r["prompt"] for r in rows]
    per_seed = {}
    t0 = time.time()
    with open(os.path.join(args.out, "generations.jsonl"), "w", encoding="utf-8") as f:
        for seed in args.seeds:
            outs = (generate_vllm(model, prompts, seed, args) if args.engine == "vllm"
                    else generate(model, tok, prompts, seed, args))
            acc = {}
            for r, o in zip(rows, outs):
                g = grade(r, o)
                for key in (r["split"], f"{r['split']}/{r['kind']}"):
                    acc.setdefault(key, []).append(g["correct"])
                f.write(json.dumps({"seed": seed, "id": r["id"], "split": r["split"], "kind": r["kind"],
                                    "correct": g["correct"], "why": g["why"], "output": o}) + "\n")
            per_seed[seed] = {k: sum(v) / len(v) for k, v in acc.items()}
            print(json.dumps({"seed": seed, **{k: round(v, 3) for k, v in sorted(per_seed[seed].items())}}), flush=True)
    keys = sorted(per_seed[args.seeds[0]])
    summary = {"model": args.model, "adapter": args.adapter, "n": len(rows), "seeds": args.seeds,
               "seconds": round(time.time() - t0),
               "mean": {k: round(statistics.mean(per_seed[s][k] for s in args.seeds), 4) for k in keys},
               "std": {k: round(statistics.pstdev(per_seed[s][k] for s in args.seeds), 4) for k in keys},
               "per_seed": per_seed}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summary["mean"]))


if __name__ == "__main__":
    main()
