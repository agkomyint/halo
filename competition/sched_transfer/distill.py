"""Run D data: DeepSeek (Baseten) answers the 2,000 bridge prompts; rota.grade keeps only the correct answers.

  python distill.py --src bridge_rota.jsonl --out DIR [--limit N] [--workers 24]

Resumable: every reply is appended to DIR/cache.jsonl keyed by row index, and rows already there are skipped.
Writes DIR/bridge_distill.jsonl ({"messages": [user, assistant]}) and DIR/distill_stats.json. The assistant turn is
DeepSeek's reasoning (reasoning_content) followed by its final answer, so the student learns the worked reasoning.
Needs BASETEN_API_KEY, BASETEN_BASE_URL, BASETEN_MODEL (read from the environment or D:/halo-competition/.env).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rota  # noqa: E402

THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def load_env(path="D:/halo-competition/.env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v.strip().strip('"'))


def ask(prompt: str, max_tokens: int):
    body = {"model": os.environ["BASETEN_MODEL"], "temperature": 0.6, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(os.environ["BASETEN_BASE_URL"].rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": "Api-Key " + os.environ["BASETEN_API_KEY"],
                                          "Content-Type": "application/json"})
    for attempt in range(8):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=600))
            msg = r["choices"][0]["message"]
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return ((msg.get("content") or ""), reasoning), r.get("usage") or {}, r["choices"][0].get("finish_reason")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** attempt + 1))
                continue
            return None, {"error": f"HTTP {e.code}"}, None
        except Exception as e:  # timeouts, resets
            time.sleep(min(60, 2 ** attempt + 1))
            last = str(e)
    return None, {"error": "retries exhausted"}, None


def main():
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max_tokens", type=int, default=8000)
    ap.add_argument("--max_chars", type=int, default=11000,
                    help="drop kept examples whose reasoning+answer is longer (prompt+answer must fit 4096 tokens)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(x) for x in open(a.src, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    cache_path = os.path.join(a.out, "cache.jsonl")
    done = {}
    if os.path.exists(cache_path):
        for x in open(cache_path, encoding="utf-8"):
            try:
                c = json.loads(x)
                if c.get("reply") is not None:
                    done[c["idx"]] = c
            except json.JSONDecodeError:
                pass
    lock = threading.Lock()
    todo = [i for i in range(len(rows)) if i not in done]
    print(f"{len(done)} cached, {len(todo)} to do", flush=True)
    t0 = time.time()
    counter = [0]

    def work(i):
        row = rows[i]
        prompt = row["messages"][0]["content"]
        got, usage, finish = ask(prompt, a.max_tokens)
        reply, reasoning = got if got else (None, "")
        rec = {"idx": i, "reply": reply, "reasoning": reasoning, "usage": usage, "finish": finish}
        if reply is not None:
            clean = THINK.sub("", reply).strip()
            g = rota.grade(json.loads(row["inst"]), clean)
            rec.update(clean=clean, correct=g["correct"], why=g["why"][:300])
        with lock:
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if reply is not None:
                done[i] = rec
            counter[0] += 1
            if counter[0] % 50 == 0:
                ok = sum(1 for r in done.values() if r.get("correct"))
                print(f"{counter[0]}/{len(todo)} done, {ok}/{len(done)} correct, {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))

    stats = {"attempted": len(rows), "answered": len(done), "correct": 0, "per_kind": {},
             "prompt_tokens": 0, "completion_tokens": 0, "truncated": 0,
             "kept": 0, "dropped_too_long": 0}
    with open(os.path.join(a.out, "bridge_distill.jsonl"), "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            kind = json.loads(row["inst"])["kind"]
            pk = stats["per_kind"].setdefault(kind, {"n": 0, "correct": 0})
            pk["n"] += 1
            c = done.get(i)
            if not c:
                continue
            u = c.get("usage") or {}
            stats["prompt_tokens"] += u.get("prompt_tokens", 0) or 0
            stats["completion_tokens"] += u.get("completion_tokens", 0) or 0
            stats["truncated"] += c.get("finish") == "length"
            if c.get("correct"):
                pk["correct"] += 1
                stats["correct"] += 1
                reasoning = (c.get("reasoning") or "").strip()
                if len(reasoning) + len(c["clean"]) > a.max_chars:  # keep within the trainer's max_length 4096
                    stats["dropped_too_long"] += 1
                    continue
                stats["kept"] += 1
                text = (reasoning + "\n\n" + c["clean"]) if reasoning else c["clean"]
                f.write(json.dumps({"messages": [row["messages"][0],
                                                 {"role": "assistant", "content": text}]}) + "\n")
    json.dump(stats, open(os.path.join(a.out, "distill_stats.json"), "w"), indent=1)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
