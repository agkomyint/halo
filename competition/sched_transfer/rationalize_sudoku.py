"""Rationalization: DeepSeek rewrites our verified Sudoku steps as natural-language reasoning.

We give DeepSeek the puzzle and our solver's explained steps (sudoku_explain.py) and ask it to explain each step
in its own words, keeping the same placements in the same order. A rewrite is kept only if its "Place d in rXcY"
lines match our steps exactly and the final JSON grid is the true solution.

Usage: python rationalize_sudoku.py --parquet SHARD --n 30 --out FILE.jsonl [--workers 16] [--no_think]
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
import pyarrow.parquet as pq  # noqa: E402

import puzzles  # noqa: E402
from distill import THINK, load_env  # noqa: E402
from sudoku_explain import explain  # noqa: E402

PLACE = re.compile(r"Place (\d) in r(\d)c(\d)")

ASK = """Below is a Sudoku and a correct, verified solution path. Rewrite the solution as clear natural-language
reasoning, the way a good teacher would think aloud. Rules:
- Keep every placement, in exactly the same order. Each step must end with the sentence "Place D in rRcC." (for example "Place 4 in r4c2.").
- Explain each step in your own words using the evidence given (which digits are already in the row, column or box). Do not invent other facts.
- Do not skip, merge or add placements.
- End with exactly this JSON block:
```json
{{"solution": "{solution}"}}
```

Puzzle (0 = empty, rows top to bottom):
{grid}

Verified steps:
{steps}
"""


def ask(prompt: str, max_tokens: int, no_think: bool):
    body = {"model": os.environ["BASETEN_MODEL"], "temperature": 0.7, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    if no_think:
        body["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
    req = urllib.request.Request(os.environ["BASETEN_BASE_URL"].rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": "Api-Key " + os.environ["BASETEN_API_KEY"],
                                          "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=600))
            return r["choices"][0]["message"].get("content") or "", r.get("usage") or {}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** attempt + 1))
                continue
            return "", {"error": f"HTTP {e.code}: {e.read()[:200]!r}"}
        except Exception as e:  # noqa: BLE001
            time.sleep(min(60, 2 ** attempt + 1))
    return "", {"error": "retries exhausted"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=12000)
    ap.add_argument("--no_think", action="store_true")
    ap.add_argument("--exclude", default="", help="eval.jsonl whose ids must not be used")
    a = ap.parse_args()
    load_env()
    skip_ids = {json.loads(l).get("id") for l in open(a.exclude, encoding="utf-8")} if a.exclude else set()
    rows, seen = [], 0
    for b in pq.ParquetFile(a.parquet).iter_batches(batch_size=1000, columns=["id", "game", "puzzle", "solution", "techniques", "steps"]):
        for r in b.to_pylist():
            if r["game"] != "sudoku" or r["id"] in skip_ids or set(json.loads(r["techniques"])) - {"naked_single", "hidden_single"}:
                continue
            seen += 1
            if seen <= a.skip:
                continue
            steps = json.loads(r["steps"])
            t = explain(r["puzzle"], steps, r["solution"])
            if t:
                r["explained"] = t
                r["order"] = [(str(s["d"]), s["cell"]) for s in steps]
                rows.append(r)
            if len(rows) >= a.n:
                break
        if len(rows) >= a.n:
            break
    lock, stats, out = threading.Lock(), {"ok": 0, "bad_order": 0, "bad_json": 0, "empty": 0, "tokens": 0}, []

    def work(r):
        body = r["explained"].split("\n\n```json")[0]
        p = ASK.format(solution=r["solution"], grid=puzzles._grid(r["puzzle"], 9), steps=body)
        text, usage = ask(p, a.max_tokens, a.no_think)
        text = THINK.sub("", text).strip()
        with lock:
            stats["tokens"] += usage.get("completion_tokens", 0)
            if not text:
                stats["empty"] += 1
                if "error" in usage:
                    stats["last_error"] = usage["error"]
                return
            got = [(d, f"r{rr}c{cc}") for d, rr, cc in PLACE.findall(text)]
            if got != r["order"]:
                stats["bad_order"] += 1
                return
            if puzzles.grade(r, text)["correct"] is not True:
                stats["bad_json"] += 1
                return
            stats["ok"] += 1
            rec = {"messages": [{"role": "user", "content": puzzles.prompt(r)},
                                {"role": "assistant", "content": text}]}
            out.append(rec)
            with open(a.out + ".partial", "a", encoding="utf-8") as pf:
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, rows))
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["tokens_per_item"] = stats["tokens"] // max(1, len(rows))
    print("STATS", json.dumps(stats))
    if out:
        print(out[0]["messages"][1]["content"][:1200])


if __name__ == "__main__":
    main()
