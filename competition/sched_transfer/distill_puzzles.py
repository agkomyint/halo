"""Distil natural-language puzzle solutions from Baseten DeepSeek, keeping only verified ones.

Usage: python distill_puzzles.py --parquet SHARD [SHARD ...] --per_game N --out FILE.jsonl [--workers 24]
Resumable: results are cached in OUT.cache.jsonl keyed by puzzle id. Uses ask/load_env from distill.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

import puzzles  # noqa: E402
from distill import THINK, ask, load_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--per_game", type=int, default=30)
    ap.add_argument("--games", nargs="+", default=["sudoku", "rush_hour", "sokoban"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max_tokens", type=int, default=16000)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N puzzles of each game (for new batches)")
    a = ap.parse_args()
    load_env()
    df = pd.concat([pd.read_parquet(p, columns=["id", "game", "puzzle", "solution"]) for p in a.parquet])
    rows = []
    for g in a.games:
        rows += df[df.game == g].iloc[a.skip:a.skip + a.per_game].to_dict("records")
    cache_path = a.out + ".cache.jsonl"
    done = {}
    if os.path.exists(cache_path):
        for line in open(cache_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r
    lock = threading.Lock()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} puzzles, {len(todo)} to do", flush=True)

    def work(row):
        got, usage, finish = ask(puzzles.prompt(row), a.max_tokens)
        content = THINK.sub("", got[0]) if got else ""
        res = puzzles.grade(row, content) if content else {"correct": False, "why": usage.get("error", "empty")}
        rec = {"id": row["id"], "game": row["game"], "correct": bool(res["correct"]), "why": res.get("why", ""),
               "finish": finish, "tokens": usage.get("completion_tokens", 0),
               "messages": [{"role": "user", "content": puzzles.prompt(row)},
                            {"role": "assistant", "content": content}]}
        with lock:
            done[row["id"]] = rec
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(done) % 10 == 0:
                print(f"{len(done)}/{len(rows)} correct={sum(d['correct'] for d in done.values())}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    stats = {}
    for g in a.games:
        rs = [done[r["id"]] for r in rows if r["game"] == g and r["id"] in done]
        stats[g] = {"attempted": len(rs), "correct": sum(r["correct"] for r in rs),
                    "truncated": sum(r["finish"] == "length" for r in rs),
                    "tokens": sum(r["tokens"] for r in rs)}
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            d = done.get(r["id"])
            if d and d["correct"]:
                f.write(json.dumps({"messages": d["messages"]}, ensure_ascii=False) + "\n")
    print("STATS", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
