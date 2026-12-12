"""Build every dataset of this project as JSONL.

  stage1_puzzles.jsonl   SFT: puzzle traces (Sudoku, Rush Hour, Sokoban) from aungkomyint/reasoning-traces-puzzles
  bridge_rota.jsonl      SFT: shift-scheduling problems with solver-written worked answers (in-distribution only)
  eval.jsonl             held-out eval: rota_id, rota_ood (new domains, phrasing and two unseen rule types), puzzles

Usage: python build_data.py --puzzle_parquet SHARD0 [SHARD1 ...] --eval_parquet SHARD25 --out DIR
Seeds: bridge uses 0..; eval uses 1_000_000.. ; puzzles for eval come from a different shard than training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import puzzles  # noqa: E402
import rota  # noqa: E402


def _rota_item(args):
    seed, kind, ood = args
    inst = rota.generate(seed, kind, ood)
    if inst is None:
        return None
    style = "B" if ood else "A"
    return {"inst": inst, "prompt": rota.render_prompt(inst, style, seed), "answer": rota.render_answer(inst)}


def kinds_for(n, frac_imp, frac_bias, rng):
    ks = ["impossible"] * round(n * frac_imp) + ["bias"] * round(n * frac_bias)
    ks += ["normal"] * (n - len(ks))
    rng.shuffle(ks)
    return ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzle_parquet", nargs="+", required=True)
    ap.add_argument("--eval_parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_sudoku", type=int, default=6000)
    ap.add_argument("--n_rush", type=int, default=3000)
    ap.add_argument("--n_soko", type=int, default=3000)
    ap.add_argument("--n_bridge", type=int, default=2000)
    ap.add_argument("--n_eval_rota", type=int, default=120)
    ap.add_argument("--n_eval_puzzle", type=int, default=30)
    a = ap.parse_args()
    import pandas as pd

    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(0)

    # ---- stage 1: puzzles
    df = pd.concat([pd.read_parquet(p, columns=["id", "game", "puzzle", "solution", "trace"]) for p in a.puzzle_parquet])
    parts = []
    for g, n in [("sudoku", a.n_sudoku), ("rush_hour", a.n_rush), ("sokoban", a.n_soko)]:
        sub = df[df.game == g]
        parts.append(sub.sample(n=min(n, len(sub)), random_state=0))
    st1 = pd.concat(parts).sample(frac=1.0, random_state=1)
    with open(os.path.join(a.out, "stage1_puzzles.jsonl"), "w", encoding="utf-8") as f:
        for r in st1.to_dict("records"):
            f.write(json.dumps({"messages": [{"role": "user", "content": puzzles.prompt(r)},
                                             {"role": "assistant", "content": puzzles.answer(r)}],
                                "source": f"puzzle:{r['game']}:{r['id']}"}) + "\n")
    print("stage1", st1.game.value_counts().to_dict())
    train_puzzle_ids = set(st1.id)

    # ---- bridge: rota, in-distribution only
    ks = kinds_for(a.n_bridge, 0.12, 0.18, rng)
    with Pool() as pool:
        items = pool.map(_rota_item, [(i, k, False) for i, k in enumerate(ks)], chunksize=8)
    items = [x for x in items if x and x["answer"]]
    with open(os.path.join(a.out, "bridge_rota.jsonl"), "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps({"messages": [{"role": "user", "content": x["prompt"]},
                                             {"role": "assistant", "content": x["answer"]}],
                                "source": f"rota:{x['inst']['kind']}:{x['inst']['seed']}",
                                "inst": json.dumps(x["inst"])}) + "\n")
    print("bridge", len(items))
    train_hashes = {hashlib.sha1(x["prompt"].encode()).hexdigest() for x in items}

    # ---- eval
    rows = []
    for split, ood, base in [("rota_id", False, 1_000_000), ("rota_ood", True, 2_000_000)]:
        ks = kinds_for(a.n_eval_rota, 0.125, 0.125, random.Random(base))
        with Pool() as pool:
            ev = pool.map(_rota_item, [(base + i, k, ood) for i, k in enumerate(ks)], chunksize=4)
        for x in ev:
            if not x:
                continue
            assert hashlib.sha1(x["prompt"].encode()).hexdigest() not in train_hashes
            rows.append({"id": f"{split}:{x['inst']['seed']}", "split": split, "task": "rota",
                         "kind": x["inst"]["kind"], "prompt": x["prompt"], "meta": json.dumps(x["inst"])})
    edf = pd.read_parquet(a.eval_parquet, columns=["id", "game", "puzzle", "solution", "trace"])
    for g in ["sudoku", "rush_hour", "sokoban"]:
        sub = edf[(edf.game == g) & (~edf.id.isin(train_puzzle_ids))].sample(n=a.n_eval_puzzle, random_state=7)
        for r in sub.to_dict("records"):
            rows.append({"id": f"puzzles:{r['id']}", "split": "puzzles", "task": "puzzle", "kind": g,
                         "prompt": puzzles.prompt(r),
                         "meta": json.dumps({"game": g, "puzzle": r["puzzle"], "solution": r["solution"]})})
    with open(os.path.join(a.out, "eval.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print("eval", Counter((r["split"], r["kind"]) for r in rows))


if __name__ == "__main__":
    main()
