"""The rota_wild eval split: rule sentences rewritten by an LLM (DeepSeek on Baseten) in a manager's own words.

The templates in rota.py are the only phrasings the training data uses; this split checks that what was learned is
not tied to them. Each rule line is rewritten separately and kept only if it still names every person, day, shift,
skill and number of the original and keeps its negation; otherwise the template line stays. The instance, and so
the grader, is unchanged: only the wording of the rules moves.

  python wild_split.py --out eval_wild.jsonl --n 90        # needs BASETEN_API_KEY, BASETEN_BASE_URL, BASETEN_MODEL
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rota  # noqa: E402

NEG = re.compile(r"\b(not|no|never|can't|cannot|can’t|won't|isn't|don't|doesn't|off|away|unavailable|out|avoid|"
                 r"without|apart|separate|keep\b.*\bfrom)\b", re.I)

SYSTEM = ("You rewrite scheduling rules the way a busy small-business manager would write them in a message to a "
          "colleague: casual, varied, natural. Keep the exact meaning. Keep every person's name, day, shift name, "
          "skill and number exactly as written (you may write 'Mon' as 'Monday'). Do not add or drop conditions.")


def call(lines: list[str]) -> list[str] | None:
    body = {"model": os.environ["BASETEN_MODEL"], "temperature": 0.9, "max_tokens": 1500,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": "Rewrite each rule. Answer with only a JSON list of strings, "
                                                     "one per rule, same order.\n\n" + json.dumps(lines, indent=0)}]}
    req = urllib.request.Request(os.environ["BASETEN_BASE_URL"].rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": "Api-Key " + os.environ["BASETEN_API_KEY"],
                                          "Content-Type": "application/json"})
    for _ in range(3):
        try:
            txt = json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", txt, re.S)
            out = json.loads(m.group(0)) if m else None
            if isinstance(out, list) and len(out) == len(lines) and all(isinstance(x, str) for x in out):
                return out
        except Exception as e:  # retry on network or parse errors
            print("retry:", e, file=sys.stderr)
    return None


def entities(line: str, inst: dict) -> list[str]:
    names = [w["name"] for w in inst["workers"] if re.search(rf"\b{re.escape(w['name'])}\b", line)]
    days = [d for d in rota.DAYS if re.search(rf"\b{d}", line)]
    types = [t for t in rota.TYPES if re.search(rf"\b{t}\b", line, re.I)]
    skills = sorted({s for w in inst["workers"] for s in w["skills"] if s in line})
    nums = re.findall(r"\b\d+\b", line)
    return names + days + types + skills + nums


def keeps(orig: str, new: str, inst: dict) -> bool:
    for e in entities(orig, inst):
        if e in rota.DAYS:
            if not re.search(rf"\b({e}|{rota.DAY_FULL[rota.DAYS.index(e)]})", new):
                return False
        elif e.isdigit():
            words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
            if not re.search(rf"\b({e}|{words[int(e)] if int(e) < 10 else e})\b", new, re.I):
                return False
        elif e.lower() not in new.lower():
            return False
    if bool(NEG.search(orig)) != bool(NEG.search(new)):
        return False
    return True


def make(seed_kind):
    seed, kind = seed_kind
    inst = rota.generate(seed, kind, ood=False)
    if inst is None:
        return None
    rng = random.Random(seed)
    lines = rota.rule_lines(inst, "A", rng)
    new = call(lines)
    kept = 0
    out = []
    for o, n in zip(lines, new or lines):
        if new and keeps(o, n, inst):
            out.append(n)
            kept += 1
        else:
            out.append(o)
    return {"id": f"rota_wild:{seed}", "split": "rota_wild", "task": "rota", "kind": kind,
            "prompt": rota.render_prompt(inst, "A", seed, rule_text=out), "meta": json.dumps(inst),
            "rewritten": f"{kept}/{len(lines)}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=90)
    a = ap.parse_args()
    rng = random.Random(3_000_000)
    kinds = ["bias"] * (a.n // 6) + ["impossible"] * (a.n // 6)
    kinds += ["normal"] * (a.n - len(kinds))
    rng.shuffle(kinds)
    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(make, [(3_000_000 + i, k) for i, k in enumerate(kinds)]) if r]
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tot = [tuple(map(int, r["rewritten"].split("/"))) for r in rows]
    print(len(rows), "items; rule lines rewritten:", sum(k for k, _ in tot), "/", sum(n for _, n in tot))


if __name__ == "__main__":
    main()
