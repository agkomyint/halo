"""Natural-language Sudoku traces with explicit, verified evidence for every step.

The dataset traces say "r4c2 has only one candidate left, 4" without saying why. Here each step lists the
digits that rule the others out, so a model can learn to check the row, column and box before writing a digit.
Only puzzles solved by naked and hidden singles are used; every claim is checked against the board and the
puzzle is rejected (None) if any step does not follow from the placed digits alone.
"""
from __future__ import annotations

import json

ALL = set(range(1, 10))
INTRO = ("I place one digit at a time. For each cell I list the digits already in its row, column and box; "
         "if only one digit is missing from all three, it goes there. Otherwise I look for a digit that has "
         "only one possible cell left in a row, column or box.")


def _box(r, c):
    return (r // 3) * 3 + c // 3


def _rc(cell):  # "r4c2" -> (3, 1)
    r, c = cell[1:].split("c")
    return int(r) - 1, int(c) - 1


def _fmt(ds):
    return " ".join(str(d) for d in sorted(ds)) or "none"


def explain(puzzle: str, steps, solution: str | None = None) -> str | None:
    g = [[int(puzzle[r * 9 + c]) for c in range(9)] for r in range(9)]

    def row(r):
        return {g[r][c] for c in range(9)} - {0}

    def col(c):
        return {g[r][c] for r in range(9)} - {0}

    def box(b):
        br, bc = (b // 3) * 3, (b % 3) * 3
        return {g[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)} - {0}

    def cands(r, c):
        return ALL - row(r) - col(c) - box(_box(r, c))

    def house_cells(kind, i):
        if kind == "row":
            return [(i, c) for c in range(9)]
        if kind == "column":
            return [(r, i) for r in range(9)]
        br, bc = (i // 3) * 3, (i % 3) * 3
        return [(r, c) for r in range(br, br + 3) for c in range(bc, bc + 3)]

    lines = [INTRO]
    for n, s in enumerate(steps, 1):
        r, c = _rc(s["cell"])
        d = int(s["d"])
        if g[r][c] != 0:
            return None
        if s["k"] == "naked_single":
            if cands(r, c) != {d}:
                return None
            lines.append(f"{n}. r{r+1}c{c+1}: row {r+1} has {_fmt(row(r))}; column {c+1} has {_fmt(col(c))}; "
                         f"box {_box(r, c)+1} has {_fmt(box(_box(r, c)))}. Only {d} is missing. Place {d}.")
        elif s["k"] == "hidden_single":
            # find which house the dataset meant from its text, else any house where d has one spot
            kinds = [k for k in ("row", "column", "box") if f"in {k} " in s.get("text", "")] or ["row", "column", "box"]
            done = False
            for kind in kinds:
                i = {"row": r, "column": c, "box": _box(r, c)}[kind]
                cells = [(rr, cc) for rr, cc in house_cells(kind, i) if g[rr][cc] == 0]
                if d not in cands(r, c) or any(g[rr][cc] == d for rr, cc in house_cells(kind, i)):
                    continue
                reasons, ok = [], True
                for rr, cc in cells:
                    if (rr, cc) == (r, c):
                        continue
                    if d in row(rr) and kind != "row":
                        reasons.append(f"r{rr+1}c{cc+1} (row {rr+1} has {d})")
                    elif d in col(cc) and kind != "column":
                        reasons.append(f"r{rr+1}c{cc+1} (column {cc+1} has {d})")
                    elif d in box(_box(rr, cc)) and kind != "box":
                        reasons.append(f"r{rr+1}c{cc+1} (box {_box(rr, cc)+1} has {d})")
                    else:
                        ok = False
                        break
                if not ok:
                    continue
                where = {"row": f"row {r+1}", "column": f"column {c+1}", "box": f"box {_box(r, c)+1}"}[kind]
                out = "; ".join(reasons) if reasons else "no other empty cell"
                lines.append(f"{n}. Where can {d} go in {where}? Ruled out: {out}. "
                             f"So {d} goes in r{r+1}c{c+1}. Place {d}.")
                done = True
                break
            if not done:
                return None
        else:
            return None
        g[r][c] = d
    final = "".join(str(g[r][c]) for r in range(9) for c in range(9))
    if "0" in final or (solution and final != solution):
        return None
    lines.append("Every cell is filled and each row, column and box has 1 to 9 once.")
    return "\n".join(lines) + "\n\n```json\n" + json.dumps({"solution": final}) + "\n```"


if __name__ == "__main__":
    import sys

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(sys.argv[1])
    ok = bad = 0
    for b in pf.iter_batches(batch_size=500, columns=["game", "puzzle", "solution", "techniques", "steps"]):
        for r in b.to_pylist():
            if r["game"] != "sudoku" or set(json.loads(r["techniques"])) - {"naked_single", "hidden_single"}:
                continue
            t = explain(r["puzzle"], json.loads(r["steps"]), r["solution"])
            if t is None:
                bad += 1
            else:
                ok += 1
                if ok == 1:
                    print(t[:1500], "\n...\n", t[-300:])
        if ok + bad >= 2000:
            break
    print("ok", ok, "rejected", bad)
