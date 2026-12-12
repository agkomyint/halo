"""Stage-1 data: prompts, answers and checkers for the puzzle traces in aungkomyint/reasoning-traces-puzzles.

Sudoku answers are checked by exact match (each puzzle has one solution). Rush Hour and Sokoban answers are
replayed move by move, so any legal solution counts, not only the stored shortest one.
"""
from __future__ import annotations

import json

from rota import extract_json


def _grid(s: str, w: int) -> str:
    return "\n".join(s[i:i + w] for i in range(0, len(s), w))


def prompt(row: dict) -> str:
    g = row["game"]
    if g == "sudoku":
        return ("Solve this Sudoku. Rows are listed top to bottom; 0 is an empty cell; r1c1 is the top-left cell.\n\n"
                + _grid(row["puzzle"], 9)
                + "\n\nWork through it with logical deductions, one step per line, then end with\n"
                "```json\n{\"solution\": \"<81 digits, row by row>\"}\n```")
    if g == "rush_hour":
        return ("Solve this Rush Hour puzzle on a 6x6 board (rows top to bottom). '.' is empty, X is the target car, "
                "other letters are cars or trucks; each vehicle moves only along its own direction. The exit is on "
                "the right edge of row 3: get X out by moving it to the rightmost column.\n\n"
                + _grid(row["puzzle"], 6)
                + "\n\nUse as few moves as you can. A move is [vehicle, n]: positive n moves right or down n cells, "
                "negative moves left or up. Give one move per line, then end with\n"
                "```json\n{\"moves\": [[\"A\", 2], [\"X\", -1]]}\n```")
    if g == "sokoban":
        return ("Solve this Sokoban puzzle (7x7, rows top to bottom). # wall, @ you, $ box, . goal, * box on goal, "
                "+ you on a goal, space is floor. Push every box onto a goal; you can push one box at a time and "
                "cannot pull.\n\n" + _grid(row["puzzle"], 7)
                + "\n\nUse as few moves as you can. Moves are u d l r; write a push in uppercase (U D L R). "
                "Give one move per line, then end with\n```json\n{\"moves\": \"uuRRd\"}\n```")
    raise ValueError(g)


def answer(row: dict) -> str:
    g = row["game"]
    if g == "sudoku":
        ans = {"solution": row["solution"]}
    elif g == "rush_hour":
        ans = {"moves": json.loads(row["solution"])}
    else:
        ans = {"moves": row["solution"]}
    return row["trace"].strip() + "\n\n```json\n" + json.dumps(ans) + "\n```"


# ------------------------------------------------------------------------------------------------ checkers

def _rush_solved(puzzle: str, moves) -> bool:
    cells = {}
    for i, ch in enumerate(puzzle):
        if ch not in ".o":
            cells.setdefault(ch, []).append(divmod(i, 6))
    occ = {rc: ch for ch, rcs in cells.items() for rc in rcs}
    for mv in moves:
        if not (isinstance(mv, (list, tuple)) and len(mv) == 2):
            return False
        car, n = str(mv[0]), mv[1]
        if car not in cells or not isinstance(n, int) or n == 0:
            return False
        rcs = cells[car]
        horiz = len({r for r, _ in rcs}) == 1
        step = 1 if n > 0 else -1
        for _ in range(abs(n)):
            new = [(r, c + step) if horiz else (r + step, c) for r, c in rcs]
            for r, c in new:
                if not (0 <= r < 6 and 0 <= c < 6) or occ.get((r, c), car) != car:
                    return False
            for rc in rcs:
                del occ[rc]
            for rc in new:
                occ[rc] = car
            rcs = new
        cells[car] = rcs
    return "X" in cells and max(c for _, c in cells["X"]) == 5


def _soko_solved(puzzle: str, moves) -> bool:
    if not isinstance(moves, str):
        return False
    walls, goals, boxes, me = set(), set(), set(), None
    for i, ch in enumerate(puzzle):
        rc = divmod(i, 7)
        if ch == "#":
            walls.add(rc)
        if ch in ".*+":
            goals.add(rc)
        if ch in "$*":
            boxes.add(rc)
        if ch in "@+":
            me = rc
    d = {"u": (-1, 0), "d": (1, 0), "l": (0, -1), "r": (0, 1)}
    for m in moves:
        if m.lower() not in d:
            if m.isspace() or m == ",":
                continue
            return False
        dr, dc = d[m.lower()]
        nxt = (me[0] + dr, me[1] + dc)
        if nxt in walls or not (0 <= nxt[0] < 7 and 0 <= nxt[1] < 7):
            return False
        if nxt in boxes:
            beyond = (nxt[0] + dr, nxt[1] + dc)
            if beyond in walls or beyond in boxes or not (0 <= beyond[0] < 7 and 0 <= beyond[1] < 7):
                return False
            boxes.remove(nxt)
            boxes.add(beyond)
        me = nxt
    return boxes == goals or boxes <= goals and len(boxes) == len(goals)


def grade(row: dict, response: str) -> dict:
    obj = extract_json(response)
    if not isinstance(obj, dict):
        return {"correct": False, "why": "no parsable JSON answer"}
    g = row["game"]
    try:
        if g == "sudoku":
            ok = str(obj.get("solution", "")).replace(" ", "").replace("\n", "") == row["solution"]
        elif g == "rush_hour":
            ok = _rush_solved(row["puzzle"], obj.get("moves"))
        else:
            ok = _soko_solved(row["puzzle"], obj.get("moves"))
    except Exception as e:  # malformed answers are wrong, never a crash
        return {"correct": False, "why": f"bad answer: {e}"}
    return {"correct": bool(ok), "why": "valid" if ok else "wrong"}
