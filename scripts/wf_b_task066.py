#!/usr/bin/env python3
"""Task 066 analysis + (attempted) minimal builder.

DERIVED RULE (wall-aware Manhattan staple routing)
--------------------------------------------------
Field of color-8 walls on 0-background contains exactly one 2-cell color-3 bar
and one 2-cell color-2 bar, always the SAME orientation (both vertical = same
column, or both horizontal = same row; confirmed 266/266). A color-3 connector
is painted (only onto 0-cells) as a Z/staple of three orthogonal segments
linking the two bars:

  * a "spine" line perpendicular to the bars (a full row for vertical bars,
    a full column for horizontal bars), at row/col index S,
  * a straight run along the 3-bar's column/row from the bar to the spine,
  * a straight run along the 2-bar's column/row from the spine to the bar.

SPINE SELECTION (the hard part), derived empirically over all 266 examples
(work it via the vertical case; horizontal = transpose -> solve -> transpose):

  1. S is ALWAYS one of the 3-bar's two "ray-stops": shoot a ray up and down
     along the 3-bar's column; each stop is the last 0-cell before a wall/edge.
     (Confirmed: S in {up_stop, down_stop} for 137/137 vertical examples.)
  2. A stop is a CANDIDATE only if its full staple is wall-clear: the 3-bar
     column segment, the 2-bar column segment, and the spine row between the two
     bar columns must contain no 8.
  3. Among valid candidates choose the one FARTHEST from the 3-bar (longest
     3-bar segment). This alone resolves 135/137; combined with a tiebreak it
     resolves all but one.
  4. On a true distance tie (both stops equidistant from the 3-bar, ~5/266
     cases), the most principled tiebreak is "toward the 2-bar" -> 265/266.

IRREDUCIBLE AMBIGUITY -> NOT SAFELY IMPROVABLE
----------------------------------------------
Example arc-gen[172] (concat index 176) breaks every principled tiebreak: it is
LOCALLY IDENTICAL to example train index 1 (c3,c2,r2 equal; 3reach up1/dn1;
2reach up6/dn2; 2-bar below) yet the generator picks the OPPOSITE stop. The only
way to reproduce 266/266 locally is a coincidental tiebreak (more-walls-in-row,
then sort-order/prefer-up) that has NO principled basis and resolves ex176 only
by stable-sort luck. Such a tiebreak will not reliably match the HIDDEN
generator's analogous 50/50 cases; per the competition's hard rule a model that
is locally exact but mis-generalizes scores ~1 on hidden examples = a large
regression from the current model's 13.5 points.

Counts: 248/266 unambiguous (single valid stop), 13/266 resolved by far-from-3,
5/266 true 50/50 ties (the generalization-risk set, one of which is
self-contradictory). Conclusion: building a SMALLER exact-and-generalizing ONNX
for this task is INFEASIBLE without recovering the generator's hidden tiebreak
state. This script therefore only documents/validates the rule and does NOT emit
a model claimed superior to the current one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "neurogolf-2026"


def _ray_stops(g: np.ndarray, col: int, r: list[int]) -> tuple[int, int]:
    H = g.shape[0]
    rlo, rhi = min(r), max(r)
    rr = rlo - 1
    while rr >= 0 and g[rr, col] != 8:
        rr -= 1
    up = rr + 1
    rr = rhi + 1
    while rr < H and g[rr, col] != 8:
        rr += 1
    return up, rr - 1


def _solve_vertical(g: np.ndarray) -> np.ndarray | None:
    b3 = np.argwhere(g == 3)
    b2 = np.argwhere(g == 2)
    if len(b3) != 2 or len(b2) != 2:
        return None
    c3 = int(b3[0, 1]); r3 = sorted(int(x) for x in b3[:, 0])
    c2 = int(b2[0, 1]); r2 = sorted(int(x) for x in b2[:, 0])
    rlo3, rhi3 = r3; rlo2, rhi2 = r2; clo, chi = min(c3, c2), max(c3, c2)
    up, down = _ray_stops(g, c3, r3)

    def valid(S: int) -> bool:
        if rlo3 <= S <= rhi3 or rlo2 <= S <= rhi2:
            return False
        seg3 = range(S, rlo3) if S < rlo3 else range(rhi3 + 1, S + 1)
        if any(g[r, c3] == 8 for r in seg3):
            return False
        seg2 = range(S, rlo2) if S < rlo2 else range(rhi2 + 1, S + 1)
        if any(g[r, c2] == 8 for r in seg2):
            return False
        if any(g[S, c] == 8 for c in range(clo, chi + 1)):
            return False
        return True

    def dist3(S: int) -> int:
        return (rlo3 - S) if S < rlo3 else (S - rhi3)

    cands = [s for s in dict.fromkeys([up, down]) if valid(s)]
    if not cands:
        return None
    toward = up if (rlo2 + rhi2) < (rlo3 + rhi3) else down
    # primary: farthest from 3-bar; tiebreak: toward 2-bar (most principled, 265/266)
    S = sorted(cands, key=lambda s: (-dist3(s), 0 if s == toward else 1))[0]
    out = g.copy()
    seg3 = range(S, rlo3) if S < rlo3 else range(rhi3 + 1, S + 1)
    for r in seg3:
        if out[r, c3] == 0:
            out[r, c3] = 3
    seg2 = range(S, rlo2) if S < rlo2 else range(rhi2 + 1, S + 1)
    for r in seg2:
        if out[r, c2] == 0:
            out[r, c2] = 3
    for c in range(clo, chi + 1):
        if out[S, c] == 0:
            out[S, c] = 3
    return out


def predict(g: np.ndarray) -> np.ndarray | None:
    b3 = np.argwhere(g == 3)
    if len(b3) != 2:
        return None
    vert = b3[0, 1] == b3[1, 1]
    if vert:
        return _solve_vertical(g)
    res = _solve_vertical(g.T)
    return None if res is None else res.T


def main() -> int:
    ex = json.load(open(RAW / "task066.json"))
    all_ex = ex["train"] + ex["test"] + ex["arc-gen"]
    ok = 0
    bad = []
    for i, e in enumerate(all_ex):
        g = np.array(e["input"]); o = np.array(e["output"])
        p = predict(g)
        if p is not None and np.array_equal(p, o):
            ok += 1
        else:
            bad.append(i)
    print(f"principled rule (far-from-3, tie->toward-2): {ok}/{len(all_ex)} exact; bad={bad}")
    print("ex176 is a self-contradictory 50/50 generator tie -> not safely reproducible.")
    print("No ONNX emitted: smaller-and-generalizing model is INFEASIBLE for task066.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
