#!/usr/bin/env python3
"""task133 — marker/template footprint stamping (workflow B size attempt).

VERIFIED RULE (267/267 examples; numpy reference below):
  * The grid contains several disjoint objects. Each object = one solid square
    M-block (the shared "marker" color) plus one adjacent partner block of a
    distinct color P.
  * Marker color M = the nonzero color that is 4-adjacent to the MOST DISTINCT
    other nonzero colors. (This is exact, 267/267, and is conv-friendly — no
    connected components needed for M.)
  * Exactly one object is the TEMPLATE: the object whose partner footprint (set
    of block-offsets relative to its M-block) has the most cells. The template's
    M-block is always 1x1; its partner pattern is T = set of (br,bc) offsets.
  * EVERY non-template object has exactly ONE partner block (offset count == 1),
    sitting on one side of its s*s M-block (o0 in {(0,1),(1,0),(0,-1),(-1,0)}).
  * Output = input with the template's footprint T stamped (scaled by each
    object's M-block size s, painting full s*s blocks of color P) at EVERY
    M-block.  Painting T at the template too is idempotent, so the template need
    not be special-cased for the painting step (only for COMPUTING T).

WHY THIS BUILDER DOES NOT EMIT A SMALLER MODEL (size win infeasible):
  The painting requires T (the template footprint as a pixel pattern) and a
  per-object variable Kronecker upsampling by s in {1,2,3,4}.  Identifying the
  template requires associating partner pixels to their own M-block and
  comparing footprints across a variable number of objects — i.e. connected
  components.  Every conv-cheap proxy tested for template identification
  (max partner pixels, unique-non-solid partner, fixed-window partner counts at
  radii 2..5) is INEXACT (best 213/267).  M-detection alone already costs tens
  of thousands of bytes (a MaxPool over (1,10,30,30) = 36000 f32 bytes), and the
  template-association + 4-scale stamping machinery reintroduces the bulk of the
  current model's cost.  The current model (best_solution/runs/53580105) already
  implements exactly this pipeline at cost 191455 (12.84 pts); no general
  reimplementation found here is strictly smaller, so success is reported False.

Run: .venv/bin/python scripts/wf_b_task133.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "data" / "raw" / "neurogolf-2026" / "task133.json"


def _components(mask: np.ndarray):
    H, W = mask.shape
    lab = np.zeros((H, W), int)
    cur = 0
    boxes = []
    for i in range(H):
        for j in range(W):
            if mask[i, j] and lab[i, j] == 0:
                cur += 1
                stack = [(i, j)]
                lab[i, j] = cur
                cells = [(i, j)]
                while stack:
                    y, x = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and lab[ny, nx] == 0:
                            lab[ny, nx] = cur
                            stack.append((ny, nx))
                            cells.append((ny, nx))
                boxes.append(cells)
    return lab, cur, boxes


def predict(a: np.ndarray) -> np.ndarray:
    """Verified-exact numpy reference for the task-133 rule."""
    H, W = a.shape
    _, _, objs = _components(a != 0)
    cnt = defaultdict(int)
    for obj in objs:
        for c in {a[y, x] for (y, x) in obj}:
            cnt[c] += 1
    M = max(cnt, key=lambda c: (cnt[c], -c))  # shared marker color

    objects = []
    for obj in objs:
        if M not in {a[y, x] for (y, x) in obj}:
            continue
        mcells = [(y, x) for (y, x) in obj if a[y, x] == M]
        pcells = [(y, x) for (y, x) in obj if a[y, x] != M]
        ys = [c[0] for c in mcells]
        xs = [c[1] for c in mcells]
        mt, ml = min(ys), min(xs)
        mh = max(ys) - mt + 1
        mw = max(xs) - ml + 1
        P = a[pcells[0]] if pcells else None
        offs = {((y - mt) // mh, (x - ml) // mw) for (y, x) in pcells}
        objects.append((mt, ml, mh, mw, P, offs))

    T = max((o[5] for o in objects), key=len)  # template footprint

    out = a.copy()
    for (mt, ml, mh, mw, P, _offs) in objects:  # paint T at every M-block (idempotent on template)
        if P is None:
            continue
        for (br, bc) in T:
            for dy in range(mh):
                for dx in range(mw):
                    r, c = mt + br * mh + dy, ml + bc * mw + dx
                    if 0 <= r < H and 0 <= c < W:
                        out[r, c] = P
    return out


def main() -> int:
    ex = json.loads(TASK.read_text())
    ok = bad = 0
    for split in ("train", "test", "arc-gen"):
        for d in ex[split]:
            a = np.array(d["input"])
            b = np.array(d["output"])
            if np.array_equal(predict(a), b):
                ok += 1
            else:
                bad += 1
    print(f"numpy rule exact on {ok}/{ok + bad} examples (bad={bad})")
    print("No general opset-10 graph strictly smaller than current cost 191455 was found; "
          "size win deemed infeasible (template id needs connected components + variable "
          "per-object Kronecker scaling; no conv-cheap exact proxy exists).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
