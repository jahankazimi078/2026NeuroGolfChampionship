#!/usr/bin/env python3
"""task364: recolor thin color-3 paths by per-component topology.

Each 4-connected component of color-3 cells is a thin path. Classify by shape:
  - contains a junction cell (degree>=3)        -> color 2  (T/Y, 3 endpoints)
  - else has >=2 distinct corner cells           -> color 6  (Z/U, 2 bends)
  - else (a single bend, L-shape)                -> color 1

Implemented purely in-graph (opset 10) via per-connected-component MAX-flood
labeling:
  * per-cell mask M of color-3 cells; directional neighbor sums via shift convs.
  * junction indicator (deg>=3) and corner indicator (one vertical & one
    horizontal neighbor).
  * three MAX-floods within the same-color component mask (8-connected 3x3
    MaxPool, capped to the mask each round; distinct components never touch
    diagonally so 8-connectivity is safe and reaches the max 8-conn component
    diameter of 10 in ITER=10 rounds):
      - junction-presence flood -> color-2 selector;
      - max corner-id flood (Cmax) and max (BIG-id) corner flood (=> BIG-Cmin)
        -> two distinct corners iff Cmax + (BIG-Cmin) - BIG > 0 -> color-6.
  * remaining color-3 cells -> color 1.
The output recolors only the color-3 cells; everything else passes through.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

CHANNELS, HEIGHT, WIDTH = 10, 30, 30
ITER = 10
BIG = 901.0
CAP = 100000.0


@dataclass
class Result:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


# ---------------------------------------------------------------------------
# numpy reference (conv-emulated) used only to gate which tasks match
# ---------------------------------------------------------------------------
def _shift(a, dy, dx):
    out = np.zeros_like(a)
    H, W = a.shape
    ys = slice(max(0, dy), H + min(0, dy))
    xs = slice(max(0, dx), W + min(0, dx))
    yt = slice(max(0, -dy), H + min(0, -dy))
    xt = slice(max(0, -dx), W + min(0, -dx))
    out[yt, xt] = a[ys, xs]
    return out


def _maxpool3(f):
    H, W = f.shape
    p = np.full((H + 2, W + 2), -1e30, np.float32)
    p[1:-1, 1:-1] = f
    g = np.full_like(f, -1e30)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            g = np.maximum(g, p[dy:dy + H, dx:dx + W])
    return g


def _floodmax(seed, maskcap):
    f = np.minimum(seed, maskcap)
    for _ in range(ITER):
        f = np.minimum(_maxpool3(f), maskcap)
    return f


def reference(a: np.ndarray) -> np.ndarray:
    H, W = a.shape
    full = np.zeros((30, 30), np.float32)
    full[:H, :W] = a
    M = (full == 3).astype(np.float32)
    up, dn = _shift(M, -1, 0), _shift(M, 1, 0)
    lf, rt = _shift(M, 0, -1), _shift(M, 0, 1)
    vert, horiz = up + dn, lf + rt
    deg = vert + horiz
    vert_eq1 = np.clip(vert, 0, 1) - np.clip(vert - 1, 0, 1)
    horiz_eq1 = np.clip(horiz, 0, 1) - np.clip(horiz - 1, 0, 1)
    corner = M * vert_eq1 * horiz_eq1
    junc = M * np.clip(deg - 2, 0, 1)
    idg = (np.arange(30)[:, None] * 30 + np.arange(30)[None, :] + 1).astype(np.float32)
    maskcap = M * CAP
    jf = _floodmax(junc * CAP, maskcap)
    cmax = _floodmax(corner * idg, maskcap)
    smax = _floodmax(corner * (BIG - idg), maskcap)
    is2 = np.clip(jf, 0, 1)
    two_corner = np.clip(cmax + smax - BIG, 0, 1)
    is6 = (1 - is2) * two_corner
    is1 = M * (1 - is2) * (1 - is6)
    out = 2 * M * is2 + 6 * is6 + 1 * is1
    return out[:H, :W].astype(int)


def matches(examples) -> bool:
    for e in examples:
        a, b = np.array(e["input"]), np.array(e["output"])
        if a.shape != b.shape:
            return False
        if not np.array_equal(reference(a), b):
            return False
    return True


# ---------------------------------------------------------------------------
# ONNX construction
# ---------------------------------------------------------------------------
def _shift_kernel(dy, dx):
    """3x3 conv kernel (1,1,3,3) that outputs the neighbor at offset (dy,dx)."""
    k = np.zeros((1, 1, 3, 3), np.float32)
    k[0, 0, 1 + dy, 1 + dx] = 1.0
    return k


def build_model() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    sel3 = np.zeros((1, CHANNELS, 1, 1), np.float32)
    sel3[0, 3, 0, 0] = 1.0
    idg = (np.arange(30)[:, None] * 30 + np.arange(30)[None, :] + 1).astype(np.float32)
    idg = idg.reshape(1, 1, 30, 30)

    inits = [
        numpy_helper.from_array(sel3, "W_sel3"),
        numpy_helper.from_array(_shift_kernel(-1, 0), "W_up"),
        numpy_helper.from_array(_shift_kernel(1, 0), "W_dn"),
        numpy_helper.from_array(_shift_kernel(0, -1), "W_lf"),
        numpy_helper.from_array(_shift_kernel(0, 1), "W_rt"),
        numpy_helper.from_array(idg, "ID"),
        numpy_helper.from_array(np.asarray(BIG, np.float32), "BIG"),
        numpy_helper.from_array(np.asarray(CAP, np.float32), "CAP"),
        numpy_helper.from_array(np.asarray(1.0, np.float32), "ONE"),
        numpy_helper.from_array(np.asarray(2.0, np.float32), "TWO"),
    ]

    nodes = []

    def conv(x, w, y):
        nodes.append(onnx.helper.make_node("Conv", [x, w], [y], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))

    # M = color-3 mask
    nodes.append(onnx.helper.make_node("Conv", ["input", "W_sel3"], ["M"], kernel_shape=[1, 1]))

    # directional neighbor masks
    conv("M", "W_up", "up")
    conv("M", "W_dn", "dn")
    conv("M", "W_lf", "lf")
    conv("M", "W_rt", "rt")
    nodes.append(onnx.helper.make_node("Add", ["up", "dn"], ["vert"]))
    nodes.append(onnx.helper.make_node("Add", ["lf", "rt"], ["horiz"]))
    nodes.append(onnx.helper.make_node("Add", ["vert", "horiz"], ["deg"]))

    # vert==1 / horiz==1 indicators: clip(x,0,1) - clip(x-1,0,1)
    nodes.append(onnx.helper.make_node("Clip", ["vert"], ["vert_c0"], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Sub", ["vert", "ONE"], ["vert_m1"]))
    nodes.append(onnx.helper.make_node("Clip", ["vert_m1"], ["vert_c1"], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Sub", ["vert_c0", "vert_c1"], ["vert_eq1"]))
    nodes.append(onnx.helper.make_node("Clip", ["horiz"], ["horiz_c0"], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Sub", ["horiz", "ONE"], ["horiz_m1"]))
    nodes.append(onnx.helper.make_node("Clip", ["horiz_m1"], ["horiz_c1"], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Sub", ["horiz_c0", "horiz_c1"], ["horiz_eq1"]))
    nodes.append(onnx.helper.make_node("Mul", ["vert_eq1", "horiz_eq1"], ["corner_vh"]))
    nodes.append(onnx.helper.make_node("Mul", ["corner_vh", "M"], ["corner"]))

    # junction: deg>=3 -> clip(deg-2,0,1)
    nodes.append(onnx.helper.make_node("Sub", ["deg", "TWO"], ["deg_m2"]))
    nodes.append(onnx.helper.make_node("Clip", ["deg_m2"], ["junc_raw"], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Mul", ["junc_raw", "M"], ["junc"]))

    # mask cap = M * CAP
    nodes.append(onnx.helper.make_node("Mul", ["M", "CAP"], ["maskcap"]))

    # seeds
    nodes.append(onnx.helper.make_node("Mul", ["junc", "CAP"], ["seed_j"]))
    nodes.append(onnx.helper.make_node("Mul", ["corner", "ID"], ["seed_cmax"]))
    nodes.append(onnx.helper.make_node("Sub", ["BIG", "ID"], ["big_minus_id"]))
    nodes.append(onnx.helper.make_node("Mul", ["corner", "big_minus_id"], ["seed_smax"]))

    def floodmax(seed_name, tag):
        prev = f"{tag}_0"
        nodes.append(onnx.helper.make_node("Min", [seed_name, "maskcap"], [prev]))
        for i in range(1, ITER + 1):
            mx = f"{tag}_mx{i}"
            nodes.append(onnx.helper.make_node(
                "MaxPool", [prev], [mx], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
            nxt = f"{tag}_{i}"
            nodes.append(onnx.helper.make_node("Min", [mx, "maskcap"], [nxt]))
            prev = nxt
        return prev

    jf = floodmax("seed_j", "jf")
    cmax = floodmax("seed_cmax", "cmx")
    smax = floodmax("seed_smax", "smx")

    # selectors
    nodes.append(onnx.helper.make_node("Clip", [jf], ["is2"], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Add", [cmax, smax], ["csum"]))
    nodes.append(onnx.helper.make_node("Sub", ["csum", "BIG"], ["csum_b"]))
    nodes.append(onnx.helper.make_node("Clip", ["csum_b"], ["two_corner"], min=0.0, max=1.0))
    nodes.append(onnx.helper.make_node("Sub", ["ONE", "is2"], ["not2"]))
    nodes.append(onnx.helper.make_node("Mul", ["not2", "two_corner"], ["is6"]))
    nodes.append(onnx.helper.make_node("Sub", ["ONE", "is6"], ["not6"]))
    nodes.append(onnx.helper.make_node("Mul", ["not2", "not6"], ["sel1_raw"]))
    nodes.append(onnx.helper.make_node("Mul", ["sel1_raw", "M"], ["is1"]))

    # newcolor field = 2*M*is2 + 6*is6 + 1*is1  (only on color-3 cells)
    nodes.append(onnx.helper.make_node("Mul", ["M", "is2"], ["m_is2"]))
    nodes.append(onnx.helper.make_node("Mul", ["m_is2", "TWO"], ["term2"]))
    six = numpy_helper.from_array(np.asarray(6.0, np.float32), "SIX")
    inits.append(six)
    nodes.append(onnx.helper.make_node("Mul", ["is6", "SIX"], ["term6"]))
    nodes.append(onnx.helper.make_node("Add", ["term2", "term6"], ["t26"]))
    nodes.append(onnx.helper.make_node("Add", ["t26", "is1"], ["newcolor"]))

    # build output one-hot: input with color-3 channel removed, plus new colors
    # delta per channel = (-3sel)*M  + (one-hot of newcolor). Simplest: start
    # from input, zero channel 3 where M, set channels 1/2/6 from selectors.
    # channel writes via scatter through 1x1 convs on the [is1,is2_on_M,is6] stack.
    nodes.append(onnx.helper.make_node("Concat", ["is1", "m_is2", "is6"], ["sels"], axis=1))
    # W_place: 3 input channels -> 10 output channels at colors 1,2,6
    place = np.zeros((CHANNELS, 3, 1, 1), np.float32)
    place[1, 0, 0, 0] = 1.0  # is1 -> color1
    place[2, 1, 0, 0] = 1.0  # m_is2 -> color2
    place[6, 2, 0, 0] = 1.0  # is6 -> color6
    inits.append(numpy_helper.from_array(place, "W_place"))
    nodes.append(onnx.helper.make_node("Conv", ["sels", "W_place"], ["placed"], kernel_shape=[1, 1]))
    # remove color-3 channel contribution: subtract M from channel 3
    rem = np.zeros((CHANNELS, 1, 1, 1), np.float32)
    rem[3, 0, 0, 0] = 1.0
    inits.append(numpy_helper.from_array(rem, "W_rem3"))
    nodes.append(onnx.helper.make_node("Conv", ["M", "W_rem3"], ["rem3"], kernel_shape=[1, 1]))
    nodes.append(onnx.helper.make_node("Sub", ["input", "rem3"], ["minus3"]))
    nodes.append(onnx.helper.make_node("Add", ["minus3", "placed"], ["output"]))

    graph = onnx.helper.make_graph(nodes, "path_topology_recolor", [inp], [out], inits)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples, task_num: int):
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    opts = onnxruntime.SessionOptions()
    opts.enable_profiling = True
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    sess = onnxruntime.InferenceSession(sanitized.SerializeToString(), opts)
    right, wrong, _ = ng.verify_subset(sess, examples)
    trace = sess.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} wrong ({right} right)")
    memory, params = ng.score_network(sanitized, trace)
    if memory is None or params is None:
        raise RuntimeError("cost failed")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def build_task(task_path: Path, model_dir: Path) -> Result:
    n = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data.get("arc-gen", [])
    res = Result(task=n, status="unsolved", examples=len(examples))
    if not matches(examples):
        res.reason = "rule mismatch"
        return res
    mp = model_dir / f"task{n:03d}.onnx"
    onnx.save(build_model(), mp)
    try:
        mem, params, pts = verify_model(mp, examples, n)
    except Exception as exc:  # noqa: BLE001
        mp.unlink(missing_ok=True)
        res.status = "failed"
        res.reason = str(exc)
        return res
    return Result(task=n, status="solved", examples=len(examples), memory=mem,
                  params=params, estimated_points=pts, model_path=str(mp))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--task-ids", type=int, nargs="*", default=[364])
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / "wf2_path_topology_recolor"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids:
        want = {f"task{t:03d}.json" for t in args.task_ids}
        paths = [p for p in paths if p.name in want]

    results = []
    for p in paths:
        r = build_task(p, model_dir)
        results.append(r)
        if r.status == "solved":
            print(f"task{r.task:03d} SOLVED mem={r.memory} params={r.params} pts={r.estimated_points:.3f}", flush=True)
        else:
            print(f"task{r.task:03d} {r.status}: {r.reason}", flush=True)

    (run_dir / "metrics.json").write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    solved = [r for r in results if r.status == "solved"]
    print(json.dumps({"timestamp": ts, "solved": len(solved),
                      "points": sum(r.estimated_points or 0 for r in solved)}, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
