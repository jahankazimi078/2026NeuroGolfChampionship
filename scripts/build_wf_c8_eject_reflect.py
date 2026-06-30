#!/usr/bin/env python3
"""Eject-and-reflect template (task390, cluster c8).

Rule family: a rectangular frame of color 2 has two opposite "full" walls
(either the top/bottom rows or the left/right columns). Inside the frame sit
shapes of color 5. Each interior 5-cell is removed and re-stamped OUTSIDE the
frame, reflected across whichever of the two full walls is nearer to it.
Background is color 0; only colors {0,2,5} appear.

Orientation: if the maximum count of color-2 cells in any single row is >= the
maximum in any single column, the full walls are horizontal rows (reflect over
rows r0=top, r1=bottom); otherwise they are vertical columns (reflect over
columns c0=left, c1=right). A 5 at row r reflects over the top wall when
2*r < r0+r1, else over the bottom wall (and symmetrically for columns).

The reflection is implemented as a data-dependent permutation matrix built with
the one-hot trick relu(1-(i+j-2a)^2) and applied via MatMul along the relevant
spatial axis. Opset 10.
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
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "neurogolf-2026"


def load_examples(task_num: int) -> dict:
    with open(RAW_DIR / f"task{task_num:03d}.json") as f:
        return json.load(f)

CHANNELS, HEIGHT, WIDTH = 10, 30, 30
BIG = 1000.0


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


def predict(grid: np.ndarray) -> np.ndarray | None:
    cols = set(int(v) for v in np.unique(grid))
    if not cols.issubset({0, 2, 5}):
        return None
    m2 = (grid == 2)
    if not m2.any() or not (grid == 5).any():
        return None
    rr = np.where(m2.any(1))[0]
    cc = np.where(m2.any(0))[0]
    r0, r1 = int(rr.min()), int(rr.max())
    c0, c1 = int(cc.min()), int(cc.max())
    horiz = m2.sum(1).max() >= m2.sum(0).max()
    out = grid.copy()
    fives = np.argwhere(grid == 5)
    for r, c in fives:
        out[r, c] = 0
    H, W = grid.shape
    for r, c in fives:
        if horiz:
            nr = 2 * r0 - r if (2 * r < r0 + r1) else 2 * r1 - r
            if 0 <= nr < H:
                out[nr, c] = 5
        else:
            nc = 2 * c0 - c if (2 * c < c0 + c1) else 2 * c1 - c
            if 0 <= nc < W:
                out[r, nc] = 5
    return out


def build_graph() -> onnx.ModelProto:
    iota_r = np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1)
    iota_c = np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH)

    inits = [
        numpy_helper.from_array(iota_r, name="iota_r"),     # ro on axis2 / ri on axis2
        numpy_helper.from_array(iota_c, name="iota_c"),     # co on axis3 / ci on axis3
        numpy_helper.from_array(np.asarray(1.0, np.float32), name="one"),
        numpy_helper.from_array(np.asarray(2.0, np.float32), name="two"),
        numpy_helper.from_array(np.asarray(BIG, np.float32), name="big"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="idx2"),
        numpy_helper.from_array(np.array([5], dtype=np.int64), name="idx5"),
    ]

    n = []
    A = helper.make_node
    # --- split channels ---
    # m2 = input[:,2:3], m5 = input[:,5:6]
    n.append(A("Gather", ["input", "idx2"], ["m2"], axis=1))
    n.append(A("Gather", ["input", "idx5"], ["m5"], axis=1))
    n.append(A("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1))  # (1,1,30,30)

    # --- bounding box of color 2 ---
    # row profile of 2
    n.append(A("ReduceSum", ["m2"], ["r2_raw"], axes=[3], keepdims=1))  # (1,1,30,1)
    n.append(A("Clip", ["r2_raw"], ["r2"], min=0.0, max=1.0))
    n.append(A("ReduceSum", ["m2"], ["c2_raw"], axes=[2], keepdims=1))  # (1,1,1,30)
    n.append(A("Clip", ["c2_raw"], ["c2"], min=0.0, max=1.0))
    # r0 = min row with 2 ; r1 = max
    n.append(A("Mul", ["r2", "iota_r"], ["r2w"]))
    n.append(A("ReduceMax", ["r2w"], ["r1"], axes=[2], keepdims=1))  # (1,1,1,1)
    n.append(A("Sub", ["one", "r2"], ["r2inv"]))
    n.append(A("Mul", ["r2inv", "big"], ["r2big"]))
    n.append(A("Add", ["r2w", "r2big"], ["r2masked"]))
    n.append(A("ReduceMin", ["r2masked"], ["r0"], axes=[2], keepdims=1))
    n.append(A("Mul", ["c2", "iota_c"], ["c2w"]))
    n.append(A("ReduceMax", ["c2w"], ["c1"], axes=[3], keepdims=1))
    n.append(A("Sub", ["one", "c2"], ["c2inv"]))
    n.append(A("Mul", ["c2inv", "big"], ["c2big"]))
    n.append(A("Add", ["c2w", "c2big"], ["c2masked"]))
    n.append(A("ReduceMin", ["c2masked"], ["c0"], axes=[3], keepdims=1))

    # orientation flag: horiz = (max row count of 2) >= (max col count of 2)
    n.append(A("ReduceMax", ["r2_raw"], ["maxrow"], axes=[2], keepdims=1))  # (1,1,1,1)
    n.append(A("ReduceMax", ["c2_raw"], ["maxcol"], axes=[3], keepdims=1))  # (1,1,1,1)
    # horiz_flag = 1 if maxrow>=maxcol else 0  -> clip(maxrow-maxcol+1?), use sign via Clip
    n.append(A("Sub", ["maxrow", "maxcol"], ["mrc"]))
    # mrc>=0 -> 1 ; mrc<0 -> 0 . clip(mrc*BIG +1?, 0,1) handles >=0 ->1, <0(<=-BIG)->0
    n.append(A("Mul", ["mrc", "big"], ["mrcb"]))
    n.append(A("Add", ["mrcb", "one"], ["mrcb1"]))
    n.append(A("Clip", ["mrcb1"], ["horiz_flag"], min=0.0, max=1.0))  # (1,1,1,1)

    # ============ HORIZONTAL reflection (over rows) ============
    # axis sums for split: top if 2*ri < r0+r1
    n.append(A("Add", ["r0", "r1"], ["rsum"]))           # (1,1,1,1)
    n.append(A("Mul", ["iota_r", "two"], ["two_ri"]))    # (1,1,30,1)
    # seltop_row = clip(rsum - 2*ri, 0,1)  (1 where 2*ri < rsum, i.e. <=rsum-1)
    n.append(A("Sub", ["rsum", "two_ri"], ["topdiff"]))
    n.append(A("Clip", ["topdiff"], ["seltop_row"], min=0.0, max=1.0))  # (1,1,30,1)
    n.append(A("Sub", ["one", "seltop_row"], ["selbot_row"]))
    # split source 5 by row
    n.append(A("Mul", ["m5", "seltop_row"], ["m5_top"]))   # (1,1,30,30)
    n.append(A("Mul", ["m5", "selbot_row"], ["m5_bot"]))
    # P_top[ro,ri] = relu(1-(ro+ri-2*r0)^2) ; ro on axis2, ri on axis3
    n.append(A("Mul", ["r0", "two"], ["two_r0"]))
    # need iota along axis3 for ri: reshape iota_c values? iota_c spans WIDTH=30 == HEIGHT, reuse as index 0..29
    # ro = iota_r (1,1,30,1) ; ri = iota_c (1,1,1,30)
    n.append(A("Add", ["iota_r", "iota_c"], ["ro_ri"]))           # (1,1,30,30)
    n.append(A("Sub", ["ro_ri", "two_r0"], ["pt_d"]))
    n.append(A("Mul", ["pt_d", "pt_d"], ["pt_d2"]))
    n.append(A("Sub", ["one", "pt_d2"], ["pt_r"]))
    n.append(A("Relu", ["pt_r"], ["P_top"]))                      # (1,1,30,30)
    # P_bot over r1
    n.append(A("Mul", ["r1", "two"], ["two_r1"]))
    n.append(A("Sub", ["ro_ri", "two_r1"], ["pb_d"]))
    n.append(A("Mul", ["pb_d", "pb_d"], ["pb_d2"]))
    n.append(A("Sub", ["one", "pb_d2"], ["pb_r"]))
    n.append(A("Relu", ["pb_r"], ["P_bot"]))
    # new5_top[ro,c] = sum_ri P_top[ro,ri]*m5_top[ri,c] = MatMul(P_top, m5_top)
    n.append(A("MatMul", ["P_top", "m5_top"], ["new5_top"]))      # (1,1,30,30)
    n.append(A("MatMul", ["P_bot", "m5_bot"], ["new5_bot"]))
    n.append(A("Add", ["new5_top", "new5_bot"], ["new5_h"]))

    # ============ VERTICAL reflection (over cols) ============
    n.append(A("Add", ["c0", "c1"], ["csum"]))
    n.append(A("Mul", ["iota_c", "two"], ["two_ci"]))   # (1,1,1,30)
    n.append(A("Sub", ["csum", "two_ci"], ["leftdiff"]))
    n.append(A("Clip", ["leftdiff"], ["sel_left"], min=0.0, max=1.0))  # (1,1,1,30)
    n.append(A("Sub", ["one", "sel_left"], ["sel_right"]))
    n.append(A("Mul", ["m5", "sel_left"], ["m5_left"]))
    n.append(A("Mul", ["m5", "sel_right"], ["m5_right"]))
    # Q_left[ci,co] = relu(1-(ci+co-2*c0)^2) ; ci on axis2, co on axis3
    n.append(A("Mul", ["c0", "two"], ["two_c0"]))
    n.append(A("Sub", ["ro_ri", "two_c0"], ["ql_d"]))   # ro_ri = i(axis2)+j(axis3) symmetric
    n.append(A("Mul", ["ql_d", "ql_d"], ["ql_d2"]))
    n.append(A("Sub", ["one", "ql_d2"], ["ql_r"]))
    n.append(A("Relu", ["ql_r"], ["Q_left"]))
    n.append(A("Mul", ["c1", "two"], ["two_c1"]))
    n.append(A("Sub", ["ro_ri", "two_c1"], ["qr_d"]))
    n.append(A("Mul", ["qr_d", "qr_d"], ["qr_d2"]))
    n.append(A("Sub", ["one", "qr_d2"], ["qr_r"]))
    n.append(A("Relu", ["qr_r"], ["Q_right"]))
    # new5_left[r,co] = sum_ci m5_left[r,ci]*Q_left[ci,co] = MatMul(m5_left, Q_left)
    n.append(A("MatMul", ["m5_left", "Q_left"], ["new5_left"]))
    n.append(A("MatMul", ["m5_right", "Q_right"], ["new5_right"]))
    n.append(A("Add", ["new5_left", "new5_right"], ["new5_v"]))

    # ============ select orientation ============
    n.append(A("Mul", ["new5_h", "horiz_flag"], ["new5_h_sel"]))
    n.append(A("Sub", ["one", "horiz_flag"], ["vert_flag"]))
    n.append(A("Mul", ["new5_v", "vert_flag"], ["new5_v_sel"]))
    n.append(A("Add", ["new5_h_sel", "new5_v_sel"], ["new5_raw"]))
    # clamp to {0,1} and keep only inside active grid
    n.append(A("Clip", ["new5_raw"], ["new5_c"], min=0.0, max=1.0))
    n.append(A("Mul", ["new5_c", "present"], ["new5"]))   # (1,1,30,30)

    # ============ assemble output one-hot ============
    # ch2_out = m2 ; ch5_out = new5 ; ch0_out = present - m2 - new5 ; others 0
    n.append(A("Sub", ["present", "m2"], ["ch0_a"]))
    n.append(A("Sub", ["ch0_a", "new5"], ["ch0_out"]))    # (1,1,30,30)
    # zero channel (1,1,30,30)
    n.append(A("Sub", ["m2", "m2"], ["zero1"]))
    # build channels list in order 0..9
    chans = ["ch0_out", "zero1", "m2", "zero1", "zero1", "new5",
             "zero1", "zero1", "zero1", "zero1"]
    n.append(A("Concat", chans, ["output"], axis=1))

    graph = helper.make_graph(
        n, "eject_reflect",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, CHANNELS, HEIGHT, WIDTH])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, CHANNELS, HEIGHT, WIDTH])],
        inits,
    )
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: dict) -> tuple[int, int, int, float]:
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    opts = onnxruntime.SessionOptions()
    opts.enable_profiling = True
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.profile_file_prefix = "wf_c8_eject"
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), opts)
    all_ex = examples["train"] + examples["test"] + examples["arc-gen"]
    right, wrong, _ = ng.verify_subset(session, all_ex)
    trace = session.end_profiling()
    memory, params = ng.score_network(sanitized, trace)
    pts = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return right, wrong, int(memory), int(params), float(pts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-ids", type=int, nargs="*", default=[390])
    ap.add_argument("--out-dir", type=str,
                    default=str(ROOT / "data" / "processed" / "wf_c8_eject_reflect"))
    args = ap.parse_args()

    model_dir = Path(args.out_dir) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for t in args.task_ids:
        examples = load_examples(t)
        all_ex = examples["train"] + examples["test"] + examples["arc-gen"]
        # numpy pre-check
        bad = 0
        for ex in all_ex:
            g = np.array(ex["input"])
            p = predict(g)
            if p is None or not np.array_equal(p, np.array(ex["output"])):
                bad += 1
        if bad:
            results.append(Result(t, "skip", reason=f"numpy {bad} wrong"))
            print(f"task{t}: numpy precheck FAILED {bad}")
            continue
        model = build_graph()
        mp = model_dir / f"task{t:03d}.onnx"
        onnx.save(model, mp)
        right, wrong, mem, par, pts = verify_model(mp, examples)
        if wrong == 0:
            results.append(Result(t, "ok", len(all_ex), mem, par, pts, str(mp)))
            print(f"task{t}: OK right={right} wrong=0 mem={mem} params={par} pts={pts:.3f}")
        else:
            mp.unlink(missing_ok=True)
            results.append(Result(t, "fail", reason=f"onnx wrong={wrong}"))
            print(f"task{t}: ONNX wrong={wrong}")

    metrics = Path(args.out_dir) / "metrics.json"
    metrics.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    print("metrics ->", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
