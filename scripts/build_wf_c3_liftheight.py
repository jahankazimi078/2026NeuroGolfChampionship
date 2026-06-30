#!/usr/bin/env python3
"""Shift-up-by-own-height templates (task128 family).

Rule: each color block (resting on the bottom edge) translates straight up by
its own pixel height h_c (= number of rows it occupies). Columns unchanged,
background becomes black where the block left from. Generalizes: h_c is computed
in-graph as the per-channel row count, and the per-channel up-shift is a
dynamic one-hot selection matrix M_c[y,z] = relu(1 - (z - y - h_c)^2), applied
as a batched MatMul M @ input over the (1,10) leading dims.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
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


def predict(grid: np.ndarray) -> np.ndarray | None:
    o = np.zeros_like(grid)
    for c in range(1, 10):
        m = grid == c
        if not m.any():
            continue
        ys, xs = np.where(m)
        h = ys.max() - ys.min() + 1
        ny = ys - h
        if ny.min() < 0:
            return None
        o[ny, xs] = c
    return o


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "shape mismatch"
        p = predict(i)
        if p is None:
            return "shift out of bounds"
        if not np.array_equal(p, o):
            return "not shift-up-by-height"
    return None


def make_model() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    # B[y,z] = z - y, shape (1,1,H,W) for broadcast over channels.
    yy = np.arange(HEIGHT, dtype=np.float32).reshape(HEIGHT, 1)
    zz = np.arange(WIDTH, dtype=np.float32).reshape(1, WIDTH)
    B = (zz - yy).reshape(1, 1, HEIGHT, WIDTH)  # z - y (H==W==30)

    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    one = np.ones((1, 1, 1, 1), dtype=np.float32)

    inits = [
        numpy_helper.from_array(B.astype(np.float32), name="B"),
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(one, name="one"),
    ]

    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # per-channel row presence -> height h_c
        onnx.helper.make_node("ReduceSum", ["marked"], ["rowhas_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["rowhas_raw"], ["rowhas"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["rowhas"], ["hc"], axes=[2], keepdims=1),  # (1,10,1,1)
        # M[y,z] = relu(1 - (B - hc)^2)  shape (1,10,H,W)
        onnx.helper.make_node("Sub", ["B", "hc"], ["d"]),
        onnx.helper.make_node("Mul", ["d", "d"], ["d2"]),
        onnx.helper.make_node("Sub", ["one", "d2"], ["m_raw"]),
        onnx.helper.make_node("Relu", ["m_raw"], ["M"]),
        # shifted = M @ marked  (batched over (1,10))
        onnx.helper.make_node("MatMul", ["M", "marked"], ["fg"]),
        # background reconstruction
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_ch"]),
        onnx.helper.make_node("Add", ["fg", "bg_ch"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "lift_height", [inp], [out], inits)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int):
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    right, wrong, _ = ng.verify_subset(session, examples)
    trace = session.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} wrong / {right} right")
    memory, params = ng.score_network(sanitized, trace)
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "wf_c3_liftheight")
    ap.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = ap.parse_args()

    model_dir = args.out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{t:03d}.json" for t in args.task_ids}
        task_paths = [p for p in task_paths if p.name in wanted]

    results = []
    for tp in task_paths:
        task_num = int(tp.stem.removeprefix("task"))
        data = json.loads(tp.read_text())
        examples = data["train"] + data["test"] + data["arc-gen"]
        reason = detect_rule(examples)
        if reason is not None:
            results.append({"task": task_num, "status": "unsolved", "reason": reason})
            print(f"task{task_num:03d} unsolved: {reason}")
            continue
        mp = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_model(), mp)
        try:
            memory, params, points = verify_model(mp, examples, task_num)
        except Exception as e:
            mp.unlink(missing_ok=True)
            results.append({"task": task_num, "status": "failed", "reason": str(e)})
            print(f"task{task_num:03d} failed: {e}")
            continue
        results.append({"task": task_num, "status": "solved", "memory": memory,
                        "params": params, "estimated_points": points, "model_path": str(mp)})
        print(f"task{task_num:03d} solved mem={memory} params={params} pts={points:.3f}")

    (args.out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
