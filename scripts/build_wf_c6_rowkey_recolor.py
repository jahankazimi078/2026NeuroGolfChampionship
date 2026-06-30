#!/usr/bin/env python3
"""Row-key recolor ONNX template (task 312 family).

Rule: colour 5 is the "paintable" colour. Every cell of colour 5 is recoloured
to the key colour of its row, where a row's key colour is the leftmost non-zero
cell in that row (the key colours are never 5). All other cells are unchanged.

In-graph implementation (opset 10):
- nz = present - channel0 marks non-zero coloured cells.
- A left-exclusive prefix-OR along the width axis (log-doubling with dilated
  shift convolutions for d = 1,2,4,8,16) yields any_left = 1 where some non-zero
  cell exists strictly to the left in the row. leftmost = nz & ~any_left.
- key_oh (1,10,H,1) = ReduceSum over width of input * leftmost: the one-hot key
  colour per row.
- paint5 (1,1,H,W) = channel 5. Output = input - (channel-5 contribution) +
  paint5 * key_oh, painting each 5-cell with its row key colour.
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

CHANNELS = 10
WIDTH = 30
PAINT = 5
SHIFTS = [1, 2, 4, 8, 16]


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


def _np_solve(inp: np.ndarray) -> np.ndarray | None:
    H, W = inp.shape
    out = inp.copy()
    key = np.zeros(H, dtype=int)
    for i in range(H):
        nz = np.where(inp[i] != 0)[0]
        if len(nz):
            key[i] = inp[i, nz[0]]
            if key[i] == PAINT:
                return None
    for i in range(H):
        for j in range(W):
            if inp[i, j] == PAINT:
                out[i, j] = key[i]
    return out


def detect(examples: list[dict]) -> tuple[bool, str]:
    for ex in examples:
        grid, expected = np.array(ex["input"]), np.array(ex["output"])
        if grid.shape != expected.shape:
            return False, "shape mismatch"
        pred = _np_solve(grid)
        if pred is None or not np.array_equal(pred, expected):
            return False, "numpy rule mismatch"
    return True, ""


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    zero_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    zero_sel[0, 0, 0, 0] = 1.0
    paint_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    paint_sel[0, PAINT, 0, 0] = 1.0
    one_const = np.ones((1, 1, 1, 1), dtype=np.float32)
    # left-tap kernel: output[j] = input[j-d] using dilated 1x3 weight [1,0,0]
    left_tap = np.zeros((1, 1, 1, 3), dtype=np.float32)
    left_tap[0, 0, 0, 0] = 1.0

    inits = [
        numpy_helper.from_array(zero_sel, name="zero_sel"),
        numpy_helper.from_array(paint_sel, name="paint_sel"),
        numpy_helper.from_array(one_const, name="one_const"),
        numpy_helper.from_array(left_tap, name="left_tap"),
    ]

    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "zero_sel"], ["zero_oh"]),
        onnx.helper.make_node("ReduceSum", ["zero_oh"], ["zero"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "zero"], ["nz"]),
    ]

    # log-doubling inclusive prefix-OR along width
    cur = "nz"
    for k, d in enumerate(SHIFTS):
        nodes += [
            onnx.helper.make_node(
                "Conv", [cur, "left_tap"], [f"sh_{k}"],
                kernel_shape=[1, 3], dilations=[1, d], pads=[0, d, 0, d],
            ),
            onnx.helper.make_node("Add", [cur, f"sh_{k}"], [f"or_raw_{k}"]),
            onnx.helper.make_node("Clip", [f"or_raw_{k}"], [f"or_{k}"], min=0.0, max=1.0),
        ]
        cur = f"or_{k}"
    # exclusive prefix-OR = shift inclusive right by 1
    nodes += [
        onnx.helper.make_node(
            "Conv", [cur, "left_tap"], ["any_left_raw"],
            kernel_shape=[1, 3], dilations=[1, 1], pads=[0, 1, 0, 1],
        ),
        onnx.helper.make_node("Clip", ["any_left_raw"], ["any_left"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one_const", "any_left"], ["no_left"]),
        onnx.helper.make_node("Mul", ["nz", "no_left"], ["leftmost"]),
        # key one-hot per row: sum over width of input * leftmost
        onnx.helper.make_node("Mul", ["input", "leftmost"], ["key_cells"]),
        onnx.helper.make_node("ReduceSum", ["key_cells"], ["key_oh"], axes=[3], keepdims=1),
        # paint5 mask
        onnx.helper.make_node("Mul", ["input", "paint_sel"], ["paint5_oh"]),
        onnx.helper.make_node("ReduceSum", ["paint5_oh"], ["paint5"], axes=[1], keepdims=1),
        # painted = paint5 * key_oh (broadcast over width)
        onnx.helper.make_node("Mul", ["paint5", "key_oh"], ["painted"]),
        # output = input - paint5_oh (remove channel5 at paint cells) + painted
        onnx.helper.make_node("Sub", ["input", "paint5_oh"], ["cleared"]),
        onnx.helper.make_node("Add", ["cleared", "painted"], ["output"]),
    ]

    graph = onnx.helper.make_graph(nodes, "rowkey_recolor", [input_info], [output_info], inits)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > int(1.44 * 1024 * 1024):
        raise RuntimeError("model file exceeds limit")
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    right, wrong, _ = ng.verify_subset(session, examples)
    trace_path = session.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} examples failed ({right} passed)")
    memory, params = ng.score_network(sanitized, trace_path)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError("cost measurement failed")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def build_task(task_path: Path, model_dir: Path) -> Result:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = Result(task=task_num, status="unsolved", examples=len(examples))
    ok, reason = detect(examples)
    if not ok:
        result.reason = reason
        return result
    model = make_model()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(model, model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        result.status = "error"
        result.reason = str(exc)
        if model_path.exists():
            model_path.unlink()
        return result
    result.status = "solved"
    result.memory = memory
    result.params = params
    result.estimated_points = points
    result.model_path = str(model_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-ids", type=int, nargs="*", default=[312])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) if args.out else ROOT / "data" / "processed" / f"wf_c6_rowkey_{stamp}"
    model_dir = out_dir / "models"
    raw_dir = ROOT / "data" / "raw" / "neurogolf-2026"

    results = []
    for tid in args.task_ids:
        tp = raw_dir / f"task{tid:03d}.json"
        if not tp.exists():
            continue
        r = build_task(tp, model_dir)
        results.append(asdict(r))
        print(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print("metrics:", out_dir / "metrics.json")


if __name__ == "__main__":
    main()
