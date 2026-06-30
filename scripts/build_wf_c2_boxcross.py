#!/usr/bin/env python3
"""task094 box-cross ONNX template (cluster c2).

Rule: the grid has background color 8 and one or two hollow 5x5 boxes drawn in
color 1. Through the center of each box a full-width row and full-height column
of color 6 is painted, overwriting only background (8) cells (the 1 borders
stay). The center of a 5x5 box is the unique 8-cell that has a color-1 cell
exactly 2 cells up, down, left and right; a single 5x5 Conv detects it, and a
ReduceMax across the row / column broadcasts the cross. Fully generalizing.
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
HEIGHT = 30
WIDTH = 30
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
BG = 8
BOX = 1
CROSS = 6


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
    H, W = grid.shape
    is1 = (grid == BOX).astype(int)
    center = np.zeros((H, W), int)
    for cy in range(H):
        for cx in range(W):
            if cy - 2 >= 0 and cy + 2 < H and cx - 2 >= 0 and cx + 2 < W:
                if (is1[cy - 2, cx] and is1[cy + 2, cx]
                        and is1[cy, cx - 2] and is1[cy, cx + 2]
                        and grid[cy, cx] != BOX):
                    center[cy, cx] = 1
    rowmask = center.any(axis=1)
    colmask = center.any(axis=0)
    out = grid.copy()
    for r in range(H):
        for c in range(W):
            if grid[r, c] == BG and (rowmask[r] or colmask[c]):
                out[r, c] = CROSS
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "shapes differ"
        p = predict(i)
        if p is None or not np.array_equal(p, o):
            return "not box-cross rule"
    return None


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    sel1 = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel1[0, BOX, 0, 0] = 1.0
    sel8 = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel8[0, BG, 0, 0] = 1.0
    # Conv kernel: 1x1x5x5 picking the 4 cells at distance 2 (center stays 0).
    ker = np.zeros((1, 1, 5, 5), dtype=np.float32)
    ker[0, 0, 0, 2] = 1.0
    ker[0, 0, 4, 2] = 1.0
    ker[0, 0, 2, 0] = 1.0
    ker[0, 0, 2, 4] = 1.0
    onehot_cross = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_cross[0, CROSS, 0, 0] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, BG, 0, 0] = 1.0

    initializers = [
        numpy_helper.from_array(sel1, name="sel1"),
        numpy_helper.from_array(sel8, name="sel8"),
        numpy_helper.from_array(ker, name="ker"),
        numpy_helper.from_array(onehot_cross, name="oh_cross"),
        numpy_helper.from_array(onehot_bg, name="oh_bg"),
        numpy_helper.from_array(np.asarray(3.0, dtype=np.float32), name="three"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]

    nodes = [
        # m1 = channel-1 mask, shape (1,1,30,30)
        onnx.helper.make_node("Mul", ["input", "sel1"], ["b1"]),
        onnx.helper.make_node("ReduceSum", ["b1"], ["m1"], axes=[1], keepdims=1),
        # neighbor sum at distance 2 (pad so border cells get 0 from outside)
        onnx.helper.make_node("Conv", ["m1", "ker"], ["nbr"], pads=[2, 2, 2, 2]),
        # center: sum >= 4  -> relu(sum-3), clipped to [0,1]
        onnx.helper.make_node("Sub", ["nbr", "three"], ["c_raw"]),
        onnx.helper.make_node("Clip", ["c_raw"], ["center"], min=0.0, max=1.0),
        # rowmask (over width axis=3) and colmask (over height axis=2)
        onnx.helper.make_node("ReduceMax", ["center"], ["rowmask"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["center"], ["colmask"], axes=[2], keepdims=1),
        # cross region = rowmask OR colmask (broadcast add then clip)
        onnx.helper.make_node("Add", ["rowmask", "colmask"], ["cross_raw"]),
        onnx.helper.make_node("Clip", ["cross_raw"], ["cross_region"], min=0.0, max=1.0),
        # bg mask (channel 8)
        onnx.helper.make_node("Mul", ["input", "sel8"], ["b8"]),
        onnx.helper.make_node("ReduceSum", ["b8"], ["m8"], axes=[1], keepdims=1),
        # cells to recolor = cross_region AND bg
        onnx.helper.make_node("Mul", ["cross_region", "m8"], ["paint"]),
        # output = input - paint*onehot_bg + paint*onehot_cross
        onnx.helper.make_node("Mul", ["paint", "oh_bg"], ["rm_bg"]),
        onnx.helper.make_node("Sub", ["input", "rm_bg"], ["base"]),
        onnx.helper.make_node("Mul", ["paint", "oh_cross"], ["add_cross"]),
        onnx.helper.make_node("Add", ["base", "add_cross"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "box_cross", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError("model too big")
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    right, wrong, _ = ng.verify_subset(session, examples)
    trace_path = session.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} failed ({right} passed)")
    memory, params = ng.score_network(sanitized, trace_path)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError("cost failed")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def build_task(task_path: Path, model_dir: Path) -> Result:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = Result(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return Result(task=task_num, status="solved", examples=len(examples),
                  memory=memory, params=params, estimated_points=points,
                  model_path=str(model_path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "wf_c2_boxcross")
    parser.add_argument("--task-ids", type=int, nargs="*", default=[94])
    args = parser.parse_args()

    model_dir = args.out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    task_paths = sorted(args.data_dir.glob("task*.json"))
    wanted = {f"task{t:03d}.json" for t in args.task_ids}
    task_paths = [p for p in task_paths if p.name in wanted]

    results = []
    for tp in task_paths:
        r = build_task(tp, model_dir)
        results.append(r)
        if r.status == "solved":
            print(f"task{r.task:03d} solved mem={r.memory} params={r.params} pts={r.estimated_points:.3f}")
        else:
            print(f"task{r.task:03d} {r.status}: {r.reason}")
    (args.out_dir / "metrics.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
