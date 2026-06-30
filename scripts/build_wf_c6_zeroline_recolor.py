#!/usr/bin/env python3
"""All-zero row/column recolor ONNX template (task 303 family).

Rule: any full row or full column of the active grid that is entirely colour 0
is recoloured to colour 2; every other cell is unchanged. A line counts only if
it has at least one active (non-padding) cell and contains no non-zero colour.

In-graph implementation (opset 10):
- present = ReduceSum(input, axis=1) marks active cells (padding sums to 0).
- zero    = channel 0 marks colour-0 active cells.
- nonzero_count along a row = ReduceSum(present-zero) over the width axis; a row
  is an all-zero line iff that count == 0 while its active count >= 1. The same
  for columns along the height axis. Realised with int64 Equal (==0) ANDed with a
  >=1 active test, then broadcast back to a full-row / full-col mask.
- target = (row_line OR col_line) AND present; output = input with channel-0
  cleared on target cells and channel-2 set there.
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
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
TARGET = 2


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


def _np_solve(inp: np.ndarray) -> np.ndarray:
    out = inp.copy()
    rowzero = (inp == 0).all(axis=1)
    colzero = (inp == 0).all(axis=0)
    out[rowzero, :] = TARGET
    out[:, colzero] = TARGET
    return out


def detect(examples: list[dict]) -> tuple[bool, str]:
    for ex in examples:
        grid, expected = np.array(ex["input"]), np.array(ex["output"])
        if grid.shape != expected.shape:
            return False, "shape mismatch"
        if not np.array_equal(_np_solve(grid), expected):
            return False, "numpy rule mismatch"
    return True, ""


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    zero_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    zero_sel[0, 0, 0, 0] = 1.0
    target_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    target_sel[0, TARGET, 0, 0] = 1.0
    one_const = np.ones((1, 1, 1, 1), dtype=np.float32)

    inits = [
        numpy_helper.from_array(zero_sel, name="zero_sel"),
        numpy_helper.from_array(target_sel, name="target_sel"),
        numpy_helper.from_array(one_const, name="one_const"),
    ]

    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "zero_sel"], ["zero_oh"]),
        onnx.helper.make_node("ReduceSum", ["zero_oh"], ["zero"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "zero"], ["nonzero"]),
        # ----- row lines: reduce over width (axis 3) -----
        onnx.helper.make_node("ReduceSum", ["nonzero"], ["nz_row"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["act_row"], axes=[3], keepdims=1),
        # nz_row == 0
        onnx.helper.make_node("Cast", ["nz_row"], ["nz_row_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["nz_row_i"], ["nz_row_f"], to=onnx.TensorProto.FLOAT),
        # all-zero row mask = (nz_row==0) -> 1 - clip(nz_row,0,1)
        onnx.helper.make_node("Clip", ["nz_row_f"], ["nz_row_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one_const", "nz_row_c"], ["row_nozero"]),
        # active row mask = clip(act_row,0,1)
        onnx.helper.make_node("Clip", ["act_row"], ["row_active"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_nozero", "row_active"], ["row_line"]),
        # ----- col lines: reduce over height (axis 2) -----
        onnx.helper.make_node("ReduceSum", ["nonzero"], ["nz_col"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["act_col"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["nz_col"], ["nz_col_c"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one_const", "nz_col_c"], ["col_nozero"]),
        onnx.helper.make_node("Clip", ["act_col"], ["col_active"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["col_nozero", "col_active"], ["col_line"]),
        # target = clip(row_line + col_line, 0,1) broadcast, then * present
        onnx.helper.make_node("Add", ["row_line", "col_line"], ["line_sum"]),
        onnx.helper.make_node("Clip", ["line_sum"], ["line_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["line_any", "present"], ["target"]),
        # delta: remove from channel 0, add to channel TARGET on target cells.
        # only color-0 cells become target (a line cell that is color0). For a line,
        # all active cells are color 0, so removing channel0 and adding channel2 works.
        onnx.helper.make_node("Mul", ["target", "zero_sel"], ["rm0"]),
        onnx.helper.make_node("Mul", ["target", "target_sel"], ["add2"]),
        onnx.helper.make_node("Sub", ["input", "rm0"], ["tmp"]),
        onnx.helper.make_node("Add", ["tmp", "add2"], ["output"]),
    ]

    graph = onnx.helper.make_graph(nodes, "zeroline_recolor", [input_info], [output_info], inits)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError(f"model file exceeds limit: {model_path.stat().st_size} bytes")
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
    parser.add_argument("--task-ids", type=int, nargs="*", default=[303])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) if args.out else ROOT / "data" / "processed" / f"wf_c6_zeroline_{stamp}"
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
