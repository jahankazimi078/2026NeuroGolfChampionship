#!/usr/bin/env python3
"""Boundary-marker cross-lines ONNX templates.

Rule family: among the nonzero colors exactly one color M has ALL of its
cells on the boundary of the active grid (the marker; other colors are
noise). The output erases everything and draws, in color M, a full row for
every row r with input[r, 0] == M == input[r, W-1], and a full column for
every column c with input[0, c] == M == input[H-1, c]. The marker color and
the grid extents are detected dynamically inside the graph.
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


@dataclass
class CrossLinesResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    height, width = grid.shape
    boundary = np.zeros(grid.shape, dtype=bool)
    boundary[0, :] = boundary[-1, :] = boundary[:, 0] = boundary[:, -1] = True
    marker = None
    for color in range(1, 10):
        cells = grid == color
        if cells.any() and not (cells & ~boundary).any():
            if marker is not None:
                return None  # ambiguous marker
            marker = color
    if marker is None:
        return None
    out = np.zeros_like(grid)
    for r in range(height):
        if grid[r, 0] == marker and grid[r, width - 1] == marker:
            out[r, :] = marker
    for c in range(width):
        if grid[0, c] == marker and grid[height - 1, c] == marker:
            out[:, c] = marker
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        grid, expected = np.array(ex["input"]), np.array(ex["output"])
        if grid.shape != expected.shape:
            return "input/output shapes differ"
        pred = predict(grid)
        if pred is None:
            return "no unique boundary-only marker color"
        if not np.array_equal(pred, expected):
            return "output is not marker cross lines"
    return None


def make_cross_lines_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    cross = np.zeros((1, 1, 3, 3), dtype=np.float32)
    cross[0, 0, 0, 1] = cross[0, 0, 1, 0] = cross[0, 0, 1, 2] = cross[0, 0, 2, 1] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(cross, name="W_cross"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="sl_zero"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="sl_one"),
        numpy_helper.from_array(np.asarray([2], dtype=np.int64), name="ax_h"),
        numpy_helper.from_array(np.asarray([3], dtype=np.int64), name="ax_w"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["colored"]),
        # Grid extents.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        # Boundary of the active grid: present cells with a missing 4-neighbor.
        onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr_cnt"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["four", "nbr_cnt"], ["bnd_raw"]),
        onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd_pos"]),
        onnx.helper.make_node("Min", ["present", "bnd_pos"], ["boundary"]),
        onnx.helper.make_node("Sub", ["present", "boundary"], ["interior"]),
        # Marker flag per channel: has cells but none in the interior.
        onnx.helper.make_node("Mul", ["colored", "interior"], ["interior_cells"]),
        onnx.helper.make_node("ReduceSum", ["interior_cells"], ["int_cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["int_cnt"], ["has_interior"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["colored"], ["chan_cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["chan_cnt"], ["has_cells"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "has_interior"], ["no_interior"]),
        onnx.helper.make_node("Mul", ["has_cells", "no_interior"], ["marker_flag"]),
        # Edge value vectors (grid is anchored at row 0 / col 0).
        onnx.helper.make_node("Slice", ["colored", "sl_zero", "sl_one", "ax_w"], ["left_vals"]),
        onnx.helper.make_node("Slice", ["colored", "sl_zero", "sl_one", "ax_h"], ["top_vals"]),
        onnx.helper.make_node("Sub", ["grid_w", "one"], ["w_m1"]),
        onnx.helper.make_node("Sub", ["grid_h", "one"], ["h_m1"]),
        onnx.helper.make_node("Sub", ["iota_c", "w_m1"], ["rc_diff"]),
        onnx.helper.make_node("Mul", ["rc_diff", "rc_diff"], ["rc_diff2"]),
        onnx.helper.make_node("Sub", ["one", "rc_diff2"], ["rc_hot_raw"]),
        onnx.helper.make_node("Relu", ["rc_hot_raw"], ["rc_hot"]),
        onnx.helper.make_node("Mul", ["colored", "rc_hot"], ["right_sel"]),
        onnx.helper.make_node("ReduceSum", ["right_sel"], ["right_vals"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["iota_r", "h_m1"], ["br_diff"]),
        onnx.helper.make_node("Mul", ["br_diff", "br_diff"], ["br_diff2"]),
        onnx.helper.make_node("Sub", ["one", "br_diff2"], ["br_hot_raw"]),
        onnx.helper.make_node("Relu", ["br_hot_raw"], ["br_hot"]),
        onnx.helper.make_node("Mul", ["colored", "br_hot"], ["bottom_sel"]),
        onnx.helper.make_node("ReduceSum", ["bottom_sel"], ["bottom_vals"], axes=[2], keepdims=1),
        # Rows / columns with the marker at both ends, gated by the marker flag.
        onnx.helper.make_node("Mul", ["left_vals", "right_vals"], ["row_both"]),
        onnx.helper.make_node("Mul", ["row_both", "marker_flag"], ["row_line"]),
        onnx.helper.make_node("Mul", ["row_line", "present"], ["row_grid"]),
        onnx.helper.make_node("Mul", ["top_vals", "bottom_vals"], ["col_both"]),
        onnx.helper.make_node("Mul", ["col_both", "marker_flag"], ["col_line"]),
        onnx.helper.make_node("Mul", ["col_line", "present"], ["col_grid"]),
        onnx.helper.make_node("Max", ["row_grid", "col_grid"], ["fg"]),
        # Explicit background channel: present cells not covered by any line.
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "boundary_marker_cross_lines", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> CrossLinesResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = CrossLinesResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_cross_lines_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return CrossLinesResult(
        task=task_num,
        status="solved",
        examples=len(examples),
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"boundary_marker_cross_lines_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"mem={result.memory} params={result.params} est_points={result.estimated_points:.3f}",
                flush=True,
            )
        else:
            print(f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} {result.status}: {result.reason}", flush=True)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")
    solved = [result for result in results if result.status == "solved"]
    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "tasks_considered": len(results),
        "tasks_solved": len(solved),
        "estimated_points": sum(result.estimated_points or 0.0 for result in solved),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
