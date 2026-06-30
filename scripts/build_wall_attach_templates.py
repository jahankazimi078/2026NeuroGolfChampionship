#!/usr/bin/env python3
"""Wall-attach ONNX templates: stray dots teleport next to their color's wall.

Rule family: the input has one full-length wall (row or column) per wall
color plus scattered single-cell dots. Each dot of a wall color moves to the
cell adjacent to that wall (same row for vertical walls, same column for
horizontal ones, on the dot's side). Dots whose color has no wall disappear.
Everything is computed per color channel inside the graph: wall positions via
column/row sums equal to the dynamic grid extent, placements via exact
one-hot arithmetic.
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
class WallAttachResult:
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
    pred = np.zeros_like(grid)
    walls: dict[int, tuple[str, int]] = {}
    for c in range(W):
        col = grid[:, c]
        if col[0] != 0 and np.all(col == col[0]):
            if int(col[0]) in walls:
                return None
            walls[int(col[0])] = ("v", c)
    for r in range(H):
        row = grid[r, :]
        if row[0] != 0 and np.all(row == row[0]):
            if int(row[0]) in walls:
                return None
            walls[int(row[0])] = ("h", r)
    for color, (kind, pos) in walls.items():
        if kind == "v":
            pred[:, pos] = color
        else:
            pred[pos, :] = color
    for r, c in np.argwhere(grid != 0):
        color = int(grid[r, c])
        wall = walls.get(color)
        if wall is None:
            continue
        kind, pos = wall
        if kind == "v" and c != pos:
            pred[r, pos - 1 if c < pos else pos + 1] = color
        elif kind == "h" and r != pos:
            pred[pos - 1 if r < pos else pos + 1, c] = color
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "a color has multiple full walls"
        if not np.array_equal(pred, o):
            return "output is not a wall-attach move"
    return None


def axis_attach_nodes(prefix: str, axis: int) -> tuple[list[onnx.NodeProto], str]:
    """Wall + placement logic for one wall orientation.

    axis=2: vertical walls (full columns, sums over rows, placement along cols).
    axis=3: horizontal walls (full rows, sums over cols, placement along rows).
    """
    other = 5 - axis
    iota = "iota_c" if axis == 2 else "iota_r"
    extent = "grid_h" if axis == 2 else "grid_w"
    nodes = [
        # Wall mask: positions where the color fills the whole grid extent.
        onnx.helper.make_node("ReduceSum", ["colored"], [f"{prefix}_sum"], axes=[axis], keepdims=1),
        onnx.helper.make_node("Cast", [f"{prefix}_sum"], [f"{prefix}_sum_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Equal", [f"{prefix}_sum_i", f"{extent}_i"], [f"{prefix}_wall_bool"]),
        onnx.helper.make_node("Cast", [f"{prefix}_wall_bool"], [f"{prefix}_wall"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Mul", [f"{prefix}_wall", iota], [f"{prefix}_pos_w"]),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_pos_w"], [f"{prefix}_wc"], axes=[other], keepdims=1),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_wall"], [f"{prefix}_has"], axes=[other], keepdims=1),
        # Dots strictly before / after the wall along the placement axis.
        onnx.helper.make_node("Sub", [f"{prefix}_wc", iota], [f"{prefix}_before_raw"]),
        onnx.helper.make_node("Clip", [f"{prefix}_before_raw"], [f"{prefix}_before"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", [iota, f"{prefix}_wc"], [f"{prefix}_after_raw"]),
        onnx.helper.make_node("Clip", [f"{prefix}_after_raw"], [f"{prefix}_after"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["dots", f"{prefix}_before"], [f"{prefix}_dots_b"]),
        onnx.helper.make_node("Mul", ["dots", f"{prefix}_after"], [f"{prefix}_dots_a"]),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_dots_b"], [f"{prefix}_prof_b_raw"], axes=[other], keepdims=1),
        onnx.helper.make_node("Clip", [f"{prefix}_prof_b_raw"], [f"{prefix}_prof_b"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_dots_a"], [f"{prefix}_prof_a_raw"], axes=[other], keepdims=1),
        onnx.helper.make_node("Clip", [f"{prefix}_prof_a_raw"], [f"{prefix}_prof_a"], min=0.0, max=1.0),
        # One-hot target positions wc-1 and wc+1 along the placement axis.
        onnx.helper.make_node("Sub", [iota, f"{prefix}_wc"], [f"{prefix}_off"]),
        onnx.helper.make_node("Add", [f"{prefix}_off", "one"], [f"{prefix}_off_b"]),
        onnx.helper.make_node("Mul", [f"{prefix}_off_b", f"{prefix}_off_b"], [f"{prefix}_sq_b"]),
        onnx.helper.make_node("Sub", ["one", f"{prefix}_sq_b"], [f"{prefix}_hot_b_raw"]),
        onnx.helper.make_node("Relu", [f"{prefix}_hot_b_raw"], [f"{prefix}_hot_b"]),
        onnx.helper.make_node("Sub", [f"{prefix}_off", "one"], [f"{prefix}_off_a"]),
        onnx.helper.make_node("Mul", [f"{prefix}_off_a", f"{prefix}_off_a"], [f"{prefix}_sq_a"]),
        onnx.helper.make_node("Sub", ["one", f"{prefix}_sq_a"], [f"{prefix}_hot_a_raw"]),
        onnx.helper.make_node("Relu", [f"{prefix}_hot_a_raw"], [f"{prefix}_hot_a"]),
        # Placements, gated on the wall existing for this channel.
        onnx.helper.make_node("Mul", [f"{prefix}_prof_b", f"{prefix}_hot_b"], [f"{prefix}_place_b"]),
        onnx.helper.make_node("Mul", [f"{prefix}_prof_a", f"{prefix}_hot_a"], [f"{prefix}_place_a"]),
        onnx.helper.make_node("Add", [f"{prefix}_place_b", f"{prefix}_place_a"], [f"{prefix}_place_raw"]),
        onnx.helper.make_node("Mul", [f"{prefix}_place_raw", f"{prefix}_has"], [f"{prefix}_place"]),
    ]
    return nodes, f"{prefix}_place"


def make_wall_attach_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["colored"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Dynamic grid extents as int64 scalars for the wall equality test.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("Cast", ["grid_h"], ["grid_h_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        onnx.helper.make_node("Cast", ["grid_w"], ["grid_w_i"], to=onnx.TensorProto.INT64),
    ]
    vert_nodes, vert_place = axis_attach_nodes("v", axis=2)
    horiz_nodes, horiz_place = axis_attach_nodes("h", axis=3)
    # Wall masks must exist before dot extraction; emit wall detection first.
    wall_detect = vert_nodes[:7] + horiz_nodes[:7]
    nodes += wall_detect + [
        # Cells covered by any wall of this color.
        onnx.helper.make_node("Add", ["v_wall", "h_wall"], ["wall_span_raw"]),
        onnx.helper.make_node("Clip", ["wall_span_raw"], ["wall_span"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["colored", "wall_span"], ["on_wall"]),
        onnx.helper.make_node("Sub", ["colored", "on_wall"], ["dots"]),
    ]
    nodes += vert_nodes[7:] + horiz_nodes[7:]
    nodes += [
        # Walls repainted across the active grid plus the moved dots.
        onnx.helper.make_node("Mul", ["wall_span", "present"], ["wall_grid"]),
        onnx.helper.make_node("Add", [vert_place, horiz_place], ["place_all"]),
        onnx.helper.make_node("Mul", ["place_all", "present"], ["place_grid"]),
        onnx.helper.make_node("Add", ["wall_grid", "place_grid"], ["fg_raw"]),
        onnx.helper.make_node("Clip", ["fg_raw"], ["fg"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "wall_attach", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> WallAttachResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = WallAttachResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_wall_attach_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return WallAttachResult(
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
    run_dir = args.work_dir / f"wall_attach_{timestamp}"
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
