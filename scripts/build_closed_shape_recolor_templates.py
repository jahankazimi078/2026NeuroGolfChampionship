#!/usr/bin/env python3
"""Closed-shape recolor ONNX templates.

Rule family: connected shapes of one color that enclose at least one
background cell (i.e. have a hole) are recolored in full to a new color;
open shapes are unchanged. Implemented as two masked floods: (1) flood the
empty cells from the active-grid border - the empty cells NOT reached are
holes; (2) seed shape cells 8-adjacent to a hole and flood along the shape
cells (4-connected) to recolor whole components. Both floods run 30
synchronous rounds (the local maximum needed is 12).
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
ITERATIONS = 30
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class ClosedShapeResult:
    task: int
    status: str
    shape_color: int | None = None
    new_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def sync_flood(seed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    flood = np.minimum(seed, mask)
    while True:
        grown = flood.copy()
        grown[1:, :] = np.maximum(grown[1:, :], flood[:-1, :])
        grown[:-1, :] = np.maximum(grown[:-1, :], flood[1:, :])
        grown[:, 1:] = np.maximum(grown[:, 1:], flood[:, :-1])
        grown[:, :-1] = np.maximum(grown[:, :-1], flood[:, 1:])
        grown = np.minimum(grown, mask)
        if np.array_equal(grown, flood):
            return flood
        flood = grown


def predict(grid: np.ndarray, shape_color: int, new_color: int) -> np.ndarray:
    height, width = grid.shape
    empty = (grid == 0).astype(np.float32)
    seed = empty.copy()
    seed[1:-1, 1:-1] = 0.0
    outside = sync_flood(seed, empty)
    enclosed = empty * (1.0 - outside)
    padded = np.pad(enclosed, 1)
    neighbors = sum(
        padded[1 + dr : height + 1 + dr, 1 + dc : width + 1 + dc]
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
    )
    shape = (grid == shape_color).astype(np.float32)
    flooded = sync_flood(shape * np.minimum(neighbors, 1.0), shape)
    out = grid.copy()
    out[flooded == 1] = new_color
    return out


def detect_rule(examples: list[dict]) -> tuple[tuple[int, int] | None, str]:
    first_in = np.array(examples[0]["input"])
    first_out = np.array(examples[0]["output"])
    if first_in.shape != first_out.shape:
        return None, "input/output shapes differ"
    changed = first_in != first_out
    if not changed.any():
        return None, "first example has no change"
    shape_colors = set(first_in[changed].tolist())
    new_colors = set(first_out[changed].tolist())
    if len(shape_colors) != 1 or len(new_colors) != 1:
        return None, "change is not a single color swap"
    shape_color, new_color = shape_colors.pop(), new_colors.pop()
    if shape_color == 0 or new_color == 0 or shape_color == new_color:
        return None, "invalid shape/new color pair"
    for ex in examples:
        grid, expected = np.array(ex["input"]), np.array(ex["output"])
        if grid.shape != expected.shape:
            return None, "input/output shapes differ"
        if not np.array_equal(predict(grid, shape_color, new_color), expected):
            return None, "output is not a closed-shape recolor"
    return (shape_color, new_color), ""


def make_closed_shape_model(shape_color: int, new_color: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    empty_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    empty_sel[0, 0, 0, 0] = 1.0
    shape_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    shape_sel[0, shape_color, 0, 0] = 1.0
    cross = np.zeros((1, 1, 3, 3), dtype=np.float32)
    cross[0, 0, 0, 1] = cross[0, 0, 1, 0] = cross[0, 0, 1, 2] = cross[0, 0, 2, 1] = 1.0
    flood_kernel = cross.copy()
    flood_kernel[0, 0, 1, 1] = 1.0
    box = np.ones((1, 1, 3, 3), dtype=np.float32)
    delta_w = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    delta_w[shape_color, 0, 0, 0] = -1.0
    delta_w[new_color, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(empty_sel, name="W_empty"),
        numpy_helper.from_array(shape_sel, name="W_shape"),
        numpy_helper.from_array(cross, name="W_cross"),
        numpy_helper.from_array(flood_kernel, name="W_flood"),
        numpy_helper.from_array(box, name="W_box"),
        numpy_helper.from_array(delta_w, name="W_delta"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_empty"], ["empty"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Conv", ["input", "W_shape"], ["shape"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Border-empty seeds.
        onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr_cnt"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["four", "nbr_cnt"], ["bnd_raw"]),
        onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd_pos"]),
        onnx.helper.make_node("Mul", ["empty", "bnd_pos"], ["seed_raw"]),
        onnx.helper.make_node("Min", ["empty", "seed_raw"], ["out_0"]),
    ]
    previous = "out_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node(
                "Conv", [previous, "W_flood"], [f"out_raw_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            ),
            onnx.helper.make_node("Min", ["empty", f"out_raw_{idx}"], [f"out_{idx}"]),
        ]
        previous = f"out_{idx}"
    nodes += [
        # Holes and shape cells 8-adjacent to them.
        onnx.helper.make_node("Sub", ["empty", previous], ["enclosed"]),
        onnx.helper.make_node("Conv", ["enclosed", "W_box"], ["hole_nbrs"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Clip", ["hole_nbrs"], ["hole_adj"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["shape", "hole_adj"], ["mark_0"]),
    ]
    previous = "mark_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node(
                "Conv", [previous, "W_flood"], [f"mark_raw_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            ),
            onnx.helper.make_node("Min", ["shape", f"mark_raw_{idx}"], [f"mark_{idx}"]),
        ]
        previous = f"mark_{idx}"
    nodes += [
        onnx.helper.make_node("Conv", [previous, "W_delta"], ["delta"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "closed_shape_recolor", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> ClosedShapeResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = ClosedShapeResult(task=task_num, status="unsolved", examples=len(examples))
    detected, reason = detect_rule(examples)
    if detected is None:
        result.reason = reason
        return result
    shape_color, new_color = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_closed_shape_model(shape_color, new_color), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return ClosedShapeResult(
        task=task_num,
        status="solved",
        shape_color=shape_color,
        new_color=new_color,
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
    run_dir = args.work_dir / f"closed_shape_recolor_{timestamp}"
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
                f"shape={result.shape_color} new={result.new_color} "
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
