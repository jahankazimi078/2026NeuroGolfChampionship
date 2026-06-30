#!/usr/bin/env python3
"""Midpoint-stamp ONNX templates: draw a plus at the midpoint of two markers.

Rule family: input nonzero cells are exactly two cells of one marker color at
an even row+column separation; the output adds a plus-shaped stamp of a second
color centered at their midpoint (clipped to the grid), with the markers kept
on top. The midpoint is computed exactly inside the graph from row/column
projections: relu(1 - (i - mid)^2) one-hots the midpoint row and column.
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
PLUS_OFFSETS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class MidpointStampResult:
    task: int
    status: str
    marker_color: int | None = None
    stamp_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def detect_rule(examples: list[dict]) -> tuple[int, int] | str:
    marker_color: int | None = None
    stamp_color: int | None = None
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        nz = np.argwhere(i != 0)
        if len(nz) != 2:
            return "input nonzero cells != 2"
        colors = {int(i[r, c]) for r, c in nz}
        if len(colors) != 1:
            return "markers have mixed colors"
        m = colors.pop()
        if marker_color is None:
            marker_color = m
        elif marker_color != m:
            return "marker color varies"
        (r1, c1), (r2, c2) = nz
        if (r1 + r2) % 2 or (c1 + c2) % 2:
            return "odd midpoint"
        mr, mc = (r1 + r2) // 2, (c1 + c2) // 2
        stamp_cells = [
            (mr + dr, mc + dc)
            for dr, dc in PLUS_OFFSETS
            if 0 <= mr + dr < o.shape[0] and 0 <= mc + dc < o.shape[1]
        ]
        diff = np.argwhere(i != o)
        diff_set = {tuple(cell) for cell in diff}
        expected = {cell for cell in stamp_cells if cell not in {(r1, c1), (r2, c2)}}
        if diff_set != expected:
            return "diff is not a midpoint plus"
        stamp_colors = {int(o[r, c]) for r, c in expected}
        if len(stamp_colors) != 1:
            return "stamp color not unique"
        s = stamp_colors.pop()
        if stamp_color is None:
            stamp_color = s
        elif stamp_color != s:
            return "stamp color varies"
    if marker_color is None or stamp_color is None or marker_color == stamp_color:
        return "could not infer distinct marker/stamp colors"
    return marker_color, stamp_color


def make_midpoint_stamp_model(marker_color: int, stamp_color: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    plus_kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    for dr, dc in PLUS_OFFSETS:
        plus_kernel[0, 0, dr + 1, dc + 1] = 1.0
    initializers = [
        numpy_helper.from_array(np.asarray([marker_color], dtype=np.int64), name="marker_idx"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(0.5, dtype=np.float32), name="half"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(plus_kernel, name="plus_kernel"),
    ]
    nodes = [
        onnx.helper.make_node("Gather", ["input", "marker_idx"], ["marker"], axis=1),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marker"], ["rprof"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marker"], ["cprof"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", ["rprof", "iota_r"], ["rweighted"]),
        onnx.helper.make_node("Mul", ["cprof", "iota_c"], ["cweighted"]),
        onnx.helper.make_node("ReduceSum", ["rweighted"], ["rdot"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["cweighted"], ["cdot"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["rdot", "half"], ["mid_r"]),
        onnx.helper.make_node("Mul", ["cdot", "half"], ["mid_c"]),
        onnx.helper.make_node("Sub", ["iota_r", "mid_r"], ["rdiff"]),
        onnx.helper.make_node("Sub", ["iota_c", "mid_c"], ["cdiff"]),
        onnx.helper.make_node("Mul", ["rdiff", "rdiff"], ["rsq"]),
        onnx.helper.make_node("Mul", ["cdiff", "cdiff"], ["csq"]),
        onnx.helper.make_node("Sub", ["one", "rsq"], ["rmargin"]),
        onnx.helper.make_node("Sub", ["one", "csq"], ["cmargin"]),
        onnx.helper.make_node("Relu", ["rmargin"], ["rind"]),
        onnx.helper.make_node("Relu", ["cmargin"], ["cind"]),
        onnx.helper.make_node("Mul", ["rind", "cind"], ["center"]),
        onnx.helper.make_node("Conv", ["center", "plus_kernel"], ["plus_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Mul", ["plus_raw", "present"], ["plus_grid"]),
        onnx.helper.make_node("Sub", ["one", "marker"], ["not_marker"]),
        onnx.helper.make_node("Mul", ["plus_grid", "not_marker"], ["stamp"]),
        onnx.helper.make_node("Sub", ["present", "marker"], ["present_no_marker"]),
        onnx.helper.make_node("Sub", ["present_no_marker", "stamp"], ["bg"]),
        onnx.helper.make_node("Sub", ["present", "present"], ["zero"]),
    ]
    channel_inputs = []
    for channel in range(CHANNELS):
        if channel == 0:
            channel_inputs.append("bg")
        elif channel == marker_color:
            channel_inputs.append("marker")
        elif channel == stamp_color:
            channel_inputs.append("stamp")
        else:
            channel_inputs.append("zero")
    nodes.append(onnx.helper.make_node("Concat", channel_inputs, ["output"], axis=1))
    graph = onnx.helper.make_graph(nodes, "midpoint_stamp", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> MidpointStampResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = MidpointStampResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    marker_color, stamp_color = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_midpoint_stamp_model(marker_color, stamp_color), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return MidpointStampResult(
        task=task_num,
        status="solved",
        marker_color=marker_color,
        stamp_color=stamp_color,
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
    run_dir = args.work_dir / f"midpoint_stamp_{timestamp}"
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
                f"marker={result.marker_color} stamp={result.stamp_color} "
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
