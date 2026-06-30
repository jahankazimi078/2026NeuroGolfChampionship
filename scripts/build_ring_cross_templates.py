#!/usr/bin/env python3
"""Ring-center cross-ray ONNX templates.

Rule family (task094-style): the grid holds 5x5 square ring outlines of
color 1 on an 8 background; through each ring's center the full grid row and
column are painted with color 6, except cells whose input is 1 (ring walls
keep their color). Centers are detected with a constant 5x5 ring-perimeter
convolution (sum == 16), so the model generalizes to any ring placement.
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
RING_COLOR = 1
RAY_COLOR = 6

RING_KERNEL = np.ones((5, 5), dtype=np.float32)
RING_KERNEL[1:4, 1:4] = 0.0  # 16 perimeter cells


def predict(grid: np.ndarray) -> np.ndarray:
    height, width = grid.shape
    one = (grid == RING_COLOR).astype(int)
    padded = np.pad(one, 2)
    kernel = RING_KERNEL.astype(int)
    conv = np.zeros((height, width), dtype=int)
    for i in range(height):
        for j in range(width):
            conv[i, j] = (padded[i:i + 5, j:j + 5] * kernel).sum()
    cmask = conv == 16
    rows = cmask.any(axis=1)
    cols = cmask.any(axis=0)
    line = rows[:, None] | cols[None, :]
    out = grid.copy()
    out[line & (grid != RING_COLOR)] = RAY_COLOR
    return out


@dataclass
class RingCrossResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        if not np.array_equal(predict(i), o):
            return "output is not a ring-center cross-ray paint"
    return None


def make_ring_cross_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    onehot_ray = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_ray[0, RAY_COLOR, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(RING_KERNEL.reshape(1, 1, 5, 5), name="ring_kernel"),
        numpy_helper.from_array(onehot_ray, name="onehot_ray"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(16.0, dtype=np.float32), name="sixteen"),
        numpy_helper.from_array(np.asarray([RING_COLOR], dtype=np.int64), name="ch1_start"),
        numpy_helper.from_array(np.asarray([RING_COLOR + 1], dtype=np.int64), name="ch1_end"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="axis1"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Slice", ["input", "ch1_start", "ch1_end", "axis1"], ["x1"]),
        # Ring centers: perimeter convolution sums to exactly 16.
        onnx.helper.make_node("Conv", ["x1", "ring_kernel"], ["ringconv"], pads=[2, 2, 2, 2]),
        onnx.helper.make_node("Sub", ["ringconv", "sixteen"], ["center_d"]),
        onnx.helper.make_node("Mul", ["center_d", "center_d"], ["center_d2"]),
        onnx.helper.make_node("Sub", ["one", "center_d2"], ["center_raw"]),
        onnx.helper.make_node("Relu", ["center_raw"], ["centers"]),
        # Full row + column through each center.
        onnx.helper.make_node("ReduceMax", ["centers"], ["rowflag"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["centers"], ["colflag"], axes=[2], keepdims=1),
        onnx.helper.make_node("Add", ["rowflag", "colflag"], ["line_raw"]),
        onnx.helper.make_node("Clip", ["line_raw"], ["line"], min=0.0, max=1.0),
        # Paint ray color over everything on the lines except ring cells.
        onnx.helper.make_node("Sub", ["one", "x1"], ["not_ring"]),
        onnx.helper.make_node("Mul", ["line", "not_ring"], ["paint_raw"]),
        onnx.helper.make_node("Mul", ["paint_raw", "present"], ["paint"]),
        onnx.helper.make_node("Sub", ["one", "paint"], ["keep"]),
        onnx.helper.make_node("Mul", ["input", "keep"], ["kept"]),
        onnx.helper.make_node("Mul", ["paint", "onehot_ray"], ["ray_channels"]),
        onnx.helper.make_node("Add", ["kept", "ray_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "ring_cross", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> RingCrossResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = RingCrossResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_ring_cross_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return RingCrossResult(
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
    run_dir = args.work_dir / f"ring_cross_{timestamp}"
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
