#!/usr/bin/env python3
"""Partition extreme-cell-fill ONNX templates.

Rule family: lines of one color partition the grid into rectangular cells.
All empty cells whose rectangular cell area is the global maximum get one
fill color, all cells in the global-minimum-area cells get another, the rest
are unchanged. Per-cell width/height are the empty-run lengths between line
barriers (grid edges count as barriers) computed with log-step (1,2,4,8,16)
shift-Conv running maxima; area = w*h is exact in fp32 and compared against
ReduceMax/ReduceMin via relu(1-(area-extreme)^2) one-hots.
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
SHIFT_STEPS = (1, 2, 4, 8, 16)
BIG = 100000.0
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class ExtremeCellResult:
    task: int
    status: str
    line_color: int | None = None
    max_color: int | None = None
    min_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def run_lengths(blocker30: np.ndarray, axis: int) -> np.ndarray:
    """Per-cell run length between blockers along axis (log-step semantics)."""
    work = blocker30.T if axis == 0 else blocker30
    idx = np.arange(30, dtype=np.float32)
    fwd = (idx + 1)[None, :] * work
    bwd = (30 - idx)[None, :] * work
    left = fwd.copy()
    right = bwd.copy()
    for step in SHIFT_STEPS:
        shifted = np.zeros_like(left)
        shifted[:, step:] = left[:, :-step]
        left = np.maximum(left, shifted)
        shifted = np.zeros_like(right)
        shifted[:, :-step] = right[:, step:]
        right = np.maximum(right, shifted)
    length = 30 - left - right
    return length.T if axis == 0 else length


def cell_areas(grid: np.ndarray, line_color: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = grid.shape
    empty = grid == 0
    blocker30 = np.ones((30, 30), dtype=np.float32)
    blocker30[:height, :width] = grid == line_color
    w = run_lengths(blocker30, 1)[:height, :width]
    h = run_lengths(blocker30, 0)[:height, :width]
    return empty, w * h


def predict(grid: np.ndarray, line_color: int, max_color: int, min_color: int) -> np.ndarray | None:
    empty, area = cell_areas(grid, line_color)
    if not empty.any():
        return None
    vals = area[empty]
    biggest, smallest = vals.max(), vals.min()
    if biggest == smallest:
        return None
    out = grid.copy()
    out[empty & (area == biggest)] = max_color
    out[empty & (area == smallest)] = min_color
    return out


def detect_rule(examples: list[dict]) -> tuple[tuple[int, int, int] | None, str]:
    input_colors = sorted({v for ex in examples for row in ex["input"] for v in row} - {0})
    for line_color in input_colors:
        max_vals: set[int] = set()
        min_vals: set[int] = set()
        usable = True
        for ex in examples:
            grid, expected = np.array(ex["input"]), np.array(ex["output"])
            if grid.shape != expected.shape:
                return None, "input/output shapes differ"
            empty, area = cell_areas(grid, line_color)
            if not empty.any():
                usable = False
                break
            vals = area[empty]
            biggest, smallest = vals.max(), vals.min()
            if biggest == smallest:
                usable = False
                break
            max_vals |= set(expected[empty & (area == biggest)].tolist())
            min_vals |= set(expected[empty & (area == smallest)].tolist())
        if not usable or len(max_vals) != 1 or len(min_vals) != 1:
            continue
        max_color, min_color = max_vals.pop(), min_vals.pop()
        if 0 in (max_color, min_color) or max_color == min_color:
            continue
        ok = True
        for ex in examples:
            grid, expected = np.array(ex["input"]), np.array(ex["output"])
            pred = predict(grid, line_color, max_color, min_color)
            if pred is None or not np.array_equal(pred, expected):
                ok = False
                break
        if ok:
            return (line_color, max_color, min_color), ""
    return None, "no line/extreme color assignment matches"


def shift_conv(src: str, dst: str, axis: int, step: int, forward: bool) -> tuple[onnx.NodeProto, onnx.TensorProto]:
    """Conv that shifts a (1,1,30,30) map by `step` cells along `axis`."""
    if axis == 3:
        kshape = [1, step + 1]
        pads = [0, step, 0, 0] if forward else [0, 0, 0, step]
    else:
        kshape = [step + 1, 1]
        pads = [step, 0, 0, 0] if forward else [0, 0, step, 0]
    kernel = np.zeros((1, 1, *kshape), dtype=np.float32)
    if forward:
        kernel[0, 0, 0, 0] = 1.0
    else:
        kernel[0, 0, -1, -1] = 1.0
    weight = numpy_helper.from_array(kernel, name=f"W_{dst}")
    node = onnx.helper.make_node("Conv", [src, f"W_{dst}"], [dst], kernel_shape=kshape, pads=pads)
    return node, weight


def prefix_max_nodes(prefix: str, src: str, axis: int, forward: bool) -> tuple[list, list, str]:
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    current = src
    for step in SHIFT_STEPS:
        shifted = f"{prefix}_s{step}"
        node, weight = shift_conv(current, shifted, axis, step, forward)
        nodes.append(node)
        initializers.append(weight)
        merged = f"{prefix}_m{step}"
        nodes.append(onnx.helper.make_node("Max", [current, shifted], [merged]))
        current = merged
    return nodes, initializers, current


def run_length_nodes(prefix: str, blocker: str, axis: int) -> tuple[list, list, str]:
    iota_name = "iota_c" if axis == 3 else "iota_r"
    nodes = [
        onnx.helper.make_node("Mul", [blocker, f"{iota_name}_p1"], [f"{prefix}_fwd"]),
        onnx.helper.make_node("Mul", [blocker, f"{iota_name}_rev"], [f"{prefix}_bwd"]),
    ]
    initializers: list[onnx.TensorProto] = []
    fnodes, finit, fname = prefix_max_nodes(f"{prefix}_L", f"{prefix}_fwd", axis, True)
    bnodes, binit, bname = prefix_max_nodes(f"{prefix}_R", f"{prefix}_bwd", axis, False)
    nodes += fnodes + bnodes
    initializers += finit + binit
    nodes += [
        onnx.helper.make_node("Sub", ["thirty", fname], [f"{prefix}_partial"]),
        onnx.helper.make_node("Sub", [f"{prefix}_partial", bname], [f"{prefix}_len"]),
    ]
    return nodes, initializers, f"{prefix}_len"


def make_extreme_cell_model(line_color: int, max_color: int, min_color: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    empty_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    empty_sel[0, 0, 0, 0] = 1.0
    line_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    line_sel[0, line_color, 0, 0] = 1.0
    # delta applied to [is_max, is_min]: ch max: +is_max; ch min: +is_min;
    # ch 0: -(is_max + is_min).
    delta_w = np.zeros((CHANNELS, 2, 1, 1), dtype=np.float32)
    delta_w[max_color, 0, 0, 0] = 1.0
    delta_w[min_color, 1, 0, 0] = 1.0
    delta_w[0, 0, 0, 0] = -1.0
    delta_w[0, 1, 0, 0] = -1.0
    iota = np.arange(30, dtype=np.float32)
    initializers = [
        numpy_helper.from_array(empty_sel, name="W_empty"),
        numpy_helper.from_array(line_sel, name="W_line"),
        numpy_helper.from_array(delta_w, name="W_delta"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(30.0, dtype=np.float32), name="thirty"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
        numpy_helper.from_array((iota + 1).reshape(1, 1, 1, WIDTH), name="iota_c_p1"),
        numpy_helper.from_array((30 - iota).reshape(1, 1, 1, WIDTH), name="iota_c_rev"),
        numpy_helper.from_array((iota + 1).reshape(1, 1, HEIGHT, 1), name="iota_r_p1"),
        numpy_helper.from_array((30 - iota).reshape(1, 1, HEIGHT, 1), name="iota_r_rev"),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_empty"], ["empty"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Conv", ["input", "W_line"], ["line"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Barriers: line cells plus padding outside the active grid.
        onnx.helper.make_node("Sub", ["one", "present"], ["absent"]),
        onnx.helper.make_node("Add", ["line", "absent"], ["blocker_raw"]),
        onnx.helper.make_node("Clip", ["blocker_raw"], ["blocker"], min=0.0, max=1.0),
    ]
    wnodes, winit, w_name = run_length_nodes("w", "blocker", 3)
    hnodes, hinit, h_name = run_length_nodes("h", "blocker", 2)
    nodes += wnodes + hnodes
    initializers += winit + hinit
    nodes += [
        onnx.helper.make_node("Mul", [w_name, h_name], ["area"]),
        onnx.helper.make_node("Mul", ["area", "empty"], ["area_e"]),
        # Global extremes over empty cells.
        onnx.helper.make_node("ReduceMax", ["area_e"], ["area_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "empty"], ["not_empty"]),
        onnx.helper.make_node("Mul", ["not_empty", "big"], ["pad_big"]),
        onnx.helper.make_node("Add", ["area_e", "pad_big"], ["area_masked"]),
        onnx.helper.make_node("ReduceMin", ["area_masked"], ["area_min"], keepdims=1),
        # One-hot membership of the extreme areas.
        onnx.helper.make_node("Sub", ["area_e", "area_max"], ["dmax"]),
        onnx.helper.make_node("Mul", ["dmax", "dmax"], ["dmax2"]),
        onnx.helper.make_node("Sub", ["one", "dmax2"], ["is_max_raw"]),
        onnx.helper.make_node("Relu", ["is_max_raw"], ["is_max_pos"]),
        onnx.helper.make_node("Mul", ["is_max_pos", "empty"], ["is_max"]),
        onnx.helper.make_node("Sub", ["area_masked", "area_min"], ["dmin"]),
        onnx.helper.make_node("Mul", ["dmin", "dmin"], ["dmin2"]),
        onnx.helper.make_node("Sub", ["one", "dmin2"], ["is_min_raw"]),
        onnx.helper.make_node("Relu", ["is_min_raw"], ["is_min_pos"]),
        onnx.helper.make_node("Mul", ["is_min_pos", "empty"], ["is_min"]),
        onnx.helper.make_node("Concat", ["is_max", "is_min"], ["fills"], axis=1),
        onnx.helper.make_node("Conv", ["fills", "W_delta"], ["delta"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "partition_extreme_cell_fill", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> ExtremeCellResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = ExtremeCellResult(task=task_num, status="unsolved", examples=len(examples))
    detected, reason = detect_rule(examples)
    if detected is None:
        result.reason = reason
        return result
    line_color, max_color, min_color = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_extreme_cell_model(line_color, max_color, min_color), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return ExtremeCellResult(
        task=task_num,
        status="solved",
        line_color=line_color,
        max_color=max_color,
        min_color=min_color,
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
    run_dir = args.work_dir / f"partition_extreme_cell_fill_{timestamp}"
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
                f"line={result.line_color} max={result.max_color} min={result.min_color} "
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
