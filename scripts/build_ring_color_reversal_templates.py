#!/usr/bin/env python3
"""Ring-color-reversal ONNX templates: concentric rectangular rings reversed.

Rule family: the grid is fully tiled by concentric rectangular rings of
solid colors. The output reverses the ring color order: ring
k = min(i, j, H-1-i, W-1-j) takes the color of ring n-1-k, where
n = ceil(min(H, W) / 2). Equivalently out(i, j) = input[t, t] with
t = n - 1 - k. Everything (H, W, n, ring colors) is computed dynamically
inside the graph via the diagonal color vector and a per-cell one-hot over t.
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
DIAG = 15  # t = n-1-k is always in [0, 14] since min(H, W) <= 30
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class RingReversalResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray:
    height, width = grid.shape
    rings = (min(height, width) + 1) // 2
    out = np.zeros_like(grid)
    for i in range(height):
        for j in range(width):
            k = min(i, j, height - 1 - i, width - 1 - j)
            t = rings - 1 - k
            out[i, j] = grid[t, t]
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        grid, expected = np.array(ex["input"]), np.array(ex["output"])
        if grid.shape != expected.shape:
            return "input/output shapes differ"
        if not np.array_equal(predict(grid), expected):
            return "output is not a reversed ring tiling"
    return None


def make_ring_reversal_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = [
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(DIAG, dtype=np.float32).reshape(1, 1, 1, DIAG), name="iota_t"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(2, dtype=np.int64), name="two_i"),
        numpy_helper.from_array(np.eye(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, WIDTH), name="eye"),
        numpy_helper.from_array(np.asarray([1, 1, HEIGHT * WIDTH, 1], dtype=np.int64), name="shape_flat"),
        numpy_helper.from_array(np.asarray([1, CHANNELS, HEIGHT, WIDTH], dtype=np.int64), name="shape_grid"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="sl_start"),
        numpy_helper.from_array(np.asarray([DIAG], dtype=np.int64), name="sl_end"),
        numpy_helper.from_array(np.asarray([2], dtype=np.int64), name="sl_axis"),
    ]
    nodes = [
        # Grid extents from the present mask.
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        # n = (min(H, W) + 1) // 2 via int64 division.
        onnx.helper.make_node("Min", ["grid_h", "grid_w"], ["min_hw"]),
        onnx.helper.make_node("Add", ["min_hw", "one"], ["min_hw1"]),
        onnx.helper.make_node("Cast", ["min_hw1"], ["min_hw1_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Div", ["min_hw1_i", "two_i"], ["n_rings_i"]),
        onnx.helper.make_node("Cast", ["n_rings_i"], ["n_rings"], to=onnx.TensorProto.FLOAT),
        # k(i, j) = min(i, j, H-1-i, W-1-j).
        onnx.helper.make_node("Sub", ["grid_h", "one"], ["h_m1"]),
        onnx.helper.make_node("Sub", ["grid_w", "one"], ["w_m1"]),
        onnx.helper.make_node("Sub", ["h_m1", "iota_r"], ["rev_r"]),
        onnx.helper.make_node("Sub", ["w_m1", "iota_c"], ["rev_c"]),
        onnx.helper.make_node("Min", ["iota_r", "rev_r"], ["k_row"]),
        onnx.helper.make_node("Min", ["iota_c", "rev_c"], ["k_col"]),
        onnx.helper.make_node("Min", ["k_row", "k_col"], ["k_grid"]),
        # t = n - 1 - k per cell, flattened to (1, 1, 900, 1).
        onnx.helper.make_node("Sub", ["n_rings", "one"], ["n_m1"]),
        onnx.helper.make_node("Sub", ["n_m1", "k_grid"], ["t_grid"]),
        onnx.helper.make_node("Reshape", ["t_grid", "shape_flat"], ["t_flat"]),
        # One-hot of t over 0..14: relu(1 - (t - i)^2).
        onnx.helper.make_node("Sub", ["t_flat", "iota_t"], ["t_diff"]),
        onnx.helper.make_node("Mul", ["t_diff", "t_diff"], ["t_diff2"]),
        onnx.helper.make_node("Sub", ["one", "t_diff2"], ["t_hot_raw"]),
        onnx.helper.make_node("Relu", ["t_hot_raw"], ["t_hot"]),
        # Diagonal color vector d_c[t'] = input[c, t', t'] (first 15 entries).
        onnx.helper.make_node("Mul", ["input", "eye"], ["diag_grid"]),
        onnx.helper.make_node("ReduceSum", ["diag_grid"], ["diag_vec"], axes=[3], keepdims=1),
        onnx.helper.make_node("Slice", ["diag_vec", "sl_start", "sl_end", "sl_axis"], ["diag_vec15"]),
        # out_c = onehot @ d_c, reshaped back to the grid and masked by present.
        onnx.helper.make_node("MatMul", ["t_hot", "diag_vec15"], ["picked_flat"]),
        onnx.helper.make_node("Reshape", ["picked_flat", "shape_grid"], ["picked_grid"]),
        onnx.helper.make_node("Mul", ["picked_grid", "present"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "ring_color_reversal", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> RingReversalResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = RingReversalResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_ring_reversal_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return RingReversalResult(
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
    run_dir = args.work_dir / f"ring_color_reversal_{timestamp}"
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
