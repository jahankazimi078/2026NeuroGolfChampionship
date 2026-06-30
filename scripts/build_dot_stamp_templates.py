#!/usr/bin/env python3
"""Fixed-position 3x3 stamp ONNX templates.

Rule family (task075-style): the grid is always 9x13 with a 3x3 stamp at
rows 0-2 / cols 0-2 and a separator column of 5s at col 3; every 1-dot right
of the separator is replaced by the stamp centered on it, clipped at the grid
edges and at the separator (writes only to cols >= 4). The stamp colors are
read dynamically from the fixed stamp region, so the model generalizes to any
stamp content and dot placement.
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
GRID_H = 9
GRID_W = 13
SEP_COL = 3
SEP_COLOR = 5
DOT_COLOR = 1


@dataclass
class DotStampResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    if grid.shape != (GRID_H, GRID_W):
        return None
    if not (grid[:, SEP_COL] == SEP_COLOR).all():
        return None
    stamp = grid[0:3, 0:3]
    out = grid.copy()
    writes: dict[tuple[int, int], int] = {}
    dots = [(r, c) for r, c in np.argwhere(grid == DOT_COLOR) if c >= SEP_COL + 1]
    for r, c in dots:
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                rr, cc = r + du, c + dv
                if 0 <= rr < GRID_H and SEP_COL + 1 <= cc < GRID_W:
                    value = int(stamp[du + 1, dv + 1])
                    if writes.get((rr, cc), value) != value:
                        return None  # overlapping stamps disagree
                    writes[(rr, cc)] = value
                    out[rr, cc] = value
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a 9x13 stamp/separator instance"
        if not np.array_equal(pred, o):
            return "output is not a stamp-at-dots paint"
    return None


def make_dot_stamp_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    # Offset kernel: channel k = 3u + v reads the dot mask shifted so that the
    # stamp cell (u, v) lands at dot + (u-1, v-1).
    kernel = np.zeros((9, 1, 3, 3), dtype=np.float32)
    for u in range(3):
        for v in range(3):
            kernel[3 * u + v, 0, 2 - u, 2 - v] = 1.0
    col_mask = np.zeros((1, 1, 1, WIDTH), dtype=np.float32)
    col_mask[0, 0, 0, SEP_COL + 1:] = 1.0
    initializers = [
        numpy_helper.from_array(kernel, name="offset_kernel"),
        numpy_helper.from_array(col_mask, name="col_mask"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray([DOT_COLOR], dtype=np.int64), name="ch1_start"),
        numpy_helper.from_array(np.asarray([DOT_COLOR + 1], dtype=np.int64), name="ch1_end"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="axis1"),
        numpy_helper.from_array(np.asarray([0, 0], dtype=np.int64), name="patch_starts"),
        numpy_helper.from_array(np.asarray([3, 3], dtype=np.int64), name="patch_ends"),
        numpy_helper.from_array(np.asarray([2, 3], dtype=np.int64), name="axes_hw"),
        numpy_helper.from_array(np.asarray([1, CHANNELS, 9], dtype=np.int64), name="shape_c"),
        numpy_helper.from_array(np.asarray([1, 9, HEIGHT * WIDTH], dtype=np.int64), name="shape_s"),
        numpy_helper.from_array(np.asarray([1, CHANNELS, HEIGHT, WIDTH], dtype=np.int64), name="shape_out"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Stamp colors from the fixed 3x3 region as a (1, 10, 9) matrix.
        onnx.helper.make_node("Slice", ["input", "patch_starts", "patch_ends", "axes_hw"], ["patch"]),
        onnx.helper.make_node("Reshape", ["patch", "shape_c"], ["stamp_colors"]),
        # Dots: color-1 cells right of the separator.
        onnx.helper.make_node("Slice", ["input", "ch1_start", "ch1_end", "axis1"], ["x1"]),
        onnx.helper.make_node("Mul", ["x1", "col_mask"], ["dots"]),
        # Nine shifted dot masks, clipped to the writable region.
        onnx.helper.make_node("Conv", ["dots", "offset_kernel"], ["shifted_raw"], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Mul", ["col_mask", "present"], ["region"]),
        onnx.helper.make_node("Mul", ["shifted_raw", "region"], ["shifted"]),
        # Stamped colors = stamp_colors (10x9) @ shifted (9x900).
        onnx.helper.make_node("Reshape", ["shifted", "shape_s"], ["shifted_flat"]),
        onnx.helper.make_node("MatMul", ["stamp_colors", "shifted_flat"], ["stamped_flat"]),
        onnx.helper.make_node("Reshape", ["stamped_flat", "shape_out"], ["stamped"]),
        # Overwrite covered cells with the stamped colors.
        onnx.helper.make_node("ReduceSum", ["shifted"], ["area_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["area_raw"], ["area"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "area"], ["keep"]),
        onnx.helper.make_node("Mul", ["input", "keep"], ["kept"]),
        onnx.helper.make_node("Add", ["kept", "stamped"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "dot_stamp", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> DotStampResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = DotStampResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_dot_stamp_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return DotStampResult(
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
    run_dir = args.work_dir / f"dot_stamp_{timestamp}"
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
