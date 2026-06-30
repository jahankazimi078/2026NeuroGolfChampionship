#!/usr/bin/env python3
"""Empty-interior row/col fill ONNX templates.

Rule family (task063-style): the grid has a noisy 1-cell border; any interior
row whose interior cells are all 0 is filled with color 3, and likewise for
interior columns; existing nonzero cells stay. Interior bounds come from the
active-grid extents (present-mask projections), so the model generalizes to
any grid size.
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
FILL_COLOR = 3


@dataclass
class InteriorFillResult:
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
    if height < 3 or width < 3:
        return None
    out = grid.copy()
    interior = grid[1:height - 1, 1:width - 1]
    nonzero = interior != 0
    emptyrows = ~nonzero.any(axis=1)
    emptycols = ~nonzero.any(axis=0)
    fill = emptyrows[:, None] | emptycols[None, :]
    if (fill & nonzero).any():
        return None
    sub = out[1:height - 1, 1:width - 1]
    sub[fill] = FILL_COLOR
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not an interior-fill instance"
        if not np.array_equal(pred, o):
            return "output is not an empty interior row/col fill"
    return None


def make_interior_fill_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    fill_delta = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    fill_delta[0, FILL_COLOR, 0, 0] = 1.0
    fill_delta[0, 0, 0, 0] = -1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(fill_delta, name="fill_delta"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["marked"], ["nonzero_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["nonzero_raw"], ["nonzero"], min=0.0, max=1.0),
        # Active extents: H-1 and W-1 as scalars.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_h", "one"], ["hm1"]),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_w", "one"], ["wm1"]),
        # Interior row/col masks (exclude the 1-cell border).
        onnx.helper.make_node("Clip", ["iota_r"], ["not_row0"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["hm1", "iota_r"], ["rlast_d"]),
        onnx.helper.make_node("Clip", ["rlast_d"], ["not_rowlast"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["not_row0", "not_rowlast"], ["interior_r"]),
        onnx.helper.make_node("Clip", ["iota_c"], ["not_col0"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["wm1", "iota_c"], ["clast_d"]),
        onnx.helper.make_node("Clip", ["clast_d"], ["not_collast"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["not_col0", "not_collast"], ["interior_c"]),
        # Empty interior rows / cols.
        onnx.helper.make_node("Mul", ["nonzero", "interior_c"], ["nz_in_cols"]),
        onnx.helper.make_node("ReduceSum", ["nz_in_cols"], ["rowsum_nz"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["rowsum_nz"], ["row_has_nz"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "row_has_nz"], ["row_empty"]),
        onnx.helper.make_node("Mul", ["row_empty", "interior_r"], ["emptyrow"]),
        onnx.helper.make_node("Mul", ["nonzero", "interior_r"], ["nz_in_rows"]),
        onnx.helper.make_node("ReduceSum", ["nz_in_rows"], ["colsum_nz"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["colsum_nz"], ["col_has_nz"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "col_has_nz"], ["col_empty"]),
        onnx.helper.make_node("Mul", ["col_empty", "interior_c"], ["emptycol"]),
        # Fill = (empty row OR empty col) restricted to the interior.
        onnx.helper.make_node("Add", ["emptyrow", "emptycol"], ["fill_or"]),
        onnx.helper.make_node("Clip", ["fill_or"], ["fill_clip"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["fill_clip", "interior_r"], ["fill_r"]),
        onnx.helper.make_node("Mul", ["fill_r", "interior_c"], ["fill"]),
        # Move filled cells from channel 0 to the fill color.
        onnx.helper.make_node("Mul", ["fill", "fill_delta"], ["delta"]),
        onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "interior_fill", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> InteriorFillResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = InteriorFillResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_interior_fill_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return InteriorFillResult(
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
    run_dir = args.work_dir / f"interior_fill_{timestamp}"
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
