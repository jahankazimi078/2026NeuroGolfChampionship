#!/usr/bin/env python3
"""Pointwise line-key recolor ONNX templates (tasks 303 and 312).

Two pointwise sub-rules in one family:
  * zero_lines  (task303): every row and column that is entirely color 0
    within the active grid is recolored to 2.
  * col0_key    (task312): every color-5 cell takes the color found in
    column 0 of its own row.

Both are a handful of elementwise ops on projections; the builder detects
which sub-rule reproduces every example exactly and emits that graph.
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
class LineKeyRecolorResult:
    task: int
    status: str
    variant: str | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict_zero_lines(grid: np.ndarray) -> np.ndarray:
    out = grid.copy()
    out[(grid == 0).all(axis=1), :] = 2
    out[:, (grid == 0).all(axis=0)] = 2
    return out


def predict_col0_key(grid: np.ndarray) -> np.ndarray:
    out = grid.copy()
    mask = grid == 5
    out[mask] = np.broadcast_to(grid[:, :1], grid.shape)[mask]
    return out


def detect_rule(examples: list[dict]) -> str:
    for name, fn in (("zero_lines", predict_zero_lines), ("col0_key", predict_col0_key)):
        ok = True
        for ex in examples:
            i, o = np.array(ex["input"]), np.array(ex["output"])
            if i.shape != o.shape or not np.array_equal(fn(i), o):
                ok = False
                break
        if ok:
            return name
    return "no line-key recolor sub-rule reproduces all examples"


def chan_onehot(color: int) -> np.ndarray:
    sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    sel[0, color, 0, 0] = 1.0
    return sel


def make_zero_lines_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = [
        numpy_helper.from_array(chan_onehot(0), name="sel0"),
        numpy_helper.from_array(chan_onehot(2), name="onehot2"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "sel0"], ["zero_marked"]),
        onnx.helper.make_node("ReduceSum", ["zero_marked"], ["ch0"], axes=[1], keepdims=1),
        # Row is a zero-line iff its color-0 count equals its present count (>0).
        onnx.helper.make_node("ReduceSum", ["ch0"], ["row_zero"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["row_pres"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["row_zero", "row_pres"], ["row_d"]),
        onnx.helper.make_node("Mul", ["row_d", "row_d"], ["row_dsq"]),
        onnx.helper.make_node("Sub", ["one", "row_dsq"], ["row_eq_raw"]),
        onnx.helper.make_node("Relu", ["row_eq_raw"], ["row_eq"]),
        onnx.helper.make_node("Clip", ["row_pres"], ["row_has"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_eq", "row_has"], ["row_line"]),
        onnx.helper.make_node("ReduceSum", ["ch0"], ["col_zero"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_pres"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["col_zero", "col_pres"], ["col_d"]),
        onnx.helper.make_node("Mul", ["col_d", "col_d"], ["col_dsq"]),
        onnx.helper.make_node("Sub", ["one", "col_dsq"], ["col_eq_raw"]),
        onnx.helper.make_node("Relu", ["col_eq_raw"], ["col_eq"]),
        onnx.helper.make_node("Clip", ["col_pres"], ["col_has"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["col_eq", "col_has"], ["col_line"]),
        onnx.helper.make_node("Add", ["row_line", "col_line"], ["line_raw"]),
        onnx.helper.make_node("Clip", ["line_raw"], ["line_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["line_any", "present"], ["line"]),
        onnx.helper.make_node("Sub", ["one", "line"], ["keep"]),
        onnx.helper.make_node("Mul", ["input", "keep"], ["kept"]),
        onnx.helper.make_node("Mul", ["line", "onehot2"], ["line2"]),
        onnx.helper.make_node("Add", ["kept", "line2"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "zero_lines", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def make_col0_key_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    col0_mask = np.zeros((1, 1, 1, WIDTH), dtype=np.float32)
    col0_mask[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_onehot(5), name="sel5"),
        numpy_helper.from_array(col0_mask, name="col0_mask"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        # Per-row key = the one-hot color vector found at column 0.
        onnx.helper.make_node("Mul", ["input", "col0_mask"], ["col0_only"]),
        onnx.helper.make_node("ReduceSum", ["col0_only"], ["key"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "sel5"], ["five_marked"]),
        onnx.helper.make_node("ReduceSum", ["five_marked"], ["m5"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "m5"], ["keep"]),
        onnx.helper.make_node("Mul", ["input", "keep"], ["kept"]),
        onnx.helper.make_node("Mul", ["m5", "key"], ["painted"]),
        onnx.helper.make_node("Add", ["kept", "painted"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "col0_key", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


MODEL_MAKERS = {"zero_lines": make_zero_lines_model, "col0_key": make_col0_key_model}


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


def build_task(task_path: Path, model_dir: Path) -> LineKeyRecolorResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = LineKeyRecolorResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if detected not in MODEL_MAKERS:
        result.reason = detected
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(MODEL_MAKERS[detected](), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.variant = detected
        result.reason = str(exc)
        return result
    return LineKeyRecolorResult(
        task=task_num,
        status="solved",
        variant=detected,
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
    run_dir = args.work_dir / f"line_key_recolor_{timestamp}"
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
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved variant={result.variant} "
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
