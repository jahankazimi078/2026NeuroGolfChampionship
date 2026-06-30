#!/usr/bin/env python3
"""Dot-bounded-rectangle-outline ONNX templates: four 5-dots imply a frame.

Rule family (task224): four color-5 dots sit just outside the four sides of
an implied rectangle, and one other shape of color C exists somewhere on the
grid. The output keeps the input and adds the rectangle OUTLINE in color C
with top = minrow(5s)+1, bottom = maxrow(5s)-1, left = mincol(5s)+1,
right = maxcol(5s)-1; existing nonzero cells keep their color (only empty
cells are painted). The 5-dot extremes, the edge one-hots, the in-between
step masks, and the shape color flag are all computed inside the graph, so
the model generalizes to any dot placement and outline color.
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
BIG = 100.0


@dataclass
class DotBoundedOutlineResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    fives = np.argwhere(grid == 5)
    if len(fives) != 4:
        return None
    other = sorted({int(v) for v in grid[(grid != 0) & (grid != 5)]})
    if len(other) != 1:
        return None
    color = other[0]
    top = fives[:, 0].min() + 1
    bottom = fives[:, 0].max() - 1
    left = fives[:, 1].min() + 1
    right = fives[:, 1].max() - 1
    if top > bottom or left > right:
        return None
    out = grid.copy()
    for j in range(left, right + 1):
        for i in (top, bottom):
            if out[i, j] == 0:
                out[i, j] = color
    for i in range(top, bottom + 1):
        for j in (left, right):
            if out[i, j] == 0:
                out[i, j] = color
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a four-5-dot plus one-shape instance"
        if not np.array_equal(pred, o):
            return "output is not the dot-bounded rectangle outline"
    return None


def make_dot_bounded_outline_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    sel_other = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    sel_other[0, 0, 0, 0] = 0.0
    sel_other[0, 5, 0, 0] = 0.0
    initializers = [
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(sel_other, name="sel_other"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray([5], dtype=np.int64), name="idx5"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="idx0"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("Gather", ["input", "idx5"], ["ch5"], axis=1),
        onnx.helper.make_node("Gather", ["input", "idx0"], ["ch0"], axis=1),
        # 5-dot extremes along rows and cols.
        onnx.helper.make_node("ReduceSum", ["ch5"], ["rprof_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["rprof_raw"], ["rprof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["rprof", "iota_r"], ["rpos"]),
        onnx.helper.make_node("ReduceMax", ["rpos"], ["r5max"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "rprof"], ["rinv"]),
        onnx.helper.make_node("Mul", ["rinv", "big"], ["rpen"]),
        onnx.helper.make_node("Add", ["rpos", "rpen"], ["rmasked"]),
        onnx.helper.make_node("ReduceMin", ["rmasked"], ["r5min"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["ch5"], ["cprof_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["cprof_raw"], ["cprof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["cprof", "iota_c"], ["cpos"]),
        onnx.helper.make_node("ReduceMax", ["cpos"], ["c5max"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "cprof"], ["cinv"]),
        onnx.helper.make_node("Mul", ["cinv", "big"], ["cpen"]),
        onnx.helper.make_node("Add", ["cpos", "cpen"], ["cmasked"]),
        onnx.helper.make_node("ReduceMin", ["cmasked"], ["c5min"], axes=[3], keepdims=1),
        # Outline edges: one cell inside the dot extremes.
        onnx.helper.make_node("Add", ["r5min", "one"], ["top"]),
        onnx.helper.make_node("Sub", ["r5max", "one"], ["bottom"]),
        onnx.helper.make_node("Add", ["c5min", "one"], ["left"]),
        onnx.helper.make_node("Sub", ["c5max", "one"], ["right"]),
        # Edge one-hots and in-between step masks.
        onnx.helper.make_node("Sub", ["iota_r", "top"], ["dt"]),
        onnx.helper.make_node("Mul", ["dt", "dt"], ["dt_sq"]),
        onnx.helper.make_node("Sub", ["one", "dt_sq"], ["hot_top_raw"]),
        onnx.helper.make_node("Relu", ["hot_top_raw"], ["hot_top"]),
        onnx.helper.make_node("Sub", ["iota_r", "bottom"], ["db"]),
        onnx.helper.make_node("Mul", ["db", "db"], ["db_sq"]),
        onnx.helper.make_node("Sub", ["one", "db_sq"], ["hot_bot_raw"]),
        onnx.helper.make_node("Relu", ["hot_bot_raw"], ["hot_bot"]),
        onnx.helper.make_node("Add", ["hot_top", "hot_bot"], ["row_edge"]),
        onnx.helper.make_node("Sub", ["iota_c", "left"], ["dl"]),
        onnx.helper.make_node("Mul", ["dl", "dl"], ["dl_sq"]),
        onnx.helper.make_node("Sub", ["one", "dl_sq"], ["hot_left_raw"]),
        onnx.helper.make_node("Relu", ["hot_left_raw"], ["hot_left"]),
        onnx.helper.make_node("Sub", ["iota_c", "right"], ["dr"]),
        onnx.helper.make_node("Mul", ["dr", "dr"], ["dr_sq"]),
        onnx.helper.make_node("Sub", ["one", "dr_sq"], ["hot_right_raw"]),
        onnx.helper.make_node("Relu", ["hot_right_raw"], ["hot_right"]),
        onnx.helper.make_node("Add", ["hot_left", "hot_right"], ["col_edge"]),
        onnx.helper.make_node("Add", ["dt", "one"], ["rge_raw"]),
        onnx.helper.make_node("Clip", ["rge_raw"], ["row_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["bottom", "iota_r"], ["rle_d"]),
        onnx.helper.make_node("Add", ["rle_d", "one"], ["rle_raw"]),
        onnx.helper.make_node("Clip", ["rle_raw"], ["row_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ge", "row_le"], ["row_in"]),
        onnx.helper.make_node("Add", ["dl", "one"], ["cge_raw"]),
        onnx.helper.make_node("Clip", ["cge_raw"], ["col_ge"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["right", "iota_c"], ["cle_d"]),
        onnx.helper.make_node("Add", ["cle_d", "one"], ["cle_raw"]),
        onnx.helper.make_node("Clip", ["cle_raw"], ["col_le"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["col_ge", "col_le"], ["col_in"]),
        # Outline ring mask.
        onnx.helper.make_node("Mul", ["row_edge", "col_in"], ["ring_h"]),
        onnx.helper.make_node("Mul", ["col_edge", "row_in"], ["ring_v"]),
        onnx.helper.make_node("Add", ["ring_h", "ring_v"], ["ring_raw"]),
        onnx.helper.make_node("Clip", ["ring_raw"], ["ring"], min=0.0, max=1.0),
        # Paint only the empty ring cells in the shape color C.
        onnx.helper.make_node("Mul", ["ring", "ch0"], ["fill"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["counts"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["counts"], ["haschan"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["haschan", "sel_other"], ["flag"]),
        onnx.helper.make_node("Mul", ["fill", "flag"], ["fill_c"]),
        onnx.helper.make_node("Mul", ["fill", "onehot_bg"], ["fill_bg"]),
        onnx.helper.make_node("Add", ["input", "fill_c"], ["with_fill"]),
        onnx.helper.make_node("Sub", ["with_fill", "fill_bg"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "dot_bounded_rectangle_outline", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> DotBoundedOutlineResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = DotBoundedOutlineResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_dot_bounded_outline_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return DotBoundedOutlineResult(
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
    run_dir = args.work_dir / f"dot_bounded_rectangle_outline_{timestamp}"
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
