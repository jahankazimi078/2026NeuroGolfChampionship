#!/usr/bin/env python3
"""Minority-crop ONNX templates: extract the block drawn in the rarer color.

Rule family (task014): the grid holds several noisy rectangular blocks in a
majority color plus exactly one block in a minority color (fewer total cells).
The output is the minority block's bounding box translated to the top-left
origin (holes stay background); the harness crops the model output to the
expected size. The minority channel is selected with an exact min-count
one-hot, and the translation uses dynamic matrices relu(1 - (j - i - min)^2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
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
BIG_COUNT = 2000.0
BIG_POS = 100.0


@dataclass
class MinorityCropResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray | None:
    cnts = Counter(grid.ravel())
    cnts.pop(0, None)
    if len(cnts) != 2:
        return None
    (c1, n1), (c2, n2) = cnts.items()
    if n1 == n2:
        return None
    c = c1 if n1 < n2 else c2
    rs, cs = np.where(grid == c)
    box = grid[rs.min() : rs.max() + 1, cs.min() : cs.max() + 1]
    if box.shape != out_shape:
        return None
    return np.where(box == c, c, 0)


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        pred = predict(i, o.shape)
        if pred is None:
            return "not a two-color majority/minority block instance"
        if not np.array_equal(pred, o):
            return "output is not the origin-translated minority block"
    return None


def make_minority_crop_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG_COUNT, dtype=np.float32), name="big_cnt"),
        numpy_helper.from_array(np.asarray(BIG_POS, dtype=np.float32), name="big_pos"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # Minority channel = nonzero channel with the smallest cell count.
        onnx.helper.make_node("ReduceSum", ["marked"], ["cnt"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["cnt"], ["has"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "has"], ["has_inv"]),
        onnx.helper.make_node("Mul", ["has_inv", "big_cnt"], ["empty_pen"]),
        onnx.helper.make_node("Add", ["cnt", "empty_pen"], ["cnt_masked"]),
        onnx.helper.make_node("ReduceMin", ["cnt_masked"], ["min_cnt"], keepdims=1),
        onnx.helper.make_node("Sub", ["cnt_masked", "min_cnt"], ["cnt_d"]),
        onnx.helper.make_node("Mul", ["cnt_d", "cnt_d"], ["cnt_dsq"]),
        onnx.helper.make_node("Sub", ["one", "cnt_dsq"], ["is_min_raw"]),
        onnx.helper.make_node("Relu", ["is_min_raw"], ["is_min"]),
        onnx.helper.make_node("Mul", ["marked", "is_min"], ["content"]),
        onnx.helper.make_node("ReduceSum", ["content"], ["mino"], axes=[1], keepdims=1),
        # Bounding-box origin of the minority block.
        onnx.helper.make_node("ReduceSum", ["mino"], ["row_prof_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_prof_raw"], ["row_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_prof", "iota_r"], ["row_pos"]),
        onnx.helper.make_node("Sub", ["one", "row_prof"], ["row_inv"]),
        onnx.helper.make_node("Mul", ["row_inv", "big_pos"], ["row_pen"]),
        onnx.helper.make_node("Add", ["row_pos", "row_pen"], ["row_masked"]),
        onnx.helper.make_node("ReduceMin", ["row_masked"], ["r_min"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["mino"], ["col_prof_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_prof_raw"], ["col_prof"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["col_prof", "iota_c"], ["col_pos"]),
        onnx.helper.make_node("Sub", ["one", "col_prof"], ["col_inv"]),
        onnx.helper.make_node("Mul", ["col_inv", "big_pos"], ["col_pen"]),
        onnx.helper.make_node("Add", ["col_pos", "col_pen"], ["col_masked"]),
        onnx.helper.make_node("ReduceMin", ["col_masked"], ["c_min"], keepdims=1),
        # Bounding-box extents -> active output mask at the origin.
        onnx.helper.make_node("ReduceMax", ["row_pos"], ["r_max"], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["col_pos"], ["c_max"], keepdims=1),
        onnx.helper.make_node("Sub", ["r_max", "r_min"], ["box_h_m1"]),
        onnx.helper.make_node("Add", ["box_h_m1", "one"], ["box_h"]),
        onnx.helper.make_node("Sub", ["c_max", "c_min"], ["box_w_m1"]),
        onnx.helper.make_node("Add", ["box_w_m1", "one"], ["box_w"]),
        onnx.helper.make_node("Sub", ["box_h", "iota_r"], ["row_ok_raw"]),
        onnx.helper.make_node("Clip", ["row_ok_raw"], ["row_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["box_w", "iota_c"], ["col_ok_raw"]),
        onnx.helper.make_node("Clip", ["col_ok_raw"], ["col_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_ok", "col_ok"], ["out_mask"]),
        # Translate to the origin: T_r[i,j] = 1 iff j = i + r_min, cols likewise.
        onnx.helper.make_node("Sub", ["iota_c", "iota_r"], ["ci_diff"]),
        onnx.helper.make_node("Sub", ["ci_diff", "r_min"], ["tr_d"]),
        onnx.helper.make_node("Mul", ["tr_d", "tr_d"], ["tr_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tr_dsq"], ["tr_raw"]),
        onnx.helper.make_node("Relu", ["tr_raw"], ["t_rows"]),
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["ic_diff"]),
        onnx.helper.make_node("Sub", ["ic_diff", "c_min"], ["tc_d"]),
        onnx.helper.make_node("Mul", ["tc_d", "tc_d"], ["tc_dsq"]),
        onnx.helper.make_node("Sub", ["one", "tc_dsq"], ["tc_raw"]),
        onnx.helper.make_node("Relu", ["tc_raw"], ["t_cols"]),
        onnx.helper.make_node("MatMul", ["t_rows", "content"], ["shift_r"]),
        onnx.helper.make_node("MatMul", ["shift_r", "t_cols"], ["moved"]),
        # Background channel inside the box extent, all-zero outside it.
        onnx.helper.make_node("ReduceSum", ["moved"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["out_mask", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["moved", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "minority_crop", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> MinorityCropResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = MinorityCropResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_minority_crop_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return MinorityCropResult(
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
    run_dir = args.work_dir / f"minority_crop_{timestamp}"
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
