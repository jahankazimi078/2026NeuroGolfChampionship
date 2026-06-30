#!/usr/bin/env python3
"""Cross-period ONNX templates: an L/cross motif tiles its row and column.

Rule family (task358): the input has one horizontal arm (the only row with
>= 2 nonzero cells) and one vertical arm (the only column with >= 2 nonzero
cells) sharing a corner cell. The output repeats the horizontal arm's color
sequence periodically across the entire row (period = arm length, anchored at
the arm) and the vertical arm's sequence down the entire column; everything
else stays background. Arm positions, periods, and phases are computed inside
the graph with dynamic integer Mod and one-hot permutation matrices.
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
class CrossPeriodResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    H, W = grid.shape
    nz = grid != 0
    rows = np.where(nz.sum(1) >= 2)[0]
    cols = np.where(nz.sum(0) >= 2)[0]
    if len(rows) != 1 or len(cols) != 1:
        return None
    r0, c0 = rows[0], cols[0]
    cs = np.where(nz[r0])[0]
    if not np.array_equal(cs, np.arange(cs.min(), cs.max() + 1)):
        return None
    c_min, p = int(cs.min()), len(cs)
    rs = np.where(nz[:, c0])[0]
    if not np.array_equal(rs, np.arange(rs.min(), rs.max() + 1)):
        return None
    r_min, q = int(rs.min()), len(rs)
    out = np.zeros_like(grid)
    for k in range(W):
        out[r0, k] = grid[r0, c_min + (k - c_min) % p]
    for k in range(H):
        v = grid[r_min + (k - r_min) % q, c0]
        if out[k, c0] and out[k, c0] != v:
            return None
        out[k, c0] = v
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a single row-arm + column-arm cross instance"
        if not np.array_equal(pred, o):
            return "output is not the periodic arm extension"
    return None


def make_cross_period_model() -> onnx.ModelProto:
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
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marked"], ["marker"], axes=[1], keepdims=1),
        # The unique row / column with >= 2 marker cells.
        onnx.helper.make_node("ReduceSum", ["marker"], ["row_cnt"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["row_cnt", "one"], ["row_cnt_m1"]),
        onnx.helper.make_node("Clip", ["row_cnt_m1"], ["row_flag"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["marker"], ["col_cnt"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["col_cnt", "one"], ["col_cnt_m1"]),
        onnx.helper.make_node("Clip", ["col_cnt_m1"], ["col_flag"], min=0.0, max=1.0),
        # Horizontal arm: profile, start, period.
        onnx.helper.make_node("Mul", ["marked", "row_flag"], ["row_strip"]),
        onnx.helper.make_node("ReduceSum", ["row_strip"], ["prof_c_raw"], axes=[1, 2], keepdims=1),
        onnx.helper.make_node("Clip", ["prof_c_raw"], ["prof_c"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_strip"], ["row_content"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", ["prof_c", "iota_c"], ["c_pos"]),
        onnx.helper.make_node("Sub", ["one", "prof_c"], ["c_inv"]),
        onnx.helper.make_node("Mul", ["c_inv", "big"], ["c_inv_big"]),
        onnx.helper.make_node("Add", ["c_pos", "c_inv_big"], ["c_masked"]),
        onnx.helper.make_node("ReduceMin", ["c_masked"], ["c_min"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["prof_c"], ["p_raw"], keepdims=1),
        onnx.helper.make_node("Max", ["p_raw", "one"], ["p_len"]),
        # target_k = c_min + ((k - c_min) mod p)
        onnx.helper.make_node("Sub", ["iota_c", "c_min"], ["c_off"]),
        onnx.helper.make_node("Cast", ["c_off"], ["c_off_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["p_len"], ["p_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["c_off_i", "p_i"], ["c_mod_i"]),
        onnx.helper.make_node("Cast", ["c_mod_i"], ["c_mod"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Add", ["c_mod", "c_min"], ["c_target"]),
        # P[j,k] = relu(1 - (j - target_k)^2); extended row = content @ P.
        onnx.helper.make_node("Sub", ["iota_r", "c_target"], ["p_diff"]),
        onnx.helper.make_node("Mul", ["p_diff", "p_diff"], ["p_sq"]),
        onnx.helper.make_node("Sub", ["one", "p_sq"], ["p_raw_m"]),
        onnx.helper.make_node("Relu", ["p_raw_m"], ["p_mat"]),
        onnx.helper.make_node("MatMul", ["row_content", "p_mat"], ["ext_row"]),
        onnx.helper.make_node("Mul", ["ext_row", "row_flag"], ["row_out"]),
        # Vertical arm: profile, start, period.
        onnx.helper.make_node("Mul", ["marked", "col_flag"], ["col_strip"]),
        onnx.helper.make_node("ReduceSum", ["col_strip"], ["prof_r_raw"], axes=[1, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["prof_r_raw"], ["prof_r"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_strip"], ["col_content"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["prof_r", "iota_r"], ["r_pos"]),
        onnx.helper.make_node("Sub", ["one", "prof_r"], ["r_inv"]),
        onnx.helper.make_node("Mul", ["r_inv", "big"], ["r_inv_big"]),
        onnx.helper.make_node("Add", ["r_pos", "r_inv_big"], ["r_masked"]),
        onnx.helper.make_node("ReduceMin", ["r_masked"], ["r_min"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["prof_r"], ["q_raw"], keepdims=1),
        onnx.helper.make_node("Max", ["q_raw", "one"], ["q_len"]),
        onnx.helper.make_node("Sub", ["iota_r", "r_min"], ["r_off"]),
        onnx.helper.make_node("Cast", ["r_off"], ["r_off_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", ["q_len"], ["q_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["r_off_i", "q_i"], ["r_mod_i"]),
        onnx.helper.make_node("Cast", ["r_mod_i"], ["r_mod"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Add", ["r_mod", "r_min"], ["r_target"]),
        # Q[k,j] = relu(1 - (target_k - j)^2); extended column = Q @ content.
        onnx.helper.make_node("Sub", ["r_target", "iota_c"], ["q_diff"]),
        onnx.helper.make_node("Mul", ["q_diff", "q_diff"], ["q_sq"]),
        onnx.helper.make_node("Sub", ["one", "q_sq"], ["q_raw_m"]),
        onnx.helper.make_node("Relu", ["q_raw_m"], ["q_mat"]),
        onnx.helper.make_node("MatMul", ["q_mat", "col_content"], ["ext_col"]),
        onnx.helper.make_node("Mul", ["ext_col", "col_flag"], ["col_out"]),
        # Combine and clip to the active grid.
        onnx.helper.make_node("Max", ["row_out", "col_out"], ["fg_raw"]),
        onnx.helper.make_node("Mul", ["fg_raw", "present"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "cross_period", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> CrossPeriodResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = CrossPeriodResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_cross_period_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return CrossPeriodResult(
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
    run_dir = args.work_dir / f"cross_period_{timestamp}"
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
