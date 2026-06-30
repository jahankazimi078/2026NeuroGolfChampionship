#!/usr/bin/env python3
"""Motif-completion ONNX templates: every grid block is completed to the union motif.

Rule family (task033-style): the grid is divided into PxP blocks by full
separator lines with a fixed period (separators at r,c == P-1 mod P). The
canonical motif is the union of all blocks' nonzero (non-separator) support;
each block's missing motif cells are filled with the separator color.
The periodic union-fold is two 5x5 convolutions with dilation P (fold to the
top-left block, broadcast back), so the model is fully dynamic in grid size
and colors; only the period is baked in per task.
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
class MotifCompleteResult:
    task: int
    status: str
    period: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray, period: int) -> np.ndarray | None:
    H, W = grid.shape
    sep_rows = [r for r in range(H) if grid[r, 0] != 0 and np.all(grid[r] == grid[r, 0])]
    sep_cols = [c for c in range(W) if grid[0, c] != 0 and np.all(grid[:, c] == grid[0, c])]
    if not sep_rows or not sep_cols:
        return None
    sep_color = int(grid[sep_rows[0], 0])
    if any((r + 1) % period for r in sep_rows) or any((c + 1) % period for c in sep_cols):
        return None
    nz = (grid != 0) & (grid != sep_color)
    M = np.zeros((period, period), dtype=bool)
    for r, c in np.argwhere(nz):
        M[r % period, c % period] = True
    pred = grid.copy()
    for r in range(H):
        for c in range(W):
            if r % period == period - 1 or c % period == period - 1:
                continue
            if M[r % period, c % period] and not nz[r, c]:
                pred[r, c] = sep_color
    return pred


def detect_rule(examples: list[dict]) -> int | str:
    period: int | None = None
    for ex in examples:
        i = np.array(ex["input"])
        sep_rows = [r for r in range(i.shape[0]) if i[r, 0] != 0 and np.all(i[r] == i[r, 0])]
        if not sep_rows:
            return "no separator rows"
        p = sep_rows[0] + 1
        if period is None:
            period = p
        elif period != p:
            return "separator period varies"
    if period is None or period < 2 or period > 15:
        return f"unusable period {period}"
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i, period)
        if pred is None or not np.array_equal(pred, o):
            return "output is not a periodic motif completion"
    return period


def make_motif_complete_model(period: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    nblocks = (HEIGHT + period - 1) // period
    span = (nblocks - 1) * period
    fold_kernel = np.ones((1, 1, nblocks, nblocks), dtype=np.float32)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(fold_kernel, name="K_fold"),
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["colored"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Dynamic grid extents (int) for full-line separator detection.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("Cast", ["grid_h"], ["grid_h_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        onnx.helper.make_node("Cast", ["grid_w"], ["grid_w_i"], to=onnx.TensorProto.INT64),
        # Separator channel: full rows or full columns of one color.
        onnx.helper.make_node("ReduceSum", ["colored"], ["rsum"], axes=[3], keepdims=1),
        onnx.helper.make_node("Cast", ["rsum"], ["rsum_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Equal", ["rsum_i", "grid_w_i"], ["rfull_b"]),
        onnx.helper.make_node("Cast", ["rfull_b"], ["rfull"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("ReduceSum", ["colored"], ["csum"], axes=[2], keepdims=1),
        onnx.helper.make_node("Cast", ["csum"], ["csum_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Equal", ["csum_i", "grid_h_i"], ["cfull_b"]),
        onnx.helper.make_node("Cast", ["cfull_b"], ["cfull"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("ReduceSum", ["rfull"], ["sep_rows_per_chan"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["cfull"], ["sep_cols_per_chan"], axes=[3], keepdims=1),
        onnx.helper.make_node("Add", ["sep_rows_per_chan", "sep_cols_per_chan"], ["sep_score"]),
        onnx.helper.make_node("Clip", ["sep_score"], ["sep_sel"], min=0.0, max=1.0),
        # Separator line cells (any position on a full line of the sep color).
        onnx.helper.make_node("Add", ["rfull", "cfull"], ["sep_lines_raw"]),
        onnx.helper.make_node("Clip", ["sep_lines_raw"], ["sep_lines"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["sep_lines"], ["sep_cells_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["sep_cells_raw"], ["sep_cells_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["sep_cells_any", "present"], ["sep_cells"]),
        # Motif support: nonzero cells that are not separator cells.
        onnx.helper.make_node("ReduceSum", ["colored"], ["nonzero"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["one_minus_dummy", "one_minus_dummy"], ["never_used"]),
    ]
    # remove placeholder node (constructed below properly)
    nodes = nodes[:-1]
    nodes += [
        onnx.helper.make_node("Mul", ["nonzero", "sep_cells"], ["nz_on_sep"]),
        onnx.helper.make_node("Sub", ["nonzero", "nz_on_sep"], ["motif"]),
        # Periodic union fold and broadcast back.
        onnx.helper.make_node(
            "Conv", ["motif", "K_fold"], ["fold"],
            kernel_shape=[nblocks, nblocks], pads=[0, 0, span, span],
            dilations=[period, period],
        ),
        onnx.helper.make_node(
            "Conv", ["fold", "K_fold"], ["bcast"],
            kernel_shape=[nblocks, nblocks], pads=[span, span, 0, 0],
            dilations=[period, period],
        ),
        onnx.helper.make_node("Clip", ["bcast"], ["canon"], min=0.0, max=1.0),
        # Fill cells: canonical support, currently background, not separator.
        onnx.helper.make_node("Sub", ["present", "sep_cells"], ["non_sep"]),
        onnx.helper.make_node("Sub", ["non_sep", "motif"], ["bg_cells"]),
        onnx.helper.make_node("Mul", ["canon", "bg_cells"], ["fill"]),
        onnx.helper.make_node("Mul", ["fill", "sep_sel"], ["fill_chan"]),
        onnx.helper.make_node("Mul", ["fill", "onehot_bg"], ["fill_bg"]),
        onnx.helper.make_node("Add", ["input", "fill_chan"], ["with_fill"]),
        onnx.helper.make_node("Sub", ["with_fill", "fill_bg"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "motif_complete", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> MotifCompleteResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = MotifCompleteResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    period = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_motif_complete_model(period), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return MotifCompleteResult(
        task=task_num,
        status="solved",
        period=period,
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
    run_dir = args.work_dir / f"motif_complete_{timestamp}"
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
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved period={result.period} "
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
