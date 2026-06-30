#!/usr/bin/env python3
"""Pair-connector ONNX templates: same-color dots in a row/col get joined.

Rule family (task092-style): for each color, any two dots in the same row are
joined by a horizontal segment of that color and any two dots in the same
column by a vertical segment; vertical segments are painted over horizontal
ones at crossings, unpaired dots stay. Segments come from per-channel
prefix-OR scans (constant triangular MatMuls), so the model generalizes to any
dot placement.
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
class PairConnectResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    """Mirror the exact model semantics (per-color min..max fills, v over h)."""
    height, width = grid.shape
    out = grid.copy()
    hcover = np.zeros((CHANNELS, height, width), bool)
    vcover = np.zeros((CHANNELS, height, width), bool)
    for color in range(1, CHANNELS):
        mask = grid == color
        for r in range(height):
            cols = np.where(mask[r])[0]
            if len(cols):
                hcover[color, r, cols.min():cols.max() + 1] = True
        for c in range(width):
            rows = np.where(mask[:, c])[0]
            if len(rows):
                vcover[color, rows.min():rows.max() + 1, c] = True
    # The model composes fills by per-channel addition, so covers must be
    # unique per cell (after vertical-over-horizontal priority).
    anyv = vcover.any(axis=0)
    if ((hcover & ~anyv[None]).sum(axis=0) > 1).any():
        return None
    if (vcover.sum(axis=0) > 1).any():
        return None
    for color in range(1, CHANNELS):
        out[hcover[color]] = color
    for color in range(1, CHANNELS):
        out[vcover[color]] = color
    return out


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "fill covers conflict across colors"
        if not np.array_equal(pred, o):
            return "output is not a same-color pair connection"
    return None


def make_pair_connect_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    tri_le = np.triu(np.ones((WIDTH, WIDTH), dtype=np.float32))  # [k, j] = 1 iff k <= j
    tri_ge = np.tril(np.ones((WIDTH, WIDTH), dtype=np.float32))  # [k, j] = 1 iff k >= j
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(tri_le, name="tri_le"),
        numpy_helper.from_array(tri_ge, name="tri_ge"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        # Horizontal prefix ORs: dot at column <= j / >= j in the same row.
        onnx.helper.make_node("MatMul", ["marked", "tri_le"], ["left_raw"]),
        onnx.helper.make_node("Clip", ["left_raw"], ["left"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["marked", "tri_ge"], ["right_raw"]),
        onnx.helper.make_node("Clip", ["right_raw"], ["right"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["left", "right"], ["hfill"]),
        # Vertical prefix ORs: dot at row <= i / >= i in the same column.
        onnx.helper.make_node("MatMul", ["tri_ge", "marked"], ["top_raw"]),
        onnx.helper.make_node("Clip", ["top_raw"], ["top"], min=0.0, max=1.0),
        onnx.helper.make_node("MatMul", ["tri_le", "marked"], ["bot_raw"]),
        onnx.helper.make_node("Clip", ["bot_raw"], ["bot"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["top", "bot"], ["vfill"]),
        # Vertical fills win at crossings; untouched cells keep the input.
        onnx.helper.make_node("ReduceSum", ["vfill"], ["anyv_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["anyv_raw"], ["anyv"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["hfill"], ["anyh_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["anyh_raw"], ["anyh"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "anyv"], ["nov"]),
        onnx.helper.make_node("Mul", ["hfill", "nov"], ["hsel"]),
        onnx.helper.make_node("Add", ["vfill", "hsel"], ["fg"]),
        onnx.helper.make_node("Add", ["anyv", "anyh"], ["cov_raw"]),
        onnx.helper.make_node("Clip", ["cov_raw"], ["covered"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "covered"], ["uncovered"]),
        onnx.helper.make_node("Mul", ["input", "uncovered"], ["base"]),
        onnx.helper.make_node("Add", ["fg", "base"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "pair_connect", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> PairConnectResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = PairConnectResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_pair_connect_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return PairConnectResult(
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
    run_dir = args.work_dir / f"pair_connect_{timestamp}"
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
