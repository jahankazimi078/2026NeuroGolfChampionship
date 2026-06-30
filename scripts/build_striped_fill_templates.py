#!/usr/bin/env python3
"""Striped-fill ONNX templates: two markers define a periodic stripe fill.

Rule family: the input contains exactly two nonzero marker cells. On wide
grids (W > H) the output is full-height vertical stripes starting at the
leftmost marker's column, alternating the two marker colors with the column
separation as the period; on tall grids (H > W) the same with full-width
horizontal lines keyed by rows. Marker positions, the period, and the stripe
phase are all computed exactly inside the graph (ReduceMin/ReduceMax over
projections, integer Mod with a dynamic divisor), so the model generalizes to
any marker placement.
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
class StripedFillResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def predict(grid: np.ndarray) -> np.ndarray | None:
    nz = np.argwhere(grid != 0)
    if len(nz) != 2:
        return None
    (r1, c1), (r2, c2) = nz
    dr, dc = abs(r2 - r1), abs(c2 - c1)
    H, W = grid.shape
    if H == W:
        return None
    vertical = W > H
    pred = np.zeros_like(grid)
    if vertical:
        (ca, ra), (cb, rb) = sorted([(c1, r1), (c2, r2)])
        colors = [int(grid[ra, ca]), int(grid[rb, cb])]
        if cb == ca:
            return None
        k, col = 0, ca
        while col < W:
            pred[:, col] = colors[k % 2]
            k += 1
            col += cb - ca
    else:
        (ra, ca), (rb, cb) = sorted([(r1, c1), (r2, c2)])
        colors = [int(grid[ra, ca]), int(grid[rb, cb])]
        if rb == ra:
            return None
        k, row = 0, ra
        while row < H:
            pred[row, :] = colors[k % 2]
            k += 1
            row += rb - ra
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "not a two-marker stripe instance"
        if not np.array_equal(pred, o):
            return "output is not an aspect-oriented stripe fill"
    return None


def axis_stripe_nodes(prefix: str, axis: int) -> tuple[list[onnx.NodeProto], str]:
    """Stripe computation along one axis; axis=3 columns (vertical stripes), axis=2 rows."""
    other = 5 - axis  # 2 <-> 3
    iota = "iota_c" if axis == 3 else "iota_r"
    nodes = [
        # Profile of marker positions along this axis (values 0/1).
        onnx.helper.make_node("ReduceSum", ["marker"], [f"{prefix}_prof_raw"], axes=[other], keepdims=1),
        onnx.helper.make_node("Clip", [f"{prefix}_prof_raw"], [f"{prefix}_prof"], min=0.0, max=1.0),
        # First (a) and second (b) marker coordinates along the axis.
        onnx.helper.make_node("Mul", [f"{prefix}_prof", iota], [f"{prefix}_pos_w"]),
        onnx.helper.make_node("Sub", ["one", f"{prefix}_prof"], [f"{prefix}_prof_inv"]),
        onnx.helper.make_node("Mul", [f"{prefix}_prof_inv", "big"], [f"{prefix}_mask_big"]),
        onnx.helper.make_node("Add", [f"{prefix}_pos_w", f"{prefix}_mask_big"], [f"{prefix}_pos_masked"]),
        onnx.helper.make_node("ReduceMin", [f"{prefix}_pos_masked"], [f"{prefix}_a"], keepdims=1),
        onnx.helper.make_node("ReduceMax", [f"{prefix}_pos_w"], [f"{prefix}_b"], keepdims=1),
        # Period, guarded against zero for the inactive orientation.
        onnx.helper.make_node("Sub", [f"{prefix}_b", f"{prefix}_a"], [f"{prefix}_delta_raw"]),
        onnx.helper.make_node("Max", [f"{prefix}_delta_raw", "one"], [f"{prefix}_delta"]),
        onnx.helper.make_node("Add", [f"{prefix}_delta", f"{prefix}_delta"], [f"{prefix}_delta2"]),
        # One-hot vectors of the two marker coordinates -> their color channels.
        onnx.helper.make_node("Sub", [iota, f"{prefix}_a"], [f"{prefix}_off_a"]),
        onnx.helper.make_node("Mul", [f"{prefix}_off_a", f"{prefix}_off_a"], [f"{prefix}_sq_a"]),
        onnx.helper.make_node("Sub", ["one", f"{prefix}_sq_a"], [f"{prefix}_hot_a_raw"]),
        onnx.helper.make_node("Relu", [f"{prefix}_hot_a_raw"], [f"{prefix}_hot_a"]),
        onnx.helper.make_node("Sub", [iota, f"{prefix}_b"], [f"{prefix}_off_b"]),
        onnx.helper.make_node("Mul", [f"{prefix}_off_b", f"{prefix}_off_b"], [f"{prefix}_sq_b"]),
        onnx.helper.make_node("Sub", ["one", f"{prefix}_sq_b"], [f"{prefix}_hot_b_raw"]),
        onnx.helper.make_node("Relu", [f"{prefix}_hot_b_raw"], [f"{prefix}_hot_b"]),
        onnx.helper.make_node("Mul", ["marked", f"{prefix}_hot_a"], [f"{prefix}_marked_a"]),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_marked_a"], [f"{prefix}_chan_a"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["marked", f"{prefix}_hot_b"], [f"{prefix}_marked_b"]),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_marked_b"], [f"{prefix}_chan_b"], axes=[2, 3], keepdims=1),
        # Stripe masks: offsets >= 0 with offset mod 2*delta in {0, delta}.
        onnx.helper.make_node("Add", [f"{prefix}_off_a", "one"], [f"{prefix}_step_raw"]),
        onnx.helper.make_node("Clip", [f"{prefix}_step_raw"], [f"{prefix}_step"], min=0.0, max=1.0),
        onnx.helper.make_node("Cast", [f"{prefix}_off_a"], [f"{prefix}_off_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", [f"{prefix}_delta2"], [f"{prefix}_delta2_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Cast", [f"{prefix}_delta"], [f"{prefix}_delta_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", [f"{prefix}_off_i", f"{prefix}_delta2_i"], [f"{prefix}_mod"]),
        onnx.helper.make_node("Equal", [f"{prefix}_mod", "zero_i"], [f"{prefix}_is_a_bool"]),
        onnx.helper.make_node("Equal", [f"{prefix}_mod", f"{prefix}_delta_i"], [f"{prefix}_is_b_bool"]),
        onnx.helper.make_node("Cast", [f"{prefix}_is_a_bool"], [f"{prefix}_is_a"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Cast", [f"{prefix}_is_b_bool"], [f"{prefix}_is_b"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Mul", [f"{prefix}_is_a", f"{prefix}_step"], [f"{prefix}_stripe_a"]),
        onnx.helper.make_node("Mul", [f"{prefix}_is_b", f"{prefix}_step"], [f"{prefix}_stripe_b"]),
        # Color the stripes and clip to the active grid.
        onnx.helper.make_node("Mul", [f"{prefix}_stripe_a", f"{prefix}_chan_a"], [f"{prefix}_fill_a"]),
        onnx.helper.make_node("Mul", [f"{prefix}_stripe_b", f"{prefix}_chan_b"], [f"{prefix}_fill_b"]),
        onnx.helper.make_node("Add", [f"{prefix}_fill_a", f"{prefix}_fill_b"], [f"{prefix}_fill_raw"]),
        onnx.helper.make_node("Mul", [f"{prefix}_fill_raw", "present"], [f"{prefix}_fill"]),
    ]
    return nodes, f"{prefix}_fill"


def make_striped_fill_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(np.arange(HEIGHT, dtype=np.float32).reshape(1, 1, HEIGHT, 1), name="iota_r"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(BIG, dtype=np.float32), name="big"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="zero_i"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marked"], ["marker"], axes=[1], keepdims=1),
        # Active grid extents -> orientation flag v = 1 iff W > H.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_w", "grid_h"], ["aspect"]),
        onnx.helper.make_node("Clip", ["aspect"], ["vflag"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "vflag"], ["hflag"]),
    ]
    vert_nodes, vert_fill = axis_stripe_nodes("v", axis=3)
    horiz_nodes, horiz_fill = axis_stripe_nodes("h", axis=2)
    nodes += vert_nodes + horiz_nodes
    nodes += [
        onnx.helper.make_node("Mul", [vert_fill, "vflag"], ["vert_sel"]),
        onnx.helper.make_node("Mul", [horiz_fill, "hflag"], ["horiz_sel"]),
        onnx.helper.make_node("Add", ["vert_sel", "horiz_sel"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "striped_fill", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> StripedFillResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = StripedFillResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_striped_fill_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return StripedFillResult(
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
    run_dir = args.work_dir / f"striped_fill_{timestamp}"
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
