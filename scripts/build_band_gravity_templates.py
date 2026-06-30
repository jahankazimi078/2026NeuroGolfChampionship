#!/usr/bin/env python3
"""Band-gravity ONNX templates: dots stack against a full-span band, recolored.

Rule family: the input has a thick band (consecutive full rows or full
columns of one color) plus scattered dots. Each dot slides perpendicularly
into the band and stacks: a column with k dots above a horizontal band gains
k band-colored cells immediately above it (and likewise below / left /
right). Dots are recolored to the band color. Band extent, color, and the
per-line stack counts are all computed dynamically inside the graph.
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
class BandGravityResult:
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
    full_rows = [r for r in range(H) if grid[r, 0] != 0 and np.all(grid[r] == grid[r, 0])]
    full_cols = [c for c in range(W) if grid[0, c] != 0 and np.all(grid[:, c] == grid[0, c])]
    pred = np.zeros_like(grid)
    if full_rows and not full_cols:
        bc = int(grid[full_rows[0], 0])
        if any(int(grid[r, 0]) != bc for r in full_rows):
            return None
        top, bot = min(full_rows), max(full_rows)
        if full_rows != list(range(top, bot + 1)):
            return None
        pred[top : bot + 1, :] = bc
        for c in range(W):
            above = int(np.count_nonzero(grid[:top, c]))
            below = int(np.count_nonzero(grid[bot + 1 :, c]))
            pred[top - above : top, c] = bc
            pred[bot + 1 : bot + 1 + below, c] = bc
    elif full_cols and not full_rows:
        bc = int(grid[0, full_cols[0]])
        if any(int(grid[0, c]) != bc for c in full_cols):
            return None
        left, right = min(full_cols), max(full_cols)
        if full_cols != list(range(left, right + 1)):
            return None
        pred[:, left : right + 1] = bc
        for r in range(H):
            lhs = int(np.count_nonzero(grid[r, :left]))
            rhs = int(np.count_nonzero(grid[r, right + 1 :]))
            pred[r, left - lhs : left] = bc
            pred[r, right + 1 : right + 1 + rhs] = bc
    else:
        return None
    return pred


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = predict(i)
        if pred is None:
            return "no unique full-span band"
        if not np.array_equal(pred, o):
            return "output is not a band-gravity stack"
    return None


def orientation_nodes(prefix: str, axis: int) -> tuple[list[onnx.NodeProto], str, str]:
    """Band detection + stacking for one orientation.

    axis=3: horizontal band (full rows; dots stack along rows above/below).
    axis=2: vertical band (full cols; dots stack along cols left/right).
    """
    other = 5 - axis
    iota = "iota_r" if axis == 3 else "iota_c"
    extent = "grid_w_i" if axis == 3 else "grid_h_i"
    nodes = [
        # Full lines of a single color along this orientation.
        onnx.helper.make_node("ReduceSum", ["colored"], [f"{prefix}_sum"], axes=[axis], keepdims=1),
        onnx.helper.make_node("Cast", [f"{prefix}_sum"], [f"{prefix}_sum_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Equal", [f"{prefix}_sum_i", extent], [f"{prefix}_full_bool"]),
        onnx.helper.make_node("Cast", [f"{prefix}_full_bool"], [f"{prefix}_full"], to=onnx.TensorProto.FLOAT),
        # Band line mask (any channel) and band color channel.
        onnx.helper.make_node("ReduceSum", [f"{prefix}_full"], [f"{prefix}_line"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_full"], [f"{prefix}_chan_raw"], axes=[other], keepdims=1),
        onnx.helper.make_node("Clip", [f"{prefix}_chan_raw"], [f"{prefix}_chan"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_line"], [f"{prefix}_nlines"], keepdims=1),
        onnx.helper.make_node("Clip", [f"{prefix}_nlines"], [f"{prefix}_flag"], min=0.0, max=1.0),
        # Band extremes.
        onnx.helper.make_node("Mul", [f"{prefix}_line", iota], [f"{prefix}_pos_w"]),
        onnx.helper.make_node("ReduceMax", [f"{prefix}_pos_w"], [f"{prefix}_hi"], keepdims=1),
        onnx.helper.make_node("Sub", ["one", f"{prefix}_line"], [f"{prefix}_line_inv"]),
        onnx.helper.make_node("Mul", [f"{prefix}_line_inv", "big"], [f"{prefix}_inv_big"]),
        onnx.helper.make_node("Add", [f"{prefix}_pos_w", f"{prefix}_inv_big"], [f"{prefix}_pos_masked"]),
        onnx.helper.make_node("ReduceMin", [f"{prefix}_pos_masked"], [f"{prefix}_lo"], keepdims=1),
        # Dots (nonzero outside band lines) and their per-line counts.
        onnx.helper.make_node("Mul", ["nonzero", f"{prefix}_line"], [f"{prefix}_on_band"]),
        onnx.helper.make_node("Sub", ["nonzero", f"{prefix}_on_band"], [f"{prefix}_dots"]),
        # Before side (above / left of band).
        onnx.helper.make_node("Sub", [f"{prefix}_lo", iota], [f"{prefix}_before_raw"]),
        onnx.helper.make_node("Clip", [f"{prefix}_before_raw"], [f"{prefix}_before"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", [f"{prefix}_dots", f"{prefix}_before"], [f"{prefix}_dots_b"]),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_dots_b"], [f"{prefix}_cnt_b"], axes=[other], keepdims=1),
        # Fill cells: 1 <= lo - i <= cnt.
        onnx.helper.make_node("Sub", [f"{prefix}_cnt_b", f"{prefix}_before_raw"], [f"{prefix}_fill_b_margin"]),
        onnx.helper.make_node("Add", [f"{prefix}_fill_b_margin", "one"], [f"{prefix}_fill_b_m1"]),
        onnx.helper.make_node("Clip", [f"{prefix}_fill_b_m1"], [f"{prefix}_fill_b_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", [f"{prefix}_fill_b_ok", f"{prefix}_before"], [f"{prefix}_fill_b"]),
        # After side (below / right of band).
        onnx.helper.make_node("Sub", [iota, f"{prefix}_hi"], [f"{prefix}_after_raw"]),
        onnx.helper.make_node("Clip", [f"{prefix}_after_raw"], [f"{prefix}_after"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", [f"{prefix}_dots", f"{prefix}_after"], [f"{prefix}_dots_a"]),
        onnx.helper.make_node("ReduceSum", [f"{prefix}_dots_a"], [f"{prefix}_cnt_a"], axes=[other], keepdims=1),
        onnx.helper.make_node("Sub", [f"{prefix}_cnt_a", f"{prefix}_after_raw"], [f"{prefix}_fill_a_margin"]),
        onnx.helper.make_node("Add", [f"{prefix}_fill_a_margin", "one"], [f"{prefix}_fill_a_m1"]),
        onnx.helper.make_node("Clip", [f"{prefix}_fill_a_m1"], [f"{prefix}_fill_a_ok"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", [f"{prefix}_fill_a_ok", f"{prefix}_after"], [f"{prefix}_fill_a"]),
        # Band region between lo and hi (inclusive).
        onnx.helper.make_node("Mul", [f"{prefix}_before", f"{prefix}_after"], [f"{prefix}_outside"]),
        onnx.helper.make_node("Sub", ["one", f"{prefix}_before"], [f"{prefix}_ge_lo"]),
        onnx.helper.make_node("Sub", [f"{prefix}_ge_lo", f"{prefix}_after"], [f"{prefix}_band_band"]),
        onnx.helper.make_node("Relu", [f"{prefix}_band_band"], [f"{prefix}_band_region"]),
        # Total cells in band color for this orientation, gated by the flag.
        onnx.helper.make_node("Add", [f"{prefix}_fill_b", f"{prefix}_fill_a"], [f"{prefix}_fills"]),
        onnx.helper.make_node("Add", [f"{prefix}_fills", f"{prefix}_band_region"], [f"{prefix}_cells_raw"]),
        onnx.helper.make_node("Mul", [f"{prefix}_cells_raw", "present"], [f"{prefix}_cells_grid"]),
        onnx.helper.make_node("Mul", [f"{prefix}_cells_grid", f"{prefix}_flag"], [f"{prefix}_cells"]),
        onnx.helper.make_node("Mul", [f"{prefix}_cells", f"{prefix}_chan"], [f"{prefix}_fg"]),
    ]
    return nodes, f"{prefix}_fg", f"{prefix}_flag"


def make_band_gravity_model() -> onnx.ModelProto:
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
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["colored"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["colored"], ["nonzero"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("Cast", ["grid_h"], ["grid_h_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        onnx.helper.make_node("Cast", ["grid_w"], ["grid_w_i"], to=onnx.TensorProto.INT64),
    ]
    h_nodes, h_fg, h_flag = orientation_nodes("h", axis=3)
    v_nodes, v_fg, v_flag = orientation_nodes("v", axis=2)
    nodes += h_nodes + v_nodes
    nodes += [
        onnx.helper.make_node("Add", [h_fg, v_fg], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["fg", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "band_gravity", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> BandGravityResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = BandGravityResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_band_gravity_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return BandGravityResult(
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
    run_dir = args.work_dir / f"band_gravity_{timestamp}"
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
