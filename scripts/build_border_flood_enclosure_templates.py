#!/usr/bin/env python3
"""Border/hole flood enclosure-classification ONNX templates.

Rule family: line cells partition the grid and every empty cell is
classified by reachability of a masked 4-connected flood fill (lines block,
line color irrelevant):

- variant "border" (task 187): the flood is seeded at the empty cells on the
  border of the active grid. Reached empty cells take one color, enclosed
  empty cells another; non-empty cells are unchanged.
- variant "holes" (task 198): a lattice of full line rows/cols (a line is a
  row/col whose nonzero count exceeds half its extent) has holes. The flood
  is seeded at the empty cells lying on line rows/cols (the holes). Reached
  empty cells take one color, unreached another; the lattice is unchanged.

The flood is 40 synchronous rounds of a 3x3 cross+center Conv Min-masked by
the empty mask (the local maximum needed is 15 rounds).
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
ITERATIONS = 40
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class FloodEnclosureResult:
    task: int
    status: str
    variant: str | None = None
    reached_color: int | None = None
    unreached_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def sync_flood(seed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    flood = np.minimum(seed, mask)
    while True:
        grown = flood.copy()
        grown[1:, :] = np.maximum(grown[1:, :], flood[:-1, :])
        grown[:-1, :] = np.maximum(grown[:-1, :], flood[1:, :])
        grown[:, 1:] = np.maximum(grown[:, 1:], flood[:, :-1])
        grown[:, :-1] = np.maximum(grown[:, :-1], flood[:, 1:])
        grown = np.minimum(grown, mask)
        if np.array_equal(grown, flood):
            return flood
        flood = grown


def reached_mask(grid: np.ndarray, variant: str) -> np.ndarray:
    height, width = grid.shape
    empty = (grid == 0).astype(np.float32)
    if variant == "border":
        seed = empty.copy()
        seed[1:-1, 1:-1] = 0.0
    else:  # holes
        nonzero = grid != 0
        line_rows = 2 * nonzero.sum(axis=1) > width
        line_cols = 2 * nonzero.sum(axis=0) > height
        seed = empty * np.maximum(line_rows[:, None], line_cols[None, :]).astype(np.float32)
    return sync_flood(seed, empty)


def detect_rule(examples: list[dict]) -> tuple[tuple[str, int, int] | None, str]:
    for variant in ("border", "holes"):
        reached_vals: set[int] = set()
        unreached_vals: set[int] = set()
        cached: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        ok = True
        for ex in examples:
            grid, expected = np.array(ex["input"]), np.array(ex["output"])
            if grid.shape != expected.shape:
                return None, "input/output shapes differ"
            empty = grid == 0
            reached = reached_mask(grid, variant) == 1
            reached_vals |= set(expected[empty & reached].tolist())
            unreached_vals |= set(expected[empty & ~reached].tolist())
            cached.append((grid, expected, empty, reached))
        if len(reached_vals) != 1 or len(unreached_vals) != 1:
            continue
        cr, cu = reached_vals.pop(), unreached_vals.pop()
        if cr == 0 or cu == 0 or cr == cu:
            continue
        for grid, expected, empty, reached in cached:
            pred = grid.copy()
            pred[empty & reached] = cr
            pred[empty & ~reached] = cu
            if not np.array_equal(pred, expected):
                ok = False
                break
        if ok:
            return (variant, cr, cu), ""
    return None, "no flood enclosure variant matches"


def make_flood_enclosure_model(variant: str, reached_color: int, unreached_color: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    empty_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    empty_sel[0, 0, 0, 0] = 1.0
    flood_kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    flood_kernel[0, 0, 0, 1] = flood_kernel[0, 0, 1, 0] = flood_kernel[0, 0, 1, 2] = 1.0
    flood_kernel[0, 0, 2, 1] = flood_kernel[0, 0, 1, 1] = 1.0
    # delta = W_delta applied to [reached, empty]:
    #   ch reached_color: +reached; ch unreached_color: empty - reached; ch 0: -empty.
    delta_w = np.zeros((CHANNELS, 2, 1, 1), dtype=np.float32)
    delta_w[reached_color, 0, 0, 0] += 1.0
    delta_w[unreached_color, 0, 0, 0] += -1.0
    delta_w[unreached_color, 1, 0, 0] += 1.0
    delta_w[0, 1, 0, 0] += -1.0
    initializers = [
        numpy_helper.from_array(empty_sel, name="W_empty"),
        numpy_helper.from_array(flood_kernel, name="W_flood"),
        numpy_helper.from_array(delta_w, name="W_delta"),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_empty"], ["empty"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
    ]
    if variant == "border":
        cross = np.zeros((1, 1, 3, 3), dtype=np.float32)
        cross[0, 0, 0, 1] = cross[0, 0, 1, 0] = cross[0, 0, 1, 2] = cross[0, 0, 2, 1] = 1.0
        initializers += [
            numpy_helper.from_array(cross, name="W_cross"),
            numpy_helper.from_array(np.asarray(4.0, dtype=np.float32), name="four"),
        ]
        nodes += [
            onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr_cnt"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Sub", ["four", "nbr_cnt"], ["bnd_raw"]),
            onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd_pos"]),
            onnx.helper.make_node("Mul", ["empty", "bnd_pos"], ["seed_raw"]),
            onnx.helper.make_node("Min", ["empty", "seed_raw"], ["flood_0"]),
        ]
    else:  # holes
        initializers += [
            numpy_helper.from_array(np.asarray(2.0, dtype=np.float32), name="two"),
        ]
        nodes += [
            onnx.helper.make_node("Sub", ["present", "empty"], ["nonzero"]),
            # Grid extents.
            onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
            onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
            onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
            onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
            onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
            onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
            # Line rows: 2 * rowcount(nonzero) - W > 0; line cols likewise.
            onnx.helper.make_node("ReduceSum", ["nonzero"], ["row_cnt"], axes=[3], keepdims=1),
            onnx.helper.make_node("Mul", ["row_cnt", "two"], ["row_cnt2"]),
            onnx.helper.make_node("Sub", ["row_cnt2", "grid_w"], ["line_row_raw"]),
            onnx.helper.make_node("Clip", ["line_row_raw"], ["line_row"], min=0.0, max=1.0),
            onnx.helper.make_node("ReduceSum", ["nonzero"], ["col_cnt"], axes=[2], keepdims=1),
            onnx.helper.make_node("Mul", ["col_cnt", "two"], ["col_cnt2"]),
            onnx.helper.make_node("Sub", ["col_cnt2", "grid_h"], ["line_col_raw"]),
            onnx.helper.make_node("Clip", ["line_col_raw"], ["line_col"], min=0.0, max=1.0),
            # Holes: empty cells on line rows/cols.
            onnx.helper.make_node("Add", ["line_row", "line_col"], ["line_any_raw"]),
            onnx.helper.make_node("Clip", ["line_any_raw"], ["line_any"], min=0.0, max=1.0),
            onnx.helper.make_node("Mul", ["empty", "line_any"], ["flood_0"]),
        ]
    previous = "flood_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node(
                "Conv", [previous, "W_flood"], [f"flood_raw_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            ),
            onnx.helper.make_node("Min", ["empty", f"flood_raw_{idx}"], [f"flood_{idx}"]),
        ]
        previous = f"flood_{idx}"
    nodes += [
        onnx.helper.make_node("Concat", [previous, "empty"], ["flood_empty"], axis=1),
        onnx.helper.make_node("Conv", ["flood_empty", "W_delta"], ["delta"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "border_flood_enclosure", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> FloodEnclosureResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = FloodEnclosureResult(task=task_num, status="unsolved", examples=len(examples))
    detected, reason = detect_rule(examples)
    if detected is None:
        result.reason = reason
        return result
    variant, reached_color, unreached_color = detected
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_flood_enclosure_model(variant, reached_color, unreached_color), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.variant = variant
        result.reason = str(exc)
        return result
    return FloodEnclosureResult(
        task=task_num,
        status="solved",
        variant=variant,
        reached_color=reached_color,
        unreached_color=unreached_color,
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
    run_dir = args.work_dir / f"border_flood_enclosure_{timestamp}"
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
                f"reached={result.reached_color} unreached={result.unreached_color} "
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
