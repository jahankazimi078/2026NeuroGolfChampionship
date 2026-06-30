#!/usr/bin/env python3
"""Alternating-ray ONNX templates: each marker emits a rightward dashed ray.

Rule family: input nonzero cells are isolated markers (at most one per row);
the output extends a ray from each marker to the right edge of the grid,
alternating between the marker color (even offsets) and a fixed alternate
color (odd offsets). All arithmetic is exact integer math in float32 using
row projections, a column-parity vector, and clipped step masks.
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
class AlternatingRayResult:
    task: int
    status: str
    alt_color: int | None = None
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def detect_rule(examples: list[dict]) -> int | str:
    alt_color: int | None = None
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = i.copy()
        for r in range(i.shape[0]):
            cols = np.flatnonzero(i[r])
            if len(cols) == 0:
                continue
            if len(cols) > 1:
                return "row has multiple markers"
            c = int(cols[0])
            color = int(i[r, c])
            odd_cells = o[r, c + 1 :: 2]
            odd_colors = set(np.unique(odd_cells).tolist())
            if len(odd_colors) != 1:
                return "odd ray cells not a single color"
            a = odd_colors.pop()
            if alt_color is None:
                alt_color = a
            elif alt_color != a:
                return "alternate color varies"
            pred[r, c::2] = color
            pred[r, c + 1 :: 2] = a
        if not np.array_equal(pred, o):
            return "output is not an alternating rightward ray fill"
    if alt_color is None or alt_color in (0,):
        return "could not infer alternate color"
    return alt_color


def make_alternating_ray_model(alt_color: int, marker_channels: set[int]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    for channel in marker_channels:
        chan_mask[0, channel, 0, 0] = 1.0
    onehot_alt = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_alt[0, alt_color, 0, 0] = 1.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    parity = (np.arange(WIDTH, dtype=np.float32) % 2.0).reshape(1, 1, 1, WIDTH)
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_alt, name="onehot_alt"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.arange(WIDTH, dtype=np.float32).reshape(1, 1, 1, WIDTH), name="iota_c"),
        numpy_helper.from_array(parity, name="parity_c"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["marked"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["marked"], ["rowprof"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["marked", "iota_c"], ["col_weighted"]),
        onnx.helper.make_node("ReduceSum", ["col_weighted"], ["marker_col"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["marked", "parity_c"], ["parity_weighted"]),
        onnx.helper.make_node("ReduceSum", ["parity_weighted"], ["marker_parity"], axes=[3], keepdims=1),
        # Right-of-marker step mask: clip(j - marker_col + 1, 0, 1).
        onnx.helper.make_node("Sub", ["iota_c", "marker_col"], ["col_offset"]),
        onnx.helper.make_node("Add", ["col_offset", "one"], ["step_raw"]),
        onnx.helper.make_node("Clip", ["step_raw"], ["step"], min=0.0, max=1.0),
        # Even-offset mask: XNOR of column parity and marker-column parity.
        onnx.helper.make_node("Mul", ["marker_parity", "parity_c"], ["both_odd"]),
        onnx.helper.make_node("Sub", ["one", "marker_parity"], ["pm_even"]),
        onnx.helper.make_node("Sub", ["one", "parity_c"], ["pj_even"]),
        onnx.helper.make_node("Mul", ["pm_even", "pj_even"], ["both_even"]),
        onnx.helper.make_node("Add", ["both_odd", "both_even"], ["even_mask"]),
        # Per-channel rays, clipped to marker rows and the active grid.
        onnx.helper.make_node("Mul", ["step", "rowprof"], ["ray_rows"]),
        onnx.helper.make_node("Mul", ["ray_rows", "present"], ["ray"]),
        onnx.helper.make_node("Mul", ["ray", "even_mask"], ["ray_even"]),
        onnx.helper.make_node("Sub", ["ray", "ray_even"], ["ray_odd"]),
        onnx.helper.make_node("ReduceSum", ["ray_even"], ["ray_even_any"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["ray_odd"], ["ray_odd_any"], axes=[1], keepdims=1),
        # Compose channels: markers keep their color on even offsets, alternate
        # color on odd offsets, background elsewhere.
        onnx.helper.make_node("Mul", ["ray_odd_any", "onehot_alt"], ["alt_channels"]),
        onnx.helper.make_node("Sub", ["present", "ray_even_any"], ["bg_minus_even"]),
        onnx.helper.make_node("Sub", ["bg_minus_even", "ray_odd_any"], ["bg_grid"]),
        onnx.helper.make_node("Mul", ["bg_grid", "onehot_bg"], ["bg_channels"]),
        onnx.helper.make_node("Add", ["ray_even", "alt_channels"], ["fg_channels"]),
        onnx.helper.make_node("Add", ["fg_channels", "bg_channels"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "alternating_ray", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> AlternatingRayResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = AlternatingRayResult(task=task_num, status="unsolved", examples=len(examples))
    detected = detect_rule(examples)
    if isinstance(detected, str):
        result.reason = detected
        return result
    alt_color = detected
    marker_channels = set()
    for ex in examples:
        grid = np.array(ex["input"])
        marker_channels.update(int(c) for c in np.unique(grid) if c != 0)
    if alt_color in marker_channels or 0 in marker_channels:
        result.reason = "alternate color collides with marker colors"
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_alternating_ray_model(alt_color, marker_channels), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return AlternatingRayResult(
        task=task_num,
        status="solved",
        alt_color=alt_color,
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
    run_dir = args.work_dir / f"alternating_ray_{timestamp}"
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
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved alt={result.alt_color} "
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
