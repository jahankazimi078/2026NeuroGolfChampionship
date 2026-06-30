#!/usr/bin/env python3
"""Odd-cell ray ONNX templates: the odd-colored cell fires a ray through its object.

Rule family: the input holds one object of color A plus exactly one cell of a
second color B embedded in it. Exactly one 4-neighbor of the B cell is not an
object cell (background or outside the grid); the output paints B on every
background cell along the opposite direction, from the B cell to the grid
edge. The odd color, the direction, and the ray are all computed inside the
graph: the odd channel is `relu(1 - (count - 1)^2)` over per-channel counts,
neighbor checks use 3x3 shift convolutions, and the ray is grown with dilated
shift convolutions (1, 2, 4, 8, 16) so 30 cells are covered in five steps.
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
DIRS = {"right": (0, 1), "left": (0, -1), "down": (1, 0), "up": (-1, 0)}
DILATIONS = (1, 2, 4, 8, 16)


@dataclass
class OddRayResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        H, W = i.shape
        colors, counts = np.unique(i[i != 0], return_counts=True)
        if len(colors) != 2 or 1 not in counts or (counts == 1).sum() != 1:
            return "not exactly one odd cell plus one object color"
        odd_color = int(colors[counts == 1][0])
        obj_color = int(colors[counts != 1][0])
        (orow, ocol), = np.argwhere(i == odd_color)
        empty = [
            d for d in DIRS.values()
            if not (0 <= orow + d[0] < H and 0 <= ocol + d[1] < W)
            or i[orow + d[0], ocol + d[1]] != obj_color
        ]
        if len(empty) != 1:
            return "odd cell does not have exactly one non-object neighbor"
        dr, dc = -empty[0][0], -empty[0][1]
        pred = i.copy()
        r, c = orow + dr, ocol + dc
        while 0 <= r < H and 0 <= c < W:
            if pred[r, c] == 0:
                pred[r, c] = odd_color
            r, c = r + dr, c + dc
        if not np.array_equal(pred, o):
            return "output is not an opposite-direction background ray"
    return None


def shift_kernel(dr: int, dc: int) -> np.ndarray:
    """3x3 conv kernel that moves a mask by (dr, dc) under same-padding."""
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 1 - dr, 1 - dc] = 1.0
    return kernel


def make_odd_ray_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["colored"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["colored"], ["counts"], axes=[2, 3], keepdims=1),
        # One-hot channel selector for the odd color (count == 1).
        onnx.helper.make_node("Sub", ["counts", "one"], ["cnt_off"]),
        onnx.helper.make_node("Mul", ["cnt_off", "cnt_off"], ["cnt_sq"]),
        onnx.helper.make_node("Sub", ["one", "cnt_sq"], ["odd_margin"]),
        onnx.helper.make_node("Relu", ["odd_margin"], ["odd_sel_raw"]),
        onnx.helper.make_node("Mul", ["odd_sel_raw", "chan_mask"], ["odd_sel"]),
        onnx.helper.make_node("Mul", ["input", "odd_sel"], ["odd_chan"]),
        onnx.helper.make_node("ReduceSum", ["odd_chan"], ["odd_mask"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["colored"], ["nonzero"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["nonzero", "odd_mask"], ["obj_mask"]),
    ]
    ray_terms = []
    for name, (dr, dc) in DIRS.items():
        # Moving a mask by +d makes each output cell read its -d neighbor,
        # which is exactly the "behind the odd cell" probe we need here.
        initializers.append(numpy_helper.from_array(shift_kernel(dr, dc), name=f"K_back_{name}"))
        # Neighbor of the odd cell in the OPPOSITE direction (-d): if it is not
        # an object cell, the ray fires along +d.
        nodes += [
            onnx.helper.make_node(
                "Conv", ["obj_mask", f"K_back_{name}"], [f"obj_at_back_{name}"],
                kernel_shape=[3, 3], pads=[1, 1, 1, 1],
            ),
            onnx.helper.make_node("Mul", [f"obj_at_back_{name}", "odd_mask"], [f"back_hit_{name}"]),
            onnx.helper.make_node("ReduceSum", [f"back_hit_{name}"], [f"s_back_{name}"], keepdims=1),
            onnx.helper.make_node("Sub", ["one", f"s_back_{name}"], [f"fire_{name}"]),
        ]
        trail = "odd_mask"
        for dilation in DILATIONS:
            initializers.append(
                numpy_helper.from_array(shift_kernel(dr, dc), name=f"K_{name}_{dilation}"))
            nodes += [
                onnx.helper.make_node(
                    "Conv", [trail, f"K_{name}_{dilation}"], [f"t_{name}_{dilation}_shift"],
                    kernel_shape=[3, 3], pads=[dilation, dilation, dilation, dilation],
                    dilations=[dilation, dilation],
                ),
                onnx.helper.make_node(
                    "Add", [trail, f"t_{name}_{dilation}_shift"], [f"t_{name}_{dilation}_sum"]),
                onnx.helper.make_node(
                    "Clip", [f"t_{name}_{dilation}_sum"], [f"t_{name}_{dilation}"], min=0.0, max=1.0),
            ]
            trail = f"t_{name}_{dilation}"
        nodes.append(onnx.helper.make_node("Mul", [trail, f"fire_{name}"], [f"ray_{name}"]))
        ray_terms.append(f"ray_{name}")
    nodes += [
        onnx.helper.make_node("Add", [ray_terms[0], ray_terms[1]], ["ray_01"]),
        onnx.helper.make_node("Add", [ray_terms[2], ray_terms[3]], ["ray_23"]),
        onnx.helper.make_node("Add", ["ray_01", "ray_23"], ["ray_all"]),
        # Paint only background cells inside the active grid.
        onnx.helper.make_node("Sub", ["present", "nonzero"], ["bg_mask"]),
        onnx.helper.make_node("Mul", ["ray_all", "bg_mask"], ["painted"]),
        onnx.helper.make_node("Mul", ["painted", "odd_sel"], ["painted_chan"]),
        onnx.helper.make_node("Mul", ["painted", "onehot_bg"], ["painted_bg"]),
        onnx.helper.make_node("Add", ["input", "painted_chan"], ["with_ray"]),
        onnx.helper.make_node("Sub", ["with_ray", "painted_bg"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "odd_ray", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> OddRayResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = OddRayResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_odd_ray_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return OddRayResult(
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
    run_dir = args.work_dir / f"odd_ray_{timestamp}"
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
