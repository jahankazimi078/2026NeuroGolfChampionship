#!/usr/bin/env python3
"""Diagonal-X ONNX templates: a single dot fires rays along all four diagonals.

Rule family: the input contains exactly one nonzero cell; the output paints
the dot's color along all four diagonal directions out to the grid edges.
The rays are grown with dilated diagonal shift convolutions (1, 2, 4, 8, 16)
and painted only over background cells inside the active grid, so the model
generalizes to any dot position and any dot color.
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
DIAGONALS = {"dr": (1, 1), "dl": (1, -1), "ur": (-1, 1), "ul": (-1, -1)}
DILATIONS = (1, 2, 4, 8, 16)


@dataclass
class DiagXResult:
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
        nz = np.argwhere(i != 0)
        if len(nz) != 1:
            return "input does not have exactly one nonzero cell"
        r0, c0 = nz[0]
        color = int(i[r0, c0])
        pred = i.copy()
        for dr, dc in DIAGONALS.values():
            r, c = r0 + dr, c0 + dc
            while 0 <= r < H and 0 <= c < W:
                pred[r, c] = color
                r, c = r + dr, c + dc
        if not np.array_equal(pred, o):
            return "output is not a four-diagonal ray fill"
    return None


def shift_kernel(dr: int, dc: int) -> np.ndarray:
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0, 1 - dr, 1 - dc] = 1.0
    return kernel


def make_diag_x_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
    ]
    nodes = [
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["colored"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["colored"], ["dot_mask"], axes=[1], keepdims=1),
        # Channel selector of the dot color (the only nonzero channel).
        onnx.helper.make_node("ReduceSum", ["colored"], ["chan_sel_raw"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["chan_sel_raw"], ["chan_sel"], min=0.0, max=1.0),
    ]
    trail_terms = []
    for name, (dr, dc) in DIAGONALS.items():
        trail = "dot_mask"
        for dilation in DILATIONS:
            initializers.append(numpy_helper.from_array(shift_kernel(dr, dc), name=f"K_{name}_{dilation}"))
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
        trail_terms.append(trail)
    nodes += [
        onnx.helper.make_node("Add", [trail_terms[0], trail_terms[1]], ["trail_01"]),
        onnx.helper.make_node("Add", [trail_terms[2], trail_terms[3]], ["trail_23"]),
        onnx.helper.make_node("Add", ["trail_01", "trail_23"], ["trail_raw"]),
        onnx.helper.make_node("Clip", ["trail_raw"], ["trail"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "dot_mask"], ["bg_mask"]),
        onnx.helper.make_node("Mul", ["trail", "bg_mask"], ["painted"]),
        onnx.helper.make_node("Mul", ["painted", "chan_sel"], ["painted_chan"]),
        onnx.helper.make_node("Mul", ["painted", "onehot_bg"], ["painted_bg"]),
        onnx.helper.make_node("Add", ["input", "painted_chan"], ["with_rays"]),
        onnx.helper.make_node("Sub", ["with_rays", "painted_bg"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "diag_x", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> DiagXResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = DiagXResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_diag_x_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return DiagXResult(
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
    run_dir = args.work_dir / f"diag_x_{timestamp}"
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
