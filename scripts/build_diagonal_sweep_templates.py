#!/usr/bin/env python3
"""Build ONNX models for diagonal row-sweep NeuroGolf tasks."""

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


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402


CHANNELS = 10
HEIGHT = 30
WIDTH = 30


@dataclass
class DiagonalSweepResult:
    task: int
    template: str
    row_width: int
    max_scale: int
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def render_diagonal_sweep(row: list[int], scale: int) -> list[list[int]]:
    size = len(row) * scale
    output = [[0 for _ in range(size)] for _ in range(size)]
    for r in range(size):
        start = size - 1 - r
        for offset, value in enumerate(row):
            c = start + offset
            if 0 <= c < size:
                output[r][c] = value
    return output


def nonzero_count(row: list[int]) -> int:
    return sum(1 for value in row if value != 0)


def match_diagonal_sweep(data: dict) -> tuple[int, int] | None:
    examples = data["train"] + data["test"] + data["arc-gen"]
    widths = {len(example["input"][0]) for example in examples if len(example["input"]) == 1}
    if len(widths) != 1 or len(widths) != len({len(example["input"][0]) for example in examples}):
        return None
    row_width = next(iter(widths))
    if row_width <= 0:
        return None
    max_scale = min(min(HEIGHT, WIDTH) // row_width, row_width)
    if max_scale < 1:
        return None
    for example in examples:
        if len(example["input"]) != 1:
            return None
        row = example["input"][0]
        scale = nonzero_count(row)
        if scale < 1 or scale > max_scale:
            return None
        if render_diagonal_sweep(row, scale) != example["output"]:
            return None
    return row_width, max_scale


def float_tensor(name: str, values: np.ndarray) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, ng._DATA_TYPE, list(values.shape), values.ravel().tolist())


def make_diagonal_sweep_model(row_width: int, max_scale: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    nonzero_weights = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    nonzero_weights[0, 0, 0, 0] = 0.0
    channel_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    channel_mask[:, 0, :, :] = 0.0
    row_mask = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
    row_mask[:, :, 0, :row_width] = 1.0
    zero_project = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    zero_project[0, 0, 0, 0] = 1.0
    initializers = [
        float_tensor("W_nonzero", nonzero_weights),
        float_tensor("channel_mask", channel_mask),
        float_tensor("row_mask", row_mask),
        float_tensor("one_scalar", np.asarray([[[[1.0]]]], dtype=np.float32)),
        float_tensor("W_zero_project", zero_project),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_nonzero"], ["nonzero_mask"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["nonzero_mask"], ["nonzero_count"], axes=[1, 2, 3], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "channel_mask"], ["nonzero_channels"]),
        onnx.helper.make_node("Mul", ["nonzero_channels", "row_mask"], ["active_row"]),
    ]
    gated = []
    for scale in range(1, max_scale + 1):
        size = row_width * scale
        diag = np.zeros((CHANNELS, 1, size, size), dtype=np.float32)
        for channel in range(CHANNELS):
            for r in range(size):
                diag[channel, 0, r, size - 1 - r] = 1.0
        square_mask = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
        square_mask[:, :, :size, :size] = 1.0
        initializers.extend(
            [
                float_tensor(f"W_diag_{scale}", diag),
                float_tensor(f"square_mask_{scale}", square_mask),
                float_tensor(f"target_{scale}", np.asarray([[[[float(scale)]]]], dtype=np.float32)),
            ]
        )
        nodes.extend(
            [
                onnx.helper.make_node(
                    "ConvTranspose",
                    ["active_row", f"W_diag_{scale}"],
                    [f"diag_raw_{scale}"],
                    group=CHANNELS,
                    kernel_shape=[size, size],
                    pads=[0, 0, size - 1, size - 1],
                ),
                onnx.helper.make_node("Mul", [f"diag_raw_{scale}", f"square_mask_{scale}"], [f"diag_{scale}"]),
                onnx.helper.make_node("ReduceSum", [f"diag_{scale}"], [f"presence_{scale}"], axes=[1], keepdims=1),
                onnx.helper.make_node("Sub", [f"square_mask_{scale}", f"presence_{scale}"], [f"zero_mask_{scale}"]),
                onnx.helper.make_node(
                    "Conv",
                    [f"zero_mask_{scale}", "W_zero_project"],
                    [f"zero_bg_{scale}"],
                    kernel_shape=[1, 1],
                ),
                onnx.helper.make_node("Add", [f"diag_{scale}", f"zero_bg_{scale}"], [f"candidate_{scale}"]),
                onnx.helper.make_node("Sub", ["nonzero_count", f"target_{scale}"], [f"delta_{scale}"]),
                onnx.helper.make_node("Abs", [f"delta_{scale}"], [f"abs_delta_{scale}"]),
                onnx.helper.make_node("Sub", ["one_scalar", f"abs_delta_{scale}"], [f"selector_margin_{scale}"]),
                onnx.helper.make_node("Relu", [f"selector_margin_{scale}"], [f"selector_{scale}"]),
                onnx.helper.make_node("Mul", [f"candidate_{scale}", f"selector_{scale}"], [f"gated_{scale}"]),
            ]
        )
        gated.append(f"gated_{scale}")
    nodes.append(onnx.helper.make_node("Sum", gated, ["output"]))
    graph = onnx.helper.make_graph(nodes, "diagonal_sweep", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"diagonal_sweep_templates_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results: list[DiagonalSweepResult] = []
    for task_path in task_paths:
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        matched = match_diagonal_sweep(data)
        if matched is None:
            continue
        row_width, max_scale = matched
        examples = data["train"] + data["test"] + data["arc-gen"]
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_diagonal_sweep_model(row_width, max_scale), model_path)
        memory, params, points = verify_model(model_path, examples, task_num)
        result = DiagonalSweepResult(
            task=task_num,
            template="diagonal_sweep",
            row_width=row_width,
            max_scale=max_scale,
            examples=len(examples),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} diagonal_sweep solved: "
            f"row_width={row_width} max_scale={max_scale} "
            f"memory={memory} params={params} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No diagonal-sweep template tasks found.")
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")
    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "tasks_solved": len(results),
        "estimated_points": sum(result.estimated_points for result in results),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
