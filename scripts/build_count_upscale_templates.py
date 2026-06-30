#!/usr/bin/env python3
"""Build ONNX models for upscaling by the number of nonzero input cells."""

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
class CountUpscaleResult:
    task: int
    template: str
    input_height: int
    input_width: int
    max_scale: int
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def upscale(grid: list[list[int]], scale: int) -> list[list[int]]:
    return [[value for value in row for _ in range(scale)] for row in grid for _ in range(scale)]


def nonzero_count(grid: list[list[int]]) -> int:
    return sum(1 for row in grid for value in row if value != 0)


def match_count_upscale(data: dict) -> tuple[int, int, int] | None:
    examples = data["train"] + data["test"] + data["arc-gen"]
    dims = {(len(example["input"]), len(example["input"][0])) for example in examples}
    if len(dims) != 1:
        return None
    height, width = next(iter(dims))
    if height <= 0 or width <= 0:
        return None
    max_scale = min(HEIGHT // height, WIDTH // width)
    if max_scale < 1:
        return None
    for example in examples:
        scale = nonzero_count(example["input"])
        if scale < 1 or scale > max_scale:
            return None
        if upscale(example["input"], scale) != example["output"]:
            return None
    return height, width, max_scale


def float_tensor(name: str, values: np.ndarray) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, ng._DATA_TYPE, list(values.shape), values.ravel().tolist())


def make_count_upscale_model(max_scale: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    nonzero_weights = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    nonzero_weights[0, 0, 0, 0] = 0.0
    initializers = [
        float_tensor("W_nonzero", nonzero_weights),
        float_tensor("one", np.asarray([[[[1.0]]]], dtype=np.float32)),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_nonzero"], ["nonzero_mask"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["nonzero_mask"], ["nonzero_count"], axes=[1, 2, 3], keepdims=1),
    ]
    gated = []
    for scale in range(1, max_scale + 1):
        weights = np.ones((CHANNELS, 1, scale, scale), dtype=np.float32)
        initializers.extend(
            [
                float_tensor(f"W_up_{scale}", weights),
                float_tensor(f"target_{scale}", np.asarray([[[[float(scale)]]]], dtype=np.float32)),
            ]
        )
        crop = HEIGHT * (scale - 1)
        nodes.extend(
            [
                onnx.helper.make_node(
                    "ConvTranspose",
                    ["input", f"W_up_{scale}"],
                    [f"up_{scale}"],
                    group=CHANNELS,
                    kernel_shape=[scale, scale],
                    strides=[scale, scale],
                    pads=[0, 0, crop, crop],
                ),
                onnx.helper.make_node("Sub", ["nonzero_count", f"target_{scale}"], [f"delta_{scale}"]),
                onnx.helper.make_node("Abs", [f"delta_{scale}"], [f"abs_delta_{scale}"]),
                onnx.helper.make_node("Sub", ["one", f"abs_delta_{scale}"], [f"selector_margin_{scale}"]),
                onnx.helper.make_node("Relu", [f"selector_margin_{scale}"], [f"selector_{scale}"]),
                onnx.helper.make_node("Mul", [f"up_{scale}", f"selector_{scale}"], [f"gated_{scale}"]),
            ]
        )
        gated.append(f"gated_{scale}")
    nodes.append(onnx.helper.make_node("Sum", gated, ["output"]))
    graph = onnx.helper.make_graph(nodes, "count_upscale", [input_info], [output_info], initializers)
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
    run_dir = args.work_dir / f"count_upscale_templates_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results: list[CountUpscaleResult] = []
    for task_path in task_paths:
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        matched = match_count_upscale(data)
        if matched is None:
            continue
        height, width, max_scale = matched
        examples = data["train"] + data["test"] + data["arc-gen"]
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_count_upscale_model(max_scale), model_path)
        memory, params, points = verify_model(model_path, examples, task_num)
        result = CountUpscaleResult(
            task=task_num,
            template="count_upscale",
            input_height=height,
            input_width=width,
            max_scale=max_scale,
            examples=len(examples),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} count_upscale solved: "
            f"input={height}x{width} max_scale={max_scale} "
            f"memory={memory} params={params} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No count-upscale template tasks found.")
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
