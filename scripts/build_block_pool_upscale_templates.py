#!/usr/bin/env python3
"""Build ONNX models for 2x2 block-pool then 4x4 upscale tasks."""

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
BLOCK = 2
SCALE = 4


@dataclass
class BlockPoolUpscaleResult:
    task: int
    template: str
    input_height: int
    input_width: int
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def transform(grid: list[list[int]]) -> list[list[int]] | None:
    height, width = len(grid), len(grid[0])
    if height % BLOCK or width % BLOCK:
        return None
    out_height = height // BLOCK * SCALE
    out_width = width // BLOCK * SCALE
    if out_height > HEIGHT or out_width > WIDTH:
        return None
    output = [[0 for _ in range(out_width)] for _ in range(out_height)]
    for block_r in range(height // BLOCK):
        for block_c in range(width // BLOCK):
            values = [
                grid[r][c]
                for r in range(block_r * BLOCK, (block_r + 1) * BLOCK)
                for c in range(block_c * BLOCK, (block_c + 1) * BLOCK)
                if grid[r][c] != 0
            ]
            if len(values) > 1:
                return None
            value = values[0] if values else 0
            for r in range(block_r * SCALE, (block_r + 1) * SCALE):
                for c in range(block_c * SCALE, (block_c + 1) * SCALE):
                    output[r][c] = value
    return output


def match_block_pool_upscale(data: dict) -> tuple[int, int] | None:
    examples = data["train"] + data["test"] + data["arc-gen"]
    dims = {(len(example["input"]), len(example["input"][0])) for example in examples}
    if len(dims) != 1:
        return None
    height, width = next(iter(dims))
    for example in examples:
        if transform(example["input"]) != example["output"]:
            return None
    return height, width


def float_tensor(name: str, values: np.ndarray) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, ng._DATA_TYPE, list(values.shape), values.ravel().tolist())


def make_block_pool_upscale_model(input_height: int, input_width: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    down = np.ones((CHANNELS, 1, BLOCK, BLOCK), dtype=np.float32)
    down[0, :, :, :] = 0.0
    low_mask = np.zeros((1, 1, HEIGHT // BLOCK, WIDTH // BLOCK), dtype=np.float32)
    low_mask[:, :, : input_height // BLOCK, : input_width // BLOCK] = 1.0
    zero_project = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    zero_project[0, 0, 0, 0] = 1.0
    up = np.ones((CHANNELS, 1, SCALE, SCALE), dtype=np.float32)
    crop = (HEIGHT // BLOCK) * SCALE - HEIGHT
    initializers = [
        float_tensor("W_down", down),
        float_tensor("low_mask", low_mask),
        float_tensor("W_zero_project", zero_project),
        float_tensor("W_up", up),
    ]
    nodes = [
        onnx.helper.make_node(
            "Conv",
            ["input", "W_down"],
            ["down_nonzero"],
            group=CHANNELS,
            kernel_shape=[BLOCK, BLOCK],
            strides=[BLOCK, BLOCK],
        ),
        onnx.helper.make_node("ReduceSum", ["down_nonzero"], ["presence"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["low_mask", "presence"], ["zero_low"]),
        onnx.helper.make_node("Conv", ["zero_low", "W_zero_project"], ["zero_channels"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["down_nonzero", "zero_channels"], ["low_grid"]),
        onnx.helper.make_node(
            "ConvTranspose",
            ["low_grid", "W_up"],
            ["output"],
            group=CHANNELS,
            kernel_shape=[SCALE, SCALE],
            strides=[SCALE, SCALE],
            pads=[0, 0, crop, crop],
        ),
    ]
    graph = onnx.helper.make_graph(nodes, "block_pool_upscale", [input_info], [output_info], initializers)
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
    run_dir = args.work_dir / f"block_pool_upscale_templates_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results: list[BlockPoolUpscaleResult] = []
    for task_path in task_paths:
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        matched = match_block_pool_upscale(data)
        if matched is None:
            continue
        input_height, input_width = matched
        examples = data["train"] + data["test"] + data["arc-gen"]
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_block_pool_upscale_model(input_height, input_width), model_path)
        memory, params, points = verify_model(model_path, examples, task_num)
        result = BlockPoolUpscaleResult(
            task=task_num,
            template="block_pool_2x2_upscale_4x4",
            input_height=input_height,
            input_width=input_width,
            examples=len(examples),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} block_pool_upscale solved: "
            f"input={input_height}x{input_width} "
            f"memory={memory} params={params} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No block-pool upscale template tasks found.")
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
