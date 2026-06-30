#!/usr/bin/env python3
"""Build ONNX models for simple geometric NeuroGolf templates."""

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
class GeometryResult:
    task: int
    template: str
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def upscale(grid: list[list[int]], scale: int) -> list[list[int]]:
    out = []
    for row in grid:
        expanded = []
        for value in row:
            expanded.extend([value] * scale)
        for _ in range(scale):
            out.append(expanded[:])
    return out


def transpose_grid(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid)]


def flip_grid(grid: list[list[int]], axis: str) -> list[list[int]]:
    if axis == "h":
        return [row[::-1] for row in grid]
    if axis == "v":
        return grid[::-1]
    raise ValueError(f"unsupported flip axis: {axis}")


def rotate_grid(grid: list[list[int]], degrees: int) -> list[list[int]]:
    if degrees == 180:
        return [row[::-1] for row in grid[::-1]]
    if degrees == 270:
        return [list(row) for row in zip(*grid)][::-1]
    raise ValueError(f"unsupported rotation: {degrees}")


def crop_grid(grid: list[list[int]], row: int, col: int, height: int, width: int) -> list[list[int]]:
    return [input_row[col : col + width] for input_row in grid[row : row + height]]


def fixed_crop_match(examples: list[dict]) -> tuple[int, int, int, int] | None:
    candidates: set[tuple[int, int, int, int]] | None = None
    for example in examples:
        input_grid = example["input"]
        output_grid = example["output"]
        out_height, out_width = len(output_grid), len(output_grid[0])
        in_height, in_width = len(input_grid), len(input_grid[0])
        current = set()
        for row in range(in_height - out_height + 1):
            for col in range(in_width - out_width + 1):
                if crop_grid(input_grid, row, col, out_height, out_width) == output_grid:
                    current.add((row, col, out_height, out_width))
        candidates = current if candidates is None else candidates & current
        if not candidates:
            return None
    if not candidates:
        return None
    return sorted(candidates)[0]


def match_template(data: dict) -> tuple[str, dict] | None:
    examples = data["train"] + data["test"] + data["arc-gen"]
    for scale in (2, 3):
        if all(upscale(example["input"], scale) == example["output"] for example in examples):
            return f"upscale_{scale}x{scale}", {"scale": scale}
    if all(transpose_grid(example["input"]) == example["output"] for example in examples):
        return "transpose", {}
    for axis in ("h", "v"):
        if all(flip_grid(example["input"], axis) == example["output"] for example in examples):
            dims = sorted({(len(example["input"]), len(example["input"][0])) for example in examples})
            cell_counts = {height * width for height, width in dims}
            if len(cell_counts) == len(dims):
                return f"flip_{axis}_by_size", {"axis": axis, "dims": dims}
    for degrees in (180, 270):
        if all(rotate_grid(example["input"], degrees) == example["output"] for example in examples):
            dims = {(len(example["input"]), len(example["input"][0])) for example in examples}
            if len(dims) == 1:
                h, w = next(iter(dims))
                return f"rotate_{degrees}_{h}x{w}", {"degrees": degrees, "height": h, "width": w}
    crop = fixed_crop_match(examples)
    if crop is not None:
        row, col, height, width = crop
        return f"crop_{row}_{col}_{height}x{width}", {"row": row, "col": col, "height": height, "width": width}
    return None


def make_upscale_model(scale: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    weights = np.ones((CHANNELS, 1, scale, scale), dtype=np.float32)
    w = onnx.helper.make_tensor("W", ng._DATA_TYPE, list(weights.shape), weights.ravel().tolist())
    crop = HEIGHT * (scale - 1)
    node = onnx.helper.make_node(
        "ConvTranspose",
        ["input", "W"],
        ["output"],
        group=CHANNELS,
        kernel_shape=[scale, scale],
        strides=[scale, scale],
        pads=[0, 0, crop, crop],
    )
    graph = onnx.helper.make_graph([node], f"upscale_{scale}", [input_info], [output_info], [w])
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def int64_tensor(name: str, values: list[int]) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, onnx.TensorProto.INT64, [len(values)], values)


def make_transpose_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    node = onnx.helper.make_node("Transpose", ["input"], ["output"], perm=[0, 1, 3, 2])
    graph = onnx.helper.make_graph([node], "transpose", [input_info], [output_info], [])
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def float_tensor(name: str, values: list[float]) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, ng._DATA_TYPE, [len(values)], values)


def spatial_permutation_indices(height: int, width: int, degrees: int) -> list[int]:
    indices = list(range(HEIGHT * WIDTH))
    for out_r in range(height):
        for out_c in range(width):
            if degrees == 180:
                in_r, in_c = height - 1 - out_r, width - 1 - out_c
            elif degrees == 270:
                in_r, in_c = out_c, width - 1 - out_r
            else:
                raise ValueError(f"unsupported rotation: {degrees}")
            indices[out_r * WIDTH + out_c] = in_r * WIDTH + in_c
    return indices


def spatial_flip_indices(height: int, width: int, axis: str) -> list[int]:
    indices = list(range(HEIGHT * WIDTH))
    for out_r in range(height):
        for out_c in range(width):
            if axis == "h":
                in_r, in_c = out_r, width - 1 - out_c
            elif axis == "v":
                in_r, in_c = height - 1 - out_r, out_c
            else:
                raise ValueError(f"unsupported flip axis: {axis}")
            indices[out_r * WIDTH + out_c] = in_r * WIDTH + in_c
    return indices


def spatial_crop_indices(row: int, col: int, height: int, width: int) -> list[int]:
    indices = [0 for _ in range(HEIGHT * WIDTH)]
    for out_r in range(height):
        for out_c in range(width):
            in_r, in_c = row + out_r, col + out_c
            indices[out_r * WIDTH + out_c] = in_r * WIDTH + in_c
    return indices


def crop_mask(height: int, width: int) -> list[float]:
    values = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
    values[:, :, :height, :width] = 1.0
    return values.ravel().tolist()


def make_spatial_permutation_model(height: int, width: int, degrees: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    shape_flat = int64_tensor("shape_flat", [1, CHANNELS, HEIGHT * WIDTH])
    shape_grid = int64_tensor("shape_grid", ng._GRID_SHAPE)
    indices = int64_tensor("indices", spatial_permutation_indices(height, width, degrees))
    nodes = [
        onnx.helper.make_node("Reshape", ["input", "shape_flat"], ["flat"]),
        onnx.helper.make_node("Gather", ["flat", "indices"], ["permuted_flat"], axis=2),
        onnx.helper.make_node("Reshape", ["permuted_flat", "shape_grid"], ["output"]),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        f"rotate_{degrees}_{height}x{width}",
        [input_info],
        [output_info],
        [shape_flat, shape_grid, indices],
    )
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def make_crop_model(row: int, col: int, height: int, width: int) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    shape_flat = int64_tensor("shape_flat", [1, CHANNELS, HEIGHT * WIDTH])
    shape_grid = int64_tensor("shape_grid", ng._GRID_SHAPE)
    indices = int64_tensor("indices", spatial_crop_indices(row, col, height, width))
    mask = onnx.helper.make_tensor("mask", ng._DATA_TYPE, [1, 1, HEIGHT, WIDTH], crop_mask(height, width))
    nodes = [
        onnx.helper.make_node("Reshape", ["input", "shape_flat"], ["flat"]),
        onnx.helper.make_node("Gather", ["flat", "indices"], ["cropped_flat"], axis=2),
        onnx.helper.make_node("Reshape", ["cropped_flat", "shape_grid"], ["cropped_grid"]),
        onnx.helper.make_node("Mul", ["cropped_grid", "mask"], ["output"]),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        f"crop_{row}_{col}_{height}x{width}",
        [input_info],
        [output_info],
        [shape_flat, shape_grid, indices, mask],
    )
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def make_size_gated_flip_model(axis: str, dims: list[tuple[int, int]]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = [
        int64_tensor("shape_flat", [1, CHANNELS, HEIGHT * WIDTH]),
        int64_tensor("shape_grid", ng._GRID_SHAPE),
        int64_tensor("shape_selector", [1, 1, 1]),
        float_tensor("one", [1.0]),
    ]
    nodes = [
        onnx.helper.make_node("Reshape", ["input", "shape_flat"], ["flat"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["total_active"], axes=[1, 2, 3], keepdims=0),
    ]
    gated_outputs = []
    for idx, (height, width) in enumerate(dims):
        target_name = f"target_{idx}"
        indices_name = f"indices_{idx}"
        initializers.append(float_tensor(target_name, [float(height * width)]))
        initializers.append(int64_tensor(indices_name, spatial_flip_indices(height, width, axis)))
        nodes.extend(
            [
                onnx.helper.make_node("Sub", ["total_active", target_name], [f"delta_{idx}"]),
                onnx.helper.make_node("Abs", [f"delta_{idx}"], [f"abs_delta_{idx}"]),
                onnx.helper.make_node("Sub", ["one", f"abs_delta_{idx}"], [f"selector_margin_{idx}"]),
                onnx.helper.make_node("Relu", [f"selector_margin_{idx}"], [f"selector_{idx}"]),
                onnx.helper.make_node("Reshape", [f"selector_{idx}", "shape_selector"], [f"selector_grid_{idx}"]),
                onnx.helper.make_node("Gather", ["flat", indices_name], [f"flipped_{idx}"], axis=2),
                onnx.helper.make_node("Mul", [f"flipped_{idx}", f"selector_grid_{idx}"], [f"gated_{idx}"]),
            ]
        )
        gated_outputs.append(f"gated_{idx}")
    nodes.append(onnx.helper.make_node("Sum", gated_outputs, ["output_flat"]))
    nodes.append(onnx.helper.make_node("Reshape", ["output_flat", "shape_grid"], ["output"]))
    graph = onnx.helper.make_graph(nodes, f"flip_{axis}_by_size", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def make_model(template: str, params: dict) -> onnx.ModelProto:
    if template.startswith("upscale_"):
        return make_upscale_model(params["scale"])
    if template == "transpose":
        return make_transpose_model()
    if template.startswith("flip_"):
        return make_size_gated_flip_model(params["axis"], params["dims"])
    if template.startswith("crop_"):
        return make_crop_model(params["row"], params["col"], params["height"], params["width"])
    if template.startswith("rotate_"):
        return make_spatial_permutation_model(params["height"], params["width"], params["degrees"])
    raise ValueError(f"unknown template: {template}")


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
    run_dir = args.work_dir / f"geometric_templates_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    results = []
    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    for task_path in task_paths:
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        matched = match_template(data)
        if matched is None:
            continue
        template, params = matched
        examples = data["train"] + data["test"] + data["arc-gen"]
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_model(template, params), model_path)
        memory, params_count, points = verify_model(model_path, examples, task_num)
        result = GeometryResult(
            task=task_num,
            template=template,
            examples=len(examples),
            memory=memory,
            params=params_count,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} {template} solved: "
            f"memory={memory} params={params_count} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No geometric template tasks found.")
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
