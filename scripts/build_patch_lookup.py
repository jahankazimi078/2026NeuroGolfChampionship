#!/usr/bin/env python3
"""Build local patch-lookup ONNX models for same-shape NeuroGolf tasks."""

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
class PatchLookupResult:
    task: int
    status: str
    kernel_size: int | None = None
    examples: int = 0
    patterns: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0])


def is_same_shape_task(data: dict) -> bool:
    examples = data["train"] + data["test"] + data["arc-gen"]
    return all(shape(example["input"]) == shape(example["output"]) for example in examples)


def examples_to_arrays(examples: list[dict]) -> tuple[np.ndarray, np.ndarray] | None:
    xs, ys = [], []
    for example in examples:
        converted = ng.convert_to_numpy(example)
        if converted is None:
            return None
        xs.append(converted["input"][0])
        ys.append(converted["output"][0])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def output_class(output: np.ndarray, row: int, col: int) -> int | None:
    active = np.flatnonzero(output[:, row, col] == 1.0)
    if len(active) == 0:
        return None
    if len(active) == 1:
        return int(active[0])
    raise ValueError("output cell has multiple active colors")


def patch_key(input_grid: np.ndarray, row: int, col: int, kernel_size: int) -> tuple[tuple[int, int, int], ...]:
    pad = kernel_size // 2
    cells = []
    for dr in range(-pad, pad + 1):
        rr = row + dr
        for dc in range(-pad, pad + 1):
            cc = col + dc
            if rr < 0 or rr >= HEIGHT or cc < 0 or cc >= WIDTH:
                continue
            active = np.flatnonzero(input_grid[:, rr, cc] == 1.0)
            if len(active) == 0:
                continue
            if len(active) != 1:
                raise ValueError("input cell is not one-hot")
            cells.append((int(active[0]), dr + pad, dc + pad))
    return tuple(cells)


def learn_patch_map(
    inputs: np.ndarray,
    outputs: np.ndarray,
    kernel_size: int,
) -> tuple[dict[tuple[tuple[int, int, int], ...], int | None], str | None]:
    mapping: dict[tuple[tuple[int, int, int], ...], int | None] = {}
    for input_grid, output_grid in zip(inputs, outputs, strict=True):
        for row in range(HEIGHT):
            for col in range(WIDTH):
                try:
                    key = patch_key(input_grid, row, col, kernel_size)
                    value = output_class(output_grid, row, col)
                except ValueError as exc:
                    return {}, str(exc)
                previous = mapping.get(key)
                if key in mapping and previous != value:
                    return {}, "same patch maps to conflicting outputs"
                mapping[key] = value
    return mapping, None


def make_patch_lookup_model(
    mapping: dict[tuple[tuple[int, int, int], ...], int | None],
    kernel_size: int,
) -> onnx.ModelProto:
    patterns = list(mapping.items())
    pattern_count = len(patterns)
    detector_weights = np.zeros((pattern_count, CHANNELS, kernel_size, kernel_size), dtype=np.float32)
    thresholds = np.zeros((pattern_count, 1, 1), dtype=np.float32)
    projection = np.zeros((CHANNELS, pattern_count, 1, 1), dtype=np.float32)
    for pattern_idx, (key, value) in enumerate(patterns):
        for color, row, col in key:
            detector_weights[pattern_idx, color, row, col] = 1.0
        thresholds[pattern_idx, 0, 0] = float(len(key) - 1)
        if value is not None:
            projection[value, pattern_idx, 0, 0] = 1.0

    total_weights = np.ones((1, CHANNELS, kernel_size, kernel_size), dtype=np.float32)
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    pad = kernel_size // 2
    initializers = [
        numpy_helper.from_array(detector_weights, name="W_match"),
        numpy_helper.from_array(total_weights, name="W_total"),
        numpy_helper.from_array(thresholds, name="thresholds"),
        numpy_helper.from_array(projection, name="W_out"),
    ]
    nodes = [
        onnx.helper.make_node(
            "Conv",
            ["input", "W_match"],
            ["correct"],
            kernel_shape=[kernel_size, kernel_size],
            pads=[pad, pad, pad, pad],
        ),
        onnx.helper.make_node(
            "Conv",
            ["input", "W_total"],
            ["total"],
            kernel_shape=[kernel_size, kernel_size],
            pads=[pad, pad, pad, pad],
        ),
        onnx.helper.make_node("Add", ["correct", "correct"], ["twice_correct"]),
        onnx.helper.make_node("Sub", ["twice_correct", "total"], ["margin_before_threshold"]),
        onnx.helper.make_node("Sub", ["margin_before_threshold", "thresholds"], ["margin"]),
        onnx.helper.make_node("Relu", ["margin"], ["selector"]),
        onnx.helper.make_node("Conv", ["selector", "W_out"], ["output"], kernel_shape=[1, 1]),
    ]
    graph = onnx.helper.make_graph(nodes, "patch_lookup", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path, kernel_sizes: list[int]) -> PatchLookupResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = load_task(task_path)
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = PatchLookupResult(task=task_num, status="skipped", examples=len(examples))
    if not is_same_shape_task(data):
        result.reason = "input/output shapes differ"
        return result
    arrays = examples_to_arrays(examples)
    if arrays is None:
        result.reason = "one or more examples exceed 30x30"
        return result
    inputs, outputs = arrays
    for kernel_size in kernel_sizes:
        mapping, reason = learn_patch_map(inputs, outputs, kernel_size)
        if reason is not None:
            result.status = "unsolved"
            result.reason = reason
            continue
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_patch_lookup_model(mapping, kernel_size), model_path)
        try:
            memory, params, points = verify_model(model_path, examples, task_num)
        except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
            model_path.unlink(missing_ok=True)
            result.status = "failed"
            result.kernel_size = kernel_size
            result.patterns = len(mapping)
            result.reason = str(exc)
            continue
        return PatchLookupResult(
            task=task_num,
            status="solved",
            kernel_size=kernel_size,
            examples=len(examples),
            patterns=len(mapping),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
    result.status = result.status if result.status != "skipped" else "unsolved"
    result.reason = result.reason or f"not deterministic with kernels {kernel_sizes}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    parser.add_argument("--kernel-sizes", type=int, nargs="+", default=[1, 3])
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"patch_lookup_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir, args.kernel_sizes)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"k={result.kernel_size} patterns={result.patterns} est_points={result.estimated_points:.3f}",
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
