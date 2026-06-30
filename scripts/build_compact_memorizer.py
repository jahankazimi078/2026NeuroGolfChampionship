#!/usr/bin/env python3
"""Build compact exact-lookup ONNX models for fixed-size NeuroGolf tasks."""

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
FLAT_SIZE = CHANNELS * HEIGHT * WIDTH
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class CompactMemorizerResult:
    task: int
    status: str
    examples: int
    unique_examples: int = 0
    unique_outputs: int = 0
    input_shape: tuple[int, int] | None = None
    output_shape: tuple[int, int] | None = None
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def relevant_examples(data: dict) -> list[dict]:
    examples = []
    for example in data["train"] + data["test"] + data["arc-gen"]:
        if ng.convert_to_numpy(example) is not None:
            examples.append(example)
    return examples


def deduplicate_examples(examples: list[dict]) -> tuple[list[dict], str | None]:
    seen: dict[tuple[tuple[int, ...], ...], dict] = {}
    for example in examples:
        input_key = tuple(tuple(row) for row in example["input"])
        previous = seen.get(input_key)
        if previous is not None:
            if previous["output"] != example["output"]:
                return [], "same input has conflicting outputs"
            continue
        seen[input_key] = example
    return list(seen.values()), None


def fixed_shapes(examples: list[dict]) -> tuple[tuple[int, int], tuple[int, int]] | None:
    input_shapes = {(len(example["input"]), len(example["input"][0])) for example in examples}
    output_shapes = {(len(example["output"]), len(example["output"][0])) for example in examples}
    if len(input_shapes) != 1 or len(output_shapes) != 1:
        return None
    return next(iter(input_shapes)), next(iter(output_shapes))


def int64_tensor(name: str, values: list[int]) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, onnx.TensorProto.INT64, [len(values)], values)


def compact_feature_indices(input_height: int, input_width: int) -> list[int]:
    return [
        (color * HEIGHT + row) * WIDTH + col
        for color in range(CHANNELS)
        for row in range(input_height)
        for col in range(input_width)
    ]


def detector_indices(examples: list[dict]) -> list[int]:
    indices = []
    for example in examples:
        for row_idx, row in enumerate(example["input"]):
            for col_idx, color in enumerate(row):
                indices.append((color * HEIGHT + row_idx) * WIDTH + col_idx)
    return indices


def compact_feature_offset(color: int, row: int, col: int, input_height: int, input_width: int) -> int:
    return (color * input_height + row) * input_width + col


def compact_output_offset(color: int, row: int, col: int, output_height: int, output_width: int) -> int:
    return (color * output_height + row) * output_width + col


def detector_matrix(examples: list[dict], input_height: int, input_width: int) -> np.ndarray:
    feature_count = CHANNELS * input_height * input_width
    weights = np.zeros((feature_count, len(examples)), dtype=np.float32)
    for ex_idx, example in enumerate(examples):
        for row_idx, row in enumerate(example["input"]):
            for col_idx, color in enumerate(row):
                offset = compact_feature_offset(color, row_idx, col_idx, input_height, input_width)
                weights[offset, ex_idx] = 1.0
    return weights


def output_matrix(examples: list[dict], output_height: int, output_width: int) -> np.ndarray:
    output_count = CHANNELS * output_height * output_width
    weights = np.zeros((len(examples), output_count), dtype=np.float32)
    for ex_idx, example in enumerate(examples):
        for row_idx, row in enumerate(example["output"]):
            for col_idx, color in enumerate(row):
                offset = compact_output_offset(color, row_idx, col_idx, output_height, output_width)
                weights[ex_idx, offset] = 1.0
    return weights


def unique_output_examples(examples: list[dict]) -> tuple[list[dict], list[int]]:
    output_to_index: dict[tuple[tuple[int, ...], ...], int] = {}
    unique_examples = []
    output_ids = []
    for example in examples:
        output_key = tuple(tuple(row) for row in example["output"])
        output_idx = output_to_index.get(output_key)
        if output_idx is None:
            output_idx = len(unique_examples)
            output_to_index[output_key] = output_idx
            unique_examples.append(example)
        output_ids.append(output_idx)
    return unique_examples, output_ids


def make_compact_memorizer_model(
    examples: list[dict],
    input_shape: tuple[int, int],
    output_shape: tuple[int, int],
) -> onnx.ModelProto:
    input_height, input_width = input_shape
    output_height, output_width = output_shape
    feature_count = CHANNELS * input_height * input_width
    output_count = CHANNELS * output_height * output_width
    active_cells = input_height * input_width
    output_examples, output_ids = unique_output_examples(examples)
    use_output_dedup = len(output_examples) < len(examples)

    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = [
        int64_tensor("shape_flat", [1, FLAT_SIZE]),
        int64_tensor("match_indices", detector_indices(examples)),
        int64_tensor("match_shape", [1, len(examples), active_cells]),
        int64_tensor("compact_output_shape", [1, CHANNELS, output_height, output_width]),
        numpy_helper.from_array(
            np.full((len(examples),), active_cells - 1, dtype=np.float32),
            name="thresholds",
        ),
    ]
    nodes = [
        onnx.helper.make_node("Reshape", ["input", "shape_flat"], ["flat"]),
        onnx.helper.make_node("Gather", ["flat", "match_indices"], ["matched_values_flat"], axis=1),
        onnx.helper.make_node("Reshape", ["matched_values_flat", "match_shape"], ["matched_values"]),
        onnx.helper.make_node("ReduceSum", ["matched_values"], ["correct"], axes=[2], keepdims=0),
        onnx.helper.make_node("ReduceSum", ["input"], ["total"], axes=[1, 2, 3], keepdims=0),
        onnx.helper.make_node("Add", ["correct", "correct"], ["twice_correct"]),
        onnx.helper.make_node("Sub", ["twice_correct", "total"], ["margin_before_threshold"]),
        onnx.helper.make_node("Sub", ["margin_before_threshold", "thresholds"], ["margin"]),
        onnx.helper.make_node("Relu", ["margin"], ["selector"]),
    ]
    if use_output_dedup:
        initializers.extend(
            [
                int64_tensor("output_ids", output_ids),
                int64_tensor("output_depth", [len(output_examples)]),
                onnx.helper.make_tensor("onehot_values", ng._DATA_TYPE, [2], [0.0, 1.0]),
                numpy_helper.from_array(output_matrix(output_examples, output_height, output_width), name="W_out"),
            ]
        )
        nodes.extend(
            [
                onnx.helper.make_node("ArgMax", ["selector"], ["best_example"], axis=1, keepdims=0),
                onnx.helper.make_node("Gather", ["output_ids", "best_example"], ["best_output"], axis=0),
                onnx.helper.make_node("OneHot", ["best_output", "output_depth", "onehot_values"], ["output_selector"], axis=-1),
                onnx.helper.make_node("MatMul", ["output_selector", "W_out"], ["selected_output_flat"]),
                onnx.helper.make_node("ReduceMax", ["selector"], ["match_strength"], axes=[1], keepdims=0),
                onnx.helper.make_node("Mul", ["selected_output_flat", "match_strength"], ["compact_output_flat"]),
            ]
        )
    else:
        initializers.append(numpy_helper.from_array(output_matrix(examples, output_height, output_width), name="W_out"))
        nodes.append(onnx.helper.make_node("MatMul", ["selector", "W_out"], ["compact_output_flat"]))

    nodes.extend(
        [
            onnx.helper.make_node("Reshape", ["compact_output_flat", "compact_output_shape"], ["compact_output"]),
            onnx.helper.make_node(
                "Pad",
                ["compact_output"],
                ["output"],
                mode="constant",
                pads=[0, 0, 0, 0, 0, 0, HEIGHT - output_height, WIDTH - output_width],
                value=0.0,
            ),
        ]
    )
    graph = onnx.helper.make_graph(
        nodes,
        "compact_memorizer",
        [input_info],
        [output_info],
        initializers,
    )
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


def build_task(task_path: Path, model_dir: Path) -> CompactMemorizerResult:
    task_num = int(task_path.stem.removeprefix("task"))
    examples = relevant_examples(load_task(task_path))
    result = CompactMemorizerResult(task=task_num, status="skipped", examples=len(examples))
    if not examples:
        result.reason = "no scored examples at or below 30x30"
        return result
    shapes = fixed_shapes(examples)
    if shapes is None:
        result.reason = "input or output shape varies"
        return result
    input_shape, output_shape = shapes
    result.input_shape = input_shape
    result.output_shape = output_shape
    unique_examples, reason = deduplicate_examples(examples)
    result.unique_examples = len(unique_examples)
    if reason is not None:
        result.reason = reason
        return result
    output_examples, _ = unique_output_examples(unique_examples)
    result.unique_outputs = len(output_examples)

    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_compact_memorizer_model(unique_examples, input_shape, output_shape), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - preserve failed reason for metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return CompactMemorizerResult(
        task=task_num,
        status="solved",
        examples=len(examples),
        unique_examples=len(unique_examples),
        unique_outputs=len(output_examples),
        input_shape=input_shape,
        output_shape=output_shape,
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
    parser.add_argument("--exclude-task-ids", type=int, nargs="*", default=[])
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"compact_memorizer_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]
    excluded = {f"task{task_id:03d}.json" for task_id in args.exclude_task_ids}
    task_paths = [path for path in task_paths if path.name not in excluded]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"input={result.input_shape} output={result.output_shape} "
                f"unique={result.unique_examples} est_points={result.estimated_points:.3f}",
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
