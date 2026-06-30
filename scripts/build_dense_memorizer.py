#!/usr/bin/env python3
"""Build dense exact-lookup ONNX models for small NeuroGolf tasks."""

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
class MemorizerResult:
    task: int
    status: str
    examples: int
    unique_examples: int = 0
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


def active_cells(grid: list[list[int]]) -> int:
    return len(grid) * len(grid[0])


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


def output_vector(grid: list[list[int]]) -> np.ndarray:
    out = np.zeros((FLAT_SIZE,), dtype=np.float32)
    for row_idx, row in enumerate(grid):
        for col_idx, color in enumerate(row):
            out[(color * HEIGHT + row_idx) * WIDTH + col_idx] = 1.0
    return out


def detector_matrix(examples: list[dict]) -> np.ndarray:
    weights = np.zeros((FLAT_SIZE, len(examples)), dtype=np.float32)
    for ex_idx, example in enumerate(examples):
        for row_idx, row in enumerate(example["input"]):
            for col_idx, color in enumerate(row):
                weights[(color * HEIGHT + row_idx) * WIDTH + col_idx, ex_idx] = 1.0
    return weights


def output_matrix(examples: list[dict]) -> np.ndarray:
    weights = np.zeros((len(examples), FLAT_SIZE), dtype=np.float32)
    for ex_idx, example in enumerate(examples):
        weights[ex_idx] = output_vector(example["output"])
    return weights


def make_memorizer_model(examples: list[dict]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    in_weights = numpy_helper.from_array(detector_matrix(examples), name="W_in")
    out_weights = numpy_helper.from_array(output_matrix(examples), name="W_out")
    thresholds = numpy_helper.from_array(
        np.array([active_cells(example["input"]) - 1 for example in examples], dtype=np.float32),
        name="thresholds",
    )
    flat_shape = onnx.helper.make_tensor("flat_shape", onnx.TensorProto.INT64, [2], [1, FLAT_SIZE])
    grid_shape = onnx.helper.make_tensor("grid_shape", onnx.TensorProto.INT64, [4], ng._GRID_SHAPE)

    nodes = [
        onnx.helper.make_node("Reshape", ["input", "flat_shape"], ["flat"]),
        onnx.helper.make_node("MatMul", ["flat", "W_in"], ["correct"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["total"], axes=[1, 2, 3], keepdims=0),
        onnx.helper.make_node("Add", ["correct", "correct"], ["twice_correct"]),
        onnx.helper.make_node("Sub", ["twice_correct", "total"], ["margin_before_threshold"]),
        onnx.helper.make_node("Sub", ["margin_before_threshold", "thresholds"], ["margin"]),
        onnx.helper.make_node("Relu", ["margin"], ["selector"]),
        onnx.helper.make_node("MatMul", ["selector", "W_out"], ["output_flat"]),
        onnx.helper.make_node("Reshape", ["output_flat", "grid_shape"], ["output"]),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "dense_memorizer",
        [input_info],
        [output_info],
        [in_weights, out_weights, thresholds, flat_shape, grid_shape],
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


def build_task(task_path: Path, model_dir: Path, max_examples: int) -> MemorizerResult:
    task_num = int(task_path.stem.removeprefix("task"))
    examples = relevant_examples(load_task(task_path))
    result = MemorizerResult(task=task_num, status="skipped", examples=len(examples))
    if not examples:
        result.reason = "no scored examples at or below 30x30"
        return result
    unique_examples, reason = deduplicate_examples(examples)
    result.unique_examples = len(unique_examples)
    if reason is not None:
        result.reason = reason
        return result
    if len(unique_examples) > max_examples:
        result.reason = f"{len(unique_examples)} unique examples exceeds max {max_examples}"
        return result

    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_memorizer_model(unique_examples), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return MemorizerResult(
        task=task_num,
        status="solved",
        examples=len(examples),
        unique_examples=len(unique_examples),
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    parser.add_argument("--exclude-task-ids", type=int, nargs="*", default=[])
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"dense_memorizer_{timestamp}"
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
        result = build_task(task_path, model_dir, args.max_examples)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"examples={result.examples} unique={result.unique_examples} "
                f"est_points={result.estimated_points:.3f}",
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
