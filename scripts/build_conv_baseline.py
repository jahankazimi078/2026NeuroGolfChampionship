#!/usr/bin/env python3
"""Build a one-layer convolutional baseline for NeuroGolf tasks.

This script fits per-task ONNX Conv models with shared local kernels. It only
keeps models that exactly match every provided train/test/arc-gen example.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from numpy.lib.stride_tricks import sliding_window_view


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402


CHANNELS = 10
HEIGHT = 30
WIDTH = 30


@dataclass
class TaskResult:
    task: int
    status: str
    kernel_size: int | None = None
    position_channels: bool = False
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    points_estimate: float | None = None
    model_path: str | None = None
    reason: str | None = None


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0])


def is_same_shape_task(data: dict) -> bool:
    examples = data["train"] + data["test"] + data["arc-gen"]
    return all(shape(example["input"]) == shape(example["output"]) for example in examples)


def position_channels() -> np.ndarray:
    features = np.zeros((60, HEIGHT, WIDTH), dtype=np.float32)
    for row in range(HEIGHT):
        features[row, row, :] = 1.0
    for col in range(WIDTH):
        features[HEIGHT + col, :, col] = 1.0
    return features


def examples_to_arrays(examples: list[dict], include_position_channels: bool = False) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    positions = position_channels() if include_position_channels else None
    for example in examples:
        converted = ng.convert_to_numpy(example)
        if converted is None:
            continue
        x = converted["input"][0]
        if positions is not None:
            x = np.concatenate([x, positions], axis=0)
        xs.append(x)
        ys.append(converted["output"][0])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def extract_conv_features(inputs: np.ndarray, kernel_size: int) -> np.ndarray:
    channels = inputs.shape[1]
    pad = kernel_size // 2
    padded = np.pad(inputs, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    windows = sliding_window_view(padded, (kernel_size, kernel_size), axis=(2, 3))
    # [examples, channels, rows, cols, kh, kw] -> [examples*rows*cols, channels*kh*kw]
    windows = np.moveaxis(windows, 1, -3)
    return windows.reshape(-1, channels * kernel_size * kernel_size)


def fit_lstsq_model(inputs: np.ndarray, outputs: np.ndarray, kernel_size: int) -> tuple[np.ndarray, np.ndarray] | None:
    x = extract_conv_features(inputs, kernel_size)
    ones = np.ones((x.shape[0], 1), dtype=np.float32)
    x_aug = np.concatenate([x, ones], axis=1)
    target_active = outputs.transpose(0, 2, 3, 1).reshape(-1, CHANNELS).astype(bool)
    targets = np.where(target_active, 1.0, -1.0).astype(np.float32)
    try:
        coeffs, *_ = np.linalg.lstsq(x_aug, targets, rcond=None)
    except np.linalg.LinAlgError:
        return None
    predicted_active = (x_aug @ coeffs) > 0.0
    if not np.array_equal(predicted_active, target_active):
        return None
    weights = coeffs[:-1].T.reshape(CHANNELS, CHANNELS, kernel_size, kernel_size).astype(np.float32)
    bias = coeffs[-1].astype(np.float32)
    return weights, bias


def make_conv_model(
    weights: np.ndarray,
    bias: np.ndarray,
    kernel_size: int,
    include_position_channels: bool,
) -> onnx.ModelProto:
    x = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    y = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    w = onnx.helper.make_tensor("W", ng._DATA_TYPE, list(weights.shape), weights.ravel().tolist())
    b = onnx.helper.make_tensor("B", ng._DATA_TYPE, list(bias.shape), bias.tolist())
    pad = kernel_size // 2
    initializers = [w, b]
    conv_input = "input"
    nodes = []
    if include_position_channels:
        p = position_channels()[None, :, :, :]
        initializers.append(onnx.helper.make_tensor("P", ng._DATA_TYPE, list(p.shape), p.ravel().tolist()))
        nodes.append(onnx.helper.make_node("Concat", ["input", "P"], ["features"], axis=1))
        conv_input = "features"
    node = onnx.helper.make_node(
        "Conv",
        [conv_input, "W", "B"],
        ["output"],
        kernel_shape=[kernel_size, kernel_size],
        pads=[pad, pad, pad, pad],
    )
    nodes.append(node)
    graph = onnx.helper.make_graph(nodes, "conv_baseline", [x], [y], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[bool, int | None, int | None, float | None, str | None]:
    try:
        sanitized = ng.sanitize_model(onnx.load(model_path))
        if sanitized is None:
            return False, None, None, None, "sanitize_model failed"
        options = onnxruntime.SessionOptions()
        options.enable_profiling = True
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
        session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
        right, wrong, _ = ng.verify_subset(session, examples)
        trace_path = session.end_profiling()
        memory, params = ng.score_network(sanitized, trace_path)
    except Exception as exc:  # noqa: BLE001 - preserve reason for experiment log.
        return False, None, None, None, str(exc)
    if wrong:
        return False, memory, params, None, f"{wrong} examples failed ({right} passed)"
    if memory is None or params is None or memory < 0 or params < 0:
        return False, memory, params, None, "cost measurement failed"
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return True, int(memory), int(params), float(points), None


def build_task(
    task_path: Path,
    out_dir: Path,
    kernel_sizes: list[int],
    include_position_channels: bool,
) -> TaskResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = load_task(task_path)
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = TaskResult(
        task=task_num,
        status="skipped",
        examples=len(examples),
        position_channels=include_position_channels,
    )
    if not is_same_shape_task(data):
        result.reason = "input/output shapes differ"
        return result
    inputs, outputs = examples_to_arrays(examples, include_position_channels=include_position_channels)
    if len(inputs) != len(examples):
        result.reason = "one or more examples exceed 30x30"
        return result
    for kernel_size in kernel_sizes:
        fitted = fit_lstsq_model(inputs, outputs, kernel_size)
        if fitted is None:
            continue
        model = make_conv_model(*fitted, kernel_size, include_position_channels=include_position_channels)
        model_path = out_dir / f"task{task_num:03d}.onnx"
        onnx.save(model, model_path)
        ok, memory, params, points, reason = verify_model(model_path, examples, task_num)
        if ok:
            return TaskResult(
                task=task_num,
                status="solved",
                kernel_size=kernel_size,
                position_channels=include_position_channels,
                examples=len(examples),
                memory=memory,
                params=params,
                points_estimate=points,
                model_path=str(model_path),
            )
        model_path.unlink(missing_ok=True)
        result.reason = reason
    result.status = "unsolved"
    result.reason = result.reason or f"not separable with kernels {kernel_sizes}"
    return result


def create_submission_zip(model_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for model_path in sorted(model_dir.glob("task*.onnx")):
            zf.write(model_path, model_path.name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--submissions-dir", type=Path, default=ROOT / "submissions")
    parser.add_argument("--kernel-sizes", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--position-channels", action="store_true", help="Append absolute row/column indicator channels.")
    parser.add_argument("--limit", type=int, default=0, help="Optional task count limit for quick tests.")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None, help="Optional explicit task ids to scan.")
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"conv_baseline_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    args.submissions_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]
    if args.limit:
        task_paths = task_paths[: args.limit]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir, args.kernel_sizes, args.position_channels)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"k={result.kernel_size} est_points={result.points_estimate:.3f}",
                flush=True,
            )
        else:
            print(f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} {result.status}: {result.reason}", flush=True)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")
    solved = [result for result in results if result.status == "solved"]
    csv_path = None
    zip_path = None
    if solved:
        csv_path = args.submissions_dir / f"submission_{timestamp}.csv"
        csv_path.write_text("task,kernel_size,position_channels,memory,params,estimated_points,model_path\n" + "\n".join(
            f"task{r.task:03d},{r.kernel_size},{r.position_channels},{r.memory},{r.params},{r.points_estimate:.6f},{r.model_path}"
            for r in solved
        ) + "\n")
        zip_path = args.submissions_dir / f"submission_{timestamp}.zip"
        create_submission_zip(model_dir, zip_path)

    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "csv_path": str(csv_path) if csv_path else None,
        "zip_path": str(zip_path) if zip_path else None,
        "tasks_considered": len(results),
        "tasks_solved": len(solved),
        "estimated_public_points_upper_bound": sum(r.points_estimate or 0.0 for r in solved),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
