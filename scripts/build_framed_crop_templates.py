#!/usr/bin/env python3
"""Build ONNX models for framed-crop NeuroGolf tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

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
FLAT_SIZE = CHANNELS * HEIGHT * WIDTH
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass(frozen=True)
class CropCandidate:
    mode: str
    row: int
    col: int
    height: int
    width: int
    frame_color: int


@dataclass
class FramedCropResult:
    task: int
    status: str
    template: str | None = None
    examples: int = 0
    candidates: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def relevant_examples(data: dict) -> list[dict]:
    return [
        example
        for example in data["train"] + data["test"] + data["arc-gen"]
        if ng.convert_to_numpy(example) is not None
    ]


def crop_grid(grid: list[list[int]], row: int, col: int, height: int, width: int) -> list[list[int]]:
    return [input_row[col : col + width] for input_row in grid[row : row + height]]


def rectangle_border_cells(row: int, col: int, height: int, width: int) -> list[tuple[int, int]]:
    cells = []
    for out_col in range(col, col + width):
        cells.append((row, out_col))
        if height > 1:
            cells.append((row + height - 1, out_col))
    for out_row in range(row + 1, row + height - 1):
        cells.append((out_row, col))
        if width > 1:
            cells.append((out_row, col + width - 1))
    return sorted(set(cells))


def uniform_color(grid: list[list[int]], cells: list[tuple[int, int]]) -> int | None:
    if not cells:
        return None
    values = [grid[row][col] for row, col in cells]
    color = values[0]
    if color == 0 or any(value != color for value in values):
        return None
    return color


def candidates_for_example(example: dict) -> dict[str, list[CropCandidate]]:
    input_grid = example["input"]
    output_grid = example["output"]
    out_height = len(output_grid)
    out_width = len(output_grid[0])
    in_height = len(input_grid)
    in_width = len(input_grid[0])
    by_mode = {"include_frame": [], "inside_frame": []}

    for row in range(in_height - out_height + 1):
        for col in range(in_width - out_width + 1):
            if crop_grid(input_grid, row, col, out_height, out_width) != output_grid:
                continue

            include_color = uniform_color(
                input_grid,
                rectangle_border_cells(row, col, out_height, out_width),
            )
            if include_color is not None:
                by_mode["include_frame"].append(
                    CropCandidate("include_frame", row, col, out_height, out_width, include_color)
                )

            if row > 0 and col > 0 and row + out_height < in_height and col + out_width < in_width:
                inside_color = uniform_color(
                    input_grid,
                    rectangle_border_cells(row - 1, col - 1, out_height + 2, out_width + 2),
                )
                if inside_color is not None:
                    by_mode["inside_frame"].append(
                        CropCandidate("inside_frame", row, col, out_height, out_width, inside_color)
                    )
    return by_mode


def match_framed_crop(examples: list[dict]) -> tuple[str, list[CropCandidate]] | None:
    # Prefer the outside-frame rule when both are technically true for a few examples.
    for mode in ("inside_frame", "include_frame"):
        candidates = []
        for example in examples:
            example_candidates = candidates_for_example(example)[mode]
            if not example_candidates:
                break
            candidates.extend(example_candidates)
        else:
            return mode, sorted(set(candidates), key=lambda item: (item.row, item.col, item.height, item.width, item.frame_color))
    return None


def int64_tensor(name: str, values: list[int]) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, onnx.TensorProto.INT64, [len(values)], values)


def float_tensor(name: str, values: list[float]) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, ng._DATA_TYPE, [len(values)], values)


def one_hot_flat_index(color: int, row: int, col: int) -> int:
    return (color * HEIGHT + row) * WIDTH + col


def frame_cells(candidate: CropCandidate) -> list[tuple[int, int]]:
    if candidate.mode == "include_frame":
        return rectangle_border_cells(candidate.row, candidate.col, candidate.height, candidate.width)
    if candidate.mode == "inside_frame":
        return rectangle_border_cells(
            candidate.row - 1,
            candidate.col - 1,
            candidate.height + 2,
            candidate.width + 2,
        )
    raise ValueError(f"unsupported candidate mode: {candidate.mode}")


def make_framed_crop_model(candidates: list[CropCandidate]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    initializers = [
        int64_tensor("shape_flat", [1, FLAT_SIZE]),
        int64_tensor("selector_shape", [1, 1, 1, 1]),
        int64_tensor("axes", [0, 1, 2, 3]),
    ]
    nodes = [onnx.helper.make_node("Reshape", ["input", "shape_flat"], ["flat"])]
    gated_outputs = []

    for idx, candidate in enumerate(candidates):
        border_indices = [
            one_hot_flat_index(candidate.frame_color, row, col)
            for row, col in frame_cells(candidate)
        ]
        initializers.extend(
            [
                int64_tensor(f"match_indices_{idx}", border_indices),
                float_tensor(f"threshold_{idx}", [float(len(border_indices) - 1)]),
                int64_tensor(f"starts_{idx}", [0, 0, candidate.row, candidate.col]),
                int64_tensor(f"ends_{idx}", [1, CHANNELS, candidate.row + candidate.height, candidate.col + candidate.width]),
            ]
        )
        nodes.extend(
            [
                onnx.helper.make_node("Gather", ["flat", f"match_indices_{idx}"], [f"frame_values_{idx}"], axis=1),
                onnx.helper.make_node("ReduceSum", [f"frame_values_{idx}"], [f"frame_score_{idx}"], axes=[1], keepdims=0),
                onnx.helper.make_node("Sub", [f"frame_score_{idx}", f"threshold_{idx}"], [f"margin_{idx}"]),
                onnx.helper.make_node("Relu", [f"margin_{idx}"], [f"selector_{idx}"]),
                onnx.helper.make_node("Reshape", [f"selector_{idx}", "selector_shape"], [f"selector_grid_{idx}"]),
                onnx.helper.make_node("Slice", ["input", f"starts_{idx}", f"ends_{idx}", "axes"], [f"crop_{idx}"]),
                onnx.helper.make_node(
                    "Pad",
                    [f"crop_{idx}"],
                    [f"padded_{idx}"],
                    mode="constant",
                    pads=[0, 0, 0, 0, 0, 0, HEIGHT - candidate.height, WIDTH - candidate.width],
                    value=0.0,
                ),
                onnx.helper.make_node("Mul", [f"padded_{idx}", f"selector_grid_{idx}"], [f"gated_{idx}"]),
            ]
        )
        gated_outputs.append(f"gated_{idx}")

    nodes.append(onnx.helper.make_node("Sum", gated_outputs, ["output"]))
    graph = onnx.helper.make_graph(nodes, "framed_crop", [input_info], [output_info], initializers)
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


def build_task(task_path: Path, model_dir: Path) -> FramedCropResult:
    task_num = int(task_path.stem.removeprefix("task"))
    examples = relevant_examples(load_task(task_path))
    matched = match_framed_crop(examples)
    if matched is None:
        return FramedCropResult(task=task_num, status="skipped", examples=len(examples), reason="no consistent framed-crop rule")
    mode, candidates = matched
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_framed_crop_model(candidates), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        return FramedCropResult(
            task=task_num,
            status="failed",
            template=mode,
            examples=len(examples),
            candidates=len(candidates),
            reason=str(exc),
        )
    return FramedCropResult(
        task=task_num,
        status="solved",
        template=mode,
        examples=len(examples),
        candidates=len(candidates),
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
    run_dir = args.work_dir / f"framed_crop_templates_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results = []
    for task_path in task_paths:
        result = build_task(task_path, model_dir)
        results.append(result)
        if result.status == "solved":
            print(
                f"task{result.task:03d} {result.template} solved "
                f"candidates={result.candidates} est_points={result.estimated_points:.3f}",
                flush=True,
            )
        else:
            print(f"task{result.task:03d} {result.status}: {result.reason}", flush=True)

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
