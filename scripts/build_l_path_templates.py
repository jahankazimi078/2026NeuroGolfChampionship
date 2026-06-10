#!/usr/bin/env python3
"""Build ONNX models for L-shaped connector NeuroGolf tasks."""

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
class LPathResult:
    task: int
    template: str
    marker_a: int
    marker_b: int
    draw_color: int
    orientation: str
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0])


def marker_position(grid: list[list[int]], color: int) -> tuple[int, int] | None:
    found = []
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            if value == color:
                found.append((r, c))
                if len(found) > 1:
                    return None
    return found[0] if len(found) == 1 else None


def overlay_l_path(
    grid: list[list[int]],
    marker_a: int,
    marker_b: int,
    draw_color: int,
    orientation: str,
) -> list[list[int]] | None:
    pos_a = marker_position(grid, marker_a)
    pos_b = marker_position(grid, marker_b)
    if pos_a is None or pos_b is None:
        return None
    ar, ac = pos_a
    br, bc = pos_b
    out = [row[:] for row in grid]
    cells: set[tuple[int, int]] = set()
    if orientation == "horizontal_first":
        for c in range(min(ac, bc), max(ac, bc) + 1):
            cells.add((ar, c))
        for r in range(min(ar, br), max(ar, br) + 1):
            cells.add((r, bc))
    elif orientation == "vertical_first":
        for r in range(min(ar, br), max(ar, br) + 1):
            cells.add((r, ac))
        for c in range(min(ac, bc), max(ac, bc) + 1):
            cells.add((br, c))
    else:
        raise ValueError(f"unsupported orientation: {orientation}")
    for r, c in cells:
        if out[r][c] == 0:
            out[r][c] = draw_color
    return out


def match_l_path(data: dict) -> tuple[int, int, int, str] | None:
    examples = data["train"] + data["test"] + data["arc-gen"]
    if any(shape(example["input"]) != shape(example["output"]) for example in examples):
        return None
    input_colors = sorted(
        {
            value
            for example in examples
            for row in example["input"]
            for value in row
            if value != 0
        }
    )
    output_colors = sorted(
        {
            value
            for example in examples
            for row in example["output"]
            for value in row
            if value != 0
        }
    )
    draw_candidates = [color for color in output_colors if color not in input_colors]
    for draw_color in draw_candidates:
        for marker_a in input_colors:
            for marker_b in input_colors:
                if marker_a == marker_b:
                    continue
                for orientation in ("horizontal_first", "vertical_first"):
                    if all(
                        overlay_l_path(example["input"], marker_a, marker_b, draw_color, orientation)
                        == example["output"]
                        for example in examples
                    ):
                        return marker_a, marker_b, draw_color, orientation
    return None


def float_tensor(name: str, values: np.ndarray) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, ng._DATA_TYPE, list(values.shape), values.ravel().tolist())


def marker_weight(name: str, color: int) -> onnx.TensorProto:
    values = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    values[0, color, 0, 0] = 1.0
    return float_tensor(name, values)


def add_binary_union(nodes: list[onnx.NodeProto], left: str, right: str, output: str, prefix: str) -> None:
    nodes.extend(
        [
            onnx.helper.make_node("Add", [left, right], [f"{prefix}_sum"]),
            onnx.helper.make_node("Mul", [left, right], [f"{prefix}_both"]),
            onnx.helper.make_node("Sub", [f"{prefix}_sum", f"{prefix}_both"], [output]),
        ]
    )


def make_l_path_model(marker_a: int, marker_b: int, draw_color: int, orientation: str) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    delta = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    delta[0, 0, 0, 0] = -1.0
    delta[draw_color, 0, 0, 0] = 1.0
    initializers = [
        marker_weight("W_a", marker_a),
        marker_weight("W_b", marker_b),
        marker_weight("W_zero", 0),
        float_tensor("W_prefix_col", np.ones((1, 1, 1, WIDTH), dtype=np.float32)),
        float_tensor("W_prefix_row", np.ones((1, 1, HEIGHT, 1), dtype=np.float32)),
        float_tensor("W_expand_width", np.ones((1, 1, 1, WIDTH), dtype=np.float32)),
        float_tensor("W_expand_height", np.ones((1, 1, HEIGHT, 1), dtype=np.float32)),
        float_tensor("W_delta", delta),
    ]

    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_a"], ["a_mask"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Conv", ["input", "W_b"], ["b_mask"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Conv", ["input", "W_zero"], ["zero_mask"], kernel_shape=[1, 1]),
        onnx.helper.make_node("ReduceSum", ["a_mask"], ["a_row_vec"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["a_mask"], ["a_col_vec"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["b_mask"], ["b_row_vec"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["b_mask"], ["b_col_vec"], axes=[2], keepdims=1),
        onnx.helper.make_node(
            "Conv",
            ["a_col_vec", "W_prefix_col"],
            ["a_col_left"],
            kernel_shape=[1, WIDTH],
            pads=[0, WIDTH - 1, 0, 0],
        ),
        onnx.helper.make_node(
            "Conv",
            ["a_col_vec", "W_prefix_col"],
            ["a_col_right"],
            kernel_shape=[1, WIDTH],
            pads=[0, 0, 0, WIDTH - 1],
        ),
        onnx.helper.make_node(
            "Conv",
            ["b_col_vec", "W_prefix_col"],
            ["b_col_left"],
            kernel_shape=[1, WIDTH],
            pads=[0, WIDTH - 1, 0, 0],
        ),
        onnx.helper.make_node(
            "Conv",
            ["b_col_vec", "W_prefix_col"],
            ["b_col_right"],
            kernel_shape=[1, WIDTH],
            pads=[0, 0, 0, WIDTH - 1],
        ),
        onnx.helper.make_node(
            "Conv",
            ["a_row_vec", "W_prefix_row"],
            ["a_row_top"],
            kernel_shape=[HEIGHT, 1],
            pads=[HEIGHT - 1, 0, 0, 0],
        ),
        onnx.helper.make_node(
            "Conv",
            ["a_row_vec", "W_prefix_row"],
            ["a_row_bottom"],
            kernel_shape=[HEIGHT, 1],
            pads=[0, 0, HEIGHT - 1, 0],
        ),
        onnx.helper.make_node(
            "Conv",
            ["b_row_vec", "W_prefix_row"],
            ["b_row_top"],
            kernel_shape=[HEIGHT, 1],
            pads=[HEIGHT - 1, 0, 0, 0],
        ),
        onnx.helper.make_node(
            "Conv",
            ["b_row_vec", "W_prefix_row"],
            ["b_row_bottom"],
            kernel_shape=[HEIGHT, 1],
            pads=[0, 0, HEIGHT - 1, 0],
        ),
        onnx.helper.make_node("Mul", ["a_col_left", "b_col_right"], ["a_left_b_right"]),
        onnx.helper.make_node("Mul", ["b_col_left", "a_col_right"], ["b_left_a_right"]),
        onnx.helper.make_node("Mul", ["a_row_top", "b_row_bottom"], ["a_top_b_bottom"]),
        onnx.helper.make_node("Mul", ["b_row_top", "a_row_bottom"], ["b_top_a_bottom"]),
    ]
    add_binary_union(nodes, "a_left_b_right", "b_left_a_right", "between_cols_vec", "between_cols")
    add_binary_union(nodes, "a_top_b_bottom", "b_top_a_bottom", "between_rows_vec", "between_rows")
    nodes.extend(
        [
            onnx.helper.make_node(
                "ConvTranspose",
                ["between_cols_vec", "W_expand_height"],
                ["between_cols"],
                kernel_shape=[HEIGHT, 1],
            ),
            onnx.helper.make_node(
                "ConvTranspose",
                ["between_rows_vec", "W_expand_width"],
                ["between_rows"],
                kernel_shape=[1, WIDTH],
            ),
            onnx.helper.make_node(
                "ConvTranspose",
                ["a_row_vec", "W_expand_width"],
                ["a_row_full"],
                kernel_shape=[1, WIDTH],
            ),
            onnx.helper.make_node(
                "ConvTranspose",
                ["b_row_vec", "W_expand_width"],
                ["b_row_full"],
                kernel_shape=[1, WIDTH],
            ),
            onnx.helper.make_node(
                "ConvTranspose",
                ["a_col_vec", "W_expand_height"],
                ["a_col_full"],
                kernel_shape=[HEIGHT, 1],
            ),
            onnx.helper.make_node(
                "ConvTranspose",
                ["b_col_vec", "W_expand_height"],
                ["b_col_full"],
                kernel_shape=[HEIGHT, 1],
            ),
        ]
    )
    horizontal_row = "a_row_full" if orientation == "horizontal_first" else "b_row_full"
    vertical_col = "b_col_full" if orientation == "horizontal_first" else "a_col_full"
    nodes.extend(
        [
            onnx.helper.make_node("Mul", [horizontal_row, "between_cols"], ["horizontal_segment"]),
            onnx.helper.make_node("Mul", [vertical_col, "between_rows"], ["vertical_segment"]),
        ]
    )
    add_binary_union(nodes, "horizontal_segment", "vertical_segment", "path_segment", "path")
    nodes.extend(
        [
            onnx.helper.make_node("Mul", ["path_segment", "zero_mask"], ["path_on_zero"]),
            onnx.helper.make_node("Conv", ["path_on_zero", "W_delta"], ["delta"], kernel_shape=[1, 1]),
            onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
        ]
    )
    graph = onnx.helper.make_graph(nodes, "l_path", [input_info], [output_info], initializers)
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
    run_dir = args.work_dir / f"l_path_templates_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results: list[LPathResult] = []
    for task_path in task_paths:
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        matched = match_l_path(data)
        if matched is None:
            continue
        marker_a, marker_b, draw_color, orientation = matched
        examples = data["train"] + data["test"] + data["arc-gen"]
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_l_path_model(marker_a, marker_b, draw_color, orientation), model_path)
        memory, params, points = verify_model(model_path, examples, task_num)
        result = LPathResult(
            task=task_num,
            template=f"l_path_{orientation}",
            marker_a=marker_a,
            marker_b=marker_b,
            draw_color=draw_color,
            orientation=orientation,
            examples=len(examples),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} {result.template} solved: "
            f"a={marker_a} b={marker_b} draw={draw_color} "
            f"memory={memory} params={params} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No L-path template tasks found.")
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
