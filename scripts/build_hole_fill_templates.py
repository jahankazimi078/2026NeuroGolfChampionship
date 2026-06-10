#!/usr/bin/env python3
"""Build ONNX models for filling enclosed color components."""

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
ITERATIONS = HEIGHT + WIDTH


@dataclass
class HoleFillResult:
    task: int
    template: str
    source_color: int
    draw_color: int
    iterations: int
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def fill_holes(grid: list[list[int]], source_color: int, draw_color: int) -> list[list[int]]:
    height, width = len(grid), len(grid[0])
    output = [row[:] for row in grid]
    seen: set[tuple[int, int]] = set()
    for start_r in range(height):
        for start_c in range(width):
            if grid[start_r][start_c] != source_color or (start_r, start_c) in seen:
                continue
            queue = [(start_r, start_c)]
            seen.add((start_r, start_c))
            component = []
            touches_edge = False
            for r, c in queue:
                component.append((r, c))
                touches_edge = touches_edge or r == 0 or c == 0 or r == height - 1 or c == width - 1
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and grid[nr][nc] == source_color
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            if not touches_edge:
                for r, c in component:
                    output[r][c] = draw_color
    return output


def match_hole_fill(data: dict) -> tuple[int, int] | None:
    examples = data["train"] + data["test"] + data["arc-gen"]
    if any(
        len(example["input"]) != len(example["output"])
        or len(example["input"][0]) != len(example["output"][0])
        for example in examples
    ):
        return None
    input_colors = sorted({value for example in examples for row in example["input"] for value in row})
    output_colors = sorted({value for example in examples for row in example["output"] for value in row})
    for source_color in input_colors:
        for draw_color in output_colors:
            if draw_color == source_color:
                continue
            if all(fill_holes(example["input"], source_color, draw_color) == example["output"] for example in examples):
                return source_color, draw_color
    return None


def float_tensor(name: str, values: np.ndarray) -> onnx.TensorProto:
    return onnx.helper.make_tensor(name, ng._DATA_TYPE, list(values.shape), values.ravel().tolist())


def make_hole_fill_model(source_color: int, draw_color: int, iterations: int = ITERATIONS) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    source_weights = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    source_weights[0, source_color, 0, 0] = 1.0
    active_weights = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    active_neighbors = np.zeros((1, 1, 3, 3), dtype=np.float32)
    active_neighbors[0, 0, 0, 1] = 1.0
    active_neighbors[0, 0, 1, 0] = 1.0
    active_neighbors[0, 0, 1, 2] = 1.0
    active_neighbors[0, 0, 2, 1] = 1.0
    flood_neighbors = active_neighbors.copy()
    flood_neighbors[0, 0, 1, 1] = 1.0
    delta = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    delta[source_color, 0, 0, 0] = -1.0
    delta[draw_color, 0, 0, 0] = 1.0
    initializers = [
        float_tensor("W_source", source_weights),
        float_tensor("W_active", active_weights),
        float_tensor("W_active_neighbors", active_neighbors),
        float_tensor("four", np.asarray([[[[4.0]]]], dtype=np.float32)),
        float_tensor("W_flood", flood_neighbors),
        float_tensor("W_delta", delta),
    ]
    nodes = [
        onnx.helper.make_node("Conv", ["input", "W_source"], ["source_mask"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Conv", ["input", "W_active"], ["active_mask"], kernel_shape=[1, 1]),
        onnx.helper.make_node(
            "Conv",
            ["active_mask", "W_active_neighbors"],
            ["active_neighbor_count"],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
        ),
        onnx.helper.make_node("Sub", ["four", "active_neighbor_count"], ["border_strength_raw"]),
        onnx.helper.make_node("Relu", ["border_strength_raw"], ["border_strength"]),
        onnx.helper.make_node("Mul", ["source_mask", "border_strength"], ["border_seed_raw"]),
        onnx.helper.make_node("Min", ["source_mask", "border_seed_raw"], ["reachable_0"]),
    ]
    previous = "reachable_0"
    for idx in range(1, iterations + 1):
        nodes.extend(
            [
                onnx.helper.make_node(
                    "Conv",
                    [previous, "W_flood"],
                    [f"reachable_raw_{idx}"],
                    kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1],
                ),
                onnx.helper.make_node("Min", ["source_mask", f"reachable_raw_{idx}"], [f"reachable_{idx}"]),
            ]
        )
        previous = f"reachable_{idx}"
    nodes.extend(
        [
            onnx.helper.make_node("Sub", ["source_mask", previous], ["hole_mask_raw"]),
            onnx.helper.make_node("Relu", ["hole_mask_raw"], ["hole_mask"]),
            onnx.helper.make_node("Conv", ["hole_mask", "W_delta"], ["delta"], kernel_shape=[1, 1]),
            onnx.helper.make_node("Add", ["input", "delta"], ["output"]),
        ]
    )
    graph = onnx.helper.make_graph(nodes, "hole_fill", [input_info], [output_info], initializers)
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
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"hole_fill_templates_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results: list[HoleFillResult] = []
    for task_path in task_paths:
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        matched = match_hole_fill(data)
        if matched is None:
            continue
        source_color, draw_color = matched
        examples = data["train"] + data["test"] + data["arc-gen"]
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_hole_fill_model(source_color, draw_color, args.iterations), model_path)
        memory, params, points = verify_model(model_path, examples, task_num)
        result = HoleFillResult(
            task=task_num,
            template="hole_fill",
            source_color=source_color,
            draw_color=draw_color,
            iterations=args.iterations,
            examples=len(examples),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} hole_fill solved: "
            f"source={source_color} draw={draw_color} iterations={args.iterations} "
            f"memory={memory} params={params} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No hole-fill template tasks found.")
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
