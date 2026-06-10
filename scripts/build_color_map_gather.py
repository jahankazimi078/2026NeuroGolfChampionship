#!/usr/bin/env python3
"""Build low-cost Gather models for deterministic one-to-one color maps."""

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


@dataclass
class GatherResult:
    task: int
    template: str
    color_map: dict[int, int]
    examples: int
    memory: int
    params: int
    estimated_points: float
    model_path: str


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def detect_one_to_one_color_map(data: dict) -> dict[int, int] | None:
    examples = data["train"] + data["test"] + data["arc-gen"]
    mapping: dict[int, int] = {}
    for example in examples:
        input_grid = example["input"]
        output_grid = example["output"]
        if len(input_grid) != len(output_grid) or len(input_grid[0]) != len(output_grid[0]):
            return None
        for r, row in enumerate(input_grid):
            for c, input_color in enumerate(row):
                output_color = output_grid[r][c]
                previous = mapping.get(input_color)
                if previous is not None and previous != output_color:
                    return None
                mapping[input_color] = output_color
    inverse: dict[int, int] = {}
    for input_color, output_color in mapping.items():
        previous = inverse.get(output_color)
        if previous is not None and previous != input_color:
            return None
        inverse[output_color] = input_color
    return mapping


def make_gather_model(mapping: dict[int, int]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    active_inputs = set(mapping)
    null_input = next((color for color in range(10) if color not in active_inputs), 0)
    inverse = {output_color: input_color for input_color, output_color in mapping.items()}
    indices = [inverse.get(output_color, null_input) for output_color in range(10)]
    idx = onnx.helper.make_tensor("indices", onnx.TensorProto.INT64, [10], indices)
    node = onnx.helper.make_node("Gather", ["input", "indices"], ["output"], axis=1)
    graph = onnx.helper.make_graph([node], "gather_color_map", [input_info], [output_info], [idx])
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
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"color_map_gather_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for task_path in sorted(args.data_dir.glob("task*.json")):
        task_num = int(task_path.stem.removeprefix("task"))
        data = load_task(task_path)
        mapping = detect_one_to_one_color_map(data)
        if mapping is None:
            continue
        examples = data["train"] + data["test"] + data["arc-gen"]
        model_path = model_dir / f"task{task_num:03d}.onnx"
        onnx.save(make_gather_model(mapping), model_path)
        memory, params, points = verify_model(model_path, examples, task_num)
        result = GatherResult(
            task=task_num,
            template="gather_color_map",
            color_map=mapping,
            examples=len(examples),
            memory=memory,
            params=params,
            estimated_points=points,
            model_path=str(model_path),
        )
        results.append(result)
        print(
            f"task{task_num:03d} gather color-map solved: "
            f"memory={memory} params={params} est_points={points:.3f}",
            flush=True,
        )

    if not results:
        raise SystemExit("No one-to-one color-map tasks found.")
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
