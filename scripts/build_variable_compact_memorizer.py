#!/usr/bin/env python3
"""Build compact exact-lookup ONNX models for variable-shape NeuroGolf tasks."""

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
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(ROOT / "scripts"))
import build_compact_memorizer as cm  # noqa: E402


@dataclass
class VariableCompactResult:
    task: int
    status: str
    examples: int
    groups: int = 0
    unique_examples: int = 0
    unique_outputs: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def load_task(path: Path) -> dict:
    return json.loads(path.read_text())


def group_examples(examples: list[dict]) -> tuple[dict[tuple[int, int, int, int], list[dict]], str | None]:
    global_inputs: dict[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] = {}
    groups: dict[tuple[int, int, int, int], list[dict]] = {}
    for example in examples:
        input_key = tuple(tuple(row) for row in example["input"])
        output_key = tuple(tuple(row) for row in example["output"])
        previous = global_inputs.get(input_key)
        if previous is not None and previous != output_key:
            return {}, "same input has conflicting outputs"
        global_inputs[input_key] = output_key
        shape_key = (
            len(example["input"]),
            len(example["input"][0]),
            len(example["output"]),
            len(example["output"][0]),
        )
        groups.setdefault(shape_key, []).append(example)
    deduped_groups = {}
    for shape_key, group in groups.items():
        unique, reason = cm.deduplicate_examples(group)
        if reason is not None:
            return {}, reason
        deduped_groups[shape_key] = unique
    return deduped_groups, None


def add_group_block(
    group_idx: int,
    examples: list[dict],
    shape_key: tuple[int, int, int, int],
    initializers: list[onnx.TensorProto],
    nodes: list[onnx.NodeProto],
) -> str:
    input_height, input_width, output_height, output_width = shape_key
    output_examples, output_ids = cm.unique_output_examples(examples)
    use_output_dedup = len(output_examples) < len(examples)
    active_cells = input_height * input_width

    match_indices_name = f"match_indices_{group_idx}"
    match_shape_name = f"match_shape_{group_idx}"
    thresholds_name = f"thresholds_{group_idx}"
    compact_shape_name = f"compact_output_shape_{group_idx}"
    initializers.extend(
        [
            cm.int64_tensor(match_indices_name, cm.detector_indices(examples)),
            cm.int64_tensor(match_shape_name, [1, len(examples), active_cells]),
            cm.int64_tensor(compact_shape_name, [1, cm.CHANNELS, output_height, output_width]),
            numpy_helper.from_array(
                np.full((len(examples),), active_cells - 1, dtype=np.float32),
                name=thresholds_name,
            ),
        ]
    )
    nodes.extend(
        [
            onnx.helper.make_node("Gather", ["flat", match_indices_name], [f"matched_values_flat_{group_idx}"], axis=1),
            onnx.helper.make_node(
                "Reshape",
                [f"matched_values_flat_{group_idx}", match_shape_name],
                [f"matched_values_{group_idx}"],
            ),
            onnx.helper.make_node("ReduceSum", [f"matched_values_{group_idx}"], [f"correct_{group_idx}"], axes=[2], keepdims=0),
            onnx.helper.make_node("Add", [f"correct_{group_idx}", f"correct_{group_idx}"], [f"twice_correct_{group_idx}"]),
            onnx.helper.make_node(
                "Sub",
                [f"twice_correct_{group_idx}", "total"],
                [f"margin_before_threshold_{group_idx}"],
            ),
            onnx.helper.make_node(
                "Sub",
                [f"margin_before_threshold_{group_idx}", thresholds_name],
                [f"margin_{group_idx}"],
            ),
            onnx.helper.make_node("Relu", [f"margin_{group_idx}"], [f"selector_{group_idx}"]),
        ]
    )
    if use_output_dedup:
        output_ids_name = f"output_ids_{group_idx}"
        output_depth_name = f"output_depth_{group_idx}"
        onehot_values_name = f"onehot_values_{group_idx}"
        w_out_name = f"W_out_{group_idx}"
        initializers.extend(
            [
                cm.int64_tensor(output_ids_name, output_ids),
                cm.int64_tensor(output_depth_name, [len(output_examples)]),
                onnx.helper.make_tensor(onehot_values_name, cm.ng._DATA_TYPE, [2], [0.0, 1.0]),
                numpy_helper.from_array(cm.output_matrix(output_examples, output_height, output_width), name=w_out_name),
            ]
        )
        nodes.extend(
            [
                onnx.helper.make_node("ArgMax", [f"selector_{group_idx}"], [f"best_example_{group_idx}"], axis=1, keepdims=0),
                onnx.helper.make_node("Gather", [output_ids_name, f"best_example_{group_idx}"], [f"best_output_{group_idx}"], axis=0),
                onnx.helper.make_node(
                    "OneHot",
                    [f"best_output_{group_idx}", output_depth_name, onehot_values_name],
                    [f"output_selector_{group_idx}"],
                    axis=-1,
                ),
                onnx.helper.make_node("MatMul", [f"output_selector_{group_idx}", w_out_name], [f"selected_output_flat_{group_idx}"]),
                onnx.helper.make_node("ReduceMax", [f"selector_{group_idx}"], [f"match_strength_{group_idx}"], axes=[1], keepdims=0),
                onnx.helper.make_node(
                    "Mul",
                    [f"selected_output_flat_{group_idx}", f"match_strength_{group_idx}"],
                    [f"compact_output_flat_{group_idx}"],
                ),
            ]
        )
    else:
        w_out_name = f"W_out_{group_idx}"
        initializers.append(numpy_helper.from_array(cm.output_matrix(examples, output_height, output_width), name=w_out_name))
        nodes.append(onnx.helper.make_node("MatMul", [f"selector_{group_idx}", w_out_name], [f"compact_output_flat_{group_idx}"]))

    full_output_name = f"group_output_{group_idx}"
    nodes.extend(
        [
            onnx.helper.make_node(
                "Reshape",
                [f"compact_output_flat_{group_idx}", compact_shape_name],
                [f"compact_output_{group_idx}"],
            ),
            onnx.helper.make_node(
                "Pad",
                [f"compact_output_{group_idx}"],
                [full_output_name],
                mode="constant",
                pads=[0, 0, 0, 0, 0, 0, cm.HEIGHT - output_height, cm.WIDTH - output_width],
                value=0.0,
            ),
        ]
    )
    return full_output_name


def make_variable_model(groups: dict[tuple[int, int, int, int], list[dict]]) -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", cm.ng._DATA_TYPE, cm.ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", cm.ng._DATA_TYPE, cm.ng._GRID_SHAPE)
    initializers = [cm.int64_tensor("shape_flat", [1, cm.FLAT_SIZE])]
    nodes = [
        onnx.helper.make_node("Reshape", ["input", "shape_flat"], ["flat"]),
        onnx.helper.make_node("ReduceSum", ["input"], ["total"], axes=[1, 2, 3], keepdims=0),
    ]
    group_outputs = []
    for group_idx, (shape_key, group) in enumerate(sorted(groups.items())):
        group_outputs.append(add_group_block(group_idx, group, shape_key, initializers, nodes))
    nodes.append(onnx.helper.make_node("Sum", group_outputs, ["output"]))
    graph = onnx.helper.make_graph(nodes, "variable_compact_memorizer", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=cm.ng._IR_VERSION, opset_imports=cm.ng._OPSET_IMPORTS)


def build_task(task_path: Path, model_dir: Path) -> VariableCompactResult:
    task_num = int(task_path.stem.removeprefix("task"))
    examples = cm.relevant_examples(load_task(task_path))
    result = VariableCompactResult(task=task_num, status="skipped", examples=len(examples))
    if not examples:
        result.reason = "no scored examples at or below 30x30"
        return result
    groups, reason = group_examples(examples)
    if reason is not None:
        result.reason = reason
        return result
    if len(groups) <= 1:
        result.reason = "only one shape group"
        return result
    result.groups = len(groups)
    result.unique_examples = sum(len(group) for group in groups.values())
    result.unique_outputs = sum(len(cm.unique_output_examples(group)[0]) for group in groups.values())

    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_variable_model(groups), model_path)
    try:
        memory, params, points = cm.verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return VariableCompactResult(
        task=task_num,
        status="solved",
        examples=len(examples),
        groups=len(groups),
        unique_examples=sum(len(group) for group in groups.values()),
        unique_outputs=sum(len(cm.unique_output_examples(group)[0]) for group in groups.values()),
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
    run_dir = args.work_dir / f"variable_compact_memorizer_{timestamp}"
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
                f"groups={result.groups} unique={result.unique_examples} "
                f"outputs={result.unique_outputs} est_points={result.estimated_points:.3f}",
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
