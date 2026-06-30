#!/usr/bin/env python3
"""Fold provable ONNX arithmetic no-ops and build a NeuroGolf artifact."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(ROOT / "scripts"))
from build_public_artifact_submission import TASK_NAMES, validate_task  # noqa: E402


@dataclass
class ReportRow:
    task: str
    status: str
    current_cost: int
    final_cost: int
    current_points: float
    final_points: float
    delta_points: float
    folded_add: int
    folded_sub: int
    folded_mul: int
    folded_div: int
    folded_sum: int
    pruned_nodes: int
    pruned_initializers: int
    error: str = ""


def point_score(cost: int) -> float:
    return max(1.0, 25.0 - math.log(max(1.0, float(cost))))


def load_current_costs(path: Path) -> dict[str, tuple[int, float]]:
    costs: dict[str, tuple[int, float]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            task = row["task"]
            cost_key = "measured_cost" if row.get("measured_cost") else "cost"
            points_key = "measured_points" if row.get("measured_points") else "estimated_points"
            costs[task] = (int(float(row[cost_key])), float(row[points_key]))
    missing = sorted({name.removesuffix(".onnx") for name in TASK_NAMES} - set(costs))
    if missing:
        raise ValueError(f"current CSV missing {len(missing)} tasks: {missing[:5]}")
    return costs


def tensor_info(graph: onnx.GraphProto) -> dict[str, tuple[int, tuple[int, ...]]]:
    info: dict[str, tuple[int, tuple[int, ...]]] = {}
    for value in list(graph.input) + list(graph.value_info) + list(graph.output):
        if not value.type.HasField("tensor_type"):
            continue
        tensor_type = value.type.tensor_type
        if not tensor_type.HasField("shape"):
            continue
        shape = []
        complete = True
        for dim in tensor_type.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                complete = False
                break
            shape.append(dim.dim_value)
        if complete:
            info[value.name] = (tensor_type.elem_type, tuple(shape))
    return info


def replace_inputs(graph: onnx.GraphProto, old: str, new: str) -> None:
    for node in graph.node:
        for index, node_input in enumerate(node.input):
            if node_input == old:
                node.input[index] = new


def constant_values(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for init in model.graph.initializer:
        try:
            values[init.name] = numpy_helper.to_array(init)
        except Exception:
            pass
    for node in model.graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        for attr in node.attribute:
            if attr.name != "value":
                continue
            try:
                values[node.output[0]] = numpy_helper.to_array(attr.t)
            except Exception:
                pass
    return values


def is_all(value: np.ndarray, target: float) -> bool:
    return bool(value.size) and bool((value == target).all())


def is_zero(values: dict[str, np.ndarray], name: str) -> bool:
    return name in values and is_all(values[name], 0)


def is_one(values: dict[str, np.ndarray], name: str) -> bool:
    return name in values and is_all(values[name], 1)


def prune_unreachable(model: onnx.ModelProto) -> tuple[int, int]:
    graph = model.graph
    needed = {output.name for output in graph.output}
    kept_nodes = []
    pruned_nodes = 0
    for node in reversed(graph.node):
        if any(output and output in needed for output in node.output):
            kept_nodes.append(node)
            for node_input in node.input:
                if node_input:
                    needed.add(node_input)
        else:
            pruned_nodes += 1
    kept_nodes.reverse()

    pruned_initializers = sum(1 for init in graph.initializer if init.name not in needed)
    kept_initializers = [init for init in graph.initializer if init.name in needed]
    kept_sparse_initializers = [
        init for init in graph.sparse_initializer if init.values.name in needed
    ]
    pruned_initializers += len(graph.sparse_initializer) - len(kept_sparse_initializers)

    del graph.node[:]
    graph.node.extend(kept_nodes)
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)
    del graph.sparse_initializer[:]
    graph.sparse_initializer.extend(kept_sparse_initializers)

    kept_value_info = [value for value in graph.value_info if value.name in needed]
    del graph.value_info[:]
    graph.value_info.extend(kept_value_info)
    return pruned_nodes, pruned_initializers


def replacement_for_node(
    node: onnx.NodeProto,
    values: dict[str, np.ndarray],
    info: dict[str, tuple[int, tuple[int, ...]]],
) -> str | None:
    output = node.output[0]
    if node.op_type == "Add" and len(node.input) == 2:
        left, right = node.input
        if is_zero(values, left) and info.get(right) == info.get(output):
            return right
        if is_zero(values, right) and info.get(left) == info.get(output):
            return left
    if node.op_type == "Sub" and len(node.input) == 2:
        left, right = node.input
        if is_zero(values, right) and info.get(left) == info.get(output):
            return left
    if node.op_type == "Mul" and len(node.input) == 2:
        left, right = node.input
        if is_one(values, left) and info.get(right) == info.get(output):
            return right
        if is_one(values, right) and info.get(left) == info.get(output):
            return left
    if node.op_type == "Div" and len(node.input) == 2:
        left, right = node.input
        if is_one(values, right) and info.get(left) == info.get(output):
            return left
    if node.op_type == "Sum" and len(node.input) >= 1:
        non_zero_inputs = [node_input for node_input in node.input if not is_zero(values, node_input)]
        if len(non_zero_inputs) == 1 and info.get(non_zero_inputs[0]) == info.get(output):
            return non_zero_inputs[0]
    return None


def fold_noop_arithmetic(model: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, int]]:
    folded = onnx.ModelProto.FromString(model.SerializeToString())
    inferred = onnx.shape_inference.infer_shapes(folded, strict_mode=True)
    info = tensor_info(inferred.graph)
    values = constant_values(folded)
    output_names = {output.name for output in folded.graph.output}
    stats = {
        "folded_add": 0,
        "folded_sub": 0,
        "folded_mul": 0,
        "folded_div": 0,
        "folded_sum": 0,
        "pruned_nodes": 0,
        "pruned_initializers": 0,
    }

    remove_outputs = set()
    kept_nodes = []
    for node in folded.graph.node:
        if len(node.output) != 1 or node.output[0] in output_names:
            kept_nodes.append(node)
            continue
        replacement = replacement_for_node(node, values, info)
        if replacement is None:
            kept_nodes.append(node)
            continue
        replace_inputs(folded.graph, node.output[0], replacement)
        remove_outputs.add(node.output[0])
        stat_key = f"folded_{node.op_type.lower()}"
        stats[stat_key] += 1

    if remove_outputs:
        del folded.graph.node[:]
        folded.graph.node.extend(kept_nodes)
        kept_value_info = [
            value for value in folded.graph.value_info if value.name not in remove_outputs
        ]
        del folded.graph.value_info[:]
        folded.graph.value_info.extend(kept_value_info)
        stats["pruned_nodes"], stats["pruned_initializers"] = prune_unreachable(folded)
    return folded, stats


def write_zip(path: Path, model_dir: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in TASK_NAMES:
            zf.write(model_dir / name, name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--current-csv", type=Path, required=True)
    parser.add_argument("--label", default="fold_noop_arithmetic")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"{args.label}_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    current_costs = load_current_costs(args.current_csv)

    rows: list[ReportRow] = []
    cost_rows: list[dict[str, float | int]] = []
    with tempfile.TemporaryDirectory(prefix="neurogolf_fold_noop_arithmetic_") as tmp:
        profile_dir = Path(tmp)
        for task_id, name in enumerate(TASK_NAMES, start=1):
            task = name.removesuffix(".onnx")
            source_path = args.models_dir / name
            if not source_path.exists():
                raise FileNotFoundError(source_path)
            current_cost, current_points = current_costs[task]
            final_cost = current_cost
            final_points = current_points
            status = "unchanged"
            error = ""
            stats = {
                "folded_add": 0,
                "folded_sub": 0,
                "folded_mul": 0,
                "folded_div": 0,
                "folded_sum": 0,
                "pruned_nodes": 0,
                "pruned_initializers": 0,
            }

            try:
                candidate, stats = fold_noop_arithmetic(onnx.load(source_path))
                changed = (
                    stats["folded_add"]
                    or stats["folded_sub"]
                    or stats["folded_mul"]
                    or stats["folded_div"]
                    or stats["folded_sum"]
                )
                if changed:
                    validation = validate_task(candidate.SerializeToString(), task_id, profile_dir)
                    train_wrong = int(validation[1])
                    arc_wrong = int(validation[3])
                    candidate_cost = int(validation[4])
                    candidate_points = float(validation[5])
                    if train_wrong or arc_wrong:
                        status = "rejected_validation"
                        shutil.copy2(source_path, model_dir / name)
                    elif candidate_cost <= current_cost:
                        status = "kept_folded" if candidate_cost < current_cost else "kept_equal"
                        onnx.save(candidate, model_dir / name)
                        final_cost = candidate_cost
                        final_points = candidate_points
                    else:
                        status = "rejected_cost"
                        shutil.copy2(source_path, model_dir / name)
                else:
                    shutil.copy2(source_path, model_dir / name)
            except Exception as exc:  # noqa: BLE001 - keep scanning all tasks.
                status = "error"
                error = str(exc)
                shutil.copy2(source_path, model_dir / name)

            row = ReportRow(
                task=task,
                status=status,
                current_cost=current_cost,
                final_cost=final_cost,
                current_points=current_points,
                final_points=final_points,
                delta_points=final_points - current_points,
                error=error,
                **stats,
            )
            rows.append(row)
            cost_rows.append({"task": task_id, "cost": final_cost, "points": point_score(final_cost)})
            if row.delta_points > 0:
                print(
                    f"{task}: {status} cost {current_cost}->{final_cost} "
                    f"gain {row.delta_points:+.6f}",
                    flush=True,
                )

    report_csv = run_dir / "fold_noop_arithmetic_report.csv"
    with report_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    costs_csv = run_dir / f"per_task_costs_{args.label}.csv"
    with costs_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "cost", "points"])
        writer.writeheader()
        writer.writerows(cost_rows)

    zip_path = run_dir / f"{args.label}.zip"
    write_zip(zip_path, model_dir)
    improved = [row for row in rows if row.delta_points > 0]
    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "zip_path": str(zip_path),
        "costs_csv": str(costs_csv),
        "report_csv": str(report_csv),
        "improved_tasks": len(improved),
        "total_delta_points": sum(row.delta_points for row in rows),
        "kept_folded": sum(row.status == "kept_folded" for row in rows),
        "kept_equal": sum(row.status == "kept_equal" for row in rows),
        "rejected_validation": sum(row.status == "rejected_validation" for row in rows),
        "rejected_cost": sum(row.status == "rejected_cost" for row in rows),
        "errors": sum(row.status == "error" for row in rows),
        "best": asdict(max(improved, key=lambda row: row.delta_points)) if improved else None,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
