#!/usr/bin/env python3
"""Apply conservative ONNX identity cleanups and build a NeuroGolf artifact."""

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


DTYPE_BYTES = {
    onnx.TensorProto.FLOAT: 4,
    onnx.TensorProto.UINT8: 1,
    onnx.TensorProto.INT8: 1,
    onnx.TensorProto.UINT16: 2,
    onnx.TensorProto.INT16: 2,
    onnx.TensorProto.INT32: 4,
    onnx.TensorProto.INT64: 8,
    onnx.TensorProto.BOOL: 1,
    onnx.TensorProto.FLOAT16: 2,
    onnx.TensorProto.DOUBLE: 8,
    onnx.TensorProto.UINT32: 4,
    onnx.TensorProto.UINT64: 8,
}


@dataclass
class ReportRow:
    task: str
    status: str
    current_cost: int
    final_cost: int
    current_points: float
    final_points: float
    delta_points: float
    removed_unused_initializers: int
    deduped_initializers: int
    folded_arithmetic: int
    folded_roundtrip_casts: int
    pruned_nodes: int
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


def initializer_key(init: onnx.TensorProto) -> tuple:
    return (
        init.data_type,
        tuple(init.dims),
        init.raw_data,
        tuple(init.float_data),
        tuple(init.int32_data),
        tuple(init.int64_data),
        tuple(init.double_data),
        tuple(init.uint64_data),
        tuple(init.string_data),
    )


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
            if attr.name == "value":
                try:
                    values[node.output[0]] = numpy_helper.to_array(attr.t)
                except Exception:
                    pass
    return values


def is_all(value: np.ndarray, target: float) -> bool:
    return bool(value.size) and bool((value == target).all())


def remove_unused_initializers(model: onnx.ModelProto) -> int:
    used = {node_input for node in model.graph.node for node_input in node.input if node_input}
    before = len(model.graph.initializer)
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return before - len(kept)


def dedupe_initializers(model: onnx.ModelProto) -> int:
    seen: dict[tuple, str] = {}
    kept = []
    rewrites: dict[str, str] = {}
    for init in model.graph.initializer:
        key = initializer_key(init)
        if key in seen:
            rewrites[init.name] = seen[key]
        else:
            seen[key] = init.name
            kept.append(init)
    if rewrites:
        for old, new in rewrites.items():
            replace_inputs(model.graph, old, new)
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)
    return len(rewrites)


def fold_arithmetic_identities(model: onnx.ModelProto, info: dict[str, tuple[int, tuple[int, ...]]]) -> int:
    values = constant_values(model)
    output_names = {output.name for output in model.graph.output}
    folded = 0
    kept_nodes = []
    for node in model.graph.node:
        if len(node.input) != 2 or len(node.output) != 1 or node.output[0] in output_names:
            kept_nodes.append(node)
            continue
        replacement = None
        if node.op_type in {"Add", "Sub"}:
            for const_index in (0, 1):
                const_name = node.input[const_index]
                other = node.input[1 - const_index]
                if const_name in values and is_all(values[const_name], 0):
                    if node.op_type == "Sub" and const_index == 0:
                        continue
                    if info.get(other) == info.get(node.output[0]):
                        replacement = other
                        break
        elif node.op_type in {"Mul", "Div"}:
            for const_index in (0, 1):
                const_name = node.input[const_index]
                other = node.input[1 - const_index]
                if const_name in values and is_all(values[const_name], 1):
                    if node.op_type == "Div" and const_index == 0:
                        continue
                    if info.get(other) == info.get(node.output[0]):
                        replacement = other
                        break
        if replacement is None:
            kept_nodes.append(node)
            continue
        replace_inputs(model.graph, node.output[0], replacement)
        folded += 1
    if folded:
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)
    return folded


def fold_roundtrip_casts(model: onnx.ModelProto, info: dict[str, tuple[int, tuple[int, ...]]]) -> int:
    output_names = {output.name for output in model.graph.output}
    consumers: dict[str, int] = {}
    producer: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        for node_input in node.input:
            if node_input:
                consumers[node_input] = consumers.get(node_input, 0) + 1
        for output in node.output:
            if output:
                producer[output] = node

    remove_ids: set[int] = set()
    folded = 0
    for node in list(model.graph.node):
        if node.op_type != "Cast" or len(node.input) != 1 or len(node.output) != 1:
            continue
        if node.output[0] in output_names:
            continue
        prev = producer.get(node.input[0])
        if prev is None or prev.op_type != "Cast" or len(prev.input) != 1 or len(prev.output) != 1:
            continue
        if consumers.get(prev.output[0], 0) != 1:
            continue
        if info.get(prev.input[0]) != info.get(node.output[0]):
            continue
        if info.get(prev.output[0], (None, None))[1] != info.get(node.output[0], (None, None))[1]:
            continue
        replace_inputs(model.graph, node.output[0], prev.input[0])
        remove_ids.add(id(node))
        remove_ids.add(id(prev))
        folded += 1

    if remove_ids:
        kept_nodes = [node for node in model.graph.node if id(node) not in remove_ids]
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)
    return folded


def prune_unreachable(model: onnx.ModelProto) -> int:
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
    del graph.node[:]
    graph.node.extend(kept_nodes)

    kept_value_info = [value for value in graph.value_info if value.name in needed]
    del graph.value_info[:]
    graph.value_info.extend(kept_value_info)
    return pruned_nodes


def cleanup_model(model: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, int]]:
    cleaned = onnx.ModelProto.FromString(model.SerializeToString())
    stats = {
        "removed_unused_initializers": remove_unused_initializers(cleaned),
        "deduped_initializers": dedupe_initializers(cleaned),
        "folded_arithmetic": 0,
        "folded_roundtrip_casts": 0,
        "pruned_nodes": 0,
    }
    inferred = onnx.shape_inference.infer_shapes(cleaned, strict_mode=True)
    info = tensor_info(inferred.graph)
    stats["folded_arithmetic"] = fold_arithmetic_identities(cleaned, info)
    inferred = onnx.shape_inference.infer_shapes(cleaned, strict_mode=True)
    info = tensor_info(inferred.graph)
    stats["folded_roundtrip_casts"] = fold_roundtrip_casts(cleaned, info)
    stats["pruned_nodes"] = prune_unreachable(cleaned)
    remove_unused_initializers(cleaned)
    dedupe_initializers(cleaned)
    return cleaned, stats


def write_zip(path: Path, model_dir: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in TASK_NAMES:
            zf.write(model_dir / name, name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--current-csv", type=Path, required=True)
    parser.add_argument("--label", default="cleanup_identities")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"{args.label}_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    current_costs = load_current_costs(args.current_csv)

    rows: list[ReportRow] = []
    cost_rows: list[dict[str, float | int]] = []
    with tempfile.TemporaryDirectory(prefix="neurogolf_cleanup_identities_") as tmp:
        profile_dir = Path(tmp)
        for task_id, name in enumerate(TASK_NAMES, start=1):
            task = name.removesuffix(".onnx")
            source_path = args.models_dir / name
            current_cost, current_points = current_costs[task]
            final_cost = current_cost
            final_points = current_points
            status = "unchanged"
            error = ""
            stats = {
                "removed_unused_initializers": 0,
                "deduped_initializers": 0,
                "folded_arithmetic": 0,
                "folded_roundtrip_casts": 0,
                "pruned_nodes": 0,
            }
            try:
                candidate, stats = cleanup_model(onnx.load(source_path))
                changed = any(stats.values())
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
                        status = "kept_cleanup" if candidate_cost < current_cost else "kept_equal"
                        onnx.save(candidate, model_dir / name)
                        final_cost = candidate_cost
                        final_points = candidate_points
                    else:
                        status = "rejected_cost"
                        shutil.copy2(source_path, model_dir / name)
                else:
                    shutil.copy2(source_path, model_dir / name)
            except Exception as exc:  # noqa: BLE001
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

    report_csv = run_dir / "cleanup_identities_report.csv"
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
        "kept_cleanup": sum(row.status == "kept_cleanup" for row in rows),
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
