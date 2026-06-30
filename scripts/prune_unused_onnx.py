#!/usr/bin/env python3
"""Prune ONNX graph fragments unreachable from output and build an artifact.

This is intentionally conservative: a pruned model is kept only if it validates
on every available NeuroGolf example and its measured cost is no worse than the
current submission row for that task.
"""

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

import onnx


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
    removed_nodes: int
    removed_initializers: int
    removed_constants: int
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


def prune_unreachable(model: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, int]]:
    pruned = onnx.ModelProto.FromString(model.SerializeToString())
    graph = pruned.graph
    needed = {output.name for output in graph.output}

    kept_nodes = []
    removed_nodes = 0
    removed_constants = 0
    for node in reversed(graph.node):
        if any(output and output in needed for output in node.output):
            kept_nodes.append(node)
            for node_input in node.input:
                if node_input:
                    needed.add(node_input)
        else:
            removed_nodes += 1
            if node.op_type == "Constant":
                removed_constants += 1
    kept_nodes.reverse()

    removed_initializers = sum(1 for init in graph.initializer if init.name not in needed)
    kept_initializers = [init for init in graph.initializer if init.name in needed]
    kept_sparse_initializers = [
        init for init in graph.sparse_initializer if init.values.name in needed
    ]
    removed_initializers += len(graph.sparse_initializer) - len(kept_sparse_initializers)

    del graph.node[:]
    graph.node.extend(kept_nodes)
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)
    del graph.sparse_initializer[:]
    graph.sparse_initializer.extend(kept_sparse_initializers)

    # Shape inference regenerates these during scoring. Dropping stale entries
    # prevents references to removed values from surviving the prune.
    del graph.value_info[:]

    return pruned, {
        "removed_nodes": removed_nodes,
        "removed_initializers": removed_initializers,
        "removed_constants": removed_constants,
    }


def write_zip(path: Path, model_dir: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in TASK_NAMES:
            zf.write(model_dir / name, name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--current-csv", type=Path, required=True)
    parser.add_argument("--label", default="prune_unused")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"{args.label}_{timestamp}"
    model_dir = run_dir / "models"
    profile_dir = run_dir / "profiles"
    model_dir.mkdir(parents=True, exist_ok=True)
    profile_dir.mkdir(parents=True, exist_ok=True)

    current_costs = load_current_costs(args.current_csv)
    rows: list[ReportRow] = []
    cost_rows: list[dict[str, float | int]] = []

    with tempfile.TemporaryDirectory(prefix="neurogolf_prune_unused_") as tmp:
        tmp_profile_dir = Path(tmp)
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
            stats = {"removed_nodes": 0, "removed_initializers": 0, "removed_constants": 0}
            final_path = model_dir / name

            try:
                model = onnx.load(source_path)
                candidate, stats = prune_unreachable(model)
                changed = any(stats.values())
                if changed:
                    payload = candidate.SerializeToString()
                    validation = validate_task(payload, task_id, tmp_profile_dir)
                    train_wrong = int(validation[1])
                    arc_wrong = int(validation[3])
                    candidate_cost = int(validation[4])
                    candidate_points = float(validation[5])
                    if train_wrong or arc_wrong:
                        status = "rejected_validation"
                        shutil.copy2(source_path, final_path)
                    elif candidate_cost <= current_cost:
                        status = "kept_pruned" if candidate_cost < current_cost else "kept_equal"
                        onnx.save(candidate, final_path)
                        final_cost = candidate_cost
                        final_points = candidate_points
                    else:
                        status = "rejected_cost"
                        shutil.copy2(source_path, final_path)
                else:
                    shutil.copy2(source_path, final_path)
            except Exception as exc:  # noqa: BLE001 - keep scanning all tasks.
                status = "error"
                error = str(exc)
                shutil.copy2(source_path, final_path)

            rows.append(
                ReportRow(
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
            )
            cost_rows.append({"task": task_id, "cost": final_cost, "points": point_score(final_cost)})
            if rows[-1].delta_points > 0:
                print(
                    f"{task}: {status} cost {current_cost}->{final_cost} "
                    f"gain {rows[-1].delta_points:+.6f}",
                    flush=True,
                )

    report_csv = run_dir / "prune_report.csv"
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
        "kept_pruned": sum(row.status == "kept_pruned" for row in rows),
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
