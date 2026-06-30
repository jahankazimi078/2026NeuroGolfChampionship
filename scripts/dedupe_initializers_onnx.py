#!/usr/bin/env python3
"""Deduplicate identical ONNX initializers and build a NeuroGolf artifact."""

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
    deduped_initializers: int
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


def replace_inputs(graph: onnx.GraphProto, old: str, new: str) -> None:
    for node in graph.node:
        for index, node_input in enumerate(node.input):
            if node_input == old:
                node.input[index] = new


def dedupe_initializers(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    deduped = onnx.ModelProto.FromString(model.SerializeToString())
    seen: dict[tuple, str] = {}
    rewrites: dict[str, str] = {}
    kept = []
    for init in deduped.graph.initializer:
        key = initializer_key(init)
        if key in seen:
            rewrites[init.name] = seen[key]
        else:
            seen[key] = init.name
            kept.append(init)
    if not rewrites:
        return deduped, 0
    for old, new in rewrites.items():
        replace_inputs(deduped.graph, old, new)
    del deduped.graph.initializer[:]
    deduped.graph.initializer.extend(kept)
    return deduped, len(rewrites)


def write_zip(path: Path, model_dir: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in TASK_NAMES:
            zf.write(model_dir / name, name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--current-csv", type=Path, required=True)
    parser.add_argument("--label", default="dedupe_initializers")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"{args.label}_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    current_costs = load_current_costs(args.current_csv)

    rows: list[ReportRow] = []
    cost_rows: list[dict[str, float | int]] = []
    with tempfile.TemporaryDirectory(prefix="neurogolf_dedupe_initializers_") as tmp:
        profile_dir = Path(tmp)
        for task_id, name in enumerate(TASK_NAMES, start=1):
            task = name.removesuffix(".onnx")
            source_path = args.models_dir / name
            current_cost, current_points = current_costs[task]
            final_cost = current_cost
            final_points = current_points
            status = "unchanged"
            error = ""
            deduped_count = 0
            try:
                candidate, deduped_count = dedupe_initializers(onnx.load(source_path))
                if deduped_count:
                    validation = validate_task(candidate.SerializeToString(), task_id, profile_dir)
                    train_wrong = int(validation[1])
                    arc_wrong = int(validation[3])
                    candidate_cost = int(validation[4])
                    candidate_points = float(validation[5])
                    if train_wrong or arc_wrong:
                        status = "rejected_validation"
                        shutil.copy2(source_path, model_dir / name)
                    elif candidate_cost <= current_cost:
                        status = "kept_deduped" if candidate_cost < current_cost else "kept_equal"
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
                deduped_initializers=deduped_count,
                error=error,
            )
            rows.append(row)
            cost_rows.append({"task": task_id, "cost": final_cost, "points": point_score(final_cost)})
            if row.delta_points > 0:
                print(
                    f"{task}: {status} cost {current_cost}->{final_cost} "
                    f"gain {row.delta_points:+.6f}",
                    flush=True,
                )

    report_csv = run_dir / "dedupe_initializers_report.csv"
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
        "kept_deduped": sum(row.status == "kept_deduped" for row in rows),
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
