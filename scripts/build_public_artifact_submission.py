#!/usr/bin/env python3
"""Create a timestamped submission from a public NeuroGolf artifact."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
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


TASK_NAMES = [f"task{task_id:03d}.onnx" for task_id in range(1, 401)]
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)


@dataclass
class TaskRow:
    task: str
    cost: int
    estimated_points: float
    model_path: str
    source_model_path: str
    train_examples_passed: int | str = ""
    train_examples_failed: int | str = ""
    arc_gen_examples_passed: int | str = ""
    arc_gen_examples_failed: int | str = ""
    measured_cost: int | str = ""
    measured_points: float | str = ""


def load_costs(path: Path) -> dict[str, tuple[int, float]]:
    costs: dict[str, tuple[int, float]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            task = f"task{int(row['task']):03d}"
            costs[task] = (int(float(row["cost"])), float(row["points"]))
    missing = sorted(set(name.removesuffix(".onnx") for name in TASK_NAMES) - set(costs))
    if missing:
        raise ValueError(f"Cost table is missing {len(missing)} tasks: {missing[:5]}")
    return costs


def read_zip_members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        corrupt = zf.testzip()
        if corrupt is not None:
            raise ValueError(f"Corrupt zip member: {corrupt}")
        members = {Path(name).name: zf.read(name) for name in zf.namelist()}
    expected = set(TASK_NAMES)
    actual = set(members)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Expected 400 task ONNX files, missing={missing[:5]}, extra={extra[:5]}")
    oversized = [name for name, payload in members.items() if len(payload) > FILESIZE_LIMIT]
    if oversized:
        raise ValueError(f"Files exceed NeuroGolf size limit: {oversized[:5]}")
    return {name: members[name] for name in TASK_NAMES}


def load_examples(task_id: int) -> dict:
    return json.loads((ROOT / "data" / "raw" / "neurogolf-2026" / f"task{task_id:03d}.json").read_text())


def validate_task(payload: bytes, task_id: int, profile_dir: Path) -> tuple[int, int, int, int, int, float]:
    sanitized = ng.sanitize_model(onnx.load_model_from_string(payload))
    if sanitized is None:
        raise RuntimeError(f"task{task_id:03d}: sanitize_model failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(profile_dir / f"profile_task{task_id:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    examples = load_examples(task_id)
    train_right, train_wrong, _ = ng.verify_subset(session, examples["train"] + examples["test"])
    arc_right, arc_wrong, _ = ng.verify_subset(session, examples["arc-gen"])
    trace_path = session.end_profiling()
    memory, params = ng.score_network(sanitized, trace_path)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError(f"task{task_id:03d}: cost measurement failed")
    cost = int(memory) + int(params)
    points = max(1.0, 25.0 - math.log(max(1.0, cost)))
    return train_right, train_wrong, arc_right, arc_wrong, cost, points


def write_submission_zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in TASK_NAMES:
            zf.writestr(name, members[name])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--per-task-costs", type=Path, required=True)
    parser.add_argument("--label", default="public_artifact_import")
    parser.add_argument("--source-note", default="")
    parser.add_argument("--validate-examples", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--submissions-dir", type=Path, default=ROOT / "submissions")
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"{args.label}_{timestamp}"
    model_dir = run_dir / "models"
    profile_dir = run_dir / "profiles"
    model_dir.mkdir(parents=True, exist_ok=True)
    profile_dir.mkdir(parents=True, exist_ok=True)
    args.submissions_dir.mkdir(parents=True, exist_ok=True)

    costs = load_costs(args.per_task_costs)
    members = read_zip_members(args.source_zip)
    rows: list[TaskRow] = []
    with tempfile.TemporaryDirectory(prefix="neurogolf_public_validate_") as tmp:
        tmp_profile_dir = Path(tmp)
        for index, name in enumerate(TASK_NAMES, start=1):
            task = name.removesuffix(".onnx")
            destination = model_dir / name
            destination.write_bytes(members[name])
            cost, points = costs[task]
            row = TaskRow(
                task=task,
                cost=cost,
                estimated_points=points,
                model_path=str(destination),
                source_model_path=f"{args.source_zip}:{name}",
            )
            if args.validate_examples:
                validation = validate_task(members[name], index, tmp_profile_dir)
                (
                    row.train_examples_passed,
                    row.train_examples_failed,
                    row.arc_gen_examples_passed,
                    row.arc_gen_examples_failed,
                    row.measured_cost,
                    row.measured_points,
                ) = validation
                if row.train_examples_failed or row.arc_gen_examples_failed:
                    raise RuntimeError(f"{task}: validation failures in provided examples")
            rows.append(row)

    csv_path = args.submissions_dir / f"submission_{timestamp}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    zip_path = args.submissions_dir / f"submission_{timestamp}.zip"
    write_submission_zip(zip_path, members)
    upload_zip_path = args.submissions_dir / "submission.zip"
    shutil.copy2(zip_path, upload_zip_path)

    predicted_points = sum(row.estimated_points for row in rows)
    summary = {
        "timestamp": timestamp,
        "source_zip": str(args.source_zip),
        "per_task_costs": str(args.per_task_costs),
        "source_note": args.source_note,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "csv_path": str(csv_path),
        "zip_path": str(zip_path),
        "upload_zip_path": str(upload_zip_path),
        "model_count": len(rows),
        "predicted_public_score": predicted_points,
        "validate_examples": args.validate_examples,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
