#!/usr/bin/env python3
"""Scan public NeuroGolf artifact zips for cheaper valid task replacements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import onnx
import onnxruntime

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

from build_public_artifact_submission import read_zip_members, validate_task  # noqa: E402


TASK_NAMES = [f"task{task_id:03d}.onnx" for task_id in range(1, 401)]


@dataclass
class CandidateRow:
    task: str
    candidate: str
    current_cost: int
    candidate_cost: int
    current_points: float
    candidate_points: float
    delta_points: float
    train_examples_passed: int | str = ""
    train_examples_failed: int | str = ""
    arc_gen_examples_passed: int | str = ""
    arc_gen_examples_failed: int | str = ""
    valid: bool | str = ""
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


def load_examples(task_id: int) -> list[dict]:
    task_path = ROOT / "data" / "raw" / "neurogolf-2026" / f"task{task_id:03d}.json"
    data = json.loads(task_path.read_text())
    return data["train"] + data["test"] + data["arc-gen"]


def measure_cost(payload: bytes, task_id: int, profile_dir: Path) -> tuple[int, float]:
    sanitized = ng.sanitize_model(onnx.load_model_from_string(payload))
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(profile_dir / f"profile_task{task_id:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    example = load_examples(task_id)[0]
    benchmark = ng.convert_to_numpy(example)
    session.run(["output"], {"input": benchmark["input"]})
    trace_path = session.end_profiling()
    memory, params = ng.score_network(sanitized, trace_path)
    Path(trace_path).unlink(missing_ok=True)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError("cost measurement failed")
    cost = int(memory) + int(params)
    return cost, point_score(cost)


def parse_candidate(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.parent.name, path
    label, path = value.split("=", 1)
    return label, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-zip", type=Path, required=True)
    parser.add_argument("--current-csv", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, help="label=path/to/submission.zip")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir / f"public_replacement_scan_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    current_members = read_zip_members(args.current_zip)
    current_hashes = {
        name: hashlib.sha256(current_members[name]).hexdigest()
        for name in TASK_NAMES
    }
    current_costs = load_current_costs(args.current_csv)

    measured: dict[tuple[str, int], tuple[int, float]] = {}
    rows: list[CandidateRow] = []
    with tempfile.TemporaryDirectory(prefix="public_replacement_scan_") as tmp:
        profile_dir = Path(tmp)
        for label, zip_path in [parse_candidate(candidate) for candidate in args.candidate]:
            print(f"scanning {label}: {zip_path}", flush=True)
            members = read_zip_members(zip_path)
            for task_id, name in enumerate(TASK_NAMES, start=1):
                task = name.removesuffix(".onnx")
                digest = hashlib.sha256(members[name]).hexdigest()
                if digest == current_hashes[name]:
                    continue
                cache_key = (digest, task_id)
                try:
                    if cache_key not in measured:
                        measured[cache_key] = measure_cost(members[name], task_id, profile_dir)
                    candidate_cost, candidate_points = measured[cache_key]
                    current_cost, current_points = current_costs[task]
                    if candidate_cost >= current_cost:
                        continue
                    row = CandidateRow(
                        task=task,
                        candidate=label,
                        current_cost=current_cost,
                        candidate_cost=candidate_cost,
                        current_points=current_points,
                        candidate_points=candidate_points,
                        delta_points=candidate_points - current_points,
                    )
                    validation = validate_task(members[name], task_id, profile_dir)
                    (
                        row.train_examples_passed,
                        row.train_examples_failed,
                        row.arc_gen_examples_passed,
                        row.arc_gen_examples_failed,
                        _measured_cost,
                        _measured_points,
                    ) = validation
                    row.valid = not (row.train_examples_failed or row.arc_gen_examples_failed)
                except Exception as exc:  # noqa: BLE001 - scanner should keep going.
                    current_cost, current_points = current_costs[task]
                    row = CandidateRow(
                        task=task,
                        candidate=label,
                        current_cost=current_cost,
                        candidate_cost=-1,
                        current_points=current_points,
                        candidate_points=0.0,
                        delta_points=0.0,
                        valid=False,
                        error=str(exc),
                    )
                rows.append(row)

    rows.sort(key=lambda row: (row.valid is True, row.delta_points), reverse=True)
    csv_path = out_dir / "candidate_replacements.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else list(CandidateRow.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    valid = [row for row in rows if row.valid is True and row.delta_points > 0]
    summary = {
        "scan_dir": str(out_dir),
        "csv_path": str(csv_path),
        "valid_improvements": len(valid),
        "best": asdict(valid[0]) if valid else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
