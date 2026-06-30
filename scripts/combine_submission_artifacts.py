#!/usr/bin/env python3
"""Combine locally validated ONNX task models into timestamped submission files."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_metrics(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())
    result = {}
    for row in rows:
        task = row.get("task")
        if task is None:
            continue
        result[f"task{int(task):03d}"] = row
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, action="append", required=True)
    parser.add_argument("--metrics", type=Path, action="append", default=[])
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--submissions-dir", type=Path, default=ROOT / "submissions")
    parser.add_argument("--label", default="combined")
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"{args.label}_{timestamp}"
    combined_model_dir = run_dir / "models"
    combined_model_dir.mkdir(parents=True, exist_ok=True)
    args.submissions_dir.mkdir(parents=True, exist_ok=True)

    copied: dict[str, Path] = {}
    for model_dir in args.model_dir:
        for model_path in sorted(model_dir.glob("task*.onnx")):
            copied[model_path.stem] = model_path
    if not copied:
        raise SystemExit("No task models found to combine.")

    metric_map: dict[str, dict] = {}
    for metrics_path in args.metrics:
        metric_map.update(read_metrics(metrics_path))

    rows = []
    for task, source in sorted(copied.items()):
        destination = combined_model_dir / source.name
        shutil.copy2(source, destination)
        metric = metric_map.get(task, {})
        rows.append(
            {
                "task": task,
                "kernel_size": metric.get("kernel_size", ""),
                "template": metric.get("template", ""),
                "memory": metric.get("memory", ""),
                "params": metric.get("params", ""),
                "estimated_points": metric.get("points_estimate", metric.get("estimated_points", "")),
                "model_path": str(destination),
                "source_model_path": str(source),
            }
        )

    csv_path = args.submissions_dir / f"submission_{timestamp}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "kernel_size",
                "template",
                "memory",
                "params",
                "estimated_points",
                "model_path",
                "source_model_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    zip_path = args.submissions_dir / f"submission_{timestamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for model_path in sorted(combined_model_dir.glob("task*.onnx")):
            zf.write(model_path, model_path.name)

    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(combined_model_dir),
        "csv_path": str(csv_path),
        "zip_path": str(zip_path),
        "model_count": len(rows),
        "estimated_points": sum(float(row["estimated_points"] or 0.0) for row in rows),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
