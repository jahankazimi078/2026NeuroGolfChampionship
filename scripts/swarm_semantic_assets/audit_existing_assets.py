#!/usr/bin/env python3
"""Audit existing independent-rule assets against a protected promoted run.

The cheap first pass creates one profiler trace per unique task/hash.  Only
assets whose official memory+parameter cost beats the protected model receive
the expensive all-supplied-example score.  This script never stages or submits.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data/raw/neurogolf-2026/neurogolf_utils"))

import neurogolf_utils as U  # noqa: E402
from candidate_registry import tensor_safety  # noqa: E402
from golf_equiv import _onehot, load_task, score_model  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def profile_one(job: tuple[int, str, str]) -> dict:
    task, digest, raw_path = job
    path = Path(raw_path)
    result = {"task": task, "sha256": digest, "path": raw_path}
    try:
        model = U.sanitize_model(onnx.load(path))
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        with tempfile.TemporaryDirectory() as temporary:
            options.profile_file_prefix = str(Path(temporary) / "profile")
            session = ort.InferenceSession(model.SerializeToString(), options)
            grid = load_task(task)["train"][0]["input"]
            session.run(["output"], {"input": _onehot(grid)})
            trace = session.end_profiling()
            memory, params = U.score_network(model, trace)
        static_ok, runtime_safe, reason = tensor_safety(path)
        result.update(
            memory=memory,
            params=params,
            cost=None if memory is None or params is None else memory + params,
            static_ok=static_ok,
            runtime_safe=runtime_safe,
            runtime_reason=reason,
        )
    except Exception as exc:  # keep the audit complete when an old asset is malformed
        result.update(error=f"{type(exc).__name__}: {exc}")
    return result


def score_exact(row: dict) -> dict:
    result = dict(row)
    try:
        wrong, memory, params, points = score_model(row["path"], row["task"])
        result.update(
            wrong_supplied=wrong,
            memory=memory,
            params=params,
            cost=None if memory is None or params is None else memory + params,
            points=points,
            exact=wrong == 0 and memory is not None,
        )
    except Exception as exc:
        result.update(exact=False, score_error=f"{type(exc).__name__}: {exc}")
    return result


def semantic_occurrences(database: sqlite3.Connection) -> list[tuple[int, str, str]]:
    patterns = (
        "%/data/processed/rebuild%",
        "%/data/processed/wf2_%",
        "%/data/processed/%semantic%",
        "%/data/processed/%rule%",
    )
    placeholders = ",".join("?" for _ in patterns)
    rows = database.execute(
        f"""
        SELECT task,sha256,MIN(path)
        FROM occurrences
        WHERE path LIKE ? OR path LIKE ? OR path LIKE ? OR path LIKE ?
        GROUP BY task,sha256
        ORDER BY task,sha256
        """,
        patterns,
    ).fetchall()
    return [(int(task), digest, path) for task, digest, path in rows]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-ref", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/swarm_semantic_assets_20260713/audit.json",
    )
    args = parser.parse_args()

    parent_dir = ROOT / "best_solution/runs" / args.parent_ref / "models"
    database = sqlite3.connect(ROOT / "data/processed/candidate_registry.sqlite3")
    jobs = semantic_occurrences(database)

    current = {}
    for task in range(1, 401):
        path = parent_dir / f"task{task:03d}.onnx"
        digest = sha256(path)
        row = database.execute(
            "SELECT memory,params,cost,points FROM candidates WHERE task=? AND sha256=?",
            (task, digest),
        ).fetchone()
        if not row or row[2] is None:
            raise RuntimeError(f"protected task{task:03d} lacks a registry cost")
        current[task] = {
            "sha256": digest,
            "path": str(path),
            "memory": row[0],
            "params": row[1],
            "cost": row[2],
            "points": row[3],
        }

    # Do not reprofile assets byte-identical to the protected model.
    jobs = [job for job in jobs if job[1] != current[job[0]]["sha256"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        profiled = list(executor.map(profile_one, jobs))

    cheaper = [
        row
        for row in profiled
        if row.get("cost") is not None
        and row["cost"] < current[row["task"]]["cost"]
        and row.get("static_ok")
        and row.get("runtime_safe")
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        scored = list(executor.map(score_exact, cheaper))

    qualified = []
    for row in scored:
        base = current[row["task"]]
        row["parent"] = base
        if row.get("exact"):
            row["gain"] = row["points"] - base["points"]
            row["cost_reduction_factor"] = base["cost"] / max(1, row["cost"])
            qualified.append(row)
    qualified.sort(key=lambda row: row["gain"], reverse=True)

    report = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent_ref": args.parent_ref,
        "policy": "one-trace official cost filter; full train/test/arc-gen exactness for every cheaper static/runtime-safe asset; no random-OOD equivalence gate",
        "unique_semantic_hashes_seen": len(jobs),
        "profile_errors": sum("error" in row for row in profiled),
        "cheaper_static_runtime_safe": len(cheaper),
        "fully_scored": len(scored),
        "exact_and_cheaper": len(qualified),
        "aggregate_exact_gain": sum(row["gain"] for row in qualified),
        "candidates": qualified,
        "nonexact_cheaper": [row for row in scored if not row.get("exact")],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"candidates", "nonexact_cheaper"}}, indent=2))
    for row in qualified:
        print(
            f"task{row['task']:03d} {row['parent']['cost']} -> {row['cost']} "
            f"gain={row['gain']:+.6f} factor={row['cost_reduction_factor']:.2f} "
            f"{row['path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
