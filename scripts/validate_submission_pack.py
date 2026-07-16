#!/usr/bin/env python3
"""Validate a staged 400-model pack against a promoted parent.

Unchanged hashes reuse the registry's full exact score of the promoted model;
changed hashes are always fully rescored on train, test, and arc-gen.  Every file
is checker/static-shape audited, the diff set is exact, and totals are recomputed
from official memory+params points.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from candidate_registry import DEFAULT_DB, runtime_signature, tensor_safety  # noqa: E402
from golf_equiv import score_model  # noqa: E402


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def files(directory: Path) -> dict[int, Path]:
    result = {}
    for path in directory.glob("task*.onnx"):
        try:
            task = int(path.stem[4:])
        except ValueError:
            continue
        result[task] = path
    if set(result) != set(range(1, 401)):
        missing = sorted(set(range(1, 401)) - set(result))
        extra = sorted(set(result) - set(range(1, 401)))
        raise RuntimeError(f"invalid pack count={len(result)} missing={missing[:8]} extra={extra[:8]}")
    return result


def cached_score(database: sqlite3.Connection, task: int, sha: str):
    return database.execute(
        "SELECT exact,memory,params,points,static_ok,runtime_safe,hidden_complete "
        "FROM candidates WHERE task=? AND sha256=?", (task, sha)
    ).fetchone()


def load_receipts(paths: list[Path]) -> dict[int, dict]:
    result = {}
    for path in paths:
        receipt = json.loads(path.read_text(encoding="utf-8"))
        task = int(receipt["task"])
        if task in result:
            raise RuntimeError(f"duplicate validation receipt for task{task:03d}")
        result[task] = receipt
    return result


def unsafe_vocabulary(reason: str) -> set[str]:
    prefix = "unsafe_vocab:"
    if not reason.startswith(prefix):
        return set()
    value = ast.literal_eval(reason[len(prefix):])
    return {str(item) for item in value}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--expected-diff", type=int, action="append", required=True)
    parser.add_argument("--registry", type=Path, default=DEFAULT_DB)
    parser.add_argument(
        "--receipt", type=Path, action="append", default=[],
        help="current golf_validate.py JSON receipt; required for each changed hash not in COMPLETE lineage",
    )
    parser.add_argument(
        "--allow-ancestor-base", type=int, action="append", default=[],
        help="task whose receipt base may match the task's file in a PRIOR promoted run "
             "(best_solution/runs lineage) instead of the immediate parent; only for a "
             "deliberate robustness swap that raises cost vs the parent file",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    staged = files(args.models)
    parent = files(args.parent)
    staged_hash = {task: digest(path) for task, path in staged.items()}
    parent_hash = {task: digest(path) for task, path in parent.items()}
    changed = [task for task in range(1, 401) if staged_hash[task] != parent_hash[task]]
    expected = sorted(set(args.expected_diff))
    if changed != expected:
        raise RuntimeError(f"diff mismatch actual={changed} expected={expected}")

    receipts = load_receipts(args.receipt)
    isolated_evidence = {"TASK_SUPPORT", "ARCGEN_EXACT"}
    evidence_classes = {"FORMAL_EQ", "EMPIRICAL_EQ", *isolated_evidence, "HIDDEN_PROVEN"}
    unexpected_receipts = sorted(set(receipts) - set(changed))
    if unexpected_receipts:
        raise RuntimeError(f"receipts supplied for unchanged tasks: {unexpected_receipts}")

    database = sqlite3.connect(args.registry)
    total = parent_total = 0.0
    rows = []
    for task in range(1, 401):
        static_ok, vocab_safe, reason = tensor_safety(staged[task])
        if not static_ok:
            raise RuntimeError(f"task{task:03d} static/checker failure: {reason}")
        if task in changed:
            wrong, memory, params, points = score_model(str(staged[task]), task)
            if wrong != 0 or memory is None:
                raise RuntimeError(f"task{task:03d} changed model is not exact/scoreable: wrong={wrong}")
            provenance = cached_score(database, task, staged_hash[task])
            hidden_complete = bool(provenance and provenance[6])
            if not vocab_safe and not hidden_complete:
                parent_static, _, parent_reason = tensor_safety(parent[task])
                inherited = unsafe_vocabulary(parent_reason) if parent_static else set()
                introduced = unsafe_vocabulary(reason) - inherited
                if introduced:
                    raise RuntimeError(
                        f"task{task:03d} changed model introduced runtime vocabulary: {sorted(introduced)}; "
                        f"inherited={sorted(inherited)}"
                    )
            receipt = receipts.get(task)
            if not hidden_complete:
                if not receipt:
                    raise RuntimeError(
                        f"task{task:03d} changed hash lacks a current machine-readable equivalence receipt"
                    )
                if int(receipt.get("receipt_version", 0)) < 2:
                    raise RuntimeError(f"task{task:03d} receipt schema is older than v2")
                evidence_class = receipt.get("evidence_class")
                if evidence_class not in evidence_classes:
                    raise RuntimeError(f"task{task:03d} receipt has invalid evidence class")
                if receipt.get("status") != "ACCEPT":
                    raise RuntimeError(f"task{task:03d} receipt is not ACCEPT")
                if evidence_class in {"FORMAL_EQ", "EMPIRICAL_EQ"} and not receipt.get("equivalent"):
                    raise RuntimeError(f"task{task:03d} equivalence evidence is not affirmative")
                if evidence_class in isolated_evidence and len(changed) != 1:
                    raise RuntimeError(
                        f"task{task:03d} {evidence_class} evidence requires an isolated one-task submission"
                    )
                if evidence_class == "HIDDEN_PROVEN" and not receipt.get("hidden_ref"):
                    raise RuntimeError(f"task{task:03d} HIDDEN_PROVEN receipt lacks an isolated ref")
                if receipt.get("candidate_sha256") != staged_hash[task]:
                    raise RuntimeError(f"task{task:03d} receipt candidate hash does not match staged model")
                if receipt.get("base_sha256") != parent_hash[task]:
                    if task not in set(args.allow_ancestor_base):
                        raise RuntimeError(f"task{task:03d} receipt base hash does not match promoted parent")
                    lineage = {
                        digest(path)
                        for path in (ROOT / "best_solution" / "runs").glob(f"*/models/task{task:03d}.onnx")
                    }
                    if receipt.get("base_sha256") not in lineage:
                        raise RuntimeError(
                            f"task{task:03d} receipt base hash matches neither promoted parent nor lineage"
                        )
                counts = receipt.get("validation_counts", {})
                for split in ("train", "test", "arc-gen", "metamorphic"):
                    if split not in counts:
                        raise RuntimeError(f"task{task:03d} receipt lacks {split} counts")
                if int(counts.get("total", {}).get("evaluated", 0)) <= 0:
                    raise RuntimeError(f"task{task:03d} receipt has no evaluated official cases")
                if int(receipt.get("crashes", 0)) != 0:
                    raise RuntimeError(f"task{task:03d} receipt records crashes")
                if receipt.get("official_memory") != memory or receipt.get("official_params") != params:
                    raise RuntimeError(f"task{task:03d} receipt official cost does not match rescore")
                if not receipt.get("generator_version") or not isinstance(receipt.get("seeds"), list):
                    raise RuntimeError(f"task{task:03d} receipt lacks generator version/seeds")
                signature = receipt.get("candidate_runtime_signature", {})
                if signature.get("sha256") != runtime_signature(staged[task]).get("sha256"):
                    raise RuntimeError(f"task{task:03d} runtime signature does not match staged model")
            source = "full_rescore_complete_lineage" if hidden_complete else "full_rescore"
        else:
            cached = cached_score(database, task, staged_hash[task])
            if not cached or not cached[0] or cached[3] is None:
                raise RuntimeError(f"task{task:03d} lacks a full exact promoted-hash cache entry")
            _, memory, params, points, _, _, hidden_complete = cached
            source = "cached_full_exact_promoted_hash"
        parent_cached = cached_score(database, task, parent_hash[task])
        if not parent_cached or parent_cached[3] is None:
            raise RuntimeError(f"task{task:03d} parent score missing from registry")
        parent_points = float(parent_cached[3])
        total += float(points)
        parent_total += parent_points
        rows.append({
            "task": task,
            "memory": memory,
            "params": params,
            "cost": memory + params,
            "points": points,
            "delta": float(points) - parent_points,
            "score_source": source,
        })

    result = {
        "model_count": 400,
        "changed_tasks": changed,
        "checker_static_pass": 400,
        "parent_local_total": parent_total,
        "staged_local_total": total,
        "aggregate_delta": total - parent_total,
        "changed": [row for row in rows if row["task"] in changed],
        "validation": "all 400 official scores accounted; changed tasks fully rescored; unchanged exact hashes cached",
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
