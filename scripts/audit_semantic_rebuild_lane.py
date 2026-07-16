#!/usr/bin/env python3
"""Audit the priority semantic-rebuild lane against its submission thresholds.

This is deliberately not an oracle-equivalence gate.  Each selected representation
is scored directly on every supplied train/test/arc-gen example, then checked for
static shape/runtime safety and the explicit 4.5x-cost / +1.5-point probe bar.
Candidates that miss either bar remain local and cannot be packaged by this audit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from candidate_registry import tensor_safety  # noqa: E402
from golf_equiv import score_model  # noqa: E402


PRIORITY = {
    54: {
        "candidate": "data/processed/agent_task054_probe/task054_compact.onnx",
        "rule": "compact motif-index/rectangle construction",
        "evidence": "data/processed/agent_task054_probe",
    },
    18: {
        "candidate": "data/processed/agent_task018_extra22_20260713/task018_clean.onnx",
        "rule": "clean template-matching representation",
        "evidence": "data/processed/task018_floor_audit/report.md",
    },
    173: {
        "candidate": "data/processed/agent_task173_crop25_safe_topk/task173.onnx",
        "rule": "cropped prototype/stamp extraction",
        "evidence": "data/processed/agent_task173_crop25_safe_topk",
    },
    255: {
        "candidate": "data/processed/override_task255_20260713/task255.onnx",
        "rule": "bounded overlap/coordinate rule",
        "evidence": "data/processed/agent_predicate_pushdown28_20260713/report.md",
    },
    233: {
        "candidate": "data/processed/agent_task233_reduce_before_min/task233.onnx",
        "rule": "motif bit-code reduction before clamp",
        "evidence": "data/processed/agent_task233_reduce_before_min/report.json",
    },
    286: {
        "candidate": "data/processed/task286_parity_slice/task286.onnx",
        "rule": "parity-slice cellular rule",
        "evidence": "data/processed/task286_parity_slice/validation.json",
    },
    187: {
        "candidate": "data/processed/rebuild_w4/task187.onnx",
        "rule": "from-scratch enclosure/closure rule",
        "evidence": "data/processed/task187_closure_probe/metrics.json",
    },
    349: {
        "candidate": "data/processed/rebuild_w4/task349.onnx",
        "rule": "from-scratch halo/ray construction",
        "evidence": "data/processed/agent_task349_probe/report.json",
    },
}


def score(path: Path, task: int) -> dict:
    wrong, memory, params, points = score_model(str(path), task)
    static_ok, runtime_safe, reason = tensor_safety(path)
    return {
        "path": str(path.relative_to(ROOT)),
        "wrong_supplied_examples": wrong,
        "memory": memory,
        "params": params,
        "cost": None if memory is None else memory + params,
        "points": points,
        "static_ok": static_ok,
        "runtime_safe": runtime_safe,
        "runtime_reason": reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-ref", default="54662682")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for task, spec in PRIORITY.items():
        current_path = ROOT / "best_solution" / "runs" / args.parent_ref / "models" / f"task{task:03d}.onnx"
        candidate_path = ROOT / spec["candidate"]
        if not candidate_path.is_file():
            raise RuntimeError(f"missing semantic candidate for task{task:03d}: {candidate_path}")
        current = score(current_path, task)
        candidate = score(candidate_path, task)
        ratio = None
        gain = None
        if current["cost"] is not None and candidate["cost"]:
            ratio = current["cost"] / candidate["cost"]
            gain = candidate["points"] - current["points"]
        qualifies = bool(
            candidate["wrong_supplied_examples"] == 0
            and candidate["static_ok"] and candidate["runtime_safe"]
            and ratio is not None and ratio >= 4.5
            and gain is not None and gain >= 1.5
        )
        rows.append({
            "task": task,
            "rule": spec["rule"],
            "validation_evidence": spec["evidence"],
            "current": current,
            "semantic_candidate": candidate,
            "cost_reduction_factor": ratio,
            "predicted_point_gain": gain,
            "thresholds": {"minimum_cost_reduction_factor": 4.5, "minimum_point_gain": 1.5},
            "qualifies_for_isolated_probe": qualifies,
        })

    result = {
        "audited_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parent_ref": args.parent_ref,
        "validation_policy": (
            "direct supplied train/test/arc-gen scoring plus static/runtime checks; "
            "no current-model random-OOD equivalence requirement"
        ),
        "tasks": rows,
        "qualifying_tasks": [row["task"] for row in rows if row["qualifies_for_isolated_probe"]],
        "submission_created": False,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
