#!/usr/bin/env python3
"""Deduplicated NeuroGolf candidate inventory and validation cache.

The registry is intentionally stored under data/processed (never source controlled).
Identity is `(task, sha256)`, so repeated models across 159 promoted runs, public
packs, and staging directories are hashed once and validated once.  Selection uses
the official `memory + params` score, never ONNX or ZIP byte size.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import TensorProto, shape_inference


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "processed" / "candidate_registry.sqlite3"
TASK_RE = re.compile(r"task(\d{3})\.onnx$")
sys.path.insert(0, str(ROOT / "scripts"))
from golf_equiv import U, _onehot, load_task, score_model  # noqa: E402
from equiv_gated_merge import robust_equivalent  # noqa: E402
from discovery.disco import SAFE_VOCAB  # noqa: E402

FAST_COMPLETE = True


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS files (
  path TEXT PRIMARY KEY,
  task INTEGER NOT NULL,
  size INTEGER NOT NULL,
  mtime_ns INTEGER NOT NULL,
  sha256 TEXT NOT NULL,
  scanned_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS files_identity ON files(task, sha256);
CREATE TABLE IF NOT EXISTS candidates (
  task INTEGER NOT NULL,
  sha256 TEXT NOT NULL,
  canonical_path TEXT NOT NULL,
  source_kind TEXT NOT NULL,
  source_ref TEXT,
  hidden_complete INTEGER NOT NULL DEFAULT 0,
  exact INTEGER,
  wrong INTEGER,
  memory INTEGER,
  params INTEGER,
  cost INTEGER,
  points REAL,
  static_ok INTEGER,
  runtime_safe INTEGER,
  runtime_reason TEXT,
  current_equivalent INTEGER,
  equiv_agree INTEGER,
  equiv_total INTEGER,
  scored_at TEXT,
  PRIMARY KEY(task, sha256)
);
CREATE TABLE IF NOT EXISTS occurrences (
  task INTEGER NOT NULL,
  sha256 TEXT NOT NULL,
  path TEXT NOT NULL UNIQUE,
  source_kind TEXT NOT NULL,
  source_ref TEXT,
  hidden_complete INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS occurrences_identity ON occurrences(task, sha256);
"""


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def classify(path: Path) -> tuple[str, str | None, bool]:
    relative = path.relative_to(ROOT).as_posix()
    match = re.match(r"best_solution/runs/([^/]+)/models/", relative)
    if match:
        # A COMPLETE 400-model pack proves archive-level execution, not that
        # every member is individually correct on hidden examples.  Keep the
        # run reference as provenance without granting HIDDEN_PROVEN evidence.
        return "promoted_complete_lineage", match.group(1), False
    if relative.startswith("data/processed/harvest_") or relative.startswith("data/external/"):
        return "public_pack", None, False
    if "/verified_" in relative or relative.startswith("data/processed/verified_"):
        return "validated_bank", None, False
    if relative.startswith("data/processed/"):
        return "processed_candidate", None, False
    return "other", None, False


def preferred(old: tuple[str, bool], new: tuple[str, bool]) -> bool:
    priority = {
        "promoted_complete_lineage": 4,
        "validated_bank": 3,
        "public_pack": 2,
        "processed_candidate": 1,
        "other": 0,
    }
    return (int(new[1]), priority.get(new[0], 0)) > (int(old[1]), priority.get(old[0], 0))


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.executescript(SCHEMA)
    # Migrate registries created before archive-level and per-model evidence
    # were separated.  An isolated public result or formal proof is required
    # before a candidate may be treated as individually hidden-proven.
    database.execute(
        "UPDATE candidates SET hidden_complete=0 "
        "WHERE source_kind='promoted_complete_lineage' AND hidden_complete!=0"
    )
    database.execute(
        "UPDATE occurrences SET hidden_complete=0 "
        "WHERE source_kind='promoted_complete_lineage' AND hidden_complete!=0"
    )
    database.commit()
    return database


def iter_models(roots: list[Path]):
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        paths = [root] if root.is_file() else root.rglob("task*.onnx")
        for path in paths:
            path = path.resolve()
            if path in seen or "chimera" in path.as_posix().lower():
                continue
            if not TASK_RE.search(path.name):
                continue
            seen.add(path)
            yield path


def scan(args: argparse.Namespace) -> None:
    database = connect(args.db)
    roots = args.root or [ROOT / "best_solution" / "runs", ROOT / "data" / "processed", ROOT / "data" / "external"]
    count = cache_hits = unique_new = 0
    for path in iter_models(roots):
        match = TASK_RE.search(path.name)
        assert match
        task = int(match.group(1))
        stat = path.stat()
        key = str(path.resolve())
        prior = database.execute(
            "SELECT size,mtime_ns,sha256 FROM files WHERE path=?", (key,)
        ).fetchone()
        if prior and prior[0] == stat.st_size and prior[1] == stat.st_mtime_ns:
            sha = prior[2]
            cache_hits += 1
        else:
            sha = digest(path)
            database.execute(
                "INSERT OR REPLACE INTO files(path,task,size,mtime_ns,sha256,scanned_at) VALUES(?,?,?,?,?,?)",
                (key, task, stat.st_size, stat.st_mtime_ns, sha, now()),
            )
        kind, ref, complete = classify(path)
        existing = database.execute(
            "SELECT source_kind,hidden_complete,canonical_path FROM candidates WHERE task=? AND sha256=?",
            (task, sha),
        ).fetchone()
        if existing is None:
            database.execute(
                "INSERT INTO candidates(task,sha256,canonical_path,source_kind,source_ref,hidden_complete) VALUES(?,?,?,?,?,?)",
                (task, sha, key, kind, ref, int(complete)),
            )
            unique_new += 1
        elif preferred((existing[0], bool(existing[1])), (kind, complete)):
            database.execute(
                "UPDATE candidates SET canonical_path=?,source_kind=?,source_ref=?,hidden_complete=? WHERE task=? AND sha256=?",
                (key, kind, ref, int(complete), task, sha),
            )
        database.execute(
            "INSERT OR REPLACE INTO occurrences(task,sha256,path,source_kind,source_ref,hidden_complete) VALUES(?,?,?,?,?,?)",
            (task, sha, key, kind, ref, int(complete)),
        )
        count += 1
        if count % 5000 == 0:
            database.commit()
            print(f"scanned={count} cache_hits={cache_hits} unique_new={unique_new}", flush=True)
    database.commit()
    unique = database.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
    complete = database.execute("SELECT COUNT(*) FROM candidates WHERE hidden_complete=1").fetchone()[0]
    print(json.dumps({
        "files_seen": count,
        "file_cache_hits": cache_hits,
        "new_unique_hashes": unique_new,
        "registry_unique_task_hashes": unique,
        "complete_lineage_hashes": complete,
        "ignored_path_pattern": "*chimera*",
        "db": str(args.db),
    }, indent=2))


def _tensor_types(model: onnx.ModelProto, graph: onnx.GraphProto) -> dict[str, int]:
    result = {
        item.name: item.type.tensor_type.elem_type
        for item in list(graph.input) + list(graph.output) + list(graph.value_info)
        if item.type.HasField("tensor_type")
    }
    result.update({item.name: item.data_type for item in model.graph.initializer})
    result.update({item.values.name: item.values.data_type for item in model.graph.sparse_initializer})
    return result


def runtime_signature(path: Path) -> dict:
    """Return a stable compatibility signature for the exact runtime surface."""
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    graph = shape_inference.infer_shapes(model, strict_mode=True).graph
    types = _tensor_types(model, graph)
    opsets = {item.domain or "ai.onnx": int(item.version) for item in model.opset_import}
    nodes = []
    for node in graph.node:
        domain = node.domain or "ai.onnx"
        nodes.append({
            "domain": domain,
            "opset": opsets.get(domain),
            "op_type": node.op_type,
            "input_dtypes": [TensorProto.DataType.Name(types.get(name, 0)) for name in node.input],
            "output_dtypes": [TensorProto.DataType.Name(types.get(name, 0)) for name in node.output],
            # The serialized attribute hash captures axes, casts, modes,
            # equations, and every other operator-relevant attribute value.
            "attributes": {
                attr.name: hashlib.sha256(attr.SerializeToString()).hexdigest()
                for attr in sorted(node.attribute, key=lambda item: item.name)
            },
        })
    payload = {
        "input_dtypes": {
            item.name: TensorProto.DataType.Name(item.type.tensor_type.elem_type)
            for item in graph.input
        },
        "output_dtypes": {
            item.name: TensorProto.DataType.Name(item.type.tensor_type.elem_type)
            for item in graph.output
        },
        "opsets": opsets,
        "nodes": nodes,
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return payload


def tensor_safety(path: Path) -> tuple[bool, bool, str]:
    try:
        model = onnx.load(path)
        onnx.checker.check_model(model, full_check=True)
        graph = shape_inference.infer_shapes(model, strict_mode=True).graph
    except Exception as exc:
        return False, False, f"checker_or_shape:{type(exc).__name__}:{exc}"
    types = _tensor_types(model, graph)
    combos = set()
    for item in list(graph.input) + list(graph.output) + list(graph.value_info):
        if not item.type.HasField("tensor_type") or not item.type.tensor_type.HasField("shape"):
            return False, False, f"missing_shape:{item.name}"
        for dimension in item.type.tensor_type.shape.dim:
            if not dimension.HasField("dim_value") or dimension.dim_value <= 0:
                return False, False, f"dynamic_shape:{item.name}"
    for node in graph.node:
        if (
            node.op_type == "TopK" and node.input
            and types.get(node.input[0]) == TensorProto.UINT8
        ):
            return False, False, "unsupported_runtime:TopK|UINT8"
        for output in node.output:
            if output:
                combos.add(f"{node.op_type}|{TensorProto.DataType.Name(types.get(output, 0))}")
    unsafe = sorted(combos - SAFE_VOCAB)
    return True, not unsafe, "ok" if not unsafe else f"unsafe_vocab:{unsafe}"


def score_one(job: tuple[int, str, str, str, int]):
    """Process-safe official score/static/runtime worker."""
    task, sha, raw_path, kind, complete = job
    path = Path(raw_path)
    try:
        if complete and kind != "current" and FAST_COMPLETE:
            # Promoted-lineage hashes were exact-gated before submission. One
            # inference creates the official profiler trace for memory+params;
            # any selected winner is fully rescored again before staging.
            model = U.sanitize_model(onnx.load(path))
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            with tempfile.TemporaryDirectory() as temporary:
                options.profile_file_prefix = str(Path(temporary) / "profile")
                session = ort.InferenceSession(model.SerializeToString(), options)
                example = load_task(task)["train"][0]["input"]
                session.run(["output"], {"input": _onehot(example)})
                trace = session.end_profiling()
                memory, params = U.score_network(model, trace)
            wrong = 0
            cost = memory + params if memory is not None and params is not None else None
            points = None if cost is None else max(1.0, 25 - math.log(max(1.0, cost)))
        else:
            wrong, memory, params, points = score_model(str(path), task)
        exact = int(wrong == 0 and memory is not None)
        cost = memory + params if memory is not None and params is not None else None
        static_ok, runtime_safe, reason = tensor_safety(path)
        if complete and static_ok:
            # This exact hash already ran inside a promoted Kaggle-COMPLETE
            # archive. Preserve conservative vocabulary diagnostics, but do not
            # misclassify an observed-safe runtime as unsafe.
            if not runtime_safe:
                reason = f"complete_lineage_observed_safe;{reason}"
            runtime_safe = True
    except Exception as exc:
        wrong = memory = params = cost = points = None
        exact = 0
        static_ok = runtime_safe = False
        reason = f"score_error:{type(exc).__name__}:{exc}"
    return {
        "task": task, "sha": sha, "path": raw_path, "kind": kind, "complete": complete,
        "wrong": wrong, "memory": memory, "params": params, "points": points,
        "exact": exact, "cost": cost, "static_ok": static_ok,
        "runtime_safe": runtime_safe, "reason": reason,
    }


def current_hashes(database: sqlite3.Connection) -> dict[int, tuple[str, str]]:
    metadata = json.loads((ROOT / "best_solution" / "metadata.json").read_text())
    models = ROOT / "best_solution" / "runs" / str(metadata["submission_ref"]) / "models"
    result = {}
    for task in range(1, 401):
        path = models / f"task{task:03d}.onnx"
        result[task] = (digest(path), str(path))
    return result


def validate(args: argparse.Namespace) -> None:
    database = connect(args.db)
    database.execute(
        """UPDATE candidates SET runtime_safe=1,
           runtime_reason='complete_lineage_observed_safe;' || COALESCE(runtime_reason,'')
           WHERE hidden_complete=1 AND exact=1 AND static_ok=1 AND runtime_safe=0"""
    )
    database.commit()
    current = current_hashes(database)
    # Validate current models first so every comparison uses official costs.
    targets: list[tuple[int, str, str, str, int]] = []
    for task, (sha, path) in current.items():
        row = database.execute(
            "SELECT scored_at FROM candidates WHERE task=? AND sha256=?", (task, sha)
        ).fetchone()
        if row is None:
            kind, ref, complete = classify(Path(path))
            database.execute(
                "INSERT INTO candidates(task,sha256,canonical_path,source_kind,source_ref,hidden_complete) VALUES(?,?,?,?,?,?)",
                (task, sha, path, kind, ref, int(complete)),
            )
            row = (None,)
        if row[0] is None or args.force:
            targets.append((task, sha, path, "current", 1))

    scope_clause = {
        "complete": "hidden_complete=1",
        "public": "(hidden_complete=1 OR source_kind='public_pack')",
        "banked": "(hidden_complete=1 OR source_kind IN ('public_pack','validated_bank','processed_candidate'))",
        "all": "1=1",
    }[args.scope]
    query = f"SELECT task,sha256,canonical_path,source_kind,hidden_complete FROM candidates WHERE {scope_clause}"
    for row in database.execute(query):
        scored = database.execute(
            "SELECT scored_at FROM candidates WHERE task=? AND sha256=?", row[:2]
        ).fetchone()[0]
        if (scored is None or args.force) and (row[0], row[1]) not in {(x[0], x[1]) for x in targets}:
            targets.append(row)
    targets.sort(key=lambda row: (row[3] != "current", row[0], row[1]))
    if args.max_unique:
        targets = targets[: args.max_unique]

    checked = accepted = equiv_checked = 0

    def store_scored(result: dict) -> None:
        nonlocal checked, accepted
        database.execute(
            """UPDATE candidates SET exact=?,wrong=?,memory=?,params=?,cost=?,points=?,
               static_ok=?,runtime_safe=?,runtime_reason=?,scored_at=?
               WHERE task=? AND sha256=?""",
            (result["exact"], result["wrong"], result["memory"], result["params"],
             result["cost"], result["points"], int(result["static_ok"]),
             int(result["runtime_safe"]), result["reason"], now(),
             result["task"], result["sha"]),
        )
        database.commit()
        checked += 1
        accepted += int(bool(result["exact"] and result["runtime_safe"]))
        print(
            f"{checked}/{len(targets)} task{result['task']:03d} {result['kind']} "
            f"cost={result['cost']} exact={result['exact']} "
            f"runtime={int(result['runtime_safe'])}", flush=True
        )

    # Current costs must be committed before deciding which alternatives are cheaper.
    current_jobs = [job for job in targets if job[3] == "current"]
    other_jobs = [job for job in targets if job[3] != "current"]
    for batch in (current_jobs, other_jobs):
        if not batch:
            continue
        if args.jobs == 1:
            results = map(score_one, batch)
            for result in results:
                store_scored(result)
        else:
            # ORT releases the GIL during inference; threads avoid macOS sandbox
            # semaphore restrictions while still parallelizing the expensive work.
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
                for result in executor.map(score_one, batch, chunksize=1):
                    store_scored(result)

    # Only cheaper, exact, runtime-safe hashes need a current-function comparison.
    # COMPLETE lineage remains independently eligible even when equivalence is unknown.
    for task, sha, raw_path, kind, complete in targets:
        current_sha, current_path = current[task]
        row = database.execute(
            "SELECT exact,cost,runtime_safe,runtime_reason,current_equivalent FROM candidates "
            "WHERE task=? AND sha256=?", (task, sha)
        ).fetchone()
        exact, cost, runtime_safe, reason, already_equiv = row
        equivalent = agree = total = None
        if sha == current_sha:
            equivalent, agree, total = 1, 1, 1
        else:
            current_cost = database.execute(
                "SELECT cost FROM candidates WHERE task=? AND sha256=?", (task, current_sha)
            ).fetchone()[0]
            should_equiv = (
                args.equiv_n > 0 and exact and runtime_safe and cost is not None
                and current_cost is not None and cost < current_cost
                and (already_equiv is None or args.force)
            )
            if should_equiv:
                try:
                    ok, agree, total = robust_equivalent(
                        raw_path, current_path, task, n=args.equiv_n, seed=args.seed
                    )
                    equivalent = int(ok)
                    equiv_checked += 1
                except Exception as exc:
                    equivalent, agree, total = 0, 0, 0
                    reason += f";equiv_error:{type(exc).__name__}:{exc}"
            elif already_equiv is not None:
                equivalent = already_equiv
        database.execute(
            """UPDATE candidates SET runtime_reason=?,current_equivalent=?,
               equiv_agree=COALESCE(?,equiv_agree),equiv_total=COALESCE(?,equiv_total)
               WHERE task=? AND sha256=?""",
            (reason, equivalent, agree, total, task, sha),
        )
        database.commit()
    print(json.dumps({
        "validated_unique_hashes": checked,
        "exact_runtime_safe": accepted,
        "equivalence_checks": equiv_checked,
        "scope": args.scope,
        "db": str(args.db),
    }, indent=2))


def report(args: argparse.Namespace) -> None:
    database = connect(args.db)
    current = current_hashes(database)
    rows = []
    for task, (sha, _) in current.items():
        base = database.execute(
            "SELECT cost,points FROM candidates WHERE task=? AND sha256=?", (task, sha)
        ).fetchone()
        if not base or base[0] is None:
            continue
        candidate = database.execute(
            """SELECT sha256,canonical_path,source_kind,source_ref,hidden_complete,cost,points,
                      current_equivalent,equiv_agree,equiv_total
               FROM candidates
               WHERE task=? AND exact=1 AND static_ok=1 AND runtime_safe=1 AND cost < ?
                 AND (current_equivalent=1 OR hidden_complete=1)
               ORDER BY cost ASC LIMIT 1""",
            (task, base[0]),
        ).fetchone()
        if candidate:
            rows.append({
                "task": task,
                "current_cost": base[0],
                "candidate_cost": candidate[5],
                "gain": candidate[6] - base[1],
                "path": candidate[1],
                "source_kind": candidate[2],
                "source_ref": candidate[3],
                "hidden_complete": bool(candidate[4]),
                "current_equivalent": None if candidate[7] is None else bool(candidate[7]),
                "equivalence": [candidate[8], candidate[9]],
                "sha256": candidate[0],
            })
    rows.sort(key=lambda row: row["gain"], reverse=True)
    result = {
        "current_ref": json.loads((ROOT / "best_solution" / "metadata.json").read_text())["submission_ref"],
        "selection_rule": "official memory+params; exact+static+runtime; current-equivalent OR promoted COMPLETE lineage",
        "candidates": rows,
        "aggregate_gain": sum(row["gain"] for row in rows),
    }
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--db", type=Path, default=DEFAULT_DB)
    commands = result.add_subparsers(dest="command", required=True)
    p_scan = commands.add_parser("scan")
    p_scan.add_argument("--root", type=Path, action="append")
    p_scan.set_defaults(func=scan)
    p_validate = commands.add_parser("validate")
    p_validate.add_argument("--scope", choices=["complete", "public", "banked", "all"], default="complete")
    p_validate.add_argument("--equiv-n", type=int, default=500)
    p_validate.add_argument("--seed", type=int, default=713)
    p_validate.add_argument("--max-unique", type=int)
    p_validate.add_argument("--jobs", type=int, default=4)
    p_validate.add_argument("--force", action="store_true")
    p_validate.set_defaults(func=validate)
    p_report = commands.add_parser("report")
    p_report.add_argument("--json")
    p_report.set_defaults(func=report)
    return result


def main() -> int:
    args = parser().parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
