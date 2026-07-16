#!/usr/bin/env python3
"""Locked, parent-aware staging and promotion for NeuroGolf submissions.

This module deliberately keeps Kaggle submission state, the promoted metadata, and
the local 400-model archive tied to the same submission reference.  All mutating
commands take one advisory lock, refresh Kaggle before acting, and fail closed when
the expected parent is no longer both the promoted ref and Kaggle's best COMPLETE
submission.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "neurogolf-2026"
LIMIT = 100
LOCK_PATH = ROOT / "data" / "processed" / ".submission-promotion.lock"
METADATA_PATH = ROOT / "best_solution" / "metadata.json"
RUNS_DIR = ROOT / "best_solution" / "runs"
SUBMISSIONS_DIR = ROOT / "submissions"
EXPECTED_NAMES = {f"task{i:03d}.onnx" for i in range(1, 401)}


@contextlib.contextmanager
def exclusive_lock():
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def kaggle_submissions() -> list[dict[str, str]]:
    command = [
        "kaggle", "competitions", "submissions", "-c", COMPETITION,
        "--page-size", "100", "--csv",
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    # Old clients emit their upgrade warning on stdout. Locate the CSV header.
    lines = result.stdout.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("ref,fileName,"))
    except StopIteration as exc:
        raise RuntimeError(f"Kaggle output did not contain a CSV table: {result.stdout!r}") from exc
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def complete_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in rows if r.get("status", "").endswith("COMPLETE") and r.get("publicScore")]


def kaggle_best(rows: list[dict[str, str]]) -> dict[str, str]:
    complete = complete_rows(rows)
    if not complete:
        raise RuntimeError("Kaggle returned no COMPLETE scored submissions")
    return max(complete, key=lambda row: (float(row["publicScore"]), row["date"]))


def daily_usage(rows: list[dict[str, str]]) -> tuple[int, int]:
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    used = sum(row.get("date", "").startswith(today) for row in rows)
    return used, max(0, LIMIT - used)


def assert_parent(expected_parent: str, rows: list[dict[str, str]]) -> dict[str, str]:
    active = str(read_metadata()["submission_ref"])
    best = kaggle_best(rows)
    if active != expected_parent:
        raise RuntimeError(
            f"stale parent: expected {expected_parent}, promoted metadata is {active}"
        )
    if best["ref"] != expected_parent:
        raise RuntimeError(
            f"stale parent: expected {expected_parent}, Kaggle best COMPLETE is "
            f"{best['ref']} at {best['publicScore']}"
        )
    return best


def model_hashes(directory: Path) -> dict[str, str]:
    files = {path.name: path for path in directory.glob("task*.onnx")}
    missing = sorted(EXPECTED_NAMES - files.keys())
    extra = sorted(files.keys() - EXPECTED_NAMES)
    if missing or extra or len(files) != 400:
        raise RuntimeError(
            f"invalid model set: count={len(files)} missing={missing[:8]} extra={extra[:8]}"
        )
    return {name: sha256(files[name]) for name in sorted(files)}


def archive_names(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as archive:
        names = {name for name in archive.namelist() if not name.endswith("/")}
        if names != EXPECTED_NAMES:
            missing = sorted(EXPECTED_NAMES - names)
            extra = sorted(names - EXPECTED_NAMES)
            raise RuntimeError(
                f"invalid archive: count={len(names)} missing={missing[:8]} extra={extra[:8]}"
            )
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"corrupt member in archive: {bad}")
    return names


def changed_tasks(parent_dir: Path, candidate_dir: Path) -> list[str]:
    old = model_hashes(parent_dir)
    new = model_hashes(candidate_dir)
    return [name[4:7] for name in sorted(EXPECTED_NAMES) if old[name] != new[name]]


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def stage(args: argparse.Namespace) -> None:
    with exclusive_lock():
        rows = kaggle_submissions()
        best = assert_parent(args.expected_parent, rows)
        used, remaining = daily_usage(rows)
        if remaining <= 0:
            raise RuntimeError(f"daily submission allowance exhausted ({used}/{LIMIT})")

        parent_dir = RUNS_DIR / args.expected_parent / "models"
        if not parent_dir.is_dir():
            raise RuntimeError(f"missing promoted parent models: {parent_dir}")
        overrides: dict[str, Path] = {}
        for spec in args.override:
            task, separator, raw_path = spec.partition("=")
            if not separator or not task.isdigit() or not (1 <= int(task) <= 400):
                raise RuntimeError(f"override must be TASK=PATH, got {spec!r}")
            path = Path(raw_path).resolve()
            if not path.is_file():
                raise RuntimeError(f"missing override: {path}")
            overrides[f"task{int(task):03d}.onnx"] = path
        if not overrides:
            raise RuntimeError("at least one --override is required")

        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = ROOT / "data" / "processed" / f"{args.label}_{stamp}"
        temporary = run_dir.with_name(f".{run_dir.name}.{os.getpid()}.tmp")
        models = temporary / "models"
        models.mkdir(parents=True)
        try:
            for source in sorted(parent_dir.glob("task*.onnx")):
                shutil.copy2(source, models / source.name)
            for name, source in overrides.items():
                shutil.copy2(source, models / name)
            diff = changed_tasks(parent_dir, models)
            expected_diff = sorted(f"{int(task):03d}" for task in args.expected_diff)
            if diff != expected_diff:
                raise RuntimeError(f"unexpected diff set: actual={diff}, expected={expected_diff}")

            # Re-resolve immediately before packaging, while holding the writer lock.
            assert_parent(args.expected_parent, kaggle_submissions())
            csv_path = SUBMISSIONS_DIR / f"submission_{stamp}.csv"
            zip_path = SUBMISSIONS_DIR / f"submission_{stamp}.zip"
            SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["task", "model_path", "source_model_path"])
                for name in sorted(EXPECTED_NAMES):
                    source = overrides.get(name, parent_dir / name)
                    writer.writerow([name[:-5], str(run_dir / "models" / name), str(source)])
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for name in sorted(EXPECTED_NAMES):
                    archive.write(models / name, name)
            archive_names(zip_path)
            temporary.rename(run_dir)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

        summary = {
            "timestamp": stamp,
            "expected_parent": args.expected_parent,
            "parent_public_score": float(best["publicScore"]),
            "daily_used_before_staging": used,
            "daily_remaining_before_staging": remaining,
            "diff_tasks": diff,
            "model_count": 400,
            "run_dir": str(run_dir),
            "csv_path": str(csv_path),
            "zip_path": str(zip_path),
            "zip_sha256": sha256(zip_path),
        }
        atomic_json(run_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2))


def submit(args: argparse.Namespace) -> None:
    zip_path = Path(args.zip).resolve()
    archive_names(zip_path)
    with exclusive_lock():
        rows = kaggle_submissions()
        assert_parent(args.expected_parent, rows)
        used, remaining = daily_usage(rows)
        if remaining <= 0:
            raise RuntimeError(f"daily submission allowance exhausted ({used}/{LIMIT})")
        upload = SUBMISSIONS_DIR / "submission.zip"
        temporary = upload.with_name(f".{upload.name}.{os.getpid()}.tmp")
        shutil.copy2(zip_path, temporary)
        os.replace(temporary, upload)
        command = [
            "kaggle", "competitions", "submit", "-c", COMPETITION,
            "-f", str(upload), "-m", args.message,
        ]
        subprocess.run(command, check=True)


def promote(args: argparse.Namespace) -> None:
    zip_path = Path(args.zip).resolve()
    csv_path = Path(args.csv).resolve()
    archive_names(zip_path)
    with exclusive_lock():
        rows = kaggle_submissions()
        row = next((r for r in rows if r["ref"] == args.ref), None)
        if row is None or not row.get("status", "").endswith("COMPLETE"):
            raise RuntimeError(f"ref {args.ref} is not a COMPLETE Kaggle submission")
        if abs(float(row["publicScore"]) - args.score) > 1e-9:
            raise RuntimeError(
                f"score mismatch for {args.ref}: Kaggle={row['publicScore']} requested={args.score}"
            )
        current = read_metadata()
        current_score = float(current["public_score"])
        if args.score <= current_score and not args.allow_non_improving:
            raise RuntimeError(f"refusing non-improving promotion: {args.score} <= {current_score}")
        if kaggle_best(rows)["ref"] != args.ref:
            raise RuntimeError(f"refusing to promote {args.ref}: it is not Kaggle's best COMPLETE ref")

        destination = RUNS_DIR / args.ref
        if not destination.exists():
            temporary = RUNS_DIR / f".{args.ref}.{os.getpid()}.tmp"
            models = temporary / "models"
            models.mkdir(parents=True)
            try:
                with zipfile.ZipFile(zip_path) as archive:
                    archive.extractall(models)
                model_hashes(models)
                shutil.copy2(zip_path, temporary / "submission.zip")
                shutil.copy2(csv_path, temporary / "submission.csv")
                temporary.rename(destination)
            except BaseException:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
        elif model_hashes(destination / "models"):
            if sha256(destination / "submission.zip") != sha256(zip_path):
                raise RuntimeError(f"existing run {destination} has a different archive")

        prior = f"{current_score:.2f} ({current['submission_ref']})"
        prior_history = current.get("prior_best", "")
        metadata = dict(current)
        metadata.update(
            submission_ref=args.ref,
            submitted_at_utc=row["date"][:16].replace("T", " "),
            public_score=args.score,
            description=args.description,
            source_run=args.source_run,
            submission_zip=f"best_solution/runs/{args.ref}/submission.zip",
            provenance=args.provenance,
            prior_best=f"{prior}, {prior_history}" if prior_history else prior,
            model_count=400,
        )
        atomic_json(METADATA_PATH, metadata)
        print(json.dumps({"promoted": args.ref, "score": args.score, "prior": prior}, indent=2))


def status(_: argparse.Namespace) -> None:
    rows = kaggle_submissions()
    best = kaggle_best(rows)
    used, remaining = daily_usage(rows)
    active = read_metadata()
    print(json.dumps({
        "promoted_ref": str(active["submission_ref"]),
        "promoted_score": float(active["public_score"]),
        "kaggle_best_ref": best["ref"],
        "kaggle_best_score": float(best["publicScore"]),
        "daily_used": used,
        "daily_remaining": remaining,
    }, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    commands = result.add_subparsers(dest="command", required=True)
    p_status = commands.add_parser("status")
    p_status.set_defaults(func=status)

    p_stage = commands.add_parser("stage")
    p_stage.add_argument("--expected-parent", required=True)
    p_stage.add_argument("--override", action="append", default=[], metavar="TASK=PATH")
    p_stage.add_argument("--expected-diff", action="append", default=[], required=True)
    p_stage.add_argument("--label", required=True)
    p_stage.set_defaults(func=stage)

    p_submit = commands.add_parser("submit")
    p_submit.add_argument("--expected-parent", required=True)
    p_submit.add_argument("--zip", required=True)
    p_submit.add_argument("--message", required=True)
    p_submit.set_defaults(func=submit)

    p_promote = commands.add_parser("promote")
    p_promote.add_argument("--ref", required=True)
    p_promote.add_argument("--score", type=float, required=True)
    p_promote.add_argument("--zip", required=True)
    p_promote.add_argument("--csv", required=True)
    p_promote.add_argument("--description", required=True)
    p_promote.add_argument("--source-run", required=True)
    p_promote.add_argument("--provenance", required=True)
    p_promote.add_argument("--allow-non-improving", action="store_true")
    p_promote.set_defaults(func=promote)
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        args.func(args)
    except (RuntimeError, subprocess.CalledProcessError, OSError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
