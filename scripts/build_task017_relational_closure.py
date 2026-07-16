#!/usr/bin/env python3
"""Build and gate the 10-parameter relational-closure solution for task017."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data/raw/neurogolf-2026/neurogolf_utils"))
import neurogolf_utils as U  # noqa: E402
from candidate_registry import runtime_signature, tensor_safety  # noqa: E402
from golf_equiv import score_model_detailed  # noqa: E402
from validation_core import onehot_grid, threshold_full_output  # noqa: E402


TASK = 17
PINNED_ORT = "1.24.4"
GENERATOR_VERSION = "task017_relational_closure/v1"
EXPECTED_SHA256 = "2a2083dfa738779bdaf6f359c16776c885b42d3f63c169d1317fa233d0bfec30"
EQUATION = "ndrk,nekl,nclm,ndmp,neps,d,e,c->ncrs"
SEEDS = [17017, 17018]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def build_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    vector = numpy_helper.from_array(
        np.array([0.0] + [1.0] * 9, dtype=np.float32), name="v"
    )
    node = helper.make_node(
        "Einsum",
        ["input", "input", "input", "input", "input", "v", "v", "v"],
        ["output"],
        equation=EQUATION,
    )
    graph = helper.make_graph(
        [node], "task017_relational_closure", [input_info], [output_info], [vector]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    return model


def make_session(path: Path) -> ort.InferenceSession:
    model = U.sanitize_model(onnx.load(path))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), options)


def predicts(session: ort.InferenceSession, damaged: np.ndarray, target: np.ndarray) -> bool:
    raw = session.run(["output"], {"input": onehot_grid(damaged.tolist())})[0]
    expected = onehot_grid(target.tolist()).astype(bool)
    return bool(np.array_equal(threshold_full_output(raw), expected))


def support_validation(session: ort.InferenceSession, outputs: list[np.ndarray]) -> dict:
    rngs = [np.random.default_rng(seed) for seed in SEEDS]
    evaluated = correct = crashes = 0
    families = {"conjugate_periodic_shift": 0, "conjugate_reflection": 0}
    for index, base in enumerate(outputs):
        if base.shape[0] != base.shape[1] or max(base.shape) > 30:
            continue
        for lane, rng in enumerate(rngs):
            shift = int(rng.integers(0, base.shape[0]))
            target = np.roll(np.roll(base, shift, axis=0), shift, axis=1)
            if (index + lane) % 3 == 1:
                target = target.T
            elif (index + lane) % 3 == 2:
                target = np.rot90(target, 2)
            family = "conjugate_periodic_shift" if (index + lane) % 3 == 0 else "conjugate_reflection"
            damaged = target.copy()
            hole_rate = float(rng.uniform(0.03, 0.15))
            damaged[rng.random(damaged.shape) < hole_rate] = 0
            evaluated += 1
            try:
                if predicts(session, damaged, target):
                    correct += 1
                    families[family] += 1
            except Exception:
                crashes += 1
    return {
        "supplied": evaluated,
        "evaluated": evaluated,
        "skipped_oversize": 0,
        "correct": correct,
        "wrong": evaluated - correct,
        "crashes": crashes,
        "families": families,
    }


def diagnostic_d4(session: ort.InferenceSession, outputs: list[np.ndarray]) -> dict:
    transforms = {
        "identity": lambda grid: grid,
        "rotate90_one_sided": lambda grid: np.rot90(grid, 1),
        "rotate180_conjugate": lambda grid: np.rot90(grid, 2),
        "rotate270_one_sided": lambda grid: np.rot90(grid, 3),
        "flip_horizontal_one_sided": lambda grid: np.flip(grid, 1),
        "flip_vertical_one_sided": lambda grid: np.flip(grid, 0),
        "transpose_conjugate": lambda grid: grid.T,
        "anti_transpose_conjugate": lambda grid: np.fliplr(np.flipud(grid)).T,
        "translate_rows_only": lambda grid: np.roll(grid, 1, axis=0),
        "translate_cols_only": lambda grid: np.roll(grid, 1, axis=1),
    }
    rng = np.random.default_rng(17019)
    sample = outputs[:32]
    result = {}
    for name, transform in transforms.items():
        passed = crashes = 0
        for base in sample:
            target = transform(base)
            damaged = target.copy()
            damaged[rng.random(damaged.shape) < 0.08] = 0
            try:
                passed += int(predicts(session, damaged, target))
            except Exception:
                crashes += 1
        result[name] = {
            "passed": passed,
            "evaluated": len(sample),
            "crashes": crashes,
            "evidence_use": "diagnostic_only",
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path,
        default=ROOT / "data/processed/task017_relational_closure",
    )
    parser.add_argument(
        "--base", type=Path,
        default=ROOT / "best_solution/runs/54699712/models/task017.onnx",
    )
    args = parser.parse_args()

    if ort.__version__ != PINNED_ORT:
        raise RuntimeError(f"onnxruntime {ort.__version__} != pinned {PINNED_ORT}")
    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / "task017.onnx"
    onnx.save(build_model(), model_path)
    candidate_sha = digest(model_path)
    if candidate_sha != EXPECTED_SHA256:
        raise RuntimeError(f"nondeterministic model hash {candidate_sha} != {EXPECTED_SHA256}")

    model = onnx.load(model_path)
    onnx.checker.check_model(model, full_check=True)
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    for value in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info):
        dimensions = value.type.tensor_type.shape.dim
        if any(not dim.HasField("dim_value") or dim.dim_value <= 0 for dim in dimensions):
            raise RuntimeError(f"non-static inferred shape: {value.name}")
    static_ok, runtime_safe, runtime_reason = tensor_safety(model_path)
    if not static_ok or not runtime_safe:
        raise RuntimeError(f"runtime gate failed: {runtime_reason}")

    task = json.loads((ROOT / "data/raw/neurogolf-2026/task017.json").read_text())
    official = score_model_detailed(str(model_path), TASK)
    total = official["example_counts"]["total"]
    if not (
        official["wrong"] == 0 and total["evaluated"] == 266
        and total["correct"] == 266 and total["crashes"] == 0
        and official["memory"] == 0 and official["params"] == 10
    ):
        raise RuntimeError(f"official gate failed: {official}")

    session = make_session(model_path)
    outputs = [
        np.asarray(example["output"], dtype=np.int64)
        for split in ("train", "test", "arc-gen")
        for example in task[split]
    ]
    support = support_validation(session, outputs)
    if support["wrong"] or support["crashes"] or support["evaluated"] == 0:
        raise RuntimeError(f"task-support gate failed: {support}")
    diagnostics = diagnostic_d4(session, outputs)

    base = score_model_detailed(str(args.base), TASK)
    base_cost = base["memory"] + base["params"]
    candidate_cost = official["memory"] + official["params"]
    receipt = {
        "receipt_version": 2,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "task": TASK,
        "candidate": str(model_path.resolve()),
        "candidate_sha256": candidate_sha,
        "base": str(args.base.resolve()),
        "base_sha256": digest(args.base),
        "evidence_class": "TASK_SUPPORT",
        "generator_version": GENERATOR_VERSION,
        "seeds": SEEDS,
        "status": "ACCEPT",
        "reason": "official_exact_and_in_support_relational_closure",
        "equivalent": False,
        "checker_static_ok": static_ok,
        "runtime_safe": runtime_safe,
        "runtime_reason": runtime_reason,
        "runtime": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "platform": platform.platform(),
        },
        "candidate_runtime_signature": runtime_signature(model_path),
        "base_runtime_signature": runtime_signature(args.base),
        "candidate_wrong": official["wrong"],
        "candidate_memory": official["memory"],
        "candidate_params": official["params"],
        "candidate_points": official["points"],
        "official_memory": official["memory"],
        "official_params": official["params"],
        "base_wrong": base["wrong"],
        "base_memory": base["memory"],
        "base_params": base["params"],
        "base_points": base["points"],
        "base_cost": base_cost,
        "candidate_cost": candidate_cost,
        "point_gain": official["points"] - base["points"],
        "validation_counts": {
            **official["example_counts"],
            "metamorphic": support,
        },
        "skipped_cases": official["example_counts"]["total"]["skipped_oversize"],
        "crashes": official["example_counts"]["total"]["crashes"] + support["crashes"],
        "evaluated": support["evaluated"],
        "diagnostics": {
            "d4_and_one_sided_transforms": diagnostics,
            "note": "One-sided rotations/reflections/translations are out of task support and are diagnostic only.",
        },
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    summary = {
        "model": str(model_path),
        "sha256": candidate_sha,
        "official": official,
        "support": support,
        "diagnostic_failures": {
            key: value for key, value in diagnostics.items()
            if value["passed"] != value["evaluated"]
        },
        "cost": candidate_cost,
        "points": 25.0 - math.log(candidate_cost),
        "point_gain": receipt["point_gain"],
        "receipt": str(args.out / "receipt.json"),
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
