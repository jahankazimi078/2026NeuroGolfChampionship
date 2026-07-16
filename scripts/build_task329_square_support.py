#!/usr/bin/env python3
"""Build the task329 odd-square middle-column specialization."""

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


TASK = 329
PINNED_ORT = "1.24.4"
GENERATOR_VERSION = "task329_square_support/v1"
EXPECTED_SHA256 = "2dc466f649b0b5adf42ecfc258d475a301d650398ecfb67f12e34f5609af34f7"
SEEDS = [329, 1337]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_model() -> onnx.ModelProto:
    square_sizes = np.asarray([[(2 * index + 1) ** 2] for index in range(30)], dtype=np.float32)
    basis = np.zeros((2, 10, 10), dtype=np.float32)
    basis[0] = np.eye(10, dtype=np.float32)
    basis[1, :, 0] = 1.0
    initializers = [
        numpy_helper.from_array(square_sizes, "sqvec"),
        numpy_helper.from_array(basis, "basis"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["total"], keepdims=0),
        helper.make_node("Equal", ["sqvec", "total"], ["midmask"]),
        helper.make_node("Not", ["midmask"], ["notmid"]),
        helper.make_node("Concat", ["midmask", "notmid"], ["selbool"], axis=1),
        helper.make_node("Cast", ["selbool"], ["selector"], to=TensorProto.FLOAT),
        helper.make_node(
            "Einsum", ["input", "basis", "selector"], ["output"],
            equation="bihw,kic,wk->bchw",
        ),
    ]
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    graph = helper.make_graph(nodes, "t329", [input_info], [output_info], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 10
    return model


def make_session(path: Path) -> ort.InferenceSession:
    model = U.sanitize_model(onnx.load(path))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), options)


def support_validation(session: ort.InferenceSession) -> dict:
    evaluated = correct = crashes = 0
    by_size = {str(size): {"evaluated": 0, "correct": 0} for size in (3, 5, 7, 9)}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for _ in range(500):
            size = int(rng.choice([3, 5, 7, 9]))
            grid = rng.integers(0, 10, size=(size, size), dtype=np.int64)
            target = np.zeros_like(grid)
            target[:, size // 2] = grid[:, size // 2]
            evaluated += 1
            by_size[str(size)]["evaluated"] += 1
            try:
                raw = session.run(["output"], {"input": onehot_grid(grid.tolist())})[0]
                expected = onehot_grid(target.tolist()).astype(bool)
                if np.array_equal(threshold_full_output(raw), expected):
                    correct += 1
                    by_size[str(size)]["correct"] += 1
            except Exception:
                crashes += 1
    return {
        "supplied": evaluated,
        "evaluated": evaluated,
        "skipped_oversize": 0,
        "correct": correct,
        "wrong": evaluated - correct,
        "crashes": crashes,
        "support": "odd square inputs of sizes 3,5,7,9; preserve the middle column and map all other cells to color 0",
        "by_size": by_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data/processed/task329_square_support"
    )
    parser.add_argument(
        "--base", type=Path,
        default=ROOT / "best_solution/runs/54702479/models/task329.onnx",
    )
    args = parser.parse_args()
    if ort.__version__ != PINNED_ORT:
        raise RuntimeError(f"onnxruntime {ort.__version__} != pinned {PINNED_ORT}")

    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / "task329.onnx"
    onnx.save(build_model(), model_path)
    candidate_sha = digest(model_path)
    if candidate_sha != EXPECTED_SHA256:
        raise RuntimeError(f"model hash {candidate_sha} != expected {EXPECTED_SHA256}")
    model = onnx.load(model_path)
    onnx.checker.check_model(model, full_check=True)
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    for value in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info):
        if any(
            not dimension.HasField("dim_value") or dimension.dim_value <= 0
            for dimension in value.type.tensor_type.shape.dim
        ):
            raise RuntimeError(f"non-static shape: {value.name}")
    static_ok, runtime_safe, runtime_reason = tensor_safety(model_path)
    if not static_ok or not runtime_safe:
        raise RuntimeError(runtime_reason)

    official = score_model_detailed(str(model_path), TASK)
    if official["wrong"] or official["memory"] != 364 or official["params"] != 230:
        raise RuntimeError(f"official gate failed: {official}")
    support = support_validation(make_session(model_path))
    if support["wrong"] or support["crashes"]:
        raise RuntimeError(f"task-support gate failed: {support}")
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
        "reason": "official_and_randomized_odd_square_support_exact",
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
        "validation_counts": {**official["example_counts"], "metamorphic": support},
        "skipped_cases": official["example_counts"]["total"]["skipped_oversize"],
        "crashes": official["example_counts"]["total"]["crashes"] + support["crashes"],
        "evaluated": support["evaluated"],
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    summary = {
        "model": str(model_path), "sha256": candidate_sha,
        "official": official, "support": support,
        "cost": candidate_cost, "points": 25.0 - math.log(candidate_cost),
        "point_gain": receipt["point_gain"], "receipt": str(args.out / "receipt.json"),
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
