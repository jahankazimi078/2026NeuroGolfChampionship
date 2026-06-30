#!/usr/bin/env python3
"""Periodic-repair ONNX templates: restore holes in a periodic tiling.

Rule family (task017-style): the grid is a doubly-periodic mosaic (equal row
and column period, varying per example) with rectangular holes of 0s; the
output fills every in-grid 0 from its congruence class. For each candidate
period p in 2..12 the model computes per-channel congruence-class votes with
a grouped fold+broadcast convolution pair (dilation p), tests validity (no
class containing two different nonzero colors), selects the smallest valid
period, and fills holes with the class color via ArgMax + integer Equal.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402


CHANNELS = 10
HEIGHT = 30
WIDTH = 30
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
PERIODS = list(range(2, 13))


@dataclass
class PeriodicRepairResult:
    task: int
    status: str
    examples: int = 0
    memory: int | None = None
    params: int | None = None
    estimated_points: float | None = None
    model_path: str | None = None
    reason: str | None = None


def repair(i: np.ndarray) -> np.ndarray | None:
    X = np.stack([(i == c).astype(float) for c in range(10)])
    for p in PERIODS:
        votes = np.zeros_like(X)
        for c in range(10):
            for rr in range(p):
                for cc in range(p):
                    votes[c, rr::p, cc::p] = X[c, rr::p, cc::p].sum()
        if (np.clip(votes[1:], 0, 1).sum(axis=0) > 1).any():
            continue
        fill_color = np.argmax(votes[1:], axis=0) + 1
        return np.where(i != 0, i, fill_color)
    return None


def detect_rule(examples: list[dict]) -> str | None:
    for ex in examples:
        i, o = np.array(ex["input"]), np.array(ex["output"])
        if i.shape != o.shape:
            return "input/output shapes differ"
        pred = repair(i)
        if pred is None:
            return "no valid period in 2..12"
        if not np.array_equal(pred, o):
            return "output is not a periodic hole repair"
    return None


def make_periodic_repair_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    chan_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    chan_mask[0, 0, 0, 0] = 0.0
    onehot_bg = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    onehot_bg[0, 0, 0, 0] = 1.0
    iota_ch = np.arange(CHANNELS, dtype=np.int64).reshape(1, CHANNELS, 1, 1)
    initializers = [
        numpy_helper.from_array(chan_mask, name="chan_mask"),
        numpy_helper.from_array(onehot_bg, name="onehot_bg"),
        numpy_helper.from_array(iota_ch, name="iota_ch"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "chan_mask"], ["colored"]),
        onnx.helper.make_node("ReduceSum", ["colored"], ["nonzero"], axes=[1], keepdims=1),
    ]
    vote_terms = []
    prev_notyet = None
    for p in PERIODS:
        k = (HEIGHT + p - 1) // p
        span = (k - 1) * p
        kern = np.ones((CHANNELS, 1, k, k), dtype=np.float32)
        initializers.append(numpy_helper.from_array(kern, name=f"K{p}"))
        nodes += [
            onnx.helper.make_node(
                "Conv", ["colored", f"K{p}"], [f"F{p}"],
                kernel_shape=[k, k], pads=[0, 0, span, span], dilations=[p, p], group=CHANNELS,
            ),
            onnx.helper.make_node(
                "Conv", [f"F{p}", f"K{p}"], [f"V{p}"],
                kernel_shape=[k, k], pads=[span, span, 0, 0], dilations=[p, p], group=CHANNELS,
            ),
            onnx.helper.make_node("Clip", [f"V{p}"], [f"has{p}"], min=0.0, max=1.0),
            onnx.helper.make_node("ReduceSum", [f"has{p}"], [f"ncol{p}"], axes=[1], keepdims=1),
            onnx.helper.make_node("Sub", [f"ncol{p}", "one"], [f"excess{p}"]),
            onnx.helper.make_node("Clip", [f"excess{p}"], [f"viol{p}"], min=0.0, max=1.0),
            onnx.helper.make_node("ReduceSum", [f"viol{p}"], [f"tviol{p}"], keepdims=1),
            onnx.helper.make_node("Clip", [f"tviol{p}"], [f"anyviol{p}"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", ["one", f"anyviol{p}"], [f"valid{p}"]),
        ]
        if prev_notyet is None:
            nodes.append(onnx.helper.make_node("Mul", [f"valid{p}", "one"], [f"sel{p}"]))
            nodes.append(onnx.helper.make_node("Sub", ["one", f"valid{p}"], [f"notyet{p}"]))
        else:
            nodes += [
                onnx.helper.make_node("Mul", [f"valid{p}", prev_notyet], [f"sel{p}"]),
                onnx.helper.make_node("Sub", ["one", f"valid{p}"], [f"inv{p}"]),
                onnx.helper.make_node("Mul", [prev_notyet, f"inv{p}"], [f"notyet{p}"]),
            ]
        prev_notyet = f"notyet{p}"
        nodes.append(onnx.helper.make_node("Mul", [f"V{p}", f"sel{p}"], [f"vsel{p}"]))
        vote_terms.append(f"vsel{p}")
    while len(vote_terms) > 1:
        a, b = vote_terms[0], vote_terms[1]
        merged = f"vm_{a}_{b}"
        nodes.append(onnx.helper.make_node("Add", [a, b], [merged]))
        vote_terms = [merged] + vote_terms[2:]
    votes = vote_terms[0]
    nodes += [
        onnx.helper.make_node("ArgMax", [votes], ["fill_idx"], axis=1, keepdims=1),
        onnx.helper.make_node("Equal", ["fill_idx", "iota_ch"], ["fill_oh_b"]),
        onnx.helper.make_node("Cast", ["fill_oh_b"], ["fill_oh"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Sub", ["present", "nonzero"], ["holes"]),
        onnx.helper.make_node("Mul", ["fill_oh", "holes"], ["fill_chan"]),
        onnx.helper.make_node("Mul", ["holes", "onehot_bg"], ["fill_bg"]),
        onnx.helper.make_node("Add", ["input", "fill_chan"], ["with_fill"]),
        onnx.helper.make_node("Sub", ["with_fill", "fill_bg"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "periodic_repair", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def verify_model(model_path: Path, examples: list[dict], task_num: int) -> tuple[int, int, float]:
    if model_path.stat().st_size > FILESIZE_LIMIT:
        raise RuntimeError(f"model file exceeds limit: {model_path.stat().st_size} bytes")
    sanitized = ng.sanitize_model(onnx.load(model_path))
    if sanitized is None:
        raise RuntimeError("sanitize_model failed")
    options = onnxruntime.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = str(model_path.parent / f"profile_task{task_num:03d}")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    right, wrong, _ = ng.verify_subset(session, examples)
    trace_path = session.end_profiling()
    if wrong:
        raise RuntimeError(f"{wrong} examples failed ({right} passed)")
    memory, params = ng.score_network(sanitized, trace_path)
    if memory is None or params is None or memory < 0 or params < 0:
        raise RuntimeError("cost measurement failed")
    points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))
    return int(memory), int(params), float(points)


def build_task(task_path: Path, model_dir: Path) -> PeriodicRepairResult:
    task_num = int(task_path.stem.removeprefix("task"))
    data = json.loads(task_path.read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    result = PeriodicRepairResult(task=task_num, status="unsolved", examples=len(examples))
    reason = detect_rule(examples)
    if reason is not None:
        result.reason = reason
        return result
    model_path = model_dir / f"task{task_num:03d}.onnx"
    onnx.save(make_periodic_repair_model(), model_path)
    try:
        memory, params, points = verify_model(model_path, examples, task_num)
    except Exception as exc:  # noqa: BLE001 - keep failed reason in metrics.
        model_path.unlink(missing_ok=True)
        result.status = "failed"
        result.reason = str(exc)
        return result
    return PeriodicRepairResult(
        task=task_num,
        status="solved",
        examples=len(examples),
        memory=memory,
        params=params,
        estimated_points=points,
        model_path=str(model_path),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "neurogolf-2026")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--task-ids", type=int, nargs="*", default=None)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.work_dir / f"periodic_repair_{timestamp}"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    task_paths = sorted(args.data_dir.glob("task*.json"))
    if args.task_ids is not None:
        wanted = {f"task{task_id:03d}.json" for task_id in args.task_ids}
        task_paths = [path for path in task_paths if path.name in wanted]

    results = []
    for idx, task_path in enumerate(task_paths, 1):
        result = build_task(task_path, model_dir)
        results.append(result)
        if result.status == "solved":
            print(
                f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} solved "
                f"mem={result.memory} params={result.params} est_points={result.estimated_points:.3f}",
                flush=True,
            )
        else:
            print(f"[{idx:03d}/{len(task_paths)}] task{result.task:03d} {result.status}: {result.reason}", flush=True)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")
    solved = [result for result in results if result.status == "solved"]
    summary = {
        "timestamp": timestamp,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "metrics_path": str(metrics_path),
        "tasks_considered": len(results),
        "tasks_solved": len(solved),
        "estimated_points": sum(result.estimated_points or 0.0 for result in solved),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if solved else 1


if __name__ == "__main__":
    raise SystemExit(main())
