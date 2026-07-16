#!/usr/bin/env python3
"""Build task313: continue a shifted 2-row, period-2/3 pattern over the canvas."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "neurogolf-2026"
OUT = ROOT / "data" / "processed" / "wf2_periodic_continue"
MODEL_DIR = OUT / "models"
UTILS = DATA / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS))
import neurogolf_utils as U  # noqa: E402

TASK = 313


def predict(grid: np.ndarray) -> np.ndarray:
    """Shift the visible motif left once, then repeat its 2xp tile everywhere."""
    h, w = grid.shape
    period = 2 if grid[0, 0] == grid[0, 2] else 3
    rr, cc = np.indices((h, w))
    return grid[rr % 2, (cc + 1) % period]


def make_model() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", U._DATA_TYPE, U._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", U._DATA_TYPE, U._GRID_SHAPE)
    initializers = [
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray([1, 1, 15, 15], dtype=np.int64), name="repeats2"),
        numpy_helper.from_array(np.asarray([1, 1, 15, 10], dtype=np.int64), name="repeats3"),
        numpy_helper.from_array(np.asarray([0, 1], dtype=np.int64), name="seed_starts"),
        numpy_helper.from_array(np.asarray([2, 3], dtype=np.int64), name="seed2_ends"),
        numpy_helper.from_array(np.asarray([2, 4], dtype=np.int64), name="seed3_ends"),
        numpy_helper.from_array(np.asarray([2, 3], dtype=np.int64), name="spatial_axes"),
        numpy_helper.from_array(np.asarray([0, 0], dtype=np.int64), name="cell0_starts"),
        numpy_helper.from_array(np.asarray([1, 1], dtype=np.int64), name="cell0_ends"),
        numpy_helper.from_array(np.asarray([0, 2], dtype=np.int64), name="cell2_starts"),
        numpy_helper.from_array(np.asarray([1, 3], dtype=np.int64), name="cell2_ends"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        # Two candidate seeds: same two rows, with the visible motif shifted left one cell.
        onnx.helper.make_node("Slice", ["input", "seed_starts", "seed2_ends", "spatial_axes"], ["seed2"]),
        onnx.helper.make_node("Slice", ["input", "seed_starts", "seed3_ends", "spatial_axes"], ["seed3"]),
        onnx.helper.make_node("Tile", ["seed2", "repeats2"], ["pattern2"]),
        onnx.helper.make_node("Tile", ["seed3", "repeats3"], ["pattern3"]),
        # Period two iff the first and third motif cells have the same one-hot color.
        onnx.helper.make_node("Slice", ["input", "cell0_starts", "cell0_ends", "spatial_axes"], ["cell0"]),
        onnx.helper.make_node("Slice", ["input", "cell2_starts", "cell2_ends", "spatial_axes"], ["cell2"]),
        onnx.helper.make_node("Mul", ["cell0", "cell2"], ["same_channels"]),
        onnx.helper.make_node("ReduceSum", ["same_channels"], ["is_period2"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "is_period2"], ["is_period3"]),
        onnx.helper.make_node("Mul", ["pattern2", "is_period2"], ["chosen2"]),
        onnx.helper.make_node("Mul", ["pattern3", "is_period3"], ["chosen3"]),
        onnx.helper.make_node("Add", ["chosen2", "chosen3"], ["pattern"]),
        onnx.helper.make_node("Mul", ["pattern", "present"], ["output"]),
    ]
    graph = onnx.helper.make_graph(nodes, "periodic_continue", [inp], [out], initializers)
    return onnx.helper.make_model(graph, ir_version=U._IR_VERSION, opset_imports=U._OPSET_IMPORTS)


def main() -> None:
    data = json.loads((DATA / f"task{TASK:03d}.json").read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    numpy_wrong = sum(
        not np.array_equal(predict(np.asarray(ex["input"])), np.asarray(ex["output"]))
        for ex in examples
    )
    if numpy_wrong:
        raise RuntimeError(f"numpy rule failed {numpy_wrong} examples")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"task{TASK:03d}.onnx"
    model = make_model()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, model_path)

    sanitized = U.sanitize_model(onnx.load(model_path))
    opts = ort.SessionOptions()
    opts.enable_profiling = True
    opts.profile_file_prefix = str(OUT / "profile_task313")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(sanitized.SerializeToString(), opts)
    r1, w1, _ = U.verify_subset(sess, data["train"] + data["test"])
    r2, w2, _ = U.verify_subset(sess, data["arc-gen"])
    trace = sess.end_profiling()
    memory, params = U.score_network(sanitized, trace)
    points = max(1.0, 25.0 - math.log(memory + params))
    metrics = {
        "task": TASK,
        "rule": "shift the top-left 2-row motif left once and tile its detected period (2 or 3) across the active canvas",
        "numpy_wrong": int(numpy_wrong),
        "train_test_right": int(r1),
        "train_test_wrong": int(w1),
        "arc_gen_right": int(r2),
        "arc_gen_wrong": int(w2),
        "wrong_count": int(w1 + w2),
        "memory": int(memory),
        "params": int(params),
        "estimated_points": float(points),
        "model_path": str(model_path),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if w1 + w2:
        raise RuntimeError("ONNX verification failed")


if __name__ == "__main__":
    main()
