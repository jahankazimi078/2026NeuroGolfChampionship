#!/usr/bin/env python3
"""Build task110: repair zero holes from a detected vertical wallpaper period.

The clean 29x29 wallpaper repeats every p rows for p in 2..9.  For each
candidate p, per-channel dilated grouped convolutions collect and broadcast all
nonzero donors in each row-congruence class.  The smallest conflict-free p is
selected.  A horizontal same-mod-p fallback resolves the rare case where an
entire vertical congruence class at one column was occluded.
"""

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
OUT = ROOT / "data" / "processed" / "wf2_vertical_period_inpaint"
MODEL_DIR = OUT / "models"
UTILS = DATA / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS))
import neurogolf_utils as U  # noqa: E402

TASK = 110
PERIODS = range(2, 10)
CHANNELS = 10
SIZE = 30


def predict(grid: np.ndarray) -> np.ndarray | None:
    """Numpy form of the conflict-free vertical-period rule."""
    height, width = grid.shape
    for period in PERIODS:
        votes = np.zeros((CHANNELS, height, width), dtype=np.int32)
        for row_class in range(period):
            donors = np.stack(
                [(grid[row_class::period] == color).sum(axis=0) for color in range(CHANNELS)]
            )
            votes[:, row_class::period] = donors[:, None, :]
        votes[0] = 0
        if (np.clip(votes, 0, 1).sum(axis=0) > 1).any():
            continue

        missing = votes.sum(axis=0) == 0
        horizontal = np.zeros_like(votes)
        for col_class in range(period):
            horizontal[:, :, col_class::period] = votes[:, :, col_class::period].sum(
                axis=2, keepdims=True
            )
        votes += horizontal * missing[None]
        if (votes.sum(axis=0) == 0).any():
            continue
        return votes.argmax(axis=0)
    return None


def make_model() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", U._DATA_TYPE, U._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", U._DATA_TYPE, U._GRID_SHAPE)
    channel_mask = np.ones((1, CHANNELS, 1, 1), dtype=np.float32)
    channel_mask[:, 0] = 0
    initializers = [
        numpy_helper.from_array(channel_mask, name="channel_mask"),
        numpy_helper.from_array(np.arange(CHANNELS, dtype=np.int64).reshape(1, CHANNELS, 1, 1), name="iota_ch"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "channel_mask"], ["colored"]),
    ]

    selected_votes: list[str] = []
    not_yet = "one"
    for period in PERIODS:
        steps = (SIZE + period - 1) // period
        span = (steps - 1) * period
        kv = np.ones((CHANNELS, 1, steps, 1), dtype=np.float32)
        kh = np.ones((CHANNELS, 1, 1, steps), dtype=np.float32)
        initializers.extend([
            numpy_helper.from_array(kv, name=f"Kv{period}"),
            numpy_helper.from_array(kh, name=f"Kh{period}"),
        ])
        nodes.extend([
            # Fold and broadcast each vertical modulo-p class.
            onnx.helper.make_node(
                "Conv", ["colored", f"Kv{period}"], [f"vf{period}"],
                kernel_shape=[steps, 1], pads=[0, 0, span, 0],
                dilations=[period, 1], group=CHANNELS,
            ),
            onnx.helper.make_node(
                "Conv", [f"vf{period}", f"Kv{period}"], [f"v{period}"],
                kernel_shape=[steps, 1], pads=[span, 0, 0, 0],
                dilations=[period, 1], group=CHANNELS,
            ),
            onnx.helper.make_node("Clip", [f"v{period}"], [f"has{period}"], min=0.0, max=1.0),
            # Valid iff no cell's congruence class contains two nonzero colors.
            onnx.helper.make_node("ReduceSum", [f"has{period}"], [f"ncol{period}"], axes=[1], keepdims=1),
            onnx.helper.make_node("Sub", [f"ncol{period}", "one"], [f"excess{period}"]),
            onnx.helper.make_node("Clip", [f"excess{period}"], [f"viol{period}"], min=0.0, max=1.0),
            onnx.helper.make_node("ReduceSum", [f"viol{period}"], [f"viol_sum{period}"], keepdims=1),
            onnx.helper.make_node("Clip", [f"viol_sum{period}"], [f"any_viol{period}"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", ["one", f"any_viol{period}"], [f"valid{period}"]),
            # Horizontal same-mod-p fallback, used only where vertical votes are absent.
            onnx.helper.make_node(
                "Conv", [f"has{period}", f"Kh{period}"], [f"hf{period}"],
                kernel_shape=[1, steps], pads=[0, 0, 0, span],
                dilations=[1, period], group=CHANNELS,
            ),
            onnx.helper.make_node(
                "Conv", [f"hf{period}", f"Kh{period}"], [f"h{period}"],
                kernel_shape=[1, steps], pads=[0, span, 0, 0],
                dilations=[1, period], group=CHANNELS,
            ),
            onnx.helper.make_node("Clip", [f"ncol{period}"], [f"covered{period}"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", ["one", f"covered{period}"], [f"missing{period}"]),
            onnx.helper.make_node("Mul", [f"h{period}", f"missing{period}"], [f"fallback{period}"]),
            onnx.helper.make_node("Add", [f"v{period}", f"fallback{period}"], [f"votes{period}"]),
            # Select the smallest valid period.
            onnx.helper.make_node("Mul", [f"valid{period}", not_yet], [f"select{period}"]),
            onnx.helper.make_node("Mul", [f"votes{period}", f"select{period}"], [f"selected{period}"]),
            onnx.helper.make_node("Sub", ["one", f"valid{period}"], [f"invalid{period}"]),
            onnx.helper.make_node("Mul", [not_yet, f"invalid{period}"], [f"not_yet{period}"]),
        ])
        selected_votes.append(f"selected{period}")
        not_yet = f"not_yet{period}"

    merged = selected_votes[0]
    for index, term in enumerate(selected_votes[1:], 1):
        name = f"merged{index}"
        nodes.append(onnx.helper.make_node("Add", [merged, term], [name]))
        merged = name
    nodes.extend([
        onnx.helper.make_node("ArgMax", [merged], ["color_idx"], axis=1, keepdims=1),
        onnx.helper.make_node("Equal", ["color_idx", "iota_ch"], ["output_bool"]),
        onnx.helper.make_node("Cast", ["output_bool"], ["output_raw"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Mul", ["output_raw", "present"], ["output"]),
    ])
    graph = onnx.helper.make_graph(nodes, "vertical_period_inpaint", [inp], [out], initializers)
    return onnx.helper.make_model(graph, ir_version=U._IR_VERSION, opset_imports=U._OPSET_IMPORTS)


def main() -> None:
    data = json.loads((DATA / f"task{TASK:03d}.json").read_text())
    examples = data["train"] + data["test"] + data["arc-gen"]
    numpy_wrong = 0
    for example in examples:
        prediction = predict(np.asarray(example["input"], dtype=np.int64))
        if prediction is None or not np.array_equal(prediction, np.asarray(example["output"])):
            numpy_wrong += 1
    if numpy_wrong:
        raise RuntimeError(f"numpy rule failed {numpy_wrong} examples")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"task{TASK:03d}.onnx"
    model = make_model()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, model_path)

    sanitized = U.sanitize_model(onnx.load(model_path))
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(OUT / f"profile_task{TASK:03d}")
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(sanitized.SerializeToString(), options)
    right_main, wrong_main, _ = U.verify_subset(session, data["train"] + data["test"])
    right_arc, wrong_arc, _ = U.verify_subset(session, data["arc-gen"])
    trace_path = session.end_profiling()
    memory, params = U.score_network(sanitized, trace_path)
    points = max(1.0, 25.0 - math.log(memory + params))
    metrics = {
        "task": TASK,
        "rule": "detect the smallest conflict-free vertical period 2..9, broadcast nonzero row-class donors, and use a horizontal same-period fallback for fully occluded columns",
        "numpy_wrong": int(numpy_wrong),
        "train_test_right": int(right_main),
        "train_test_wrong": int(wrong_main),
        "arc_gen_right": int(right_arc),
        "arc_gen_wrong": int(wrong_arc),
        "wrong_count": int(wrong_main + wrong_arc),
        "memory": int(memory),
        "params": int(params),
        "estimated_points": float(points),
        "model_path": str(model_path),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if wrong_main + wrong_arc:
        raise RuntimeError("ONNX verification failed")


if __name__ == "__main__":
    main()
