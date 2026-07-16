#!/usr/bin/env python3
"""Build task138: crop a four-sided frame and extend interior markers to their side.

Two full nonzero rows and two full nonzero columns define an inclusive framed
crop.  The crop is moved to the output origin.  If a frame-side color occurs
inside the frame, every such marker is extended in a straight ray toward that
same side; examples without an interior side-color marker are only cropped.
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
OUT = ROOT / "data" / "processed" / "wf2_framed_crop_rays"
MODEL_DIR = OUT / "models"
UTILS = DATA / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS))
import neurogolf_utils as U  # noqa: E402

TASK = 138
CHANNELS = 10
SIZE = 30


def predict(grid: np.ndarray) -> np.ndarray | None:
    height, width = grid.shape
    full_rows = np.where((grid != 0).sum(axis=1) == width)[0]
    full_cols = np.where((grid != 0).sum(axis=0) == height)[0]
    if len(full_rows) != 2 or len(full_cols) != 2:
        return None
    crop = grid[full_rows[0] : full_rows[1] + 1, full_cols[0] : full_cols[1] + 1].copy()
    sides = {
        int(crop[0, 1]): "up",
        int(crop[-1, 1]): "down",
        int(crop[1, 0]): "left",
        int(crop[1, -1]): "right",
    }
    interior = crop[1:-1, 1:-1]
    marker_colors = [color for color in sides if (interior == color).any()]
    if len(marker_colors) > 1:
        return None
    if marker_colors:
        marker = marker_colors[0]
        direction = sides[marker]
        for row, col in np.argwhere(interior == marker) + 1:
            if direction == "up":
                crop[1 : row + 1, col] = marker
            elif direction == "down":
                crop[row:-1, col] = marker
            elif direction == "left":
                crop[row, 1 : col + 1] = marker
            else:
                crop[row, col:-1] = marker
    return crop


def make_model() -> onnx.ModelProto:
    inp = onnx.helper.make_tensor_value_info("input", U._DATA_TYPE, U._GRID_SHAPE)
    out = onnx.helper.make_tensor_value_info("output", U._DATA_TYPE, U._GRID_SHAPE)
    ir = np.arange(SIZE, dtype=np.float32).reshape(1, 1, SIZE, 1)
    ic = np.arange(SIZE, dtype=np.float32).reshape(1, 1, 1, SIZE)
    # MatMul ray kernels.  For row vectors, x @ tril fills left and x @ triu fills right.
    tri_up = np.triu(np.ones((SIZE, SIZE), dtype=np.float32))
    tri_down = np.tril(np.ones((SIZE, SIZE), dtype=np.float32))
    bg_selector = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    bg_selector[:, 0] = 1
    initializers = [
        numpy_helper.from_array(ir, name="iota_r"),
        numpy_helper.from_array(ic, name="iota_c"),
        numpy_helper.from_array(tri_up, name="tri_up"),
        numpy_helper.from_array(tri_down, name="tri_down"),
        numpy_helper.from_array(bg_selector, name="bg_selector"),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one"),
        numpy_helper.from_array(np.asarray(30.0, dtype=np.float32), name="big"),
    ]
    nodes = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "bg_selector"], ["background_channel"]),
        onnx.helper.make_node("ReduceSum", ["background_channel"], ["background"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["present", "background"], ["nonzero"]),
        # Active grid extents.
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        # Exactly-full nonzero separator rows and columns.
        onnx.helper.make_node("ReduceSum", ["nonzero"], ["row_count"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["row_count", "grid_w"], ["row_diff"]),
        onnx.helper.make_node("Mul", ["row_diff", "row_diff"], ["row_diff_sq"]),
        onnx.helper.make_node("Sub", ["one", "row_diff_sq"], ["full_row_raw"]),
        onnx.helper.make_node("Relu", ["full_row_raw"], ["full_row"]),
        onnx.helper.make_node("ReduceSum", ["nonzero"], ["col_count"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["col_count", "grid_h"], ["col_diff"]),
        onnx.helper.make_node("Mul", ["col_diff", "col_diff"], ["col_diff_sq"]),
        onnx.helper.make_node("Sub", ["one", "col_diff_sq"], ["full_col_raw"]),
        onnx.helper.make_node("Relu", ["full_col_raw"], ["full_col"]),
        # First and last separator indices.
        onnx.helper.make_node("Mul", ["full_row", "iota_r"], ["row_weighted"]),
        onnx.helper.make_node("Sub", ["one", "full_row"], ["not_full_row"]),
        onnx.helper.make_node("Mul", ["not_full_row", "big"], ["row_penalty"]),
        onnx.helper.make_node("Add", ["row_weighted", "row_penalty"], ["row_masked"]),
        onnx.helper.make_node("ReduceMin", ["row_masked"], ["r0"], axes=[2], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["row_weighted"], ["r1"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", ["full_col", "iota_c"], ["col_weighted"]),
        onnx.helper.make_node("Sub", ["one", "full_col"], ["not_full_col"]),
        onnx.helper.make_node("Mul", ["not_full_col", "big"], ["col_penalty"]),
        onnx.helper.make_node("Add", ["col_weighted", "col_penalty"], ["col_masked"]),
        onnx.helper.make_node("ReduceMin", ["col_masked"], ["c0"], axes=[3], keepdims=1),
        onnx.helper.make_node("ReduceMax", ["col_weighted"], ["c1"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["r1", "r0"], ["height_m1"]),
        onnx.helper.make_node("Add", ["height_m1", "one"], ["crop_h"]),
        onnx.helper.make_node("Sub", ["c1", "c0"], ["width_m1"]),
        onnx.helper.make_node("Add", ["width_m1", "one"], ["crop_w"]),
        # Dynamic permutation matrices move the inclusive crop to the origin.
        onnx.helper.make_node("Add", ["iota_r", "r0"], ["row_target"]),
        onnx.helper.make_node("Sub", ["row_target", "iota_c"], ["row_perm_diff"]),
        onnx.helper.make_node("Mul", ["row_perm_diff", "row_perm_diff"], ["row_perm_sq"]),
        onnx.helper.make_node("Sub", ["one", "row_perm_sq"], ["row_perm_raw"]),
        onnx.helper.make_node("Relu", ["row_perm_raw"], ["row_perm"]),
        onnx.helper.make_node("Sub", ["iota_r", "iota_c"], ["col_index_diff"]),
        onnx.helper.make_node("Sub", ["col_index_diff", "c0"], ["col_perm_diff"]),
        onnx.helper.make_node("Mul", ["col_perm_diff", "col_perm_diff"], ["col_perm_sq"]),
        onnx.helper.make_node("Sub", ["one", "col_perm_sq"], ["col_perm_raw"]),
        onnx.helper.make_node("Relu", ["col_perm_raw"], ["col_perm"]),
        onnx.helper.make_node("MatMul", ["row_perm", "input"], ["rows_shifted"]),
        onnx.helper.make_node("MatMul", ["rows_shifted", "col_perm"], ["crop_unmasked"]),
        # Inclusive crop mask and strict interior mask in output coordinates.
        onnx.helper.make_node("Sub", ["crop_h", "iota_r"], ["row_inside_raw"]),
        onnx.helper.make_node("Clip", ["row_inside_raw"], ["row_inside"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["crop_w", "iota_c"], ["col_inside_raw"]),
        onnx.helper.make_node("Clip", ["col_inside_raw"], ["col_inside"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["row_inside", "col_inside"], ["crop_mask"]),
        onnx.helper.make_node("Mul", ["crop_unmasked", "crop_mask"], ["crop"]),
        onnx.helper.make_node("Clip", ["iota_r"], ["not_row0"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["height_m1", "iota_r"], ["before_last_row_raw"]),
        onnx.helper.make_node("Clip", ["before_last_row_raw"], ["before_last_row"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["not_row0", "before_last_row"], ["interior_rows"]),
        onnx.helper.make_node("Clip", ["iota_c"], ["not_col0"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["width_m1", "iota_c"], ["before_last_col_raw"]),
        onnx.helper.make_node("Clip", ["before_last_col_raw"], ["before_last_col"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["not_col0", "before_last_col"], ["interior_cols"]),
        onnx.helper.make_node("Mul", ["interior_rows", "interior_cols"], ["interior"]),
        # Exact first/last row/column masks.
        onnx.helper.make_node("Mul", ["iota_r", "iota_r"], ["row0_sq"]),
        onnx.helper.make_node("Sub", ["one", "row0_sq"], ["row0_raw"]),
        onnx.helper.make_node("Relu", ["row0_raw"], ["row0"]),
        onnx.helper.make_node("Sub", ["iota_r", "height_m1"], ["rowlast_diff"]),
        onnx.helper.make_node("Mul", ["rowlast_diff", "rowlast_diff"], ["rowlast_sq"]),
        onnx.helper.make_node("Sub", ["one", "rowlast_sq"], ["rowlast_raw"]),
        onnx.helper.make_node("Relu", ["rowlast_raw"], ["rowlast"]),
        onnx.helper.make_node("Mul", ["iota_c", "iota_c"], ["col0_sq"]),
        onnx.helper.make_node("Sub", ["one", "col0_sq"], ["col0_raw"]),
        onnx.helper.make_node("Relu", ["col0_raw"], ["col0_mask"]),
        onnx.helper.make_node("Sub", ["iota_c", "width_m1"], ["collast_diff"]),
        onnx.helper.make_node("Mul", ["collast_diff", "collast_diff"], ["collast_sq"]),
        onnx.helper.make_node("Sub", ["one", "collast_sq"], ["collast_raw"]),
        onnx.helper.make_node("Relu", ["collast_raw"], ["collast"]),
    ]

    # Side selectors and directional marker masks.
    side_specs = [
        ("top", "row0", "interior_cols"),
        ("bottom", "rowlast", "interior_cols"),
        ("left", "interior_rows", "col0_mask"),
        ("right", "interior_rows", "collast"),
    ]
    for side, row_mask, col_mask in side_specs:
        nodes.extend([
            onnx.helper.make_node("Mul", [row_mask, col_mask], [f"{side}_band"]),
            onnx.helper.make_node("Mul", ["crop", f"{side}_band"], [f"{side}_colors"]),
            onnx.helper.make_node("ReduceMax", [f"{side}_colors"], [f"{side}_selector"], axes=[2, 3], keepdims=1),
            onnx.helper.make_node("Mul", ["crop", f"{side}_selector"], [f"{side}_cells"]),
            onnx.helper.make_node("ReduceSum", [f"{side}_cells"], [f"{side}_mask_all"], axes=[1], keepdims=1),
            onnx.helper.make_node("Mul", [f"{side}_mask_all", "interior"], [f"{side}_markers"]),
        ])

    nodes.extend([
        onnx.helper.make_node("MatMul", ["tri_up", "top_markers"], ["up_raw"]),
        onnx.helper.make_node("Clip", ["up_raw"], ["up_ray0"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["up_ray0", "interior"], ["up_ray"]),
        onnx.helper.make_node("MatMul", ["tri_down", "bottom_markers"], ["down_raw"]),
        onnx.helper.make_node("Clip", ["down_raw"], ["down_ray0"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["down_ray0", "interior"], ["down_ray"]),
        onnx.helper.make_node("MatMul", ["left_markers", "tri_down"], ["left_raw"]),
        onnx.helper.make_node("Clip", ["left_raw"], ["left_ray0"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["left_ray0", "interior"], ["left_ray"]),
        onnx.helper.make_node("MatMul", ["right_markers", "tri_up"], ["right_raw"]),
        onnx.helper.make_node("Clip", ["right_raw"], ["right_ray0"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["right_ray0", "interior"], ["right_ray"]),
        onnx.helper.make_node("Mul", ["up_ray", "top_selector"], ["up_fill"]),
        onnx.helper.make_node("Mul", ["down_ray", "bottom_selector"], ["down_fill"]),
        onnx.helper.make_node("Mul", ["left_ray", "left_selector"], ["left_fill"]),
        onnx.helper.make_node("Mul", ["right_ray", "right_selector"], ["right_fill"]),
        onnx.helper.make_node("Add", ["up_fill", "down_fill"], ["vertical_fill"]),
        onnx.helper.make_node("Add", ["left_fill", "right_fill"], ["horizontal_fill"]),
        onnx.helper.make_node("Add", ["vertical_fill", "horizontal_fill"], ["fill_colors_raw"]),
        onnx.helper.make_node("ReduceSum", ["fill_colors_raw"], ["fill_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fill_any_raw"], ["fill_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["crop", "bg_selector"], ["crop_bg_channel"]),
        onnx.helper.make_node("ReduceSum", ["crop_bg_channel"], ["crop_bg"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["fill_any", "crop_bg"], ["fill_background"]),
        onnx.helper.make_node("Mul", ["fill_colors_raw", "crop_bg"], ["fill_colors"]),
        onnx.helper.make_node("Mul", ["fill_background", "bg_selector"], ["remove_background"]),
        onnx.helper.make_node("Add", ["crop", "fill_colors"], ["crop_with_fill"]),
        onnx.helper.make_node("Sub", ["crop_with_fill", "remove_background"], ["output"]),
    ])
    graph = onnx.helper.make_graph(nodes, "framed_crop_rays", [inp], [out], initializers)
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
        "rule": "crop between the two full nonzero rows and columns, then extend any interior frame-color markers straight toward their matching frame side",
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
