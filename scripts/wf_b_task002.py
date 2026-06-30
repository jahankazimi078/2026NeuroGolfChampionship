#!/usr/bin/env python3
"""Minimal flood-fill enclosure model for task002.

Rule: every background (color 0) cell not reachable from the grid border via
4-connected background paths (i.e. enclosed by color-3 walls) is recolored to
color 4. Walls unchanged; reachable background stays 0.

Minimal build: all intermediates float16, cropped to the 20x20 active region
(max grid size), synchronous border flood with N rounds. Output channels are
reconstructed via a 1x1 delta Conv (add +1 at channel 4, -1 at channel 0 for
enclosed cells) instead of a slice/concat chain.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

CHANNELS = 10
CROP = 20            # max active grid size
ITERATIONS = 20      # >= worst-case border-to-enclosed BFS distance
FILL = 4
FP16 = onnx.TensorProto.FLOAT16


def _cross_kernel() -> np.ndarray:
    k = np.zeros((1, 1, 3, 3), dtype=np.float16)
    k[0, 0, 0, 1] = k[0, 0, 1, 0] = k[0, 0, 1, 2] = k[0, 0, 2, 1] = 1.0
    return k


def _plus_kernel() -> np.ndarray:
    k = np.zeros((1, 1, 3, 3), dtype=np.float16)
    k[0, 0, 0, 1] = k[0, 0, 1, 0] = k[0, 0, 1, 1] = k[0, 0, 1, 2] = k[0, 0, 2, 1] = 1.0
    return k


def make_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = onnx.helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)

    # color-0 channel selector (1x1 conv on the float32 10-channel crop).
    free_sel = np.zeros((1, CHANNELS, 1, 1), dtype=np.float32)
    free_sel[0, 0, 0, 0] = 1.0
    # delta: move enclosed cell from channel 0 to channel FILL (fp32, added to grid).
    delta_w = np.zeros((CHANNELS, 1, 1, 1), dtype=np.float32)
    delta_w[0, 0, 0, 0] = -1.0
    delta_w[FILL, 0, 0, 0] = 1.0

    initializers = [
        numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int64), name="slc_starts"),
        numpy_helper.from_array(np.array([1, CHANNELS, CROP, CROP], dtype=np.int64), name="slc_ends"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], dtype=np.int64), name="slc_axes"),
        numpy_helper.from_array(free_sel, name="W_free"),
        numpy_helper.from_array(_cross_kernel(), name="W_cross"),
        numpy_helper.from_array(_plus_kernel(), name="W_plus"),
        numpy_helper.from_array(delta_w, name="W_delta"),
        numpy_helper.from_array(np.asarray(4.0, dtype=np.float16), name="four"),
    ]

    nodes = [
        # Crop the 10-channel grid to 20x20 (stays float32; reused for the output).
        onnx.helper.make_node("Slice", ["input", "slc_starts", "slc_ends", "slc_axes"], ["x20_f32"]),
        # present (any channel) and free (color-0) single-channel masks, cast to fp16.
        onnx.helper.make_node("ReduceSum", ["x20_f32"], ["present_f32"], axes=[1], keepdims=1),
        onnx.helper.make_node("Conv", ["x20_f32", "W_free"], ["free_f32"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Cast", ["present_f32"], ["present"], to=FP16),
        onnx.helper.make_node("Cast", ["free_f32"], ["free_raw"], to=FP16),
        onnx.helper.make_node("Mul", ["free_raw", "present"], ["free"]),
        # border seed: active cells missing an orthogonal present neighbour.
        onnx.helper.make_node("Conv", ["present", "W_cross"], ["nbr"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Sub", ["four", "nbr"], ["bnd_raw"]),
        onnx.helper.make_node("Relu", ["bnd_raw"], ["bnd"]),
        onnx.helper.make_node("Min", ["free", "bnd"], ["flood_0"]),
    ]
    prev = "flood_0"
    for idx in range(1, ITERATIONS + 1):
        nodes += [
            onnx.helper.make_node("Conv", [prev, "W_plus"], [f"fr_{idx}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Min", ["free", f"fr_{idx}"], [f"flood_{idx}"]),
        ]
        prev = f"flood_{idx}"
    nodes += [
        # enclosed = free AND not reached by the border flood.
        onnx.helper.make_node("Sub", ["free", prev], ["enc"]),
        onnx.helper.make_node("Cast", ["enc"], ["enc_f32"], to=onnx.TensorProto.FLOAT),
        # add the FILL channel / remove the background channel for enclosed cells.
        onnx.helper.make_node("Conv", ["enc_f32", "W_delta"], ["delta"], kernel_shape=[1, 1]),
        onnx.helper.make_node("Add", ["x20_f32", "delta"], ["out20_f32"]),
        # Pad the 20x20 float32 result to the (excluded) 30x30 output.
        onnx.helper.make_node(
            "Pad", ["out20_f32"], ["output"], mode="constant", value=0.0,
            pads=[0, 0, 0, 0, 0, 0, 30 - CROP, 30 - CROP],
        ),
    ]
    graph = onnx.helper.make_graph(nodes, "task002_flood", [input_info], [output_info], initializers)
    return onnx.helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main() -> int:
    out_dir = ROOT / "data" / "processed" / "wf_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = make_model()
    path = out_dir / "task002.onnx"
    onnx.save(model, path)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
