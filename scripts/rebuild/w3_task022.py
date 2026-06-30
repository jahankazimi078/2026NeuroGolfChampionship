#!/usr/bin/env python3
"""Task 22 minimal rebuild: superpose 8-connected pieces aligned on their 5.

Rule (verified 266/266 in numpy): the 11x11 grid holds several 8-connected
pieces, each containing exactly one cell of color 5. The 3x3 output is the
superposition of all pieces, each translated so its 5 sits at the center (1,1).
Offsets of every piece cell relative to its 5 are always in {-1,0,1} (a 3x3
window), and wherever two pieces overlap they agree on color, so a per-cell MAX
over pieces recovers the color exactly.

Construction.  For output cell (ry,rx) (offset (dy,dx)=(ry-1,rx-1)):
    out[ry,rx] = max over five-positions (cy,cx) of  colorindex[cy+dy, cx+dx]

Pipeline:
  idx     = Conv1x1(input, [0..9])              (1,1,30,30) colour index
  idx11   = Slice idx to 11x11, Cast fp16        (1,1,11,11)
  shifted = Conv(idx11, W9, pad=1)               (1,9,11,11)  9 shifted planes
            W9[k,0,dy_k+1,dx_k+1]=1 picks offset k
  five    = Slice input channel 5, Cast fp16     (1,1,11,11)  five-indicator
  masked  = shifted * five                       (1,9,11,11)
  vals    = ReduceMax over spatial               (1,9,1,1)  -> 9 colours
  m3      = Reshape (1,1,3,3), Cast uint8
  mp      = Pad to (1,1,30,30) with sentinel 255
  output  = Equal(mp, [0..9] uint8)              (1,10,30,30) bool (FREE output)

Channel c fires where mp==c: in-grid cells (0..9) decode to their colour;
sentinel 255 in the pad region matches no channel -> all <=0 outside the grid.
fp16 for the shift/mask tensors (colours 0..9 and their products are exact).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task022.onnx"
TASK = 22
G = 11  # input grid is always 11x11

OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]  # ry=dy+1 order


def build():
    # 1x1 colormap weight (1,10,1,1) = [0,1,..,9]
    cmap = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    # shift weight (9,1,3,3): channel k selects offset OFFSETS[k]
    W = np.zeros((9, 1, 3, 3), np.float16)
    for k, (dy, dx) in enumerate(OFFSETS):
        W[k, 0, dy + 1, dx + 1] = 1.0

    init = [
        numpy_helper.from_array(cmap, "cmap"),
        numpy_helper.from_array(W, "convW"),
        # crop idx to top-left 11x11 (axes 2,3)
        numpy_helper.from_array(np.array([0, 0], np.int64), "g_start"),
        numpy_helper.from_array(np.array([G, G], np.int64), "g_end"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "g_axes"),
        # crop input to channel 5 over 11x11 in one slice (axes 1,2,3)
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "f_start"),
        numpy_helper.from_array(np.array([6, G, G], np.int64), "f_end"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "f_axes"),
        numpy_helper.from_array(np.array([1, 1, 3, 3], np.int64), "m3_shape"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        # Pad (1,10,3,3) bool -> (1,10,30,30) bool with False (free output)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(False), "padval"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "cmap"], ["idx"]),
        helper.make_node("Slice", ["idx", "g_start", "g_end", "g_axes"],
                         ["idx11f"]),
        helper.make_node("Cast", ["idx11f"], ["idx11"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["idx11", "convW"], ["shifted"],
                         pads=[1, 1, 1, 1]),
        helper.make_node("Slice", ["input", "f_start", "f_end", "f_axes"],
                         ["five11f"]),
        helper.make_node("Cast", ["five11f"], ["five"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["shifted", "five"], ["masked"]),
        helper.make_node("ReduceMax", ["masked"], ["vals"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Reshape", ["vals", "m3_shape"], ["m3f"]),
        helper.make_node("Cast", ["m3f"], ["m3"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["m3", "rng"], ["eq3"]),
        helper.make_node("Pad", ["eq3", "pads", "padval"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t022_superpose",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
