#!/usr/bin/env python3
"""Task 030 minimal rebuild: vertical alignment of colored objects.

Rule (verified 266/266 in numpy over train+test+arc-gen): the input always
contains three colored objects (colors {1,2,4}). Each object keeps its columns
unchanged and is translated VERTICALLY so its top row aligns with the top row
of the color-1 object (color 1 is the anchor and never moves). Equivalently,
a pixel of color c at row r moves to row r + (ymin_1 - ymin_c).

All grids are <= 10x10 (then padded to 30x30), so all heavy work is done in a
(1,1,10,10) window and the final bool output is Pad'd to 30x30 (Pad output is
the graph 'output' tensor, which is FREE).

Graph (opset 12), label/scatter pipeline:
  xs    = Slice(input, rows/cols 0:10)            (1,10,10,10) f32
  Lf    = Conv(xs, w)  w_0=10 (bg sentinel), w_c=c   (1,1,10,10) f32 label
  Li    = Cast(Lf -> int32)                          pad=0, bg=10, color c
  ymin  : per channel first non-empty row (cumsum of row-presence == 0 count)
  shift = ymin[:,1] - ymin                           (1,10) per-color shift
  sby   = Gather(shift, clip(Li,0,9))                per-pixel shift
  tgt   = where(1<=Li<=9, Rrow+sby, 10)              target row (bg/pad -> dump 10)
  sc    = ScatterElements(zeros(1,1,11,10), tgt, Li_u8, axis=2)[:, :, :10, :]
  lab   = where(Li==0, 255, sc)                       pad cells -> 255 sentinel
  out10 = Equal(lab, range(10))                       (1,10,10,10) bool
  output= Pad(out10, ..0) -> (1,10,30,30)            FREE

channel 0 fires iff lab==0 (in-grid empty); object channel c iff lab==c; pad
cells have lab==255 -> all channels false (pad must be all <=0).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task030.onnx"
TASK = 30


def build():
    # channels 0..4 sliced (colors used are {1,2,4}; ch0 = in-grid mask, ch3
    # unused). A single Slice picks channels 0:5 AND the 10x10 window at once.
    # w_0=10 is a background sentinel; color value == channel index, so
    # Gather(shift, label) is direct.
    colorw = np.array([10, 1, 2, 3, 4], dtype=np.float32).reshape(1, 5, 1, 1)
    Rrow = np.arange(10, dtype=np.int32).reshape(1, 1, 10, 1)
    init = [
        numpy_helper.from_array(colorw, "colorw"),
        numpy_helper.from_array(Rrow.astype(np.float16), "Rrow"),
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "sl_s"),
        numpy_helper.from_array(np.array([5, 10, 10], np.int64), "sl_e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "sl_a"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1s"),
        numpy_helper.from_array(np.array([2], np.int64), "ax1e"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1ax"),
        numpy_helper.from_array(np.array(0, np.int8), "clo"),
        numpy_helper.from_array(np.array(4, np.int8), "chi"),
        numpy_helper.from_array(np.array(0, np.int8), "zero8"),
        numpy_helper.from_array(np.array(10, np.int8), "ten_i8"),
        numpy_helper.from_array(np.array(10, np.float16), "ten16"),
        numpy_helper.from_array(np.zeros((1, 1, 11, 10), np.uint8), "canvas"),
        numpy_helper.from_array(np.array([0], np.int64), "rs"),
        numpy_helper.from_array(np.array([10], np.int64), "re"),
        numpy_helper.from_array(np.array([2], np.int64), "axis2v"),
        numpy_helper.from_array(np.array(np.uint8(255), np.uint8), "s255"),
        numpy_helper.from_array(np.array(np.uint8(0), np.uint8), "zeru8"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "padamt"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "crange"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sl_s", "sl_e", "sl_a"], ["xs"]),
        helper.make_node("Conv", ["xs", "colorw"], ["Lf"]),
        helper.make_node("Cast", ["Lf"], ["Li"], to=TensorProto.INT8),
        helper.make_node("ReduceMax", ["xs"], ["rmax"], axes=[3], keepdims=0),
        # ymin per channel = first row with presence = ArgMax of the row-max
        # vector (returns first index of the max value).
        helper.make_node("ArgMax", ["rmax"], ["ymin64"], axis=2, keepdims=0),
        helper.make_node("Cast", ["ymin64"], ["ymin"], to=TensorProto.INT32),
        helper.make_node("Slice", ["ymin", "ax1s", "ax1e", "ax1ax"],
                         ["anchor"]),
        helper.make_node("Sub", ["anchor", "ymin"], ["shift"]),
        helper.make_node("Squeeze", ["shift"], ["shift32"], axes=[0]),
        helper.make_node("Cast", ["shift32"], ["shift1"], to=TensorProto.FLOAT16),
        helper.make_node("Clip", ["Li", "clo", "chi"], ["Lidx8"]),
        helper.make_node("Cast", ["Lidx8"], ["Lidx"], to=TensorProto.INT32),
        helper.make_node("Gather", ["shift1", "Lidx"], ["sby"], axis=0),
        helper.make_node("Add", ["Rrow", "sby"], ["rowt"]),
        helper.make_node("GreaterOrEqual", ["Li", "one8"], ["ge1"]),
        helper.make_node("Less", ["Li", "ten8"], ["le9"]),
        helper.make_node("And", ["ge1", "le9"], ["isobj"]),
        helper.make_node("Where", ["isobj", "rowt", "ten16"], ["tgt16"]),
        helper.make_node("Cast", ["tgt16"], ["tgt"], to=TensorProto.INT32),
        helper.make_node("Cast", ["Li"], ["Lu8"], to=TensorProto.UINT8),
        helper.make_node("ScatterElements", ["canvas", "tgt", "Lu8"], ["scF"],
                         axis=2),
        helper.make_node("Slice", ["scF", "rs", "re", "axis2v"], ["sc"]),
        helper.make_node("Equal", ["Lu8", "zeru8"], ["padm"]),
        helper.make_node("Where", ["padm", "s255", "sc"], ["lab"]),
        helper.make_node("Pad", ["lab", "padamt", "s255"], ["labP"]),
        helper.make_node("Equal", ["labP", "crange"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t030_valign",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def verify():
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
