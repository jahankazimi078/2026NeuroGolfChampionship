#!/usr/bin/env python3
"""Task 60 minimal rebuild: L/5/R marker-row fill.

Rule (verified 265/265 in numpy): grids are always 5x11.  A row is a "marker row"
iff its col0 (L) and col10 (R) carry a nonzero color (L and R always BOTH set,
always different, never color 5).  Output for a marker row is

    L L L L L  5  R R R R R     (cols 0-4 = L, col5 = 5, cols 6-10 = R)

and a non-marker row is all background (color 0).  Out shape == in shape (5x11);
everything outside the 5x11 grid (the 30x30 pad) is all-zero one-hot.

Construction (height cropped to 5, width 11, then Pad to 30x30 = output, FREE):
  L10 = Slice(input, ch 0:10, rows 0:5, col  0:1)   -> (1,10,5,1)  col0 one-hot
  R10 = Slice(input, ch 0:10, rows 0:5, col 10:11)  -> (1,10,5,1)  col10 one-hot
    For a marker row, L10/R10 are onehot(L)/onehot(R) (channel0 = 0);
    for a non-marker row they are e0 (channel0 = 1) -- background comes for free.
  Lblk  = Tile(L10, [1,1,1,5])  -> (1,10,5,5)   output cols 0-4
  Rblk  = Tile(R10, [1,1,1,5])  -> (1,10,5,5)   output cols 6-10
  ctr   = Conv(L10, Wc[10,10,1,1]) -> (1,10,5,1)  output col5
            Wc[0,0]=1   (ctr ch0 = col0 ch0  = NOT marker -> background)
            Wc[5,1:10]=1(ctr ch5 = sum(col0 ch1..9) = marker -> the "5")
  block = Concat([Lblk, ctr, Rblk], axis=3) -> (1,10,5,11)
  output= Pad(block, [0,0,0,0, 0,0,25,19], 0) -> (1,10,30,30)  (FREE output)

7 nodes; all fp16 intermediates.  ~2.4k mem + ~110 params, well under the 5581 of
the current model.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task060.onnx"
TASK = 60


def build():
    # center 1x1 conv weight: ch0 = col0 ch0 (= NOT marker, background flag),
    # ch5 = sum(col0 ch1-9) (= marker, the "5"); all other out channels 0.
    Wc = np.zeros((10, 10, 1, 1), np.float16)
    Wc[0, 0, 0, 0] = 1.0
    Wc[5, 1:10, 0, 0] = 1.0

    init = [
        # L10 slice: ch 0:10, rows 0:5, col 0:1
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "lstart"),
        numpy_helper.from_array(np.array([10, 5, 1], np.int64), "lend"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axes"),
        # R10 slice: ch 0:10, rows 0:5, col 10:11
        numpy_helper.from_array(np.array([0, 0, 10], np.int64), "rstart"),
        numpy_helper.from_array(np.array([10, 5, 11], np.int64), "rend"),
        # tile repeats (width x5)
        numpy_helper.from_array(np.array([1, 1, 1, 5], np.int64), "rep5"),
        numpy_helper.from_array(Wc, "Wc"),
        # pad block (1,10,5,11) -> (1,10,30,30): bottom 25 rows, right 19 cols
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 25, 19], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "lstart", "lend", "axes"], ["l32"]),
        helper.make_node("Slice", ["input", "rstart", "rend", "axes"], ["r32"]),
        # uint8 copies of the edge columns drive the cheap Tile/Concat path
        # (uint8 = 1 byte; Pad supports it, bool it does not)
        helper.make_node("Cast", ["l32"], ["lb"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["r32"], ["rb"], to=TensorProto.UINT8),
        helper.make_node("Tile", ["lb", "rep5"], ["lblk"]),
        helper.make_node("Tile", ["rb", "rep5"], ["rblk"]),
        # center column via a float 1x1 Conv (Sub/ReduceMax lack uint8 kernels)
        helper.make_node("Cast", ["l32"], ["lf"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["lf", "Wc"], ["ctrf"], kernel_shape=[1, 1]),
        helper.make_node("Cast", ["ctrf"], ["ctr"], to=TensorProto.UINT8),
        helper.make_node("Concat", ["lblk", "ctr", "rblk"], ["block"], axis=3),
        helper.make_node("Pad", ["block", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t060_fill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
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
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
