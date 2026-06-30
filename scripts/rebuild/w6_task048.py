#!/usr/bin/env python3
"""Task 048 minimal rebuild: are the two 2x2 blocks connected?

Rule (verified 270/270 in numpy on train+test+arc-gen): the input always
contains colors {0,2,8} with exactly two 2x2 blocks of color 2. The output is a
1x1 grid whose value is 8 iff the two 2-blocks are joined by a 4-connected path
of {2,8} cells, else 0.

Implementation = geodesic flood-fill by iterated dilation (no Loop/Scan):
  - work on the top-left 8x8 window (all arc-gen grids are <=8x8, anchored at
    the origin, so this window holds every cell).
  - passable mask P = (channel2 OR channel8) over the 8x8 window.
  - seed s = the single first 2-cell in raster order = one-hot of
    argmax(flatten(channel2)) (ties -> lowest index = first cell).
  - repeat N times: cur = MaxPool3x3(cur) masked by P  (one geodesic step;
    N=13 >> the max geodesic distance 10 seen across all arc-gen examples).
  - connected iff every 2-cell is reached: ReduceSum(cur*c2) == ReduceSum(c2).
  - emit 8 at cell (0,0) of channel 8 when connected, else channel 0.

Intermediates are fp16 on the tiny 8x8 window; output is bool (FREE).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task048.onnx"
TASK = 48
S = 8          # work window edge
N = 13         # dilation iterations (>> max geodesic distance 10 in arc-gen)
U8 = TensorProto.UINT8


def build():
    init = [
        # direct 1x1x8x8 channel slices from input for color 2 and color 8
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "c2st"),
        numpy_helper.from_array(np.array([3, S, S], np.int64), "c2en"),
        numpy_helper.from_array(np.array([8, 0, 0], np.int64), "c8st"),
        numpy_helper.from_array(np.array([9, S, S], np.int64), "c8en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax3"),
        numpy_helper.from_array(np.arange(S * S, dtype=np.int64), "ar"),
        numpy_helper.from_array(np.array([1, 1, S, S], np.int64), "seedshape"),
        numpy_helper.from_array(np.array(0, np.int32), "z32"),
        numpy_helper.from_array(np.array(8, np.int64), "eight"),
        numpy_helper.from_array(np.array(0, np.int64), "zero"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.int64).reshape(1, 10, 1, 1), "ch10"),
        # pad chmatch (1,10,1,1) -> (1,10,30,30): only spatial pads-after
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 29, 29], np.int64), "opads"),
    ]
    nodes = [
        # c2,c8 as f16 1x1x8x8
        helper.make_node("Slice", ["input", "c2st", "c2en", "ax3"], ["c2_32"]),
        helper.make_node("Slice", ["input", "c8st", "c8en", "ax3"], ["c8_32"]),
        helper.make_node("Cast", ["c2_32"], ["c2"], to=U8),
        helper.make_node("Cast", ["c8_32"], ["c8"], to=U8),
        helper.make_node("Max", ["c2", "c8"], ["P"]),
        # seed = one-hot of first 2-cell (argmax over flattened c2)
        helper.make_node("Flatten", ["c2"], ["c2flat"], axis=0),       # (1,64) u8
        helper.make_node("ArgMax", ["c2flat"], ["amax"], axis=1, keepdims=0),
        helper.make_node("Equal", ["ar", "amax"], ["ohbool"]),         # (64,) bool
        helper.make_node("Cast", ["ohbool"], ["ohf"], to=U8),
        helper.make_node("Reshape", ["ohf", "seedshape"], ["seed"]),
        helper.make_node("Min", ["seed", "P"], ["cur0"]),
    ]
    cur = "cur0"
    for k in range(N):
        d = f"d{k}"
        m = f"cur{k+1}"
        nodes.append(helper.make_node(
            "MaxPool", [cur], [d],
            kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nodes.append(helper.make_node("Min", [d, "P"], [m]))
        cur = m
    nodes += [
        # connected iff no 2-cell left unreached: bad = c2 AND NOT cur
        helper.make_node("Greater", ["c2", cur], ["bad"]),             # (1,1,8,8) bool
        helper.make_node("Cast", ["bad"], ["badi"], to=TensorProto.INT32),
        helper.make_node("ReduceMax", ["badi"], ["maxbad"], keepdims=0),
        helper.make_node("Equal", ["maxbad", "z32"], ["conn"]),        # scalar bool
        helper.make_node("Where", ["conn", "eight", "zero"], ["cval"]),  # scalar int
        helper.make_node("Equal", ["ch10", "cval"], ["chmatch"]),      # (1,10,1,1)
        helper.make_node("Cast", ["chmatch"], ["chu8"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["chu8", "opads"], ["output"]),        # (1,10,30,30)
    ]
    graph = helper.make_graph(
        nodes, "t048_connect",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
