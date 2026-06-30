#!/usr/bin/env python3
"""Task 222 minimal rebuild: keep the one solid same-color rectangle.

Rule (verified 266/266 in numpy on train+test+arc-gen): the input is a 16x16
noise grid containing exactly one solid same-color rectangle whose both
dimensions are >= 2 (the unique max-area such rectangle, area 9..16). Output
keeps that rectangle and zeros every other cell. Equivalent local rule: a cell
is kept iff it is covered by a solid same-color 2x3 OR 3x2 window (every example
rectangle has area >= 9 so min dim >= 2, max dim >= 3; lone 2x2 noise blocks are
never kept). All examples are 16x16, so we crop to the 16x16 frame, drop the
background channel 0, do the work over the 9 color channels with fp16/bool
intermediates, then reassemble channel 0 and pad back to 30x30.

Graph (opset 12), per-channel grouped convs (colors stay independent),
detect-then-dilate per orientation:
  xc = Slice(input, channels 1..9, rows 0..15, cols 0..15)        (1,9,16,16)
  x  = Cast(xc, fp16)
  s  = Conv(x, ones[9,1,kh,kw], bias=-5, pad bottom/right)  full window -> +1
  f  = Relu(s)                                             exact 0/1 full flag
  c  = Conv(f, ones[9,1,kh,kw], pad top/left)              spread over footprint
  cov = c23 + c32 ; keep = Greater(cov, 0.5)               bool, color channels
Channel 0 of the output fires where no color is kept:
  anyk = ReduceMax(cov, axis=1) ; notkept = Less(anyk, 0.5)       (1,1,16,16)
  out16 = Concat([notkept, keep], axis=1) -> (1,10,16,16) ; Pad to (1,10,30,30).
Outside the grid the one-hot is all-zero so no window is full and all channels
stay 0. Output is uint8 (free; harness thresholds > 0).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task222.onnx"
TASK = 222
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8


def build():
    init = [
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "cs"),
        numpy_helper.from_array(np.array([1, 10, 16, 16], np.int64), "ce"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ca"),
        numpy_helper.from_array(np.ones((9, 1, 2, 3), np.float16), "k23"),
        numpy_helper.from_array(np.ones((9, 1, 3, 2), np.float16), "k32"),
        numpy_helper.from_array(np.full((9,), -5.0, np.float16), "b5"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 14, 14],
                                         np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "cs", "ce", "ca"], ["xc"]),
        helper.make_node("Cast", ["xc"], ["x"], to=F16),
        # detect full windows: bias -5 maps a full window (sum 6) to +1,
        # any non-full to <= 0; Relu -> exact 0/1 fp16 full-window flag.
        helper.make_node("Conv", ["x", "k23", "b5"], ["s23"],
                         group=9, kernel_shape=[2, 3], pads=[0, 0, 1, 2]),
        helper.make_node("Conv", ["x", "k32", "b5"], ["s32"],
                         group=9, kernel_shape=[3, 2], pads=[0, 0, 2, 1]),
        helper.make_node("Relu", ["s23"], ["f23"]),
        helper.make_node("Relu", ["s32"], ["f32"]),
        # dilate over footprint (anchored up-left: pad top/left)
        helper.make_node("Conv", ["f23", "k23"], ["c23"],
                         group=9, kernel_shape=[2, 3], pads=[1, 2, 0, 0]),
        helper.make_node("Conv", ["f32", "k32"], ["c32"],
                         group=9, kernel_shape=[3, 2], pads=[2, 1, 0, 0]),
        helper.make_node("Sum", ["c23", "c32"], ["cov"]),
        helper.make_node("Greater", ["cov", "half"], ["keepb"]),  # bool 1..9
        helper.make_node("Cast", ["keepb"], ["keep"], to=U8),
        # channel 0 of output fires where no color is kept
        helper.make_node("ReduceMax", ["cov"], ["anyk"],
                         axes=[1], keepdims=1),  # fp16 (1,1,16,16)
        helper.make_node("Less", ["anyk", "half"], ["nk"]),  # bool (1,1,16,16)
        helper.make_node("Cast", ["nk"], ["ch0"], to=U8),
        helper.make_node("Concat", ["ch0", "keep"], ["out16"], axis=1),
        helper.make_node("Pad", ["out16", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t222_solid_rect",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", U8, [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
