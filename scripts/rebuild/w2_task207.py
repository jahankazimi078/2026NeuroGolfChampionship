#!/usr/bin/env python3
"""Task 207 minimal rebuild (family=symmetry).

Rule (verified 265/265 in numpy, ALL train+test+arc-gen):
  Input is fixed 5x5 with a single nonzero color C; it encodes four 2x2 blocks at
  rows {0,1}/{3,4} x cols {0,1}/{3,4} (middle row/col 2 are separators / unused).
  In ONE-HOT space, sum the four blocks per within-block position (r,c):
      s[ch,r,c] = oh[ch,r,c] + oh[ch,r,c+3] + oh[ch,r+3,c] + oh[ch,r+3,c+3]
  At every cell the (channel-0, channel-C) split of s is one of
  {(0,4),(1,3),(3,1),(4,0)}.  Output channel ch fires iff  s[ch] % 3 == 1
  (uniformly over ALL 10 channels): the color fires for the 3-1 minority or the
  4-0 unanimous case, channel 0 fires otherwise.  Output is the 2x2 firing
  one-hot placed top-left; padding region all 0.

Graph (opset 12, ir_version 8).  The full-grid output uint8 tensor is FREE
(harness thresholds output > 0.0, so any dtype works), so there is NO 30x30
intermediate at all -- everything lives at (1,10,2,2):
  b0..b3 = Slice(input, four 2x2 blocks)         (1,10,2,2) fp32 160 each
  s      = Sum(b0,b1,b2,b3)                       (1,10,2,2) fp32 160  block sums
  m      = Mod(s, 3)  (fmod)                      (1,10,2,2) fp32 160
  fire   = Cast(Equal(m,1), uint8)               (1,10,2,2) uint8 40   firing one-hot
  output = Pad(fire, end=[..,28,28], value=0)    (1,10,30,30) uint8   FREE
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task207.onnx"
TASK = 207


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "st00"),
        numpy_helper.from_array(np.array([2, 2], np.int64), "en22"),
        numpy_helper.from_array(np.array([0, 3], np.int64), "st03"),
        numpy_helper.from_array(np.array([2, 5], np.int64), "en25"),
        numpy_helper.from_array(np.array([3, 0], np.int64), "st30"),
        numpy_helper.from_array(np.array([5, 2], np.int64), "en52"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "st33"),
        numpy_helper.from_array(np.array([5, 5], np.int64), "en55"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax23"),
        numpy_helper.from_array(np.array(3, np.float32), "three"),
        numpy_helper.from_array(np.array(1, np.float32), "one"),
        # Pad (1,10,2,2) -> (1,10,30,30): begin all 0, end [0,0,28,28]
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 28, 28], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st00", "en22", "ax23"], ["b0"]),
        helper.make_node("Slice", ["input", "st03", "en25", "ax23"], ["b1"]),
        helper.make_node("Slice", ["input", "st30", "en52", "ax23"], ["b2"]),
        helper.make_node("Slice", ["input", "st33", "en55", "ax23"], ["b3"]),
        helper.make_node("Sum", ["b0", "b1", "b2", "b3"], ["s"]),
        helper.make_node("Mod", ["s", "three"], ["m"], fmod=1),
        helper.make_node("Equal", ["m", "one"], ["eqb"]),
        helper.make_node("Cast", ["eqb"], ["fire"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["fire", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t207_oddblock",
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
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
