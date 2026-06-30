#!/usr/bin/env python3
"""Task 321 minimal rebuild: three-panel overlay (priority left>middle>right).

Rule (verified 267/267 in numpy): input is always 4x14 = three 4x4 panels
separated by full color-2 columns at cols 4 and 9 (panels at cols 0:4, 5:9,
10:14). Output is 4x4 = cellwise "first non-background wins" overlay with
priority panel1 > panel2 > panel3 (a cell takes panel1's color if nonzero,
else panel2's if nonzero, else panel3's).

Graph (opset 12, ir_version 8). We work in value space: a 1x1 Conv with
weight [0..9] turns a one-hot panel slice into its integer color grid. Then a
nested Where ("first nonzero wins") merges the three value panels, and a final
Equal against the channel index vector re-expands to a one-hot, padded to the
30x30 output (padding/background outside the 4x4 grid is all-false = <=0, as the
harness requires).

We slice the three 4x4 one-hot panels FIRST over channels 1:10 only (each
(1,9,4,4) fp32 = 576 B; channel 0/background contributes value 0 and is dropped),
so the only sizeable intermediates are those three slices; everything downstream
is tiny (1,1,4,4) value/bool tensors. This avoids the (1,1,30,30) full value grid
(3600 B) that a conv-on-full-input would create.

  p1 = Slice(input, ch 1:10, rows 0:4, cols 0:4)    (1,9,4,4) f32  576 B
  p2 = Slice(input, ch 1:10, rows 0:4, cols 5:9)    (1,9,4,4) f32  576 B
  p3 = Slice(input, ch 1:10, rows 0:4, cols 10:14)  (1,9,4,4) f32  576 B
  g1 = Conv(p1, W=[1..9] (1,9,1,1))                 (1,1,4,4) f32   64 B  value grid
  g2 = Conv(p2, W)                                  (1,1,4,4) f32   64 B
  g3 = Conv(p3, W)                                  (1,1,4,4) f32   64 B
  c1 = Greater(g1, 0)                               (1,1,4,4)  bool  16 B
  c2 = Greater(g2, 0)                               (1,1,4,4)  bool  16 B
  t  = Where(c2, g2, g3)                            (1,1,4,4)  f32   64 B
  ov = Where(c1, g1, t)                             (1,1,4,4)  f32   64 B  merged value
  oh = Equal(ov, rng=[0..9] (1,10,1,1))             (1,10,4,4) bool 160 B  one-hot
  output = Pad(oh, [0,0,0,0, 0,0,26,26], 0)         (1,10,30,30) bool  FREE
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task321.onnx"
TASK = 321


def build():
    # Conv weight over sliced channels 1..9 (channel 0 = background contributes
    # value 0 and is dropped from the slice to shrink the panel tensors).
    W = np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1)
    rng = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(rng, "rng"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        # Slice params over (ch, row, col): channels 1:10, rows 0:4, panel cols.
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "s1"),   # c1 r0 col0
        numpy_helper.from_array(np.array([10, 4, 4], np.int64), "e1"),
        numpy_helper.from_array(np.array([1, 0, 5], np.int64), "s2"),   # col5
        numpy_helper.from_array(np.array([10, 4, 9], np.int64), "e2"),
        numpy_helper.from_array(np.array([1, 0, 10], np.int64), "s3"),  # col10
        numpy_helper.from_array(np.array([10, 4, 14], np.int64), "e3"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),   # ch,rows,cols
        # Pad 4x4 -> 30x30 (bottom 26, right 26); zero (False) elsewhere.
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 26, 26], np.int64), "pads"),
        numpy_helper.from_array(np.array(False), "padval"),
    ]

    nodes = [
        helper.make_node("Slice", ["input", "s1", "e1", "ax"], ["p1"]),
        helper.make_node("Slice", ["input", "s2", "e2", "ax"], ["p2"]),
        helper.make_node("Slice", ["input", "s3", "e3", "ax"], ["p3"]),
        helper.make_node("Conv", ["p1", "W"], ["g1"]),
        helper.make_node("Conv", ["p2", "W"], ["g2"]),
        helper.make_node("Conv", ["p3", "W"], ["g3"]),
        helper.make_node("Greater", ["g1", "zero"], ["c1"]),
        helper.make_node("Greater", ["g2", "zero"], ["c2"]),
        helper.make_node("Where", ["c2", "g2", "g3"], ["t"]),
        helper.make_node("Where", ["c1", "g1", "t"], ["ov"]),
        helper.make_node("Equal", ["ov", "rng"], ["oh"]),
        helper.make_node("Pad", ["oh", "pads", "padval"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t321_overlay",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])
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
