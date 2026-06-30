#!/usr/bin/env python3
"""Task 027 minimal rebuild: point-symmetry (180-deg rotation) arm completion.

Rule (verified 265/265 in numpy on train+test+arc-gen):
  Inputs are 10x10, colors {0,1}. The color-1 figure is point-symmetric about a
  center on the main diagonal EXCEPT for one protruding arm. The output keeps the
  color-1 figure and paints color 2 on the cells of the figure's 180-deg rotation
  that are currently background (i.e. the reflected missing arm). The rotation
  center is one of the two diagonal candidates:
    k=9  -> r->9-r,  c->9-c   (full reversal of the 10x10 grid)
    k=10 -> r->10-r, c->10-c  (reversal shifted by 1 with zero-fill)
  whichever maximizes self-overlap (sum of figure & rotated-figure). When the two
  overlaps tie, both produce the identical output.

Graph (opset 12), all small uint8/bool/fp32 10x10 intermediates:
  m10  = Slice(input ch1, 10x10)                (1,1,10,10) f32  figure mask
  R9   = Slice(m10, steps=-1 on H,W)            (1,1,10,10) f32  full reversal
  r9in = Slice(R9, 0:9,0:9)                      (1,1,9,9)  f32
  R10  = Pad(r9in, top-left 1)                   (1,1,10,10) f32  shifted reversal
  ov9  = ReduceSum(m10 * R9)                     ()         f32
  ov10 = ReduceSum(m10 * R10)                    ()         f32
  cond = GreaterOrEqual(ov9, ov10)              ()         bool
  R    = Where(cond, R9, R10)                    (1,1,10,10) f32  chosen rotation
  mb   = Cast(m10, bool); Rb = Cast(R, bool)
  M    = Where(mb, c1, Where(Rb, c2, c0))        (1,1,10,10) uint8 color codes
  Mp   = Pad(M, right/bottom 20, sentinel 255)   (1,1,30,30) uint8
  out  = Equal(Mp, rng[0..9])                    (1,10,30,30) bool  (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task027.onnx"
TASK = 27


def build():
    init = [
        # slice color-1 channel + top-left 10x10 in one shot
        numpy_helper.from_array(np.array([1, 0, 0], np.int64), "s_m"),
        numpy_helper.from_array(np.array([2, 10, 10], np.int64), "e_m"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax_m"),
        # reverse H,W (steps -1)
        numpy_helper.from_array(np.array([9, 9], np.int64), "s_rev"),
        numpy_helper.from_array(np.array([-11, -11], np.int64), "e_rev"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax_rev"),
        numpy_helper.from_array(np.array([-1, -1], np.int64), "st_rev"),
        # slice R9 inner 0:9,0:9
        numpy_helper.from_array(np.array([0, 0], np.int64), "s_in"),
        numpy_helper.from_array(np.array([9, 9], np.int64), "e_in"),
        # pad inner by 1 at top-left -> 10x10 (shifted reversal)
        numpy_helper.from_array(
            np.array([0, 0, 1, 1, 0, 0, 0, 0], np.int64), "pad_shift"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_u"),
        # color code constants
        numpy_helper.from_array(np.array(0, np.uint8), "c0"),
        numpy_helper.from_array(np.array(1, np.uint8), "c1"),
        numpy_helper.from_array(np.array(2, np.uint8), "c2"),
        # pad color map to 30x30 with sentinel 255
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pad_full"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        # rng of colors 0..9
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # color-1 mask cropped to 10x10, cast to uint8 (0/1)
        helper.make_node("Slice", ["input", "s_m", "e_m", "ax_m"], ["m10f"]),
        helper.make_node("Cast", ["m10f"], ["mu"], to=TensorProto.UINT8),
        # R9 = full reversal of 10x10; R10 = reversal shifted by 1 (zero-fill)
        helper.make_node("Slice",
                         ["mu", "s_rev", "e_rev", "ax_rev", "st_rev"],
                         ["R9"]),
        helper.make_node("Slice", ["R9", "s_in", "e_in", "ax_rev"], ["r9in"]),
        helper.make_node("Pad", ["r9in", "pad_shift", "zero_u"], ["R10"]),
        # overlaps (Min == AND for 0/1; cast to float for ReduceSum)
        helper.make_node("Min", ["mu", "R9"], ["p9"]),
        helper.make_node("Min", ["mu", "R10"], ["p10"]),
        helper.make_node("Cast", ["p9"], ["p9f"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["p10"], ["p10f"], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", ["p9f"], ["ov9"], keepdims=0),
        helper.make_node("ReduceSum", ["p10f"], ["ov10"], keepdims=0),
        helper.make_node("GreaterOrEqual", ["ov9", "ov10"], ["cond"]),
        helper.make_node("Where", ["cond", "R9", "R10"], ["R"]),
        # build color-code map: m->1, else (R->2, else 0)
        helper.make_node("Cast", ["mu"], ["mb"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["R"], ["Rb"], to=TensorProto.BOOL),
        helper.make_node("Where", ["Rb", "c2", "c0"], ["bg2"]),
        helper.make_node("Where", ["mb", "c1", "bg2"], ["M"]),
        helper.make_node("Pad", ["M", "pad_full", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t027_point_symmetry",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
