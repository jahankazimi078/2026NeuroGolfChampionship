#!/usr/bin/env python3
"""Task 211 minimal rebuild: fixed separable permutation 3x2 -> 9x4.

Rule (verified 266/266 in numpy): every input is exactly 3 rows x 2 cols; the
output is 9 rows x 4 cols with out(r,c) = I(rho[r], gamma[c]), a separable
permutation with the FIXED index vectors
    rho   = [2,1,0,0,1,2,2,1,0]   (output rows -> input rows)
    gamma = [1,0,0,1]             (output cols -> input cols)
i.e. M = [fliplr(I) | I] and output = vstack[flipud(M); M; flipud(M)].

Because the input is one-hot (1,10,30,30), permuting spatial positions just
permutes the per-channel 0/1 cells, so two Gathers (one per spatial axis)
reproduce the output exactly. We slice the live 3x2 region first to keep every
intermediate tiny, drop to bool (free output dtype, 1 byte) before gathering,
and Pad the 9x4 result up to 30x30.

Graph (opset 12):
  s   = Slice(input, [0,0], [3,2], axes=[2,3])      (1,10,3,2) f32  240 B
  b   = Greater(s, 0.0)                              (1,10,3,2) bool  60 B
  gc  = Gather(b, gamma, axis=3)                     (1,10,3,4) bool 120 B
  gr  = Gather(gc, rho, axis=2)                      (1,10,9,4) bool 360 B
  out = Pad(gr, [0,0,0,0, 0,0,21,26], False)         (1,10,30,30) bool  (FREE)
Channel c fires at (r,c') iff the gathered input cell had color c. The pad
region is all-False (<=0), satisfying the harness pad constraint.
mem = 240+60+120+360 = 780 B; params: starts(2)+ends(2)+axes(2)+gamma(4)+
rho(9)+pads(8)+zero(1)+padval(1) = 29.  cost = 809 (beats 1521).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task211.onnx"
TASK = 211

RHO = [2, 1, 0, 0, 1, 2, 2, 1, 0]   # output rows -> input rows
GAMMA = [1, 0, 0, 1]                 # output cols -> input cols


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([3, 2], np.int64), "en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax"),
        numpy_helper.from_array(np.array(GAMMA, np.int64), "gamma"),
        numpy_helper.from_array(np.array(RHO, np.int64), "rho"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 21, 26], np.int64), "pads"),
        numpy_helper.from_array(np.array(False), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["s"]),
        helper.make_node("Greater", ["s", "zero"], ["b"]),
        helper.make_node("Gather", ["b", "gamma"], ["gc"], axis=3),
        helper.make_node("Gather", ["gc", "rho"], ["gr"], axis=2),
        helper.make_node("Pad", ["gr", "pads", "padval"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t211_perm",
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
