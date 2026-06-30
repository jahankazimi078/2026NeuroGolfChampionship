#!/usr/bin/env python3
"""Task 347 minimal rebuild: OR of two side-by-side halves.

Rule (verified 269/269 in numpy): input is a fixed HxW grid of even width; the
left half (cols 0:W/2) and right half (cols W/2:W) are overlaid. Output is HxW/2:
each cell is color 6 where the left OR right half is non-zero, else color 0. (In
arc-gen the left half is color 4, the right half color 3, all grids 3x6 -> 3x3,
but the rule is the general per-cell OR, "nonzero" = any color 1..9.)

The one-hot output sets channel 6 on OR cells and channel 0 on the remaining
in-grid cells (color 0); everything outside the 3x3 grid is all-zero.

Graph (opset 12), 4 nodes:
  S = Slice(input, ch 1:10, rows 0:3, cols 0:6)   (1,9,3,6) f32
        drop empty channel 0; restrict to the 3x6 grid region.
  C = Conv(S, w1) kernel (1,9,1,4), taps @kw0 & kw3 -> (1,1,3,3) f32
        C[0,0,r,c] = sum_ch S[ch,r,c] + sum_ch S[ch,r,c+3]
                   = (left[r,c] nonzero) + (right[r,c] nonzero) in {0,1,2}
  O = Conv(C, w2,b2) 1x1, out_ch=10: ch6 = +C, ch0 = 1 - C, rest 0  (1,10,3,3)
        threshold >0: ch6 fires iff C>=1 (OR); ch0 fires iff C==0 (not OR).
  out = Pad(O, after rows 27, cols 27) -> (1,10,30,30)   (free output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task347.onnx"
TASK = 347


def build():
    # Single merged Conv: kernel (7,2,1,4) over channels {3,4} with column taps
    # at kw0 (left) and kw3 (right). out_ch 6 = +taps (OR count, fires iff OR);
    # out_ch 0 = -taps + 1 (fires iff OR count == 0); out_ch 1..5 = 0.
    w = np.zeros((7, 2, 1, 4), np.float32)
    w[6, :, 0, 0] = 1.0
    w[6, :, 0, 3] = 1.0
    w[0, :, 0, 0] = -1.0
    w[0, :, 0, 3] = -1.0
    b = np.zeros((7,), np.float32)
    b[0] = 1.0
    init = [
        numpy_helper.from_array(np.array([3, 0, 0], np.int64), "sstart"),  # ch3,r0,c0
        numpy_helper.from_array(np.array([5, 3, 6], np.int64), "send"),    # ch5,r3,c6
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "saxes"),   # ch,row,col
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(b, "b"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 3, 27, 27], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "sstart", "send", "saxes"], ["S"]),
        helper.make_node("Conv", ["S", "w", "b"], ["O"],
                         kernel_shape=[1, 4], strides=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("Pad", ["O", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t347_halves_or",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
