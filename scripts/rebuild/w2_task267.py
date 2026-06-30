#!/usr/bin/env python3
"""Task 267 minimal rebuild: recolor shape to indicator color, erase indicator.

Rule (verified 264/264 in numpy): every 7x7 grid holds one shape in color S
(confined to rows 0..5, cols 1..6) plus a single indicator pixel at the fixed
corner (6,0) in color K. The output recolors the whole shape from S to K and
erases the indicator. So the 7x7 output is: color K at the shape cells, color 0
(background) everywhere else (including row 6 and col 0).

Harness semantics (convert_to_numpy): the expected one-hot fires channel 0 at
EVERY background cell of the 7x7 grid and channel K at the shape cells; padding
(rows/cols 7..29) is all-zero. So we must emit the full color grid and expand it
with Equal against the class range [0..9] (channel c fires where color==c),
exactly like the reference recolor models.

Because the indicator is the ONLY nonzero cell in rows 6 / col 0, the shape mask
= nonzero cells over channels 1..9, rows 0..5, cols 0..6. The scalar key color K
is read from the one-hot at (6,0).

Graph (opset 13), fp16 intermediates:
  body9 = Slice(input, ch 1..9, rows 0..5, cols 0..6)   (1,9,6,7) fp16
  body  = ReduceSum(body9, axis=1, keepdims)            (1,1,6,7) fp16  0/1 mask
  key   = Slice(input, row 6, col 0)                    (1,10,1,1) fp16 one-hot K
  kval  = ReduceSum(key * [0..9], axis=1, keepdims)     (1,1,1,1) fp16  scalar K
  cg    = Mul(body, kval)                               (1,1,6,7) fp16  K or 0
  exp   = Equal(cg, [0..9])                             (1,10,6,7) bool  ch c<-cg==c
  out   = Pad(exp, bottom 24, right 23)                 (1,10,30,30) bool (FREE out)

The bottom/right pad cells are False (channel 0 does NOT fire there) -> padding
stays all background-free, matching the all-zero expected padding. Row 6 of the
output grid is background: since we only emit rows 0..5 and pad the rest with
False, channel 0 does NOT fire on output row 6 -- but the expected DOES want
channel 0 there. We therefore emit the full 7 rows: body is padded to 7 rows of
zeros for row 6 before Equal so that Equal(0,0) lights channel 0 across the whole
7x7 grid. (Handled by slicing rows 0..6 of the cols-0..6 region for the Equal
extent; see build().)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task267.onnx"
TASK = 267
F16 = TensorProto.FLOAT16


def build():
    classes = np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1)
    init = [
        # Slice channel 0 over the shape region: ch 0, rows 0..5, cols 0..6
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "b_st"),
        numpy_helper.from_array(np.array([1, 6, 7], np.int64), "b_en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "b_ax"),
        # Slice key one-hot: row 6, col 0
        numpy_helper.from_array(np.array([6, 0], np.int64), "k_st"),
        numpy_helper.from_array(np.array([7, 1], np.int64), "k_en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "k_ax"),
        # axis for the key ReduceSum (channel axis)
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        # scalar one (for body = 1 - ch0), fp16
        numpy_helper.from_array(np.array(1.0, np.float16), "one16"),
        # class range [0..9] as fp16 (1,10,1,1)
        numpy_helper.from_array(classes, "classes"),
        # Pad cg (1,1,6,7) -> (1,1,7,7): add row 6 (=0 background) at bottom (end of axis 2)
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 1, 0], np.int64), "cgpad"),
        # Pad exp (1,10,7,7) -> (1,10,30,30): pad bottom 23 rows, right 23 cols
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 23, 23], np.int64), "pads"),
    ]
    nodes = [
        # shape mask over rows 0..5, cols 0..6: body = 1 - channel0 (background).
        # Row 6 (the key) is dropped from the slice, so the key is erased.
        # Do the Sub in fp32 (input dtype) then cast the single result to fp16,
        # so only one small fp32 tensor (the slice) is materialized.
        helper.make_node("Slice", ["input", "b_st", "b_en", "b_ax"], ["ch0f"]),
        helper.make_node("Cast", ["ch0f"], ["ch0"], to=F16),
        helper.make_node("Sub", ["one16", "ch0"], ["body"]),
        # scalar key color K = sum_c c * key_onehot; key slice cast to fp16 first
        helper.make_node("Slice", ["input", "k_st", "k_en", "k_ax"], ["keyf"]),
        helper.make_node("Cast", ["keyf"], ["key"], to=F16),
        helper.make_node("Mul", ["key", "classes"], ["kcls"]),
        helper.make_node("ReduceSum", ["kcls", "ax1"], ["kval"], keepdims=1),
        # color grid: K where body present, 0 elsewhere (rows 0..5)
        helper.make_node("Mul", ["body", "kval"], ["cg6"]),
        # add row 6 (background 0) so the full 7x7 grid is represented
        helper.make_node("Pad", ["cg6", "cgpad"], ["cg"], mode="constant"),
        # expand to channels: channel c fires where cg == c
        helper.make_node("Equal", ["cg", "classes"], ["exp"]),
        helper.make_node("Pad", ["exp", "pads"], ["output"], mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t267_recolor",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
