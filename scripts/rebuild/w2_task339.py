#!/usr/bin/env python3
"""Task 339 minimal rebuild (family=count).

Rule (verified 266/266 in numpy): every input is 3x3 with exactly one nonzero
color C occupying k cells (1<=k<=9).  Output is a single row 1 x k filled with
color C.  In one-hot terms the output (1,10,30,30) fires channel C at
(0, C, 0, j) for j in 0..k-1 and is <=0 everywhere else.

Key: ReduceSum(input, axes=[2,3]) gives a per-channel count; channel c (1..9)
equals k iff c==C, else 0 (channel 0 = 9-k, dropped).  Then channel c fires at
column j iff j < count[c]  ==  Less(arange(30), count[c]).  This naturally
places the bar in row "index 0"; padding the height dimension by 29 at the
bottom keeps content only in row 0, and padding the channel dimension by 1 at
the front re-inserts the (always-false) background channel 0.

Graph (opset 12), ~42 params / ~346 B intermediates (cost ~388, beats 884):
  cnt  = ReduceSum(input, axes=[2,3], keepdims=1)   (1,10,1,1) f32  40 B
  cnt9 = Slice(cnt, 1:10, axis=1)                    (1, 9,1,1) f32  36 B
  mask = Less(arange30[1,1,1,30], cnt9)              (1, 9,1,30) bool 270 B
  out  = Pad(mask, [0,1,0,0, 0,0,29,0], False)       (1,10,30,30) bool  (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task339.onnx"
TASK = 339


def build():
    init = [
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([10], np.int64), "e10"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(
            np.arange(9, dtype=np.float32).reshape(1, 1, 1, 9), "arange30"),
        numpy_helper.from_array(
            np.array([0, 1, 0, 0, 0, 0, 29, 21], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero"),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[2, 3], keepdims=1),
        helper.make_node("Slice", ["cnt", "s1", "e10", "ax1"], ["cnt9"]),
        helper.make_node("Less", ["arange30", "cnt9"], ["mask"]),
        helper.make_node("Cast", ["mask"], ["masku"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["masku", "pads", "zero"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t339_count",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
