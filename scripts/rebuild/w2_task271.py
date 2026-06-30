#!/usr/bin/env python
"""Task 271 minimal ONNX rebuild (target cost < 28991, current ~14.73 pts).

Rule (verified 267/267 in numpy): input is a 9x9 zero grid carrying several 3x3
blocks of 8s/1s; output is the 3x3 block with the most 1s.  Among all fully-
nonzero 3x3 windows the winner is the unique argmax of
    score = 10 * nonzero_count + ones_count
(equivalently a 3x3 Conv whose channel weights are 0 for ch0, 11 for ch1, 10 for
ch2..9).  The global max over the 7x7 valid-window region is unique on every
example, so the row-projection argmax (r0) and col-projection argmax (c0) recover
the winning corner, and the 3x3 block is Gather-extracted from the input.

Graph (opset 12):
  xs    = Slice(input, [0:10,0:9,0:9])                 (1,10,9,9) f32  3240 B
  score = Conv(xs, W(1,10,3,3))                        (1,1,7,7)  f32   196 B   90p
  rmax  = ReduceMax(score, axes=[3])                   (1,1,7,1)  f32    28 B
  cmax  = ReduceMax(score, axes=[2])                   (1,1,1,7)  f32    28 B
  r0    = ArgMax(rmax, axis=2)                          (1,1,1,1) i64     8 B
  c0    = ArgMax(cmax, axis=3)                          (1,1,1,1) i64     8 B
  ri    = Add(Reshape(r0,(1,)), [0,1,2])               (3,) i64               3p
  ci    = Add(Reshape(c0,(1,)), [0,1,2])               (3,) i64               3p
  xb    = Cast(xs -> uint8)                            (1,10,9,9) u8    810 B
  rows  = Gather(xb, ri, axis=2)                       (1,10,3,9) u8    270 B
  blk   = Gather(rows, ci, axis=3)                     (1,10,3,3) u8     90 B
  out   = Pad(blk, [0,0,0,0,0,0,27,27])                (1,10,30,30)  FREE
Block cells carry 1 on their color channel (>0); pad region is all 0 (<=0), so
the >0 threshold decodes exactly.  (Pad has no bool kernel; uint8 itemsize is 1
like bool.)  Cost ~= 4631 mem + 111 params.
"""
import sys, os
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f'{ROOT}/data/processed/rebuild_w2/task271.onnx'
TASK = 271


def build():
    W = np.zeros((1, 10, 3, 3), np.float32)
    W[0, 1, :, :] = 11.0   # ch1 (color 1): 10 for nonzero + 1 extra for ones
    W[0, 2:, :, :] = 10.0  # ch2..9: 10 for nonzero

    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([10, 9, 9], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(np.array([1], np.int64), "sh1"),
        numpy_helper.from_array(np.array([0, 1, 2], np.int64), "off"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["xs"]),
        helper.make_node("Conv", ["xs", "W"], ["score"], kernel_shape=[3, 3]),
        helper.make_node("ReduceMax", ["score"], ["rmax"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["score"], ["cmax"], axes=[2], keepdims=1),
        helper.make_node("ArgMax", ["rmax"], ["r0"], axis=2, keepdims=1),
        helper.make_node("ArgMax", ["cmax"], ["c0"], axis=3, keepdims=1),
        helper.make_node("Reshape", ["r0", "sh1"], ["r0f"]),
        helper.make_node("Reshape", ["c0", "sh1"], ["c0f"]),
        helper.make_node("Add", ["r0f", "off"], ["ri"]),
        helper.make_node("Add", ["c0f", "off"], ["ci"]),
        helper.make_node("Cast", ["xs"], ["xb"], to=TensorProto.UINT8),
        helper.make_node("Gather", ["xb", "ri"], ["rows"], axis=2),
        helper.make_node("Gather", ["rows", "ci"], ["blk"], axis=3),
        helper.make_node("Pad", ["blk", "pads"], ["output"]),
    ]
    value_info = [
        helper.make_tensor_value_info("xs", TensorProto.FLOAT, [1, 10, 9, 9]),
        helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, 1, 7, 7]),
        helper.make_tensor_value_info("rmax", TensorProto.FLOAT, [1, 1, 7, 1]),
        helper.make_tensor_value_info("cmax", TensorProto.FLOAT, [1, 1, 1, 7]),
        helper.make_tensor_value_info("r0", TensorProto.INT64, [1, 1, 1, 1]),
        helper.make_tensor_value_info("c0", TensorProto.INT64, [1, 1, 1, 1]),
        helper.make_tensor_value_info("r0f", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("c0f", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("ri", TensorProto.INT64, [3]),
        helper.make_tensor_value_info("ci", TensorProto.INT64, [3]),
        helper.make_tensor_value_info("xb", TensorProto.UINT8, [1, 10, 9, 9]),
        helper.make_tensor_value_info("rows", TensorProto.UINT8, [1, 10, 3, 9]),
        helper.make_tensor_value_info("blk", TensorProto.UINT8, [1, 10, 3, 3]),
    ]
    graph = helper.make_graph(
        nodes, "task271",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
        initializer=init, value_info=value_info)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    return model


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
    sys.path.insert(0, f'{ROOT}/scripts')
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f'score_model: wrong={wrong} mem={mem} params={params} '
          f'cost={None if mem is None else mem + params} '
          f'points={None if points is None else round(points, 4)}')
    return wrong, mem, params, points


if __name__ == '__main__':
    main()
