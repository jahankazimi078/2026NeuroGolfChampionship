#!/usr/bin/env python3
"""Task 026 minimal rebuild: NOR of two 5x3 half-grids -> color 8.

Rule (verified 268/268 in numpy): input is fixed 5x7 with a separator column
of 1s at col 3. Left half = cols 0-2, right half = cols 4-6. Output (5x3) cell
is color 8 iff BOTH the left cell and the right cell are color 0, else color 0.
(In one-hot terms: out[r,c]=8 iff in_channel0[r,c]==1 AND in_channel0[r,c+4]==1.)

Graph (opset 12):
  c0    = Slice(input, channel 0)            (1,1,30,30) f32  (only the "0" plane)
  left  = Slice(c0, rows0:5, cols0:3)        (1,1,5,3)   f32
  right = Slice(c0, rows0:5, cols4:7)        (1,1,5,3)   f32
  andv  = Mul(left,right)                     (1,1,5,3)   f32  1.0 where both 0
  m8    = Mul(andv, 8)                        (1,1,5,3)   f32  0 or 8
  Mp    = Pad(m8, [..],[..], value=201)      (1,1,30,30) f32  201 outside grid
  out   = Equal(Mp, [0..9](1,10,1,1))        (1,10,30,30) bool (FREE output)
Channel 0 fires where Mp==0 (non-AND in-grid cells); channel 8 fires where
Mp==8 (AND cells). Sentinel 201 in the pad region matches no channel.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w6/task026.onnx"
TASK = 26


def build():
    init = [
        # left half: channel0, rows0:5, cols0:3  (axes 1,2,3)
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "ls"),
        numpy_helper.from_array(np.array([1, 5, 3], np.int64), "le"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        # right half: channel0, rows0:5, cols4:7
        numpy_helper.from_array(np.array([0, 0, 4], np.int64), "rs"),
        numpy_helper.from_array(np.array([1, 5, 7], np.int64), "re"),
        # spatial pad to 30x30 (pad only H,W ends): rows +25, cols +27
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 25, 27], np.int64), "pads"),
        # zero uint8 plane for empty channels
        numpy_helper.from_array(np.zeros((1, 1, 5, 3), np.uint8), "z"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "ls", "le", "ax"], ["left"]),
        helper.make_node("Slice", ["input", "rs", "re", "ax"], ["right"]),
        # andb = left AND right (both color 0)            (1,1,5,3) bool
        helper.make_node("Cast", ["left"], ["lb"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["right"], ["rb"], to=TensorProto.BOOL),
        helper.make_node("And", ["lb", "rb"], ["andb"]),
        # notand -> channel 0; andv -> channel 8
        helper.make_node("Not", ["andb"], ["notb"]),
        helper.make_node("Cast", ["andb"], ["andu"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["notb"], ["notu"], to=TensorProto.UINT8),
        # (1,10,5,3) uint8: [ch0=notu, ch1..7=0, ch8=andu, ch9=0]
        helper.make_node(
            "Concat",
            ["notu", "z", "z", "z", "z", "z", "z", "z", "andu", "z"],
            ["smallu"], axis=1),
        # spatial-pad to the (1,10,30,30) uint8 graph output (pad value 0)
        helper.make_node("Pad", ["smallu", "pads"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t026_nor",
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
