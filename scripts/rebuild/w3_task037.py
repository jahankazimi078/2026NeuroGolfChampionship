#!/usr/bin/env python3
"""Task 37 minimal rebuild: connect same-color dot pairs with a 45-degree segment.

Rule (verified 266/266 in numpy AND through ORT on train+test+arc-gen):
Every nonzero color appears as EXACTLY two dots that lie on a common diagonal
(|dy| == |dx| != 0). The output draws the straight 45-degree segment between
each color's two dots (inclusive of endpoints). Different-color segments never
collide (verified: 0 overlaps across all examples), so each color is handled
independently and the background (color 0) is every cell not on any segment.
All grids are 10x10; input is the canonical one-hot (1,10,30,30) zero-padded.

Ray formulation (per color channel, on its dot mask D):
  a cell is on a slope +1 segment  iff  a dot lies up-left (incl self) AND a dot
  lies down-right (incl self) along the main diagonal through it; symmetrically
  for the slope -1 (anti-diagonal) segment. ON = (UL&DR) | (UR&DL). With exactly
  two dots on one diagonal this fills precisely the segment between them.

Graph (opset 12), 229 params / 24800 B intermediates (cost 25029, vs base 53326):
  col9f = Slice(input, ch 1:10, crop 10x10)          (1,9,10,10) f32
  col9  = Cast(col9f -> f16)                          (1,9,10,10) f16
  cb    = Reshape(col9 -> (9,1,10,10))                colors as batch -> ONE shared
                                                      kernel convolves all 9 colors
  UL/DR = Conv(cb, eye10)  pads (9,9,0,0)/(0,0,9,9)   main-diag rays  (9,1,10,10) f16
  UR/DL = Conv(cb, antieye) pads (9,0,0,9)/(0,9,9,0)  anti-diag rays  (9,1,10,10) f16
  seg9  = Max(Min(UL,DR), Min(UR,DL))                 (9,1,10,10) f16  ray-count>0 on seg
  seg   = Reshape(seg9 -> (1,9,10,10))                f16
  segb  = Greater(seg,0)                              (1,9,10,10) bool color masks
  fg9   = ReduceMax(seg9, axis0)                      (1,1,10,10) f16  any-color
  bgb   = LessOrEqual(fg9,0)                          (1,1,10,10) bool background
  allb  = Concat(bgb, segb, axis1)                    (1,10,10,10) bool ch0..9
  allu  = Cast(allb -> uint8)                         (1,10,10,10) uint8 (Pad needs uint8)
  out   = Pad(allu, H/W +20)                          (1,10,30,30) uint8  pad zeros

Channel 0 fires iff no color segment covers the cell; channel c>=1 fires iff the
cell is on color-c's segment; pad region (rows/cols 10..29) is all zero. The
shared (1,1,10,10) kernel reused across all 9 colors (batch trick) keeps params
tiny (two 100-tap diagonal kernels, shared by name across the two pad variants).
f16 conv path halves every intermediate vs f32. Output dtype uint8 is FREE.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task037.onnx"
TASK = 37


def build():
    Kdiag = np.eye(10, dtype=np.float16).reshape(1, 1, 10, 10)        # slope +1
    Kanti = np.fliplr(np.eye(10)).astype(np.float16).reshape(1, 1, 10, 10)  # slope -1
    init = [
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "sl_start"),
        numpy_helper.from_array(np.array([1, 10, 10, 10], np.int64), "sl_end"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "sl_ax"),
        numpy_helper.from_array(np.array([9, 1, 10, 10], np.int64), "rs9"),
        numpy_helper.from_array(Kdiag, "Kd"),
        numpy_helper.from_array(Kanti, "Ka"),
        numpy_helper.from_array(np.array([1, 9, 10, 10], np.int64), "rs199"),
        numpy_helper.from_array(np.array(0.0, np.float16), "z"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "padHW"),
    ]
    nodes = [
        helper.make_node("Slice",
                         ["input", "sl_start", "sl_end", "sl_ax"], ["col9f"]),
        helper.make_node("Cast", ["col9f"], ["col9"], to=TensorProto.FLOAT16),
        helper.make_node("Reshape", ["col9", "rs9"], ["cb"]),
        helper.make_node("Conv", ["cb", "Kd"], ["UL"], pads=[9, 9, 0, 0]),
        helper.make_node("Conv", ["cb", "Kd"], ["DR"], pads=[0, 0, 9, 9]),
        helper.make_node("Conv", ["cb", "Ka"], ["UR"], pads=[9, 0, 0, 9]),
        helper.make_node("Conv", ["cb", "Ka"], ["DL"], pads=[0, 9, 9, 0]),
        helper.make_node("Min", ["UL", "DR"], ["mMain"]),
        helper.make_node("Min", ["UR", "DL"], ["mAnti"]),
        helper.make_node("Max", ["mMain", "mAnti"], ["seg9"]),
        helper.make_node("Reshape", ["seg9", "rs199"], ["seg"]),
        helper.make_node("Greater", ["seg", "z"], ["segb"]),
        helper.make_node("ReduceMax", ["seg9"], ["fg9"], axes=[0], keepdims=1),
        helper.make_node("LessOrEqual", ["fg9", "z"], ["bgb"]),
        helper.make_node("Concat", ["bgb", "segb"], ["allb"], axis=1),
        helper.make_node("Cast", ["allb"], ["allu"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["allu", "padHW"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t037_connect_diag",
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
          f"points={points if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
