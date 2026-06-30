#!/usr/bin/env python3
"""Task 232 minimal rebuild: rightward alternating fill from a single seed/row.

Rule (verified 266/266 in numpy): each row has at most one non-zero seed pixel
of color v at column c (seed colors are 1-9, never 5). Output fills the row from
column c to the right edge: cells at even offset (j-c even) get color v, cells at
odd offset get color 5. Columns left of c stay background (0). Pad region (cells
outside the HxW grid, where the input one-hot sums to 0) must be ALL channels 0.

Construction (opset 12). CumSum requires int32/float, so the cumsum chain stays
f32; the label map is finished in uint8 (smaller) and Equal'd to make the free
bool output.

  rawf  = Conv(input, w=[0..9])      (1,1,30,30) f32 color grid
  presf = Conv(input, w=ones)        (1,1,30,30) f32  1 in-grid / 0 pad
  cvalf = CumSum(rawf, 3)            fill color v for j>=c, 0 before (1 seed/row)
  anyrf = Sign(cvalf)               (0/1) region mask (cvalf>=0)
  c2f   = CumSum(anyrf, 3)           offset+1 within region
  evenf = Mod(c2f, 2)               (0/1) 1 at even offset (fmod)
  even  = Cast(evenf -> bool)
  anyr  = Cast(anyrf -> bool)
  pres  = Cast(presf -> bool)
  cval  = Cast(cvalf -> uint8)
  fill  = Where(even, cval, 5)        color at even, 5 at odd
  inner = Where(anyr, fill, 0)        0 left of seed (j<c) -> background ch0
  M     = Where(pres, inner, 255)     pad -> 255 sentinel (matches nothing)
  out   = Equal(M, [0..9] u8)         (1,10,30,30) bool, FREE output
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task232.onnx"
TASK = 232


def build():
    init = [
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "wcolor"),
        numpy_helper.from_array(
            np.ones((1, 10, 1, 1), dtype=np.float32), "wones"),
        numpy_helper.from_array(np.array([3], np.int64), "ax3"),
        numpy_helper.from_array(np.array(2.0, np.float32), "f2"),
        numpy_helper.from_array(np.array(5, np.uint8), "u5"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(255, np.uint8), "u255"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng10"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "wcolor"], ["rawf"]),
        helper.make_node("Conv", ["input", "wones"], ["presf"]),
        helper.make_node("CumSum", ["rawf", "ax3"], ["cvalf"]),
        helper.make_node("Sign", ["cvalf"], ["anyrf"]),
        helper.make_node("CumSum", ["anyrf", "ax3"], ["c2f"]),
        helper.make_node("Mod", ["c2f", "f2"], ["evenf"], fmod=1),
        helper.make_node("Cast", ["evenf"], ["even"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["anyrf"], ["anyr"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["presf"], ["pres"], to=TensorProto.BOOL),
        helper.make_node("Cast", ["cvalf"], ["cval"], to=TensorProto.UINT8),
        helper.make_node("Where", ["even", "cval", "u5"], ["fill"]),
        helper.make_node("Where", ["anyr", "fill", "u0"], ["inner"]),
        helper.make_node("Where", ["pres", "inner", "u255"], ["M"]),
        helper.make_node("Equal", ["M", "rng10"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t232_altfill",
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
