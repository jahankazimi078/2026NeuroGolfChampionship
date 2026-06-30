#!/usr/bin/env python3
"""Task 151 minimal rebuild: 3x3 ring around the line crossing.

Rule (verified 266/266 in numpy): the grid has one full horizontal line and one
full vertical line crossing at a unique cell (r,c). That cell is the only place
where the cell AND all four orthogonal neighbors are non-background. Output keeps
the input everywhere except the 8 cells of the 3x3 ring around (r,c), which are
set to color 4 (the center keeps its value).

Graph (opset 12). All intermediates are (1,1,30,30) — cheap — except the final
bool output (FREE).
  pres   = Conv(input, [0,1..1])          (1,1,30,30) f32  non-bg mask (ch1..9)
  plus   = Conv(pres, plus3x3)            (1,1,30,30) f32  =5 only at crossing
  cross  = Equal(plus, 5)                 bool
  crossf = Cast(cross, f32)
  boxsum = Conv(crossf, ones3x3)          (1,1,30,30) f32  >0 in 3x3 around cross
  box    = Greater(boxsum, 0.5)           bool
  ring   = And(box, Not(cross))           bool  the 8 surrounding cells
  color  = Conv(input, [0,1,2..9])        (1,1,30,30) f32  color index per cell
  cu     = Cast(color, uint8)
  Mfin   = Where(ring, 4, cu)             uint8  override ring -> 4
  eqc    = Equal(Mfin, [0..9])            (1,10,30,30) bool  (pad: Mfin=0 -> ch0)
  ingrid = Greater(Conv(input,ones10),0.5)(1,1,30,30) bool   true only inside grid
  output = And(eqc, ingrid)               (1,10,30,30) bool (FREE) kills pad ch0
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task151.onnx"
TASK = 151


def build():
    pres_k = np.array([0.0] + [1.0] * 9, np.float32).reshape(1, 10, 1, 1)
    plus_k = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.float32).reshape(1, 1, 3, 3)
    ones_k = np.ones((1, 1, 3, 3), np.float32)
    color_k = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    ones10_k = np.ones((1, 10, 1, 1), np.float32)

    init = [
        numpy_helper.from_array(pres_k, "pres_k"),
        numpy_helper.from_array(plus_k, "plus_k"),
        numpy_helper.from_array(ones_k, "ones_k"),
        numpy_helper.from_array(color_k, "color_k"),
        numpy_helper.from_array(ones10_k, "ones10_k"),
        numpy_helper.from_array(np.array(5.0, np.float32), "five"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(np.array(4, np.uint8), "four"),
        numpy_helper.from_array(
            np.arange(0, 10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng10"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "pres_k"], ["pres"]),
        helper.make_node("Conv", ["pres", "plus_k"], ["plus"], pads=[1, 1, 1, 1]),
        helper.make_node("Equal", ["plus", "five"], ["cross"]),
        helper.make_node("Cast", ["cross"], ["crossf"], to=TensorProto.FLOAT),
        helper.make_node("Conv", ["crossf", "ones_k"], ["boxsum"], pads=[1, 1, 1, 1]),
        helper.make_node("Greater", ["boxsum", "half"], ["box"]),
        helper.make_node("Not", ["cross"], ["ncross"]),
        helper.make_node("And", ["box", "ncross"], ["ring"]),
        helper.make_node("Conv", ["input", "color_k"], ["color"]),
        helper.make_node("Cast", ["color"], ["cu"], to=TensorProto.UINT8),
        helper.make_node("Where", ["ring", "four", "cu"], ["Mfin"]),
        helper.make_node("Equal", ["Mfin", "rng10"], ["eqc"]),
        helper.make_node("Conv", ["input", "ones10_k"], ["gsum"]),
        helper.make_node("Greater", ["gsum", "half"], ["ingrid"]),
        helper.make_node("And", ["eqc", "ingrid"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t151_cross_ring",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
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
