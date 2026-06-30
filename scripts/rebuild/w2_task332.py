#!/usr/bin/env python3
"""Task 332 minimal rebuild: right-edge column parity recolor.

Rule (verified 267/267 in numpy): grids are 3 rows x W (W in 10..20), exactly one
5 per column (every column occupied, contiguous from col 0). The 5 in column c
becomes 3 iff its distance from the RIGHT edge (W-1-c) is even, else stays 5.
Cells that are 0 stay 0.

Contiguous formulation: W = number of occupied columns = ReduceSum of the
per-column present mask (every column has a 5). Column c recolors to 3 iff
(W - c) is odd. Background 0-cells inside the 3xW grid -> color 0; everything
outside -> nothing.

Memory trick: the grid is only 3 rows, so all per-pixel work is done on a
(1,1,3,30) slice of channel 5; the result is Pad'ed to (1,1,30,30) with a
sentinel (rows 3..29 = outside grid). Only one full-size (1,1,30,30) uint8
class map M exists; everything else is tiny.

Graph (opset 12):
  x5    = Slice(input, ch 5:6, rows 0:3)                (1,1,3,30) f32
  pres  = ReduceMax(x5, axis=2)                          (1,1,1,30)  col occupied
  W     = ReduceSum(pres, axis=3)                        (1,1,1,1)
  par   = (W - c) mod 2  via val - 2*floor(val*0.5)      (1,1,1,30)
  fcol  = 5*pres - 2*pres*par  -> {5 stay, 3 recolor}    (1,1,1,30) -> uint8
  isfive= Greater(x5, 0)                                 (1,1,3,30) bool
  bg    = Where(presb, 0, sent)                          (1,1,3,30) uint8
  M3    = Where(isfive, fcol, bg)                        (1,1,3,30) uint8
  M     = Pad(M3, bottom 27 rows, sent)                  (1,1,30,30) uint8
  out   = Equal(M, range 0..9)                           (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task332.onnx"
TASK = 332
SENT = 200  # sentinel uint8 (outside grid; matches no color channel 0..9)


def build():
    carange = np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30)
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([6, 3, 30], np.int64), "en"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
        numpy_helper.from_array(carange, "carange"),
        numpy_helper.from_array(np.array(0.5, np.float16), "half_k"),
        numpy_helper.from_array(np.array(2.0, np.float16), "two"),
        numpy_helper.from_array(np.array(5.0, np.float16), "five"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(SENT, np.uint8), "sent"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        # Pad amounts: [b,c,h,w] begin then end. Pad rows (h) at end by 27.
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 0], np.int64), "pads"),
        numpy_helper.from_array(rng, "rng"),
    ]

    nodes = [
        # channel-5 plane over the 3 grid rows: (1,1,3,30)
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["x5"]),
        # per-column present mask via max over rows (axis 2)
        helper.make_node("ReduceMax", ["x5"], ["pres"], axes=[2], keepdims=1),
        # W = number of occupied columns (cast to fp16 for the cheap column chain)
        helper.make_node("ReduceSum", ["pres"], ["Wf"], axes=[3], keepdims=1),
        helper.make_node("Cast", ["Wf"], ["W"], to=TensorProto.FLOAT16),
        # val = W - c ; par = val mod 2 = val - 2*floor(val/2)
        helper.make_node("Sub", ["W", "carange"], ["val"]),
        helper.make_node("Mul", ["val", "half_k"], ["valh"]),
        helper.make_node("Floor", ["valh"], ["fl"]),
        helper.make_node("Mul", ["fl", "two"], ["fl2"]),
        helper.make_node("Sub", ["val", "fl2"], ["par"]),
        # fcol = 5 - 2*par  -> 5 (stay) or 3 (recolor); only read on occupied cols
        helper.make_node("Mul", ["par", "two"], ["par2"]),
        helper.make_node("Sub", ["five", "par2"], ["fcolf"]),
        helper.make_node("Cast", ["fcolf"], ["fcol"], to=TensorProto.UINT8),
        # masks
        helper.make_node("Greater", ["x5", "zero"], ["isfive"]),
        helper.make_node("Cast", ["pres"], ["presb"], to=TensorProto.BOOL),
        # background class: 0 inside occupied columns, sentinel elsewhere
        helper.make_node("Where", ["presb", "u0", "sent"], ["bg"]),
        # class map over 3 grid rows
        helper.make_node("Where", ["isfive", "fcol", "bg"], ["M3"]),
        # pad rows 3..29 with sentinel -> full (1,1,30,30)
        helper.make_node("Pad", ["M3", "pads", "sent"], ["M"]),
        # channel k fires iff M == k
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t332_rightedge_parity",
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
