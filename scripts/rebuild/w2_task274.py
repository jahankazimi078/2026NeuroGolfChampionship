#!/usr/bin/env python3
"""Task 274 minimal rebuild: cup of 5s partially filled with 8s -> count gauge.

Rule (verified 269/269 in numpy): the input is a U-shaped "cup" made of color 5
walls/floor, partially filled from the bottom with color 8.  Let
  k = number of *interior-empty* rows = rows whose 8-count is 0 and whose 5-count
      is exactly 2 (the two cup walls, no floor, no fill).
The output is a fixed 3x3 grid in which the first k cells (in boustrophedon /
snake order  (0,0),(0,1),(0,2),(1,2),(1,1),(1,0),(2,0),(2,1),(2,2) ) are color 8
and the rest are color 0.  Across all 269 examples k in {1,2,3,4}, so only the
first row plus cell (1,2) are ever filled, but the snake constant generalises to
any k<=9.

Graph (opset 12).  A single per-row signal collapses the two conditions:
  s(row) = (#5 in row) - 10*(#8 in row)
  s == 2  <=>  exactly two 5s and zero 8s  (interior-empty row).
  (top rows s=0; filled rows s = 2 - 10*#8 < 0; floor row s = #5 >= 3.)
  Conv(input, W(1,10,1,30))  -> rc (1,1,30,1)        per-row signal s
      kernel = +1 on input channel 5, -10 on channel 8, over the full row width.
  emp   = Equal(rc, 2.0)             (1,1,30,1) bool   interior-empty row
  empf  = Cast(emp -> f32)
  k     = ReduceSum(empf)            ()                number of such rows
  fill  = Less(snake(3,3), k)        (3,3) bool        first k snake cells
  M     = Where(fill, c8v=8, bg=200) (3,3) uint8
  Mp    = Pad(M, [..27,27..], 201)   (30,30) uint8     outside sentinel
  out   = Equal(Mp, rng(1,10,1,1))  (1,10,30,30) bool  FREE output
rng = [200,1,2,3,4,5,6,7,8,9]: channel 0 fires on bg sentinel 200, channel 8 on
fill value 8; outside-grid sentinel 201 matches nothing.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task274.onnx"
TASK = 274

# boustrophedon (snake) index of each cell in the 3x3 output
SNAKE = np.array([[0, 1, 2],
                  [5, 4, 3],
                  [6, 7, 8]], np.float32)


def build():
    # Conv kernel: single output channel summing +1*ch5 - 10*ch8 over the full
    # row width.  s == 2 iff the row has exactly two 5s and zero 8s.
    W = np.zeros((1, 10, 1, 30), np.float32)
    W[0, 5, 0, :] = 1.0
    W[0, 8, 0, :] = -10.0

    init = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(SNAKE, "snake"),
        numpy_helper.from_array(np.array(8, np.uint8), "c8v"),
        numpy_helper.from_array(np.array(200, np.uint8), "bg"),
        numpy_helper.from_array(np.array(201, np.uint8), "sent"),
        numpy_helper.from_array(np.array([0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(
            np.array([200, 1, 2, 3, 4, 5, 6, 7, 8, 9], np.uint8).reshape(1, 10, 1, 1),
            "rng"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "W"], ["rc"], kernel_shape=[1, 30]),
        helper.make_node("Equal", ["rc", "two"], ["emp"]),
        helper.make_node("Cast", ["emp"], ["empf"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["empf"], ["k"], keepdims=0),
        helper.make_node("Less", ["snake", "k"], ["fill"]),
        helper.make_node("Where", ["fill", "c8v", "bg"], ["M"]),
        helper.make_node("Pad", ["M", "pads", "sent"], ["Mp"]),
        helper.make_node("Equal", ["Mp", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t274_cupgauge",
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
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
