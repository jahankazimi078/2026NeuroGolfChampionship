#!/usr/bin/env python3
"""Task 235 minimal rebuild: 4x14 input = three 4x4 blocks of 5s (separated by
0-columns at 4 and 9), each block has at most one 2x2 hole of 0s. Output is 3x3
(row = block), every column the same color, color = f(hole position):

  no hole       -> 2
  hole @ (1,0)  -> 3
  hole @ (1,1)  -> 8
  hole @ (2,1)  -> 4

Verified 69/69 (train+test+arc-gen). The hole state is read from 3 probe cells
per block on channel 0 (color-0 plane): A=(1,base), B=(1,base+2), C=(3,base+1),
base in {0,5,10}. At most one probe is 1, so the color is the linear form
  m = 2 + 1*A + 6*B + 2*C   (A->3, B->8, C->4, none->2).

Graph (opset 12):
  c0   = Slice(input, ch 0)                 (1,1,30,30) f32
  flat = Reshape(c0, [900])                 (900,)      f32
  hole = Gather(flat, idx(3,3))             (3,3)       f32  probe values 0/1
  w    = Mul(hole, wts[1,6,2])              (3,3)       f32
  s    = ReduceSum(w, axis=1, keepdims=1)   (3,1)       f32
  m    = Add(s, 2)                          (3,1)       f32  block color
  g3   = Mul(m, ones(1,3))                  (3,3)       f32  fill 3 columns
  gu   = Cast(g3 -> uint8)                  (3,3)       u8
  gp   = Pad(gu, top/left 0, bottom/right)  (30,30)     u8   pad value 99
  grid = Reshape(gp, [1,1,30,30])           (1,1,30,30) u8
  out  = Equal(grid, arange(10)[1,10,1,1])  (1,10,30,30) bool  (FREE output)
pad value 99 matches no channel -> pad region all-false (<=0). Channel c fires
iff grid==c.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task235.onnx"
TASK = 235


def build():
    # GatherND indices into input (1,10,30,30): probe channel-0 cells.
    # A=(1,base), B=(1,base+2), C=(3,base+1), base in {0,5,10}.
    gidx = np.array(
        [[[0, 0, 1, base + 0], [0, 0, 1, base + 2], [0, 0, 3, base + 1]]
         for base in (0, 5, 10)], dtype=np.int64).reshape(1, 1, 3, 3, 4)
    # GatherND(input(1,10,30,30), gidx(1,1,3,3,4)) -> (1,1,3,3)

    init = [
        numpy_helper.from_array(gidx, "gidx"),
        numpy_helper.from_array(
            np.array([1.0, 6.0, 2.0], np.float32).reshape(1, 1, 1, 3),
            "wts"),
        numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        numpy_helper.from_array(np.ones((1, 1, 1, 3), np.float32), "ones3"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "pf"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        helper.make_node("GatherND", ["input", "gidx"], ["hole"]),
        helper.make_node("Mul", ["hole", "wts"], ["w"]),
        helper.make_node("ReduceSum", ["w"], ["s"], axes=[3], keepdims=1),
        helper.make_node("Add", ["s", "two"], ["m4"]),
        helper.make_node("Mul", ["m4", "ones3"], ["g4"]),
        helper.make_node("Equal", ["g4", "rng"], ["oh"]),
        helper.make_node("Cast", ["oh"], ["ohu"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["ohu", "pads", "pf"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t235_blockholes",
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
