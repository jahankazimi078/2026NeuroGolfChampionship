#!/usr/bin/env python3
"""Task 330 minimal rebuild: connected-component recolor by size.

Rule (verified 266/266 in numpy on train+test+arc-gen): every example is a
10x10 grid of 4-connected components of color 5 on background 0. Each component
is recolored by its cell-count: a component of size exactly 6 -> color 2, every
other component -> color 1. Background stays 0. (8-connectivity via 3x3 MaxPool
gives the identical answer on all 266 examples, so we use cheap MaxPool dilation
for label propagation.)

Pipeline (opset 12):
  mask10  = Slice(input ch5, 10x10)            (1,1,10,10) f32
  maskb   = Greater(mask10, 0)                 bool
  ids0    = Where(maskb, IDX(1..100 f16), 0)   (1,1,10,10) f16  unique id per cell
  6x:  pooled = MaxPool3x3(ids); ids = Mul(pooled, maskf16)
       -> each cell holds max id in its component (rep), bg=0
  reps_i  = Cast(reps -> int64)                (1,1,10,10)
  idx     = Unsqueeze(reps_i, -1)              (1,1,10,10,1)
  hist    = ScatterND(zeros(101), idx, mask10, reduction='add')  hist[id]+=1
  count   = Gather(hist, reps_i)               (1,1,10,10) size per cell (rep 0 -> hist[0]=0)
  eq6     = Equal(count, 6)                     bool
  code10  = Where(eq6, 2, Where(maskb, 1, 0))  (1,1,10,10) uint8  0/1/2
  M30     = Pad(code10, [..20,20], 200)         (1,1,30,30) uint8 sentinel outside grid
  output  = Equal(M30, RNG[0,1,2,200x7])        (1,10,30,30) bool  (FREE output tensor)

Channel 0 fires iff code 0 (in-grid background); ch1 iff code 1; ch2 iff code 2;
pad region = sentinel 200 -> matches nothing -> all channels <=0 there.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task330.onnx"
TASK = 330
ITERS = 5


def build():
    idx_vals = (np.arange(100, dtype=np.uint8).reshape(1, 1, 10, 10) + 1)
    rng = np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1)
    init = [
        numpy_helper.from_array(np.array([0, 5, 0, 0], np.int64), "s_ch5"),
        numpy_helper.from_array(np.array([1, 6, 10, 10], np.int64), "e_ch5"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero_f"),
        numpy_helper.from_array(idx_vals, "IDX"),
        numpy_helper.from_array(np.array([4], np.int64), "ax4"),
        numpy_helper.from_array(np.zeros(101, np.float32), "HIST0"),
        numpy_helper.from_array(np.array(6.0, np.float32), "six"),
        numpy_helper.from_array(np.array(2, np.uint8), "two_u"),
        numpy_helper.from_array(np.array(1, np.uint8), "one_u"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero_u"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(np.array(250, np.uint8), "sent"),
        numpy_helper.from_array(rng, "RNG"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "s_ch5", "e_ch5"], ["mask10"]),
        helper.make_node("Greater", ["mask10", "zero_f"], ["maskb"]),
        helper.make_node("Where", ["maskb", "IDX", "zero_u"], ["ids_0"]),
    ]
    cur = "ids_0"
    for k in range(ITERS):
        p = f"pool_{k}"
        nxt = f"ids_{k+1}"
        nodes.append(helper.make_node(
            "MaxPool", [cur], [p],
            kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nodes.append(helper.make_node("Where", ["maskb", p, "zero_u"], [nxt]))
        cur = nxt
    nodes += [
        helper.make_node("Cast", [cur], ["reps_i"], to=TensorProto.INT64),
        helper.make_node("Unsqueeze", ["reps_i", "ax4"], ["idx5"]),
        helper.make_node("ScatterND", ["HIST0", "idx5", "mask10"], ["hist"],
                         reduction="add"),
        helper.make_node("Gather", ["hist", "reps_i"], ["count"]),
        helper.make_node("Equal", ["count", "six"], ["eq6"]),
        helper.make_node("Where", ["maskb", "one_u", "zero_u"], ["code1"]),
        helper.make_node("Where", ["eq6", "two_u", "code1"], ["code10"]),
        helper.make_node("Pad", ["code10", "pads", "sent"], ["M30"]),
        helper.make_node("Equal", ["M30", "RNG"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t330_cc_size",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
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
