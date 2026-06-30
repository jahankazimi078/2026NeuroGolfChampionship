#!/usr/bin/env python3
"""task291 minimal ONNX rebuild (family=count, target beat cost 4327).

Rule (verified 265/265 in numpy across train+test+arc-gen):
The grid holds several solid rectangles plus exactly one shape with an interior
hole.  Output is 1x1 = the holed shape's color, i.e. the unique nonzero color
whose bounding-box area exceeds its cell count.  Because every color forms one
contiguous shape, bbox-area == (#occupied rows) * (#occupied cols); for a solid
rectangle that equals the cell count, for the holed shape it is strictly larger.
The answer color has d = area-cnt >= 1; every other color has d <= 0 (clean
margin, verified on all examples), so Greater(d,0) selects exactly the answer
channel.

Graph (opset 12):
  rows = ReduceMax(input, axes=[3])        (1,10,30) f32   per-color rows present
  cols = ReduceMax(input, axes=[2])        (1,10,30) f32   per-color cols present
  nr   = ReduceSum(rows, axes=[2])         (1,10,1)  f32   #occupied rows
  nc   = ReduceSum(cols, axes=[2])         (1,10,1)  f32   #occupied cols
  area = Mul(nr, nc)                        (1,10,1)  f32   bbox area
  cnt  = ReduceSum(input, axes=[2,3])      (1,10,1,1)f32   cell count
  d    = Sub(area_4d, cnt)                  (1,10,1,1)f32   area - count
  fire = Greater(d, zero)                   (1,10,1,1)bool  answer channel
  out  = Pad(fire, pads, false)             (1,10,30,30)bool  fire only at (0,0)
The (1,10,1,1) reshape of area is folded by inserting an extra axis via the
ReduceSum keepdims on the originals.  Output bool tensor is FREE.
"""
import sys
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task291.onnx"
TASK = 291


def build():
    init = [
        # per-channel threshold: channel 0 (background) can never exceed 1e9,
        # so it never fires; channels 1..9 fire when d > 0.
        numpy_helper.from_array(
            np.array([1e9] + [0.0] * 9, np.float32).reshape(1, 10, 1, 1),
            "thr"),
        # pad fire (1,10,1,1) -> (1,10,30,30): begins all 0, ends pad h,w by 29
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 29, 29], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "f"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["input"], ["rows"],
                         axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["input"], ["cols"],
                         axes=[2], keepdims=1),
        # rows is (1,10,30,1); reduce its row axis (=2) -> (1,10,1,1)
        helper.make_node("ReduceSum", ["rows"], ["nr"],
                         axes=[2], keepdims=1),
        # cols is (1,10,1,30); reduce its col axis (=3) -> (1,10,1,1)
        helper.make_node("ReduceSum", ["cols"], ["nc"],
                         axes=[3], keepdims=1),
        helper.make_node("Mul", ["nr", "nc"], ["area"]),
        helper.make_node("ReduceSum", ["input"], ["cnt"],
                         axes=[2, 3], keepdims=1),
        helper.make_node("Sub", ["area", "cnt"], ["d"]),
        helper.make_node("Greater", ["d", "thr"], ["fireb"]),
        helper.make_node("Cast", ["fireb"], ["fire"], to=TensorProto.UINT8),
        helper.make_node("Pad", ["fire", "pads", "f"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t291_hole",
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


def verify_numpy():
    import json
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    bad = 0
    tot = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            tot += 1
            g = np.array(ex["input"])
            H, W = g.shape
            x = np.zeros((1, 10, 30, 30), np.float32)
            for r in range(H):
                for c in range(W):
                    x[0, g[r, c], r, c] = 1
            rows = x.max(axis=3, keepdims=True)   # (1,10,30,1)
            cols = x.max(axis=2, keepdims=True)   # (1,10,1,30)
            nr = rows.sum(axis=2, keepdims=True)  # (1,10,1,1)
            nc = cols.sum(axis=3, keepdims=True)  # (1,10,1,1)
            area = nr * nc
            cnt = x.sum(axis=(2, 3), keepdims=True)
            d = area - cnt
            thr = np.array([1e9] + [0.0] * 9,
                           np.float32).reshape(1, 10, 1, 1)
            fire = d > thr                        # (1,10,1,1) bool
            pred = np.zeros((1, 10, 30, 30), bool)
            pred[:, :, :1, :1] = fire
            exp = np.zeros((1, 10, 30, 30), bool)
            exp[0, ex["output"][0][0], 0, 0] = True
            if not np.array_equal(pred, exp):
                bad += 1
                if bad <= 5:
                    print("WRONG", split, "exp", ex["output"][0][0],
                          "fire", np.where(fire[0, :, 0, 0])[0])
    print(f"numpy sim: {tot - bad}/{tot} correct")
    return bad == 0


def main():
    assert verify_numpy(), "numpy simulation failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={(mem + params) if mem is not None else None} "
          f"points={points if points is not None else None}")
    if wrong != 0:
        print("FAILED exactness")
    return wrong, mem, params, points


if __name__ == "__main__":
    main()
