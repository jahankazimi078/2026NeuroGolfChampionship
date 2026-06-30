#!/usr/bin/env python3
"""Task 142 minimal rebuild: mirror-tile 3x3 -> 6x6.

Rule (verified 266/266 in numpy on train+test+arc-gen): every input is 3x3 and
every output is 6x6 formed by mirror-tiling:
    [[ X        , fliplr(X) ],
     [ flipud(X), rot180(X) ]]
Equivalently a pure spatial index gather of the input with
    row indices = [0,1,2,2,1,0]   col indices = [0,1,2,2,1,0]

Cost golf vs current GridSample+Pad (1521):
The expensive part of any solution is the spatial intermediate.  The current
model carries a (1,10,6,6) fp32 = 1440 B tensor.  We instead cast to BOOL early
and gather in bool (1 byte/elem), and let the final Pad-to-30x30 BE the graph
output (output tensor is FREE, harness thresholds >0 so bool is fine).

Graph (opset 12):
  s   = Slice(input, axes=[2,3], 0:3, 0:3)   (1,10,3,3) fp32   360 B
  b   = Cast(s -> uint8)                      (1,10,3,3) uint8   90 B
  gh  = Gather(b, ridx, axis=2)               (1,10,6,3) uint8  180 B
  gw  = Gather(gh, cidx, axis=3)              (1,10,6,6) uint8  360 B
  out = Pad(gw, pads=[..H/W..], 0)            (1,10,30,30) uint8   FREE
The input one-hot is exactly {0.0,1.0}, so Cast->uint8 is a clean 0/1 mask;
the harness thresholds output>0 so uint8 output is fine.  Pad has no bool
kernel in opset 12, so uint8 (also 1 byte) is used throughout.
mem = 360+90+180+360 = 990;  params = ridx(6)+cidx(6)
      + slice starts/ends/axes(2+2+2) + pads(8) + padval(1) = 27
cost = 1017  (beats 1521).
"""
import sys
import os
import json
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task142.onnx"
TASK = 142

RIDX = np.array([0, 1, 2, 2, 1, 0], np.int64)
CIDX = np.array([0, 1, 2, 2, 1, 0], np.int64)


def mirror(X):
    top = np.concatenate([X, X[:, ::-1]], axis=1)
    bot = np.concatenate([X[::-1], X[::-1, ::-1]], axis=1)
    return np.concatenate([top, bot], axis=0)


def verify_numpy():
    task = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    bad = 0
    tot = 0
    for split in ("train", "test", "arc-gen"):
        for ex in task[split]:
            X = np.array(ex["input"])
            O = np.array(ex["output"])
            tot += 1
            # rule = pure index gather
            pred = X[np.ix_(RIDX, CIDX)]
            assert np.array_equal(pred, mirror(X))
            if not np.array_equal(pred, O):
                bad += 1
    print(f"numpy rule: {tot - bad}/{tot} correct")
    return bad == 0


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0], np.int64), "st"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "en"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "ax"),
        numpy_helper.from_array(RIDX, "ridx"),
        numpy_helper.from_array(CIDX, "cidx"),
        # Pad amounts (begin then end) over 4 dims (N,C,H,W). Keep the 6x6 at
        # top-left: pad H by [0, 24], W by [0, 24].
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 24, 24], np.int64), "pads"),
        numpy_helper.from_array(np.array(0, np.uint8), "padval"),
    ]
    nodes = [
        helper.make_node("Slice", ["input", "st", "en", "ax"], ["s"]),
        helper.make_node("Cast", ["s"], ["b"], to=TensorProto.UINT8),
        helper.make_node("Gather", ["b", "ridx"], ["gh"], axis=2),
        helper.make_node("Gather", ["gh", "cidx"], ["gw"], axis=3),
        helper.make_node("Pad", ["gw", "pads", "padval"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(
        nodes, "t142_mirror_tile",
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


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    assert verify_numpy(), "numpy rule failed"
    build()
    sys.path.insert(0, f"{ROOT}/scripts")
    from golf_equiv import score_model
    wrong, mem, params, points = score_model(OUT, TASK)
    print(f"score_model: wrong={wrong} mem={mem} params={params} "
          f"cost={mem + params} points={points:.4f}")
    if wrong != 0 or (mem + params) >= 1521:
        print("FAILED guard; removing onnx")
        if os.path.exists(OUT):
            os.remove(OUT)
        sys.exit(1)


if __name__ == "__main__":
    main()
