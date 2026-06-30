#!/usr/bin/env python3
"""Task 224 minimal rebuild: draw a hollow rectangle border inside the 4 fives.

Rule (verified 266/266 in numpy): every grid has exactly four 5-markers (at the
extreme top, bottom, left and right) and exactly one other nonzero color (the
"shape" color sc in {1,2,3,4,6,7,8,9}). Let top/bot = min/max marker row and
left/rgt = min/max marker col. Draw a hollow rectangle border (ring) in color sc
on the cell band one step inside each marker:
    r0 = top+1, r1 = bot-1, c0 = left+1, c1 = rgt-1.
The ring is the boundary of the filled rectangle [r0..r1] x [c0..c1]. The original
shape and the 5-markers are kept (the ring never overlaps a 5; where it overlaps
the shape the color already equals sc, so nothing conflicts).

All tensors are static. The band/ring are built purely from CumSum on tiny
(1,1,30,1)/(1,1,1,30) vectors (no Conv on the spatial plane for the ring):
  band: a row r is strictly between the first and last 5-row iff some 5-row lies
  before it (exclusive CumSum > 0) AND after it (reverse exclusive CumSum > 0)
  -> rin (1,1,30,1), cin (1,1,1,30).
  edges: a band cell is an extreme (r0/r1, c0/c1) iff no band cell lies before it
  OR none after it (exclusive CumSum of the band < 1) -> redge / cedge.
  ring = (rin AND cedge) OR (redge AND cin)  (broadcast outer products).

Colour decoding uses a +1-shifted value grid so the zero-padding (no channel set,
value 0) decodes to no channel and needs no separate "present" plane:
  vg  = Conv(input, [1,2,...,10])  -> in-grid bg = 1, colour c = c+1, pad = 0.
  sc1 = sum_k w[k]*present_vec[k], w=[0,2,3,4,5,0,7,8,9,10] -> only sc survives = sc+1.
  M   = where(ring, sc1, vg)  (uint8).
  output = Equal(M, [1,2,...,10]) -> (1,10,30,30) bool (output tensor is FREE);
  channel k fires where M == k+1, pad cells (M==0) match nothing.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task224.onnx"
TASK = 224


def build():
    # +1-shifted value grid: bg(ch0)->1, colour c -> c+1, pad -> 0
    w_val = (np.arange(10, dtype=np.float32) + 1.0).reshape(1, 10, 1, 1)
    # shape-colour (shifted) weights: zero channels 0 and 5, w[k]=k+1 elsewhere
    w_sc = np.array([0, 2, 3, 4, 5, 0, 7, 8, 9, 10],
                    np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(w_val, "wval"),
        numpy_helper.from_array(w_sc, "wsc"),
        numpy_helper.from_array(np.array(6, np.uint8), "six"),
        numpy_helper.from_array(np.array(2, np.int64), "axR"),
        numpy_helper.from_array(np.array(3, np.int64), "axC"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
        numpy_helper.from_array(
            (np.arange(10, dtype=np.uint8) + 1).reshape(1, 10, 1, 1), "rng"),
    ]
    nodes = [
        # +1-shifted value grid (colour id per cell)
        helper.make_node("Conv", ["input", "wval"], ["vg"]),
        helper.make_node("Cast", ["vg"], ["vgu"], to=TensorProto.UINT8),
        # shape colour (shifted) scalar from the per-channel presence vector
        helper.make_node("ReduceMax", ["input"], ["pvec"],
                         axes=[2, 3], keepdims=1),            # (1,10,1,1)
        helper.make_node("Mul", ["pvec", "wsc"], ["scw"]),
        helper.make_node("ReduceSum", ["scw"], ["scv"],
                         axes=[1], keepdims=1),               # (1,1,1,1) = sc+1
        helper.make_node("Cast", ["scv"], ["scvu"], to=TensorProto.UINT8),
        # 5-markers = shifted value 6; project onto rows/cols
        helper.make_node("Equal", ["vgu", "six"], ["is5b"]),
        helper.make_node("Cast", ["is5b"], ["is5"], to=TensorProto.UINT8),
        helper.make_node("ReduceMax", ["is5"], ["r5u"], axes=[3], keepdims=1),
        helper.make_node("Cast", ["r5u"], ["r5"], to=TensorProto.FLOAT),
        helper.make_node("ReduceMax", ["is5"], ["c5u"], axes=[2], keepdims=1),
        helper.make_node("Cast", ["c5u"], ["c5"], to=TensorProto.FLOAT),
        # row band [top+1 .. bot-1]
        helper.make_node("CumSum", ["r5", "axR"], ["rpre"], exclusive=1),
        helper.make_node("CumSum", ["r5", "axR"], ["rrev"], exclusive=1, reverse=1),
        helper.make_node("Greater", ["rpre", "zero"], ["rpreb"]),
        helper.make_node("Greater", ["rrev", "zero"], ["rrevb"]),
        helper.make_node("And", ["rpreb", "rrevb"], ["rin"]),
        helper.make_node("Cast", ["rin"], ["rinf"], to=TensorProto.FLOAT),
        # row edges (the two extreme band rows r0, r1)
        helper.make_node("CumSum", ["rinf", "axR"], ["rinpre"], exclusive=1),
        helper.make_node("CumSum", ["rinf", "axR"], ["rinrev"], exclusive=1, reverse=1),
        helper.make_node("Less", ["rinpre", "half"], ["rinpreb"]),
        helper.make_node("Less", ["rinrev", "half"], ["rinrevb"]),
        helper.make_node("Or", ["rinpreb", "rinrevb"], ["rext"]),
        helper.make_node("And", ["rin", "rext"], ["redge"]),
        # col band [left+1 .. rgt-1]
        helper.make_node("CumSum", ["c5", "axC"], ["cpre"], exclusive=1),
        helper.make_node("CumSum", ["c5", "axC"], ["crev"], exclusive=1, reverse=1),
        helper.make_node("Greater", ["cpre", "zero"], ["cpreb"]),
        helper.make_node("Greater", ["crev", "zero"], ["crevb"]),
        helper.make_node("And", ["cpreb", "crevb"], ["cin"]),
        helper.make_node("Cast", ["cin"], ["cinf"], to=TensorProto.FLOAT),
        # col edges (the two extreme band cols c0, c1)
        helper.make_node("CumSum", ["cinf", "axC"], ["cinpre"], exclusive=1),
        helper.make_node("CumSum", ["cinf", "axC"], ["cinrev"], exclusive=1, reverse=1),
        helper.make_node("Less", ["cinpre", "half"], ["cinpreb"]),
        helper.make_node("Less", ["cinrev", "half"], ["cinrevb"]),
        helper.make_node("Or", ["cinpreb", "cinrevb"], ["cext"]),
        helper.make_node("And", ["cin", "cext"], ["cedge"]),
        # ring = (rin AND cedge) OR (redge AND cin)  (broadcast to (1,1,30,30))
        helper.make_node("And", ["rin", "cedge"], ["side_v"]),
        helper.make_node("And", ["redge", "cin"], ["side_h"]),
        helper.make_node("Or", ["side_v", "side_h"], ["ring"]),
        # colour-id map (uint8): ring -> sc+1 else value grid
        helper.make_node("Where", ["ring", "scvu", "vgu"], ["M"]),
        # one-hot -> (1,10,30,30) bool output (FREE); channel k fires where M==k+1
        helper.make_node("Equal", ["M", "rng"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "t224_hollow_rect",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={cost} points={points}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
