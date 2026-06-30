#!/usr/bin/env python3
"""Task 110 minimal rebuild: restore a holed doubly-periodic pattern.

Rule (verified 266/266 in numpy): the input is a doubly-periodic colour pattern
(colours 1-9, never 0) with some cells masked to 0 ("holes"). The output restores
the full pattern. For a candidate period the reconstruction R takes, per lattice
class, the unique observed colour = max of labels over that class (holes are 0).
A candidate is VALID iff R agrees with every observed (non-hole) cell AND R has no
0 left (fully filled), checked over the real 29x29 grid. Every valid candidate
reconstructs the SAME correct grid, so answer = max over candidates of R masked to
0 when invalid. Candidates: square period p in {2,4,5,6,7,8,9} (class i%p,j%p)
plus row-only p in {2,4,5,6,7,8,9} (class i%p,j) for patterns whose horizontal
period spans the full width (non-square cases like (7,29) and (9,18)).

Graph (opset 12, ir_version 8): labels via Conv (one-hot . [0..9]; holes->0); all
intermediates uint8/bool, all reconstructions built directly at 29x29 via mod-index
Gather (no 30x30 R, no extra crop). Validity collapses to one scalar reduction per
candidate. Output: Pad 29x29 final to 30x30 with sentinel 255, Equal with [0..9]
-> (1,10,30,30) bool (output tensor is FREE; pad row/col fire no channel).
"""
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference, checker

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task110.onnx"
TASK = 110
PS = [2, 4, 5, 6, 7, 8, 9]
N = 30   # padded working side
G = 29   # real grid side (all examples are 29x29)


def build():
    init, nodes = [], []

    def ai(arr, name):
        init.append(numpy_helper.from_array(arr, name))
        return name

    ai(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "wcol")
    ai(np.array(0, np.uint8), "u0")

    # labels (1,1,30,30) f32 via Conv ; holes -> 0
    nodes.append(helper.make_node("Conv", ["input", "wcol"], ["lab_f"]))
    nodes.append(helper.make_node("Cast", ["lab_f"], ["L"], to=TensorProto.UINT8))
    # squeeze to (30,30)
    nodes.append(helper.make_node("Squeeze", ["L"], ["L30"], axes=[0, 1]))
    # crop to real 29x29
    ai(np.array([0, 0], np.int64), "s0")
    ai(np.array([G, G], np.int64), "sG")
    ai(np.array([0, 1], np.int64), "ax01")
    nodes.append(helper.make_node("Slice", ["L30", "s0", "sG", "ax01"], ["L29"]))
    nodes.append(helper.make_node("Greater", ["L29", "u0"], ["NZ"]))   # bool 29
    nodes.append(helper.make_node("Not", ["NZ"], ["notNZ"]))

    cand_outs = []

    def add_candidate(p, square):
        tag = (f"sq{p}" if square else f"row{p}")
        nb = (G + p - 1) // p
        padded = nb * p
        # pad L29 with zeros so rows (and cols if square) divisible by p
        if square:
            pads = np.array([0, 0, padded - G, padded - G], np.int64)
        else:
            pads = np.array([0, 0, padded - G, 0], np.int64)
        ai(pads, f"pd_{tag}")
        nodes.append(helper.make_node("Pad", ["L29", f"pd_{tag}", "u0"],
                                      [f"Lp_{tag}"], mode="constant"))
        # row index map for 29 outputs
        ri = np.array([i % p for i in range(G)], np.int64)
        ai(ri, f"ri_{tag}")
        if square:
            shp = np.array([nb, p, nb, p], np.int64)
            ai(shp, f"sh_{tag}")
            nodes.append(helper.make_node("Reshape", [f"Lp_{tag}", f"sh_{tag}"],
                                          [f"bk_{tag}"]))
            nodes.append(helper.make_node("ReduceMax", [f"bk_{tag}"],
                                          [f"rp_{tag}"], axes=[0, 2],
                                          keepdims=0))            # (p,p)
            ci = np.array([j % p for j in range(G)], np.int64)
            ai(ci, f"ci_{tag}")
            nodes.append(helper.make_node("Gather", [f"rp_{tag}", f"ri_{tag}"],
                                          [f"Rr_{tag}"], axis=0))  # (29,p)
            nodes.append(helper.make_node("Gather", [f"Rr_{tag}", f"ci_{tag}"],
                                          [f"R_{tag}"], axis=1))   # (29,29)
        else:
            shp = np.array([nb, p, G], np.int64)
            ai(shp, f"sh_{tag}")
            nodes.append(helper.make_node("Reshape", [f"Lp_{tag}", f"sh_{tag}"],
                                          [f"bk_{tag}"]))
            nodes.append(helper.make_node("ReduceMax", [f"bk_{tag}"],
                                          [f"rp_{tag}"], axes=[0],
                                          keepdims=0))             # (p,29)
            nodes.append(helper.make_node("Gather", [f"rp_{tag}", f"ri_{tag}"],
                                          [f"R_{tag}"], axis=0))   # (29,29)
        R = f"R_{tag}"
        # agreement: at every observed cell R==L29  ->  (R==L29 OR hole) all true
        nodes.append(helper.make_node("Equal", [R, "L29"], [f"eq_{tag}"]))
        nodes.append(helper.make_node("Or", [f"eq_{tag}", "notNZ"],
                                      [f"ok_{tag}"]))             # bool 29
        nodes.append(helper.make_node("Cast", [f"ok_{tag}"], [f"ou_{tag}"],
                                      to=TensorProto.UINT8))
        nodes.append(helper.make_node("ReduceMin", [f"ou_{tag}"], [f"ag_{tag}"],
                                      keepdims=0))                 # scalar u8 0/1
        # fully filled: min(R) over grid > 0  (empty class -> 0)
        nodes.append(helper.make_node("ReduceMin", [R], [f"mn_{tag}"],
                                      keepdims=0))                 # scalar u8
        # valid = ag * mn  (mn is 0 if any hole left, else >=1 ; ag in {0,1})
        nodes.append(helper.make_node("Min", [f"ag_{tag}", f"mn_{tag}"],
                                      [f"vm_{tag}"]))              # scalar u8
        nodes.append(helper.make_node("Cast", [f"vm_{tag}"], [f"vb_{tag}"],
                                      to=TensorProto.BOOL))
        nodes.append(helper.make_node("Where", [f"vb_{tag}", R, "u0"],
                                      [f"M_{tag}"]))               # (29,29)
        cand_outs.append(f"M_{tag}")

    # squares {5..9} cover every true square period <=9 by divisibility
    # (2|8, 3|6&9, 4|8); row-only {5..9} cover non-square (full-width) cases.
    SQ = [5, 6, 7, 8, 9]
    ROW = [5, 6, 7, 8, 9]
    for p in SQ:
        add_candidate(p, True)
    for p in ROW:
        add_candidate(p, False)

    nodes.append(helper.make_node("Max", cand_outs, ["fin29"]))   # (29,29)
    # pad to 30x30 with sentinel 255 so pad row/col fire no channel
    ai(np.array([0, 0, 1, 1], np.int64), "pb")
    ai(np.array(255, np.uint8), "u255")
    nodes.append(helper.make_node("Pad", ["fin29", "pb", "u255"], ["fin30"],
                                  mode="constant"))
    ai(np.array([1, 1, 30, 30], np.int64), "sh4")
    nodes.append(helper.make_node("Reshape", ["fin30", "sh4"], ["fin4"]))
    ai(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng")
    nodes.append(helper.make_node("Equal", ["fin4", "rng"], ["output"]))

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                        [1, 10, 30, 30])
    out = helper.make_tensor_value_info("output", TensorProto.BOOL,
                                        [1, 10, 30, 30])
    g = helper.make_graph(nodes, "task110", [inp], [out], init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 12)])
    m.ir_version = 8
    m = shape_inference.infer_shapes(m)
    checker.check_model(m)
    onnx.save(m, OUT)
    print("saved", OUT, "nodes", len(nodes))


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    build()
