#!/usr/bin/env python3
"""Task 328 minimal rebuild: corner-marker even-Chebyshev nearest-color paint.

Rule (verified 267/267 in numpy): input is an NxN grid (N in 6..18) with 2-4
markers, each at a DISTINCT corner (TL, TR, BL, BR), colored 1-9; all else 0.
Each in-grid cell takes the color of its strictly Manhattan-nearest marker (ties
-> 0) iff its Chebyshev distance to that marker is EVEN, else 0.  Pad cells are 0.

Because the corners are the 4 corners of a square, "strictly Manhattan-nearest"
reduces to half-plane tests on cell coordinates (no per-corner distance stack):
  TL beats TR  <=> 2c < N-1   ;  TL beats BL  <=> 2r < N-1
  TL beats BR  <=> r+c < N-1  ;  TR beats BL  <=> r < c   (BL beats TR: r>c)
A corner OWNS a cell iff it is present and strictly beats every present other
corner; equidistant ties leave both non-strict so the cell stays 0 (= tie->0).
Chebyshev distance to corner k = max of its two axial distances; even -> fill.

Graph (opset 12): coords / half-planes in fp16, color routing through a uint8
Where-chain (bool masks + a uint8 accumulator), bool output free.  Corner colors
extracted with two row reductions then four 1-D column reductions (no full-grid
mask products).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task328.onnx"
TASK = 328
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8


def build():
    color_k = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    ones10 = np.ones((1, 10, 1, 1), np.float32)
    R = np.arange(30, dtype=np.float16).reshape(1, 30, 1)
    C = np.arange(30, dtype=np.float16).reshape(1, 1, 30)

    init = [
        numpy_helper.from_array(color_k, "color_k"),
        numpy_helper.from_array(ones10, "ones10"),
        numpy_helper.from_array(R, "R"),
        numpy_helper.from_array(C, "C"),
        numpy_helper.from_array(np.array(1, np.float16), "one"),
        numpy_helper.from_array(np.array(2, np.float16), "two"),
        numpy_helper.from_array(np.array(0, np.float16), "zero"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(2, np.uint8), "u2"),
        numpy_helper.from_array(np.array(255, np.uint8), "u255"),
        numpy_helper.from_array(np.arange(30, dtype=np.uint8).reshape(1, 30, 1), "Ru"),
        numpy_helper.from_array(np.arange(30, dtype=np.uint8).reshape(1, 1, 30), "Cu"),
        numpy_helper.from_array(np.array([0], np.int64), "sl0"),
        numpy_helper.from_array(np.array([1], np.int64), "sl1"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = []

    def n(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    # color field + present mask (fp32 Conv) cast to fp16
    n("Conv", ["input", "color_k"], ["cidx4"])
    n("Conv", ["input", "ones10"], ["P4"])
    n("Cast", ["cidx4"], ["cidx16_4"], to=F16)              # (1,1,30,30) f16
    n("Squeeze", ["cidx16_4"], ["cidx"], axes=[0])          # (1,30,30) f16
    n("Cast", ["P4"], ["P16_4"], to=F16)
    n("Squeeze", ["P16_4"], ["P"], axes=[0])                # (1,30,30) f16 (>0 test)
    # N, n1
    n("ReduceSum", ["P4"], ["rowsum"], axes=[3], keepdims=0)        # (1,1,30) f32
    n("ReduceMax", ["rowsum"], ["N32"], axes=[1, 2], keepdims=0)    # ()
    n("Cast", ["N32"], ["N"], to=F16)
    n("Sub", ["N", "one"], ["n1"])

    n("Add", ["R", "C"], ["rc"])              # (1,30,30) f16
    n("Sub", ["n1", "R"], ["nr"])             # (1,30,1)
    n("Sub", ["n1", "C"], ["nc"])             # (1,1,30)

    # corner colors: row 0 by Slice; row n1 by masked row-sum; then split cols 0/n1
    n("Slice", ["cidx", "sl0", "sl1", "ax1"], ["row0"])        # (1,1,30) f16
    n("Equal", ["nr", "zero"], ["nr0"])       # (1,30,1) bool
    n("Cast", ["nr0"], ["nr0f"], to=F16)
    n("Mul", ["cidx", "nr0f"], ["rownp"])
    n("ReduceSum", ["rownp"], ["rown"], axes=[1], keepdims=1)   # (1,1,30)
    n("Equal", ["C", "zero"], ["c0"])         # (1,1,30) bool
    n("Equal", ["nc", "zero"], ["nc0"])       # (1,1,30) bool
    n("Cast", ["c0"], ["c0f"], to=F16)
    n("Cast", ["nc0"], ["nc0f"], to=F16)
    for nm, row, cm in [("TL", "row0", "c0f"), ("TR", "row0", "nc0f"),
                        ("BL", "rown", "c0f"), ("BR", "rown", "nc0f")]:
        n("Mul", [row, cm], [f"{nm}q"])                          # (1,1,30)
        n("ReduceSum", [f"{nm}q"], [f"{nm}c16"], axes=[1, 2], keepdims=1)  # (1,1,1) f16
        n("Cast", [f"{nm}c16"], [f"{nm}c"], to=U8)               # uint8 scalar color
        n("Greater", [f"{nm}c16", "zero"], [f"{nm}P"])           # present bool
        n("Not", [f"{nm}P"], [f"{nm}A"])

    # half-plane boundaries
    n("Add", ["R", "R"], ["row2"])
    n("Add", ["C", "C"], ["col2"])
    n("Less", ["col2", "n1"], ["left"])
    n("Greater", ["col2", "n1"], ["right"])
    n("Less", ["row2", "n1"], ["topm"])
    n("Greater", ["row2", "n1"], ["botm"])
    n("Less", ["rc", "n1"], ["dtl"])
    n("Greater", ["rc", "n1"], ["dbr"])
    n("Less", ["R", "C"], ["rltc"])
    n("Greater", ["R", "C"], ["rgtc"])

    def owns(self_, beats):
        cur = self_
        for i, (oa, sw) in enumerate(beats):
            n("Or", [oa, sw], [f"{self_}_o{i}"])
            n("And", [cur, f"{self_}_o{i}"], [f"{self_}_a{i}"])
            cur = f"{self_}_a{i}"
        return cur

    oTL = owns("TLP", [("TRA", "left"), ("BLA", "topm"), ("BRA", "dtl")])
    oTR = owns("TRP", [("TLA", "right"), ("BRA", "topm"), ("BLA", "rltc")])
    oBL = owns("BLP", [("BRA", "left"), ("TLA", "botm"), ("TRA", "rgtc")])
    oBR = owns("BRP", [("BLA", "right"), ("TRA", "botm"), ("TLA", "dbr")])

    # cheb-even in uint8 (values 0..29 fit).  nr/nc reuse the fp16 subtractions.
    n("Cast", ["nr"], ["nru"], to=U8)          # (1,30,1) uint8
    n("Cast", ["nc"], ["ncu"], to=U8)          # (1,1,30) uint8

    def cheb_even(ar, ac, tag):
        n("Max", [ar, ac], [f"ch{tag}"])                # uint8 (1,30,30)
        n("Mod", [f"ch{tag}", "u2"], [f"chm{tag}"], fmod=1)
        n("Equal", [f"chm{tag}", "u0"], [f"e{tag}"])
        return f"e{tag}"

    eTL = cheb_even("Ru", "Cu", "TL")
    eTR = cheb_even("Ru", "ncu", "TR")
    eBL = cheb_even("nru", "Cu", "BL")
    eBR = cheb_even("nru", "ncu", "BR")

    # uint8 paint via Where-chain: paint = colork where (owned & even)
    acc = "u0"
    for tag, own, ev, col in [("TL", oTL, eTL, "TLc"), ("TR", oTR, eTR, "TRc"),
                              ("BL", oBL, eBL, "BLc"), ("BR", oBR, eBR, "BRc")]:
        n("And", [own, ev], [f"{tag}oe"])                       # bool (1,30,30)
        n("Where", [f"{tag}oe", col, acc], [f"acc{tag}"])       # uint8 (1,30,30)
        acc = f"acc{tag}"
    # pad gate: outside grid -> 255 (matches no channel); inside keep color
    n("Greater", ["P", "zero"], ["inside"])                     # P>0 -> bool
    n("Where", ["inside", acc, "u255"], ["paint"])              # uint8 (1,30,30)
    n("Unsqueeze", ["paint"], ["paintU"], axes=[0])             # (1,1,30,30)
    n("Equal", ["paintU", "rng"], ["output"])                  # (1,10,30,30) bool

    graph = helper.make_graph(
        nodes, "t328_corner_cheb",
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
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} "
          f"points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
