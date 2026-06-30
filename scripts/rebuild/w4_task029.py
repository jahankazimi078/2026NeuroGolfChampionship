#!/usr/bin/env python3
"""Task 029 minimal rebuild: extract interior of the hollow-rectangle frame.

Rule (verified 266/266 in numpy): exactly one color c in 1..9 forms a COMPLETE
hollow rectangle border (its bbox is h>=3,w>=3, its cell count == perimeter
2h+2w-4, every cell of the top/bottom rows and left/right cols of the bbox is c,
and the interior of the bbox has no c). The output is the (h-2) x (w-2) interior
of that frame, repositioned to the top-left corner of the grid.

Graph (opset 12). Detection is purely count-profile based (uniquely identifies
the frame, 0 ambiguity over all 266 examples). The interior is repositioned via
two MatMuls with data-derived one-hot shift matrices (Srow, Scol) that ALSO bake
in the interior-size mask (rows >= ih and cols >= iw map to zero), so the pad
region of the cropped output stays 0.

Memory golf: the heavy (10,30,30) tensors (X, T, sh) are fp16; detection works
on small (1,10,30) / (9,30) reductions so the (9,30,30) per-color stack is never
materialised. Output is bool (free).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task029.onnx"
TASK = 29
H = W = 30
F16 = TensorProto.FLOAT16


def c16(v, name):
    return numpy_helper.from_array(np.array(v, np.float16), name)


def build():
    coord = np.arange(H, dtype=np.float32)
    init = [
        numpy_helper.from_array(np.array([1, 9, 30], np.int64), "shp_1_9_30"),
        numpy_helper.from_array(np.array([9, 30], np.int64), "shp_9_30"),
        numpy_helper.from_array(np.array([1], np.int64), "one_i"),
        numpy_helper.from_array(np.array([10], np.int64), "ten_i"),
        numpy_helper.from_array(np.array([1], np.int64), "ax1"),
        c16(coord.reshape(1, H), "coordrow"),   # (1,30) f16
        c16(np.float16(99.0), "BIG"),
        c16(np.float16(-1.0), "NEG"),
        c16(np.float16(0.0), "Z"),
        c16(np.float16(1.0), "ONE"),
        c16(np.float16(2.0), "TWO"),
        c16(np.float16(3.0), "THREE"),
        numpy_helper.from_array(np.array([9, 1], np.int64), "shp_91"),
        numpy_helper.from_array(np.array([1, 10, 30, 30], np.int64), "shp4"),
        c16(0.0, "Z16"),
        c16(1.0, "ONE16"),
        numpy_helper.from_array(np.array([10, 30, 30], np.int64), "shp3"),
        c16(coord.reshape(1, H), "Krow16"),
        c16(coord.reshape(1, W), "Kcol16"),
        c16(coord.reshape(H, 1), "coordcol16"),
    ]

    n = []
    A = n.append

    # ---- detection (fp32, small tensors) ----
    # rc_all[1,10,30] = sum over W ; cc_all[1,10,30] = sum over H
    A(helper.make_node("Cast", ["input"], ["Xin"], to=F16))     # (1,10,30,30) f16
    A(helper.make_node("ReduceSum", ["Xin"], ["rc_all"], axes=[3], keepdims=0))  # (1,10,30) f16
    A(helper.make_node("ReduceSum", ["Xin"], ["cc_all"], axes=[2], keepdims=0))  # (1,10,30) f16
    A(helper.make_node("Slice", ["rc_all", "one_i", "ten_i", "ax1"], ["rcc"]))  # (1,9,30)
    A(helper.make_node("Slice", ["cc_all", "one_i", "ten_i", "ax1"], ["ccc"]))  # (1,9,30)
    A(helper.make_node("Reshape", ["rcc", "shp_9_30"], ["rc"]))  # (9,30)
    A(helper.make_node("Reshape", ["ccc", "shp_9_30"], ["cc"]))  # (9,30)
    A(helper.make_node("ReduceSum", ["rc"], ["cnt0"], axes=[1], keepdims=1))  # (9,1) total cells

    A(helper.make_node("Greater", ["rc", "Z"], ["rowhas"]))
    A(helper.make_node("Greater", ["cc", "Z"], ["colhas"]))
    A(helper.make_node("Where", ["rowhas", "coordrow", "BIG"], ["rmin"]))
    A(helper.make_node("Where", ["rowhas", "coordrow", "NEG"], ["rmax"]))
    A(helper.make_node("Where", ["colhas", "coordrow", "BIG"], ["cmin"]))
    A(helper.make_node("Where", ["colhas", "coordrow", "NEG"], ["cmax"]))
    A(helper.make_node("ReduceMin", ["rmin"], ["y0"], axes=[1], keepdims=1))  # (9,1)
    A(helper.make_node("ReduceMax", ["rmax"], ["y1"], axes=[1], keepdims=1))
    A(helper.make_node("ReduceMin", ["cmin"], ["x0"], axes=[1], keepdims=1))
    A(helper.make_node("ReduceMax", ["cmax"], ["x1"], axes=[1], keepdims=1))
    A(helper.make_node("Sub", ["y1", "y0"], ["hm1"]))
    A(helper.make_node("Add", ["hm1", "ONE"], ["h"]))
    A(helper.make_node("Sub", ["x1", "x0"], ["wm1"]))
    A(helper.make_node("Add", ["wm1", "ONE"], ["w"]))
    A(helper.make_node("Add", ["h", "w"], ["hw"]))
    A(helper.make_node("Add", ["hw", "hw"], ["hw2"]))
    A(helper.make_node("Sub", ["hw2", "TWO"], ["pt"]))
    A(helper.make_node("Sub", ["pt", "TWO"], ["per"]))   # (9,1)

    # row profile
    A(helper.make_node("Equal", ["coordrow", "y0"], ["isy0"]))
    A(helper.make_node("Equal", ["coordrow", "y1"], ["isy1"]))
    A(helper.make_node("Or", ["isy0", "isy1"], ["isedge_r"]))
    A(helper.make_node("GreaterOrEqual", ["coordrow", "y0"], ["ger"]))
    A(helper.make_node("LessOrEqual", ["coordrow", "y1"], ["ler"]))
    A(helper.make_node("And", ["ger", "ler"], ["inr"]))
    A(helper.make_node("Where", ["inr", "TWO", "Z"], ["mid_r"]))
    A(helper.make_node("Where", ["isedge_r", "w", "mid_r"], ["exprow"]))
    A(helper.make_node("Equal", ["coordrow", "x0"], ["isx0"]))
    A(helper.make_node("Equal", ["coordrow", "x1"], ["isx1"]))
    A(helper.make_node("Or", ["isx0", "isx1"], ["isedge_c"]))
    A(helper.make_node("GreaterOrEqual", ["coordrow", "x0"], ["gec"]))
    A(helper.make_node("LessOrEqual", ["coordrow", "x1"], ["lec"]))
    A(helper.make_node("And", ["gec", "lec"], ["inc"]))
    A(helper.make_node("Where", ["inc", "TWO", "Z"], ["mid_c"]))
    A(helper.make_node("Where", ["isedge_c", "h", "mid_c"], ["expcol"]))

    A(helper.make_node("Sub", ["rc", "exprow"], ["dr"]))
    A(helper.make_node("Abs", ["dr"], ["adr"]))
    A(helper.make_node("ReduceSum", ["adr"], ["sdr"], axes=[1], keepdims=1))
    A(helper.make_node("Sub", ["cc", "expcol"], ["dc"]))
    A(helper.make_node("Abs", ["dc"], ["adc"]))
    A(helper.make_node("ReduceSum", ["adc"], ["sdc"], axes=[1], keepdims=1))
    A(helper.make_node("Equal", ["sdr", "Z"], ["rowok"]))
    A(helper.make_node("Equal", ["sdc", "Z"], ["colok"]))
    A(helper.make_node("GreaterOrEqual", ["h", "THREE"], ["hok"]))
    A(helper.make_node("GreaterOrEqual", ["w", "THREE"], ["wok"]))
    A(helper.make_node("Equal", ["cnt0", "per"], ["cntok"]))
    A(helper.make_node("And", ["rowok", "colok"], ["s1"]))
    A(helper.make_node("And", ["hok", "wok"], ["s2"]))
    A(helper.make_node("And", ["s1", "s2"], ["s3"]))
    A(helper.make_node("And", ["s3", "cntok"], ["scoreb"]))   # (9,1) bool
    A(helper.make_node("Cast", ["scoreb"], ["score"], to=F16))

    A(helper.make_node("Add", ["y0", "ONE"], ["ryv"]))
    A(helper.make_node("Add", ["x0", "ONE"], ["cxv"]))
    A(helper.make_node("Sub", ["h", "TWO"], ["ihv"]))
    A(helper.make_node("Sub", ["w", "TWO"], ["iwv"]))
    A(helper.make_node("Mul", ["score", "ryv"], ["m_ry"]))
    A(helper.make_node("Mul", ["score", "cxv"], ["m_cx"]))
    A(helper.make_node("Mul", ["score", "ihv"], ["m_ih"]))
    A(helper.make_node("Mul", ["score", "iwv"], ["m_iw"]))
    A(helper.make_node("ReduceSum", ["m_ry"], ["ry"], axes=[0, 1], keepdims=1))  # (1,1)
    A(helper.make_node("ReduceSum", ["m_cx"], ["cx"], axes=[0, 1], keepdims=1))
    A(helper.make_node("ReduceSum", ["m_ih"], ["ih"], axes=[0, 1], keepdims=1))
    A(helper.make_node("ReduceSum", ["m_iw"], ["iw"], axes=[0, 1], keepdims=1))

    # ---- build shift matrices in fp16, masked to interior size ----
    # ry,cx,ih,iw already fp16 (1,1). Use Equal for the one-hot and AND the
    # interior-size mask (all bool), then Cast to fp16 once.
    # Srow[r,k]=1 iff k==r+ry AND r<ih
    A(helper.make_node("Add", ["coordcol16", "ry"], ["rpry"]))     # (30,1) = r+ry
    A(helper.make_node("Equal", ["Krow16", "rpry"], ["eqrow"]))    # (30,30) bool
    A(helper.make_node("Less", ["coordcol16", "ih"], ["rmaskb"]))  # (30,1) r<ih bool
    A(helper.make_node("And", ["eqrow", "rmaskb"], ["srowb"]))     # (30,30) bool
    A(helper.make_node("Cast", ["srowb"], ["Srow"], to=F16))       # (30,30) f16
    # Scol[m,l]=1 iff m==l+cx AND l<iw
    A(helper.make_node("Add", ["Kcol16", "cx"], ["lpcx"]))         # (1,30) l+cx
    A(helper.make_node("Equal", ["coordcol16", "lpcx"], ["eqcol"]))  # (30,30) bool
    A(helper.make_node("Less", ["Kcol16", "iw"], ["cmaskb"]))      # (1,30) l<iw bool
    A(helper.make_node("And", ["eqcol", "cmaskb"], ["scolb"]))     # (30,30) bool
    A(helper.make_node("Cast", ["scolb"], ["Scol"], to=F16))       # (30,30) f16

    # ---- shift in fp16, 4D throughout (matmul broadcasts batch dims) ----
    A(helper.make_node("MatMul", ["Srow", "Xin"], ["T"]))       # (1,10,30,30) f16
    A(helper.make_node("MatMul", ["T", "Scol"], ["sh"]))        # (1,10,30,30) f16
    A(helper.make_node("Greater", ["sh", "Z16"], ["output"]))   # bool FREE output

    graph = helper.make_graph(
        n, "t029_frame_interior",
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
