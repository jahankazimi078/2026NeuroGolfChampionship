#!/usr/bin/env python3
"""Task 340 minimal rebuild: interior cells migrate to the matching border.

Rule (verified 266/266 in numpy on train+test+arc-gen):
The grid has a 1-cell border frame with four distinct colors (top/bottom/left/
right). Each interior non-background cell whose color equals one of the four
border colors moves to that border, landing one cell inside it (top->row 1,
bottom->row H-2, left->col 1, right->col W-2) keeping its orthogonal coordinate;
cells matching no border color vanish. Border colors are always distinct across
all examples, so each interior cell matches at most one border. The border frame
is preserved unchanged.

Construction (position-independent; any grid size placed top-left):
  pres = ReduceSum(input,C); cf = ReduceSum(input*[0..9],C)  (color label/cell)
  edge masks via present shifts:
    botmask   = pres > shift_up(pres)         bottom border row per column
    rightmask = pres > shift_left(pres)       right  border col per row
    topcol = cf[row0] ; leftcol = cf[col0]    (Slice, no reduction)
    botcol/rightcol = sum_H/W (cf*edgemask)
  interior = pres & ~border
  match_e = interior & (cf == edgecol_e); has-match per col/row -> place color
  at row1 / above-bottom / col1 / left-of-right.
  Lgrid = cf*border + relocations ; Lab = Where(pres, Lgrid, 11)
  output = Equal(Lab,[0..9])  one-hot bool (FREE output)

Dtypes: spatial fields are uint8 (1 byte). The 4 channel/spatial reductions that
uint8 ORT cannot do are wrapped in int32 casts; their (1,1,30,30) operands are
the only multi-byte intermediates. Total cost << current 49142.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task340.onnx"
TASK = 340
U8 = TensorProto.UINT8
I32 = TensorProto.INT32
BOOL = TensorProto.BOOL


def c_u8(v, name):
    return numpy_helper.from_array(np.asarray(v, np.uint8), name)


def build():
    init = [
        numpy_helper.from_array(
            np.ones((1, 10, 1, 1), np.float32), "wones"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "wcidx"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
        c_u8(11, "c11"),
        c_u8(0, "c0"),
        numpy_helper.from_array(np.array([0], np.int64), "s0"),
        numpy_helper.from_array(np.array([1], np.int64), "s1"),
        numpy_helper.from_array(np.array([30], np.int64), "s30"),
        numpy_helper.from_array(np.array([2], np.int64), "axH"),
        numpy_helper.from_array(np.array([3], np.int64), "axW"),
        numpy_helper.from_array(np.array([2], np.int64), "red2"),
        numpy_helper.from_array(np.array([3], np.int64), "red3"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 1, 0], np.int64), "padH"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 0, 1], np.int64), "padW"),
        c_u8((np.arange(30).reshape(1, 1, 30, 1) == 0), "row0sel"),
        c_u8((np.arange(30).reshape(1, 1, 1, 30) == 0), "col0sel"),
        c_u8((np.arange(30).reshape(1, 1, 30, 1) == 1), "row1sel"),
        c_u8((np.arange(30).reshape(1, 1, 1, 30) == 1), "col1sel"),
    ]
    n = []
    A = n.append

    # pres,cf from float input via channel reductions (input free), -> uint8
    A(helper.make_node("Conv", ["input", "wones"], ["presf"]))
    A(helper.make_node("Cast", ["presf"], ["pres"], to=U8))
    A(helper.make_node("Conv", ["input", "wcidx"], ["cff"]))
    A(helper.make_node("Cast", ["cff"], ["cf"], to=U8))

    # shift_up(pres) = pres[r+1]
    A(helper.make_node("Slice", ["pres", "s1", "s30", "axH"], ["pres_h1"]))
    A(helper.make_node("Pad", ["pres_h1", "padH", "c0"], ["pres_up"]))
    A(helper.make_node("Greater", ["pres", "pres_up"], ["botb"]))
    A(helper.make_node("Cast", ["botb"], ["botmask"], to=U8))
    # shift_left(pres) = pres[:, c+1]
    A(helper.make_node("Slice", ["pres", "s1", "s30", "axW"], ["pres_w1"]))
    A(helper.make_node("Pad", ["pres_w1", "padW", "c0"], ["pres_lf"]))
    A(helper.make_node("Greater", ["pres", "pres_lf"], ["rgtb"]))
    A(helper.make_node("Cast", ["rgtb"], ["rightmask"], to=U8))
    # top/left masks
    A(helper.make_node("Mul", ["pres", "row0sel"], ["topmask"]))
    A(helper.make_node("Mul", ["pres", "col0sel"], ["leftmask"]))
    # border = max(...)
    A(helper.make_node("Max", ["topmask", "botmask", "leftmask", "rightmask"],
                       ["border"]))
    # interior = pres & ~border -> pres > border
    A(helper.make_node("Greater", ["pres", "border"], ["intb"]))
    A(helper.make_node("Cast", ["intb"], ["interior"], to=U8))

    # edge colors
    # topcol = cf[:, :, 0:1, :]  (1,1,1,30)
    A(helper.make_node("Slice", ["cf", "s0", "s1", "axH"], ["topcol"]))
    # leftcol = cf[:, :, :, 0:1] (1,1,30,1)
    A(helper.make_node("Slice", ["cf", "s0", "s1", "axW"], ["leftcol"]))
    # botcol = sum_H(cf*botmask) ; rightcol = sum_W(cf*rightmask) -- int32 reductions
    # bottom border has exactly one cell per column -> ReduceMax recovers its color
    A(helper.make_node("Mul", ["cf", "botmask"], ["cf_bot"]))
    A(helper.make_node("ReduceMax", ["cf_bot", "red2"], ["botcol"], keepdims=1))
    A(helper.make_node("Mul", ["cf", "rightmask"], ["cf_rg"]))
    A(helper.make_node("ReduceMax", ["cf_rg", "red3"], ["rightcol"],
                       keepdims=1))

    # matches: (cf==edgecol) & interior
    for nm, col, ax, hasn in [
        ("top", "topcol", 2, "coltop"),
        ("bot", "botcol", 2, "colbot"),
        ("lf", "leftcol", 3, "rowleft"),
        ("rg", "rightcol", 3, "rowright"),
    ]:
        A(helper.make_node("Equal", ["cf", col], [f"eq_{nm}"]))
        A(helper.make_node("Cast", [f"eq_{nm}"], [f"eqi_{nm}"], to=U8))
        A(helper.make_node("Mul", [f"eqi_{nm}", "interior"], [f"m_{nm}"]))
        # has-match per col/row via uint8 ReduceMax (opset 20)
        A(helper.make_node("ReduceMax", [f"m_{nm}", f"red{ax}"], [hasn],
                           keepdims=1))

    # destination masks: above = shift_up(botmask); leftof = shift_left(rightmask)
    A(helper.make_node("Slice", ["botmask", "s1", "s30", "axH"], ["bot_h1"]))
    A(helper.make_node("Pad", ["bot_h1", "padH", "c0"], ["above"]))
    A(helper.make_node("Slice", ["rightmask", "s1", "s30", "axW"], ["rg_w1"]))
    A(helper.make_node("Pad", ["rg_w1", "padW", "c0"], ["leftof"]))

    # relocations = color * has-match * destmask
    A(helper.make_node("Mul", ["topcol", "coltop"], ["tc"]))
    A(helper.make_node("Mul", ["tc", "row1sel"], ["rtop"]))
    A(helper.make_node("Mul", ["botcol", "colbot"], ["bc"]))
    A(helper.make_node("Mul", ["bc", "above"], ["rbot"]))
    A(helper.make_node("Mul", ["leftcol", "rowleft"], ["lc"]))
    A(helper.make_node("Mul", ["lc", "col1sel"], ["rleft"]))
    A(helper.make_node("Mul", ["rightcol", "rowright"], ["rc"]))
    A(helper.make_node("Mul", ["rc", "leftof"], ["rright"]))

    # bordercol = cf*border ; Lgrid = bordercol + relocations
    A(helper.make_node("Mul", ["cf", "border"], ["bordercol"]))
    A(helper.make_node("Add", ["bordercol", "rtop"], ["L1"]))
    A(helper.make_node("Add", ["L1", "rbot"], ["L2"]))
    A(helper.make_node("Add", ["L2", "rleft"], ["L3"]))
    A(helper.make_node("Add", ["L3", "rright"], ["Lgrid"]))
    # Lab = Where(pres>0, Lgrid, 11)
    A(helper.make_node("Cast", ["pres"], ["presb"], to=BOOL))
    A(helper.make_node("Where", ["presb", "Lgrid", "c11"], ["Lab"]))
    A(helper.make_node("Equal", ["Lab", "rng"], ["output"]))

    graph = helper.make_graph(
        n, "t340_border_migrate",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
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
