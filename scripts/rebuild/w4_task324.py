#!/usr/bin/env python3
"""Task 324 minimal rebuild: diagonal rays repaint striped backgrounds.

Rule (verified 266/266 in numpy): the grid has exactly 2 background colours
(the 2 most frequent -- they form a striped frame/grid) and 2 marker colours
(the remaining rare pixels, count<=2 each).  Each marker sits inside one
background colour.  From every marker, diagonal rays go out in all 4 directions;
every background cell crossed by a ray is recoloured to the marker colour
ASSOCIATED WITH THAT CELL'S OWN BACKGROUND (not the emitting marker).  Markers
keep their colour; off-diagonal cells unchanged.  A cell (r,c) lies on a
marker's diagonal iff some marker shares r-c or r+c, so the ray set = union of
both diagonals through every marker (one 59x59 both-diagonals conv kernel).

Association: exactly 2 markers m1<m2 and 2 backgrounds b1<b2; the pairing is
fully determined by one bit -- whether m1 sits in b1 or b2 -- found by comparing
the b1 vs b2 overlap of m1's 4-neighbourhood.

Graph (opset 12).  Everything runs in single-channel colour-id space (uint8 /
int) so no (1,10,30,30) float tensor is materialised; the only floats are two
single-channel convs.  Final Equal writes straight to the (free) output tensor.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task324.onnx"
TASK = 324


def build():
    cross = np.zeros((1, 1, 3, 3), np.float32)
    cross[0, 0, 0, 1] = cross[0, 0, 2, 1] = 1.0
    cross[0, 0, 1, 0] = cross[0, 0, 1, 2] = 1.0

    diagk = np.zeros((59, 59), np.float32)
    for kk in range(59):
        diagk[kk, kk] = 1.0
        diagk[kk, 58 - kk] = 1.0

    colors_row = np.arange(10, dtype=np.float32)[None, :]   # (1,10)

    init = [
        numpy_helper.from_array(np.array(3.0, np.float32), "c3"),
        numpy_helper.from_array(np.array(0.5, np.float32), "c05"),
        numpy_helper.from_array(np.array(9.5, np.float32), "c95"),
        numpy_helper.from_array(np.array(99.0, np.float32), "cbig"),
        numpy_helper.from_array(np.array(0.0, np.float32), "c0z"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(255, np.uint8), "neg1"),
        numpy_helper.from_array(np.array(0.0, np.float16), "h0"),
        numpy_helper.from_array(np.array(0.5, np.float16), "h05"),
        numpy_helper.from_array(cross.astype(np.float16), "crossw"),
        numpy_helper.from_array(diagk[None, None].astype(np.float16), "diagw"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "colorsw"),
        numpy_helper.from_array(colors_row, "colors_row"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "chanidx"),
    ]

    nodes = [
        # per-channel counts -> marker / background channel masks
        helper.make_node("ReduceSum", ["input"], ["cnt"], axes=[2, 3], keepdims=0),
        helper.make_node("Less", ["cnt", "c3"], ["lt3"]),
        helper.make_node("Greater", ["cnt", "c05"], ["gt0"]),
        helper.make_node("And", ["lt3", "gt0"], ["markb"]),
        helper.make_node("Greater", ["cnt", "c95"], ["bgb"]),

        # colour id (single channel) via 1x1 conv with weights [0..9]
        # (input is one-hot, so this returns the colour value at each cell).
        # Colour 0 never appears in a real cell, so present = cid > 0.
        helper.make_node("Conv", ["input", "colorsw"], ["cidf"]),  # (1,1,30,30) fp16
        helper.make_node("Cast", ["cidf"], ["cidu"], to=TensorProto.UINT8),
        helper.make_node("Greater", ["cidu", "u0"], ["present"]),

        # marker colours m1<m2, bg colours b1<b2 (scalars)
        helper.make_node("Where", ["markb", "colors_row", "cbig"], ["mc"]),
        helper.make_node("ReduceMin", ["mc"], ["m1"], keepdims=0),
        helper.make_node("Where", ["markb", "colors_row", "c0z"], ["mcz"]),
        helper.make_node("ReduceMax", ["mcz"], ["m2"], keepdims=0),
        helper.make_node("Where", ["bgb", "colors_row", "cbig"], ["bc"]),
        helper.make_node("ReduceMin", ["bc"], ["b1"], keepdims=0),
        helper.make_node("Where", ["bgb", "colors_row", "c0z"], ["bcz"]),
        helper.make_node("ReduceMax", ["bcz"], ["b2"], keepdims=0),

        # association bit: does m1 sit in b1?  (compare b1 vs b2 overlap of m1's
        # 4-neighbourhood).  sign field = +1 on b1 cells, -1 on b2 cells.
        helper.make_node("Cast", ["m1"], ["m1u"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["m2"], ["m2u"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["cidu", "m1u"], ["eqm1"]),
        helper.make_node("And", ["eqm1", "present"], ["m1pix"]),
        helper.make_node("Cast", ["m1pix"], ["m1pf"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["m1pf", "crossw"], ["m1nb"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),  # fp16
        helper.make_node("Cast", ["b1"], ["b1u"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["b2"], ["b2u"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["cidu", "b1u"], ["isb1cell"]),
        helper.make_node("Equal", ["cidu", "b2u"], ["isb2cell"]),
        helper.make_node("Where", ["isb1cell", "m1nb", "h0"], ["w1"]),  # fp16
        helper.make_node("Where", ["isb2cell", "m1nb", "h0"], ["w2"]),  # fp16
        helper.make_node("ReduceSum", ["w1"], ["ov1"], keepdims=0),
        helper.make_node("ReduceSum", ["w2"], ["ov2"], keepdims=0),
        helper.make_node("GreaterOrEqual", ["ov1", "ov2"], ["bit"]),

        # remap colours for b1, b2 (uint8 scalars)
        helper.make_node("Where", ["bit", "m1u", "m2u"], ["rb1"]),  # colour for b1
        helper.make_node("Where", ["bit", "m2u", "m1u"], ["rb2"]),  # colour for b2

        # marker-pixel mask (cid is m1 or m2) -> diagonal ray conv
        helper.make_node("Equal", ["cidu", "m2u"], ["eqm2"]),
        helper.make_node("Or", ["eqm1", "eqm2"], ["ismarkpix"]),
        helper.make_node("And", ["ismarkpix", "present"], ["mm"]),
        helper.make_node("Cast", ["mm"], ["mmf"], to=TensorProto.FLOAT16),
        helper.make_node("Conv", ["mmf", "diagw"], ["diag"],
                         kernel_shape=[59, 59], pads=[29, 29, 29, 29]),  # fp16
        helper.make_node("Greater", ["diag", "h05"], ["D"]),

        # recolour along diagonals: b1->rb1, b2->rb2, else keep cid
        helper.make_node("Where", ["isb1cell", "rb1", "cidu"], ["c_a"]),
        helper.make_node("Where", ["isb2cell", "rb2", "c_a"], ["cidR"]),
        helper.make_node("Where", ["D", "cidR", "cidu"], ["cidF"]),
        helper.make_node("Where", ["present", "cidF", "neg1"], ["cidM"]),
        helper.make_node("Equal", ["cidM", "chanidx"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t324_diag_rays",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
