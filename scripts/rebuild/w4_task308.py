#!/usr/bin/env python3
"""Task 308 minimal rebuild: overlay recentered 4-cell symmetric clusters.

Rule (verified 266/266 in numpy): the input has a background color (the most
common channel) plus several foreground colors, each forming a 4-cell
point-symmetric cluster (either a rectangle = bbox corners, or a diamond/cross
= bbox edge-midpoints). Each cluster is recentered to a common output center and
the clusters are overlaid (they never collide) onto an N x N grid filled with
the background color, where N = 2*R+1 and R = max over foreground colors of
half the larger bbox span. The N x N result is placed at the top-left corner.

Discriminator (cheap reductions): a cluster is a diamond iff it occupies >=3
distinct rows OR >=3 distinct columns; otherwise it is a rectangle.

Graph (opset 12) builds a 7x7 figure (max N=7) and zero-pads to 30x30:
  cnt      = ReduceSum(input, axes=[2,3])                  (1,10,1,1)
  bg_i     = ArgMax(cnt, axis=1)                           (1,1,1,1)
  bg_ch    = Equal(colid, bg_i)                            (1,10,1,1) bool
  rowpres  = ReduceMax(input,3) > 0                        (1,10,30,1) bool
  colpres  = ReduceMax(input,2) > 0                        (1,10,1,30) bool
  rmin/rmax/cmin/cmax via Where(pres, IDX, BIG/-1) + Reduce (1,10,1,1)
  rr=(rmax-rmin)/2 ; rc=(cmax-cmin)/2                      (1,10,1,1)
  nrows=ReduceSum(rowpres,2) ; ncols=ReduceSum(colpres,3)  (1,10,1,1)
  fg = (cnt>0) & not bg_ch                                 (1,10,1,1) bool
  R  = ReduceMax over channels of (fg ? max(rr,rc) : 0)    (1,1,1,1)
  diamond = (nrows>=3) | (ncols>=3)                        (1,10,1,1) bool
  dy=ROW7-R ; dx=COL7-R ; adr=|dy| ; adc=|dx|
  rectm = (adr==rr)&(adc==rc) ; diam=((adr==rr)&(dx==0))|((adc==rc)&(dy==0))
  chanmask = (diamond ? diam : rectm) & fg                 (1,10,7,7) bool
  anymask  = ReduceMax(chanmask, axis=1)                   (1,1,7,7)  bool
  inside   = (adr<=R) & (adc<=R)                           (1,1,7,7)  bool
  bgfill   = bg_ch & inside & not anymask                  (1,10,7,7) bool
  out7     = chanmask | bgfill                             (1,10,7,7) bool
  output   = Pad(out7, [..,23,23]) -> (1,10,30,30) bool (output tensor FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task308.onnx"
TASK = 308

FT = TensorProto.FLOAT


def c_f(name, arr):
    return numpy_helper.from_array(np.asarray(arr, np.float32), name)


def c_h(name, arr):
    return numpy_helper.from_array(np.asarray(arr, np.float16), name)


def c_i(name, arr):
    return numpy_helper.from_array(np.asarray(arr, np.int64), name)


def build():
    init = [
        c_f("ZERO", 0.0),          # fp32, used only against fp32 rowmax/colmax/cnt
        c_h("HALF", 0.5),
        c_h("BIG", 99.0),
        c_h("NEG", -1.0),
        c_h("ZH", 0.0),            # fp16 zero for geometry comparisons
        c_f("TWO5", 2.5),          # >=3 distinct rows/cols threshold (count > 2.5)
        c_i("colid", np.arange(10).reshape(1, 10, 1, 1)),
        c_h("ROW30", np.arange(30).reshape(1, 1, 30, 1)),
        c_h("COL30", np.arange(30).reshape(1, 1, 1, 30)),
        c_h("ROW7", np.arange(7).reshape(1, 1, 7, 1)),
        c_h("COL7", np.arange(7).reshape(1, 1, 1, 7)),
        c_i("pads_to_30", [0, 0, 0, 0, 0, 0, 23, 23]),
    ]

    nodes = [
        # background channel
        helper.make_node("ReduceSum", ["input"], ["cnt"], axes=[2, 3], keepdims=1),
        helper.make_node("ArgMax", ["cnt"], ["bg_i"], axis=1, keepdims=1),
        helper.make_node("Equal", ["colid", "bg_i"], ["bg_ch"]),
        # row / col presence
        helper.make_node("ReduceMax", ["input"], ["rowmax"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["input"], ["colmax"], axes=[2], keepdims=1),
        helper.make_node("Greater", ["rowmax", "ZERO"], ["rowpres"]),
        helper.make_node("Greater", ["colmax", "ZERO"], ["colpres"]),
        # bbox extents
        helper.make_node("Where", ["rowpres", "ROW30", "BIG"], ["r_for_min"]),
        helper.make_node("ReduceMin", ["r_for_min"], ["rmin"], axes=[2], keepdims=1),
        helper.make_node("Where", ["rowpres", "ROW30", "NEG"], ["r_for_max"]),
        helper.make_node("ReduceMax", ["r_for_max"], ["rmax"], axes=[2], keepdims=1),
        helper.make_node("Where", ["colpres", "COL30", "BIG"], ["c_for_min"]),
        helper.make_node("ReduceMin", ["c_for_min"], ["cmin"], axes=[3], keepdims=1),
        helper.make_node("Where", ["colpres", "COL30", "NEG"], ["c_for_max"]),
        helper.make_node("ReduceMax", ["c_for_max"], ["cmax"], axes=[3], keepdims=1),
        helper.make_node("Sub", ["rmax", "rmin"], ["rh"]),
        helper.make_node("Sub", ["cmax", "cmin"], ["cw"]),
        helper.make_node("Mul", ["rh", "HALF"], ["rr"]),
        helper.make_node("Mul", ["cw", "HALF"], ["rc"]),
        # distinct-row / distinct-col counts
        helper.make_node("ReduceSum", ["rowmax"], ["nrows"], axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["colmax"], ["ncols"], axes=[3], keepdims=1),
        # foreground channels
        helper.make_node("Greater", ["cnt", "ZERO"], ["present"]),
        helper.make_node("Not", ["bg_ch"], ["not_bg"]),
        helper.make_node("And", ["present", "not_bg"], ["fg"]),
        # output radius R
        helper.make_node("Max", ["rr", "rc"], ["extent"]),
        helper.make_node("Where", ["fg", "extent", "ZH"], ["ext_fg"]),
        helper.make_node("ReduceMax", ["ext_fg"], ["R"], axes=[1], keepdims=1),
        # diamond vs rectangle
        helper.make_node("Greater", ["nrows", "TWO5"], ["rows3"]),
        helper.make_node("Greater", ["ncols", "TWO5"], ["cols3"]),
        helper.make_node("Or", ["rows3", "cols3"], ["diamond"]),
        # offset coordinates on 7x7
        helper.make_node("Sub", ["ROW7", "R"], ["dy"]),
        helper.make_node("Sub", ["COL7", "R"], ["dx"]),
        helper.make_node("Abs", ["dy"], ["adr"]),
        helper.make_node("Abs", ["dx"], ["adc"]),
        # rectangle mask: |dy|==rr & |dx|==rc
        helper.make_node("Equal", ["adr", "rr"], ["adr_eq"]),
        helper.make_node("Equal", ["adc", "rc"], ["adc_eq"]),
        helper.make_node("And", ["adr_eq", "adc_eq"], ["rectm"]),
        # diamond mask: (|dy|==rr & dx==0) | (|dx|==rc & dy==0)
        helper.make_node("Equal", ["dx", "ZH"], ["dx0"]),
        helper.make_node("Equal", ["dy", "ZH"], ["dy0"]),
        helper.make_node("And", ["adr_eq", "dx0"], ["d_vert"]),
        helper.make_node("And", ["adc_eq", "dy0"], ["d_horz"]),
        helper.make_node("Or", ["d_vert", "d_horz"], ["diam"]),
        # per-channel figure mask: fg & ((diamond & diam) | (~diamond & rectm))
        # fold fg into the per-channel selectors (kept at (1,10,1,1)) to save a 7x7 tensor
        helper.make_node("Not", ["diamond"], ["not_diamond"]),
        helper.make_node("And", ["diamond", "fg"], ["dfg"]),
        helper.make_node("And", ["not_diamond", "fg"], ["rfg"]),
        helper.make_node("And", ["diam", "dfg"], ["pat_d"]),
        helper.make_node("And", ["rectm", "rfg"], ["pat_r"]),
        helper.make_node("Or", ["pat_d", "pat_r"], ["chanmask"]),
        # background fill inside the N x N region
        helper.make_node("Cast", ["chanmask"], ["chanmask_u8"], to=TensorProto.UINT8),
        helper.make_node("ReduceMax", ["chanmask_u8"], ["anymask_u8"], axes=[1], keepdims=1),
        helper.make_node("Cast", ["anymask_u8"], ["anymask"], to=TensorProto.BOOL),
        helper.make_node("LessOrEqual", ["adr", "R"], ["row_in"]),
        helper.make_node("LessOrEqual", ["adc", "R"], ["col_in"]),
        helper.make_node("And", ["row_in", "col_in"], ["inside"]),
        helper.make_node("Not", ["anymask"], ["nomark"]),
        helper.make_node("And", ["inside", "nomark"], ["fill_pos"]),
        helper.make_node("And", ["bg_ch", "fill_pos"], ["bgfill"]),
        helper.make_node("Or", ["chanmask", "bgfill"], ["out7"]),
        helper.make_node("Cast", ["out7"], ["out7_u8"], to=TensorProto.UINT8),
        # place at top-left of 30x30
        helper.make_node("Pad", ["out7_u8", "pads_to_30"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t308_overlay_clusters",
        [helper.make_tensor_value_info("input", FT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])],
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
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points,4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
