#!/usr/bin/env python3
"""Task 382 minimal rebuild: edge-line of 8s smeared perpendicularly with
cumulative one-cell shifts at every 2-marker (family=shift).

Rule (verified 266/266 in numpy over train+test+arc-gen):
  The input has a line of 8s on one grid edge (top/bottom/left/right) and a set
  of 2-markers on a *perpendicular* edge.  The 8-line (the "pattern") is smeared
  across the whole grid perpendicular to its edge.  At every line that contains a
  2-marker the pattern is shifted by one cell *away from the marker edge*; the
  shift is cumulative and inclusive at the marker line, and accumulates starting
  from the 8-edge moving inward.  The 2-markers are kept; every other in-grid
  cell becomes background (0); the pad region stays empty.

  Two orientation families, selected by whether the 8-line is horizontal (one
  row -> smear vertically, shift along columns) or vertical (one col -> smear
  horizontally, shift along rows).  For each family:
    pat   = the 8-line (max of the 8-plane along the edge axis)
    fb/fr = whether the 8-edge is the bottom/right edge (8-line index > 0;
            top/left edges sit at index 0 thanks to top-left padding)
    cs    = cumulative marker count from the 8-edge (forward CumSum, or
            total-cs+has to reverse it when accumulating from the far edge)
    sign  = +1 if markers are on the low edge (col0 / row0), else -1
    S     = sign * cs                              (per-line integer shift)
    out[a,b] = pat[b - S[a]]                        (pattern sheared by S)
  Shear = MatMul of a per-line shift one-hot E (line x 9 shift values -4..4)
  with a *constant* sheared-pattern bank PS[k,b]=pat[b-k] (gather of zero-padded
  pat with a constant index grid) -> no per-cell int index tensor.

Output: a uint8 "code" grid (8=smeared-8, 2=marker, 0=in-grid bg, 255=outside),
then Equal against the channel vector [0..9] -> bool (1,10,30,30).  Channel 0
fires only on in-grid background; 255 outside matches nothing so the pad region
is empty.

Golfing notes (memory = sum of intermediate numel*itemsize; input/output FREE):
  * No full (1,1,30,30) fp32 plane of channel 8 or of presence is built.  Every
    per-line quantity comes from two tiny per-axis reductions of the whole input
    (1,10,1,30) and (1,10,30,1).  The grid is always a solid top-left rectangle,
    so inside = rowHasAny & colHasAny.  The only full fp32 plane kept is the
    channel-2 slice, needed to place the preserved 2-markers.
  * Pattern shear is done in fp16 (the only float (30,30) tensors: oh, ov, smear).
  * The code grid and all masks are uint8/bool (1 byte).  Output tensor is FREE.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task382.onnx"
TASK = 382

SHIFTS = np.arange(-4, 5, dtype=np.int64)   # 9 possible per-line shifts
PAD = 4                                      # left pad so pat[b-k] -> patP[b-k+4]
F16 = TensorProto.FLOAT16


def build():
    cidx = (np.arange(30)[None, :] - SHIFTS[:, None] + PAD).astype(np.int64)  # (9,30)
    ridx = (np.arange(30)[:, None] - SHIFTS[None, :] + PAD).astype(np.int64)  # (30,9)
    init = [
        numpy_helper.from_array(np.array([8], np.int64), "i8"),
        numpy_helper.from_array(np.array([9], np.int64), "i9"),
        numpy_helper.from_array(np.array([2], np.int64), "i2"),
        numpy_helper.from_array(np.array([3], np.int64), "i3"),
        numpy_helper.from_array(np.array([0], np.int64), "i0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.arange(30, dtype=np.float32), "ar30"),     # (30,)
        numpy_helper.from_array(SHIFTS.astype(np.float32), "shifts"),         # (9,)
        numpy_helper.from_array(SHIFTS.astype(np.float32).reshape(9, 1), "shiftc"),  # (9,1)
        numpy_helper.from_array(np.array([PAD, PAD], np.int64), "padlr"),
        numpy_helper.from_array(cidx, "cidx"),                                # (9,30)
        numpy_helper.from_array(ridx, "ridxk"),                               # (30,9)
        numpy_helper.from_array(np.array(0.0, np.float32), "f0"),
        numpy_helper.from_array(np.array(0.0, np.float16), "h0"),
        numpy_helper.from_array(np.array(1.0, np.float32), "fp1"),
        numpy_helper.from_array(np.array(-1.0, np.float32), "fm1"),
        numpy_helper.from_array(np.array(8, np.uint8), "u8v"),
        numpy_helper.from_array(np.array(2, np.uint8), "u2v"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0v"),
        numpy_helper.from_array(np.array(255, np.uint8), "uout"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "chan"),
        numpy_helper.from_array(np.array([30, 1], np.int64), "shpc"),
        numpy_helper.from_array(np.array([30], np.int64), "shp1d"),
        numpy_helper.from_array(np.array([1, 1, 30, 30], np.int64), "shp4d"),
    ]

    nodes = []

    def N(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    # ---- two tiny per-axis reductions of the whole input ----
    # rmaxR[ch, c] = does column c contain color ch  (max over rows)
    N("ReduceMax", ["input"], ["rmaxR"], axes=[2], keepdims=1)  # (1,10,1,30) f32
    N("ReduceMax", ["input"], ["rmaxC"], axes=[3], keepdims=1)  # (1,10,30,1) f32

    # 8-line patterns and presence-along-edge (slice channel 8 -> tiny)
    N("Slice", ["rmaxR", "i8", "i9", "i1"], ["pat_h4"])         # (1,1,1,30): col has 8
    N("Reshape", ["pat_h4", "shp1d"], ["pat_hf"])               # (30,)  = hascol8
    N("Cast", ["pat_hf"], ["pat_h"], to=F16)
    N("Slice", ["rmaxC", "i8", "i9", "i1"], ["pat_v4"])         # (1,1,30,1): row has 8
    N("Reshape", ["pat_v4", "shp1d"], ["pat_vf"])               # (30,)  = hasrow8
    N("Cast", ["pat_vf"], ["pat_v"], to=F16)
    # marker presence per line (slice channel 2 -> tiny)
    N("Slice", ["rmaxR", "i2", "i3", "i1"], ["hasc2_4"])        # (1,1,1,30): col has 2
    N("Reshape", ["hasc2_4", "shp1d"], ["hascol2"])             # (30,)
    N("Slice", ["rmaxC", "i2", "i3", "i1"], ["hasr2_4"])        # (1,1,30,1): row has 2
    N("Reshape", ["hasr2_4", "shp1d"], ["hasrow2"])             # (30,)

    # inside-grid mask: rectangle = rowHasAny & colHasAny
    N("ReduceMax", ["rmaxC"], ["rowany4"], axes=[1], keepdims=1)  # (1,1,30,1)
    N("ReduceMax", ["rmaxR"], ["colany4"], axes=[1], keepdims=1)  # (1,1,1,30)
    N("Greater", ["rowany4", "f0"], ["rowin"])                    # (1,1,30,1) bool
    N("Greater", ["colany4", "f0"], ["colin"])                    # (1,1,1,30) bool
    N("And", ["rowin", "colin"], ["inside4"])                     # (1,1,30,30) bool

    # ---- horizontal family ----
    # ridx = sum(arange * hasrow8); fb = ridx > 0 (8-edge is bottom)
    N("Mul", ["ar30", "pat_vf"], ["ridx_v"])
    N("ReduceSum", ["ridx_v"], ["ridx"], keepdims=0)
    N("Greater", ["ridx", "f0"], ["fb"])
    N("CumSum", ["hasrow2", "i0"], ["csd_h"])
    N("ReduceSum", ["hasrow2"], ["tot_h"], keepdims=0)
    N("Sub", ["tot_h", "csd_h"], ["tmp_h"])
    N("Add", ["tmp_h", "hasrow2"], ["csu_h"])
    N("Where", ["fb", "csu_h", "csd_h"], ["cs_h"])
    # sign_h: 2 on left col (col0)?  left2 = hascol2[0]
    N("Slice", ["hascol2", "i0", "i1", "i0"], ["left2"])       # (1,)
    N("Greater", ["left2", "f0"], ["onleft"])
    N("Where", ["onleft", "fp1", "fm1"], ["sgn_h"])
    N("Mul", ["sgn_h", "cs_h"], ["S_h"])                       # (30,) f32
    N("Reshape", ["S_h", "shpc"], ["S_h_c"])                   # (30,1)
    N("Equal", ["S_h_c", "shifts"], ["Eh_b"])                  # (30,9) bool
    N("Cast", ["Eh_b"], ["Eh"], to=F16)                       # (30,9) f16
    N("Pad", ["pat_h", "padlr"], ["patP_h"])                  # (38,) f16
    N("Gather", ["patP_h", "cidx"], ["PS_h"], axis=0)         # (9,30) f16

    # ---- vertical family ----
    N("Mul", ["ar30", "pat_hf"], ["cidx_vv"])
    N("ReduceSum", ["cidx_vv"], ["cidxv"], keepdims=0)
    N("Greater", ["cidxv", "f0"], ["fr"])
    N("CumSum", ["hascol2", "i0"], ["csd_v"])
    N("ReduceSum", ["hascol2"], ["tot_v"], keepdims=0)
    N("Sub", ["tot_v", "csd_v"], ["tmp_v"])
    N("Add", ["tmp_v", "hascol2"], ["csu_v"])
    N("Where", ["fr", "csu_v", "csd_v"], ["cs_v"])
    # sign_v: 2 on top row (row0)?  top2 = hasrow2[0]
    N("Slice", ["hasrow2", "i0", "i1", "i0"], ["top2"])        # (1,)
    N("Greater", ["top2", "f0"], ["ontop"])
    N("Where", ["ontop", "fp1", "fm1"], ["sgn_v"])
    N("Mul", ["sgn_v", "cs_v"], ["S_v"])                       # (30,) f32
    N("Equal", ["shiftc", "S_v"], ["Ev_b"])                    # (9,1) vs (30,) -> (9,30)
    N("Cast", ["Ev_b"], ["Ev"], to=F16)                       # (9,30) f16
    N("Pad", ["pat_v", "padlr"], ["patP_v"])
    N("Gather", ["patP_v", "ridxk"], ["PS_v"], axis=0)        # (30,9): PS_v[r,k]=pat_v[r-k]

    # ---- gate: select the shear operands, then ONE MatMul ----
    # both families are (30,9) @ (9,30): horiz = Eh@PS_h, vert = PS_v@Ev.
    N("ReduceSum", ["pat_vf"], ["nrows8"], keepdims=0)
    N("ReduceSum", ["pat_hf"], ["ncols8"], keepdims=0)
    N("Less", ["nrows8", "ncols8"], ["horiz"])
    N("Where", ["horiz", "Eh", "PS_v"], ["selA"])             # (30,9) f16
    N("Where", ["horiz", "PS_h", "Ev"], ["selB"])             # (9,30) f16
    N("MatMul", ["selA", "selB"], ["smear"])                  # (30,30) f16
    N("Greater", ["smear", "h0"], ["smearb2"])                # (30,30) bool
    N("Reshape", ["smearb2", "shp4d"], ["smearb"])            # (1,1,30,30) bool
    # 2-markers are collinear on one edge, so out2 = outer(rowHas2, colHas2)
    N("Greater", ["hasr2_4", "f0"], ["row2b"])                # (1,1,30,1) bool
    N("Greater", ["hasc2_4", "f0"], ["col2b"])                # (1,1,1,30) bool
    N("And", ["row2b", "col2b"], ["out2"])                    # (1,1,30,30) bool
    # code (uint8): inside -> {8 smeared, 2 marker, 0 bg}; outside -> 255.
    # The outer Where on `inside` lets the smeared pattern bleed harmlessly into
    # the pad region (it is overwritten by 255), so no smear/inside AND is needed.
    N("Where", ["out2", "u2v", "u0v"], ["inner2"])            # 2 marker / 0 bg
    N("Where", ["smearb", "u8v", "inner2"], ["inner"])        # 8 smeared
    N("Where", ["inside4", "inner", "uout"], ["code"])        # 255 outside
    N("Equal", ["code", "chan"], ["output"])                  # (1,10,30,30) bool

    graph = helper.make_graph(
        nodes, "t382_shift",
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
