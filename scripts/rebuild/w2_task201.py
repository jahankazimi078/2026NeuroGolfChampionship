#!/usr/bin/env python
"""Task 201 minimal ONNX rebuild (crop/frame-fill).

Result: wrong=0 (266/266 exact), mem=30646 params=769 cost=31415 (pts 14.645),
beating the current model cost 79310 (pts 13.72): gain +0.93.

Rule (verified exact 266/266 in numpy, see sim below):
  Input is 13x13. Four color-4 corner cells define a frame (bbox rf0..rf1 x
  cf0..cf1). The frame's left side-bar color lc = idx[rf0+1,cf0], right side-bar
  color rc = idx[rf0+1,cf1]. Outside the frame sit two free "scribbles", one of
  color lc and one of color rc, placed side by side.

  Output is an (H x W) grid (H = frame height, W = frame width):
    - border = the frame: corners=4, left column=lc, right column=rc, top/bottom
      rows empty between corners;
    - interior ((H-2) x (W-2)) split into a left half and right half each of
      width half=(W-2)/2: the lc-scribble's bbox patch is pasted top-left into
      the left half, the rc-scribble's bbox patch top-left into the right half;
    - BOTH patches are horizontally mirrored iff the lc-scribble lies physically
      to the right of the rc-scribble (swapped arrangement). Detected by
      comparing the scribbles' bbox column centres.

  Everything is built as a fixed-shape 13x13 colour map, then compared against
  channel range 0..9 to a (10,13,13) one-hot and padded to (1,10,30,30) bool.
  Cells outside the H x W grid get sentinel 99 so no channel fires there.

Graph: opset 12, ir_version 8. Index arithmetic in int32, masks bool, final
output bool. All intermediates live in 13x13 (169 elems) to keep memory tiny.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w2/task201.onnx"
TASK = 201
S = 13
N = 30


def _c(arr, name):
    return numpy_helper.from_array(np.asarray(arr), name)


def build():
    iota = np.arange(S, dtype=np.int32)
    # color-extraction conv weight [0..9] over 10 input channels (1x1)
    cw = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        _c(np.array([0, 0, 0, 0], np.int64), "sl_st"),       # slice start
        _c(np.array([1, 1, S, S], np.int64), "sl_en"),       # slice end -> 13x13
        _c(cw, "cw"),                                        # conv weight
        _c(iota.reshape(1, S), "iota_r"),                   # (1,13) row vec
        _c(iota.reshape(S, 1), "iota_c"),                   # (13,1) col vec
        _c(np.array(9999, np.int32), "BIG"),
        _c(np.array(-1, np.int32), "NEG1"),
        _c(np.array(1, np.int32), "ONE"),
        _c(np.array(2, np.int32), "TWO"),
        _c(np.array(0, np.int32), "ZERO"),
        _c(np.array(4, np.int32), "FOUR"),
        _c(np.array(99, np.int32), "SENT"),
        _c(np.array([0, 0, 0, 0, 0, 0, N - S, N - S], np.int64), "pads"),
        _c(np.arange(10, dtype=np.int32).reshape(1, 10, 1, 1), "rng10"),
    ]

    nodes = []

    def nd(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    # ---- idx plane: Conv full input -> (1,1,30,30) f32, slice to 13x13 -----
    nd("Conv", ["input", "cw"], ["idx30"])                 # (1,1,30,30) f32
    nd("Slice", ["idx30", "sl_st", "sl_en"], ["idxf"])     # (1,1,13,13) f32
    nd("Reshape", ["idxf", "shp13"], ["idx32f"])           # (13,13) f32
    init.append(_c(np.array([S, S], np.int64), "shp13"))
    nd("Cast", ["idx32f"], ["idx"], to=TensorProto.INT32)  # (13,13) int32

    # ---- frame bbox via color-4 presence -----------------------------------
    nd("Equal", ["idx", "FOUR"], ["p4"])                    # bool (13,13)
    nd("Cast", ["p4"], ["p4i"], to=TensorProto.INT32)
    nd("ReduceMax", ["p4i"], ["rp4"], axes=[1], keepdims=0)  # (13,) rows w/4
    nd("ReduceMax", ["p4i"], ["cp4"], axes=[0], keepdims=0)  # (13,) cols w/4

    # first/last index helpers operate on 1-D int masks (value 1 = present)
    def first(maskname, out, big="BIG"):
        nd("Cast", [maskname], [maskname + "_b"], to=TensorProto.BOOL)
        nd("Where", [maskname + "_b", "iota1", big], [out + "_w"])
        nd("ReduceMin", [out + "_w"], [out], axes=[0], keepdims=0)

    def last(maskname, out):
        nd("Where", [maskname + "_b", "iota1", "NEG1"], [out + "_w"])
        nd("ReduceMax", [out + "_w"], [out], axes=[0], keepdims=0)

    init.append(_c(iota, "iota1"))   # (13,) int32

    first("rp4", "rf0")
    last("rp4", "rf1")
    first("cp4", "cf0")
    last("cp4", "cf1")
    # H = rf1-rf0+1 ; W = cf1-cf0+1 ; half=(W-2)/2
    nd("Sub", ["rf1", "rf0"], ["Hm1"])         # H-1
    nd("Sub", ["cf1", "cf0"], ["Wm1"])         # W-1
    nd("Sub", ["Wm1", "ONE"], ["Wm2"])         # W-2
    nd("Div", ["Wm2", "TWO"], ["half"])        # (W-2)/2

    # ---- bar colours: lc = idx[rf0+1, cf0], rc = idx[rf0+1, cf1] ------------
    nd("Add", ["rf0", "ONE"], ["rf0p1"])
    # build gatherND index [[rf0+1,cf0],[rf0+1,cf1]] shape (2,2)
    nd("Unsqueeze", ["rf0p1"], ["rf0p1u"], axes=[0])   # (1,)
    nd("Unsqueeze", ["cf0"], ["cf0u"], axes=[0])
    nd("Unsqueeze", ["cf1"], ["cf1u"], axes=[0])
    nd("Concat", ["rf0p1u", "cf0u"], ["gL"], axis=0)    # (2,)
    nd("Concat", ["rf0p1u", "cf1u"], ["gR"], axis=0)    # (2,)
    nd("Unsqueeze", ["gL"], ["gLu"], axes=[0])          # (1,2)
    nd("Unsqueeze", ["gR"], ["gRu"], axes=[0])
    nd("Concat", ["gLu", "gRu"], ["gIdx32"], axis=0)    # (2,2)
    nd("Cast", ["gIdx32"], ["gIdx"], to=TensorProto.INT64)
    nd("GatherND", ["idx", "gIdx"], ["bars"])           # (2,) [lc,rc]
    nd("Gather", ["bars", "i0"], ["lc"])                # scalar
    nd("Gather", ["bars", "i1"], ["rc"])
    init.append(_c(np.array(0, np.int64), "i0"))
    init.append(_c(np.array(1, np.int64), "i1"))

    # ---- scribble plane: zero out side-bars & all 4s -----------------------
    # rowselC = (row>=rf0)&(row<=rf1) over axis-0 -> (13,1)
    # colsel  = (col==cf0)|(col==cf1) over axis-1 -> (1,13)
    nd("GreaterOrEqual", ["iota_c", "rf0"], ["ge0c"])   # (13,1)
    nd("LessOrEqual", ["iota_c", "rf1"], ["le1c"])
    nd("And", ["ge0c", "le1c"], ["rowselC"])            # (13,1)
    nd("Equal", ["iota_r", "cf0"], ["isc0"])            # (1,13)
    nd("Equal", ["iota_r", "cf1"], ["isc1"])
    nd("Or", ["isc0", "isc1"], ["colsel"])              # (1,13)
    nd("And", ["rowselC", "colsel"], ["barmask"])       # (13,13)
    nd("Or", ["barmask", "p4"], ["kill"])               # zero these
    nd("Where", ["kill", "ZERO", "idx"], ["scr"])       # (13,13) int32

    # ---- scribble bboxes ---------------------------------------------------
    nd("Equal", ["scr", "lc"], ["lmask"])               # bool (13,13)
    nd("Equal", ["scr", "rc"], ["rmask"])
    nd("Cast", ["lmask"], ["lmi"], to=TensorProto.INT32)
    nd("Cast", ["rmask"], ["rmi"], to=TensorProto.INT32)
    nd("ReduceMax", ["lmi"], ["lrow"], axes=[1], keepdims=0)
    nd("ReduceMax", ["lmi"], ["lcol"], axes=[0], keepdims=0)
    nd("ReduceMax", ["rmi"], ["rrow"], axes=[1], keepdims=0)
    nd("ReduceMax", ["rmi"], ["rcol"], axes=[0], keepdims=0)
    first("lrow", "lr0")
    first("lcol", "lc0")
    last("lcol", "lc1")
    first("rrow", "rr0")
    first("rcol", "rc0")
    last("rcol", "rc1")

    # swapped = (lc0+lc1) > (rc0+rc1)
    nd("Add", ["lc0", "lc1"], ["lcsum"])
    nd("Add", ["rc0", "rc1"], ["rcsum"])
    nd("Greater", ["lcsum", "rcsum"], ["swap"])         # scalar bool
    # sgn = -1 if swap else 1 ; lbase = lc1 if swap else lc0 ; rbase=rc1 if swap else rc0
    nd("Where", ["swap", "NEG1", "ONE"], ["sgn"])
    nd("Where", ["swap", "lc1", "lc0"], ["lbase"])
    nd("Where", ["swap", "rc1", "rc0"], ["rbase"])

    # ---- coordinate maps (13,13): R,C,ir,ic are static -> initializers -----
    _R = (iota.reshape(S, 1) * np.ones((1, S), np.int32))
    _C = (np.ones((S, 1), np.int32) * iota.reshape(1, S))
    init.append(_c(_R.astype(np.int32), "R"))
    init.append(_c(_C.astype(np.int32), "C"))
    init.append(_c((_C - 1).astype(np.int32), "ic"))
    init.append(_c(((_R - 1) * S).astype(np.int32), "ir13"))  # (R-1)*13 static
    nd("Sub", ["ic", "half"], ["ic2"])         # ic-half

    # inL = (ic>=0)&(ic<half)&(R>=1)&(R<=H-2) ; H-2 = Hm1-1
    nd("Sub", ["Hm1", "ONE"], ["Hm2"])
    nd("GreaterOrEqual", ["ic", "ZERO"], ["icge0"])
    nd("Less", ["ic", "half"], ["iclthalf"])
    nd("GreaterOrEqual", ["R", "ONE"], ["Rge1"])
    nd("LessOrEqual", ["R", "Hm2"], ["RleHm2"])
    nd("And", ["icge0", "iclthalf"], ["a1"])
    nd("And", ["Rge1", "RleHm2"], ["a2"])
    nd("And", ["a1", "a2"], ["inL"])
    # inR = (ic>=half)&(ic<W-2)&(R>=1)&(R<=H-2)
    nd("GreaterOrEqual", ["ic", "half"], ["icgehalf"])
    nd("Less", ["ic", "Wm2"], ["icltWm2"])
    nd("And", ["icgehalf", "icltWm2"], ["b1"])
    nd("And", ["b1", "a2"], ["inR"])
    nd("Or", ["inL", "inR"], ["inInt"])

    # Non-interior cells are masked out later by inInt, so src indices there only
    # need to be in-range. Build the flat gather index directly:
    #   flat = base13 + ir13 + baseC + sgn*coloff
    # where base13 = 13*(inR? rr0 : lr0), baseC = (inR? rbase : lbase),
    #       coloff = (inR? ic2 : ic), ir13 = 13*(R-1) [static].
    nd("Mul", ["rr0", "SVAL"], ["rr013"])              # scalar
    nd("Mul", ["lr0", "SVAL"], ["lr013"])              # scalar
    init.append(_c(np.array(S, np.int32), "SVAL"))
    nd("Where", ["inR", "rr013", "lr013"], ["base13"]) # (13,13)
    nd("Add", ["base13", "ir13"], ["rowpart"])
    nd("Where", ["inR", "rbase", "lbase"], ["baseC"])
    nd("Where", ["inR", "ic2", "ic"], ["coloff"])
    nd("Mul", ["sgn", "coloff"], ["scoloff"])
    nd("Add", ["baseC", "scoloff"], ["colpart"])
    nd("Add", ["rowpart", "colpart"], ["flat0"])
    nd("Max", ["flat0", "ZERO"], ["flat1"])
    nd("Min", ["flat1", "SMAX"], ["flat"])             # (13,13) int32 valid idx
    init.append(_c(np.array(S * S - 1, np.int32), "SMAX"))
    nd("Reshape", ["scr", "flat169"], ["scrflat"])     # (169,) int32
    init.append(_c(np.array([S * S], np.int64), "flat169"))
    nd("Gather", ["scrflat", "flat"], ["gathered"])    # (13,13) int32

    # interior = (inInt & gathered!=0) ? gathered : 0
    nd("Equal", ["gathered", "ZERO"], ["gz"])
    nd("Not", ["gz"], ["gnz"])
    nd("And", ["inInt", "gnz"], ["intsel"])
    nd("Where", ["intsel", "gathered", "ZERO"], ["interior"])

    # ---- border ------------------------------------------------------------
    # iscorner = ((R==0)|(R==Hm1)) & ((C==0)|(C==Wm1))
    nd("Equal", ["R", "ZERO"], ["Re0"])
    nd("Equal", ["R", "Hm1"], ["ReH"])
    nd("Or", ["Re0", "ReH"], ["Rends"])
    nd("Equal", ["C", "ZERO"], ["Ce0"])
    nd("Equal", ["C", "Wm1"], ["CeW"])
    nd("Or", ["Ce0", "CeW"], ["Cends"])
    nd("And", ["Rends", "Cends"], ["iscorner"])
    # isleft = (C==0)&(R>=1)&(R<=Hm2); isright=(C==Wm1)&(R>=1)&(R<=Hm2)
    nd("And", ["Rge1", "RleHm2"], ["rmid"])
    nd("And", ["Ce0", "rmid"], ["isleft"])
    nd("And", ["CeW", "rmid"], ["isright"])
    # overlay border onto interior (they never overlap):
    # color = iscorner?4 : isleft?lc : isright?rc : interior
    nd("Where", ["isright", "rc", "interior"], ["c_r"])
    nd("Where", ["isleft", "lc", "c_r"], ["c_l"])
    nd("Where", ["iscorner", "FOUR", "c_l"], ["color"])   # (13,13) int32

    # inframe = (R<=Hm1)&(C<=Wm1) ; outside -> sentinel 99
    nd("LessOrEqual", ["R", "Hm1"], ["RinF"])
    nd("LessOrEqual", ["C", "Wm1"], ["CinF"])
    nd("And", ["RinF", "CinF"], ["inframe"])
    nd("Where", ["inframe", "color", "SENT"], ["outmap"])   # (13,13) int32

    # ---- one-hot (1,10,13,13) then pad to (1,10,30,30) bool ----------------
    nd("Reshape", ["outmap", "shp1113"], ["outmap4"])   # (1,1,13,13)
    init.append(_c(np.array([1, 1, S, S], np.int64), "shp1113"))
    nd("Equal", ["outmap4", "rng10"], ["oh"])           # (1,10,13,13) bool
    nd("Cast", ["oh"], ["ohi"], to=TensorProto.UINT8)
    nd("Pad", ["ohi", "pads"], ["output"])              # (1,10,30,30) uint8 (FREE)

    graph = helper.make_graph(
        nodes, "t201_framefill",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, N, N])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, N, N])],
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
