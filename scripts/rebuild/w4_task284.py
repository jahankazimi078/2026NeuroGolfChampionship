#!/usr/bin/env python3
"""Task 284 minimal rebuild: two colored points -> symmetric 'arrow/bracket' figure.

Rule (verified 266/266 in numpy): the input has exactly two colored points sharing a
row (horizontal) or column (vertical), separated by an odd distance along the
'active' axis. A figure symmetric about the midline M=(c1+c2)/2 is drawn:
  - stem on the centre line from each point toward M,
  - a bar (perpendicular half-width 2) at M +-1.5,
  - two ticks (perpendicular offset +-2) at M +-0.5,
the centre line filled except the 2 central cells (M +-0.5).
Smaller-coordinate side takes that point's colour, larger-coordinate side the other.

Pure-coordinate ONNX (opset 12); no cumsum, no shifts. For each axis (AC=along
coord grid, PC=perpendicular coord grid):
  first=min AC over points, last=max AC, mid2=first+last
  pc=min PC, active = (min PC == max PC)         (points share perp coordinate)
  dperp=|PC-pc|, d2=|2*AC-mid2|
  stem  = (dperp==0) & (first<=AC<=last) & (d2!=1)
  bar   = (d2==3) & (dperp<=2)
  ticks = (d2==1) & (dperp==2)
  M = (stem|bar|ticks) & active
  topcol/botcol = colour at first/last point; colormap = where(2*AC<=mid2,topcol,botcol)
  CM = where(M, colormap, CM)         CM starts 0 inside grid, 255 in pad.
output[c] = (CM == c)  -> pad (255) matches nothing (all channels <=0).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task284.onnx"
TASK = 284
N = 30

nodes = []
init = []
_seen = set()


def add_init(arr, name):
    if name not in _seen:
        init.append(numpy_helper.from_array(arr, name))
        _seen.add(name)
    return name


def nd(op, ins, out, **kw):
    nodes.append(helper.make_node(op, ins, [out], **kw))
    return out


def build():
    F16 = TensorProto.FLOAT16
    # Single Conv 10->1: weight [0.25, 1, 2, ..., 9].
    #   pad cell -> 0 ; in-grid background (colour 0) -> 0.25 ; colour-c point -> c.
    # So region = conv>0.1, presence(of a colour) = conv>0.5, and at points valg==c.
    w = np.zeros((1, 10, 1, 1), np.float32)
    w[0, :, 0, 0] = [0.25, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    add_init(w, "convw")
    nd("Conv", ["input", "convw"], "conv1f")            # (1,1,30,30) f32
    nd("Cast", ["conv1f"], "valg", to=F16)              # (1,1,30,30) f16
    add_init(np.array(0.5, np.float16), "z0")
    add_init(np.array(0.1, np.float16), "zr")
    nd("Greater", ["valg", "z0"], "Pb")                 # bool: colour present
    nd("Greater", ["valg", "zr"], "regb")               # bool: in-grid
    add_init(np.array(0, np.uint8), "u0")
    add_init(np.array(255, np.uint8), "u255")
    nd("Where", ["regb", "u0", "u255"], "CM0")
    cur = "CM0"

    rowg = (np.arange(N, dtype=np.float16).reshape(1, 1, N, 1) * np.ones((1, 1, 1, N), np.float16))
    colg = (np.arange(N, dtype=np.float16).reshape(1, 1, 1, N) * np.ones((1, 1, N, 1), np.float16))
    add_init(rowg, "rowg")
    add_init(colg, "colg")
    add_init(np.array(1.0e4, np.float16), "BIG")
    add_init(np.array(-1.0, np.float16), "neg1")
    add_init(np.array(0.0, np.float16), "zf")
    add_init(np.array(1.0, np.float16), "f1")
    add_init(np.array(2.0, np.float16), "f2")
    add_init(np.array(3.0, np.float16), "f3")

    # orientation: vertical iff row span > 0
    nd("Where", ["Pb", "rowg", "BIG"], "rB")
    nd("ReduceMin", ["rB"], "rmin", keepdims=0)
    nd("Where", ["Pb", "rowg", "neg1"], "rN")
    nd("ReduceMax", ["rN"], "rmax", keepdims=0)
    nd("Greater", ["rmax", "rmin"], "isv")          # scalar bool: vertical
    nd("Where", ["isv", "rowg", "colg"], "AC")      # (30,30) along-axis coord
    nd("Where", ["isv", "colg", "rowg"], "PC")      # perpendicular coord
    AC, PC = "AC", "PC"
    # first / last along-axis coord over points
    nd("Where", ["Pb", AC, "BIG"], "acB")
    nd("ReduceMin", ["acB"], "first", keepdims=0)
    nd("Where", ["Pb", AC, "neg1"], "acN")
    nd("ReduceMax", ["acN"], "last", keepdims=0)
    nd("Add", ["first", "last"], "mid2")
    # pc = perp coord at the 'first' point (shared by both points on the active axis)
    nd("Equal", [AC, "first"], "isf")
    nd("And", ["Pb", "isf"], "self")
    nd("Where", ["self", PC, "neg1"], "pcsel")
    nd("ReduceMax", ["pcsel"], "pc", keepdims=0)
    # dperp = |PC - pc|
    nd("Sub", [PC, "pc"], "dp0")
    nd("Abs", ["dp0"], "dperp")
    # d2 = |2*AC - mid2|
    nd("Mul", [AC, "f2"], "twoAC")
    nd("Sub", ["twoAC", "mid2"], "d2_0")
    nd("Abs", ["d2_0"], "d2")
    # stem = (dperp==0) & (|2AC-mid2| <= last-first) & (d2!=1)
    nd("Equal", ["dperp", "zf"], "online")
    nd("Sub", ["last", "first"], "span")
    nd("LessOrEqual", ["d2", "span"], "betw")
    nd("Equal", ["d2", "f1"], "isctr")
    nd("Not", ["isctr"], "notctr")
    nd("And", ["online", "betw"], "s1")
    nd("And", ["s1", "notctr"], "stem")
    # bar = (d2==3) & (dperp<=2)
    nd("Equal", ["d2", "f3"], "isbar")
    nd("LessOrEqual", ["dperp", "f2"], "near2")
    nd("And", ["isbar", "near2"], "bar")
    # ticks = (d2==1) & (dperp==2)
    nd("Equal", ["dperp", "f2"], "far2")
    nd("And", ["isctr", "far2"], "ticks")
    # M = stem | bar | ticks
    nd("Or", ["stem", "bar"], "sb")
    nd("Or", ["sb", "ticks"], "M")
    # colours
    nd("Where", ["self", "valg", "zf"], "vt")
    nd("ReduceMax", ["vt"], "topcol", keepdims=0)
    nd("Equal", [AC, "last"], "isl")
    nd("And", ["Pb", "isl"], "selb")
    nd("Where", ["selb", "valg", "zf"], "vb")
    nd("ReduceMax", ["vb"], "botcol", keepdims=0)
    nd("LessOrEqual", ["twoAC", "mid2"], "topside")
    nd("Where", ["topside", "topcol", "botcol"], "cmf")
    nd("Cast", ["cmf"], "cmu", to=TensorProto.UINT8)
    nd("Where", ["M", "cmu", cur], "CMfin")
    cur = "CMfin"

    add_init(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "cr_u8")
    nd("Equal", [cur, "cr_u8"], "output")               # (1,1,30,30) vs (1,10,1,1) -> (1,10,30,30)

    graph = helper.make_graph(
        [n for n in nodes],
        "t284_arrow",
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
    print(f"wrong={wrong} mem={mem} params={params} cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
