#!/usr/bin/env python3
"""Task 234 minimal rebuild: slide the 'head' block flush against the static block.

Rule (verified 266/266 in numpy on train+test+arc-gen):
  Input has exactly two non-zero colors. One color is a SOLID rectangle (the
  'static' block); the other is a 'stem + head' shape (a 1-wide line connecting
  a solid rectangular head to the static block). Output keeps the static block,
  DELETES the stem entirely, and slides the head along the stem axis until it is
  flush (adjacent) to the static block. Head shape/size is preserved.

  - head cells = cells that belong to some 2x2 all-nonzero block (the two shapes
    never share a 2x2 block, verified), so the head is computed on the union
    "nonzero" mask in 2D.
  - mover color  = color of the stem cells (cells not in any 2x2 block).
  - static color = the other present color (fully inside 2x2 blocks, no stem).
  - move axis    = the axis on which the head and static bboxes overlap.
  - direction    = toward the static block; head lands flush against it.

All ops are fixed-shape tensor ops on (30,30) intermediates (cheap). The value
grid is recovered with one Mul+ReduceSum; bboxes via ReduceMin/Max over index
vectors; rendering via coordinate comparisons. No iteration, no dynamic shapes.
Final output is a bool (1,10,30,30) one-hot (FREE: output tensor not counted).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task234.onnx"
TASK = 234
H = W = 30
C = 10


def build():
    init = [
        numpy_helper.from_array(
            (np.arange(C, dtype=np.uint8) + 1).reshape(1, C, 1, 1), "chrange1"),  # c -> c+1
        # 1x1 conv weights [1,2,...,10]: channel c -> value c+1
        numpy_helper.from_array(
            (np.arange(C, dtype=np.float32) + 1.0).reshape(1, C, 1, 1), "wval1"),
        numpy_helper.from_array(np.array(0.0, np.float32), "f0"),
        numpy_helper.from_array(np.array(1.0, np.float32), "f1"),
        numpy_helper.from_array(np.array(4.0, np.float32), "f4"),
        numpy_helper.from_array(np.array(1e4, np.float32), "BIG"),
        numpy_helper.from_array(np.array(0, np.uint8), "u0"),
        numpy_helper.from_array(np.array(1, np.uint8), "one_u8"),
        numpy_helper.from_array(np.array(200, np.uint8), "u200"),
        numpy_helper.from_array(np.array([30, 30], np.int64), "sh3030"),
        numpy_helper.from_array(np.arange(H, dtype=np.float32).reshape(H, 1), "rows2d"),  # (30,1)
        numpy_helper.from_array(np.arange(W, dtype=np.float32).reshape(1, W), "cols2d"),  # (1,30)
        numpy_helper.from_array(np.arange(H, dtype=np.float32), "ridx"),  # (30,)
        numpy_helper.from_array(np.arange(W, dtype=np.float32), "cidx"),  # (30,)
        # slice constants for 2x2 shifts on (30,30) [axis 0 = H, axis 1 = W]
        numpy_helper.from_array(np.array([0], np.int64), "z0"),
        numpy_helper.from_array(np.array([1], np.int64), "i1"),
        numpy_helper.from_array(np.array([29], np.int64), "i29"),
        numpy_helper.from_array(np.array([30], np.int64), "i30"),
        numpy_helper.from_array(np.array([0], np.int64), "axA"),  # H axis
        numpy_helper.from_array(np.array([1], np.int64), "axB"),  # W axis
        # pad constants (2D tensors, 2 axes -> 4 values: begH,begW,endH,endW)
        numpy_helper.from_array(np.array([0, 0, 1, 1], np.int64), "ptl"),
        numpy_helper.from_array(np.array([0, 1, 1, 0], np.int64), "ptr"),
        numpy_helper.from_array(np.array([1, 0, 0, 1], np.int64), "pbl"),
        numpy_helper.from_array(np.array([1, 1, 0, 0], np.int64), "pbr"),
        numpy_helper.from_array(np.array([0, 0, 1, 0], np.int64), "pAend"),  # pad bottom row
        numpy_helper.from_array(np.array([1, 0, 0, 0], np.int64), "pAbeg"),  # pad top row
        numpy_helper.from_array(np.array([0, 0, 0, 1], np.int64), "pBend"),  # pad right col
        numpy_helper.from_array(np.array([0, 1, 0, 0], np.int64), "pBbeg"),  # pad left col
    ]
    n = []
    a = n.append

    # single 1x1 conv with weights [1,2,...,10] (channel c -> c+1): Vp = color+1 in-grid,
    # 0 in pad. One conv yields value grid (in shifted +1 space) AND in-grid region.
    # We work entirely in Vp-space (color c is represented as value c+1).
    a(helper.make_node("Conv", ["input", "wval1"], ["vconv"]))         # (1,1,30,30) f32
    a(helper.make_node("Cast", ["vconv"], ["vc8"], to=TensorProto.UINT8))  # (1,1,30,30) u8
    a(helper.make_node("Reshape", ["vc8", "sh3030"], ["Vp0"]))       # (30,30) u8 Vp (bg=1)
    a(helper.make_node("Greater", ["Vp0", "u0"], ["regionb"]))      # in-grid (Vp>0) bool
    a(helper.make_node("Greater", ["Vp0", "one_u8"], ["nzb"]))      # color cell (Vp>1) bool
    a(helper.make_node("Cast", ["nzb"], ["nz"], to=TensorProto.UINT8))  # (30,30) u8 color mask
    a(helper.make_node("Mul", ["nz", "Vp0"], ["Vp"]))              # Vp on color cells, 0 else

    # 2x2 erosion: full[i,j]=1 iff the 2x2 block at (i,j) is all nz. Min along each axis.
    a(helper.make_node("Slice", ["nz", "z0", "i29", "axA"], ["nA0"]))   # rows 0:29 (29,30)
    a(helper.make_node("Slice", ["nz", "i1", "i30", "axA"], ["nA1"]))   # rows 1:30
    a(helper.make_node("Min", ["nA0", "nA1"], ["eR"]))                  # (29,30) vertical erosion
    a(helper.make_node("Slice", ["eR", "z0", "i29", "axB"], ["eL"]))    # cols 0:29 (29,29)
    a(helper.make_node("Slice", ["eR", "i1", "i30", "axB"], ["eRr"]))   # cols 1:30
    a(helper.make_node("Min", ["eL", "eRr"], ["full"]))                 # (29,29) u8 full 2x2
    # spread full (29,29) into head (30,30) via 2x2 dilation (Max along each axis)
    # row dilation: pad full bottom 1 row vs top 1 row, take Max -> (30,29)
    a(helper.make_node("Pad", ["full", "pAend"], ["fA0"]))   # rows 0:29 (pad bottom) -> (30,29)
    a(helper.make_node("Pad", ["full", "pAbeg"], ["fA1"]))   # rows 1:30 (pad top)    -> (30,29)
    a(helper.make_node("Max", ["fA0", "fA1"], ["fR"]))                  # (30,29) u8
    # col dilation: pad fR right 1 col vs left 1 col, Max -> (30,30)
    a(helper.make_node("Pad", ["fR", "pBend"], ["fB0"]))    # cols 0:29 -> (30,30)
    a(helper.make_node("Pad", ["fR", "pBbeg"], ["fB1"]))    # cols 1:30 -> (30,30)
    a(helper.make_node("Max", ["fB0", "fB1"], ["head"]))               # (30,30) u8 head

    # stem = nz AND NOT head ; mover color+1 (mcp) = max(Vp on stem)
    a(helper.make_node("Sub", ["nz", "head"], ["stem0"]))             # 1 where stem
    a(helper.make_node("Mul", ["Vp", "stem0"], ["vstem"]))           # u8 Vp on stem
    a(helper.make_node("ReduceMax", ["vstem"], ["mcp"], keepdims=0))   # () u8 mover color+1

    # mover mask mm = (Vp==mcp)  (mcp>=2 so only hits mover color cells)
    a(helper.make_node("Equal", ["Vp", "mcp"], ["mmeqb"]))
    a(helper.make_node("Cast", ["mmeqb"], ["mm"], to=TensorProto.UINT8))  # (30,30) u8
    # static cells = nz - mm ; static color+1 (scp) = max(Vp on static cells)
    a(helper.make_node("Sub", ["nz", "mm"], ["smtmp"]))
    a(helper.make_node("Mul", ["Vp", "smtmp"], ["vsm"]))             # u8
    a(helper.make_node("ReduceMax", ["vsm"], ["scp"], keepdims=0))     # () u8 static color+1
    a(helper.make_node("Equal", ["Vp", "scp"], ["smeqb"]))
    a(helper.make_node("Cast", ["smeqb"], ["sm"], to=TensorProto.UINT8))  # (30,30) u8
    # head-of-mover
    a(helper.make_node("Mul", ["head", "mm"], ["hm"]))                  # (30,30) u8

    # bbox helper (mask uint8; ReduceMax over each axis -> row/col presence (30,) u8)
    def bbox(mask, t):
        a(helper.make_node("ReduceMax", [mask], [f"rpu_{t}"], axes=[1], keepdims=0))  # (30,) u8
        a(helper.make_node("ReduceMax", [mask], [f"cpu_{t}"], axes=[0], keepdims=0))  # (30,) u8
        a(helper.make_node("Cast", [f"rpu_{t}"], [f"rp_{t}"], to=TensorProto.FLOAT))  # (30,)
        a(helper.make_node("Cast", [f"cpu_{t}"], [f"cp_{t}"], to=TensorProto.FLOAT))
        a(helper.make_node("Mul", [f"rp_{t}", "ridx"], [f"ryv_{t}"]))
        a(helper.make_node("Sub", ["f1", f"rp_{t}"], [f"nrp_{t}"]))
        a(helper.make_node("Mul", [f"nrp_{t}", "BIG"], [f"rpen_{t}"]))
        a(helper.make_node("Add", [f"ryv_{t}", f"rpen_{t}"], [f"rymin_{t}"]))
        a(helper.make_node("ReduceMin", [f"rymin_{t}"], [f"y0_{t}"], keepdims=0))
        a(helper.make_node("ReduceMax", [f"ryv_{t}"], [f"y1_{t}"], keepdims=0))
        a(helper.make_node("Mul", [f"cp_{t}", "cidx"], [f"cxv_{t}"]))
        a(helper.make_node("Sub", ["f1", f"cp_{t}"], [f"ncp_{t}"]))
        a(helper.make_node("Mul", [f"ncp_{t}", "BIG"], [f"cpen_{t}"]))
        a(helper.make_node("Add", [f"cxv_{t}", f"cpen_{t}"], [f"cxmin_{t}"]))
        a(helper.make_node("ReduceMin", [f"cxmin_{t}"], [f"x0_{t}"], keepdims=0))
        a(helper.make_node("ReduceMax", [f"cxv_{t}"], [f"x1_{t}"], keepdims=0))

    bbox("hm", "h")
    bbox("sm", "s")

    # hH, hW
    a(helper.make_node("Sub", ["y1_h", "y0_h"], ["dhy"]))
    a(helper.make_node("Add", ["dhy", "f1"], ["hH"]))
    a(helper.make_node("Sub", ["x1_h", "x0_h"], ["dhx"]))
    a(helper.make_node("Add", ["dhx", "f1"], ["hW"]))

    # vertical move if col-overlap > 0
    a(helper.make_node("Min", ["x1_h", "x1_s"], ["mnx1"]))
    a(helper.make_node("Max", ["x0_h", "x0_s"], ["mxx0"]))
    a(helper.make_node("Sub", ["mnx1", "mxx0"], ["codm"]))
    a(helper.make_node("GreaterOrEqual", ["codm", "f0"], ["vertb"]))  # co=codm+1>0 <=> codm>=0
    a(helper.make_node("Cast", ["vertb"], ["vert"], to=TensorProto.FLOAT))

    a(helper.make_node("Add", ["y0_s", "y1_s"], ["sysum"]))
    a(helper.make_node("Add", ["y0_h", "y1_h"], ["hysum"]))
    a(helper.make_node("Less", ["sysum", "hysum"], ["sab_b"]))
    a(helper.make_node("Cast", ["sab_b"], ["sab"], to=TensorProto.FLOAT))
    a(helper.make_node("Add", ["x0_s", "x1_s"], ["sxsum"]))
    a(helper.make_node("Add", ["x0_h", "x1_h"], ["hxsum"]))
    a(helper.make_node("Less", ["sxsum", "hxsum"], ["slf_b"]))
    a(helper.make_node("Cast", ["slf_b"], ["slf"], to=TensorProto.FLOAT))

    # vertical final rows
    a(helper.make_node("Add", ["y1_s", "f1"], ["y1s_p1"]))
    a(helper.make_node("Sub", ["y0_s", "hH"], ["y0s_mH"]))
    a(helper.make_node("Add", ["y1_s", "hH"], ["y1s_pH"]))
    a(helper.make_node("Sub", ["y0_s", "f1"], ["y0s_m1"]))
    a(helper.make_node("Sub", ["f1", "sab"], ["nsab"]))
    a(helper.make_node("Mul", ["sab", "y1s_p1"], ["fa0"]))
    a(helper.make_node("Mul", ["nsab", "y0s_mH"], ["fb0"]))
    a(helper.make_node("Add", ["fa0", "fb0"], ["fy0_v"]))
    a(helper.make_node("Mul", ["sab", "y1s_pH"], ["fa1"]))
    a(helper.make_node("Mul", ["nsab", "y0s_m1"], ["fb1"]))
    a(helper.make_node("Add", ["fa1", "fb1"], ["fy1_v"]))
    # horizontal final cols
    a(helper.make_node("Add", ["x1_s", "f1"], ["x1s_p1"]))
    a(helper.make_node("Sub", ["x0_s", "hW"], ["x0s_mW"]))
    a(helper.make_node("Add", ["x1_s", "hW"], ["x1s_pW"]))
    a(helper.make_node("Sub", ["x0_s", "f1"], ["x0s_m1"]))
    a(helper.make_node("Sub", ["f1", "slf"], ["nslf"]))
    a(helper.make_node("Mul", ["slf", "x1s_p1"], ["ga0"]))
    a(helper.make_node("Mul", ["nslf", "x0s_mW"], ["gb0"]))
    a(helper.make_node("Add", ["ga0", "gb0"], ["fx0_h"]))
    a(helper.make_node("Mul", ["slf", "x1s_pW"], ["ga1"]))
    a(helper.make_node("Mul", ["nslf", "x0s_m1"], ["gb1"]))
    a(helper.make_node("Add", ["ga1", "gb1"], ["fx1_h"]))

    # axis-select
    a(helper.make_node("Sub", ["f1", "vert"], ["nvert"]))

    def sel(out, vv, hv):
        a(helper.make_node("Mul", ["vert", vv], [out + "_a"]))
        a(helper.make_node("Mul", ["nvert", hv], [out + "_b"]))
        a(helper.make_node("Add", [out + "_a", out + "_b"], [out]))
    sel("fy0", "fy0_v", "y0_h")
    sel("fy1", "fy1_v", "y1_h")
    sel("fx0", "x0_h", "fx0_h")
    sel("fx1", "x1_h", "fx1_h")

    # rectangle mask (30,30) uint8
    a(helper.make_node("GreaterOrEqual", ["rows2d", "fy0"], ["rge"]))  # (30,1)
    a(helper.make_node("LessOrEqual", ["rows2d", "fy1"], ["rle"]))
    a(helper.make_node("And", ["rge", "rle"], ["rin_b"]))
    a(helper.make_node("Cast", ["rin_b"], ["rin"], to=TensorProto.UINT8))  # (30,1)
    a(helper.make_node("GreaterOrEqual", ["cols2d", "fx0"], ["cge"]))  # (1,30)
    a(helper.make_node("LessOrEqual", ["cols2d", "fx1"], ["cle"]))
    a(helper.make_node("And", ["cge", "cle"], ["cin_b"]))
    a(helper.make_node("Cast", ["cin_b"], ["cin"], to=TensorProto.UINT8))  # (1,30)
    a(helper.make_node("Mul", ["rin", "cin"], ["rmask"]))             # (30,30) u8

    # output value grid in Vp-space: static color+1 on sm, mover color+1 on rmask.
    a(helper.make_node("Mul", ["sm", "scp"], ["ostat"]))
    a(helper.make_node("Mul", ["rmask", "mcp"], ["omov"]))
    a(helper.make_node("Add", ["ostat", "omov"], ["oval0"]))          # (30,30) u8 (>=2 on covered)
    # base value: 1 (bg, Vp-space) in-grid, 200 (sentinel) in pad
    a(helper.make_node("Where", ["regionb", "one_u8", "u200"], ["base"]))  # (30,30) u8
    a(helper.make_node("Max", ["oval0", "base"], ["oval"]))           # (30,30) u8

    # one-hot bool output: channel c fires iff oval == c+1 (chrange1 = [1..10]).
    # Broadcast (30,30) against chrange1 (1,10,1,1) -> (1,10,30,30) directly.
    a(helper.make_node("Equal", ["oval", "chrange1"], ["output"]))     # (1,10,30,30) bool

    init = init  # already built
    graph = helper.make_graph(
        n, "t234_slide_flush",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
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
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
