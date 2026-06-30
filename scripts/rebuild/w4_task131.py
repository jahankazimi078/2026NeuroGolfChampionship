#!/usr/bin/env python3
"""Task 131 minimal rebuild: gravity-to-wall + trailing 8-line.

Rule (verified 266/266 in numpy): the grid contains a full-line "wall" of color 2
(a complete row or a complete column) and a connected 3-shape. The 3-shape slides
(gravity) along the axis perpendicular to the wall until its leading edge is adjacent
to the wall (one cell away). An 8-line, parallel to the wall, is drawn one cell beyond
the shape's trailing edge (opposite the wall), spanning the wall's real extent. Wall
stays put; everything else becomes background.

Graph (opset 14, ir_version 8). Index arithmetic is done in float32 on cheap
length-30 vectors; spatial maps are uint8 (900 B per 30x30) to keep memory low.
Presence factorises (rectangular grid) into real-row x real-col masks, so no full
present map is materialised. Verified wrong==0, cost 28217 (mem 28151 + params 66).
  present = ReduceSum(input, axis=1)                real-cell mask
  ch2 / ch3                                          wall / shape masks (uint8)
  detect wall col/row (line where all real cells == 2); wall index, shape bbox
  dx/dy slide shape to wall; ec/er = trailing 8-line index
  out3 = gather-shift(ch3) masked by validity
  line8 = outer(present-along-wall, eq(arange, e))
  M = 2*ch2 + 3*out3 + 8*line8  (uint8); pad cells -> 255 sentinel
  output = Equal(M[1,1,30,30], [0..9][1,10,1,1])  (bool, FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task131.onnx"
TASK = 131
N = 30
U8 = TensorProto.UINT8
F = TensorProto.FLOAT


def build():
    f32 = np.float32
    i64 = np.int64
    u8 = np.uint8
    ar = np.arange(N, dtype=f32)
    init = [
        numpy_helper.from_array(np.array([2], i64), "idx2"),
        numpy_helper.from_array(np.array([3], i64), "idx3"),
        numpy_helper.from_array(ar.reshape(N), "ar"),
        numpy_helper.from_array(np.array(999.0, f32), "big"),
        numpy_helper.from_array(np.array(1.0, f32), "one"),
        numpy_helper.from_array(np.array(N - 1.0, f32), "nm1"),
        numpy_helper.from_array(np.array(0.0, f32), "zero"),
        numpy_helper.from_array(np.array(0.5, f32), "half"),
        numpy_helper.from_array(np.array(2, u8), "two"),
        numpy_helper.from_array(np.array(3, u8), "three"),
        numpy_helper.from_array(np.array(8, u8), "eight"),
        numpy_helper.from_array(np.array(255, u8), "sent"),
        numpy_helper.from_array(
            np.arange(10, dtype=u8).reshape(1, 10, 1, 1), "rng10"),
        numpy_helper.from_array(np.array([0], i64), "ax0"),
        numpy_helper.from_array(np.array([1], i64), "ax1"),
        numpy_helper.from_array(np.array([0, 1], i64), "ax01"),
        numpy_helper.from_array(np.array([2], i64), "ax2"),
        numpy_helper.from_array(np.array([3], i64), "ax3"),
        numpy_helper.from_array(np.array([1, 2], i64), "ax12"),
        numpy_helper.from_array(np.array([1, 3], i64), "ax13"),
        numpy_helper.from_array(np.array(0, u8), "zerou"),
    ]

    nd = []
    A = nd.append

    # ---- masks -------------------------------------------------------------
    # The grid is a solid HxW rectangle, so a cell is real iff its row and column
    # are real -> presence factorises into a real-row mask x real-col mask; no
    # full present map needed. Only the wall(2) and shape(3) channels are kept as
    # (30,30) uint8 maps. Per-row/col reductions are length-30 float vectors.
    A(helper.make_node("Gather", ["input", "idx2"], ["ch2g"], axis=1))        # (1,1,30,30) f32
    A(helper.make_node("Gather", ["input", "idx3"], ["ch3g"], axis=1))
    A(helper.make_node("Cast", ["ch2g"], ["ch2gu"], to=U8))                   # (1,1,30,30) u8
    A(helper.make_node("Cast", ["ch3g"], ["ch3gu"], to=U8))
    A(helper.make_node("Squeeze", ["ch2gu","ax01"], ["ch2"]))                 # (30,30) u8
    A(helper.make_node("Squeeze", ["ch3gu","ax01"], ["ch3"]))

    # ---- per-row/col reductions (length-30 float vectors) ------------------
    A(helper.make_node("ReduceSum", ["input","ax12"], ["colp4"], keepdims=0))  # (1,30) cols
    A(helper.make_node("Squeeze", ["colp4","ax0"], ["colpres"]))               # (30,) real-row count per col
    A(helper.make_node("ReduceSum", ["input","ax13"], ["rowp4"], keepdims=0))  # (1,30)
    A(helper.make_node("Squeeze", ["rowp4","ax0"], ["rowpres"]))
    A(helper.make_node("ReduceSum", ["ch2g","ax2"], ["col24"], keepdims=0))
    A(helper.make_node("Squeeze", ["col24","ax01"], ["col2"]))
    A(helper.make_node("ReduceSum", ["ch2g","ax3"], ["row24"], keepdims=0))
    A(helper.make_node("Squeeze", ["row24","ax01"], ["row2"]))
    A(helper.make_node("ReduceSum", ["ch3g","ax2"], ["col34"], keepdims=0))
    A(helper.make_node("Squeeze", ["col34","ax01"], ["col3"]))
    A(helper.make_node("ReduceSum", ["ch3g","ax3"], ["row34"], keepdims=0))
    A(helper.make_node("Squeeze", ["row34","ax01"], ["row3"]))

    A(helper.make_node("Equal", ["col2", "colpres"], ["eq_wc0"]))
    A(helper.make_node("Greater", ["col2", "zero"], ["pos_wc"]))
    A(helper.make_node("And", ["eq_wc0", "pos_wc"], ["wc_b"]))
    A(helper.make_node("Cast", ["wc_b"], ["is_wc"], to=F))
    A(helper.make_node("Equal", ["row2", "rowpres"], ["eq_wr0"]))
    A(helper.make_node("Greater", ["row2", "zero"], ["pos_wr"]))
    A(helper.make_node("And", ["eq_wr0", "pos_wr"], ["wr_b"]))
    A(helper.make_node("Cast", ["wr_b"], ["is_wr"], to=F))

    A(helper.make_node("ReduceSum", ["is_wc"], ["nwc"], keepdims=0))
    A(helper.make_node("ReduceSum", ["is_wr"], ["nwr"], keepdims=0))
    A(helper.make_node("Greater", ["nwc", "half"], ["wall_is_col"]))

    A(helper.make_node("Mul", ["is_wc", "ar"], ["wcidx_v"]))
    A(helper.make_node("ReduceSum", ["wcidx_v"], ["wcidx_s"], keepdims=0))
    A(helper.make_node("Div", ["wcidx_s", "nwc"], ["wcol"]))
    A(helper.make_node("Mul", ["is_wr", "ar"], ["wridx_v"]))
    A(helper.make_node("ReduceSum", ["wridx_v"], ["wridx_s"], keepdims=0))
    A(helper.make_node("Div", ["wridx_s", "nwr"], ["wrow"]))

    A(helper.make_node("Greater", ["col3", "zero"], ["hc_b"]))
    A(helper.make_node("Cast", ["hc_b"], ["hc"], to=F))
    A(helper.make_node("Greater", ["row3", "zero"], ["hr_b"]))
    A(helper.make_node("Cast", ["hr_b"], ["hr"], to=F))
    A(helper.make_node("Mul", ["ar", "hc"], ["ar_hc"]))
    A(helper.make_node("ReduceMax", ["ar_hc"], ["cmax"], keepdims=0))
    A(helper.make_node("Sub", ["one", "hc"], ["nhc"]))
    A(helper.make_node("Mul", ["nhc", "big"], ["nhc_big"]))
    A(helper.make_node("Add", ["ar_hc", "nhc_big"], ["cmin_v"]))
    A(helper.make_node("ReduceMin", ["cmin_v"], ["cmin"], keepdims=0))
    A(helper.make_node("Mul", ["ar", "hr"], ["ar_hr"]))
    A(helper.make_node("ReduceMax", ["ar_hr"], ["rmax"], keepdims=0))
    A(helper.make_node("Sub", ["one", "hr"], ["nhr"]))
    A(helper.make_node("Mul", ["nhr", "big"], ["nhr_big"]))
    A(helper.make_node("Add", ["ar_hr", "nhr_big"], ["rmin_v"]))
    A(helper.make_node("ReduceMin", ["rmin_v"], ["rmin"], keepdims=0))

    A(helper.make_node("Less", ["cmax", "wcol"], ["sl_b"]))
    A(helper.make_node("Sub", ["wcol", "one"], ["wcm1"]))
    A(helper.make_node("Sub", ["wcm1", "cmax"], ["dx_left"]))
    A(helper.make_node("Add", ["wcol", "one"], ["wcp1"]))
    A(helper.make_node("Sub", ["wcp1", "cmin"], ["dx_right"]))
    A(helper.make_node("Where", ["sl_b", "dx_left", "dx_right"], ["dx"]))
    A(helper.make_node("Add", ["cmin", "dx"], ["cmin_dx"]))
    A(helper.make_node("Sub", ["cmin_dx", "one"], ["ec_left"]))
    A(helper.make_node("Add", ["cmax", "dx"], ["cmax_dx"]))
    A(helper.make_node("Add", ["cmax_dx", "one"], ["ec_right"]))
    A(helper.make_node("Where", ["sl_b", "ec_left", "ec_right"], ["ec"]))

    A(helper.make_node("Less", ["rmax", "wrow"], ["su_b"]))
    A(helper.make_node("Sub", ["wrow", "one"], ["wrm1"]))
    A(helper.make_node("Sub", ["wrm1", "rmax"], ["dy_up"]))
    A(helper.make_node("Add", ["wrow", "one"], ["wrp1"]))
    A(helper.make_node("Sub", ["wrp1", "rmin"], ["dy_down"]))
    A(helper.make_node("Where", ["su_b", "dy_up", "dy_down"], ["dy"]))
    A(helper.make_node("Add", ["rmin", "dy"], ["rmin_dy"]))
    A(helper.make_node("Sub", ["rmin_dy", "one"], ["er_up"]))
    A(helper.make_node("Add", ["rmax", "dy"], ["rmax_dy"]))
    A(helper.make_node("Add", ["rmax_dy", "one"], ["er_down"]))
    A(helper.make_node("Where", ["su_b", "er_up", "er_down"], ["er"]))

    A(helper.make_node("Where", ["wall_is_col", "dx", "zero"], ["DX"]))
    A(helper.make_node("Where", ["wall_is_col", "zero", "dy"], ["DY"]))

    # ---- gather-shift ch3 -------------------------------------------------
    # source col index cs = arange-DX, row index rs = arange-DY. Only the shift
    # axis can go out of range; validity for both axes folded into one (30,)
    # vector per axis. Clamp for the gather; validity zeroes wrapped cells.
    A(helper.make_node("Sub", ["ar", "DX"], ["cs"]))
    A(helper.make_node("Sub", ["ar", "DY"], ["rs"]))
    A(helper.make_node("Clip", ["cs", "zero", "nm1"], ["csc_f"]))
    A(helper.make_node("Clip", ["rs", "zero", "nm1"], ["rsc_f"]))
    A(helper.make_node("Cast", ["csc_f"], ["csc"], to=TensorProto.INT64))
    A(helper.make_node("Cast", ["rsc_f"], ["rsc"], to=TensorProto.INT64))
    A(helper.make_node("Gather", ["ch3", "rsc"], ["g3r"], axis=0))   # uint8 (30,30)
    A(helper.make_node("Gather", ["g3r", "csc"], ["g3"], axis=1))    # uint8 (30,30)
    # validity (uint8 (30,)): 1 where source index in range
    A(helper.make_node("GreaterOrEqual", ["cs", "zero"], ["cv0"]))
    A(helper.make_node("LessOrEqual", ["cs", "nm1"], ["cv1"]))
    A(helper.make_node("And", ["cv0", "cv1"], ["cv_b"]))
    A(helper.make_node("Cast", ["cv_b"], ["cv"], to=U8))
    A(helper.make_node("GreaterOrEqual", ["rs", "zero"], ["rv0"]))
    A(helper.make_node("LessOrEqual", ["rs", "nm1"], ["rv1"]))
    A(helper.make_node("And", ["rv0", "rv1"], ["rv_b"]))
    A(helper.make_node("Cast", ["rv_b"], ["rv"], to=U8))

    # ---- 8-line index vectors (uint8 (30,)) -------------------------------
    A(helper.make_node("Sub", ["ar", "ec"], ["d_ec"]))
    A(helper.make_node("Abs", ["d_ec"], ["ad_ec"]))
    A(helper.make_node("Less", ["ad_ec", "half"], ["eqc_b"]))
    A(helper.make_node("Cast", ["eqc_b"], ["eqc"], to=U8))   # col one-hot at ec
    A(helper.make_node("Sub", ["ar", "er"], ["d_er"]))
    A(helper.make_node("Abs", ["d_er"], ["ad_er"]))
    A(helper.make_node("Less", ["ad_er", "half"], ["eqr_b"]))
    A(helper.make_node("Cast", ["eqr_b"], ["eqr"], to=U8))   # row one-hot at er
    # wall extent = all real cells of perpendicular axis
    A(helper.make_node("Greater", ["rowpres", "half"], ["pwc_b"]))
    A(helper.make_node("Cast", ["pwc_b"], ["pwc"], to=U8))   # real-row mask
    A(helper.make_node("Greater", ["colpres", "half"], ["pwr_b"]))
    A(helper.make_node("Cast", ["pwr_b"], ["pwr"], to=U8))   # real-col mask

    # ---- select per-axis factors by wall orientation (cheap (30,) Wheres) --
    # 8-line: col-wall -> rows=pwc, cols=eqc ; row-wall -> rows=eqr, cols=pwr
    A(helper.make_node("Where", ["wall_is_col", "pwc", "eqr"], ["lrow"]))   # (30,)
    A(helper.make_node("Where", ["wall_is_col", "eqc", "pwr"], ["lcol"]))   # (30,)
    A(helper.make_node("Unsqueeze", ["lrow","ax1"], ["lrow_c"]))   # (30,1)
    A(helper.make_node("Unsqueeze", ["lcol","ax0"], ["lcol_r"]))   # (1,30)
    A(helper.make_node("Mul", ["lrow_c", "lcol_r"], ["line8"]))    # u8 (30,30)
    # shape validity: combine row & col validity into one outer-product mask,
    # then mask the gathered shape.
    A(helper.make_node("Unsqueeze", ["rv","ax1"], ["rv_c"]))   # (30,1)
    A(helper.make_node("Unsqueeze", ["cv","ax0"], ["cv_r"]))   # (1,30)
    A(helper.make_node("Mul", ["rv_c", "cv_r"], ["valid2d"]))  # u8 (30,30)
    A(helper.make_node("Mul", ["g3", "valid2d"], ["out3"]))    # u8 (30,30)

    # ---- assemble uint8 colour map (disjoint maps -> arithmetic) ----------
    A(helper.make_node("Mul", ["ch2", "two"], ["m2"]))     # ch2 already uint8
    A(helper.make_node("Mul", ["out3", "three"], ["m3"]))
    A(helper.make_node("Mul", ["line8", "eight"], ["m8"]))
    A(helper.make_node("Add", ["m2", "m3"], ["m23"]))
    A(helper.make_node("Add", ["m23", "m8"], ["M"]))       # u8 (30,30)
    # presence = real-row mask (x) real-col mask (rectangular grid)
    A(helper.make_node("Unsqueeze", ["pwc_b","ax1"], ["pwc_bc"]))   # (30,1) bool
    A(helper.make_node("Unsqueeze", ["pwr_b","ax0"], ["pwr_br"]))   # (1,30) bool
    A(helper.make_node("And", ["pwc_bc", "pwr_br"], ["pres_b"]))    # (30,30) bool
    A(helper.make_node("Where", ["pres_b", "M", "sent"], ["Msent"]))   # u8 (30,30)
    A(helper.make_node("Reshape", ["Msent", "shp_113030"], ["Mr"]))    # (1,1,30,30)
    A(helper.make_node("Equal", ["Mr", "rng10"], ["output"]))          # (1,10,30,30) bool

    init.append(numpy_helper.from_array(
        np.array([1, 1, N, N], i64), "shp_113030"))

    graph = helper.make_graph(
        nd, "t131_gravity_wall",
        [helper.make_tensor_value_info("input", F, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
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
