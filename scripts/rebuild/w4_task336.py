#!/usr/bin/env python3
"""Task 336 minimal rebuild: water leaking from a rectangular box.

Rule (verified 31/31 in numpy on train+test+arc-gen):
  Inputs are 10x10 grids with a rectangular outline of color 5 that has exactly
  one gap.  The interior of the box is filled with 8, and a straight ray of 8
  pours out through the gap to the grid border.

Construction (same family as the prior best model, but the four ray-growth
doubling chains are replaced by single CumSum ops on row/column vectors):
  is5         = input channel 5, 10x10
  row_any     = ReduceMax over cols  -> (1,1,10,1)   rows containing a 5
  col_any     = ReduceMax over rows  -> (1,1,1,10)   cols containing a 5
  inside      = row_any & col_any                     bounding box of the 5s
  inside_gap  = inside & not(is5)                      interior cells + the gap cell
  any5 at/above (agr) etc. via CumSum on the vectors; the outside masks are their
  negations; top/bottom/left/right edge rows/cols pinpoint the box walls; the gap
  on each edge gives a column/row through which a ray is shot into the outside
  region.  fill = inside_gap | ray_up | ray_down | ray_left | ray_right.
  Output colours are only {0,5,8}; assembled by Concat of channel masks, padded
  to 30x30.  All examples are 10x10 (same convention as the prior best model).
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task336.onnx"
TASK = 336
N = 10


def build():
    init = []
    seen = set()

    def ci(arr, name):
        if name not in seen:
            init.append(numpy_helper.from_array(arr, name)); seen.add(name)
        return name

    nodes = []

    def node(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    # ---- crop channel 5 to 10x10, build is5 bool & float ----
    ci(np.array([0, 5, 0, 0], np.int64), "c5s")
    ci(np.array([1, 6, N, N], np.int64), "c5e")
    ci(np.array([0, 1, 2, 3], np.int64), "ax0123")
    node("Slice", ["input", "c5s", "c5e", "ax0123"], ["in5f"])      # (1,1,10,10) f32
    node("Cast", ["in5f"], ["is5"], to=TensorProto.BOOL)

    # ---- row/col any-5 via ReduceMax on the float mask ----
    node("ReduceMax", ["in5f"], ["row_f"], axes=[3], keepdims=1)    # (1,1,10,1)
    node("ReduceMax", ["in5f"], ["col_f"], axes=[2], keepdims=1)    # (1,1,1,10)
    node("Cast", ["row_f"], ["row_any"], to=TensorProto.BOOL)
    node("Cast", ["col_f"], ["col_any"], to=TensorProto.BOOL)

    # ---- bounding box + interior/gap ----
    node("And", ["row_any", "col_any"], ["inside"])                 # (1,1,10,10)
    node("Not", ["is5"], ["not5"])
    node("And", ["inside", "not5"], ["inside_gap"])

    # ---- any-5 at/above etc. via CumSum on the float vectors ----
    ci(np.array(2, np.int64), "ax2")
    ci(np.array(3, np.int64), "ax3")
    node("CumSum", ["row_f", "ax2"], ["agr_f"], reverse=0)          # any5 at-or-above
    node("CumSum", ["row_f", "ax2"], ["alr_f"], reverse=1)          # any5 at-or-below
    node("CumSum", ["col_f", "ax3"], ["agc_f"], reverse=0)
    node("CumSum", ["col_f", "ax3"], ["alc_f"], reverse=1)
    node("Cast", ["agr_f"], ["agr"], to=TensorProto.BOOL)
    node("Cast", ["alr_f"], ["alr"], to=TensorProto.BOOL)
    node("Cast", ["agc_f"], ["agc"], to=TensorProto.BOOL)
    node("Cast", ["alc_f"], ["alc"], to=TensorProto.BOOL)
    node("Not", ["agr"], ["above_rows"])     # rows strictly above the box (no 5 at/above)
    node("Not", ["alr"], ["below_rows"])
    node("Not", ["agc"], ["left_cols"])
    node("Not", ["alc"], ["right_cols"])

    # ---- shift a vector by 1 (fill True), via Pad(bool unsupported) -> use float? use Slice+Concat
    def shift1(src, axis, toward_begin, out):
        # vectors are (1,1,10,1) for rows (shift axis 2) or (1,1,1,10) for cols
        # (shift axis 3); the True fill block is a single slab of thickness 1.
        if axis == 2:
            blk = ci(np.ones((1, 1, 1, 1), bool), "t_one")
        else:
            blk = ci(np.ones((1, 1, 1, 1), bool), "t_one")
        if toward_begin:
            st, en = 0, N - 1; order = [blk, f"{out}_q"]
        else:
            st, en = 1, N; order = [f"{out}_q", blk]
        ci(np.array([st], np.int64), f"st_{out}")
        ci(np.array([en], np.int64), f"en_{out}")
        ci(np.array([axis], np.int64), f"ax_{out}")
        node("Slice", [src, f"st_{out}", f"en_{out}", f"ax_{out}"], [f"{out}_q"])
        node("Concat", order, [out], axis=axis)

    shift1("above_rows", 2, True, "ar_sd")    # above_rows shifted down 1
    shift1("below_rows", 2, False, "br_su")
    shift1("left_cols", 3, True, "lc_sr")
    shift1("right_cols", 3, False, "rc_sl")
    node("And", ["agr", "ar_sd"], ["top_row"])      # topmost 5-row
    node("And", ["alr", "br_su"], ["bot_row"])
    node("And", ["agc", "lc_sr"], ["left_col"])
    node("And", ["alc", "rc_sl"], ["right_col"])

    # which column / row holds the gap on each edge (ReduceMax over perp axis).
    node("And", ["inside_gap", "top_row"], ["gap_top"])
    node("And", ["inside_gap", "bot_row"], ["gap_bot"])
    node("And", ["inside_gap", "left_col"], ["gap_left"])
    node("And", ["inside_gap", "right_col"], ["gap_right"])
    node("Cast", ["gap_top"], ["gt_i"], to=TensorProto.UINT8)
    node("ReduceMax", ["gt_i"], ["gt_col_f"], axes=[2], keepdims=1)   # (1,1,1,10)
    node("Cast", ["gt_col_f"], ["gt_col"], to=TensorProto.BOOL)
    node("Cast", ["gap_bot"], ["gb_i"], to=TensorProto.UINT8)
    node("ReduceMax", ["gb_i"], ["gb_col_f"], axes=[2], keepdims=1)
    node("Cast", ["gb_col_f"], ["gb_col"], to=TensorProto.BOOL)
    node("Cast", ["gap_left"], ["gl_i"], to=TensorProto.UINT8)
    node("ReduceMax", ["gl_i"], ["gl_row_f"], axes=[3], keepdims=1)   # (1,1,10,1)
    node("Cast", ["gl_row_f"], ["gl_row"], to=TensorProto.BOOL)
    node("Cast", ["gap_right"], ["gr_i"], to=TensorProto.UINT8)
    node("ReduceMax", ["gr_i"], ["gr_row_f"], axes=[3], keepdims=1)
    node("Cast", ["gr_row_f"], ["gr_row"], to=TensorProto.BOOL)

    node("And", ["above_rows", "gt_col"], ["ray_up"])
    node("And", ["below_rows", "gb_col"], ["ray_down"])
    node("And", ["gl_row", "left_cols"], ["ray_left"])
    node("And", ["gr_row", "right_cols"], ["ray_right"])
    node("Or", ["inside_gap", "ray_up"], ["m_a"])
    node("Or", ["ray_down", "ray_left"], ["m_b"])
    node("Or", ["m_a", "m_b"], ["m_c"])
    node("Or", ["m_c", "ray_right"], ["mark8"])   # (1,1,10,10) fill

    # ---- assemble (1,10,10,10): chan0=bg, chan5=is5, chan8=fill ----
    node("Or", ["is5", "mark8"], ["fg"])
    node("Not", ["fg"], ["bg"])
    ci(np.zeros((1, 1, N, N), bool), "zc")
    node("Concat",
         ["bg", "zc", "zc", "zc", "zc", "is5", "zc", "zc", "mark8", "zc"],
         ["out10"], axis=1)
    ci(np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pad30")
    ci(np.array(False), "false_b")
    node("Pad", ["out10", "pad30", "false_b"], ["output"])

    graph = helper.make_graph(
        nodes, "t336_leak",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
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
