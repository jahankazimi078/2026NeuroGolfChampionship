#!/usr/bin/env python3
"""Task 119 minimal rebuild: single-bounce diagonal billiard ray.

Rule (verified 266/266 numpy): the 8-cells form a length-2/3 diagonal segment
against one grid edge; a ray leaves the FREE end of that segment (continuing the
segment's diagonal direction), travels diagonally, reflects once off the single
flat 2-wall strip (a full-edge row- or column-block), and terminates at a grid
edge, painting color 3 along its trajectory (8-cells and the 2-wall are kept).

This reuses the verified closed-form geometry of the current best model (which
derives start (sr,sc), direction (dr,dc) and the wall coordinate, then marks the
incoming diagonal up to the bounce and the reflected diagonal via the unfolding
trick, separately for vertical/horizontal walls). The ONLY change vs. the prior
model is the output tail: instead of a (1,9,12,12) fp16 Concat -> Pad, we build a
single uint8 label map M (cell color in {0,2,3,8}), Pad it to 30x30 with a 255
sentinel, and emit the FREE bool output via one Equal against the color range.
That removes the dominant fp16 intermediates (out12=2592, zero_ch/ch0_out/path_f)
and the fp32 ch0 slice, cutting cost well below the prior 15095.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task119.onnx"
TASK = 119
H = 10  # fp16 enum
B = 9   # bool enum
U8 = 2  # uint8 enum


def build():
    ROW = np.arange(12, dtype=np.float16).reshape(1, 1, 12, 1)
    COL = np.arange(12, dtype=np.float16).reshape(1, 1, 1, 12)
    k_dr = np.zeros((1, 1, 3, 3), np.float16)
    k_dr[0, 0, 2, 2] = 1.0  # down-right neighbor (main diagonal)
    k_dl = np.zeros((1, 1, 3, 3), np.float16)
    k_dl[0, 0, 2, 0] = 1.0  # down-left neighbor (anti diagonal)

    init = [
        numpy_helper.from_array(np.array(0, np.float16), "ZERO_H"),
        numpy_helper.from_array(np.array(1, np.float16), "ONE_H"),
        numpy_helper.from_array(np.array(-1, np.float16), "NEG_ONE_H"),
        numpy_helper.from_array(np.array(10, np.float16), "TEN_H"),
        numpy_helper.from_array(np.array(99, np.float16), "BIG_H"),
        numpy_helper.from_array(np.array(-99, np.float16), "NEG_BIG_H"),
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "axes_all"),
        # channel slices [c:c+1] over (1,10,30,30) -> we only need top-left 12x12
        numpy_helper.from_array(np.array([0, 0, 0, 0], np.int64), "st_c0"),
        numpy_helper.from_array(np.array([1, 1, 12, 12], np.int64), "en_c0"),
        numpy_helper.from_array(np.array([0, 2, 0, 0], np.int64), "st_c2"),
        numpy_helper.from_array(np.array([1, 3, 12, 12], np.int64), "en_c2"),
        numpy_helper.from_array(np.array([0, 8, 0, 0], np.int64), "st_c8"),
        numpy_helper.from_array(np.array([1, 9, 12, 12], np.int64), "en_c8"),
        # spatial edge slices on a (1,1,12,12) tensor
        numpy_helper.from_array(np.array([1, 1, 12, 1], np.int64), "en_left"),
        numpy_helper.from_array(np.array([0, 0, 0, 11], np.int64), "st_right"),
        numpy_helper.from_array(np.array([1, 1, 1, 12], np.int64), "en_top"),
        numpy_helper.from_array(np.array([0, 0, 11, 0], np.int64), "st_bottom"),
        numpy_helper.from_array(ROW, "ROW"),
        numpy_helper.from_array(COL, "COL"),
        numpy_helper.from_array(k_dr, "k_down_right"),
        numpy_helper.from_array(k_dl, "k_down_left"),
        # output tail
        numpy_helper.from_array(np.array(3, np.uint8), "C3"),
        numpy_helper.from_array(np.array(2, np.uint8), "C2"),
        numpy_helper.from_array(np.array(8, np.uint8), "C8"),
        numpy_helper.from_array(np.array(0, np.uint8), "C0"),
        numpy_helper.from_array(np.array(255, np.uint8), "SENT"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 18, 18], np.int64),
                                "pads_out"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    n = []
    A = lambda *a, **k: n.append(helper.make_node(*a, **k))
    # ---- input channel slices (top-left 12x12), to fp16 + bool ----
    A("Slice", ["input", "st_c2", "en_c2", "axes_all"], ["ch2_f"])
    A("Cast", ["ch2_f"], ["ch2_h"], to=H)
    A("Slice", ["input", "st_c8", "en_c8", "axes_all"], ["ch8_f"])
    A("Cast", ["ch8_f"], ["ch8_h"], to=H)
    A("Cast", ["ch2_h"], ["ch2_b"], to=B)
    A("Cast", ["ch8_h"], ["ch8_b"], to=B)
    # background = not (wall or segment); input has only colors 0/2/8
    A("Or", ["ch2_b", "ch8_b"], ["fg_b"])
    A("Not", ["fg_b"], ["ch0_b"])
    # ---- wall orientation ----
    A("Slice", ["ch2_h", "st_c0", "en_left", "axes_all"], ["left_edge"])
    A("ReduceSum", ["left_edge", "axes_all"], ["left_sum"], keepdims=1)
    A("Greater", ["left_sum", "TEN_H"], ["is_left"])
    A("Slice", ["ch2_h", "st_right", "en_c0", "axes_all"], ["right_edge"])
    A("ReduceSum", ["right_edge", "axes_all"], ["right_sum"], keepdims=1)
    A("Greater", ["right_sum", "TEN_H"], ["is_right"])
    A("Slice", ["ch2_h", "st_c0", "en_top", "axes_all"], ["top_edge"])
    A("ReduceSum", ["top_edge", "axes_all"], ["top_sum"], keepdims=1)
    A("Greater", ["top_sum", "TEN_H"], ["is_top"])
    A("Slice", ["ch2_h", "st_bottom", "en_c0", "axes_all"], ["bottom_edge"])
    A("ReduceSum", ["bottom_edge", "axes_all"], ["bottom_sum"], keepdims=1)
    A("Greater", ["bottom_sum", "TEN_H"], ["is_bottom"])
    A("Or", ["is_left", "is_right"], ["is_vertical"])
    A("Or", ["is_top", "is_bottom"], ["is_horizontal"])
    # ---- segment diagonal orientation (main vs anti) ----
    A("Conv", ["ch8_h", "k_down_right"], ["has_dr"],
      kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    A("Conv", ["ch8_h", "k_down_left"], ["has_dl"],
      kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    A("Mul", ["ch8_h", "has_dr"], ["main_pair"])
    A("Mul", ["ch8_h", "has_dl"], ["anti_pair"])
    A("ReduceSum", ["main_pair", "axes_all"], ["main_count"], keepdims=1)
    A("ReduceSum", ["anti_pair", "axes_all"], ["anti_count"], keepdims=1)
    A("Greater", ["main_count", "anti_count"], ["is_main"])
    # ---- 8-cell coordinate extremes ----
    A("Mul", ["ch8_h", "COL"], ["c8_vals"])
    A("Mul", ["ch8_h", "ROW"], ["r8_vals"])
    A("ReduceMax", ["c8_vals"], ["max_c8"], axes=[0, 1, 2, 3], keepdims=1)
    A("ReduceMax", ["r8_vals"], ["max_r8"], axes=[0, 1, 2, 3], keepdims=1)
    A("Where", ["ch8_b", "COL", "BIG_H"], ["c8_for_min"])
    A("Where", ["ch8_b", "ROW", "BIG_H"], ["r8_for_min"])
    A("ReduceMin", ["c8_for_min"], ["min_c8"], axes=[0, 1, 2, 3], keepdims=1)
    A("ReduceMin", ["r8_for_min"], ["min_r8"], axes=[0, 1, 2, 3], keepdims=1)
    A("Where", ["ch2_b", "COL", "BIG_H"], ["c2_for_min"])
    A("Where", ["ch2_b", "ROW", "BIG_H"], ["r2_for_min"])
    A("Where", ["ch2_b", "COL", "NEG_BIG_H"], ["c2_for_max"])
    A("Where", ["ch2_b", "ROW", "NEG_BIG_H"], ["r2_for_max"])
    A("ReduceMin", ["c2_for_min"], ["min_c2"], axes=[0, 1, 2, 3], keepdims=1)
    A("ReduceMin", ["r2_for_min"], ["min_r2"], axes=[0, 1, 2, 3], keepdims=1)
    A("ReduceMax", ["c2_for_max"], ["max_c2"], axes=[0, 1, 2, 3], keepdims=1)
    A("ReduceMax", ["r2_for_max"], ["max_r2"], axes=[0, 1, 2, 3], keepdims=1)
    A("Equal", ["COL", "max_c8"], ["eq_max_c8"])
    A("And", ["eq_max_c8", "ch8_b"], ["m_max_c8"])
    A("Where", ["m_max_c8", "ROW", "ZERO_H"], ["row_at_max_c8_vals"])
    A("ReduceMax", ["row_at_max_c8_vals"], ["row_at_max_c8"],
      axes=[0, 1, 2, 3], keepdims=1)
    A("Equal", ["COL", "min_c8"], ["eq_min_c8"])
    A("And", ["eq_min_c8", "ch8_b"], ["m_min_c8"])
    A("Where", ["m_min_c8", "ROW", "ZERO_H"], ["row_at_min_c8_vals"])
    A("ReduceMax", ["row_at_min_c8_vals"], ["row_at_min_c8"],
      axes=[0, 1, 2, 3], keepdims=1)
    A("Equal", ["ROW", "max_r8"], ["eq_max_r8"])
    A("And", ["eq_max_r8", "ch8_b"], ["m_max_r8"])
    A("Where", ["m_max_r8", "COL", "ZERO_H"], ["col_at_max_r8_vals"])
    A("ReduceMax", ["col_at_max_r8_vals"], ["col_at_max_r8"],
      axes=[0, 1, 2, 3], keepdims=1)
    A("Equal", ["ROW", "min_r8"], ["eq_min_r8"])
    A("And", ["eq_min_r8", "ch8_b"], ["m_min_r8"])
    A("Where", ["m_min_r8", "COL", "ZERO_H"], ["col_at_min_r8_vals"])
    A("ReduceMax", ["col_at_min_r8_vals"], ["col_at_min_r8"],
      axes=[0, 1, 2, 3], keepdims=1)
    # ---- start/dir/wall for vertical-wall case ----
    A("Where", ["is_right", "max_c8", "min_c8"], ["sc_v"])
    A("Where", ["is_right", "row_at_max_c8", "row_at_min_c8"], ["sr_v"])
    A("Where", ["is_right", "min_c2", "max_c2"], ["wall_c"])
    A("Where", ["is_right", "ONE_H", "NEG_ONE_H"], ["dc_v"])
    A("Neg", ["dc_v"], ["neg_dc_v"])
    A("Where", ["is_main", "dc_v", "neg_dc_v"], ["dr_v"])
    # ---- start/dir/wall for horizontal-wall case ----
    A("Where", ["is_bottom", "max_r8", "min_r8"], ["sr_h"])
    A("Where", ["is_bottom", "col_at_max_r8", "col_at_min_r8"], ["sc_h"])
    A("Where", ["is_bottom", "min_r2", "max_r2"], ["wall_r"])
    A("Where", ["is_bottom", "ONE_H", "NEG_ONE_H"], ["dr_h"])
    A("Neg", ["dr_h"], ["neg_dr_h"])
    A("Where", ["is_main", "dr_h", "neg_dr_h"], ["dc_h"])
    # ---- vertical-wall path ----
    A("Sub", ["COL", "sc_v"], ["c_minus_sc_v"])
    A("Mul", ["c_minus_sc_v", "dc_v"], ["k_v"])
    A("Sub", ["wall_c", "sc_v"], ["wall_c_minus_sc"])
    A("Mul", ["wall_c_minus_sc", "dc_v"], ["kwall_v"])
    A("Sub", ["kwall_v", "ONE_H"], ["t_v"])
    A("Mul", ["dr_v", "k_v"], ["drk_v"])
    A("Add", ["sr_v", "drk_v"], ["r_line_v"])
    A("Equal", ["ROW", "r_line_v"], ["on_in_v"])
    A("Cast", ["k_v"], ["k_v_pos"], to=B)
    A("LessOrEqual", ["k_v", "t_v"], ["k_v_before_wall"])
    A("And", ["on_in_v", "k_v_pos"], ["in_v_a"])
    A("And", ["in_v_a", "k_v_before_wall"], ["in_v_b"])
    A("And", ["in_v_b", "ch0_b"], ["in_v"])
    A("Mul", ["dr_v", "t_v"], ["drt_v"])
    A("Add", ["sr_v", "drt_v"], ["last_r_v"])
    A("Mul", ["dc_v", "t_v"], ["dct_v"])
    A("Add", ["sc_v", "dct_v"], ["last_c_v"])
    A("Sub", ["last_c_v", "COL"], ["lastc_minus_c"])
    A("Mul", ["lastc_minus_c", "dc_v"], ["m_v"])
    A("Mul", ["dr_v", "m_v"], ["drm_v"])
    A("Add", ["last_r_v", "drm_v"], ["r_ref_v"])
    A("Equal", ["ROW", "r_ref_v"], ["on_ref_v"])
    A("Cast", ["m_v"], ["m_v_pos"], to=B)
    A("And", ["on_ref_v", "m_v_pos"], ["ref_v_a"])
    A("And", ["ref_v_a", "ch0_b"], ["ref_v"])
    A("Or", ["in_v", "ref_v"], ["path_v_raw"])
    A("And", ["path_v_raw", "is_vertical"], ["path_v_b"])
    # ---- horizontal-wall path ----
    A("Sub", ["ROW", "sr_h"], ["r_minus_sr_h"])
    A("Mul", ["r_minus_sr_h", "dr_h"], ["k_h"])
    A("Sub", ["wall_r", "sr_h"], ["wall_r_minus_sr"])
    A("Mul", ["wall_r_minus_sr", "dr_h"], ["kwall_h"])
    A("Sub", ["kwall_h", "ONE_H"], ["t_h"])
    A("Mul", ["dc_h", "k_h"], ["dck_h"])
    A("Add", ["sc_h", "dck_h"], ["c_line_h"])
    A("Equal", ["COL", "c_line_h"], ["on_in_h"])
    A("Cast", ["k_h"], ["k_h_pos"], to=B)
    A("LessOrEqual", ["k_h", "t_h"], ["k_h_before_wall"])
    A("And", ["on_in_h", "k_h_pos"], ["in_h_a"])
    A("And", ["in_h_a", "k_h_before_wall"], ["in_h_b"])
    A("And", ["in_h_b", "ch0_b"], ["in_h"])
    A("Mul", ["dr_h", "t_h"], ["drt_h"])
    A("Add", ["sr_h", "drt_h"], ["last_r_h"])
    A("Mul", ["dc_h", "t_h"], ["dct_h"])
    A("Add", ["sc_h", "dct_h"], ["last_c_h"])
    A("Sub", ["last_r_h", "ROW"], ["lastr_minus_r"])
    A("Mul", ["lastr_minus_r", "dr_h"], ["m_h"])
    A("Mul", ["dc_h", "m_h"], ["dcm_h"])
    A("Add", ["last_c_h", "dcm_h"], ["c_ref_h"])
    A("Equal", ["COL", "c_ref_h"], ["on_ref_h"])
    A("Cast", ["m_h"], ["m_h_pos"], to=B)
    A("And", ["on_ref_h", "m_h_pos"], ["ref_h_a"])
    A("And", ["ref_h_a", "ch0_b"], ["ref_h"])
    A("Or", ["in_h", "ref_h"], ["path_h_raw"])
    A("And", ["path_h_raw", "is_horizontal"], ["path_h_b"])
    A("Or", ["path_v_b", "path_h_b"], ["path_b"])
    # ---- output: uint8 label map M -> pad -> Equal (FREE bool output) ----
    A("Where", ["ch8_b", "C8", "C0"], ["m8"])       # 8 or 0
    A("Where", ["ch2_b", "C2", "m8"], ["m28"])      # 2 over (8/0)
    A("Where", ["path_b", "C3", "m28"], ["M"])      # 3 over rest
    A("Pad", ["M", "pads_out", "SENT"], ["Mp"], mode="constant")
    A("Equal", ["Mp", "rng"], ["output"])

    graph = helper.make_graph(
        n, "t119_billiard",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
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
