#!/usr/bin/env python3
"""Exact generalizing builders for NeuroGolf tasks 310, 328, and 387.

Rules:
- 310: locate the least-frequent present non-background color and move its
  rectangular framed tile (its bbox) to the output origin.
- 328: corner seeds own their strict Manhattan Voronoi cells and draw an
  inward square spiral, i.e. cells at even Chebyshev radius.
- 387: four rectangle-corner markers receive 3x3 opposite-color stamps;
  color 5 joins aligned marker pairs at even distance from the nearer end.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "neurogolf-2026"
OUT = ROOT / "data" / "processed" / "wf2_spiral_crop_connectors"
MODEL_DIR = OUT / "models"
UTILS = DATA / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS))
import neurogolf_utils as U  # noqa: E402

C = 10
H = W = 30


def init(name: str, value: np.ndarray | float | int, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)


def info(name: str):
    return onnx.helper.make_tensor_value_info(name, U._DATA_TYPE, U._GRID_SHAPE)


def model(nodes, initializers, name):
    graph = onnx.helper.make_graph(nodes, name, [info("input")], [info("output")], initializers)
    return onnx.helper.make_model(graph, ir_version=U._IR_VERSION, opset_imports=U._OPSET_IMPORTS)


def predict_310(a: np.ndarray) -> np.ndarray:
    values, counts = np.unique(a, return_counts=True)
    candidates = [(int(count), int(color)) for color, count in zip(values, counts) if color != 0]
    color = min(candidates)[1]
    rr, cc = np.where(a == color)
    return a[rr.min() : rr.max() + 1, cc.min() : cc.max() + 1]


def make_310():
    chan_nonbg = np.ones((1, C, 1, 1), np.float32)
    chan_nonbg[:, 0] = 0
    bg_penalty = np.zeros((1, C, 1, 1), np.float32)
    bg_penalty[:, 0] = 1000
    ir = np.arange(H, dtype=np.float32).reshape(1, 1, H, 1)
    ic = np.arange(W, dtype=np.float32).reshape(1, 1, 1, W)
    ia = np.arange(H, dtype=np.float32).reshape(1, 1, H, 1)
    ib = np.arange(H, dtype=np.float32).reshape(1, 1, 1, H)
    ins = [
        init("nonbg_c", chan_nonbg), init("bg_penalty", bg_penalty),
        init("ir", ir), init("ic", ic), init("ia", ia), init("ib", ib),
        init("one", 1.0), init("thirty", 30.0), init("huge", 1000.0),
    ]
    n = [
        onnx.helper.make_node("ReduceSum", ["input"], ["counts"], axes=[2, 3], keepdims=1),
        onnx.helper.make_node("Clip", ["counts"], ["color_present"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "color_present"], ["color_absent"]),
        onnx.helper.make_node("Mul", ["color_absent", "huge"], ["absent_penalty"]),
        onnx.helper.make_node("Add", ["counts", "absent_penalty"], ["adj0"]),
        onnx.helper.make_node("Add", ["adj0", "bg_penalty"], ["adjusted"]),
        onnx.helper.make_node("ReduceMin", ["adjusted"], ["min_count"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["counts", "min_count"], ["count_off"]),
        onnx.helper.make_node("Mul", ["count_off", "count_off"], ["count_sq"]),
        onnx.helper.make_node("Sub", ["one", "count_sq"], ["rare_raw"]),
        onnx.helper.make_node("Relu", ["rare_raw"], ["rare_eq"]),
        onnx.helper.make_node("Mul", ["rare_eq", "color_present"], ["rare_cp"]),
        onnx.helper.make_node("Mul", ["rare_cp", "nonbg_c"], ["rare_color"]),
        onnx.helper.make_node("Mul", ["input", "rare_color"], ["rare_channels"]),
        onnx.helper.make_node("ReduceSum", ["rare_channels"], ["rare"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["rare"], ["row_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_raw"], ["row_has"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["rare"], ["col_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_raw"], ["col_has"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "row_has"], ["row_no"]),
        onnx.helper.make_node("Mul", ["row_no", "thirty"], ["row_no30"]),
        onnx.helper.make_node("Add", ["ir", "row_no30"], ["row_for_min"]),
        onnx.helper.make_node("ReduceMin", ["row_for_min"], ["rmin"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", ["ir", "row_has"], ["row_for_max"]),
        onnx.helper.make_node("ReduceMax", ["row_for_max"], ["rmax"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["one", "col_has"], ["col_no"]),
        onnx.helper.make_node("Mul", ["col_no", "thirty"], ["col_no30"]),
        onnx.helper.make_node("Add", ["ic", "col_no30"], ["col_for_min"]),
        onnx.helper.make_node("ReduceMin", ["col_for_min"], ["cmin"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["ic", "col_has"], ["col_for_max"]),
        onnx.helper.make_node("ReduceMax", ["col_for_max"], ["cmax"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["rmax", "rmin"], ["height0"]),
        onnx.helper.make_node("Add", ["height0", "one"], ["height"]),
        onnx.helper.make_node("Sub", ["cmax", "cmin"], ["width0"]),
        onnx.helper.make_node("Add", ["width0", "one"], ["width"]),
        # Mr[out,in] = [in = out+rmin].
        onnx.helper.make_node("Sub", ["ib", "ia"], ["row_delta0"]),
        onnx.helper.make_node("Sub", ["row_delta0", "rmin"], ["row_delta"]),
        onnx.helper.make_node("Mul", ["row_delta", "row_delta"], ["row_delta_sq"]),
        onnx.helper.make_node("Sub", ["one", "row_delta_sq"], ["Mr_raw"]),
        onnx.helper.make_node("Relu", ["Mr_raw"], ["Mr"]),
        # Mc[in,out] = [in = out+cmin].
        onnx.helper.make_node("Sub", ["ia", "ib"], ["col_delta0"]),
        onnx.helper.make_node("Sub", ["col_delta0", "cmin"], ["col_delta"]),
        onnx.helper.make_node("Mul", ["col_delta", "col_delta"], ["col_delta_sq"]),
        onnx.helper.make_node("Sub", ["one", "col_delta_sq"], ["Mc_raw"]),
        onnx.helper.make_node("Relu", ["Mc_raw"], ["Mc"]),
        onnx.helper.make_node("MatMul", ["Mr", "input"], ["shift_r"]),
        onnx.helper.make_node("MatMul", ["shift_r", "Mc"], ["shifted"]),
        onnx.helper.make_node("Sub", ["height", "ir"], ["out_rows_raw"]),
        onnx.helper.make_node("Clip", ["out_rows_raw"], ["out_rows"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["width", "ic"], ["out_cols_raw"]),
        onnx.helper.make_node("Clip", ["out_cols_raw"], ["out_cols"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["out_rows", "out_cols"], ["out_present"]),
        onnx.helper.make_node("Mul", ["shifted", "out_present"], ["output"]),
    ]
    return model(n, ins, "wf2_rare_bbox_crop")


def predict_328(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    seeds = [(r, c, int(a[r, c])) for r, c in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)) if a[r, c] != 0]
    out = np.zeros_like(a)
    for r in range(h):
        for c in range(w):
            distances = [abs(r - sr) + abs(c - sc) for sr, sc, _ in seeds]
            nearest = min(distances)
            if distances.count(nearest) == 1:
                sr, sc, color = seeds[distances.index(nearest)]
                if max(abs(r - sr), abs(c - sc)) % 2 == 0:
                    out[r, c] = color
    return out


def make_328():
    ir = np.arange(H, dtype=np.float32).reshape(1, 1, H, 1)
    ic = np.arange(W, dtype=np.float32).reshape(1, 1, 1, W)
    even_r = (np.arange(H) % 2 == 0).astype(np.float32).reshape(1, 1, H, 1)
    even_c = (np.arange(W) % 2 == 0).astype(np.float32).reshape(1, 1, 1, W)
    ins = [init("ir", ir), init("ic", ic), init("even_r", even_r), init("even_c", even_c), init("one", 1.0)]
    n = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("ReduceSum", ["present"], ["row_any_raw"], axes=[3], keepdims=1),
        onnx.helper.make_node("Clip", ["row_any_raw"], ["row_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["row_any"], ["grid_h"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_h", "one"], ["hm1"]),
        onnx.helper.make_node("ReduceSum", ["present"], ["col_any_raw"], axes=[2], keepdims=1),
        onnx.helper.make_node("Clip", ["col_any_raw"], ["col_any"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["col_any"], ["grid_w"], keepdims=1),
        onnx.helper.make_node("Sub", ["grid_w", "one"], ["wm1"]),
        onnx.helper.make_node("Sub", ["hm1", "ir"], ["rb"]),
        onnx.helper.make_node("Sub", ["wm1", "ic"], ["cr"]),
    ]
    # Dynamic masks that pick the actual four active-grid corners.
    corner_specs = {
        "tl": ("ir", "ic"), "tr": ("ir", "cr"),
        "bl": ("rb", "ic"), "br": ("rb", "cr"),
    }
    for key, (rd, cd) in corner_specs.items():
        n += [
            onnx.helper.make_node("Mul", [rd, rd], [f"{key}_r_sq"]),
            onnx.helper.make_node("Sub", ["one", f"{key}_r_sq"], [f"{key}_r_raw"]),
            onnx.helper.make_node("Relu", [f"{key}_r_raw"], [f"{key}_r0"]),
            onnx.helper.make_node("Mul", [cd, cd], [f"{key}_c_sq"]),
            onnx.helper.make_node("Sub", ["one", f"{key}_c_sq"], [f"{key}_c_raw"]),
            onnx.helper.make_node("Relu", [f"{key}_c_raw"], [f"{key}_c0"]),
            onnx.helper.make_node("Mul", [f"{key}_r0", f"{key}_c0"], [f"{key}_at"]),
            onnx.helper.make_node("Mul", ["input", f"{key}_at"], [f"{key}_pixel"]),
            onnx.helper.make_node("ReduceSum", [f"{key}_pixel"], [f"{key}_color"], axes=[2, 3], keepdims=1),
            onnx.helper.make_node("ReduceSum", [f"{key}_color"], [f"{key}_occ"], axes=[1], keepdims=1),
            onnx.helper.make_node("Add", [rd, cd], [f"d_{key}"]),
            onnx.helper.make_node("Max", [rd, cd], [f"rad_{key}"]),
        ]
    keys = list(corner_specs)
    gated = []
    for key in keys:
        factors = [f"{key}_occ"]
        for other in keys:
            if other == key:
                continue
            n += [
                onnx.helper.make_node("Sub", [f"d_{other}", f"d_{key}"], [f"cmp_{key}_{other}_raw"]),
                onnx.helper.make_node("Clip", [f"cmp_{key}_{other}_raw"], [f"cmp_{key}_{other}"], min=0.0, max=1.0),
                onnx.helper.make_node("Sub", ["one", f"{other}_occ"], [f"abs_{other}_{key}"]),
                onnx.helper.make_node("Add", [f"cmp_{key}_{other}", f"abs_{other}_{key}"], [f"ok_{key}_{other}_raw"]),
                onnx.helper.make_node("Clip", [f"ok_{key}_{other}_raw"], [f"ok_{key}_{other}"], min=0.0, max=1.0),
            ]
            factors.append(f"ok_{key}_{other}")
        cur = factors[0]
        for j, factor in enumerate(factors[1:]):
            name = f"owner_{key}_{j}"
            n.append(onnx.helper.make_node("Mul", [cur, factor], [name]))
            cur = name
        # Parity of max(row-distance, col-distance), without dynamic Mod.
        rd, cd = corner_specs[key]
        er = "even_r" if rd == "ir" else None
        ec = "even_c" if cd == "ic" else None
        if er is None:
            # reverse-coordinate parity: parity(H-1-r) is even iff r parity equals H-1 parity.
            n += [
                onnx.helper.make_node("Cast", ["hm1"], [f"hm1_i_{key}"], to=onnx.TensorProto.INT64),
                onnx.helper.make_node("Mod", [f"hm1_i_{key}", "two_i"], [f"hp_i_{key}"]),
                onnx.helper.make_node("Cast", [f"hp_i_{key}"], [f"hp_{key}"], to=onnx.TensorProto.FLOAT),
                onnx.helper.make_node("Sub", ["one", "even_r"], [f"odd_r_{key}"]),
                onnx.helper.make_node("Mul", ["even_r", f"hp_{key}"], [f"rev_r_a_{key}"]),
                onnx.helper.make_node("Sub", ["one", f"hp_{key}"], [f"nhp_{key}"]),
                onnx.helper.make_node("Mul", [f"odd_r_{key}", f"nhp_{key}"], [f"rev_r_b_{key}"]),
                onnx.helper.make_node("Add", [f"rev_r_a_{key}", f"rev_r_b_{key}"], [f"rev_r_even_{key}"]),
            ]
            er = f"rev_r_even_{key}"
        if ec is None:
            n += [
                onnx.helper.make_node("Cast", ["wm1"], [f"wm1_i_{key}"], to=onnx.TensorProto.INT64),
                onnx.helper.make_node("Mod", [f"wm1_i_{key}", "two_i"], [f"wp_i_{key}"]),
                onnx.helper.make_node("Cast", [f"wp_i_{key}"], [f"wp_{key}"], to=onnx.TensorProto.FLOAT),
                onnx.helper.make_node("Sub", ["one", "even_c"], [f"odd_c_{key}"]),
                onnx.helper.make_node("Mul", ["even_c", f"wp_{key}"], [f"rev_c_a_{key}"]),
                onnx.helper.make_node("Sub", ["one", f"wp_{key}"], [f"nwp_{key}"]),
                onnx.helper.make_node("Mul", [f"odd_c_{key}", f"nwp_{key}"], [f"rev_c_b_{key}"]),
                onnx.helper.make_node("Add", [f"rev_c_a_{key}", f"rev_c_b_{key}"], [f"rev_c_even_{key}"]),
            ]
            ec = f"rev_c_even_{key}"
        # max(rd,cd) chooses cd parity when cd>=rd, else rd parity.
        n += [
            onnx.helper.make_node("Sub", [cd, rd], [f"cge_{key}_raw"]),
            onnx.helper.make_node("Add", [f"cge_{key}_raw", "one"], [f"cge_{key}_plus"]),
            onnx.helper.make_node("Clip", [f"cge_{key}_plus"], [f"cge_{key}"], min=0.0, max=1.0),
            onnx.helper.make_node("Sub", ["one", f"cge_{key}"], [f"rgt_{key}"]),
            onnx.helper.make_node("Mul", [ec, f"cge_{key}"], [f"par_c_{key}"]),
            onnx.helper.make_node("Mul", [er, f"rgt_{key}"], [f"par_r_{key}"]),
            onnx.helper.make_node("Add", [f"par_c_{key}", f"par_r_{key}"], [f"even_rad_{key}"]),
            onnx.helper.make_node("Mul", [cur, f"even_rad_{key}"], [f"mask_{key}"]),
            onnx.helper.make_node("Mul", [f"{key}_color", f"mask_{key}"], [f"gated_{key}"]),
        ]
        gated.append(f"gated_{key}")
    ins.append(init("two_i", 2, np.int64))
    n += [
        onnx.helper.make_node("Sum", gated, ["spirals"]),
        onnx.helper.make_node("Mul", ["spirals", "present"], ["output"]),
    ]
    return model(n, ins, "wf2_corner_voronoi_spirals")


def predict_387(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    markers = a != 0
    colors = [int(x) for x in np.unique(a) if x != 0]
    out = np.zeros_like(a)
    stamped = np.zeros_like(markers)
    for r, c in np.argwhere(markers):
        color = int(a[r, c])
        other = colors[1] if color == colors[0] else colors[0]
        r0, r1 = max(0, r - 1), min(h, r + 2)
        c0, c1 = max(0, c - 1), min(w, c + 2)
        out[r0:r1, c0:c1] = other
        stamped[r0:r1, c0:c1] = True
        out[r, c] = color
    connector = np.zeros_like(markers)
    for r in range(h):
        xs = np.where(markers[r])[0]
        if len(xs) >= 2:
            lo, hi = xs.min(), xs.max()
            for c in range(lo, hi + 1):
                connector[r, c] = min(c - lo, hi - c) % 2 == 0
    for c in range(w):
        ys = np.where(markers[:, c])[0]
        if len(ys) >= 2:
            lo, hi = ys.min(), ys.max()
            for r in range(lo, hi + 1):
                connector[r, c] = connector[r, c] or min(r - lo, hi - r) % 2 == 0
    out[connector & ~stamped] = 5
    return out


def make_387():
    chan_nonbg = np.ones((1, C, 1, 1), np.float32)
    chan_nonbg[:, 0] = 0
    onehot0 = np.zeros((1, C, 1, 1), np.float32); onehot0[:, 0] = 1
    onehot5 = np.zeros((1, C, 1, 1), np.float32); onehot5[:, 5] = 1
    kernel = np.ones((C, 1, 3, 3), np.float32)
    ir = np.arange(H, dtype=np.float32).reshape(1, 1, H, 1)
    ic = np.arange(W, dtype=np.float32).reshape(1, 1, 1, W)
    ins = [
        init("nonbg_c", chan_nonbg), init("onehot0", onehot0), init("onehot5", onehot5),
        init("stamp_kernel", kernel), init("ir", ir), init("ic", ic),
        init("one", 1.0), init("thirty", 30.0), init("two_i", 2, np.int64),
    ]
    n = [
        onnx.helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1),
        onnx.helper.make_node("Mul", ["input", "nonbg_c"], ["markers"]),
        onnx.helper.make_node("ReduceSum", ["markers"], ["M"], axes=[1], keepdims=1),
        onnx.helper.make_node("Conv", ["markers", "stamp_kernel"], ["dil_raw"], pads=[1, 1, 1, 1], group=C),
        onnx.helper.make_node("Clip", ["dil_raw"], ["dil"], min=0.0, max=1.0),
        onnx.helper.make_node("ReduceSum", ["dil"], ["dil_total"], axes=[1], keepdims=1),
        onnx.helper.make_node("Sub", ["dil_total", "dil"], ["other_dil_raw"]),
        onnx.helper.make_node("Clip", ["other_dil_raw"], ["other_dil"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "M"], ["not_marker"]),
        onnx.helper.make_node("Mul", ["other_dil", "not_marker"], ["rings"]),
        onnx.helper.make_node("Add", ["markers", "rings"], ["stamps"]),
        onnx.helper.make_node("ReduceSum", ["stamps"], ["stamp_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["stamp_any_raw"], ["stamp_any"], min=0.0, max=1.0),
        # Horizontal endpoint positions for every row.
        onnx.helper.make_node("Sub", ["one", "M"], ["not_M"]),
        onnx.helper.make_node("Mul", ["not_M", "thirty"], ["M_penalty"]),
        onnx.helper.make_node("Add", ["ic", "M_penalty"], ["h_min_src"]),
        onnx.helper.make_node("ReduceMin", ["h_min_src"], ["h_lo"], axes=[3], keepdims=1),
        onnx.helper.make_node("Mul", ["ic", "M"], ["h_max_src"]),
        onnx.helper.make_node("ReduceMax", ["h_max_src"], ["h_hi"], axes=[3], keepdims=1),
        onnx.helper.make_node("Sub", ["ic", "h_lo"], ["h_dl"]),
        onnx.helper.make_node("Sub", ["h_hi", "ic"], ["h_dr"]),
        onnx.helper.make_node("Clip", ["h_dl"], ["h_left"], min=0.0, max=1.0),
        onnx.helper.make_node("Clip", ["h_dr"], ["h_right"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["h_left", "h_right"], ["h_between"]),
        onnx.helper.make_node("Min", ["h_dl", "h_dr"], ["h_near"]),
        onnx.helper.make_node("Cast", ["h_near"], ["h_near_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["h_near_i", "two_i"], ["h_par_i"]),
        onnx.helper.make_node("Cast", ["h_par_i"], ["h_par"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Sub", ["one", "h_par"], ["h_even"]),
        onnx.helper.make_node("Mul", ["h_between", "h_even"], ["h_conn"]),
        # Vertical endpoints for every column.
        onnx.helper.make_node("Add", ["ir", "M_penalty"], ["v_min_src"]),
        onnx.helper.make_node("ReduceMin", ["v_min_src"], ["v_lo"], axes=[2], keepdims=1),
        onnx.helper.make_node("Mul", ["ir", "M"], ["v_max_src"]),
        onnx.helper.make_node("ReduceMax", ["v_max_src"], ["v_hi"], axes=[2], keepdims=1),
        onnx.helper.make_node("Sub", ["ir", "v_lo"], ["v_dt"]),
        onnx.helper.make_node("Sub", ["v_hi", "ir"], ["v_db"]),
        onnx.helper.make_node("Clip", ["v_dt"], ["v_top"], min=0.0, max=1.0),
        onnx.helper.make_node("Clip", ["v_db"], ["v_bottom"], min=0.0, max=1.0),
        onnx.helper.make_node("Mul", ["v_top", "v_bottom"], ["v_between"]),
        onnx.helper.make_node("Min", ["v_dt", "v_db"], ["v_near"]),
        onnx.helper.make_node("Cast", ["v_near"], ["v_near_i"], to=onnx.TensorProto.INT64),
        onnx.helper.make_node("Mod", ["v_near_i", "two_i"], ["v_par_i"]),
        onnx.helper.make_node("Cast", ["v_par_i"], ["v_par"], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node("Sub", ["one", "v_par"], ["v_even"]),
        onnx.helper.make_node("Mul", ["v_between", "v_even"], ["v_conn"]),
        onnx.helper.make_node("Add", ["h_conn", "v_conn"], ["conn_or_raw"]),
        onnx.helper.make_node("Clip", ["conn_or_raw"], ["conn_or"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["one", "stamp_any"], ["not_stamp"]),
        onnx.helper.make_node("Mul", ["conn_or", "not_stamp"], ["connector"]),
        onnx.helper.make_node("Mul", ["connector", "onehot5"], ["connector_c"]),
        onnx.helper.make_node("Add", ["stamps", "connector_c"], ["fg"]),
        onnx.helper.make_node("ReduceSum", ["fg"], ["fg_any_raw"], axes=[1], keepdims=1),
        onnx.helper.make_node("Clip", ["fg_any_raw"], ["fg_any"], min=0.0, max=1.0),
        onnx.helper.make_node("Sub", ["present", "fg_any"], ["bg"]),
        onnx.helper.make_node("Mul", ["bg", "onehot0"], ["bg_c"]),
        onnx.helper.make_node("Add", ["fg", "bg_c"], ["output"]),
    ]
    return model(n, ins, "wf2_opposite_stamps_connectors")


SPECS = {310: (predict_310, make_310), 328: (predict_328, make_328), 387: (predict_387, make_387)}


def validate_numpy(task: int, data: dict, predictor) -> None:
    for split in ("train", "test", "arc-gen"):
        for idx, ex in enumerate(data[split]):
            got = predictor(np.asarray(ex["input"], dtype=np.int64))
            want = np.asarray(ex["output"], dtype=np.int64)
            if not np.array_equal(got, want):
                raise RuntimeError(f"task{task:03d} numpy mismatch {split}[{idx}]")


def validate_onnx(task: int, path: Path, data: dict):
    sanitized = U.sanitize_model(onnx.load(path))
    opts = ort.SessionOptions()
    opts.enable_profiling = True
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.profile_file_prefix = str(OUT / f"profile_task{task:03d}")
    session = ort.InferenceSession(sanitized.SerializeToString(), opts)
    r1, w1, _ = U.verify_subset(session, data["train"] + data["test"])
    r2, w2, _ = U.verify_subset(session, data["arc-gen"])
    trace = session.end_profiling()
    memory, params = U.score_network(sanitized, trace)
    points = max(1.0, 25.0 - math.log(memory + params))
    return {"right": r1 + r2, "wrong": w1 + w2, "memory": int(memory), "params": int(params), "estimated_points": points}


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for task, (predictor, factory) in SPECS.items():
        data = json.loads((DATA / f"task{task:03d}.json").read_text())
        validate_numpy(task, data, predictor)
        path = MODEL_DIR / f"task{task:03d}.onnx"
        onnx.save(factory(), path)
        metrics = validate_onnx(task, path, data)
        if metrics["wrong"]:
            raise RuntimeError(f"task{task:03d} ONNX wrong={metrics['wrong']}")
        row = {"task": task, "model_path": str(path), **metrics}
        results.append(row)
        print(json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
