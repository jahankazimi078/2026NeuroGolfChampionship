#!/usr/bin/env python3
"""task284: two colored dots on a common row or column each grow a bracket
(stem + 5-long perpendicular bar + 2 inward hooks) that meet at the gap
midpoint ((lo+hi-1)//2). Each dot keeps its own color.

Everything (orientation, dot coordinates, midpoint floor-division, the
stem/bar/hook masks) is computed in-graph via dynamic one-hots
relu(1-(i-m)^2) and range masks clip(.,0,1), so the model generalizes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

N = 30


def build_model() -> onnx.ModelProto:
    nodes = []
    inits = []

    def add_init(arr, name):
        inits.append(numpy_helper.from_array(arr, name))

    ar = np.arange(N).astype(np.float32)
    add_init(ar.reshape(1, 1, N, 1).copy(), "rowc")   # (1,1,30,1)
    add_init(ar.reshape(1, 1, 1, N).copy(), "colc")   # (1,1,1,30)
    add_init(np.asarray(1.0, np.float32), "one")
    add_init(np.asarray(2.0, np.float32), "two")
    add_init(np.asarray(0.5, np.float32), "half")
    # channel coefficient 0..9 for value-grid
    chc = np.arange(10).astype(np.float32).reshape(1, 10, 1, 1)
    add_init(chc, "chcoef")
    # channel index vector for output one-hot (1,10,1,1)
    add_init(np.arange(10).astype(np.float32).reshape(1, 10, 1, 1), "chidx")

    def clip01(x, y):
        nodes.append(helper.make_node("Clip", [x], [y], min=0.0, max=1.0))

    def onehot(coord_vec, scalar, out):
        # coord_vec - scalar, squared, 1-.., relu
        nodes.append(helper.make_node("Sub", [coord_vec, scalar], [out + "_d"]))
        nodes.append(helper.make_node("Mul", [out + "_d", out + "_d"], [out + "_sq"]))
        nodes.append(helper.make_node("Sub", ["one", out + "_sq"], [out + "_r"]))
        nodes.append(helper.make_node("Relu", [out + "_r"], [out]))

    # value grid vg (1,1,30,30)
    nodes.append(helper.make_node("Mul", ["input", "chcoef"], ["vw"]))
    nodes.append(helper.make_node("ReduceSum", ["vw"], ["vg"], axes=[1], keepdims=1))
    # present
    nodes.append(helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1))
    # dotmask = nonzero color cells = clip over channels 1..9 = present - channel0
    # channel0 select
    sel0 = np.zeros((1, 10, 1, 1), np.float32); sel0[0, 0, 0, 0] = 1.0
    add_init(sel0, "sel0")
    nodes.append(helper.make_node("Mul", ["input", "sel0"], ["c0w"]))
    nodes.append(helper.make_node("ReduceSum", ["c0w"], ["ch0in"], axes=[1], keepdims=1))
    nodes.append(helper.make_node("Sub", ["present", "ch0in"], ["dotmask"])) # (1,1,30,30)

    # row/col projections of dots
    nodes.append(helper.make_node("ReduceSum", ["dotmask"], ["rowhas_raw"], axes=[3], keepdims=1)) # (1,1,30,1)
    clip01("rowhas_raw", "rowhas")
    nodes.append(helper.make_node("ReduceSum", ["dotmask"], ["colhas_raw"], axes=[2], keepdims=1)) # (1,1,1,30)
    clip01("colhas_raw", "colhas")

    # counts
    nodes.append(helper.make_node("ReduceSum", ["colhas"], ["ncols"], axes=[3], keepdims=1)) # (1,1,1,1)
    # isV = (ncols == 1) -> relu(1-(ncols-1)^2)
    nodes.append(helper.make_node("Sub", ["ncols", "one"], ["isv_d"]))
    nodes.append(helper.make_node("Mul", ["isv_d", "isv_d"], ["isv_sq"]))
    nodes.append(helper.make_node("Sub", ["one", "isv_sq"], ["isv_r"]))
    nodes.append(helper.make_node("Relu", ["isv_r"], ["isV"]))  # (1,1,1,1)
    nodes.append(helper.make_node("Sub", ["one", "isV"], ["isH"]))

    # ---- coordinates ----
    # For vertical: single dot col dc = sum(colhas*colc); rows: min/max dot rows.
    nodes.append(helper.make_node("Mul", ["colhas", "colc"], ["dcw"]))
    nodes.append(helper.make_node("ReduceSum", ["dcw"], ["dc_sum"], axes=[3], keepdims=1))  # (1,1,1,1) = dc (since 1 col)
    # For horizontal: single dot row dr = sum(rowhas*rowc)
    nodes.append(helper.make_node("Mul", ["rowhas", "rowc"], ["drw"]))
    nodes.append(helper.make_node("ReduceSum", ["drw"], ["dr_sum"], axes=[2], keepdims=1))  # (1,1,1,1)

    # dot rows: top tr=min, bottom br=max of rows that have a dot
    # rowcoord present only where rowhas; min via: tr = min over rows of (rowc where rowhas else +inf)
    # Use: tr = ReduceMin(rowc*rowhas + (1-rowhas)*BIG). br = ReduceMax(rowc*rowhas).
    add_init(np.asarray(999.0, np.float32), "BIG")
    nodes.append(helper.make_node("Sub", ["one", "rowhas"], ["norow"]))
    nodes.append(helper.make_node("Mul", ["norow", "BIG"], ["rowpen"]))
    nodes.append(helper.make_node("Mul", ["rowc", "rowhas"], ["rowval"]))
    nodes.append(helper.make_node("Add", ["rowval", "rowpen"], ["rowmin_in"]))
    nodes.append(helper.make_node("ReduceMin", ["rowmin_in"], ["tr_row"], axes=[2], keepdims=1))  # (1,1,1,1)
    nodes.append(helper.make_node("ReduceMax", ["rowval"], ["br_row"], axes=[2], keepdims=1))
    # dot cols (for horizontal): left lc=min, right rc=max
    nodes.append(helper.make_node("Sub", ["one", "colhas"], ["nocol"]))
    nodes.append(helper.make_node("Mul", ["nocol", "BIG"], ["colpen"]))
    nodes.append(helper.make_node("Mul", ["colc", "colhas"], ["colval"]))
    nodes.append(helper.make_node("Add", ["colval", "colpen"], ["colmin_in"]))
    nodes.append(helper.make_node("ReduceMin", ["colmin_in"], ["lc_col"], axes=[3], keepdims=1))
    nodes.append(helper.make_node("ReduceMax", ["colval"], ["rc_col"], axes=[3], keepdims=1))

    # unified lo/hi along the meeting axis: vertical-> rows(tr,br); horizontal-> cols(lc,rc)
    # lo = isV*tr + isH*lc ; hi = isV*br + isH*rc
    nodes.append(helper.make_node("Mul", ["isV", "tr_row"], ["lo_v"]))
    nodes.append(helper.make_node("Mul", ["isH", "lc_col"], ["lo_h"]))
    nodes.append(helper.make_node("Add", ["lo_v", "lo_h"], ["lo"]))
    nodes.append(helper.make_node("Mul", ["isV", "br_row"], ["hi_v"]))
    nodes.append(helper.make_node("Mul", ["isH", "rc_col"], ["hi_h"]))
    nodes.append(helper.make_node("Add", ["hi_v", "hi_h"], ["hi"]))

    # mid = floor((lo+hi-1)/2). s=lo+hi-1; smod2 via int64 Mod; mid=(s-smod2)/2
    nodes.append(helper.make_node("Add", ["lo", "hi"], ["lohi"]))
    nodes.append(helper.make_node("Sub", ["lohi", "one"], ["s"]))
    nodes.append(helper.make_node("Cast", ["s"], ["s_i"], to=onnx.TensorProto.INT64))
    add_init(np.asarray(2, np.int64), "two_i")
    nodes.append(helper.make_node("Mod", ["s_i", "two_i"], ["smod_i"]))
    nodes.append(helper.make_node("Cast", ["smod_i"], ["smod"], to=onnx.TensorProto.FLOAT))
    nodes.append(helper.make_node("Sub", ["s", "smod"], ["s_even"]))
    nodes.append(helper.make_node("Mul", ["s_even", "half"], ["mid"]))  # (1,1,1,1)

    # The "perpendicular axis center" pc: vertical-> dc; horizontal-> dr
    nodes.append(helper.make_node("Mul", ["isV", "dc_sum"], ["pc_v"]))
    nodes.append(helper.make_node("Mul", ["isH", "dr_sum"], ["pc_h"]))
    nodes.append(helper.make_node("Add", ["pc_v", "pc_h"], ["pc"]))

    # midpoint-related scalars
    nodes.append(helper.make_node("Sub", ["mid", "one"], ["mm1"]))    # mid-1
    nodes.append(helper.make_node("Add", ["mid", "two"], ["mp2"]))    # mid+2
    nodes.append(helper.make_node("Add", ["mid", "one"], ["mp1"]))    # mid+1
    nodes.append(helper.make_node("Sub", ["pc", "two"], ["pcm2"]))    # pc-2
    nodes.append(helper.make_node("Add", ["pc", "two"], ["pcp2"]))    # pc+2

    # Build one-hots / ranges over the MEETING axis (mvec) and PERP axis (pvec).
    # For vertical: meeting axis = rows (rowc), perp axis = cols (colc).
    # For horizontal: meeting axis = cols, perp axis = rows.
    # We construct masks in a generic (meet, perp) frame then place into 2D via outer.
    # meet vector mv : (1,1,30,1) generic position along meeting axis
    # We compute two versions and blend by orientation when assembling 2D masks.

    # one-hots along rows and cols for the needed scalars (we build both frames)
    # scalars along meeting axis: lo, mm1, mid, mp2, mp1, hi
    # scalars along perp axis: pc, pcm2, pcp2
    onehot("rowc", "mid", "oh_mid_row");  onehot("colc", "mid", "oh_mid_col")
    onehot("rowc", "mm1", "oh_mm1_row");  onehot("colc", "mm1", "oh_mm1_col")
    onehot("rowc", "mp2", "oh_mp2_row");  onehot("colc", "mp2", "oh_mp2_col")
    onehot("rowc", "mp1", "oh_mp1_row");  onehot("colc", "mp1", "oh_mp1_col")
    onehot("rowc", "pc", "oh_pc_row");    onehot("colc", "pc", "oh_pc_col")
    onehot("rowc", "pcm2", "oh_pcm2_row");onehot("colc", "pcm2", "oh_pcm2_col")
    onehot("rowc", "pcp2", "oh_pcp2_row");onehot("colc", "pcp2", "oh_pcp2_col")

    # range masks along an axis [a,b]: clip( clip(x-a+? ) ). Use (x>=a)&(x<=b) via two steps.
    # ge_a = clip(x-a+1,0,1)? not exact for floats. Use: (x-a)>=0 -> step. step(t)=clip(t,0,1) only works if t integer-valued and we want >=1. Better: ge = clip( (x-a)*BIGSTEP ... ) messy.
    # Use relu/clip trick: indicator(x>=a) for integer x,a = clip( x-a+1, 0,1 )?? when x-a=-1 ->0, x-a=0->1, fine if step size 1. clip(x-a+1,0,1): x-a=-1->0, =0->1,=1->1. Good for >=a.
    # indicator(x<=b) = clip(b-x+1,0,1).
    def rangemask(axis, a, b, out):
        nodes.append(helper.make_node("Sub", [axis, a], [out + "_xa"]))
        nodes.append(helper.make_node("Add", [out + "_xa", "one"], [out + "_ge_in"]))
        nodes.append(helper.make_node("Clip", [out + "_ge_in"], [out + "_ge"], min=0.0, max=1.0))
        nodes.append(helper.make_node("Sub", [b, axis], [out + "_bx"]))
        nodes.append(helper.make_node("Add", [out + "_bx", "one"], [out + "_le_in"]))
        nodes.append(helper.make_node("Clip", [out + "_le_in"], [out + "_le"], min=0.0, max=1.0))
        nodes.append(helper.make_node("Mul", [out + "_ge", out + "_le"], [out]))

    # stem ranges: top stem meeting axis [lo, mm1]; bottom [mp2, hi]
    rangemask("rowc", "lo", "mm1", "stemTop_row"); rangemask("colc", "lo", "mm1", "stemTop_col")
    rangemask("rowc", "mp2", "hi", "stemBot_row");  rangemask("colc", "mp2", "hi", "stemBot_col")
    # bar perp range [pc-2, pc+2]
    rangemask("rowc", "pcm2", "pcp2", "barperp_row"); rangemask("colc", "pcm2", "pcp2", "barperp_col")

    # Now assemble 2D masks. Vertical frame: meeting=rows, perp=cols.
    #   outer(rowvec(30,1), colvec(1,30)) via MatMul or Mul broadcast.
    # We use elementwise Mul with broadcasting: row(1,1,30,1)*col(1,1,1,30)->(1,1,30,30).
    def outer(rowv, colv, out):
        nodes.append(helper.make_node("Mul", [rowv, colv], [out]))

    # --- vertical masks ---
    # m1 (top color): stem(rows lo..mm1, col pc) + bar(row mm1, cols pcm2..pcp2) + hooks(row mid, cols pcm2,pcp2)
    outer("stemTop_row", "oh_pc_col", "v_m1_stem")
    outer("oh_mm1_row", "barperp_col", "v_m1_bar")
    nodes.append(helper.make_node("Add", ["oh_pcm2_col", "oh_pcp2_col"], ["hookcols"]))
    outer("oh_mid_row", "hookcols", "v_m1_hook")
    nodes.append(helper.make_node("Add", ["v_m1_stem", "v_m1_bar"], ["v_m1_a"]))
    nodes.append(helper.make_node("Add", ["v_m1_a", "v_m1_hook"], ["v_m1"]))
    # m2 (bottom): stem(rows mp2..hi,col pc)+bar(row mp2,cols)+hooks(row mp1,cols)
    outer("stemBot_row", "oh_pc_col", "v_m2_stem")
    outer("oh_mp2_row", "barperp_col", "v_m2_bar")
    outer("oh_mp1_row", "hookcols", "v_m2_hook")
    nodes.append(helper.make_node("Add", ["v_m2_stem", "v_m2_bar"], ["v_m2_a"]))
    nodes.append(helper.make_node("Add", ["v_m2_a", "v_m2_hook"], ["v_m2"]))

    # --- horizontal masks --- meeting=cols, perp=rows
    outer("oh_pc_row", "stemTop_col", "h_m1_stem")
    outer("barperp_row", "oh_mm1_col", "h_m1_bar")
    nodes.append(helper.make_node("Add", ["oh_pcm2_row", "oh_pcp2_row"], ["hookrows"]))
    outer("hookrows", "oh_mid_col", "h_m1_hook")
    nodes.append(helper.make_node("Add", ["h_m1_stem", "h_m1_bar"], ["h_m1_a"]))
    nodes.append(helper.make_node("Add", ["h_m1_a", "h_m1_hook"], ["h_m1"]))
    outer("oh_pc_row", "stemBot_col", "h_m2_stem")
    outer("barperp_row", "oh_mp2_col", "h_m2_bar")
    outer("hookrows", "oh_mp1_col", "h_m2_hook")
    nodes.append(helper.make_node("Add", ["h_m2_stem", "h_m2_bar"], ["h_m2_a"]))
    nodes.append(helper.make_node("Add", ["h_m2_a", "h_m2_hook"], ["h_m2"]))

    # blend by orientation
    nodes.append(helper.make_node("Mul", ["v_m1", "isV"], ["m1_v"]))
    nodes.append(helper.make_node("Mul", ["h_m1", "isH"], ["m1_h"]))
    nodes.append(helper.make_node("Add", ["m1_v", "m1_h"], ["m1_raw"]))
    nodes.append(helper.make_node("Mul", ["v_m2", "isV"], ["m2_v"]))
    nodes.append(helper.make_node("Mul", ["h_m2", "isH"], ["m2_h"]))
    nodes.append(helper.make_node("Add", ["m2_v", "m2_h"], ["m2_raw"]))
    clip01("m1_raw", "m1c"); clip01("m2_raw", "m2c")
    nodes.append(helper.make_node("Mul", ["m1c", "present"], ["m1"]))
    nodes.append(helper.make_node("Mul", ["m2c", "present"], ["m2"]))

    # colors: v1 = top dot color, v2 = bottom dot color.
    # top dot = the dot at lo along meeting axis. Get its value from vg at that location.
    # Easier: v1 = value of dot owning bracket m1; but dots themselves carry value in vg.
    # color1 = sum(vg * dot_top_mask). dot_top mask = onehot at (lo, pc) generic.
    onehot("rowc", "lo", "oh_lo_row"); onehot("colc", "lo", "oh_lo_col")
    onehot("rowc", "hi", "oh_hi_row"); onehot("colc", "hi", "oh_hi_col")
    # vertical: top dot at (row lo, col pc); horizontal: (row pc, col lo)
    outer("oh_lo_row", "oh_pc_col", "v_topdot"); outer("oh_pc_row", "oh_lo_col", "h_topdot")
    outer("oh_hi_row", "oh_pc_col", "v_botdot"); outer("oh_pc_row", "oh_hi_col", "h_botdot")
    nodes.append(helper.make_node("Mul", ["v_topdot", "isV"], ["td_v"]))
    nodes.append(helper.make_node("Mul", ["h_topdot", "isH"], ["td_h"]))
    nodes.append(helper.make_node("Add", ["td_v", "td_h"], ["topdot"]))
    nodes.append(helper.make_node("Mul", ["v_botdot", "isV"], ["bd_v"]))
    nodes.append(helper.make_node("Mul", ["h_botdot", "isH"], ["bd_h"]))
    nodes.append(helper.make_node("Add", ["bd_v", "bd_h"], ["botdot"]))
    nodes.append(helper.make_node("Mul", ["vg", "topdot"], ["c1w"]))
    nodes.append(helper.make_node("ReduceSum", ["c1w"], ["c1a"], axes=[2], keepdims=1))
    nodes.append(helper.make_node("ReduceSum", ["c1a"], ["color1"], axes=[3], keepdims=1))  # (1,1,1,1)
    nodes.append(helper.make_node("Mul", ["vg", "botdot"], ["c2w"]))
    nodes.append(helper.make_node("ReduceSum", ["c2w"], ["c2a"], axes=[2], keepdims=1))
    nodes.append(helper.make_node("ReduceSum", ["c2a"], ["color2"], axes=[3], keepdims=1))

    # final value grid
    nodes.append(helper.make_node("Mul", ["m1", "color1"], ["val1"]))
    nodes.append(helper.make_node("Mul", ["m2", "color2"], ["val2"]))
    nodes.append(helper.make_node("Add", ["val1", "val2"], ["outval"]))  # (1,1,30,30)

    # one-hot the value grid into 10 channels: relu(1-(chidx-outval)^2), then mask by present.
    nodes.append(helper.make_node("Sub", ["chidx", "outval"], ["oh_d"]))  # broadcast (1,10,30,30)
    nodes.append(helper.make_node("Mul", ["oh_d", "oh_d"], ["oh_sq"]))
    nodes.append(helper.make_node("Sub", ["one", "oh_sq"], ["oh_r"]))
    nodes.append(helper.make_node("Relu", ["oh_r"], ["onehot_all"]))
    nodes.append(helper.make_node("Mul", ["onehot_all", "present"], ["output"]))

    inp = helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    out = helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    graph = helper.make_graph(nodes, "bracket_meet", [inp], [out], inits)
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-ids", type=int, nargs="*", default=[284])
    args = ap.parse_args()
    run_dir = ROOT / "data" / "processed" / "wf2_bracket_meet"
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for tid in args.task_ids:
        data = json.loads((ROOT / "data" / "raw" / "neurogolf-2026" / f"task{tid:03d}.json").read_text())
        ex = data["train"] + data["test"] + data["arc-gen"]
        mp = model_dir / f"task{tid:03d}.onnx"
        onnx.save(build_model(), mp)
        san = ng.sanitize_model(onnx.load(mp))
        opts = onnxruntime.SessionOptions()
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.enable_profiling = True
        opts.profile_file_prefix = str(model_dir / f"prof{tid}")
        sess = onnxruntime.InferenceSession(san.SerializeToString(), opts)
        r, w, _ = ng.verify_subset(sess, ex)
        trace = sess.end_profiling()
        mem, params = ng.score_network(san, trace)
        pts = max(1.0, 25.0 - math.log(max(1.0, mem + params)))
        status = "solved" if w == 0 else "FAILED"
        print(f"task{tid:03d} {status} right={r} wrong={w} mem={mem} params={params} pts={pts:.3f}")
        results.append({"task": tid, "wrong": w, "mem": mem, "params": params, "points": pts,
                        "model_path": str(mp), "status": status})
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
