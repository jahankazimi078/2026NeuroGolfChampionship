#!/usr/bin/env python3
"""task148: two vertical color-2 bars at the left/right active edges.

The bar whose row range overlaps the color-8 markers is the "marker bar".
Each marker fires a horizontal color-8 ray from the marker bar to the marker
(the cells strictly between become 8, the marker becomes 4). The marker's row
offset within the marker bar selects the same-offset row of the other bar,
which receives a full color-8 ray across the active grid.

Everything is computed in-graph from projections / prefix-scan MatMuls and an
exact offset-equality one-hot, so the model generalizes to any placement.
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
    idx = np.arange(N)
    Tleft = (idx[:, None] < idx[None, :]).astype(np.float32)   # endpoint@Tleft -> leftcount
    Tright = (idx[:, None] > idx[None, :]).astype(np.float32)  # endpoint@Tright -> rightcount
    Mabove = (idx[:, None] < idx[None, :]).astype(np.float32)  # rowvec@Mabove -> count above

    inits = [
        numpy_helper.from_array(Tleft, "Tleft"),
        numpy_helper.from_array(Tright, "Tright"),
        numpy_helper.from_array(Mabove, "Mabove"),
        numpy_helper.from_array(np.asarray(1.0, np.float32), "one"),
    ]
    # channel-pick weights: C2 = channel 2, M8 = channel 8 via 1x1 conv selectors
    sel2 = np.zeros((1, 10, 1, 1), np.float32); sel2[0, 2, 0, 0] = 1.0
    sel8 = np.zeros((1, 10, 1, 1), np.float32); sel8[0, 8, 0, 0] = 1.0
    inits += [numpy_helper.from_array(sel2, "sel2"), numpy_helper.from_array(sel8, "sel8")]
    # scatter weights to place single-channel masks into output channels 0,2,4,8
    def chanvec(c):
        v = np.zeros((1, 10, 1, 1), np.float32); v[0, c, 0, 0] = 1.0
        return v
    inits += [numpy_helper.from_array(chanvec(0), "to0"),
              numpy_helper.from_array(chanvec(2), "to2"),
              numpy_helper.from_array(chanvec(4), "to4"),
              numpy_helper.from_array(chanvec(8), "to8")]

    nodes = []

    def clip01(x, y):
        nodes.append(helper.make_node("Clip", [x], [y], min=0.0, max=1.0))

    # present = sum over channels (1,1,30,30)
    nodes.append(helper.make_node("ReduceSum", ["input"], ["present"], axes=[1], keepdims=1))
    # C2, M : (1,1,30,30)
    nodes.append(helper.make_node("Mul", ["input", "sel2"], ["c2w"]))
    nodes.append(helper.make_node("ReduceSum", ["c2w"], ["C2"], axes=[1], keepdims=1))
    nodes.append(helper.make_node("Mul", ["input", "sel8"], ["m8w"]))
    nodes.append(helper.make_node("ReduceSum", ["m8w"], ["M"], axes=[1], keepdims=1))

    # marker_row (1,1,30,1) : rows with any marker
    nodes.append(helper.make_node("ReduceSum", ["M"], ["mrow_raw"], axes=[3], keepdims=1))
    clip01("mrow_raw", "marker_row")
    # barcol (1,1,1,30): columns with any color-2
    nodes.append(helper.make_node("ReduceSum", ["C2"], ["barcol_raw"], axes=[2], keepdims=1))
    clip01("barcol_raw", "barcol")
    # mbar_col: color-2 col overlapping marker rows
    nodes.append(helper.make_node("Mul", ["C2", "marker_row"], ["c2_in_mrow"]))
    nodes.append(helper.make_node("ReduceSum", ["c2_in_mrow"], ["mbarcol_raw"], axes=[2], keepdims=1))
    clip01("mbarcol_raw", "mbar_col")
    nodes.append(helper.make_node("Sub", ["barcol", "mbar_col"], ["obar_col"]))

    # bar cell occupancy
    nodes.append(helper.make_node("Mul", ["C2", "mbar_col"], ["mbar_cells"]))
    nodes.append(helper.make_node("Mul", ["C2", "obar_col"], ["obar_cells"]))
    nodes.append(helper.make_node("Add", ["mbar_cells", "obar_cells"], ["bar_cells"]))

    # endpoint = mbar_cells + M ; between = (leftcount>0)&(rightcount>0)
    nodes.append(helper.make_node("Add", ["mbar_cells", "M"], ["endpoint"]))
    nodes.append(helper.make_node("MatMul", ["endpoint", "Tleft"], ["leftcount"]))
    nodes.append(helper.make_node("MatMul", ["endpoint", "Tright"], ["rightcount"]))
    clip01("leftcount", "left01")
    clip01("rightcount", "right01")
    nodes.append(helper.make_node("Mul", ["left01", "right01"], ["between"]))

    # mrow/orow occupancy as (1,1,30,1); offsets via row-cumsum (count above)
    nodes.append(helper.make_node("ReduceSum", ["mbar_cells"], ["mrowocc"], axes=[3], keepdims=1))
    nodes.append(helper.make_node("ReduceSum", ["obar_cells"], ["orowocc"], axes=[3], keepdims=1))
    clip01("mrowocc", "mrow_b")
    clip01("orowocc", "orow_b")
    # moff (1,1,30,1) = Mabove^T @ mrowocc  -> use MatMul(Mabove_T, occ)? occ is (.,30,1)
    # count above row r = sum_{r'<r} occ[r'] = (Mabove^T @ occ). Mabove[r',r]=1 if r'<r so Mabove^T[r,r']=1 if r'<r.
    nodes.append(helper.make_node("MatMul", ["MaboveT", "mrowocc"], ["moff"]))
    nodes.append(helper.make_node("MatMul", ["MaboveT", "orowocc"], ["ooff"]))
    inits.append(numpy_helper.from_array(Mabove.T.copy(), "MaboveT"))

    # S[r,r2] = onehot(moff[r]==ooff[r2]) * mrow_b[r]*orow_b[r2]
    # build diff = moff (1,1,30,1) - ooff^T (1,1,1,30). Need ooff as (1,1,1,30).
    # transpose ooff (1,1,30,1)->(1,1,1,30)
    nodes.append(helper.make_node("Transpose", ["ooff"], ["ooffT"], perm=[0, 1, 3, 2]))
    nodes.append(helper.make_node("Sub", ["moff", "ooffT"], ["offdiff"]))  # (1,1,30,30)
    nodes.append(helper.make_node("Mul", ["offdiff", "offdiff"], ["offsq"]))
    nodes.append(helper.make_node("Sub", ["one", "offsq"], ["eq_raw"]))
    nodes.append(helper.make_node("Relu", ["eq_raw"], ["eq"]))
    # transpose orow_b to (1,1,1,30)
    nodes.append(helper.make_node("Transpose", ["orow_b"], ["orow_bT"], perm=[0, 1, 3, 2]))
    nodes.append(helper.make_node("Mul", ["eq", "mrow_b"], ["S1"]))
    nodes.append(helper.make_node("Mul", ["S1", "orow_bT"], ["S"]))

    # other_fired (1,1,1,30) = marker_row^T (1,1,1,30) @ S ? other_fired[r2]=sum_r marker_row[r]*S[r,r2]
    # marker_row is (1,1,30,1). Want rowvec @ S => transpose marker_row -> (1,1,1,30) then matmul with S(30,30)
    nodes.append(helper.make_node("Transpose", ["marker_row"], ["mrow_rowvec"], perm=[0, 1, 3, 2]))
    nodes.append(helper.make_node("MatMul", ["mrow_rowvec", "S"], ["other_fired_row"]))  # (1,1,1,30) over r2
    clip01("other_fired_row", "other_fired01")
    # transpose to (1,1,30,1) so it broadcasts as rows
    nodes.append(helper.make_node("Transpose", ["other_fired01"], ["other_fired_col"], perm=[0, 1, 3, 2]))
    nodes.append(helper.make_node("Mul", ["other_fired_col", "present"], ["fullray"]))

    # ch8 = clip(between+fullray) minus bars minus markers
    nodes.append(helper.make_node("Add", ["between", "fullray"], ["ray_raw"]))
    clip01("ray_raw", "ray01")
    nodes.append(helper.make_node("Sub", ["one", "bar_cells"], ["nobar"]))
    nodes.append(helper.make_node("Sub", ["one", "M"], ["nomark"]))
    nodes.append(helper.make_node("Mul", ["ray01", "nobar"], ["ch8a"]))
    nodes.append(helper.make_node("Mul", ["ch8a", "nomark"], ["ch8"]))

    # ch2 = bar_cells, ch4 = M
    # foreground union
    nodes.append(helper.make_node("Add", ["bar_cells", "M"], ["fg1"]))
    nodes.append(helper.make_node("Add", ["fg1", "ch8"], ["fg2"]))
    clip01("fg2", "fg")
    nodes.append(helper.make_node("Sub", ["present", "fg"], ["ch0"]))

    # scatter to channels and sum
    nodes.append(helper.make_node("Mul", ["ch0", "to0"], ["o0"]))
    nodes.append(helper.make_node("Mul", ["bar_cells", "to2"], ["o2"]))
    nodes.append(helper.make_node("Mul", ["M", "to4"], ["o4"]))
    nodes.append(helper.make_node("Mul", ["ch8", "to8"], ["o8"]))
    nodes.append(helper.make_node("Add", ["o0", "o2"], ["s02"]))
    nodes.append(helper.make_node("Add", ["s02", "o4"], ["s024"]))
    nodes.append(helper.make_node("Add", ["s024", "o8"], ["output"]))

    inp = helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    out = helper.make_tensor_value_info("output", ng._DATA_TYPE, ng._GRID_SHAPE)
    graph = helper.make_graph(nodes, "indexed_bar_ray", [inp], [out], inits)
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-ids", type=int, nargs="*", default=[148])
    args = ap.parse_args()
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT / "data" / "processed" / "wf2_indexed_bar_ray"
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
