#!/usr/bin/env python3
"""task077: cluster-bbox fill of the main color (cluster c-b track).

Rule (generalizing, not a lookup): each grid uses color 0 (void), color 2, and a
single "main" color C (the unique value that is neither 0 nor 2). The 2-cells
form sparse clusters: two 2-cells are linked iff their Chebyshev distance is <= 2
(transitive closure). For every cluster of size >= 2, take its bounding box and
recolor to 4 every cell inside that box whose input value is the main color C.
Cells equal to 0 or 2 are unchanged; singleton 2-cells (1x1 box) fill nothing.

Construction (opset-10, tensor-only, float16 working planes):
  g       = sum_k k*input[:,k]   integer grid plane
  present = ReduceSum(input,1)    1 where the active grid is
  two     = (g==2)               2-cell mask
  cmask   = present & g>=1 & two==0   main-color mask (C is the unique such)

The four bbox extremes are stored in a single 4-channel field
  field = [ rmax, cmax, -rmin, -cmin ]   (all updated by a *max* pool)
seeded at 2-cells and -BIG elsewhere. A single MaxPool per step floods all four
channels at once; after each step we re-mask to 2-cells so distinct clusters never
couple. Every interior cell of a cluster box is within Chebyshev distance 2 of a
2-cell of its own cluster (verified), so a single 5x5 gather suffices.

Define per-2-cell base = field + idx, where idx = [-rr, -cc, +rr, +cc], so the
four base channels are [rmax-rr, cmax-cc, rr-rmin, cc-cmin]. For an output cell q
reading a neighbour p = q+(dr,dc), p's box contains q iff all of
  (rmax-rr)+dr >= 0, (rr-rmin)-dr >= 0, (cmax-cc)+dc >= 0, (cc-cmin)-dc >= 0,
i.e. ReduceMin over channels of (base + [dr,dc,-dr,-dc]) >= 0. So
  inside(q) = step( max over the 5x5 window of shifted ReduceMin ) .
Then fill = inside & cmask; out_grid = where(fill,4,g); re-onehot * present.
Verified exact (0 mismatches) on all 266 examples (3 train + 1 test + 262 arc-gen).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "data" / "raw" / "neurogolf-2026" / "neurogolf_utils"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
sys.path.insert(0, str(UTILS_DIR))
import neurogolf_utils as ng  # noqa: E402

CHANNELS, HEIGHT, WIDTH = 10, 30, 30
BIG = 64.0
FLOOD_ITERS = 3
F16 = onnx.TensorProto.FLOAT16


def f16(x):
    return np.asarray(x, dtype=np.float16)


def make_model() -> onnx.ModelProto:
    inits = []
    nodes = []

    def add_init(name, arr):
        inits.append(numpy_helper.from_array(arr, name=name))

    # channel coefficients for g = sum_k k*input[:,k]
    add_init("coef", f16(np.arange(CHANNELS).reshape(1, CHANNELS, 1, 1)))
    # scalar / broadcast constants (float16)
    add_init("c_two", f16(2.0).reshape(1, 1, 1, 1))
    add_init("c_one", f16(1.0).reshape(1, 1, 1, 1))
    add_init("c_negbig", f16(-BIG).reshape(1, 1, 1, 1))
    add_init("c_four", f16(4.0).reshape(1, 1, 1, 1))

    rr = np.broadcast_to(np.arange(HEIGHT).reshape(1, 1, HEIGHT, 1), (1, 1, HEIGHT, WIDTH))
    cc = np.broadcast_to(np.arange(WIDTH).reshape(1, 1, 1, WIDTH), (1, 1, HEIGHT, WIDTH))

    # idx = [-rr, -cc, +rr, +cc] as a (1,4,30,30) constant
    idx = np.concatenate([(-rr), (-cc), (rr), (cc)], axis=1).astype(np.float16)
    add_init("idx", idx)
    # seed offset for the 4-channel field at non-2-cells: -BIG in all 4 channels
    add_init("negbig4", f16(np.full((1, 4, 1, 1), -BIG)))

    # ---- recover grid + masks --------------------------------------------------
    # input is fed as float32; cast to float16 working precision.
    nodes.append(helper.make_node("Cast", ["input"], ["inp16"], to=F16))
    nodes.append(helper.make_node("Mul", ["inp16", "coef"], ["gk"]))
    nodes.append(helper.make_node("ReduceSum", ["gk"], ["g"], axes=[1], keepdims=1))
    # two = (g==2): 1 - clip((g-2)^2,0,1)
    nodes.append(helper.make_node("Sub", ["g", "c_two"], ["gm2"]))
    nodes.append(helper.make_node("Mul", ["gm2", "gm2"], ["gm2s"]))
    nodes.append(helper.make_node("Clip", ["gm2s"], ["gm2sc"], min=0.0, max=1.0))
    nodes.append(helper.make_node("Sub", ["c_one", "gm2sc"], ["two"]))
    nodes.append(helper.make_node("Sub", ["c_one", "two"], ["not_two"]))
    # cmask = clip(g,0,1) & not_two  (g=0 outside grid so this is already 0 there)
    nodes.append(helper.make_node("Clip", ["g"], ["gge1"], min=0.0, max=1.0))
    nodes.append(helper.make_node("Mul", ["gge1", "not_two"], ["cmask"]))

    # ---- seed the 4-channel field = [rr,cc,-rr,-cc] at 2-cells else -BIG --------
    # values = [rr, cc, -rr, -cc] at every cell; the seed picks it only at 2-cells.
    # rmaxseed channel = rr, cmax = cc, nrmin = -rr, ncmin = -cc -> that is exactly -idx.
    nodes.append(helper.make_node("Mul", ["idx", "c_negbig"], ["neg_idx_scaled"]))  # = idx*(-BIG)?? no
    # idx = [-rr,-cc,rr,cc]; field seed values = [rr,cc,-rr,-cc] = -idx. Build via Sub from 0:
    # field_vals = 0 - idx
    nodes.append(helper.make_node("Sub", ["negbig4", "negbig4"], ["zero4"]))  # zeros (1,4,1,1) -> broadcast
    nodes.append(helper.make_node("Sub", ["zero4", "idx"], ["field_vals"]))   # -idx, shape (1,4,30,30)
    # off4 = (1-two)*(-BIG) broadcast to 4 ch
    nodes.append(helper.make_node("Mul", ["not_two", "c_negbig"], ["off"]))   # (1,1,30,30)
    # field0 = field_vals*two + off (broadcast)
    nodes.append(helper.make_node("Mul", ["field_vals", "two"], ["fv_two"]))
    nodes.append(helper.make_node("Add", ["fv_two", "off"], ["field0"]))

    # ---- flood: MaxPool over all 4 channels, re-mask to 2-cells -----------------
    cur = "field0"
    for it in range(FLOOD_ITERS):
        nodes.append(helper.make_node(
            "MaxPool", [cur], [f"pool{it}"],
            kernel_shape=[5, 5], pads=[2, 2, 2, 2], strides=[1, 1]))
        nodes.append(helper.make_node("Mul", [f"pool{it}", "two"], [f"pk{it}"]))
        nodes.append(helper.make_node("Add", [f"pk{it}", "off"], [f"field{it+1}"]))
        cur = f"field{it+1}"
    field = cur

    # ---- base = field + idx, gated to 2-cells (else -BIG) -----------------------
    # idx = [-rr,-cc,rr,cc]; field = [rmax,cmax,nrmin,ncmin] -> base channels:
    #   ch0 A = rmax-rr, ch1 C = cmax-cc, ch2 B = rr-rmin, ch3 D = cc-cmin
    nodes.append(helper.make_node("Add", [field, "idx"], ["base_raw"]))
    nodes.append(helper.make_node("Mul", ["base_raw", "two"], ["base_t"]))
    nodes.append(helper.make_node("Add", ["base_t", "off"], ["base"]))  # (1,4,30,30)

    # split base into the four (1,1,30,30) planes A,C,B,D
    nodes.append(helper.make_node("Split", ["base"], ["A", "C", "B", "D"], axis=1))

    # precompute AB_dr = min(A+dr, B-dr) and CD_dc = min(C+dc, D-dc); pad each once with -BIG.
    # shift(min(AB_dr,CD_dc), dr,dc) = min(shift(AB_dr,dr,dc), shift(CD_dc,dr,dc)); but AB depends on
    # dr only and CD on dc only, while BOTH are shifted by the SAME (dr,dc). We pad AB_dr and CD_dc and
    # slice each at the per-tap offset.
    for d in range(-2, 3):
        cd = f"sh{d+2}"
        add_init(f"r_{cd}", f16(float(d)).reshape(1, 1, 1, 1))
        add_init(f"rm_{cd}", f16(float(-d)).reshape(1, 1, 1, 1))
        nodes.append(helper.make_node("Add", ["A", f"r_{cd}"], [f"Ap_{cd}"]))
        nodes.append(helper.make_node("Add", ["B", f"rm_{cd}"], [f"Bm_{cd}"]))
        nodes.append(helper.make_node("Min", [f"Ap_{cd}", f"Bm_{cd}"], [f"AB_{cd}"]))
        nodes.append(helper.make_node("Add", ["C", f"r_{cd}"], [f"Cp_{cd}"]))
        nodes.append(helper.make_node("Add", ["D", f"rm_{cd}"], [f"Dm_{cd}"]))
        nodes.append(helper.make_node("Min", [f"Cp_{cd}", f"Dm_{cd}"], [f"CD_{cd}"]))

    axes_name = "slice_axes"
    add_init(axes_name, np.array([0, 1, 2, 3], dtype=np.int64))

    tap_smins = []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            tag = f"{dr+2}{dc+2}"
            r0, c0 = 2 + dr, 2 + dc
            # tap plane = min(AB_dr, CD_dc); shift by (dr,dc) via Pad(-BIG)+Slice
            nodes.append(helper.make_node("Min", [f"AB_sh{dr+2}", f"CD_sh{dc+2}"], [f"tp_{tag}"]))
            nodes.append(helper.make_node("Pad", [f"tp_{tag}"], [f"tpp_{tag}"], mode="constant",
                                          pads=[0, 0, 2, 2, 0, 0, 2, 2], value=-BIG))
            st = f"st_{tag}"
            en = f"en_{tag}"
            add_init(st, np.array([0, 0, r0, c0], dtype=np.int64))
            add_init(en, np.array([1, 1, r0 + HEIGHT, c0 + WIDTH], dtype=np.int64))
            nodes.append(helper.make_node("Slice", [f"tpp_{tag}", st, en, axes_name], [f"smin_{tag}"]))
            tap_smins.append(f"smin_{tag}")

    # inside = step( max over taps ) :  OR of (smin>=0) = (max smin) >= 0
    nodes.append(helper.make_node("Max", tap_smins, ["smax"]))
    nodes.append(helper.make_node("Add", ["smax", "c_one"], ["smax1"]))
    nodes.append(helper.make_node("Clip", ["smax1"], ["inside"], min=0.0, max=1.0))

    # ---- fill and recolour (channel surgery, no re-onehot) ---------------------
    # fill marks C-cells to recolour to 4. Original C-channel zeroed there, channel 4 set there.
    nodes.append(helper.make_node("Mul", ["inside", "cmask"], ["fill"]))   # (1,1,30,30)
    nodes.append(helper.make_node("Sub", ["c_one", "fill"], ["keep"]))     # 1 - fill
    nodes.append(helper.make_node("Mul", ["inp16", "keep"], ["out_keep"]))  # zero every channel at fill cells
    # add channel-4 selector: e4 = one-hot of channel 4, (1,10,1,1)
    e4 = np.zeros((1, CHANNELS, 1, 1), dtype=np.float16)
    e4[0, 4, 0, 0] = 1.0
    add_init("e4", e4)
    nodes.append(helper.make_node("Mul", ["fill", "e4"], ["add4"]))        # (1,10,30,30): fill on ch4
    nodes.append(helper.make_node("Add", ["out_keep", "add4"], ["output"]))

    input_info = helper.make_tensor_value_info("input", ng._DATA_TYPE, ng._GRID_SHAPE)
    output_info = helper.make_tensor_value_info("output", F16, ng._GRID_SHAPE)
    graph = helper.make_graph(nodes, "task077", [input_info], [output_info], inits)
    return helper.make_model(graph, ir_version=ng._IR_VERSION, opset_imports=ng._OPSET_IMPORTS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "processed" / "wf_b" / "task077.onnx")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(make_model(), args.out)

    ex = json.load(open(ROOT / "data" / "raw" / "neurogolf-2026" / "task077.json"))
    san = ng.sanitize_model(onnx.load(args.out))
    assert san is not None, "sanitize failed"
    o = ort.SessionOptions()
    o.enable_profiling = True
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory() as td:
        o.profile_file_prefix = os.path.join(td, "p")
        s = ort.InferenceSession(san.SerializeToString(), o)
        _, w1, _ = ng.verify_subset(s, ex["train"] + ex["test"])
        _, w2, _ = ng.verify_subset(s, ex["arc-gen"])
        tr = s.end_profiling()
        mem, params = ng.score_network(san, tr)
    cost = mem + params
    pts = max(1.0, 25.0 - math.log(max(1.0, cost)))
    print(f"wrong={w1 + w2} mem={mem} params={params} cost={cost} pts={pts:.4f}")
    assert w1 + w2 == 0, "NOT EXACT"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
