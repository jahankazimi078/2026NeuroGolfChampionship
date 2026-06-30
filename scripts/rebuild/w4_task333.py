#!/usr/bin/env python3
"""Task 333 minimal rebuild: 2x2 block shoots colored rays to nearest targets.

Rule (verified 265/265 in numpy): every input has a 2x2 block of color 3. From
each of the block's four edges a ray travels outward along the block's two rows /
two columns through empty (0) cells until it reaches the first nonzero cell (the
"target"); the empty cells strictly between block and target are filled with the
target's color.  All grids are 10x10.

Direction is detected WITHOUT block coordinates via directional forward-fills:
  dn = fill toward higher row  (nearest nonzero above flows down)
  up = fill toward lower  row
  rt = fill toward higher col
  lf = fill toward lower  col
A zero cell with the 3-block directly below it (through zeros) has up==3; its
output is dn (the target above).  Symmetrically for the other 3 directions.
The four "==3" conditions are mutually exclusive on every zero cell.

Forward-fill is done by doubling shifts (k=1,2,4,8 covers gap<=15) using
Slice+Pad; everything is uint8 on a 1x1x10x10 grid so intermediates are tiny.

Graph (opset 12).  Output is bool (FREE).  Channel c fires where colorgrid==c.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task333.onnx"
TASK = 333
N = 10           # grid is always 10x10
KS = [1, 2, 4]   # binary cover of any gap <= 7 (max possible in a 10-cell line)


def build():
    init = []
    nodes = []

    def add_init(arr, name):
        init.append(numpy_helper.from_array(arr, name))
        return name

    # color weights for Conv: channel k contributes value k
    add_init(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), "cw")
    add_init(np.array([0, 1, 2, 3], np.int64), "sl_axes")
    add_init(np.array([0, 0, 0, 0], np.int64), "g_starts")
    add_init(np.array([1, 1, N, N], np.int64), "g_ends")
    add_init(np.array(3, np.uint8), "three")
    # final color range for one-hot (channels 0..9)
    add_init(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng")
    # pad-back to 30x30: pads for (N,C,H,W) begin/end
    add_init(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pad30")
    add_init(np.array(0, np.uint8), "zero8")
    add_init(np.array(255, np.uint8), "outside")

    # Conv -> colorgrid (1,1,30,30) f32 -> slice 10x10 f32 -> cast uint8
    nodes.append(helper.make_node("Conv", ["input", "cw"], ["cg30f"]))
    nodes.append(helper.make_node(
        "Slice", ["cg30f", "g_starts", "g_ends", "sl_axes"], ["cg10f"]))
    nodes.append(helper.make_node("Cast", ["cg10f"], ["g"], to=TensorProto.UINT8))

    # generic doubling forward-fill producing a named output
    def ffill(src, axis, direction, tag):
        cur = src
        for k in KS:
            # shift: keep slice then pad with zeros on the opposite side
            st = f"{tag}_st{k}"
            en = f"{tag}_en{k}"
            pd = f"{tag}_pd{k}"
            sh = f"{tag}_sh{k}"
            eq = f"{tag}_eq{k}"
            nx = f"{tag}_x{k}"
            # axis is 2 (H) or 3 (W)
            starts = [0, 0, 0, 0]
            ends = [1, 1, N, N]
            if direction > 0:      # shift toward higher index: drop last k, pad front
                ends[axis] = N - k
                pads = [0, 0, 0, 0, 0, 0, 0, 0]
                pads[axis] = k          # begin pad on this axis
            else:                  # shift toward lower index: drop first k, pad back
                starts[axis] = k
                pads = [0, 0, 0, 0, 0, 0, 0, 0]
                pads[4 + axis] = k      # end pad on this axis
            add_init(np.array(starts, np.int64), st)
            add_init(np.array(ends, np.int64), en)
            add_init(np.array(pads, np.int64), pd)
            nodes.append(helper.make_node(
                "Slice", [cur, st, en, "sl_axes"], [f"{tag}_sc{k}"]))
            nodes.append(helper.make_node(
                "Pad", [f"{tag}_sc{k}", pd, "zero8"], [sh]))
            # where(cur==0, sh, cur)
            nodes.append(helper.make_node(
                "Equal", [cur, "zero8"], [eq]))
            nodes.append(helper.make_node(
                "Where", [eq, sh, cur], [nx]))
            cur = nx
        return cur

    dn = ffill("g", 2, +1, "dn")
    up = ffill("g", 2, -1, "up")
    rt = ffill("g", 3, +1, "rt")
    lf = ffill("g", 3, -1, "lf")

    # combine: start from g, replace zero ray cells only.
    # (g==0) & up==3 -> dn ; & dn==3 -> up ; & rt==3 -> lf ; & lf==3 -> rt
    nodes.append(helper.make_node("Equal", ["g", "zero8"], ["isz"]))

    def cond(name, val, prev, tag):
        eq = f"c_{tag}"
        gd = f"cg_{tag}"
        nx = f"o_{tag}"
        nodes.append(helper.make_node("Equal", [name, "three"], [eq]))
        nodes.append(helper.make_node("And", [eq, "isz"], [gd]))
        nodes.append(helper.make_node("Where", [gd, val, prev], [nx]))
        return nx

    o = cond(up, dn, "g", "u")
    o = cond(dn, up, o, "d")
    o = cond(rt, lf, o, "r")
    o = cond(lf, rt, o, "l")

    # pad back to 30x30 with sentinel 255 (outside grid matches no channel),
    # then one-hot via Equal against range
    nodes.append(helper.make_node("Pad", [o, "pad30", "outside"], ["o30"]))
    nodes.append(helper.make_node("Equal", ["o30", "rng"], ["output"]))

    graph = helper.make_graph(
        nodes, "t333_rays",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
                                       [1, 10, 30, 30])],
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
          f"cost={mem + params} points={points:.4f}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
