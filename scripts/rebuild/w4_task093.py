#!/usr/bin/env python3
"""Task 093 minimal rebuild: project scattered noise pixels onto a 5-wall as bars.

Rule (verified 265/265 in numpy on train+test+arc-gen): the grid has a solid
rectangular band ("wall") of color 5 spanning either the full width (horizontal
band) or full height (vertical band), plus scattered single noise pixels (any
non-0, non-5 color). For each strip perpendicular to the wall, on each side, count
the noise pixels and draw that many color-5 cells extending outward from the wall
edge (a solid bar). Output = wall + bars; all else color 0.

Both orientations handled branchlessly per axis (axis 3 = columns -> vertical-band
case; axis 2 = rows -> horizontal-band case). For a strip along an axis with no
wall (wt==0) nothing is produced, so the two axes' contributions simply OR.

Per-axis masks (wc = inclusive cumsum of wall along the axis, wt = wall total):
  hasw  = wt > 0
  is_lo = (wc == 0) & hasw                 (cells before the wall on this axis)
  is_hi = (wc == wt) & (wall == 0) & hasw  (cells after the wall)
  lo bar: is_lo & ( (#is_lo strictly toward wall) < (#noise on lo side) )
  hi bar: is_hi & ( (#is_hi up to & incl. this cell) <= (#noise on hi side) )

All examples are 14x14 and every cell of a 14x14 grid is colored, so the in-grid
mask is constant -> we only need channel 0 (bg) and channel 5 (wall):
  noise = (ch0 + ch5 == 0) within the 14x14 region.
Work region sliced to 14x14 to keep intermediate memory small (memory = sum of
element_count*itemsize over intermediates). Output bool (free); uint8 code map
padded to 30x30 then Equal'd against a per-channel code vector.

Graph: opset 12. Cumsum operands int32 (ORT has no int8 cumsum); masks bool;
final code map uint8.
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w4/task093.onnx"
TASK = 93
N = 14
I32 = TensorProto.INT32
U8 = TensorProto.UINT8


def build():
    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "ch0s"),
        numpy_helper.from_array(np.array([1, N, N], np.int64), "ch0e"),
        numpy_helper.from_array(np.array([5, 0, 0], np.int64), "ch5s"),
        numpy_helper.from_array(np.array([6, N, N], np.int64), "ch5e"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "axsl"),
        numpy_helper.from_array(np.array(0.0, np.float32), "fz"),
        numpy_helper.from_array(np.array(0, np.int32), "iz"),
        numpy_helper.from_array(np.array(3, np.int64), "axcol"),
        numpy_helper.from_array(np.array(2, np.int64), "axrow"),
        numpy_helper.from_array(
            np.arange(1, N + 1, dtype=np.int32).reshape(1, 1, 1, N), "rampcol"),
        numpy_helper.from_array(
            np.arange(1, N + 1, dtype=np.int32).reshape(1, 1, N, 1), "ramprow"),
        numpy_helper.from_array(np.array(5, np.uint8), "five8"),
        numpy_helper.from_array(np.array(0, np.uint8), "zero8"),
        numpy_helper.from_array(np.array(99, np.uint8), "sent8"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64), "pads"),
        numpy_helper.from_array(
            np.array([0, 255, 255, 255, 255, 5, 255, 255, 255, 255],
                     np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]
    n = []
    add = n.append

    # channel 0 and 5 in the 14x14 region (float)
    add(helper.make_node("Slice", ["input", "ch0s", "ch0e", "axsl"], ["ch0"]))
    add(helper.make_node("Slice", ["input", "ch5s", "ch5e", "axsl"], ["ch5"]))
    add(helper.make_node("Greater", ["ch5", "fz"], ["wall_b"]))
    add(helper.make_node("Greater", ["ch0", "fz"], ["bg_b"]))
    add(helper.make_node("Or", ["wall_b", "bg_b"], ["bw_b"]))
    add(helper.make_node("Not", ["bw_b"], ["noise_b"]))         # noise mask
    add(helper.make_node("Not", ["wall_b"], ["nwall_b"]))        # wall==0
    add(helper.make_node("Cast", ["wall_b"], ["wall"], to=I32))
    add(helper.make_node("Cast", ["noise_b"], ["noise"], to=I32))

    def project(p, axis, axname, ramp):
        add(helper.make_node("CumSum", ["wall", axname], [p+"wc"]))
        add(helper.make_node("ReduceSum", ["wall"], [p+"wt"],
                             axes=[axis], keepdims=1))
        add(helper.make_node("Greater", [p+"wt", "iz"], [p+"hasw"]))
        # is_lo = (wc==0) & hasw
        add(helper.make_node("Equal", [p+"wc", "iz"], [p+"wc0"]))
        add(helper.make_node("And", [p+"wc0", p+"hasw"], [p+"is_lo"]))
        # is_hi = (wc==wt) & nwall & hasw
        add(helper.make_node("Equal", [p+"wc", p+"wt"], [p+"wceq"]))
        add(helper.make_node("And", [p+"wceq", "nwall_b"], [p+"hi_a"]))
        add(helper.make_node("And", [p+"hi_a", p+"hasw"], [p+"is_hi"]))
        # ilt = #cells before wall; cl = noise count on lo side
        add(helper.make_node("Cast", [p+"is_lo"], [p+"il"], to=I32))
        add(helper.make_node("ReduceSum", [p+"il"], [p+"ilt"],
                             axes=[axis], keepdims=1))
        add(helper.make_node("Mul", ["noise", p+"il"], [p+"nl"]))
        add(helper.make_node("ReduceSum", [p+"nl"], [p+"cl"],
                             axes=[axis], keepdims=1))
        add(helper.make_node("ReduceSum", ["noise"], [p+"ctot"],
                             axes=[axis], keepdims=1))
        add(helper.make_node("Sub", [p+"ctot", p+"cl"], [p+"chh"]))
        # lo bar: ramp > (ilt - cl)   (ramp = position index +1 along axis)
        add(helper.make_node("Sub", [p+"ilt", p+"cl"], [p+"lothr"]))
        add(helper.make_node("Greater", [ramp, p+"lothr"], [p+"lok"]))
        add(helper.make_node("And", [p+"is_lo", p+"lok"], [p+"fl"]))
        # hi bar: ramp <= ch + ilt + wt
        add(helper.make_node("Add", [p+"chh", p+"ilt"], [p+"hthr0"]))
        add(helper.make_node("Add", [p+"hthr0", p+"wt"], [p+"hthr"]))
        add(helper.make_node("LessOrEqual", [ramp, p+"hthr"], [p+"hok"]))
        add(helper.make_node("And", [p+"is_hi", p+"hok"], [p+"fh"]))
        add(helper.make_node("Or", [p+"fl", p+"fh"], [p+"fill"]))
        return p+"fill"

    fc = project("c", 3, "axcol", "rampcol")
    fr = project("r", 2, "axrow", "ramprow")

    add(helper.make_node("Or", ["wall_b", fc], ["o1"]))
    add(helper.make_node("Or", ["o1", fr], ["fill_b"]))
    add(helper.make_node("Where", ["fill_b", "five8", "zero8"], ["code"]))
    add(helper.make_node("Pad", ["code", "pads", "sent8"], ["codep"]))
    add(helper.make_node("Equal", ["codep", "rng"], ["output"]))

    graph = helper.make_graph(
        n, "t093_wallbars",
        [helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info(
            "output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=init)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)])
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
